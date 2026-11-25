#include "ftlpu/software/runtime/row_table_input.hpp"
#include "ftlpu/software/runtime/engram_hash.hpp"
#include "ftlpu/software/runtime/weight_page_builder.hpp"
#include <map>
#include <tuple>
#include <bit>
#include <cmath>

namespace ftlpu::software::runtime {

std::vector<std::uint64_t> resolve_fp32_table_indices(
    std::span<const std::uint8_t> bytes, std::uint64_t lower,
    std::uint64_t upper, std::size_t expected_valid) {
    // This ABI intentionally bounds positions to the exact-integer FP32 range.
    if(bytes.size()%4 || lower>upper || upper>16777217ull || expected_valid>bytes.size()/4)
        throw std::invalid_argument("invalid FP32 table-index extent/range");
    std::vector<std::uint64_t> result;bool padding=false;
    for(std::size_t i=0;i<bytes.size();i+=4) {
        const auto bits=std::uint32_t(bytes[i]) | (std::uint32_t(bytes[i+1])<<8)
            | (std::uint32_t(bytes[i+2])<<16) | (std::uint32_t(bytes[i+3])<<24);
        const auto value=std::bit_cast<float>(bits);
        if(value==-1.f){padding=true;continue;}
        if(!std::isfinite(value) || value<0 || value!=std::trunc(value)
            || double(value)<double(lower) || double(value)>=double(upper) || padding)
            throw std::invalid_argument("invalid/noncausal FP32 table index");
        const auto index=std::uint64_t(value);
        if(!result.empty() && index<=result.back())
            throw std::invalid_argument("table indices must be unique and position ordered");
        result.push_back(index);
    }
    if(result.size()!=expected_valid)throw std::invalid_argument("unexpected number of valid table indices");
    return result;
}

// Lower the static destination geometry independently of the index values.
static std::vector<C2cWeightPage> indexed_planar_ingress(const BinaryBinding& b,
    const RowTableInput& table, const ExecutableHardwareConfig& hwc) {
    constexpr unsigned width=hw::kPhysicalVectorBytes;
    constexpr unsigned elements=256;
    constexpr unsigned blocks=elements/width;
    const auto count=table.device_index_count;
    if (!table.indices.empty() || b.layout!=BindingLayout::Fp16PairPlanar ||
        !b.pieces.empty() || b.element_type!=BindingElementType::BF16 ||
        b.slices.size()!=2 || b.shape.size()!=2 || !b.shape[0] ||
        !b.shape[1] || b.shape[1]%elements || !b.hemisphere_mask || b.hemisphere_mask>3 ||
        b.address_stride<=0 || b.base_row<0 || hwc.bytes_per_word!=width ||
        table.row_elements!=elements || table.row_stride_bytes!=512 || !count ||
        table.table_rows==0 || table.table_rows>=1ull<<31 ||
        table.ddr_base%width || *table.index_ddr_base%width ||
        table.ddr_base>UINT64_MAX-table.table_rows*512 ||
        *table.index_ddr_base>=1ull<<42 || count>((1ull<<42)-*table.index_ddr_base)/4 ||
        count>UINT64_MAX/512 || b.byte_size!=count*512 ||
        count%b.shape[0] || count/b.shape[0]!=b.shape[1]/elements ||
        std::uint64_t(b.address_stride)>UINT32_MAX/b.shape[0] ||
        !hwc.c2c_streams_per_direction)
        throw std::invalid_argument("unsupported indexed planar BF16 table binding");
    const auto ids=*table.index_ddr_base;
    if (ids<table.ddr_base+table.table_rows*512 && table.ddr_base<ids+count*4)
        throw std::invalid_argument("overlapping index and payload tables");
    const auto rows=b.shape[0], per_token=b.shape[1]/elements;
    const auto step=std::uint32_t(rows*b.address_stride);
    if (std::uint64_t(b.base_row)>=hwc.sram_depth_rows ||
        count*blocks-1>(hwc.sram_depth_rows-1-std::uint64_t(b.base_row))/b.address_stride)
        throw std::out_of_range("indexed binding exceeds MEM bank");
    constexpr auto budget=std::min({hw::kIcuC2cImemDepth,hw::kIcuMemImemDepth,std::size_t(65535)})/16;
    static_assert(budget>0);
    std::vector<C2cWeightPage> pages;
    std::size_t segments=0;
    for (std::size_t i=0;i<count;++i) {
        const auto row=std::uint32_t(b.base_row+(i/per_token+(i%per_token)*blocks*rows)*b.address_stride);
        for (unsigned plane=0;plane<2;++plane) for (unsigned side=0;side<2;++side) {
            if (!(b.hemisphere_mask & (1u<<side))) continue;
            if (segments%budget==0) {pages.emplace_back();pages.back().bank=b.bank;}
            pages.back().segments.push_back({static_cast<Hemisphere>(side),b.slices[plane],b.bank,row,
                std::uint16_t((segments%budget)%hwc.c2c_streams_per_direction),
                table.ddr_base+plane*elements,blocks,step,width,
                {ids+i*4,std::uint32_t(table.table_rows)}});
            ++segments;
        }
    }
    return pages;
}

std::vector<C2cWeightPage> plan_row_table_ingress(
    const BinaryBinding& binding, const RowTableInput& table, const ExecutableHardwareConfig& hardware) {
    if (table.index_ddr_base) return indexed_planar_ingress(binding,table,hardware);
    const std::size_t vectorBytes=hw::kPhysicalVectorBytes;
    if (binding.element_type!=BindingElementType::BF16 || !table.row_elements
        || table.row_elements%vectorBytes || table.ddr_base%vectorBytes
        || table.row_stride_bytes%vectorBytes || table.row_elements>UINT64_MAX/2
        || table.indices.size()>UINT64_MAX/(table.row_elements*2)
        || binding.byte_size!=table.indices.size()*table.row_elements*2)
        throw std::invalid_argument("BF16 table input shape/alignment mismatch");
    const auto requests=make_table_row_requests(table.indices,table.table_rows,
        table.ddr_base,table.row_stride_bytes,table.row_elements*2);
    // Reuse the authoritative binding packer as a symbolic address transform.
    // These are byte INDICES, not embedding values; there is no host gather.
    std::vector<std::uint8_t> symbols(binding.byte_size,1);
    auto image=pack_binding_image(binding,symbols,hardware);
    for(auto v:image.data)if(v!=1)
        throw std::invalid_argument("table ingress requires fully occupied physical vectors");
    std::vector<std::uint64_t> logical(image.data.size(),0);
    unsigned bits=0;for(auto n=binding.byte_size-1;n;n>>=8)bits+=8;
    bits=std::max(8u,bits);
    for(unsigned bit=0;bit<bits;bit+=8) {
        for(std::size_t i=0;i<symbols.size();++i)symbols[i]=std::uint8_t(std::uint64_t(i)>>bit);
        auto encoded=pack_binding_image(binding,symbols,hardware);
        if(encoded.data.size()!=logical.size())throw std::logic_error("unstable binding address map");
        for(std::size_t i=0;i<logical.size();++i)logical[i]|=std::uint64_t(encoded.data[i])<<bit;
    }
    using Key=std::tuple<std::uint64_t,std::uint16_t,std::uint16_t,std::uint16_t>;
    std::map<Key,std::vector<std::pair<std::uint64_t,std::uint32_t>>> groups;
    for(const auto& segment:image.segments)for(std::uint32_t v=0;v<segment.vector_count;++v) {
        const auto pos=segment.byte_offset+std::uint64_t(v)*vectorBytes;
        std::uint64_t source=0,lookup=0,plane=0;
        for(std::size_t lane=0;lane<vectorBytes;++lane) {
            const auto byte=logical.at(pos+lane),element=byte/2;
            const auto row=element/table.row_elements;
            const auto address=requests.at(row).address+(byte%2)*table.row_elements+element%table.row_elements;
            if(!lane){source=address;lookup=row;plane=byte%2;}
            if(row!=lookup || byte%2!=plane || address!=source+lane)
                throw std::invalid_argument("compiler binding needs a device layout conversion before table ingress");
        }
        groups[{lookup*2+plane,segment.hemisphere,segment.slice,binding.bank}].push_back({source,segment.base_row+v});
    }
    std::vector<C2cWeightSegment> segments;
    for(auto& [key,vectors]:groups) {
        std::sort(vectors.begin(),vectors.end());
        auto [lookup,side,slice,bank]=key;
        for(std::size_t first=0;first<vectors.size();) {
            std::size_t end=first+1;std::uint64_t ds=vectorBytes,ms=1;
            if(end<vectors.size() && vectors[end].first>vectors[first].first && vectors[end].second>vectors[first].second) {
                ds=vectors[end].first-vectors[first].first;ms=vectors[end].second-vectors[first].second;
                if(ds<=UINT32_MAX && ms<=UINT32_MAX) {
                    ++end;
                    while(end<vectors.size() && vectors[end].first-vectors[end-1].first==ds
                        && vectors[end].second>vectors[end-1].second && vectors[end].second-vectors[end-1].second==ms)++end;
                } else {ds=vectorBytes;ms=1;}
            }
            const auto& [address,row]=vectors[first];
            segments.push_back({static_cast<Hemisphere>(side),slice,bank,row,0,address,
                std::uint32_t(end-first),std::uint32_t(ms),std::uint32_t(ds)});
            first=end;
        }
    }
    // Conservative native word budget per queue, including completion SYNC.
    // This creates bootstrap batches, never interleaves compute instructions.
    const auto budget=std::min({hw::kIcuC2cImemDepth,hw::kIcuMemImemDepth,std::size_t(65535)})/16;
    if(!budget)throw std::invalid_argument("iMEM too small for a table transfer");
    std::vector<C2cWeightPage> pages;
    for(std::size_t i=0;i<segments.size();++i) {
        if(i%budget==0) { pages.emplace_back();pages.back().bank=binding.bank; }
        auto segment=segments[i];segment.stream=std::uint16_t(i%hardware.c2c_streams_per_direction);
        pages.back().segments.push_back(segment);
    }
    return pages;
}
} // namespace ftlpu::software::runtime
