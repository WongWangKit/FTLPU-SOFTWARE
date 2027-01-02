#pragma once

#include "ftlpu/software/runtime/binary.hpp"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace ftlpu::software::runtime {

// One word in logical row order. All bytes of a lane have the same MEM
// row and bank. Mirroring is distinct from alternating physical columns.
struct ResidentWord {
    std::uint16_t mask{},bank{};
    std::vector<std::uint16_t> planes;
    std::int64_t row{};
    bool operator==(const ResidentWord&) const = default;
};

struct ResidentMatrix {
    using Address=std::tuple<unsigned,unsigned,unsigned,std::int64_t>;
    BindingElementType type{};
    std::int64_t rows{},columns{},width{};
    std::vector<ResidentWord> words;
    std::int64_t pitch() const { return (columns+width-1)/width; }
    const ResidentWord& at(std::int64_t r, std::int64_t c) const {
        if (r<0 || r>=rows || c<0 || c>=columns || c%width)
            throw std::invalid_argument("resident columns require an in-range word origin");
        return words.at(r*pitch()+c/width);
    }

    // Resolve actual leaf descriptors, including strided groups and an
    // independently owned partial word. Never infer an unused replica.
    static ResidentMatrix decode(const BinaryBinding& binding,const ExecutableHardwareConfig& hw) {
        using L=BindingLayout;
        const bool fp32=binding.element_type==BindingElementType::F32;
        const unsigned planes=fp32?4:2;
        const auto flat=fp32?L::Fp32QuadPlanar:L::Fp16PairPlanar;
        const auto pair=fp32?L::Fp32HemispherePairPlanar:L::Fp16HemispherePairPlanar;
        if ((!fp32 && binding.element_type!=BindingElementType::BF16) ||
            binding.shape.size()!=2 || !binding.shape[0] || !binding.shape[1] ||
            !hw.bytes_per_word || hw.hemispheres!=2 ||
            binding.shape[0]>hw.sram_depth_rows ||
            binding.shape[1]>std::numeric_limits<std::uint32_t>::max() ||
            binding.byte_size!=planes*binding.shape[0]*binding.shape[1] || binding.paged_weight)
            throw std::invalid_argument("invalid resident matrix type or shape");
        ResidentMatrix out{binding.element_type,std::int64_t(binding.shape[0]),
            std::int64_t(binding.shape[1]),std::int64_t(hw.bytes_per_word),{}};
        if (std::uint64_t(out.rows*out.pitch()) >
            std::uint64_t(2)*hw.slices_per_hemisphere*hw.banks_per_slice*hw.sram_depth_rows/planes)
            throw std::invalid_argument("resident matrix exceeds MEM capacity");
        out.words.resize(out.rows*out.pitch());
        std::int64_t logical=0;
        std::set<Address> addresses;
        auto leaf=[&](const BinaryBinding& p) {
            const bool paired=p.layout==pair;
            if (!p.pieces.empty() || p.element_type!=binding.element_type || (p.layout!=flat && !paired) ||
                !p.hemisphere_mask || p.hemisphere_mask>3 || (paired && p.hemisphere_mask!=3) ||
                p.shape.size()!=2 || !p.shape[0] || !p.shape[1] ||
                p.shape[0]>std::uint64_t(out.rows*out.columns) ||
                p.shape[1]>std::uint64_t(out.rows*out.columns)/p.shape[0] ||
                p.byte_size!=planes*p.shape[0]*p.shape[1] || p.word_lane_rotation ||
                p.slices.size()!=planes || p.bank>=hw.banks_per_slice || p.paged_weight ||
                p.base_row<0 || p.base_row>=hw.sram_depth_rows || p.address_stride<=0 ||
                p.address_stride>hw.sram_depth_rows)
                throw std::invalid_argument("unsupported planar resident word");
            const auto m=std::int64_t(p.shape[0]),n=std::int64_t(p.shape[1]);
            const auto group=out.width*(paired?2:1);
            if (p.instruction_count!=m*((n+group-1)/group) ||
                (paired && n%group))
                throw std::invalid_argument("resident leaf instruction count mismatch");
            for(std::int64_t r=0;r<m;++r)
                for(std::int64_t c=0;c<n;c+=out.width) {
                    const auto k=logical%out.columns;
                    if (logical>=out.rows*out.columns || k%out.width ||
                        std::min(out.width,n-c)!=std::min(out.width,out.columns-k))
                        throw std::invalid_argument("resident word straddles logical rows");
                    auto& word=out.words.at(logical/out.columns*out.pitch()+k/out.width);
                    word.mask=paired ? std::uint16_t(1u<<((c/out.width)%2)) : p.hemisphere_mask;
                    word.row=p.base_row+(c/group*m+r)*p.address_stride;
                    word.bank=p.bank;
                    word.planes=p.slices;
                    for(unsigned side=0;side<2;++side) if(word.mask&(1u<<side))
                        for(unsigned b=0;b<planes;++b)
                            if (p.slices[b]!=p.slices[0]+b || p.slices[b]>=hw.slices_per_hemisphere ||
                                word.row>=hw.sram_depth_rows ||
                                !addresses.emplace(side,p.slices[b],p.bank,word.row).second)
                                throw std::invalid_argument("invalid or aliased resident address");
                    logical+=std::min(out.width,n-c);
                }
        };
        if(binding.pieces.empty())leaf(binding);
        else for(const auto& piece:binding.pieces)leaf(piece);
        if (logical!=out.rows*out.columns)
            throw std::invalid_argument("incomplete resident output");
        return out;
    }
};
} // namespace ftlpu::software::runtime
