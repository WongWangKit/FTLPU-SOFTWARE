// Link causal window/global DDR row ranges against each consumer's physical
// KV binding. The plan depends only on shapes, positions and placement.
#include "ftlpu/software/runtime/row_table_input.hpp"
#include "ftlpu/software/runtime/c2c_packet_routes.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include "ftlpu/software/runtime/imem_capacity.hpp"

using namespace ftlpu::software::runtime;

using namespace ftlpu;

// Map each occupied planar output vector to its exact DDR address. Both index
// and KV stores read their producer in place, including discontiguous pieces.
static void link_store(const BinaryProgram& source, const BinaryBinding& binding,
                       std::uint64_t base, bool index_bytes, std::uint64_t capacity,
                       std::uint64_t first_row, const std::filesystem::path& output,
                       bool contiguous_rows=false) {
    constexpr std::uint64_t word = hw::kPhysicalVectorBytes;
    constexpr std::uint64_t half = 256;
    const unsigned planes = index_bytes ? 1 : 2;
    const auto layout = index_bytes ? BindingLayout::Fp32QuadPlanar : BindingLayout::Fp16PairPlanar;
    const auto dtype = index_bytes ? BindingElementType::F32 : BindingElementType::BF16;
    if (base % word || binding.shape.size()!=2 || binding.shape[1]!=(index_bytes ? word : 2*half) ||
        binding.element_type!=dtype || !binding.shape[0])
        throw std::invalid_argument("unexpected store ABI or producer shape");
    if (!index_bytes && (first_row>capacity || binding.shape[0]>capacity-first_row ||
                         capacity>(UINT64_MAX-base)/(4*half)))
        throw std::invalid_argument("Global KV store exceeds DDR cache capacity");
    if(index_bytes && binding.shape[0]>(UINT64_MAX-base)/word)
        throw std::invalid_argument("index store exceeds DDR address space");
    std::vector<C2cWeightSegment> transfers;
    std::uint64_t logical_word=0;
    auto visit=[&](const BinaryBinding& b) {
        if(b.layout!=layout || b.slices.size()!=(index_bytes?4:2) || b.element_type!=dtype ||
           b.shape.empty() || b.shape.size()>2 || !b.shape.back() || b.shape.back()%word ||
           !(b.hemisphere_mask&3) || b.base_row<0 || b.address_stride<1)
            throw std::invalid_argument("store requires complete planar vectors; binding="+b.name+
                " layout="+std::to_string(static_cast<int>(b.layout))+" width="+
                std::to_string(b.shape.empty()?0:b.shape.back()));
        const auto rows=b.shape.size()==2 ? b.shape.front() : 1;
        const auto columns=b.shape.back();
        const auto side=(b.hemisphere_mask&1) ? Hemisphere::East : Hemisphere::West;
        for(unsigned plane=0;plane<planes;++plane) {
            for(std::uint64_t r=0;r<rows;++r)for(std::uint64_t col=0;col<columns;col+=word) {
                const auto logical=logical_word*word+r*columns+col;
                const auto k=logical%(2*half);
                const auto addr=index_bytes ? base+logical : contiguous_rows ?
                    base+(first_row+logical/(2*half))*4*half+plane*2*half+k :
                    base+(k/half)*capacity*2*half+(first_row+logical/(2*half))*2*half+plane*half+k%half;
                const auto row=std::uint64_t(b.base_row)+(col/word*rows+r)*b.address_stride;
                if(row>=source.hardware.sram_depth_rows)
                    throw std::invalid_argument("store exceeds producer MEM bank");
                if(!transfers.empty()) {
                    auto& last=transfers.back();
                    if(last.hemisphere==side && last.bank==b.bank && last.slice==b.slices[plane] &&
                       last.mem_row_stride==b.address_stride &&
                       row==last.base_row+std::uint64_t(last.vector_count)*last.mem_row_stride &&
                       addr==last.ddr4_address+word*last.vector_count && last.vector_count<65535) {
                        ++last.vector_count;continue;
                    }
                }
                transfers.push_back({side,b.slices[plane],b.bank,std::uint32_t(row),0,addr,1,
                                     std::uint32_t(b.address_stride),std::uint32_t(word)});
            }
        }
        logical_word+=rows*(columns/word);
    };
    if(binding.pieces.empty())visit(binding);
    else for(const auto& piece:binding.pieces)visit(piece);
    if(logical_word*word!=binding.shape[0]*binding.shape[1])
        throw std::invalid_argument("producer pieces do not cover logical output");

    BinaryProgram store;
    store.target_abi=source.target_abi;
    store.hardware=source.hardware;
    auto queue=[&](QueueKind kind,std::size_t index)->std::vector<QueueCommand>& {
        for(auto& q:store.queues) if(q.kind==kind && q.index==index)return q.commands;
        store.queues.push_back({kind,index,{}});
        return store.queues.back().commands;
    };
    const bool paged=output.extension()==".list";
    std::ofstream pages;
    if(paged) {
        pages.exceptions(std::ios::failbit|std::ios::badbit);
        pages.open(output);
    } else if(transfers.size()!=1) {
        throw std::invalid_argument("discontiguous producer requires a paged store (.list)");
    }
    for(std::size_t i=0;i<transfers.size();++i) {
        const auto& s=transfers[i];
        const auto side=s.hemisphere;
        const auto h=hemisphere_index(side);
        const auto q=InstructionControlUnit::mem_queue(side,s.slice,s.bank);
        const unsigned tag=0x8000;
        const auto fabric=c2cDataStream(0,0);
        const auto mem=encode_mem_synchronized_icu_packet(InstructionControlUnit::MemIcu::encode_synchronized_raw_packet(
            s.vector_count,tag,0,s.mem_row_stride,MemInstruction::Read(s.base_row,StreamId::East(fabric)),s.vector_count));
        auto& mq=queue(QueueKind::Mem,q);mq.insert(mq.end(),mem.begin(),mem.end());
        queue(QueueKind::C2cTx,h).push_back(encode_c2c_endpoint_icu_packet(C2cIcuPacketCodec::encode(
            C2cTxIcuInstruction::Send(side,0,fabric,s.vector_count,tag,C2cMemNotifyRoute::Mem(side,s.slice,s.bank)))));
        const auto dma_words=encode_c2c_dma_icu_packet(C2cIcuPacketCodec::encode(
            C2cDmaIcuInstruction::Store(side,0,s.ddr4_address,s.vector_count)));
        auto& dma=queue(QueueKind::C2cDma,h);dma.insert(dma.end(),dma_words.begin(),dma_words.end());
        dma.push_back(encode_icu_control_raw_word(IcuControlInstruction::Sync()));
        // One drained TX route per page: the following MEM queue cannot drive
        // the same SR until all vectors of the current route have arrived.
        for(const auto& iq:analyze_physical_imem(store).queues)
            if(iq.deployment_overflow())throw std::invalid_argument("store exceeds physical iMEM");
        const auto suffix=transfers.size()==1 ? ".ftlpu" : "."+std::to_string(i)+".ftlpu";
        const auto file=paged ? output.parent_path()/(output.stem().string()+suffix) : output;
        write_binary_program(store,file);
        if(paged)pages<<file.filename().string()<<'\n';
        store.queues.clear();
    }
}
int main(int argc, char** argv) try {
    const bool indices=argc==5 && std::string_view(argv[1])=="--index-store";
    const bool contiguous=argc==8 && std::string_view(argv[1])=="--global-store-rows";
    const bool global=contiguous || (argc==8 && std::string_view(argv[1])=="--global-store");
    if(indices || global) {
        const auto source=read_binary_program(argv[2]);
        const auto id=indices?0:std::stoull(argv[3]);
        for(const auto& b:source.bindings)if(b.access==BindingAccess::Output && b.index==id) {
            link_store(source,b,std::stoull(argv[indices?3:4]),indices,
                       global?std::stoull(argv[5]):0,global?std::stoull(argv[6]):0,argv[argc-1],contiguous);
            return 0;
        }
        throw std::invalid_argument("missing producer output");
    }
    const bool shared=argc==6 && std::string_view(argv[1])=="--shared-prefill";
    if(shared) { --argc; ++argv; }
    if (argc < 5)
        throw std::invalid_argument("usage: ftlpu_link_attention_ingress geometry ddr_base output consumer_program...");
    std::ifstream geometry(argv[1]);
    std::uint64_t tokens, width, window_rows, global_rows, position, window, ratio, keep;
    if (!(geometry >> tokens >> width >> window_rows >> global_rows >> position >> window >> ratio >> keep)
        || !tokens || (!shared && tokens != static_cast<std::size_t>(argc - 4)) || !width || !window || !ratio || !keep
        || position > UINT64_MAX - tokens
        || (window_rows < position + tokens && !(tokens==1 && window_rows==window))
        || global_rows > UINT64_MAX - window_rows || width > UINT64_MAX / 2)
        throw std::invalid_argument("invalid causal KV geometry");
    const auto base = std::stoull(argv[2]);
    std::ofstream out(argv[3]);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    const bool fixed = std::min(global_rows, (position + tokens) / ratio) <= keep;
    if(shared && (!fixed || position || window_rows!=tokens || global_rows!=tokens/ratio))
        throw std::invalid_argument("shared prefill requires all cold window and global rows");
    if(window_rows+global_rows>(UINT64_MAX-base)/(width*2))
        throw std::invalid_argument("KV address range overflow");
    const auto ids=base+(window_rows+global_rows)*width*2;
    const auto slots=std::min(keep,global_rows);
    if(!fixed && (width!=512 || ids>=(1ull<<42) || global_rows>1024 || tokens>32))
        throw std::invalid_argument("indexed KV supports BF16 D512, C1..1024, T1..32");
    out << "causal_kv_v2 " << (fixed ? "static" : "dynamic") << ' ' << base << ' ' << ids << '\n';
    for (std::size_t t = 0; t < (shared?1:tokens); ++t) {
        const auto end = position + t + 1;
        RowTableInput table{base, window_rows + global_rows, width, width * 2, {}};
        if(shared) {
            for(std::uint64_t i=0;i<table.table_rows;++i)table.indices.push_back(i);
        } else {
            for (auto i = end - std::min(window, end); i < end; ++i) table.indices.push_back(i % window_rows);
            for (std::uint64_t i = 0; i < std::min({global_rows, end / ratio, keep}); ++i)
                table.indices.push_back(window_rows + i);
        }
        const auto program = read_binary_program(argv[t + 4]);
        const BinaryBinding* binding = nullptr;
        for (const auto& b : program.bindings) {
            if (b.access != BindingAccess::Input || !b.name.ends_with(shared?".shared_key":".key_ingress")) continue;
            if (binding) throw std::invalid_argument("ambiguous KV consumer binding");
            binding = &b;
        }
        if (!binding) throw std::invalid_argument("missing KV consumer binding");
        auto pages = plan_row_table_ingress(*binding, table, program.hardware);
        if(!fixed) {
            // The symbolic planner provides the same physical consumer homes
            // as the contiguous path. Replace only the source of global rows.
            std::vector<C2cWeightPage> linked;
            constexpr auto budget=std::min(hw::kIcuC2cImemDepth,hw::kIcuMemImemDepth)/16;
            std::size_t emitted=0;
            auto append=[&](C2cWeightSegment seg) {
                if(emitted%budget==0){linked.emplace_back();linked.back().bank=binding->bank;}
                seg.stream=std::uint16_t((emitted++%budget)%program.hardware.c2c_streams_per_direction);
                linked.back().segments.push_back(seg);
            };
            for(const auto& page:pages)for(const auto& s:page.segments) {
                const auto source_row=(s.ddr4_address-base)/(width*2);
                if(source_row<window_rows){append(s);continue;}
                const auto slot=source_row-window_rows;
                for(unsigned v=0;v<s.vector_count;) {
                    auto seg=s;
                    const auto within=(s.ddr4_address-base)%(width*2)+std::uint64_t(v)*s.ddr_vector_stride;
                    if(within>=width*2)throw std::logic_error("KV segment crosses rows");
                    const auto col=within%width,plane=within/width;
                    seg.ddr4_address=base+window_rows*width*2+(col/256)*global_rows*512+plane*256+col%256;
                    seg.row_index={ids+((t/8)*slots+slot)*32+(t%8)*4,std::uint32_t(global_rows)};
                    seg.base_row+=v*s.mem_row_stride;
                    seg.vector_count=s.ddr_vector_stride==32 ?
                        std::min<std::uint32_t>(s.vector_count-v,(256-col%256)/32) : 1;
                    seg.ddr_vector_stride=32;
                    append(seg);v+=seg.vector_count;
                }
            }
            pages=std::move(linked);
        }
        out << t << ' ' << binding->index << ' ' << table.indices.size() << ' ' << pages.size() << '\n';
        for (auto row : table.indices) out << row << ' ';
        out << '\n';
        for (const auto& page : pages) {
            out << page.bank << ' ' << page.segments.size() << '\n';
            for (const auto& s : page.segments)
                out << static_cast<unsigned>(s.hemisphere) << ' ' << s.slice << ' ' << s.bank << ' '
                    << s.base_row << ' ' << s.stream << ' ' << s.ddr4_address << ' ' << s.vector_count
                    << ' ' << s.mem_row_stride << ' ' << s.ddr_vector_stride << ' ' << s.row_index.address
                    << ' ' << s.row_index.row_limit << '\n';
        }
    }
    out.close();
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
