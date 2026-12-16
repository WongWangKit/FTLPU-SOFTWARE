// Isolated, file-backed RCU gather and MEM Scatter tests. All addresses in the
// destination map come from a MEM lookup indexed by the exported RCU tags.
#include "ftlpu/software/runtime/cmodel_runtime.hpp"
#include "ftlpu/software/runtime/routing_program.hpp"
#include "ftlpu/system/c2c_dma_system.hpp"
#include "../../examples/moe_cycle_trace.hpp"
#include <fstream>
#include <iostream>

using namespace ftlpu;
namespace rt = ftlpu::software::runtime;
namespace fs = std::filesystem;
constexpr unsigned tokens=32, slots=6, experts=384, hidden=5120, lanes=32;

template<class T> std::vector<T> load(const fs::path& path, size_t count) {
    std::vector<T> data(count);
    std::ifstream file(path,std::ios::binary);
    if(!file.read(reinterpret_cast<char*>(data.data()),count*sizeof(T)) || file.peek()!=EOF)
        throw std::runtime_error("bad tensor: "+path.string());
    return data;
}
template<class T> void save(const fs::path& path,const std::vector<T>& data) {
    if(!std::ofstream(path,std::ios::binary).write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(T)))
        throw std::runtime_error("cannot write "+path.string());
}
RoutingTensorView view(RoutingElement type,unsigned r,unsigned c,unsigned slice) {
    RoutingTensorView v;
    v.rows=r; v.columns=c; v.feature_stride=r; v.element=type;
    for(unsigned b=0;b<v.bytes();++b) v.planes[b]={0,slice+b,0,0};
    v.validate(); return v;
}
void put(TspSliceSystem& chip,unsigned slice,unsigned row,unsigned lane,uint8_t value,unsigned bank=0) {
    chip.initialize_mem_sram_lane_byte(Hemisphere::East,slice,bank,lane/hw::kLanesPerTile,row,lane%hw::kLanesPerTile,value);
}
unsigned get(TspSliceSystem& chip,unsigned slice,unsigned row,unsigned lane,unsigned bank=0) {
    return chip.read_mem_sram_lane_byte(Hemisphere::East,slice,bank,lane/hw::kLanesPerTile,row,lane%hw::kLanesPerTile);
}
void execute(C2cDmaSystem& system,rt::BinaryProgram& program,const fs::path& dir,bool record_tasks=false) {
    fs::create_directories(dir);
    rt::CModelRuntime runtime(system);
    rt::write_binary_program(program,dir/"program.ftlpu");
    runtime.enable_execution_trace(); runtime.load_timed(program);
    if(record_tasks) {
        MoeCycleTrace instructions(dir/"instructions.cycles.csv",program);
        instructions.enable(system);
        for(unsigned n=0;n<5000000 && !runtime.kernel_done();++n) {
            runtime.run_until_complete(1);
            instructions.sample(system, runtime.native_issues());
        }
        if(!runtime.kernel_done()) throw std::runtime_error("expert dispatch timed out");
    } else if(!runtime.run_until_complete(5000000)) throw std::runtime_error("row IO timed out");
    runtime.write_execution_trace_csv(dir/"runtime.pipeline.csv");
}
void gather(C2cDmaSystem& system,const fs::path& results,const fs::path& out,unsigned expert,unsigned layer) {
    const auto prefix="deepseek_v41_flash_layer"+std::to_string(layer);
    auto router=results/(prefix+"_router_prefill");
    auto ids=load<uint32_t>(router/"select/ids.u32",tokens*slots);
    auto weights=load<uint32_t>(router/"normalize/actual.0.bin",tokens*slots);
    auto x=load<uint16_t>(results/(prefix+"_pre_moe_prefill")/"actual.0.bin",tokens*hidden);
    RouteSelectDescriptor sel;
    sel.tokens=tokens; sel.k=slots; sel.experts=experts;
    sel.selected_ids=view(RoutingElement::U32,slots,tokens,0);
    sel.selected_scores=view(RoutingElement::F32,slots,tokens,4);
    std::vector<unsigned> active;
    auto& chip=system.chip();
    for(unsigned t=0;t<tokens;++t) for(unsigned s=0;s<slots;++s) {
        auto id=ids[t*slots+s];
        if(std::find(active.begin(),active.end(),id)==active.end()) active.push_back(id);
        for(unsigned b=0;b<4;++b) {
            put(chip,b,s,t,id>>(8*b)); put(chip,4+b,s,t,weights[s*tokens+t]>>(8*b));
        }
    }
    auto found=std::find(active.begin(),active.end(),expert);
    if(found==active.end()) throw std::runtime_error("inactive expert");
    RouteAddressDescriptor addr;
    addr.active_index=static_cast<unsigned>(found-active.begin()); // select one task in this isolated test
    addr.max_rows=tokens; addr.source=view(RoutingElement::BF16,tokens,hidden,8);
    addr.destination=view(RoutingElement::BF16,tokens,hidden,10);
    for(unsigned t=0;t<tokens;++t) for(unsigned c=0;c<hidden;++c) for(unsigned b=0;b<2;++b)
        put(chip,8+b,addr.source.row(t,c,b),c%lanes,x[c*tokens+t]>>(8*b));
    rt::BinaryProgram program; rt::RoutingProgramBuilder builder(program);
    builder.import_topk(sel,0,1); builder.plan({},2); builder.address(addr,3);
    execute(system,program,out/"gather");
    const auto& rcu=chip.routing(); const auto block=rcu.block_info();
    if(block.expert_id!=expert || block.valid_rows!=rcu.counts().at(expert)) throw std::runtime_error("incorrect block");
    std::vector<uint16_t> rows(block.valid_rows*hidden);
    std::vector<uint32_t> assignments;
    for(unsigned i=0;i<block.valid_rows;++i) {
        const auto a=rcu.assignments().at(rcu.offsets().at(expert)+i);
        assignments.insert(assignments.end(),{a.token,a.slot,a.weight_bits});
        for(unsigned c=0;c<hidden;++c) for(unsigned b=0;b<2;++b)
            rows[i*hidden+c]|=get(chip,10+b,addr.destination.row(i,c,b),c%lanes)<<(8*b);
    }
    save(out/"gather/assignments.bin",assignments); save(out/"gather/rows.bin",rows);
}

void scatter(C2cDmaSystem& system,const fs::path& out) {
    const auto metadata=out/"gather/assignments.bin";
    const size_t rows=fs::file_size(metadata)/(3*sizeof(uint32_t));
    if(!rows || rows>tokens) throw std::runtime_error("invalid assignment count");
    const auto assignments=load<uint32_t>(metadata,3*rows);
    const auto values=load<uint16_t>(out/"actual.3.bin",rows*hidden);
    auto& chip=system.chip();
    rt::BinaryProgram program;
    constexpr unsigned blocks=hidden/lanes, destinations=tokens*slots;
    constexpr unsigned blocks_per_slice=32;
    static_assert(blocks%blocks_per_slice==0);
    if(blocks_per_slice*destinations>hw::kSramDepthRows ||
       8*(blocks/blocks_per_slice)+1>=hw::kMemSliceColumns)
        throw std::invalid_argument("insufficient physical SRAM for the seq32 scatter fixture");
    // Two input bytes per tile. Token and slot occupy separate fields so the
    // boundary adapter can pass the original RCU tags without resolving a destination.
    const auto map_key=[](unsigned block,unsigned token,unsigned slot) {
        return token | ((block%8)<<5) | (slot<<8) | ((block/8)<<11);
    };
    auto emit=[&](unsigned slice,unsigned start,MemInstruction instruction,int stride,unsigned bank=0) {
        const auto bits=isa::encode_mem_instruction(instruction);
        rt::QueueCommand native{0,rt::InstructionKind::Mem,2,{uint32_t(bits),uint32_t(bits>>32),0,0}};
        rt::QueueProgram q;
        q.kind=rt::QueueKind::Mem; q.index=InstructionControlUnit::mem_queue(Hemisphere::East,slice,bank);
        q.requires_raw_macro=true;
        q.commands.push_back(rt::encode_macro_schedule_command(native,
            {start,rows*blocks_per_slice,1,stride,1,1,0,IcuInductionTarget::MemAddress}));
        program.queues.push_back(std::move(q));
    };
    for(unsigned part=0;part<blocks/blocks_per_slice;++part) {
        const unsigned base=8*part, start=64+part*(rows*blocks_per_slice+16);
        for(unsigned b=0;b<2;++b) {
            const auto data=StreamId::East(b),key=StreamId::East(2+b),map=StreamId::East(4+b);
            // A BF16 NaN sentinel detects even an accidental zero write to an unused slot.
            for(unsigned address=0;address<blocks_per_slice*destinations;++address)
                for(unsigned lane=0;lane<lanes;++lane)
                    put(chip,base+8+b,address,lane,uint8_t(0x7fc1u>>(8*b)),1);
            // This constant table is independent of all router/expert results.
            for(unsigned block=0;block<blocks_per_slice;++block)
                for(unsigned token=0;token<tokens;++token) for(unsigned slot=0;slot<slots;++slot) {
                    const auto address=block*destinations+token*slots+slot;
                    for(unsigned lane=0;lane<lanes;lane+=hw::kLanesPerTile) {
                        put(chip,base+4+b,map_key(block,token,slot),lane,address);
                        put(chip,base+4+b,map_key(block,token,slot),lane+1,address>>8);
                    }
                }
            for(unsigned row=0;row<rows;++row) {
                auto token=assignments[3*row],slot=assignments[3*row+1];
                if(token>=tokens || slot>=slots) throw std::runtime_error("invalid assignment");
                for(unsigned block=0;block<blocks_per_slice;++block) {
                    const unsigned source=row*blocks_per_slice+block;
                    const unsigned tag=map_key(block,token,slot);
                    for(unsigned lane=0;lane<lanes;++lane) {
                        const unsigned byte=lane%hw::kLanesPerTile;
                        put(chip,base+2+b,source,lane,byte<2?uint8_t(tag>>(8*byte)):0);
                        put(chip,base+b,source,lane,values[row*hidden+(part*blocks_per_slice+block)*lanes+lane]>>(8*b));
                    }
                }
            }
            emit(base+b,start,MemInstruction::Read(0,data),1);
            emit(base+2+b,start,MemInstruction::Read(0,key),1);
            emit(base+4+b,start+1,MemInstruction::Gather(map,key),0);
            emit(base+8+b,start+2,MemInstruction::Scatter(data,map),0,1);
        }
    }
    program.max_cycle=128+(blocks/blocks_per_slice)*(rows*blocks_per_slice+16);
    execute(system,program,out/"scatter");
    std::vector<uint16_t> restored(destinations*hidden);
    for(unsigned pos=0;pos<destinations;++pos) for(unsigned c=0;c<hidden;++c) {
        const unsigned block=c/lanes,base=8*(block/blocks_per_slice)+8;
        const unsigned address=(block%blocks_per_slice)*destinations+pos;
        restored[pos*hidden+c]=get(chip,base,address,c%lanes,1) | (get(chip,base+1,address,c%lanes,1)<<8);
    }
    save(out/"scatter/token_slot.bf16",restored);
}

// Each populated row contains 32 checkpoint weight bytes and 32 scale bytes.
// This diagnostic exercises the physical selector and DMA independently of the FFN.
void dispatch_pages(C2cDmaSystem& system, const fs::path& router, const fs::path& out,
                    int token) {
    if (token < -1 || token >= int(tokens)) throw std::invalid_argument("invalid token");
    const unsigned count = token < 0 ? tokens : 1;
    const auto ids = load<uint32_t>(router/"select/ids.u32", tokens*slots);
    const auto scores = load<uint32_t>(router/"normalize/actual.0.bin", tokens*slots);
    const auto data = load<uint8_t>(out/"catalog.bin", experts*2*lanes);
    const auto present = load<uint8_t>(out/"present.bin", experts);
    auto& chip = system.chip();
    rt::BinaryProgram program;
    rt::RoutingProgramBuilder builder(program);
    RouteSelectDescriptor sel;
    sel.tokens=count; sel.k=slots; sel.experts=experts;
    sel.selected_ids=view(RoutingElement::U32,slots,count,0);
    sel.selected_scores=view(RoutingElement::F32,slots,count,4);
    for(unsigned r=0;r<count;++r) for(unsigned s=0;s<slots;++s) {
        const auto logical=token<0?r:unsigned(token);
        for(unsigned p=0;p<4;++p) {
            put(chip,p,s,r,ids[logical*slots+s]>>(8*p));
            put(chip,4+p,s,r,scores[s*tokens+logical]>>(8*p));
        }
    }
    builder.import_topk(sel,0,1); builder.plan({},2);
    RouteAddressDescriptor address;
    address.max_rows=count;
    address.source=view(RoutingElement::BF16,count,lanes,8);
    address.destination=view(RoutingElement::BF16,count,lanes,10);
    const auto address_id=builder.address_template(address);
    builder.dispatch({1,address_id,count},3);

    std::vector<ExpertWeightSegment> segments;
    std::vector<ExpertWeightEntry> entries(experts,{0,2});
    constexpr uint64_t table_base=0x200000;
    auto append=[&](unsigned e,bool valid) {
        const auto first=static_cast<uint32_t>(segments.size());
        for(unsigned p=0;p<2;++p) {
            const uint64_t ddr=table_base+(uint64_t(e)*2+p)*lanes;
            C2cVector v;
            for(unsigned c=0;c<lanes;++c)
                v.payload[c/hw::kLanesPerTile][c%hw::kLanesPerTile]=valid?data[(e*2+p)*lanes+c]:0xa5;
            system.ddr4().initialize_vector(ddr,v);
            segments.push_back({ddr,1,0,16+p,1,64,30});
        }
        return ExpertWeightEntry{first,2};
    };
    append(experts,false);
    for(unsigned e=0;e<experts;++e) if(present[e]) entries[e]=append(e,true);
    builder.weight_table(1,entries,segments);
    ExpertMacroTemplateDescriptor tile;
    tile.output=view(RoutingElement::BF16,count*slots,lanes,24);
    for(unsigned p=0;p<2;++p) for(bool output:{false,true}) {
        const unsigned slice=(output?24:16)+p, bank=output?0:1;
        const auto iq=static_cast<uint16_t>(InstructionControlUnit::mem_queue(Hemisphere::East,slice,bank));
        const auto op=output?MemInstruction::Write(0,StreamId::East(p)):MemInstruction::Read(0,StreamId::East(p));
        const auto bits=isa::encode_mem_instruction(op);
        rt::QueueCommand native{static_cast<isa::EncodedIcuCommand>(isa::IcuCommandOpcode::Instruction),
            rt::InstructionKind::Mem,2,{uint32_t(bits),uint32_t(bits>>32),0,0}};
        IcuMacroSchedule schedule;
        schedule.start_cycle=output?18:16;
        schedule.outer_count=count; schedule.outer_stride=output?1:0;
        schedule.induction_target=IcuInductionTarget::MemAddress;
        rt::QueueProgram q{rt::QueueKind::Mem,iq,{rt::encode_macro_schedule_command(native,schedule)}};
        q.requires_raw_macro=true;program.queues.push_back(std::move(q));
        tile.queues.push_back({static_cast<uint32_t>(rt::QueueKind::Mem),iq,{
            {0,MacroBindingTarget::OuterCount,MacroTaskParameter::Rows,1,0,false},
            {0,MacroBindingTarget::Operand,output?MacroTaskParameter::OutputBase:MacroTaskParameter::WeightBase,1,0,true}},
            output?0u:64u});
    }
    builder.expert_template(tile);
    program.max_cycle=128;
    execute(system,program,out,true);
    const auto& rcu=chip.routing();
    std::vector<unsigned> seen(count*slots);
    const auto& trace=chip.expert_macros().trace();
    for(const auto& entry:trace) {
        if(!entry.finish_cycle || !present.at(entry.task.expert_id))
            throw std::runtime_error("unexpected dispatched expert or incomplete task");
        for(unsigned r=0;r<entry.task.valid_rows;++r) {
            const auto pos=entry.task.assignment_base+r;
            const auto& t=rcu.assignments().at(pos);
            const unsigned logical=token<0?t.token:unsigned(token);
            if(ids[logical*slots+t.slot]!=entry.task.expert_id || seen.at(t.token*slots+t.slot)++)
                throw std::runtime_error("incorrect physical routing tag");
            for(unsigned p=0;p<2;++p) for(unsigned c=0;c<lanes;++c)
                if(get(chip,24+p,pos,c)!=data[(entry.task.expert_id*2+p)*lanes+c])
                    throw std::runtime_error("dispatched weight or scale byte mismatch");
        }
    }
    if(std::ranges::count(seen,1u)!=count*slots) throw std::runtime_error("missing assignment");
    std::ofstream(out/"dispatch.json")<<"{\"status\":\"passed\",\"assignments\":"<<seen.size()
        <<",\"tasks\":"<<trace.size()<<",\"cycles\":"<<system.cycle()
        <<",\"weight_and_scale_bytes_checked\":"<<seen.size()*2*lanes<<"}\n";
}

int main(int argc,char** argv) try {
    if((argc!=4 && argc!=5) || lanes!=hw::kPhysicalVectorBytes)
        throw std::invalid_argument("usage on LPU32: expert_row_io_test results output EXPERT_ID|scatter [layer]");
    SystemHardwareConfiguration config; config.routing.enabled=true;
    auto system=std::make_unique<C2cDmaSystem>(Ddr4Config{},hw::config::kDmaFifoDepthVectors,config);
    if(std::string(argv[3])=="dispatch-pages" && argc==5) dispatch_pages(*system,argv[1],argv[2],std::stoi(argv[4]));
    else if(std::string(argv[3])=="scatter") scatter(*system,argv[2]);
    else gather(*system,argv[1],argv[2],std::stoul(argv[3]),argc==5?std::stoul(argv[4]):0);
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
