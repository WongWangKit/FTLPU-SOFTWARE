#include "ftlpu/compiler/Target/row_residency.hpp"
#include "ftlpu/software/runtime/weight_page_builder.hpp"
#include <iostream>
#include <string_view>
#include <stdexcept>

using namespace ftlpu;
using namespace ftlpu::software::runtime;
using namespace ftlpu::compiler::target::row_residency;

static void require(bool test,const char* msg) {
    if (!test) throw std::runtime_error(msg);
}

static void check_ranges() {
    BinaryBinding b;
    b.element_type=BindingElementType::BF16;
    b.layout=BindingLayout::Fp16PairPlanar;
    b.base_row=2; b.instruction_count=4; b.address_stride=1;
    b.slices={0,1}; b.hemisphere_mask=3; b.index=2;
    b.shape={4,hw::kSramRowBytes}; b.byte_size=8*hw::kSramRowBytes;
    auto image=[&](IcuMacroSchedule rep) {
        BinaryProgram p;
        p.bindings.push_back(b);
        auto w=MemInstruction::Write(12,0);
        w.preserve_stream=true;
        const auto bits=isa::encode_mem_instruction(w);
        p.queues.push_back({QueueKind::Mem,InstructionControlUnit::mem_queue(Hemisphere::West,1,0),
            {encode_macro_schedule_command({0,InstructionKind::Mem,2,
             {std::uint32_t(bits),std::uint32_t(bits>>32),0,0}},rep)}});
        return p;
    };
    const auto target=IcuInductionTarget::MemAddress;
    auto p=image({0,2,1,-2,2,4,-4,target});
    auto survives=[&](){return Footprint(p).survives(p,b);};
    require(survives(),"touching half-open ranges should be independent");
    const auto original=b;
    b.shape[1]++; b.byte_size+=8;
    require(!survives(),"physical shape exceeds declared rows");
    b=original;
    b.slices[1]=b.slices.front();
    require(!survives(),"duplicated byte plane");
    b=original;
    b.byte_size--;
    require(!survives(),"truncated payload");
    b=original;
    b.word_lane_rotation=1;
    require(!survives(),"lane rotation");
    b=original;
    b.index++;
    require(!survives(),"missing binding");
    b=original;
    p.bindings.push_back(original);
    require(!survives(),"repeated input index");
    p.bindings.pop_back();
    auto changed=p.bindings[0];
    changed.index=3;
    p.bindings.push_back(changed);
    require(!survives(),"overlapping other ingress");
    p.bindings.pop_back();
    p=image({0,2,1,-2,2,4,-5,target});
    require(!survives(),"second outer iteration overwrites last row on West");
    b.hemisphere_mask=1;
    require(survives(),"West clobber should not affect East");
    b.hemisphere_mask=3;
    if (hw::kMemBanksPerSlice>1) {
        b.bank=1;
        require(survives(),"wrong bank");
        b.bank=0;
    }
    p=image({0,2,1,-2,2,4,-15,target});
    require(!survives(),"out-of-bank write");
    p=image({0,1,1,0,1,1,0,target});
    p.queue_control_protocol=true;
    require(!survives(),"unresolved control");
    p.queue_control_protocol=false;
    p.queues[0].commands[0].extension_words.clear();
    require(!survives(),"unknown MEM instruction");
}


// Always exercise an actual encoded write, repeated ownership transfers,
// the last-use exception and cold fallback. No external program is needed.
static void check_join() {
    auto make=[](unsigned dest) {
        BinaryBinding b;
        b.element_type=BindingElementType::BF16;
        b.layout=BindingLayout::Fp16PairPlanar;
        b.base_row=2; b.instruction_count=4; b.address_stride=1;
        b.slices={0,1}; b.hemisphere_mask=3;
        b.shape={4,hw::kSramRowBytes}; b.byte_size=8*hw::kSramRowBytes;
        auto out=b;
        out.access=BindingAccess::Output; out.base_row=dest;
        BinaryProgram image;
        image.bindings={b,out};
        auto encoded=isa::encode_mem_instruction(MemInstruction::Write(dest,0));
        image.queues.push_back({QueueKind::Mem,InstructionControlUnit::mem_queue(Hemisphere::West,1,0),
            {encode_macro_schedule_command({0,InstructionKind::Mem,2,
              {std::uint32_t(encoded),std::uint32_t(encoded>>32),0,0}},
              {0,4,1,1,1,1,0,IcuInductionTarget::MemAddress})}});
        return BoundImage{image,{{0,Input{"operand1@0",std::string(64,'a')}}}};
    };
    auto a=make(6);
    auto same=join({a,a,a});
    require(same.uploads.size()==1 && same.reuses.size()==2 &&
            same.reuses[0].to==1 && same.reuses[1].to==2,
            "stationary input should transfer once");
    auto changed=make(5);
    auto mixed=join({a,changed,a});
    require(mixed.uploads.size()==2 && mixed.reuses.size()==1 &&
            mixed.reuses.front().to==1 && mixed.uploads.back().image==2,
            "a last reader may overwrite but not retain an operand");
    auto rhs=a;
    rhs.inputs.at(0).view="operand2@0";
    require(join({a,rhs}).reuses.empty(),"unrelated but byte-equal views");
    auto moved=a;
    moved.program.bindings[0].base_row=12;
    require(join({a,moved}).reuses.empty(),"different physical addresses");
    auto stale=a;
    stale.inputs.at(0).digest[4]='b';
    bool rejected=false;
    try { (void)join({a,stale}); }
    catch(const std::invalid_argument&) {rejected=true;}
    require(rejected,"one immutable view accepted different bytes");
    auto dynamic=a;
    dynamic.program.queue_control_protocol=true;
    rejected=false;
    try { (void)join({a,dynamic}); }
    catch(const std::invalid_argument&) {rejected=true;}
    require(rejected,"dynamic row image admitted");
    auto wrong=a;
    wrong.program.target_abi^=1;
    rejected=false;
    try { (void)join({a,wrong}); }
    catch(const std::invalid_argument&) {rejected=true;}
    require(rejected,"mixed row target admitted");
}

static void series_test(const BinaryProgram& original) {
    BoundImage a{original,{}};
    for (const auto& b:original.bindings) if (b.access==BindingAccess::Input) {
        const bool shareable=b.layout==BindingLayout::Fp16PairPlanar &&
                             b.element_type==BindingElementType::BF16;
        a.inputs.emplace(b.index,Input{shareable ? std::to_string(b.index) : "",std::string(64,'0')});
    }
    auto linked=join({a,a,a});
    std::cout<<" 3 requests: "<<linked.reuses.size()<<" aliases, "<<linked.uploads.size()<<" uploads\n";
    require(linked.reuses.size()+linked.uploads.size()==3*a.inputs.size(),"series arity");
    if (!linked.reuses.empty()) {
        auto other=a;
        other.inputs.at(linked.reuses.front().toBinding).digest[0]='f';
        try { (void)join({a,other}); }
        catch (const std::invalid_argument&) {return;}
        throw std::logic_error("permitted a changed input");
    }
}
int main(int argc,char** argv) try {
    check_ranges();
    check_join();
    // Check the transport proof against the runtime packer, including
    // padded columns and both copies of a mirrored value. Emit a terse
    // report for correlating old per-binding traces with batched waves.
    if (argc==3 && std::string_view(argv[1])=="--input-bytes") {
        const auto p=read_binary_program(argv[2]);
        require(planar_ingress::static_image(p),"not a static row image");
        for(const auto& b:p.bindings) {
            if(b.access!=BindingAccess::Input)continue;
            std::uint64_t total=0;
            require(planar_ingress::visit(b,hw::kSramDepthRows,[&](auto,planar_ingress::Span rows){
                total+=(rows.end-rows.first)*hw::kPhysicalVectorBytes;
            }),"unknown input range");
            require(b.byte_size>0 && b.byte_size<=total,"invalid payload size");
            const auto image=pack_binding_image(b,std::vector<std::uint8_t>(b.byte_size),p.hardware);
            std::uint64_t physical=0;
            for(const auto &x:image.segments)physical+=x.vector_count*hw::kPhysicalVectorBytes;
            require(physical==total && physical==image.data.size(),"runtime footprint mismatch");
            std::cout<<b.index<<" "<<b.byte_size<<" "<<total<<"\n";
        }
        return 0;
    }
    for (int i=1;i<argc;++i) {
        auto p=read_binary_program(argv[i]);
        Footprint f(p);
        series_test(p);
        size_t count=0,held=0;
        std::uint64_t bytes=0;
        std::cout<<argv[i]<<" gates="<<f.rejection()<<" writes:";
        for (const auto& b:p.bindings) {
            if (b.access!=BindingAccess::Input) continue;
            ++count;
            if (f.survives(p,b)) { ++held; bytes+=b.byte_size; }
            else if (count<=10) std::cout<<' '<<b.index;
        }
        std::cout<<" stable="<<held<<"/"<<count<<" bytes="<<bytes<<"\n";
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
