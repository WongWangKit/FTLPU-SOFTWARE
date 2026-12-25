#include "ftlpu/compiler/Dialect/Stream/Analysis/vector_port.hpp"
#pragma once
#include "DirectDomainEmitterUtils.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Transforms/resident_vector_domain.hpp"
#include "ftlpu/compiler/Native/vxm_capabilities.hpp"
#include <bit>
#include <stdexcept>

namespace ftlpu::compiler::schedule {
namespace {
class SequenceEmitter {
    mlir::IRRewriter &r;
    mlir::Operation *op;
    const target::LPUTargetModel &target;
    mlir::Location loc;
    int64_t cycle=0;
    using Port=stream::VectorPort;
    llvm::ArrayRef<int64_t> ports;

    void validate(Port p,int64_t rows) const {
        if (!p || !p.slices() || (p.bytes()!=2 && p.bytes()!=4) ||
            p.plane<0 || p.plane+p.bytes()>int64_t(p.slices().size()) ||
            p.row<0 || p.stride<0 || p.row+(rows-1)*p.stride>=p.field("instruction_count") ||
            p.field("base_row")<0 ||
            p.field("base_row")+p.field("instruction_count")>target.memory().sram_depth_rows ||
            p.field("bank")<0 || p.field("bank")>=target.memory().banks_per_slice ||
            p.home.getAs<mlir::StringAttr>("hemisphere").getValue()!="both")
            throw std::runtime_error("NVX1 requires in-bounds mirrored planar words");
        for(int64_t i=0;i<p.bytes();++i)
            if(p.slice(i)<0 || p.slice(i)>=target.memory().slices_per_hemisphere)
                throw std::runtime_error("NVX1 MEM slice out of range");
    }
    void frame(unsigned opcode,Port a,Port b,Port out,int64_t n,
               bool reduce=false,float imm=0.f,unsigned lut=0,bool maximum=false) {
        if(n<=0 || (reduce && n>native::maxResidentRows))
            throw std::runtime_error("NVX1 reduction outside resident repeat range");
        if(n>native::maxResidentRows) {
            for(int64_t i=0;i<n;i+=native::maxResidentRows)
                frame(opcode,a.at(i*a.stride,a.stride),b.at(i*b.stride,b.stride),
                      out.at(i*out.stride,out.stride),std::min(native::maxResidentRows,n-i),
                      false,imm,lut);
            return;
        }
        validate(a,n); if(b)validate(b,n); validate(out,reduce?1:n);
        if (b)for(int i=0;i<a.bytes();++i)for(int j=0;j<b.bytes();++j)
            if(a.slice(i)==b.slice(j))throw std::runtime_error(
                "NVX1 overlapping binary MEM readers, opcode="+std::to_string(opcode)+
                " slice="+std::to_string(a.slice(i))+" lhs_row="+std::to_string(a.field("base_row")+a.row)+
                " rhs_row="+std::to_string(b.field("base_row")+b.row)+" count="+std::to_string(n));
        const bool narrow=out.bytes()==2;
        if(narrow && (opcode || b || reduce || lut))
            throw std::runtime_error("NVX1 BF16 write needs a pure conversion frame");
        VxmCommand cmd;
        auto &resident=cmd.resident;
        auto &cfg=resident.config;
        const bool wideA=a.bytes()==4,wideB=b && b.bytes()==4;
        cfg.global.compute=narrow?rtl::Format::Bf16:rtl::Format::Fp32;
        cfg.global.lhs=wideA?rtl::Format::Fp32:rtl::Format::Bf16;
        cfg.global.rhs=wideB?rtl::Format::Fp32:rtl::Format::Bf16;
        cfg.global.lhs_bits=wideA;cfg.global.rhs_bits=wideB;
        cfg.global.chain=lut==3 || lut==7;
        const unsigned length=2u<<cfg.global.chain;
        std::fill_n(cfg.active.begin(),length,true);
        cfg.words[0]=opcode|(b?0:32);
        if(!b)cmd.immediate[0]=std::bit_cast<uint32_t>(imm);
        if(reduce)cfg.words[1]=maximum?29:25;
        if(lut)cfg.words[lut==7?3:lut]=lut==7?7:6;
        resident.accumulate=reduce;resident.output_each=!reduce;
        resident.interval=1;resident.count=n;
        const auto [input,latency,ii,span]=residentVectorTiming(target,n,length,wideA||wideB,opcode==3,lut!=0);
        emitResidentDomain(r,loc,cmd,1,span,cycle);
        int64_t last=cycle+span;
        for(int64_t side=0;side<2;++side) {
            const int64_t start=cycle+input+(lut?side:0);
            auto transfer=[&](Port p,bool read,int64_t sr,int64_t edge,int64_t count) {
                using E=target::StreamEndpoint;
                using D=target::StreamDirection;
                for(int64_t i=0;i<p.bytes();++i) {
                    const auto sl=p.slice(i);
                    const auto flight=target.transport_latency(read?E::Mem:E::VxmResult,
                        read?E::VxmInput:E::Mem,read?D::West:D::East,sl).value();
                    const int64_t tick=edge+i/2+(read?-flight:flight);
                    direct_domain_detail::emitMemDomain(r,loc,target,tick,
                        (read?side:1-side)*target.memory().slices_per_hemisphere+sl,
                        read?"read":"write",p.field("base_row")+p.row,sr+i%2,count,ii,
                        p.stride,1,1,0,1,1,0,-1,p.field("bank"));
                    last=std::max(last,tick+(count-1)*ii+1);
                }
            };
            transfer(a,true,ports[3*side],start,n);
            if(b)transfer(b,true,ports[3*side+1],start,n);
            transfer(out,false,ports[3*side+2],start+latency+(reduce?(n-1)*ii:0),reduce?1:n);
        }
        // Include the last store and the controller release in this stage.
        cycle=last+target.streams().system_register_columns;
    }

    mlir::Value binding(mlir::Value v,Port p,bool input,int64_t index) {
        auto type=llvm::cast<mlir::RankedTensorType>(v.getType());
        mlir::OperationState s(loc,BindingOp::getOperationName());
        if(input) {
            auto arg=llvm::dyn_cast<mlir::BlockArgument>(v);
            if(!arg)return v;
            index=arg.getArgNumber();
            for(auto b:op->getBlock()->getOps<BindingOp>())
                if(b.getAccess()=="input" && b.getIndex()==index) {
                    if(b.getPlacement()!=p.home)throw std::runtime_error("inconsistent NVX1 input placement");
                    return v;
                }
            s.addOperands(v);
        }
        s.addTypes(type);
        s.addAttribute("index",r.getI64IntegerAttr(index));
        s.addAttribute("access",r.getStringAttr(input?"input":"output"));
        s.addAttribute("name",op->getAttrOfType<mlir::StringAttr>("label"));
        s.addAttribute("role",r.getStringAttr(input?"activation":"result"));
        s.addAttribute("bytes",r.getI64IntegerAttr(type.getNumElements()*type.getElementTypeBitWidth()/8));
        s.addAttribute("placement",p.home);
        return r.create(s)->getResult(0);
    }
    void finish(llvm::ArrayRef<Port> inputs,llvm::ArrayRef<Port> outputs) {
        mlir::OperationState line(loc,TimelineOp::getOperationName());
        line.addAttribute("start",r.getI64IntegerAttr(0));
        line.addAttribute("end",r.getI64IntegerAttr(cycle));
        line.addAttribute("name",op->getAttrOfType<mlir::StringAttr>("label"));
        r.create(line);
        for(auto [i,p]:llvm::enumerate(inputs))binding(op->getOperand(i),p,true,i);
        llvm::SmallVector<mlir::Value> values;
        for(auto [i,p]:llvm::enumerate(outputs))values.push_back(binding(op->getResult(i),p,false,i));
        r.replaceOp(op,values);
    }
public:
    SequenceEmitter(mlir::IRRewriter &r,mlir::Operation *op,const target::LPUTargetModel &target)
        :r(r),op(op),target(target),loc(op->getLoc()) {
        r.setInsertionPoint(op);
        if(target.memory().hemispheres!=2 || target.streams().streams_per_direction!=32 ||
           target.throughput().vxm_alus!=16)
            throw std::runtime_error("NVX1 planar task requires paired 8-stage chains");
    }
    void emit(stream::SequenceOp seq) {
        if(seq.getInputs().size()!=op->getNumOperands() || seq.getOutputs().size()!=op->getNumResults() ||
           seq.getBody().front().empty())throw std::runtime_error("incomplete Stream sequence bindings");
        for(auto &operation:seq.getBody().front()) {
            auto step=llvm::dyn_cast<stream::StepOp>(operation);
            if(!step)throw std::runtime_error("expected Stream vector step");
            ports=step.getPorts();
            auto lut=step.getLut();
            if((lut!=0 && lut!=1 && lut!=3 && lut!=7) || step.getOpcode()>4 ||
                step.getPortsAttr()!=stream::vectorPorts(r,lut==3 || lut==7 ? 4 : 2))
                throw std::runtime_error("invalid Stream step or paired VXM ports");
            frame(step.getOpcode(),stream::decodeView(step.getLhs()),stream::decodeView(step.getRhs()),
                  stream::decodeView(step.getOutput()),step.getRows(),step.getReduce(),
                  step.getImmediate().convertToFloat(),lut,step.getMaximum());
        }
        llvm::SmallVector<Port> inputs,outputs;
        for(auto p:seq.getInputs())inputs.push_back({llvm::cast<mlir::DictionaryAttr>(p)});
        for(auto p:seq.getOutputs())outputs.push_back({llvm::cast<mlir::DictionaryAttr>(p)});
        finish(inputs,outputs);
    }
};
} // namespace
} // namespace ftlpu::compiler::schedule
