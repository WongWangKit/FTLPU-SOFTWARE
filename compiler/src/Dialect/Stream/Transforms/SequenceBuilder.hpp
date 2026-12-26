#pragma once
#include "ftlpu/compiler/Dialect/Plan/Analysis/recurrent_scan.hpp"
#include "ftlpu/compiler/Dialect/Stream/Analysis/vector_port.hpp"
namespace ftlpu::compiler::stream_lowering {
// The Tensor stage owns all addresses. Record row domains before any timing
// decisions. The ordered effects include recurrence through the state port.
class SequenceBuilder {
    using Port=stream::VectorPort;
    mlir::IRRewriter &r;
    mlir::Operation *op;
    const target::LPUTargetModel &target;
    mlir::Location loc;
    stream::SequenceOp sequence;

    void frame(unsigned opcode,Port a,Port b,Port out,int64_t n,
               bool reduce=false,float imm=0.f,unsigned lut=0,bool maximum=false) {
        mlir::OperationState step(loc,stream::StepOp::getOperationName());
        step.addAttribute("opcode",r.getI64IntegerAttr(opcode));
        step.addAttribute("lhs",stream::encodeView(r,a));
        step.addAttribute("rhs",stream::encodeView(r,b));
        step.addAttribute("output",stream::encodeView(r,out));
        step.addAttribute("rows",r.getI64IntegerAttr(n));
        step.addAttribute("reduce",r.getBoolAttr(reduce));
        step.addAttribute("immediate",r.getF32FloatAttr(imm));
        step.addAttribute("lut",r.getI64IntegerAttr(lut));
        step.addAttribute("maximum",r.getBoolAttr(maximum));
        step.addAttribute("ports",stream::vectorPorts(r,lut==3 || lut==7 ? 4 : 2));
        r.create(step);
    }
    Port port(mlir::ArrayAttr a,size_t i=0) {
        if(!a || a.size()<=i)throw std::runtime_error("missing NVX1 task allocation");
        return {llvm::cast<mlir::DictionaryAttr>(a[i]).getAs<mlir::DictionaryAttr>("placement")};
    }
    void finish(llvm::ArrayRef<Port> inputs, llvm::ArrayRef<Port> outputs) {
        auto homes=[&](llvm::ArrayRef<Port> ports) {
            llvm::SmallVector<mlir::Attribute> values;
            for(auto p:ports)values.push_back(p.home);
            return r.getArrayAttr(values);
        };
        sequence->setAttr("inputs",homes(inputs));
        sequence->setAttr("outputs",homes(outputs));
        r.setInsertionPoint(op);
        r.replaceOp(op,sequence.getResults());
    }
public:
    SequenceBuilder(mlir::IRRewriter &r,mlir::Operation *op,const target::LPUTargetModel &target)
        :r(r),op(op),target(target),loc(op->getLoc()) {
        r.setInsertionPoint(op);
        mlir::OperationState state(loc,stream::SequenceOp::getOperationName());
        state.addOperands(op->getOperands());
        state.addTypes(op->getResultTypes());
        auto name=op->getName().stripDialect().rsplit('.').second;
        state.addAttribute("label",r.getStringAttr(name.consume_back("_task") ? name : "vector"));
        state.addRegion()->emplaceBlock();
        sequence=llvm::cast<stream::SequenceOp>(r.create(state));
        r.setInsertionPointToStart(&sequence.getBody().front());
    }
    void recurrent(tensor::GatedDeltaRuleTaskOp task) {
        const auto config=task.getConfig();
        const auto conversion=config.getAs<mlir::StringAttr>("ingress_conversion").getValue();
        const bool truncate=conversion=="fp32_upper16_truncate";
        if(config.getAs<mlir::StringAttr>("lowering").getValue()!="direct_recurrent_scan" ||
           (conversion!="none" && !truncate) ||
           config.getAs<mlir::BoolAttr>("mxm_retrieval").getValue() ||
           config.getAs<mlir::BoolAttr>("prefetch_next_state").getValue() ||
           !task.getQuery().getType().getElementType().isBF16() ||
           config.getAs<mlir::BoolAttr>("partition_heads").getValue())
            throw std::runtime_error("NVX1 recurrent scan needs mirrored BF16 vectors and FP32 state");
        const int64_t h=task.getHeads(),k=task.getKeyDim(),v=task.getValueDim();
        const int64_t word=target.memory().bytes_per_word;
        const int64_t tokens=task.getQuery().getType().getDimSize(0);
        if((h>1 && v%word) || (truncate && tokens!=1))
            throw std::runtime_error("NVX1 requires isolated head words and single-token BF16 reloads");
        const auto columns=(v+word-1)/word;
        // A reload reads the high byte pair of an FP32 home. It is a
        // view, not an RNE conversion. The state write remains FP32.
        const auto read=[&](Port p) {
            if(truncate && p.bytes()==4) {p.plane=2;p.width=2;}
            return p;
        };
        auto q=port(task.getQueryAllocations()),key=port(task.getKeyAllocations());
        auto value=port(task.getValueAllocations()),d=port(task.getDecayAllocations());
        auto beta=port(task.getBetaAllocations()),state=port(task.getStateAllocations());
        auto out=port(task.getOutputAllocations()),next=port(task.getFinalStateAllocations());
        auto scratch=task.getScratchAllocations();
        auto scaled=port(scratch),outer=port(scratch,1),sum=port(scratch,2),delta=port(scratch,3);
        // The outer product is dead during both reductions. Its K-row
        // workspace holds the FP32 partials without aliasing the carry.
        const plan::RecurrentScanReduction reduction(k,v,truncate);
        auto dot=[&](Port column,Port matrix,Port dest) {
            if(!reduction.partials) {
                frame(3,column,read(matrix),dest,k,true);
                return;
            }
            for(int64_t i=0;i<reduction.partials;++i) {
                const auto first=i*reduction.group;
                frame(3,column.at(first),matrix.at(first),outer.at(i),reduction.group,true);
            }
            frame(3,outer,{},dest,reduction.partials,true,1.f);
        };
        for(int64_t t=0;t<tokens;++t)for(int64_t head=0;head<h;++head)
            for(int64_t c=0;c<columns;++c) {
                const auto gate=t*h+head;
                const auto i=(c*h+head)*k, j=(head*columns+c)*tokens+t;
                auto l=key.at(gate*k),y=next.at(i);
                frame(3,read((t?next:state).at(i)),read(d.at(gate,0)),scaled,k);
                dot(l,scaled,sum);
                frame(2,value.at(j),read(sum),delta,1);
                frame(3,read(delta),read(beta.at(gate)),sum,1);
                frame(3,l,read(sum.at(0,0)),outer,k);
                frame(1,read(scaled),read(outer),y,k);
                dot(q.at(gate*k),y,delta);
                frame(0,delta,{},out.at(j),1);
            }
        finish({q,key,value,d,beta,state},{out,next});
    }
    void convolution(tensor::DepthwiseConv1DTaskOp task) {
        const auto ty=task.getInput().getType();
        const int64_t word=target.memory().bytes_per_word;
        if(word<=0 || !ty.getElementType().isBF16())
            throw std::runtime_error("kernel4 tap binding requires BF16 and a valid word width");
        const auto rows=ty.getDimSize(0),blocks=1+(ty.getDimSize(1)-1)/word;
        auto x=port(task.getInputAllocations()),w=port(task.getWeightAllocations());
        auto out=port(task.getResultAllocations());
        auto scratch=task.getScratchAllocations();
        for(int64_t block=0;block<blocks;++block) {
            auto sum=port(scratch),prod=port(scratch,1),temp=port(scratch,2);
            // Each tap updates only the suffix for which history exists.
            // Keep the running sum in one home by alternating the two
            // scratch planes and copying the untouched prefix.
            for(int64_t lag=0;lag<std::min<int64_t>(4,rows);++lag) {
                const auto n=rows-lag,tap=3-lag;
                auto coeff=w.at(tap*blocks+block,0);
                coeff.plane=2*tap;coeff.width=2;
                frame(3,x.at(block*rows),coeff,lag?prod:sum,n);
                if(lag) {
                    frame(0,sum,{},temp,lag);
                    frame(1,sum.at(lag),prod,temp.at(lag),n);
                    std::swap(temp,sum);
                }
            }
            if(task.getActivation()=="silu") {
                frame(4,sum,{},prod,rows,false,0.f,1);
                frame(1,prod,{},temp,rows,false,1.f,3);
                frame(3,sum,temp,prod,rows);
                sum=prod;
            }
            frame(0,sum,{},out.at(block*rows),rows);
        }
        finish({x,w},{out});
    }
};
} // namespace ftlpu::compiler::stream_lowering
