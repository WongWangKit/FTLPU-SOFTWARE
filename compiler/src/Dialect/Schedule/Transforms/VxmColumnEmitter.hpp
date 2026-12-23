// This file is included inside the schedule emitter's private namespace.
// Each operand has a fixed sampling edge. Extra fanout uses a finite delay
// on its own input port. Hardware validation also checks LUT reservations.
struct ColumnChain {
    using Input=ftlpu::VxmColumnInput;
    using Source=ftlpu::VxmColumnSource;
    using F=rtl::Format;
    using Op=rtl::VxmOperation;
    VxmColumnProgram plan{};
    unsigned sample;
    unsigned spacing=1;

    bool pipelined;
    explicit ColumnChain(unsigned at,bool pipeline) : sample(at),pipelined(pipeline) {}
    Input external(unsigned index) const { return {Source::Stream,index,F::Bf16}; }
    Input constant(float f) const {
        return {Source::Immediate,0,F::Fp32,std::bit_cast<uint32_t>(f)};
    }
    Input step(unsigned col,Op op,Input a,Input b={},F output=F::Fp32) {
        auto &c=plan.columns.at(col);
        if(c.active) throw std::invalid_argument("duplicate physical VXM column");
        c.active=true;
        c.op=op;
        c.output=output;
        c.issue=sample+1;
        for(auto arg:{a,b}) if(arg.source==Source::Column) {
            auto &producer=plan.columns.at(arg.index);
            if(!producer.active)throw std::invalid_argument("missing VXM column producer");
            c.issue=std::max(c.issue,vxm_column_result(producer)+vxm_column_distance(arg.index,col));
        }
        for(auto *arg:{&a,&b}) if(arg->source==Source::Stream) arg->delay=c.issue-1-sample;
        c.lhs=a;
        c.rhs=b;
        spacing=std::max(spacing,pipelined ? ftlpu::vxm_column_initiation_interval(op) :
                                     rtl::vxm_operation_cycles(op));
        return {Source::Column,col,output};
    }
    VxmCommand finish(Input result,unsigned count) {
        plan.columns.at(result.index).emit=true;
        VxmCommand cmd;
        cmd.resident.config={};
        cmd.resident.output=true;
        cmd.resident.output_each=true;
        cmd.resident.count=count;
        cmd.resident.interval=spacing;
        cmd.columns=plan;
        validate_vxm_command(cmd);
        return cmd;
    }
};

VxmCommand stableGateProduct(unsigned count,unsigned sample,bool pipeline,unsigned inputGroup) {
    using Op=rtl::VxmOperation;
    ColumnChain chain(sample,pipeline);
    chain.plan.first_column=2;
    auto x=chain.external(inputGroup), up=chain.external(inputGroup+1);
    auto neg=chain.step(2,Op::Negate,x);
    auto mag=chain.step(3,Op::Max,neg,x);
    auto arg=chain.step(4,Op::Multiply,mag,chain.constant(-0.5f));
    auto h=chain.step(5,Op::Special0,arg);
    auto t=chain.step(6,Op::Multiply,h,h);
    auto d=chain.step(7,Op::Add,t,chain.constant(1.f));
    auto xt=chain.step(8,Op::Multiply,x,t);
    auto numerator=chain.step(9,Op::Max,xt,x);
    auto reciprocal=chain.step(11,Op::Special0,d);
    auto dr=chain.step(12,Op::Multiply,reciprocal,d);
    auto residual=chain.step(13,Op::Subtract,chain.constant(2.f),dr);
    auto inverse=chain.step(14,Op::Multiply,residual,reciprocal);
    auto product=chain.step(15,Op::Multiply,numerator,inverse);
    // Keep the +0 operation (including its signed-zero semantics) and
    // round once before the final multiplication and once afterwards.
    auto silu=chain.step(0,Op::Add,product,chain.constant(0.f),rtl::Format::Bf16);
    auto result=chain.step(1,Op::Multiply,silu,up,rtl::Format::Bf16);
    return chain.finish(result,count);
}

mlir::LogicalResult emitColumnGateProduct(mlir::IRRewriter &r,kernel::VectorAluOp op,
        const target::LPUTargetModel &target,Storage lhs,Storage rhs,Storage out) {
    const auto loc=op.getLoc();
    const int64_t rows=op.getLhs().getType().getDimSize(0);
    const int64_t slices=target.memory().slices_per_hemisphere;
    const int64_t group=target.streams().mem_slices_per_register_group;
    const int64_t sl=target.throughput().tile_rows;
    const int64_t sample=target.streams().system_register_columns+sl+2;
    constexpr int64_t refill=hw::kIcuFetchLatencyCycles+
        hw::kIcuMacroReservoirWords*hw::kIcuMacroImemRequestInitiationIntervalCycles+
        hw::kIcuMacroAdmissionLookahead;
    const bool local=!lhs.both && !rhs.both && lhs.west==rhs.west &&
        lhs.slice==rhs.slice && lhs.bank!=rhs.bank && lhs.base==rhs.base+rows &&
        !lhs.access && !rhs.access && rows==target.memory().bytes_per_word &&
        op->getParentOfType<mlir::func::FuncOp>()->hasAttr("ftlpu.pipelined_columns");
    if(rows<1 || rows>kVxmResidentMaxCount || !out.both || (!local && (!lhs.both || !rhs.both)) ||
       out.tokenPartition || lhs.tokenPartition || rhs.tokenPartition || out.access ||
       lhs.broadcastRowRepeat || rhs.broadcastRowRepeat || group<=0 ||
       target.streams().streams_per_direction!=32 || sl!=hw::kTileRows)
        return op.emitError("VXM columns require a mirrored BF16 word per row");
    const unsigned inputGroup=local && lhs.west ? 8 : 0;
    const auto command=stableGateProduct(rows,sample,
        op->getParentOfType<mlir::func::FuncOp>()->hasAttrOfType<mlir::UnitAttr>("ftlpu.pipelined_columns"),inputGroup);
    const int64_t ii=command.resident.interval;
    const int64_t result=vxm_column_last_result(*command.columns,1,ii);
    const int64_t drain=result+(rows-1)*ii+sl+1;
    emitResidentDomain(r,loc,command,1,drain);
    using E=target::StreamEndpoint;
    using D=target::StreamDirection;
    int64_t ready=drain;
    for(int64_t b=0;b<2;++b) {
        for (unsigned operand=0;operand<2;++operand) {
            auto in=operand?rhs:lhs;
            auto access=in.access.value_or(analysis::PlanarReadPlan{rows,1,0,rows,1,0,rows});
            if (access.rowChunk<=0 || rows%access.rowChunk || access.rowStride!=1)
                return op.emitError("unsupported column input view");
            auto hop=target.transport_latency(E::Mem,E::VxmInput,D::West,in.slice+b).value();
            direct_domain_detail::emitMemDomain(r,loc,target,sample-hop,in.slice+b+(inputGroup?slices:0),
                "read",in.base+access.offset,32+2*(inputGroup+operand)+b,access.rowChunk,ii,access.rowStride,
                rows/access.rowChunk,ii*access.rowChunk,access.groupStride,1,1,0,-1,in.bank);
        }
        auto hop=target.transport_latency(E::VxmResult,E::Mem,D::East,out.slice+b).value();
        direct_domain_detail::emitMemDomain(r,loc,target,result+hop,slices+out.slice+b,
            "write",out.base,b,rows,ii,1,1,1,0,1,1,0,-1,out.bank);
        ready=std::max<int64_t>(ready,result+hop+(rows-1)*ii+sl+refill);
    }
    // Only the west hemisphere receives output pair 0. Copy the completed
    // result over the ordinary cross-center route to satisfy the consumer.
    for(int64_t b=0;b<2;++b) {
        auto slice=out.slice+b;
        auto travel=2*(slice/group)+2;
        direct_domain_detail::emitMemDomain(r,loc,target,ready,slices+slice,
            "read",out.base,52+b,rows,1,1,1,1,0,1,1,0,-1,out.bank);
        direct_domain_detail::emitMemDomain(r,loc,target,ready+travel,slice,
            "write",out.base,20+b,rows,1,1,1,1,0,1,1,0,-1,out.bank);
    }
    return mlir::success();
}

// One full key-major tile per command. The serial axis is key, so a lane
// always owns one query. The second output port mirrors the result without
// repeating the LUT: it is a physical bypass of the first column result.
mlir::LogicalResult emitColumnRows(mlir::IRRewriter &r,
        llvm::ArrayRef<kernel::VectorAluOp> ops,const target::LPUTargetModel &target,
        Storage lhs,Storage rhs,Storage out) {
    using S=ColumnChain::Source;
    using Op=ColumnChain::Op;
    using F=ColumnChain::F;
    using Input=ColumnChain::Input;
    auto first=ops.front(), last=ops.back();
    const auto x=first.getLhs().getType(), y=first.getRhs().getType(), z=last.getResult().getType();
    const int64_t count=x.getDimSize(0), word=target.memory().bytes_per_word;
    const int64_t slices=target.memory().slices_per_hemisphere;
    const int64_t sl=target.throughput().tile_rows;
    const int64_t sample=target.streams().system_register_columns+sl+2;
    const bool binary=!first.getUseImmediate() && first.getRhs()!=first.getLhs();
    const bool reduce=reduceAlongRows(last);
    if(!lhs.both || !out.both || lhs.tokenPartition || out.tokenPartition || out.access ||
       (binary && (!rhs.both || rhs.tokenPartition || !(y.getElementType().isF32() || y.getElementType().isBF16()) ||
           y.getDimSize(1)!=word || (y.getDimSize(0)!=1 && y.getDimSize(0)!=count))) ||
       !(x.getElementType().isF32() || x.getElementType().isBF16()) || x.getDimSize(1)!=word || count<1 ||
       count>kVxmResidentMaxCount || z.getDimSize(0)!=(reduce?1:count) ||
       z.getDimSize(1)!=word || !(z.getElementType().isF32() || z.getElementType().isBF16()) ||
       sl!=hw::kTileRows || target.streams().streams_per_direction!=32)
        return first.emitError("invalid NVX2 planar row geometry ") << x << " " << y << " " << z
           << " lhs " << lhs.both << "/" << lhs.west << " rhs " << rhs.both << "/" << rhs.west << " dst " << out.both << "/" << out.west << " access " << bool(out.access);
    const bool products=first->getParentOfType<mlir::func::FuncOp>()->hasAttr("ftlpu.column_products");
    const bool pair=products && ops.size()==3;
    llvm::SmallVector<Storage> ports{lhs};
    llvm::SmallVector<mlir::RankedTensorType> types{x};
    if(binary) {ports.push_back(rhs);types.push_back(y);}
    if(products) {
        if(!binary || reduce || (!pair && ops.size()!=2) ||
           first.getKind()!="multiply" || !z.getElementType().isBF16() ||
           !x.getElementType().isBF16() || x!=z || y.getShape()!=x.getShape() ||
           last.getLhs()!=first.getResult() || !first.getResult().hasOneUse() ||
           !llvm::all_of(ops,[](auto step){return !step.getReduce() && !step.getUseImmediate();}))
            return first.emitError("invalid column product DAG");
        auto next=ops[1];
        auto fn=first->getParentOfType<mlir::func::FuncOp>();
        if(fn.getNumArguments()!=(pair?4:3) || fn.getArgument(0)!=first.getLhs() ||
           fn.getArgument(1)!=first.getRhs() || fn.getArgument(pair?3:2)!=next.getRhs() ||
           (pair && fn.getArgument(2)!=next.getLhs()))
            return first.emitError("invalid column product port order");
        if(pair ? (last.getKind()!="add" || next.getKind()!="multiply" ||
                    last.getRhs()!=next.getResult() || !next.getResult().hasOneUse() ||
                    next.getResult().getType()!=z || first.getResult().getType()!=z ||
                    y!=z || next.getLhs().getType()!=z || next.getRhs().getType()!=z)
                : (last.getKind()!="multiply" || !first.getResult().getType().getElementType().isF32() ||
                    !y.getElementType().isF32() || !last.getRhs().getType().getElementType().isF32() ||
                    last.getRhs().getType().getDimSize(0)!=1 ||
                    last.getRhs().getType().getDimSize(1)!=word))
            return last.emitError("incompatible column product boundary");
        for(int port=pair?0:1;port<2;++port) {
            auto v=next->getOperand(port);
            auto placement=next->getAttrOfType<mlir::DictionaryAttr>(
                port?"ftlpu.vector_rhs_placement":"ftlpu.vector_lhs_placement");
            if(!placement || !llvm::isa<mlir::BlockArgument>(v))
                return next.emitError("missing product input");
            auto st=storageOf(placement);
            if(!st.both || st.tokenPartition)return next.emitError("product requires mirrored input");
            ports.push_back(st);
            types.push_back(llvm::cast<mlir::RankedTensorType>(v.getType()));
        }
    }
    const auto streamPair=[&](unsigned port)->unsigned {
        return port<2 ? 2*port : 8+2*(port-2);
    };
    // As with resident streams, keep a complete macro refill before
    // the earliest MEM request. Both ports reach the column together.
    int64_t arrival=sample;
    if(first->getParentOfType<mlir::func::FuncOp>()->hasAttr("ftlpu.column_compact_issue")) {
        constexpr int64_t refill=hw::kIcuFetchLatencyCycles+
            hw::kIcuMacroReservoirWords*hw::kIcuMacroImemRequestInitiationIntervalCycles+
            hw::kIcuMacroAdmissionLookahead;
        arrival=4;
        for(unsigned port=0;port<ports.size();++port) {
            const int planes=types[port].getElementType().isF32()?4:2;
            for(int i=0;i<planes;++i) {
                auto hop=target.transport_latency(target::StreamEndpoint::Mem,
                    target::StreamEndpoint::VxmInput,target::StreamDirection::West,ports[port].slice+i);
                if(!hop) return first.emitError("missing NVX2 row input route");
                arrival=std::max<int64_t>(arrival,refill+*hop);
            }
        }
    }
    ColumnChain chain(arrival,true);
    const Input a{S::Stream,0,x.getElementType().isF32()?F::Fp32:F::Bf16};
    const Input b{S::Stream,2,y.getElementType().isF32()?F::Fp32:F::Bf16};
    llvm::DenseMap<mlir::Value,Input> available;
    unsigned col=0;
    Input value=a;
    mlir::Value prior=first.getLhs();
    if(products) {
        value=chain.step(col++,Op::Multiply,a,b,pair?F::Bf16:F::Fp32);
        Input c{S::Stream,streamPair(2),pair?F::Bf16:F::Fp32};
        if(pair) {
            Input d{S::Stream,streamPair(3),F::Bf16};
            auto other=chain.step(col++,Op::Multiply,c,d,F::Bf16);
            value=chain.step(col++,Op::Add,value,other,F::Bf16);
        } else value=chain.step(col++,Op::Multiply,value,c,F::Bf16);
    } else for(auto step:ops) {
        if(step.getLhs()!=prior || (step!=last && (step.getReduce() ||
                !step.getResult().getType().getElementType().isF32())) ||
           (step.getReduce() && !reduce))
            return step.emitError("invalid NVX2 row chain");
        auto kind=step.getKind();
        Op op;
        if(kind=="multiply") op=Op::Multiply;
        else if(kind=="subtract") op=Op::Subtract;
        else if(kind=="add") op=Op::Add;
        else if(kind=="rsqrt") {
            while(col%4!=3) ++col;
            op=Op::Special1;
        } else if(kind=="exp" || kind=="reciprocal") {
            while(col%4!=(kind=="exp"?1u:3u)) ++col;
            op=Op::Special0;
        } else return step.emitError("unsupported NVX2 row operation");
        Input other{};
        if(ftlpu::vxm_column_binary(op)) {
            if(step.getUseImmediate()) other=chain.constant(step.getImmediate().convertToFloat());
            else if(step.getRhs()==prior) other=value;
            else if(step.getRhs()==first.getLhs()) other=a;
            else if(binary && step.getRhs()==first.getRhs()) other=b;
            else if(auto it=available.find(step.getRhs());it!=available.end())other=it->second;
            else return step.emitError("unbound NVX2 operand");
        }
        if(col>=14) return step.emitError("NVX2 row column capacity");
        value=chain.step(col++,op,value,other,
            step.getResult().getType().getElementType().isBF16()?F::Bf16:F::Fp32);
        prior=step.getResult();
        available[prior]=value;
    }
    auto preReduction=value;
    if(reduce) {
        auto kind=last->getAttrOfType<mlir::StringAttr>("reduction_kind");
        if(!kind || (kind.getValue()!="max" && kind.getValue()!="add") || value.format!=F::Fp32)
            return last.emitError("unsupported NVX2 time reduction");
        auto result=chain.step(col,kind.getValue()=="max"?Op::Max:Op::Add,value);
        chain.plan.columns[col].rhs=result;
        value=result;
        ++col;
    }
    auto &west=chain.plan.columns[value.index];
    west.emit=true;
    auto mirror=reduce ? chain.step(col,west.op,preReduction) :
                         chain.step(col,Op::Bypass,value,{},value.format);
    auto &east=chain.plan.columns[col];
    if(reduce) east.rhs=mirror;
    east.output_pair=4;
    const auto cmd=chain.finish(mirror,count);
    const auto end=ftlpu::vxm_column_last_result(*cmd.columns,count,1);
    emitResidentDomain(r,first.getLoc(),cmd,1,end+sl+1);
    using E=target::StreamEndpoint;
    using D=target::StreamDirection;
    for(unsigned port=0;port<ports.size();++port) {
        const auto &in=ports[port];
        const int64_t rows=types[port].getDimSize(0);
        auto view=in.access.value_or(analysis::PlanarReadPlan{rows,1,0,rows,1,0,rows});
        if(in.broadcastRowRepeat || view.rowChunk<=0 || rows%view.rowChunk || (rows>1 && view.rowStride!=1))
            return first.emitError("NVX2 rows require contiguous groups or a broadcast row");
        for(int plane=0;plane<(types[port].getElementType().isF32()?4:2);++plane) {
            auto slice=in.slice+plane;
            auto hop=target.transport_latency(E::Mem,E::VxmInput,D::West,slice).value();
            direct_domain_detail::emitMemDomain(r,first.getLoc(),target,arrival-hop,slice+(port>=2?slices:0),
                "read",in.base+view.offset,32+2*streamPair(port)+plane,rows==1?count:view.rowChunk,
                1,rows==1?0:1,rows/view.rowChunk,rows==view.rowChunk?1:view.rowChunk,
                rows==view.rowChunk?0:view.groupStride,1,1,0,-1,in.bank);
        }
    }
    for(int side=0;side<2;++side) {
        auto at=vxm_column_result(side?west:east)+(reduce?count-1:0);
        for(int plane=0;plane<(z.getElementType().isF32()?4:2);++plane) {
            auto slice=out.slice+plane;
            auto hop=target.transport_latency(E::VxmResult,E::Mem,D::East,slice).value();
            direct_domain_detail::emitMemDomain(r,first.getLoc(),target,at+hop,side*slices+slice,
                "write",out.base,(side?0:8)+plane,reduce?1:count,1,1,1,1,0,1,1,0,-1,out.bank);
        }
    }
    return mlir::success();
}
