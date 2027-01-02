// This file is included inside the schedule emitter's private namespace.
// Each operand has a fixed sampling edge. Targets without delay storage
// must sample directly on arrival. Hardware validation checks LUTs as well.
struct ColumnChain {
    using Input=ftlpu::VxmColumnInput;
    using Source=ftlpu::VxmColumnSource;
    using F=rtl::Format;
    using Op=rtl::VxmOperation;
    VxmColumnProgram plan{};
    unsigned sample;
    unsigned spacing=1;

    bool pipelined;
    bool sampleAtIssue=false;
    explicit ColumnChain(unsigned at,bool pipeline) : sample(at),pipelined(pipeline) {}
    Input external(unsigned index) const { return {Source::Stream,index,F::Bf16}; }
    Input constant(float f) const {
        return {Source::Immediate,0,F::Fp32,std::bit_cast<uint32_t>(f)};
    }
    Input step(unsigned col,Op op,Input a,Input b={},F output=F::Fp32,
               unsigned function=4) {
        auto &c=plan.columns.at(col);
        if(c.active) throw std::invalid_argument("duplicate physical VXM column");
        c.active=true;
        c.op=op;
#ifdef FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL
        if(op>=Op::Special0) {
            c.special_function=function==ftlpu::VxmColumn::implicit_function
                ? ftlpu::vxm_column_lut(col,op) : function;
            c.op=Op::Special0;
        }
#else
        (void)function;
#endif
        c.output=output;
        // With no input delay, stagger the root reads at the same pitch
        // as the chain, so every fan-in meets on its physical edge.
        c.issue=sample+1+(sampleAtIssue ? col : 0);
        for(auto arg:{a,b}) if(arg.source==Source::Column) {
            auto &producer=plan.columns.at(arg.index);
            if(!producer.active)throw std::invalid_argument("missing VXM column producer");
            c.issue=std::max(c.issue,vxm_column_result(producer)+vxm_column_distance(arg.index,col));
        }
        for(auto *arg:{&a,&b}) if(!sampleAtIssue && arg->source==Source::Stream) arg->delay=c.issue-1-sample;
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
        validate_vxm_candidate(cmd);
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

// Sample Gate once for both roots. The 15-to-0 wire contributes fifteen
// hops. Multiplying by -1 instead of negating adds exactly the missing
// cycle to the two seven-cycle special-function retirement offsets.
VxmCommand returnedGateProduct(unsigned count,unsigned sample,unsigned group) {
    using O=ColumnChain::Op;
    using F=ColumnChain::F;
    ColumnChain chain(sample,true);
    chain.plan.first_column=15;
    auto gate=chain.external(group);
    auto original=chain.step(15,O::Bypass,gate);
    auto neg=chain.step(0,O::Multiply,gate,chain.constant(-1.f));
    chain.sampleAtIssue=true;
    auto exp=chain.step(1,O::Special0,neg);
    auto denom=chain.step(2,O::Add,exp,chain.constant(1.f));
    auto inv=chain.step(3,O::Special0,denom);
    auto product=chain.step(4,O::Multiply,original,inv);
    auto silu=chain.step(5,O::Add,product,chain.constant(0.f),F::Bf16);
    auto out=chain.step(6,O::Multiply,silu,chain.external(group+1),F::Bf16);
    return chain.finish(out,count);
}

// On a target with no operand delay, a forwarded word must be used on
// arrival. Materialize t and r on real FP32 ports between two row sweeps.
// Bypass distributes one sample. Multiplication by +1 aligns the other
// branch with an actual multiplier stage, without extra SR residence.
mlir::LogicalResult emitSingleHopGateProduct(mlir::IRRewriter &r,stream::VxmOp op,
        const target::LPUTargetModel &target,Storage lhs,Storage rhs,Storage out,
        unsigned groupIn,int64_t rows,int64_t sample,int64_t refill) {
    using O=ColumnChain::Op;
    using F=ColumnChain::F;
    using S=ColumnChain::Source;
    using E=target::StreamEndpoint;
    using D=target::StreamDirection;
    auto fn=op->getParentOfType<mlir::func::FuncOp>();
    auto homes=fn->getAttrOfType<mlir::ArrayAttr>("ftlpu.column_gate_scratch");
    const bool simple=fn->hasAttr("ftlpu.simple_swiglu");
    if(!homes || homes.size()!=(simple?1u:2u) || !fn->hasAttr("ftlpu.pipelined_columns") ||
       (simple && !fn->hasAttrOfType<mlir::UnitAttr>("ftlpu.simple_swiglu")))
        return op.emitError("invalid single-hop SwiGLU scratch or column mode");
    const int64_t slices=target.memory().slices_per_hemisphere;
    const int64_t group=target.streams().mem_slices_per_register_group;
    const int64_t sl=target.throughput().tile_rows;
    const auto loc=op.getLoc();
    // East and west products share SR 32..35, 48..51 and 52..55.
    // Switching the seed side avoids the active MXM return buses.
    const unsigned gate=groupIn, up=gate+1;
    const unsigned seedPair=groupIn ? 0 : 8;
    ColumnChain first(sample,true), next(sample,true);
    next.sampleAtIssue=true;
    ColumnChain::Input firstOut, secondOut;
    unsigned carryOut[2]{}, carryIn[2]{}, gateColumn=0;
    if(simple) {
        // No delay storage or fan-out skew. Re-read the gate in the
        // second sweep and retain the signed-zero fixup before rounding.
        auto neg=first.step(0,O::Negate,first.external(gate));
        auto exp=first.step(1,O::Special0,neg);
        auto d=first.step(2,O::Add,exp,first.constant(1.f));
        firstOut=first.step(3,O::Special0,d);
        carryOut[0]=firstOut.index;
        auto product=next.step(0,O::Multiply,next.external(gate),{S::Stream,10,F::Fp32});
        auto silu=next.step(1,O::Add,product,next.constant(0.f),F::Bf16);
        secondOut=next.step(2,O::Multiply,silu,next.external(up),F::Bf16);
    } else {
        auto x=first.step(0,O::Bypass,first.external(gate));
        auto neg=first.step(1,O::Negate,x);
        auto mag=first.step(2,O::Max,neg,x);
        auto arg=first.step(3,O::Multiply,mag,first.constant(-0.5f));
#ifdef FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL
        // No fixed EXP / reciprocal slots on this NVX3 profile. The
        // consumer offsets below are derived from actual retirements.
        constexpr unsigned expCol=4, reciprocalCol=7;
#else
        constexpr unsigned expCol=5, reciprocalCol=11;
#endif
        auto h=first.step(expCol,O::Special0,arg,{},F::Fp32,0);
        auto t=first.step(expCol+1,O::Multiply,h,h);
        auto d=first.step(expCol+2,O::Add,t,first.constant(1.f));
        auto reciprocal=first.step(reciprocalCol,O::Special0,d,{},F::Fp32,1);
        first.plan.columns[t.index].emit=true;
        first.plan.columns[reciprocal.index].output_pair=groupIn ? 4 : 2;
        auto one=next.constant(1.f);
        auto u=next.step(0,O::Bypass,{S::Stream,10,F::Fp32});
        auto y=next.step(1,O::Bypass,next.external(gate));
        auto seed=next.step(2,O::Bypass,{S::Stream,seedPair,F::Fp32});
        auto denom=next.step(3,O::Add,u,one);
        auto xt=next.step(4,O::Multiply,y,u);
        auto copyX=next.step(5,O::Multiply,y,one);
        auto dr=next.step(6,O::Multiply,seed,denom);
        auto copyR=next.step(7,O::Multiply,seed,one);
        auto n=next.step(8,O::Max,xt,copyX);
        auto error=next.step(9,O::Subtract,next.constant(2.f),dr);
        auto inv=next.step(10,O::Multiply,error,copyR);
        auto copyN=next.step(11,O::Multiply,n,one);
        auto product=next.step(12,O::Multiply,copyN,inv);
        auto silu=next.step(13,O::Add,product,next.constant(0.f),F::Bf16);
        auto result=next.step(14,O::Multiply,silu,next.external(up),F::Bf16);
        firstOut=reciprocal;
        secondOut=result;
        gateColumn=y.index;
        carryOut[0]=t.index;
        carryOut[1]=reciprocal.index;
        carryIn[0]=u.index;
        carryIn[1]=seed.index;
    }
    auto pass1=first.finish(firstOut,rows);
    auto pass2=next.finish(secondOut,rows);
    auto span=[&](const auto &cmd)->int64_t{
        return vxm_column_last_result(*cmd.columns,rows,1)+sl+1;
    };
    auto read=[&](Storage in,int64_t pair,int64_t at) {
        auto view=in.access.value_or(analysis::PlanarReadPlan{rows,1,0,rows,1,0,rows});
        if(view.rowChunk<=0 || rows%view.rowChunk || view.rowStride!=1)
            throw std::invalid_argument("unsupported single-hop input view");
        for(int64_t b=0;b<2;++b) {
            auto hop=target.transport_latency(E::Mem,E::VxmInput,D::West,in.slice+b).value();
            direct_domain_detail::emitMemDomain(r,loc,target,at-hop,in.slice+b+(groupIn?slices:0),
                "read",in.base+view.offset,32+2*pair+b,view.rowChunk,1,1,
                rows/view.rowChunk,view.rowChunk,view.groupStride,1,1,0,-1,in.bank);
        }
    };
    emitResidentDomain(r,loc,pass1,1,span(pass1));
    read(lhs,gate,sample);
    int64_t begin=span(pass1)+refill;
    for(unsigned j=0;j<homes.size();++j) {
        const bool east=j && groupIn;
        auto home=llvm::dyn_cast<mlir::DictionaryAttr>(homes[j]);
      if(!home || !home.getAs<mlir::StringAttr>("hemisphere") ||
         !home.getAs<mlir::ArrayAttr>("slices") ||
           home.getAs<mlir::ArrayAttr>("slices").size()!=4 ||
           home.getAs<mlir::StringAttr>("hemisphere").getValue()!=(east?"east":"west"))
            return op.emitError("invalid single-hop FP32 scratch");
        auto where=storageOf(home);
        const auto &producer=first.plan.columns[carryOut[j]];
        for(int64_t b=0;b<4;++b) {
            int64_t id=llvm::cast<mlir::IntegerAttr>(home.getAs<mlir::ArrayAttr>("slices")[b]).getInt();
            auto wr=vxm_column_result(producer)+target.transport_latency(E::VxmResult,E::Mem,D::East,id).value();
            auto hop=target.transport_latency(E::Mem,E::VxmInput,D::West,id).value();
            auto rd=begin+next.plan.columns[carryIn[j]].issue-1-hop;
            if(rd<wr+rows+sl-1+refill)return op.emitError("short single-hop scratch turnaround");
            const auto physical=(east?0:slices)+id;
            direct_domain_detail::emitMemDomain(r,loc,target,wr,physical,
                "write",where.base,2*producer.output_pair+b,rows,1,1,1,1,0,1,1,0,-1,where.bank);
            direct_domain_detail::emitMemDomain(r,loc,target,rd,physical,
                "read",where.base,32+2*(j?seedPair:10)+b,rows,1,1,1,1,0,1,1,0,-1,where.bank);
        }
    }
    emitResidentDomain(r,loc,pass2,1,span(pass2),begin);
    read(lhs,gate,begin+next.plan.columns[gateColumn].issue-1);
    read(rhs,up,begin+next.plan.columns[secondOut.index].issue-1);
    int64_t ready=begin+span(pass2);
    for(int64_t b=0;b<2;++b) {
        const auto id=out.slice+b;
        const int64_t wr=begin+vxm_column_result(next.plan.columns[secondOut.index])+
            target.transport_latency(E::VxmResult,E::Mem,D::East,id).value();
        direct_domain_detail::emitMemDomain(r,loc,target,wr,slices+id,
            "write",out.base,b,rows,1,1,1,1,0,1,1,0,-1,out.bank);
        ready=std::max(ready,wr+rows+sl+refill);
    }
    for(int64_t b=0;b<2;++b) {
        auto id=out.slice+b;
        direct_domain_detail::emitMemDomain(r,loc,target,ready,slices+id,
            "read",out.base,52+b,rows,1,1,1,1,0,1,1,0,-1,out.bank);
        direct_domain_detail::emitMemDomain(r,loc,target,ready+2*(id/group)+2,id,
            "write",out.base,20+b,rows,1,1,1,1,0,1,1,0,-1,out.bank);
    }
    return mlir::success();
}

mlir::LogicalResult emitColumnGateProduct(mlir::IRRewriter &r,stream::VxmOp op,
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
        !lhs.access && !rhs.access &&
        (rows==target.memory().bytes_per_word ||
         (rows>target.memory().bytes_per_word && rows<=2*target.memory().bytes_per_word &&
          rows%8==0 && 2*rows<=target.memory().sram_depth_rows &&
          op.getLhs().getType().getDimSize(1)==target.memory().bytes_per_word)) &&
        op->getParentOfType<mlir::func::FuncOp>()->hasAttr("ftlpu.pipelined_columns");
    if(rows<1 || rows>kVxmResidentMaxCount || !out.both || (!local && (!lhs.both || !rhs.both)) ||
       out.tokenPartition || lhs.tokenPartition || rhs.tokenPartition || out.access ||
       lhs.broadcastRowRepeat || rhs.broadcastRowRepeat || group<=0 ||
       target.streams().streams_per_direction!=32 || sl!=hw::kTileRows)
        return op.emitError("VXM columns require a mirrored BF16 word per row");
    const unsigned inputGroup=local && lhs.west ? 8 : 0;
    auto fn=op->getParentOfType<mlir::func::FuncOp>();
    const bool gateReturn=fn->hasAttr("ftlpu.gate_return");
    if(gateReturn && (ftlpu::kVxmColumnMaxDelay!=0 ||
                      !fn->hasAttrOfType<mlir::UnitAttr>("ftlpu.gate_return") ||
                      !fn->hasAttrOfType<mlir::UnitAttr>("ftlpu.simple_swiglu") ||
                      !fn->hasAttrOfType<mlir::UnitAttr>("ftlpu.pipelined_columns") ||
                      fn->hasAttr("ftlpu.column_gate_scratch")))
        return op.emitError("invalid single-hop Gate return contract");
    if(ftlpu::kVxmColumnMaxDelay==0 && !gateReturn)
        return emitSingleHopGateProduct(r,op,target,lhs,rhs,out,inputGroup,rows,sample,refill);
    const auto command=gateReturn ? returnedGateProduct(rows,sample,inputGroup) :
        stableGateProduct(rows,sample,fn->hasAttrOfType<mlir::UnitAttr>("ftlpu.pipelined_columns"),inputGroup);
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
            const int64_t arrival=gateReturn && operand ? command.columns->columns[6].issue-1 : sample;
            direct_domain_detail::emitMemDomain(r,loc,target,arrival-hop,in.slice+b+(inputGroup?slices:0),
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
        llvm::ArrayRef<stream::VxmOp> ops,const target::LPUTargetModel &target,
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
    // A unary full-word FP32 column samples only E, never its mirror.
    const bool eastScore=!binary && !lhs.west && !lhs.access && count==word &&
                         x.getElementType().isF32() && ops.size()==1 && first.getUseImmediate();
    // A score panel may be owned by either native MXM hemisphere.
    // Every byte travels on that side's local MEM-to-column route.
    const bool singleScore=first->getParentOfType<mlir::func::FuncOp>()
        ->hasAttrOfType<mlir::UnitAttr>("ftlpu.single_score_input");
    if(singleScore && (ops.size()!=1 || binary || lhs.both || lhs.access || lhs.broadcastRowRepeat ||
       count>word || first.getReduce() || !first.getUseImmediate() || first.getKind()!="multiply" ||
       first.getLhs()!=first.getRhs() || !x.getElementType().isF32() || x!=z))
        return first.emitError("invalid NVX3 single-owner score input");
    const bool westScore=singleScore && lhs.west;
    const bool oneSide=first->getParentOfType<mlir::func::FuncOp>()->hasAttrOfType<mlir::UnitAttr>("ftlpu.column_affine") &&
        !first->getParentOfType<mlir::func::FuncOp>()->hasAttr("ftlpu.channel_affine");
    if((!lhs.both && !eastScore && !singleScore && !oneSide) || !out.both || lhs.tokenPartition || out.tokenPartition || out.access ||
       (binary && ((!rhs.both && !oneSide) || rhs.tokenPartition || !(y.getElementType().isF32() || y.getElementType().isBF16()) ||
           y.getDimSize(1)!=word || (y.getDimSize(0)!=1 && y.getDimSize(0)!=count))) ||
       !(x.getElementType().isF32() || x.getElementType().isBF16()) || x.getDimSize(1)!=word || count<1 ||
       count>kVxmResidentMaxCount || z.getDimSize(0)!=(reduce?1:count) ||
       z.getDimSize(1)!=word || !(z.getElementType().isF32() || z.getElementType().isBF16()) ||
       sl!=hw::kTileRows || target.streams().streams_per_direction!=32)
        return first.emitError("invalid NVX3 planar row geometry ") << x << " " << y << " " << z
           << " lhs " << lhs.both << "/" << lhs.west << " rhs " << rhs.both << "/" << rhs.west << " dst " << out.both << "/" << out.west << " access " << bool(out.access);
    const bool products=first->getParentOfType<mlir::func::FuncOp>()->hasAttr("ftlpu.column_products");
    auto function=first->getParentOfType<mlir::func::FuncOp>();
    const bool affine=function->hasAttrOfType<mlir::UnitAttr>("ftlpu.column_affine");
    const bool narrow=affine && first.getKind()=="cast";
    const bool pair=products && !affine && ops.size()==3;
    llvm::SmallVector<Storage> ports{lhs};
    llvm::SmallVector<mlir::RankedTensorType> types{x};
    if(binary) {ports.push_back(rhs);types.push_back(y);}
    const bool normalized=function->hasAttrOfType<mlir::UnitAttr>("ftlpu.channel_affine");
    const bool ordered=function->hasAttrOfType<mlir::UnitAttr>("ftlpu.column_adds");
    if(ordered) {
        if(products || normalized || affine || !binary || reduce || x!=y || x!=z ||
           !x.getElementType().isF32() || count!=1 || ops.size()<2 || ops.size()>4 ||
           function.getNumArguments()!=ops.size()+1)
            return first.emitError("invalid ordered FP32 sum signature");
        mlir::Value prior=function.getArgument(0);
        for(unsigned j=0;j<ops.size();++j) {
            auto op=ops[j];
            if(op.getKind()!="add" || op.getReduce() || op.getUseImmediate() ||
               op.getLhs()!=prior || op.getRhs()!=function.getArgument(j+1) ||
               op.getRhs().getType()!=x || op.getResult().getType()!=x ||
               !op.getResult().hasOneUse())
                return op.emitError("ordered sum operand or format mismatch");
            prior=op.getResult();
            if(!j)continue;
            auto p=op->getAttrOfType<mlir::DictionaryAttr>("ftlpu.vector_rhs_placement");
            if(!p)return op.emitError("missing ordered sum operand");
            auto st=storageOf(p);
            if(!st.both || st.tokenPartition)return op.emitError("expected mirrored addend");
            ports.push_back(st);
            types.push_back(x);
        }
    } else if(normalized) {
        if(!affine || !products || !binary || reduce || narrow || ops.size()!=4 ||
           function.getNumArguments()!=5 || x!=z || !z.getElementType().isBF16() ||
           !(y.getElementType().isF32() || y.getElementType().isBF16()) || y.getDimSize(0)!=1 ||
           function.getArgument(0)!=first.getLhs() || function.getArgument(1)!=first.getRhs())
            return first.emitError("invalid normalized column signature");
        for(unsigned j=0;j<ops.size();++j) {
            auto op=ops[j];
            if(op.getKind()!=(j==3?"add":"multiply") || op.getReduce() ||
               op.getUseImmediate() || !op.getResult().hasOneUse() ||
               op.getResult().getType().getShape()!=z.getShape() ||
               (j ? op.getResult().getType()!=z : !op.getResult().getType().getElementType().isF32()))
                return op.emitError("invalid normalized affine rounding boundary");
            if(!j)continue;
            bool left=j==3 && op.getRhs()==ops[j-1]->getResult(0);
            auto v=op->getOperand(left?0:1);
            auto t=llvm::cast<mlir::RankedTensorType>(v.getType());
            auto p=op->getAttrOfType<mlir::DictionaryAttr>(
                left?"ftlpu.vector_lhs_placement":"ftlpu.vector_rhs_placement");
            if(v!=function.getArgument(j+1) || !p ||
               op->getOperand(left?1:0)!=ops[j-1]->getResult(0) ||
               (j==1 ? t!=first.getResult().getType() : t!=z))
                return op.emitError("invalid normalized affine operand");
            auto st=storageOf(p);
            if(!st.both || st.tokenPartition)return op.emitError("expected planar channel input");
            ports.push_back(st);
            types.push_back(t);
        }
    } else if(affine) {
        // Real multiplicand, scale/gate, and addend. All external ports
        // are sampled only on the edge that executes the instruction.
        if(!products || reduce || ops.size()!=(narrow?3u:2u) || function.getNumArguments()!=3 ||
           z.getShape()!=x.getShape() || !z.getElementType().isBF16() ||
           (narrow?!x.getElementType().isF32():x!=z) || function.getArgument(0)!=first.getLhs() ||
           !llvm::all_of(ops,[&](auto op){return !op.getReduce() && op.getResult().getType()==z &&
                                                    op.getResult().hasOneUse();}))
            return first.emitError("invalid affine column operands");
        auto mul=ops[ops.size()-2];
        const bool left=last.getLhs()==mul.getResult();
        if(last.getKind()!="add" || last.getUseImmediate() ||
           (left?last.getRhs():last.getLhs())!=function.getArgument(2) ||
           mul.getKind()!="multiply" || mul.getUseImmediate() ||
           (narrow ? (!first.getUseImmediate() || first.getLhs()!=first.getRhs() ||
                      mul.getRhs()!=first.getResult() || mul.getLhs()!=function.getArgument(1))
                   : (mul.getRhs()!=function.getArgument(1) || !binary)))
            return first.emitError("invalid affine column DAG");
        auto append=[&](stream::VxmOp op,bool right)->mlir::LogicalResult {
            auto placement=op->getAttrOfType<mlir::DictionaryAttr>(
                right?"ftlpu.vector_rhs_placement":"ftlpu.vector_lhs_placement");
            if(!placement || op->getOperand(right?1:0).getType()!=z)
                return op.emitError("missing affine operand placement");
            auto st=storageOf(placement);
            // The final skip addend is sampled on stream pair 8 (west).
            // Packing may switch hemispheres only for mirrored operands.
            if(st.tokenPartition || (!st.both && !(narrow && op==last && st.west)))
                return op.emitError("inaccessible affine input");
            ports.push_back(st);
            types.push_back(z);
            return mlir::success();
        };
        if((narrow && mlir::failed(append(mul,false))) || mlir::failed(append(last,left)))
            return mlir::failure();
    } else if(products) {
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
    // A scalar reused after a LUT is read from the opposite physical
    // replica. It has a separate queue and samples on its own issue edge.
    bool mirrorNormInput=false;
    const auto streamPair=[&](unsigned port)->unsigned {
        // The two simultaneous FIFO captures use outward pairs 16/18
        // and the mirrored return uses 28/30. Keep the scalar FP32 chain
        // on the mirrored readers between those routes. The third addend
        // uses the east copy on pair 6, avoiding the FIFO input on 16.
        if(ordered && port==2)return 6;
        if((westScore && port==0) || (mirrorNormInput && port==1))return 8;
        if(oneSide && port<2 && port<ports.size() && !ports[port].both && ports[port].west)
            return port==0 ? 12 : 10;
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
        // Give channels with a narrow gain a common sample edge. This lets
        // the frame packer share the FP32 factor across independent columns.
        if(normalized && y.getElementType().isBF16()) {
            for(int64_t slice=0;slice<slices;++slice) {
                const auto hop=target.transport_latency(target::StreamEndpoint::Mem,
                    target::StreamEndpoint::VxmInput,target::StreamDirection::West,slice);
                if(hop)arrival=std::max<int64_t>(arrival,refill+*hop);
            }
        }
        for(unsigned port=0;port<ports.size();++port) {
            const int planes=types[port].getElementType().isF32()?4:2;
            for(int i=0;i<planes;++i) {
                auto hop=target.transport_latency(target::StreamEndpoint::Mem,
                    target::StreamEndpoint::VxmInput,target::StreamDirection::West,ports[port].slice+i);
                if(!hop) return first.emitError("missing NVX3 row input route");
                arrival=std::max<int64_t>(arrival,refill+*hop);
            }
        }
    }
    ColumnChain chain(arrival,true);
#ifdef FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL
    // Each column is one physical hop away from its neighbour. In the
    // two-product rotary chain the second BF16 pair must arrive one
    // tick later for both rounded products to meet at the adder.
    chain.sampleAtIssue=true;
#endif
    const Input a{S::Stream,static_cast<uint8_t>(streamPair(0)),x.getElementType().isF32()?F::Fp32:F::Bf16};
    const Input b{S::Stream,static_cast<uint8_t>(streamPair(1)),y.getElementType().isF32()?F::Fp32:F::Bf16};
    llvm::DenseMap<mlir::Value,Input> available;
    unsigned col=0;
    Input value=a;
    mlir::Value prior=first.getLhs();
    if(ordered) {
        for(unsigned j=1;j<ports.size();++j)
            value=chain.step(col++,Op::Add,value,Input{S::Stream,streamPair(j),F::Fp32});
    } else if(normalized) {
        Input factor{S::Stream,streamPair(2),F::Fp32};
        Input scale{S::Stream,streamPair(3),F::Bf16};
        Input shift{S::Stream,streamPair(4),F::Bf16};
        value=chain.step(col++,Op::Multiply,a,b);
        value=chain.step(col++,Op::Multiply,value,factor,F::Bf16);
        value=chain.step(col++,Op::Multiply,value,scale,F::Bf16);
        value=last.getLhs()==ops[2]->getResult(0)?
            chain.step(col++,Op::Add,value,shift,F::Bf16):
            chain.step(col++,Op::Add,shift,value,F::Bf16);
    } else if(affine) {
        // A BF16 column result is rounded before it becomes the
        // downstream FP32 operand. This must not become a fused FMA.
        Input scale{S::Stream,streamPair(1),F::Bf16};
        Input addend{S::Stream,streamPair(2),F::Bf16};
        if(narrow)value=chain.step(col++,Op::Bypass,a,{},F::Bf16);
        value=narrow?chain.step(col++,Op::Multiply,scale,value,F::Bf16):
                     chain.step(col++,Op::Multiply,value,scale,F::Bf16);
        const bool productFirst=last.getLhs()==ops[ops.size()-2]->getResult(0);
        value=productFirst?chain.step(col++,Op::Add,value,addend,F::Bf16):
                           chain.step(col++,Op::Add,addend,value,F::Bf16);
    } else if(products) {
        value=chain.step(col++,Op::Multiply,a,b,pair?F::Bf16:F::Fp32);
        Input c{S::Stream,streamPair(2),pair?F::Bf16:F::Fp32};
        if(pair) {
            Input d{S::Stream,streamPair(3),F::Bf16};
            auto other=chain.step(col++,Op::Multiply,c,d,F::Bf16);
            value=chain.step(col++,Op::Add,value,other,F::Bf16);
        } else value=chain.step(col++,Op::Multiply,value,c,F::Bf16);
    #include "StrictColumnRmsNorm.inc"
    #include "StrictColumnReciprocal.inc"
    } else for(auto step:ops) {
        if(step.getLhs()!=prior || (step!=last && (step.getReduce() ||
                !step.getResult().getType().getElementType().isF32())) ||
           (step.getReduce() && !reduce))
            return step.emitError("invalid NVX3 row chain");
        auto kind=step.getKind();
        Op op;
        unsigned function=4;
        if(kind=="multiply") op=Op::Multiply;
        else if(kind=="subtract") op=Op::Subtract;
        else if(kind=="add") op=Op::Add;
        else if(kind=="exp" || kind=="reciprocal" || kind=="rsqrt" || kind=="log") {
            function=kind=="exp"?0u:kind=="reciprocal"?1u:kind=="rsqrt"?2u:3u;
#ifdef FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL
            op=Op::Special0;
#else
            if(kind=="log")return step.emitError("unsupported NVX3 row operation");
            while(col%4!=(function==0?1u:3u)) ++col;
            op=function==2?Op::Special1:Op::Special0;
#endif
        } else return step.emitError("unsupported NVX3 row operation");
        Input other{};
        if(ftlpu::vxm_column_binary(op)) {
            if(step.getUseImmediate()) other=chain.constant(step.getImmediate().convertToFloat());
            else if(step.getRhs()==prior) other=value;
            else if(step.getRhs()==first.getLhs()) other=a;
            else if(binary && step.getRhs()==first.getRhs()) other=b;
            else if(auto it=available.find(step.getRhs());it!=available.end())other=it->second;
            else return step.emitError("unbound NVX3 operand");
        }
#ifdef FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL
        // One mirrored output, or two reduction columns, still need space.
        if(col >= (reduce ? 14u : 15u)) return step.emitError("NVX3 row column capacity");
#else
        if(col>=14) return step.emitError("NVX3 row column capacity");
#endif
        value=chain.step(col++,op,value,other,
            step.getResult().getType().getElementType().isBF16()?F::Bf16:F::Fp32,function);
        prior=step.getResult();
        available[prior]=value;
    }
    auto preReduction=value;
    if(reduce) {
        auto kind=last->getAttrOfType<mlir::StringAttr>("reduction_kind");
        if(!kind || (kind.getValue()!="max" && kind.getValue()!="add") || value.format!=F::Fp32)
            return last.emitError("unsupported NVX3 time reduction");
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
        int64_t sampleEdge=arrival;
#ifdef FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL
        // The encoder already rejects two different issue times on the
        // same physical input. Use those checked times for every plane.
        bool used=false;
        for(const auto &stage:cmd.columns->columns)if(stage.active)
            for(const auto &input:{stage.lhs,stage.rhs})
                if(input.source==S::Stream && input.index==streamPair(port)) {
                    const int64_t edge=stage.issue-1;
                    if(edge<arrival || (used && edge!=sampleEdge))
                        return first.emitError("incompatible column sampling edge");
                    used=true;
                    sampleEdge=edge;
                }
        if(!used)return first.emitError("unused column input route");
#endif
        const int64_t rows=types[port].getDimSize(0);
        auto view=in.access.value_or(analysis::PlanarReadPlan{rows,1,0,rows,1,0,rows});
        const auto cut=in.broadcastTailStart;
        const auto prefix=cut?cut:count;
        if((cut && (!in.broadcastRowRepeat || cut<0 || cut>=count)) ||
           (in.broadcastRowRepeat && (!affine || in.access || rows!=count || in.broadcastRowRepeat<0 ||
            prefix%in.broadcastRowRepeat || in.broadcastHeadBase!=0 || in.broadcastHeadStride!=1 ||
            (cut && (types[port].getElementType().isF32() ||
                     in.physicalRows!=prefix/in.broadcastRowRepeat+1)))))
            return first.emitError("invalid affine broadcast group");
        if(view.rowChunk<=0 || rows%view.rowChunk || (rows>1 && view.rowStride!=1))
            return first.emitError("NVX3 rows require contiguous groups or a broadcast row");
        for(int plane=0;plane<(types[port].getElementType().isF32()?4:2);++plane) {
            auto slice=in.slice+plane;
            auto hop=target.transport_latency(E::Mem,E::VxmInput,D::West,slice).value();
            const bool westInput=streamPair(port)>=8;
            if(in.broadcastRowRepeat) {
                const auto repeat=in.broadcastRowRepeat;
                direct_domain_detail::emitMemDomain(r,first.getLoc(),target,sampleEdge-hop,
                    slice+(westInput?slices:0),"read",in.base,32+2*streamPair(port)+plane,
                    repeat,1,0,prefix/repeat,repeat,1,1,1,0,-1,in.bank);
                // Admission of the second descriptor overlaps the long first
                // read. It starts at the next cycle on exactly the same port.
                if(cut)direct_domain_detail::emitMemDomain(r,first.getLoc(),target,sampleEdge-hop+cut,
                    slice+(westInput?slices:0),"read",in.base+prefix/repeat,32+2*streamPair(port)+plane,
                    count-cut,1,0,1,1,0,1,1,0,-1,in.bank);
                continue;
            }
            direct_domain_detail::emitMemDomain(r,first.getLoc(),target,sampleEdge-hop,
                slice+(westInput?slices:0),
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
