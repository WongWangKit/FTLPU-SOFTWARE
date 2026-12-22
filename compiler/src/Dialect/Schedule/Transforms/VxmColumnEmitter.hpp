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
