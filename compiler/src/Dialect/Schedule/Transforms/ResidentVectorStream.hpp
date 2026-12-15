void emitResidentDomain(mlir::IRRewriter& r, mlir::Location loc,
    const VxmCommand& command, int64_t columns, int64_t frame, int64_t cycle=0)
{
    validate_vxm_command(command);
    const auto &resident=command.resident;
    const auto &cfg=resident.config;
    mlir::OperationState state(loc,NativeVxmFramesOp::getOperationName());
    auto field=[&](llvm::StringRef name,int64_t n){state.addAttribute(name,r.getI64IntegerAttr(n));};
    field("cycle",cycle); field("frames",columns); field("frame_interval",frame);
    field("resident_count",resident.count); field("resident_interval",resident.interval);
    state.addAttribute(resident.accumulate?"accumulate":"output_each",r.getUnitAttr());
    field("global_word",cfg.global.encode());
    llvm::SmallVector<int32_t> words,immediates;
    unsigned mask=0,active=0;
    for(unsigned q=0;q<8;++q) {
        words.push_back(cfg.words[q]);
        immediates.push_back(command.immediate[q].value_or(0));
        if(command.immediate[q]) mask|=1u<<q;
        if(cfg.active[q]) active|=1u<<q;
    }
    field("active_mask",active); field("immediate_mask",mask);
    state.addAttribute("immediate_bits",r.getDenseI32ArrayAttr(immediates));
    state.addAttribute("local_words",r.getDenseI32ArrayAttr(words));
    r.create(state);
}

// One mirrored planar word per iteration. Resident control is shared by
// both chains. Only the last iteration retires the configuration.
mlir::LogicalResult emitResidentVectorStream(mlir::IRRewriter& r,
    llvm::ArrayRef<kernel::VectorAluOp> chain, const target::LPUTargetModel& target,
    Storage lhs, Storage rhs, Storage out, int64_t columns)
{
    auto op=chain.front(), tail=chain.back();
    const auto loc=op.getLoc();
    auto x=op.getLhs().getType(), y=op.getRhs().getType(), z=tail.getResult().getType();
    const int64_t rows=x.getDimSize(0);
    const auto kind=op.getKind();
    const bool reduce=reduceAlongRows(op);
    const bool square=chain.size()==1 && kind=="multiply" && !op.getUseImmediate() &&
        op.getLhs()==op.getRhs() && !reduce;
    const bool binary=!op.getUseImmediate() && kind!="cast" && !square;
    const bool fullL=x.getElementType().isF32(), fullR=binary && y.getElementType().isF32();
    const bool narrow=z.getElementType().isBF16();
    if (!lhs.both || (binary && !rhs.both) || lhs.tokenPartition || rhs.tokenPartition ||
        out.tokenPartition || tail->hasAttr("ftlpu.vector_result_tile_transpose") ||
        (!fullL && !x.getElementType().isBF16()) ||
        (binary && !fullR && !y.getElementType().isBF16()) ||
        (!narrow && !z.getElementType().isF32()) || rows<1 || rows>1023 ||
        z.getDimSize(0)!=(reduce?1:rows) || z.getDimSize(1)!=x.getDimSize(1) ||
        (op.getReduce() && !reduce))
        return op.emitError("resident VXM needs mirrored BF16/FP32 planar operands and a supported row domain");
    const bool coefficient=binary && y.getDimSize(1)==1 &&
        packedUpdate(op->getParentOfType<mlir::func::FuncOp>());
    if (binary && ((!coefficient && y.getDimSize(1)!=x.getDimSize(1)) ||
        (y.getDimSize(0)!=rows && y.getDimSize(0)!=1)))
        return op.emitError("unsupported resident VXM broadcast");
    if (chain.size()>2 || (chain.size()==2 &&
        (tail.getLhs()!=op.getResult() || (tail.getKind()!="exp" && tail.getKind()!="reciprocal") ||
         !tail.getUseImmediate() || !op.getResult().getType().getElementType().isF32())))
        return op.emitError("unsupported resident VXM chain");
    VxmCommand command;
    auto &resident=command.resident;
    auto &cfg=resident.config;
    // Only a pure conversion may round at ingress. Scaling still consumes
    // FP32 operands and retains its original FP32 spill policy.
    const bool convert=fullL && narrow && !binary && !reduce && chain.size()==1 &&
        (kind=="cast" || (kind=="multiply" && op.getImmediate().convertToFloat()==1.f)) &&
        op->getParentOfType<mlir::ModuleOp>()->hasAttr("ftlpu.vxm_rne_boundaries");
    cfg.global.compute=convert?rtl::Format::Bf16:rtl::Format::Fp32;
    cfg.global.lhs=fullL?rtl::Format::Fp32:rtl::Format::Bf16;
    cfg.global.rhs=fullR?rtl::Format::Fp32:rtl::Format::Bf16;
    cfg.global.lhs_bits=fullL;
    cfg.global.rhs_bits=fullR;
    const bool rsqrt=tail.getKind()=="rsqrt";
    const bool reciprocal=tail.getKind()=="reciprocal" || rsqrt;
    const bool exponential=tail.getKind()=="exp";
    cfg.global.chain=reciprocal?1:0;
    const unsigned length=2u<<cfg.global.chain;
    std::fill_n(cfg.active.begin(),length,true);
    unsigned head=0;
    if (reduce) {
        auto reduction=op->getAttrOfType<mlir::StringAttr>("reduction_kind");
        auto seed=op->getAttrOfType<mlir::BoolAttr>("reduction_seed_first");
        if (!reduction || binary || chain.size()!=1 || kind!="multiply" ||
            op.getImmediate().convertToFloat()!=1.f || narrow ||
            (reduction.getValue()!="add" &&
             !(reduction.getValue()=="max" && seed && seed.getValue())))
            return op.emitError("unsupported resident VXM reduction");
        cfg.words[1]=24|(reduction.getValue()=="max"?5:1);
    } else {
        if (kind=="add") head=1;
        else if (kind=="subtract" || kind=="sub") head=2;
        else if (kind=="multiply") head=3;
        else if (kind=="max") head=5;
        else if (kind!="cast" && kind!="exp" && kind!="reciprocal" && kind!="rsqrt")
            return op.emitError("unsupported resident VXM operation: ")<<kind;
        if (exponential) cfg.words[1]=6;
        if (reciprocal) cfg.words[3]=rsqrt?7:6;
    }
    if(convert) head=0;
    cfg.words[0]=head|(binary?0:32);
    if (!binary) command.immediate[0]=head?std::bit_cast<uint32_t>(op.getImmediate().convertToFloat()):0u;
    // Q0 forwards x and Q1 multiplies by Original. Only one MEM port reads x.
    if(square) { cfg.words[0]=32; cfg.words[1]=3; command.immediate[0]=0; }
    resident.accumulate=reduce;
    resident.output_each=!reduce;
    resident.count=rows;
    resident.interval=1; // execute_ready is asserted after the last pending stage accepts
    // The local ports capture both hemispheres together. The command can
    // reissue after tail acceptance, including while an SFU is draining.
    const int64_t input=target.streams().system_register_columns+target.throughput().tile_rows+2;
    const int64_t latency=2*length+(fullL||fullR)+(head==3)+7*(reciprocal||exponential);
    // Both halves share a function/lane LUT port. Offset the second SFU
    // request by one tick and include that tick in the command handshake.
    const bool sharedLut=reciprocal || exponential;
    const int64_t ii=sharedLut?std::max<int64_t>(9,latency-7+2):latency+1;
    const int64_t frame=input+(rows-1)*ii+latency+target.throughput().tile_rows+3;
    auto owner=op->getParentOfType<mlir::func::FuncOp>()->getAttrOfType<mlir::IntegerAttr>("ftlpu.paired_column_reader");
    if(owner && (columns!=2 || coefficient || !out.both || owner.getInt()<0 || owner.getInt()>1))
        return op.emitError("paired VXM columns require two independent planar words");
    const int64_t frames=owner?1:columns;
    auto function=op->getParentOfType<mlir::func::FuncOp>();
    if(auto inputs=function->getAttrOfType<mlir::ArrayAttr>("window_reads")) {
        auto outputs=function->getAttrOfType<mlir::ArrayAttr>("window_writes");
        auto secondPeak=function->getAttrOfType<mlir::DictionaryAttr>("window_peak_copy");
        const int64_t stripes=inputs.size(), tile=target.memory().bytes_per_word;
        if(!owner || (stripes!=2 && stripes!=4) || rows!=tile*stripes ||
            (!reduce && (!outputs || outputs.size()!=inputs.size())) || reciprocal ||
            (exponential && (!binary || !fullR || !secondPeak || y.getDimSize(0)!=1)) ||
            (!exponential && binary))
            return op.emitError("invalid paired window bindings");
        // The only Exp stages are 1 and 5 on each side. Stagger all four
        // LUT requests. Non-SFU operations have four independent port pairs.
        // Compare two independent BF16 stripes before the existing
        // feedback max. Sum keeps the exact serial FP32 accumulation order.
        const bool pairMax=function->hasAttr("window_pair_max");
        if(pairMax) {
            if(!reduce || fullL || fullR || cfg.words[1]!=(24|5) || stripes%2)
                return op.emitError("paired maximum requires even BF16 stripes and seeded max feedback");
            cfg.words[0]=5;
            command.immediate[0].reset();
        }
        auto scaleChains=function->getAttrOfType<mlir::IntegerAttr>("window_scale_chains");
        if(scaleChains && (reduce || exponential || head!=3 ||
             (scaleChains.getInt()!=stripes && !(stripes==4 && scaleChains.getInt()==2))))
            return op.emitError("invalid score scaling port partition");
        const int64_t chains=reduce?1:exponential?2:scaleChains?scaleChains.getInt():stripes;
        const int64_t groups=stripes/(chains*(pairMax?2:1));
        const int64_t period=ii+(exponential?2*(chains-1):0);
        for(int64_t c=1;c<chains;++c) {
            const int q=c*(exponential?4:2);
            cfg.active[q]=cfg.active[q+1]=true;
            cfg.words[q]=cfg.words[0]; cfg.words[q+1]=cfg.words[1];
            command.immediate[q]=command.immediate[0];
        }
        const int64_t count=groups*tile;
        resident.count=count;
        emitResidentDomain(r,loc,command,1,input+(count-1)*period+latency+
                           target.throughput().tile_rows+3+(exponential?2*(chains-1):0));
        auto issue=[&](Storage h,bool read,int64_t side,int64_t n,int64_t edge,
                       int64_t first,int64_t planes,int64_t offset=0,int64_t stride=1) {
            using E=target::StreamEndpoint;
            using D=target::StreamDirection;
            for(int64_t byte=0;byte<planes;++byte) {
                const int64_t slice=h.slice+byte;
                const auto delay=target.transport_latency(read?E::Mem:E::VxmResult,
                    read?E::VxmInput:E::Mem,read?D::West:D::East,slice).value();
                direct_domain_detail::emitMem3D(r,loc,target,edge+(read?-delay:delay)+byte/2,
                    (read?side:1-side)*target.memory().slices_per_hemisphere+slice,
                    read?"read":"write",h.base+offset,first+byte%2,n,period,stride,
                    1,1,0,1,1,0,-1,h.bank);
            }
        };
        for(int64_t side=0;side<2;++side) {
            const int64_t col=side^owner.getInt();
            for(int64_t c=0;c<chains;++c) {
                const int64_t q=c*(exponential?4:2);
                const int64_t at=input+(exponential?2*c+side:0);
                const int64_t port=32+side*16+2*q;
                if(binary)issue(c?storageOf(secondPeak):rhs,true,side,count,at,port+2,4,col,0);
                for(int64_t g=0;g<groups;++g) {
                    const auto stripe=c*groups+g;
                    const auto start=at+g*tile*period;
                    issue(storageOf(llvm::cast<mlir::DictionaryAttr>(inputs[stripe])),true,
                          side,tile,start,port,fullL?4:2);
                    if(pairMax)
                        issue(storageOf(llvm::cast<mlir::DictionaryAttr>(inputs[stripe+groups])),true,
                              side,tile,start,port+2,2);
                    if(!reduce)
                        issue(storageOf(llvm::cast<mlir::DictionaryAttr>(outputs[stripe])),false,
                              side,tile,start+latency+(narrow&&!convert),8*side+q,narrow?2:4);
                }
            }
            // A single resident command retains feedback over stripe
            // boundaries. Only its final accumulator value is written.
            if(reduce)issue(out,false,side,1,input+(count-1)*ii+latency,8*side,4,col);
        }
        return mlir::success();
    }
    emitResidentDomain(r,loc,command,frames,frame);
    for(int64_t side=0;side<2;++side) {
        const int64_t column=owner?(side^owner.getInt()):0;
        auto transfer=[&](Storage storage,bool read,int64_t plane,
                          int64_t stream,int64_t edge,bool right=false,bool tap=false) {
            const bool broadcast=right && y.getDimSize(0)==1;
            if(read) {
                auto p=op->getAttrOfType<mlir::DictionaryAttr>(
                    right?"ftlpu.vector_rhs_placement":"ftlpu.vector_lhs_placement");
                if(p) if(auto home=p.getAs<mlir::DictionaryAttr>("native_read_home")) {
                    auto native=storageOf(home);
                    if(int64_t(native.west)==side) storage=native;
                }
            }
            const auto slice=storage.slice+plane;
            const auto direction=read?target::StreamDirection::West:target::StreamDirection::East;
            const auto mem=target::StreamEndpoint::Mem;
            const auto delay=target.transport_latency(read?mem:target::StreamEndpoint::VxmResult,
                read?target::StreamEndpoint::VxmInput:mem,direction,slice).value();
            const int64_t count=read || !reduce?rows:1;
            auto access=read && storage.access ? *storage.access :
                analysis::PlanarReadPlan{count,columns,0,count,1,0,broadcast?1:count};
            const auto physicalSide=read?side:1-side;
            const int64_t chunk=broadcast?count:access.rowChunk;
            direct_domain_detail::emitMem3D(r,loc,target,edge+(read?-delay:delay),
                physicalSide*target.memory().slices_per_hemisphere+slice,read?"read":tap?"write_tap":"write",
                storage.base+access.offset+column*access.columnStride,stream,chunk,ii,broadcast?0:access.rowStride,
                count/chunk,ii*chunk,access.groupStride,
                frames,frame,(right && coefficient)?0:access.columnStride,-1,storage.bank);
        };
        const auto at=input+(sharedLut?side:0);
        for(int64_t b=0;b<(fullL?4:2);++b)
            transfer(lhs,true,b,32+side*16+b%2,at+b/2);
        if(binary) for(int64_t b=0;b<(fullR?4:2);++b)
            transfer(rhs,true,b,32+side*16+2+b%2,at+b/2,true);
        // The non-RNE spill policy stores the high half of the FP32
        // result. The low beat still occupies its physical SR cycle.
        if(auto taps=op->getParentOfType<mlir::func::FuncOp>()->getAttrOfType<mlir::ArrayAttr>("native_scale_taps")) {
            if(!out.both || narrow || reduce || (frames!=1 && !(frames==2 && rows==1)))
                return op.emitError("coefficient multicast requires a mirrored FP32 column");
            for(auto [i,h]:llvm::enumerate(taps)) {
                const auto dst=storageOf(llvm::cast<mlir::DictionaryAttr>(h));
                for(int64_t b=0;b<4;++b)
                    transfer(dst,false,b,8*side+length-2+b%2,at+latency+b/2,false,i+1<taps.size());
            }
        } else if(out.both || int64_t(out.west)==1-side)
            for(int64_t b=0;b<(narrow?2:4);++b)
                transfer(out,false,b,8*side+length-2+b%2,
                    at+latency+(reduce?(rows-1)*ii:0)+(narrow && !convert?1:b/2));
    }
    return mlir::success();
}
