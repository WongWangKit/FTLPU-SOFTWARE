// Independent planar words travel through two symmetric native heads. The
// production wiring sends each result to the other hemisphere.
mlir::LogicalResult emitResidentActivation(mlir::IRRewriter& r,kernel::VectorAluOp op,
    const target::LPUTargetModel& target,const Storage& lhs,const Storage& rhs,
    const Storage& out,int64_t columnWords,bool narrowProduct)
{
    const auto loc=op.getLoc();
    const bool silu=op.getKind()=="silu", cast=op.getKind()=="cast";
    const int64_t logicalRows=op.getLhs().getType().getDimSize(0);
    const auto split=op->getParentOfType<mlir::func::FuncOp>()
        ->getAttrOfType<mlir::IntegerAttr>("ftlpu.resident_rows_per_head");
    const int64_t rows=split ? split.getInt() : logicalRows;
    if (split && (rows<=0 || 2*rows!=logicalRows || columnWords!=1 ||
        !out.both || (!silu && !narrowProduct)))
        return op.emitError("split resident activation requires two equal planar row ranges");
    VxmCommand command;
    auto& cfg=command.resident.config;
    cfg.global.chain=silu?2:0;
    cfg.global.compute=silu?rtl::Format::Fp32:rtl::Format::Bf16;
    cfg.global.lhs=cast?rtl::Format::Fp32:rtl::Format::Bf16;
    cfg.global.lhs_bits=cast;
    cfg.global.rhs=rtl::Format::Bf16;
    const unsigned chain=2u<<cfg.global.chain;
    std::fill_n(cfg.active.begin(),chain,true);
    if (silu) {
        cfg.words[0]=4|32; command.immediate[0]=0;       // Negate gate
        cfg.words[1]=6;                                // Exp
        cfg.words[2]=1|(2<<5); command.immediate[2]=0x3f800000;
        cfg.words[3]=6;                                // Reciprocal
        cfg.words[4]=3;                                // Multiply original gate
    } else {
        cfg.words[0]=(cast && !narrowProduct) ? (3|32) : 3;
        if (cast && !narrowProduct) command.immediate[0]=0x3f80;          // BF16 identity
    }
    // An independent vector can retire on every repeat. Keep the configuration
    // until the column ends; the next column still pays the drain/reload cost.
    const int64_t inputEdge=target.streams().system_register_columns+target.throughput().tile_rows+2;
    auto scratch=op->getParentOfType<mlir::func::FuncOp>()
        ->getAttrOfType<mlir::ArrayAttr>("ftlpu.sigmoid_scratch");
    if (narrowProduct)
        scratch=op->getParentOfType<mlir::func::FuncOp>()
            ->getAttrOfType<mlir::ArrayAttr>("ftlpu.product_scratch");
    auto replicate=[&](int64_t at) {
        const auto perSide=target.memory().slices_per_hemisphere;
        const auto group=target.streams().mem_slices_per_register_group;
        const auto reverse=target.streams().streams_per_direction;
        for (int64_t b=0;b<2;++b) {
            const auto slice=out.slice+b;
            const int64_t hop=2*(slice/group)+2;
            for (int64_t side=0;side<2;++side) {
                const auto edge=at+side*(rows+hop);
                const auto base=out.base+side*rows;
                direct_domain_detail::emitMemDomain(r,loc,target,edge,side*perSide+slice,
                    "read",base,reverse+20+b,rows,1,1,1,1,0,1,1,0,-1,out.bank);
                direct_domain_detail::emitMemDomain(r,loc,target,edge+hop,(1-side)*perSide+slice,
                    "write",base,20+b,rows,1,1,1,1,0,1,1,0,-1,out.bank);
            }
        }
    };
    if ((silu || narrowProduct) && scratch) {
        const bool wideGate=silu && scratch.size()==4;
        if (!split || rows%2 || scratch.size()!=(wideGate?4:3) || !lhs.both ||
            (narrowProduct && !rhs.both))
            return op.emitError("invalid four-head activation plan");
        const int64_t count=rows/2;
        const auto aux=storageOf(llvm::cast<mlir::DictionaryAttr>(scratch[0]));
        const auto tmp=[&](int h){return storageOf(llvm::cast<mlir::DictionaryAttr>(scratch[1+h]));};
        const auto group=target.streams().mem_slices_per_register_group;
        const auto perSide=target.memory().slices_per_hemisphere;
        const auto reverse=target.streams().streams_per_direction;
        auto mem=[&](Storage p,int64_t plane,int64_t side,bool read,int64_t at,
                     int64_t stream,int64_t offset,int64_t ii) {
            const auto slice=p.slice+plane;
            auto access=read && p.access ? *p.access :
                analysis::PlanarReadPlan{logicalRows,1,0,logicalRows,1,0,logicalRows};
            const auto row=access.offset+(offset/access.rowChunk)*access.groupStride+
                (offset%access.rowChunk)*access.rowStride;
            const int64_t chunk=std::min<int64_t>(count,access.rowChunk);
            direct_domain_detail::emitMemDomain(r,loc,target,at,side*perSide+slice,
                read?"read":"write",p.base+row,stream,chunk,ii,access.rowStride,
                count/chunk,ii*chunk,access.groupStride,1,1,0,-1,p.bank);
        };
        for (const Storage* src : {&lhs,&rhs}) {
            if ((src==&rhs && silu) || !src->access) continue;
            const auto chunk=src->access->rowChunk;
            if (chunk<=0 || (chunk%count && count%chunk))
                return op.emitError("four-head activation requires regular row groups");
        }
        // Copy one quarter through local SR. Each plane can have its own
        // direction and flight time. The allocator excludes zero-hop pairs.
        auto copyQuarter=[&](Storage src,Storage dst,int planes,int side,int64_t at,
                             int64_t from,int64_t to,int port) {
            int64_t end=at;
            for (int b=0;b<planes;++b) {
                const int64_t delta=(dst.slice+b)/group-(src.slice+b)/group;
                if (!delta) return int64_t(-1);
                const int64_t stream=port+b+(delta<0?reverse:0);
                mem(src,b,side,true,at,stream,from,1);
                mem(dst,b,side,false,at+std::abs(delta),stream,to,1);
                end=std::max(end,at+count+std::abs(delta));
            }
            return end;
        };
        int64_t begin=0;
        auto route=[&](Storage p,int b,int side,bool read,int64_t edge,int port,int offset,int ii) {
            const auto m=target::StreamEndpoint::Mem;
            const auto latency=target.transport_latency(read?m:target::StreamEndpoint::VxmResult,
                read?target::StreamEndpoint::VxmInput:m,
                read?target::StreamDirection::West:target::StreamDirection::East,p.slice+b).value();
            mem(p,b,read?side:1-side,read,edge+(read?-latency:latency),port,offset,ii);
        };
        constexpr int64_t mulLatency=6, mulII=7;
        const auto mulFrame=inputEdge+(count-1)*mulII+mulLatency+target.throughput().tile_rows+3;
        auto widen=[](auto &config) {
            config.active[4]=config.active[5]=true;
            config.words[4]=config.words[0];
        };
        if (narrowProduct) {
            // The prior FP32 SiLU result is on the opposite hemisphere.
            // Give each second head private operands while preserving the
            // narrowing boundary of the two-head BF16 product.
            for (int side=0;side<2;++side) {
                const auto first=(1-side)*rows+count;
                const auto a=copyQuarter(lhs,aux,4,side,0,first,0,16);
                const auto b=copyQuarter(rhs,tmp(0),2,side,0,first,0,20);
                if (a<0 || b<0) return op.emitError("unroutable product operand");
                begin=std::max({begin,a,b});
            }
            widen(cfg);
            command.resident.count=count;
            command.resident.interval=1;
            command.resident.output_each=true;
            emitResidentDomain(r,loc,command,1,mulFrame,begin);
            for (int side=0;side<2;++side) for (int h=0;h<2;++h) {
                const auto edge=begin+inputEdge;
                const auto first=h?0:(1-side)*rows;
                for(int b=0;b<4;++b)
                    route(h?aux:lhs,b,side,true,edge+b/2,32+16*side+8*h+b%2,first,mulII);
                for(int b=0;b<2;++b) {
                    route(h?tmp(0):rhs,b,side,true,edge,34+16*side+8*h+b,first,mulII);
                    route(h?tmp(1):out,b,side,false,edge+mulLatency,8*side+4*h+b,first,mulII);
                }
            }
            int64_t done=0;
            for (int side=0;side<2;++side) {
                const auto end=copyQuarter(tmp(1),out,2,side,begin+mulFrame,0,side*rows+count,20);
                if (end<0) return op.emitError("unroutable product result");
                done=std::max(done,end);
            }
            replicate(done);
            return mlir::success();
        }
        // The sigmoid and gate multiply use opposite phases. Stage the
        // second quarter of each phase on its independent BF16 read port.
        for (int phase=0;phase<1+int(wideGate);++phase)
            for (int side=0;side<2;++side) for (int b=0;b<2;++b) {
                const int64_t hop=(lhs.slice+b)/group+(aux.slice+b)/group+2;
                const auto at=phase*count;
                mem(lhs,b,side,true,at,reverse+20+b,(phase?1-side:side)*rows+count,1);
                mem(aux,b,1-side,false,at+hop,20+b,at,1);
                begin=std::max(begin,at+count+hop);
            }
        // Two four-stage chains per side. The reciprocal is at the tail,
        // so the next execute can start while the tail SFU still drains.
        cfg.global.chain=1;
        for(int q=0;q<4;++q) {
            cfg.words[q+4]=cfg.words[q];
            command.immediate[q+4]=command.immediate[q];
        }
        command.resident.count=count;
        command.resident.interval=1;
        command.resident.output_each=true;
        constexpr int64_t lutSkew=3, sigmoidLatency=22, sigmoidII=19;
        const auto sigmoidFrame=inputEdge+(count-1)*sigmoidII+lutSkew+sigmoidLatency+
            target.throughput().tile_rows+3;
        emitResidentDomain(r,loc,command,1,sigmoidFrame,begin);
        for (int side=0;side<2;++side) for (int h=0;h<2;++h) {
            const auto edge=begin+inputEdge+2*h+side;
            for(int b=0;b<2;++b)
                route(h?aux:lhs,b,side,true,edge,32+16*side+8*h+b,h?0:(1-side)*rows,sigmoidII);
            for(int b=0;b<4;++b)
                route(tmp(h),b,side,false,edge+sigmoidLatency+b/2,8*side+4*h+2+b%2,0,sigmoidII);
        }
        begin+=sigmoidFrame;
        VxmCommand mul;
        auto &mc=mul.resident;
        mc.count=count;
        mc.interval=1;
        mc.output_each=true;
        mc.config.global.chain=0;
        mc.config.global.compute=mc.config.global.lhs=rtl::Format::Fp32;
        mc.config.global.lhs_bits=true;
        mc.config.global.rhs=rtl::Format::Bf16;
        mc.config.active[0]=mc.config.active[1]=true;
        mc.config.words[0]=3;
        if (wideGate) widen(mc.config);
        emitResidentDomain(r,loc,mul,wideGate?1:2,mulFrame,begin);
        for (int h=0;h<2;++h) for(int side=0;side<2;++side) {
            const int head=wideGate?h:0;
            const auto edge=begin+(h-head)*mulFrame+inputEdge;
            const auto first=side*rows+h*count;
            for (int b=0;b<4;++b) {
                route(tmp(h),b,side,true,edge+b/2,32+16*side+8*head+b%2,0,mulII);
                route(head?tmp(2):out,b,side,false,edge+mulLatency+b/2,
                      8*side+4*head+b%2,head?0:first,mulII);
            }
            for (int b=0;b<2;++b)
                route(head?aux:lhs,b,side,true,edge,34+16*side+8*head+b,head?count:first,mulII);
        }
        if (wideGate) for(int side=0;side<2;++side) {
            if (copyQuarter(tmp(2),out,4,side,begin+mulFrame,0,(1-side)*rows+count,20)<0)
                return op.emitError("unroutable gate result");
        }
        return mlir::success();
    }
    const int64_t headToTail=2*chain+int64_t(cast)+1+(silu?2*7:0);
    // The next execute waits for tail acceptance on both heads. The second
    // SiLU head uses the shared LUT one edge later; a product has no LUT.
    const int64_t ii=headToTail+1+int64_t(silu);
    const int64_t repeat=rows<=1023?rows:1;
    const int64_t frame=(repeat-1)*ii+inputEdge+headToTail+
        target.throughput().tile_rows+(silu?3:2);
    const int64_t interval=repeat==1?frame:ii;
    command.resident.output_each=true;
    command.resident.count=repeat;
    command.resident.interval=1;
    emitResidentDomain(r,loc,command,columnWords*(rows/repeat),frame);
    for(int64_t side=0;side<2;++side) {
        auto transfer=[&](const Storage& storage,bool read,int64_t plane,
                          int64_t stream,int64_t edge) {
            const auto slice=storage.slice+plane;
            const auto direction=read?target::StreamDirection::West:target::StreamDirection::East;
            const auto mem=target::StreamEndpoint::Mem;
            const auto latency=target.transport_latency(read?mem:target::StreamEndpoint::VxmResult,
                read?target::StreamEndpoint::VxmInput:mem,direction,slice).value();
            auto access=read && storage.access ? *storage.access :
                analysis::PlanarReadPlan{logicalRows,columnWords,0,logicalRows,1,0,logicalRows};
            if (split) {
                // The SiLU head writes to its peer. The peer consumes the
                // same logical rows for both the FP32 result and BF16 up.
                const int64_t first=(silu ? side : 1-side)*rows;
                access.offset+=(first/access.rowChunk)*access.groupStride+
                    (first%access.rowChunk)*access.rowStride;
                access.rowChunk=std::min<int64_t>(rows,access.rowChunk);
            }
            const auto physicalSide=read?side:1-side;
            direct_domain_detail::emitMemDomain(r,loc,target,edge+(read?-latency:latency),
                physicalSide*target.memory().slices_per_hemisphere+slice,read?"read":"write",
                storage.base+access.offset,stream,access.rowChunk,interval,access.rowStride,
                rows/access.rowChunk,interval*access.rowChunk,access.groupStride,
                columnWords,frame*(rows/repeat),access.columnStride,-1,storage.bank);
        };
        if (split) for (const Storage* src : {&lhs,&rhs}) {
            if ((src==&rhs && silu) || !src->access) continue;
            const auto chunk=src->access->rowChunk;
            if (chunk<=0 || (chunk!=logicalRows && rows%chunk))
                return op.emitError("split resident activation crosses an irregular read group");
        }
        const int64_t at=inputEdge+(silu?side:0);
        for (int64_t b=0;b<(cast?4:2);++b)
            transfer(lhs,true,b,32+side*16+b%2,at+b/2);
        if ((!silu && !cast) || narrowProduct)
            for(int64_t b=0;b<2;++b)transfer(rhs,true,b,32+side*16+2+b,at);
        if (out.both || int64_t(out.west)==1-side)
            for(int64_t b=0;b<(silu?4:2);++b)
                transfer(out,false,b,8*side+(silu?6:0)+b%2,at+headToTail+b/2);
    }
    if (split && narrowProduct) replicate(frame);
    return mlir::success();
}
