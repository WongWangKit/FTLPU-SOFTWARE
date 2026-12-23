// Native WS head contraction. A complete K reduction stays on NMX2.
// Vector epilogues are separate NVX1 regions after the FP32 drain.
mlir::LogicalResult emitNativeHeadMatmul(mlir::IRRewriter& r, stream::VxmOp op,
                                        const target::LPUTargetModel& target) {
    r.setInsertionPoint(op);
    const auto loc = op.getLoc();
    const auto precision=op->getAttrOfType<mlir::StringAttr>("mxm_precision");
    if (!precision || precision.getValue()!="bf16")
        return op.emitError("NMX2 head_matmul needs a BF16 contraction");
    const bool nativeNarrow=op.getResult().getType().getElementType().isBF16();
    const int64_t heads=op.getLhs().getType().getDimSize(0)/32;
    const int64_t blocks=op.getResult().getType().getDimSize(1)/32;
    auto get=[&](llvm::StringRef n){return op->getAttrOfType<mlir::DictionaryAttr>(n);};
    auto lhs=get("ftlpu.vector_lhs_placement"),rhs=get("ftlpu.vector_rhs_placement");
    auto out=get("ftlpu.vector_result_placement");
    if(target.memory().bytes_per_word!=32 || target.memory().banks_per_slice<2 ||
       target.throughput().mxms_per_hemisphere!=1)
        return op.emitError("native head_matmul requires 32 lanes, two MEM banks and one MXM per hemisphere");
    // Workspace addresses come from the common native resource plan. Validate
    // every actual buffer instead of requiring a historical chip dimension.
    for(auto attr:op->getAttrs())
        if(auto p=llvm::dyn_cast<mlir::DictionaryAttr>(attr.getValue());p && p.get("slices") && p.get("instruction_count"))
            if(mlir::failed(validateNativePlacement(op,p,attr.getName().strref(),target)))return mlir::failure();
    {
        const auto validPlacement=[&](mlir::DictionaryAttr p,llvm::StringRef name,int64_t minimumPlanes) -> mlir::LogicalResult {
            if(!p)return op.emitError("head_matmul is missing planned placement: ")<<name;
            const auto ids=p.getAs<mlir::ArrayAttr>("slices");
            const auto bank=p.getAs<mlir::IntegerAttr>("bank");
            const auto base=p.getAs<mlir::IntegerAttr>("base_row");
            const auto rows=p.getAs<mlir::IntegerAttr>("instruction_count");
            if(!ids || static_cast<int64_t>(ids.size())<minimumPlanes || !bank ||
               bank.getInt()<0 || bank.getInt()>=target.memory().banks_per_slice ||
               !base || base.getInt()<0 || !rows || rows.getInt()<=0 ||
               base.getInt()>target.memory().sram_depth_rows ||
               rows.getInt()>target.memory().sram_depth_rows-base.getInt())
                return op.emitError("head_matmul planned placement is outside MEM bounds: ")<<name;
            for(auto value:ids) {
                const auto slice=llvm::dyn_cast<mlir::IntegerAttr>(value);
                if(!slice || slice.getInt()<0 || slice.getInt()>=target.memory().slices_per_hemisphere)
                    return op.emitError("head_matmul planned slice is outside the target hemisphere: ")<<name;
            }
            return mlir::success();
        };
        if(mlir::failed(validPlacement(lhs,"lhs",op.getLhs().getType().getElementType().isBF16()?2:4)) ||
           mlir::failed(validPlacement(rhs,"rhs",op.getRhs().getType().getElementType().isBF16()?2:4)) ||
           mlir::failed(validPlacement(out,"result",nativeNarrow?2:4)))
            return mlir::failure();
    }
    const auto field=[](mlir::DictionaryAttr p,llvm::StringRef n){return p.getAs<mlir::IntegerAttr>(n).getInt();};
    const auto id=[](mlir::DictionaryAttr p,int64_t b){return llvm::cast<mlir::IntegerAttr>(p.getAs<mlir::ArrayAttr>("slices")[b]).getInt();};
    const auto partition=[](mlir::DictionaryAttr p){return p.getAs<mlir::StringAttr>("kind").getValue().starts_with("token_partition");};
    const auto mem=[&](mlir::DictionaryAttr p,int b,int side,int64_t cycle,llvm::StringRef opcode,
                       int64_t offset,int stream,int64_t count=32) {
        direct_domain_detail::emitMemDomain(r,loc,target,cycle,side*target.memory().slices_per_hemisphere+id(p,b),
            opcode,field(p,"base_row")+offset,stream,count,1,1,1,1,0,1,1,0,-1,field(p,"bank"));
    };
    const auto timeline=[&](llvm::StringRef name,int64_t start,int64_t end) {
        mlir::OperationState s(loc,TimelineOp::getOperationName());s.addAttributes({r.getNamedAttr("name",r.getStringAttr(name)),
            r.getNamedAttr("start",r.getI64IntegerAttr(start)),r.getNamedAttr("end",r.getI64IntegerAttr(end))});r.create(s);
    };
    int64_t cursor=64,timelineStart=32;
    {
        // Two native BF16 contractions, one per hemisphere. The K32 tiles
        // share an FP32 ACC block; only the terminal tile drains it. No
        // partial matrix is stored between K tiles, and each ICU completes
        // one closed-form domain before proceeding to its next instruction.
        const int64_t k=op.getLhs().getType().getDimSize(1),tiles=k/32;
        const int64_t jobs=tiles*blocks;
        if(heads!=2 || (blocks!=1 && !(k==32 && blocks==2)) || k%32 ||
           !op.getLhs().getType().getElementType().isBF16() ||
           !op.getRhs().getType().getElementType().isBF16() ||
           target.throughput().mxm_weight_buffers<2 || !target.supports_mxm_weight_activation_overlap())
            return op.emitError("native K contraction requires two BF16 matrices, N32, K32 and overlapping weight buffers");
        const int64_t period=std::max<int64_t>(32,target.throughput().mxm0_accumulator_latency);
        const auto iwColumns=rhs.get("mxm_iw_columns")?analysis::decodePlanarRead(rhs):std::nullopt;
        if (!iwColumns || target.throughput().tile_rows!=hw::kTileRows ||
            target.throughput().lanes_per_tile!=hw::kLanesPerTile)
            return op.emitError("NMX2 requires planned column words for a native BF16 contraction");
        // With direct IW columns the SXM input pair is unused. Bind the WS
        // activation there, outside the fixed VXM drain streams, so a prior
        // vector result can retire while the next matrix is being computed.
        const bool shared=op->hasAttr("ftlpu.shared_mxm_route");
        const int64_t activationBase=shared?8:16, resultBase=shared?16:26;
        const int64_t fabric=hw::kMemGroups+hw::kC2cToSxmStreamRegisterColumns;
        const auto hop=[&](int64_t slice) { return fabric-slice/int64_t(hw::kMemSlicesPerGroup); };
        const int64_t capture=96,load=capture,compute=load+32+rtl::Config::bf16_direct_stages-1;
        // Native column reads own their load lead. Report the actual
        // earliest MEM issue, not the setup allowance of the SXM path.
            timelineStart=load;
            for(int byte=0;byte<2;++byte)
                timelineStart=std::min<int64_t>(timelineStart,load-hop(id(rhs,byte)));
        const auto returning=*target.transport_latency(target::StreamEndpoint::MxmResult,target::StreamEndpoint::Mem,target::StreamDirection::West,0)
            +*target.transport_latency(target::StreamEndpoint::Mem,target::StreamEndpoint::VxmInput,target::StreamDirection::West,0);
        const int64_t resultLatency=compiler::matmul::backend_offset()+rtl::Config::backend_latency;
        const int64_t arrival=compute+(tiles-1)*period+resultLatency+returning;
        for(int side=0;side<2;++side) {
            const int logicalSide=side;
            const auto columnView=iwColumns?analysis::slicePlanarRows(*iwColumns,logicalSide*32,32):std::nullopt;
            if(!columnView)return op.emitError("invalid MXM column word view");
            const auto activation=analysis::decodePlanarRead(lhs);
            const auto activationView=activation?analysis::slicePlanarRows(*activation,logicalSide*32,32):std::nullopt;
            if(activation && !activationView)return op.emitError("invalid MXM activation word view");
            for(int byte=0;byte<2;++byte) {
                auto access=*columnView;
                // Shift register loads N-1 first. Reverse the two
                // within-tile indices only, retaining K tile order.
                access.offset+=(access.rows/access.rowChunk-1)*access.groupStride+
                                         (access.rowChunk-1)*access.rowStride;
                access.rowStride=-access.rowStride;
                access.groupStride=-access.groupStride;
                emitPlanarReadDomain(r,loc,target,load-hop(id(rhs,byte)),
                    side*target.memory().slices_per_hemisphere+id(rhs,byte),
                    field(rhs,"base_row"),rtl::Config::raw_weight_lo+byte,field(rhs,"bank"),access,jobs,period);
                op->getPrevNode()->setAttr("delay3",r.getBoolAttr(true));
                const int64_t physicalSlice=side*target.memory().slices_per_hemisphere+id(lhs,byte);
                const auto activationCycle=compute-hop(id(lhs,byte));
                if(activationView) {
                    auto read=*activationView;
                    if(blocks>1)read.columnStride=0;
                    emitPlanarReadDomain(r,loc,target,activationCycle,physicalSlice,field(lhs,"base_row"),
                        activationBase+byte,field(lhs,"bank"),read,jobs,period);
                } else
                    direct_domain_detail::emitMemDomain(r,loc,target,activationCycle,physicalSlice,"read",
                        field(lhs,"base_row")+(partition(lhs)?0:logicalSide*32),activationBase+byte,
                        32,1,1,jobs,period,blocks>1?0:(partition(lhs)?32:64),1,1,0,-1,field(lhs,"bank"));
                op->getPrevNode()->setAttr("delay3",r.getBoolAttr(true));
            }
                for(int64_t t=0;t<jobs;++t) {
                    const auto at = load + t * period;
                    emitMatmulTile(r, loc, {side, shared?0:int64_t(rtl::Config::raw_weight_lo), activationBase,
                        int64_t(StreamId::West(resultBase).packed()), shared?std::array<int32_t,5>{1,2,3,4,5}:std::array<int32_t,5>{19,20,21,22,23}},
                        at, at, at + compute - load, 32, t % 2, rtl::WeightFormat::Bf16Direct,
                        compiler::matmul::Reduction{true, true}.part(t % tiles, tiles), 0, nativeNarrow && t + 1 == jobs);
                }
            for(int byte=0;byte<(nativeNarrow?2:4);++byte) {
                const auto wr=*target.transport_latency(target::StreamEndpoint::VxmBridgeResult,
                    target::StreamEndpoint::Mem,target::StreamDirection::East,id(out,byte));
                if(blocks==1)
                    mem(out,byte,1-side,arrival+wr,"write",partition(out)?0:(1-side)*32,resultBase+byte);
                else
                    direct_domain_detail::emitMemDomain(r,loc,target,arrival+wr,
                        (1-side)*target.memory().slices_per_hemisphere+id(out,byte),"write",
                        field(out,"base_row")+(partition(out)?0:(1-side)*32),resultBase+byte,
                        32,1,1,blocks,period,partition(out)?32:64,1,1,0,-1,field(out,"bank"));
                // One complete output tile followed by the last superlane.
                const int64_t drain=32+target.throughput().tile_rows;
                cursor=std::max(cursor,arrival+wr+(blocks-1)*period+drain);
            }
        }
        timeline("head_matmul.continuous_k",capture,cursor);
    }
    timeline("head_matmul.mxm",timelineStart,cursor);
    mlir::OperationState binding(loc,BindingOp::getOperationName());binding.addTypes(op.getResult().getType());
    binding.addAttributes({r.getNamedAttr("index",r.getI64IntegerAttr(0)),r.getNamedAttr("access",r.getStringAttr("output")),
        r.getNamedAttr("role",r.getStringAttr("result")),r.getNamedAttr("bytes",r.getI64IntegerAttr(op.getResult().getType().getNumElements()*(nativeNarrow?2:4))),r.getNamedAttr("placement",out)});
    r.replaceOp(op,llvm::cast<BindingOp>(r.create(binding)).getValue());
    return mlir::success();
}
