// Chunk32 polynomial inverse and head-wise matmul. All dynamic arithmetic is
// emitted as real MXM/VXM instructions; the second inverse operand is immutable I.
mlir::LogicalResult emitUnitLowerMxm(mlir::IRRewriter& r,kernel::VectorAluOp op,
                                   const target::LPUTargetModel& target,
                                   kernel::VectorAluOp epilogue = {},
                                   kernel::VectorAluOp cast = {}) {
    r.setInsertionPoint(op);const auto loc=op.getLoc();
    const bool inverse=op.getKind()=="unit_lower_inverse";
    const auto precision=op->getAttrOfType<mlir::StringAttr>("mxm_precision");
    const bool singleBf16=!inverse && precision && precision.getValue()=="bf16";
    const bool nativeNarrow=singleBf16 && !epilogue && op.getResult().getType().getElementType().isBF16();
    const int64_t heads=op.getLhs().getType().getDimSize(0)/32,half=heads/2,rows=half*32;
    const int64_t blocks=op.getResult().getType().getDimSize(1)/32;
    auto get=[&](llvm::StringRef n){return op->getAttrOfType<mlir::DictionaryAttr>(n);};
    auto tail=cast?cast:epilogue?epilogue:op;
    auto lhs=get("ftlpu.vector_lhs_placement"),rhs=get("ftlpu.vector_rhs_placement");
    auto out=tail->getAttrOfType<mlir::DictionaryAttr>("ftlpu.vector_result_placement");
    auto prior=epilogue?epilogue->getAttrOfType<mlir::DictionaryAttr>("ftlpu.vector_rhs_placement"):mlir::DictionaryAttr{};
    if(epilogue && (!singleBf16 || epilogue.getKind()!="add" || epilogue.getUseImmediate() || epilogue.getReduce() ||
        epilogue.getLhs()!=op.getResult() || !op.getResult().hasOneUse() ||
        epilogue.getRhs().getType()!=op.getResult().getType() || epilogue.getResult().getType()!=op.getResult().getType()))
        return op.emitError("head_matmul epilogue requires one FP32 matrix add after a BF16 product");
    if(cast && (!epilogue || cast.getKind()!="multiply" || !cast.getUseImmediate() || cast.getReduce() ||
        cast.getImmediate().convertToFloat()!=1.f || cast.getLhs()!=epilogue.getResult() ||
        !cast.getResult().getType().getElementType().isBF16() || cast.getResult().getType().getShape()!=op.getResult().getType().getShape() ||
        !llvm::all_of(epilogue.getResult().getUsers(),[&](mlir::Operation *user){return user==cast.getOperation();})))
        return op.emitError("head_matmul cast requires a sole immediate-one BF16 consumer of the FP32 add");
    auto tile=get("solve_mxm.weight_tile");
    const auto wide=op->getParentOfType<mlir::ModuleOp>()->getAttrOfType<mlir::BoolAttr>("ftlpu.sxm_wide");
    if(!wide || !wide.getValue() || target.memory().bytes_per_word!=32 ||
       target.memory().banks_per_slice<2 ||
       target.throughput().mxms_per_hemisphere!=1)
        return op.emitError("unit_lower_inverse/head_matmul require wide SXM, 32 lanes, two MEM banks and one MXM per hemisphere");
    // Workspace addresses come from the common native resource plan. Validate
    // every actual buffer instead of requiring a historical chip dimension.
    for(auto attr:op->getAttrs())
        if(auto p=llvm::dyn_cast<mlir::DictionaryAttr>(attr.getValue());p && p.get("slices") && p.get("instruction_count"))
            if(mlir::failed(validateNativePlacement(op,p,attr.getName().strref(),target)))return mlir::failure();
    if(singleBf16) {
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
           mlir::failed(validPlacement(out,"result",cast || nativeNarrow?2:4)) ||
           (epilogue && mlir::failed(validPlacement(prior,"prior",4))))
            return mlir::failure();
    }
    const auto field=[](mlir::DictionaryAttr p,llvm::StringRef n){return p.getAs<mlir::IntegerAttr>(n).getInt();};
    const auto id=[](mlir::DictionaryAttr p,int64_t b){return llvm::cast<mlir::IntegerAttr>(p.getAs<mlir::ArrayAttr>("slices")[b]).getInt();};
    const auto partition=[](mlir::DictionaryAttr p){return p.getAs<mlir::StringAttr>("kind").getValue().starts_with("token_partition");};
    const auto address=[&](mlir::DictionaryAttr p,int64_t pair,int side,int64_t block=0) {
        return block*(partition(p)?rows:heads*32)+(partition(p)?pair:side*half+pair)*32;
    };
    const auto mem=[&](mlir::DictionaryAttr p,int b,int side,int64_t cycle,llvm::StringRef opcode,
                       int64_t offset,int stream,int64_t count=32) {
        direct_domain_detail::emitMem3D(r,loc,target,cycle,side*target.memory().slices_per_hemisphere+id(p,b),
            opcode,field(p,"base_row")+offset,stream,count,1,1,1,1,0,1,1,0,-1,field(p,"bank"));
    };
    const auto timeline=[&](llvm::StringRef name,int64_t start,int64_t end) {
        mlir::OperationState s(loc,TimelineOp::getOperationName());s.addAttributes({r.getNamedAttr("name",r.getStringAttr(name)),
            r.getNamedAttr("start",r.getI64IntegerAttr(start)),r.getNamedAttr("end",r.getI64IntegerAttr(end))});r.create(s);
    };
    const auto alu=[&](int64_t at,llvm::StringRef opcode) {
        auto v=ffn_detail::create_vxm(r,loc,op.getLhs(),op.getRhs(),op.getResult().getType(),at,0,opcode,
            "stream_f32",0,0.f,"stream_f32",4,0.f,"fp32",-1,32,1,"east","west",-1,false,false,true,false,2);
        v->setAttr("lhs_stream_source",r.getStringAttr("local"));v->setAttr("rhs_stream_source",r.getStringAttr("local"));
        ffn_detail::create_vxm(r,loc,op.getLhs(),op.getRhs(),op.getResult().getType(),at,1,"bypass",
            "previous",0,0.f,"immediate",0,0.f,"fp32",0,32,1,"east","west",-1,false,false,true,false,2);
    };
    llvm::SmallVector<int64_t> map;for(int i=0;i<32;++i)map.push_back(i);
    int64_t cursor=64, timelineStart=32;int drainIndex=0;
    // Matrices are row vectors. A single 32x32 BF16 weight tile is transposed
    // for column-load IW. FP32 workspaces remain intact; MXM explicitly consumes
    // their upper two planes. Six partial products approximate FP32 products
    // using three BF16 components; all partials stay in MXM FP32 ACC.
    const auto partialProduct=[&](mlir::DictionaryAttr a,mlir::DictionaryAttr b,mlir::DictionaryAttr dst,
                           int64_t pair,int64_t block,bool externalA,bool externalB,bool externalDst,
                           mlir::DictionaryAttr add,llvm::StringRef name,bool final,bool newWeights) {
        const int64_t begin=cursor,capture=cursor+32;
        int64_t transposed=capture;
        if(newWeights)for(int side=0;side<2;++side) {
            attention_detail::emitSxm(r,loc,capture,side,"transpose",{16,17},{56,57},map,"wide_matrix",-1,-1,-1,1,32);
            for(int byte=0;byte<2;++byte) {
                auto rd=*target.transport_latency(target::StreamEndpoint::Mem,target::StreamEndpoint::SxmInput,target::StreamDirection::East,id(b,byte+2));
                auto wr=*target.transport_latency(target::StreamEndpoint::SxmResult,target::StreamEndpoint::Mem,target::StreamDirection::West,id(tile,byte));
                mem(b,byte+2,side,capture-rd,"read",externalB?address(b,pair,side,block):0,16+byte);
                mem(tile,byte,side,capture+ftlpu::software::sxm_timing::wide_tile::output_offset+wr,"write",0,56+byte);
                transposed=std::max(transposed,capture+ftlpu::software::sxm_timing::wide_tile::output_offset+wr+32);
            }
        }
        const int64_t load=transposed+32,compute=newWeights?load+32:cursor;
        for(int side=0;side<2;++side) {
            for(int byte=0;byte<2;++byte) {
                auto iw=*target.transport_latency(target::StreamEndpoint::Mem,target::StreamEndpoint::MxmWeight,target::StreamDirection::East,id(tile,byte));
                auto ar=*target.transport_latency(target::StreamEndpoint::Mem,target::StreamEndpoint::MxmActivation,target::StreamDirection::East,id(a,byte+2));
                if(newWeights)mem(tile,byte,side,load-iw,"read",0,16+byte);
                mem(a,byte+2,side,compute-ar,"read",externalA?address(a,pair,side):0,4+byte);
            }
            attention_detail::MxmDomain3D domain;domain.repeat_count=32;domain.repeat_weight_column_stride=1;
            if(newWeights)attention_detail::emitMxm3D(r,loc,load,side,"iw",0,0,0,0,0,1,"stream",true,"vector",0,"bf16","direct16","",domain,16);
            attention_detail::emitMxm(r,loc,compute,side,"compute",0,0,4,add?side*16:24,
                32,1,0,1,final?"stream":"sram",final,"block",0,"bf16","direct16",final?"fp32":"");
        }
        const auto returning=*target.transport_latency(target::StreamEndpoint::MxmResult,target::StreamEndpoint::Mem,target::StreamDirection::West,0)
            +*target.transport_latency(target::StreamEndpoint::Mem,target::StreamEndpoint::VxmInput,target::StreamDirection::West,0);
        const int64_t arrival=compute+target.mxm_first_result_latency()+returning;
        if(!final) { cursor=compute+32; return; }
        if(add)alu(arrival-1,"add");
        int64_t end=arrival;
        for(int side=0;side<2;++side)for(int byte=0;byte<4;++byte) {
            if(add)mem(add,byte,side,arrival-1-id(add,byte)/4,"read",0,32+side*16+4+byte);
            const auto wr=add?2+id(dst,byte)/4:
                *target.transport_latency(target::StreamEndpoint::VxmBridgeResult,target::StreamEndpoint::Mem,target::StreamDirection::East,id(dst,byte));
            mem(dst,byte,1-side,arrival+wr,"write",externalDst?block*rows+pair*32:0,add?side*8+byte:24+byte);
            end=std::max(end,arrival+wr+32);
        }
        timeline(name,begin,end);cursor=end+32;
        timeline("imem.drain.solve_mxm."+std::to_string(drainIndex++),end,cursor-16);
    };
    struct Matrix { mlir::DictionaryAttr p; bool external; };
    // x and BF16(x) use the same four incoming planes: the BF16 RHS aliases
    // planes 2/3 of the FP32 LHS. One MEM read supplies both operands.
    const auto residual=[&](Matrix src,mlir::DictionaryAttr dst,int64_t pair,int64_t block) {
        auto bridge=get("solve_mxm.residual_bridge");
        const auto start=cursor;int64_t end=start;
        auto v=ffn_detail::create_vxm(r,loc,op.getLhs(),op.getRhs(),op.getResult().getType(),start-1,0,"subtract",
            "stream_f32",0,0.f,"stream_bf16",2,0.f,"fp32",-1,32,1,"east","west",-1,false,false,true,false,2);
        v->setAttr("lhs_stream_source",r.getStringAttr("local"));v->setAttr("rhs_stream_source",r.getStringAttr("local"));
        ffn_detail::create_vxm(r,loc,op.getLhs(),op.getRhs(),op.getResult().getType(),start-1,1,"bypass",
            "previous",0,0.f,"immediate",0,0.f,"fp32",0,32,1,"east","west",-1,false,false,true,false,2);
        for(int side=0;side<2;++side)for(int byte=0;byte<4;++byte) {
            mem(src.p,byte,side,start-1-id(src.p,byte)/4,"read",src.external?address(src.p,pair,side,block):0,32+side*16+byte);
            mem(bridge,byte,1-side,start+2+id(bridge,byte)/4,"write",0,side*8+byte);
            end=std::max(end,start+2+id(bridge,byte)/4+32);
        }
        const auto copy=end+16;
        for(int side=0;side<2;++side)for(int byte=0;byte<4;++byte) {
            const auto delay=id(bridge,byte)/4+id(dst,byte)/4+2;
            mem(bridge,byte,1-side,copy,"read",0,56+byte);
            mem(dst,byte,side,copy+delay,"write",0,24+byte);
            end=std::max(end,copy+delay+32);
        }
        timeline("solve_mxm.split_fp32",start,end);cursor=end+32;
    };
    const auto product=[&](mlir::DictionaryAttr a,mlir::DictionaryAttr b,mlir::DictionaryAttr dst,
                           int64_t pair,int64_t block,bool externalA,bool externalB,bool externalDst,
                           mlir::DictionaryAttr add,llvm::StringRef name) {
        const auto begin=cursor;
        Matrix av[3]={{a,externalA},{get("solve_mxm.a1"),false},{get("solve_mxm.a2"),false}};
        Matrix bv[3]={{b,externalB},{get("solve_mxm.b1"),false},{get("solve_mxm.b2"),false}};
        residual(av[0],av[1].p,pair,0);residual(av[1],av[2].p,pair,0);
        if(a==b && externalA==externalB && block==0) { bv[1]=av[1];bv[2]=av[2]; }
        else {residual(bv[0],bv[1].p,pair,block);residual(bv[1],bv[2].p,pair,0);}
        // Terms with total component degree <= 2. Reuse each weight component
        // for all matching activation components; high*high is accumulated last.
        const int terms[6][2]={{0,2},{1,1},{0,1},{2,0},{1,0},{0,0}};
        for(int term=0;term<6;++term) {
            auto x=av[terms[term][0]],y=bv[terms[term][1]];
            partialProduct(x.p,y.p,dst,pair,block,x.external,y.external,externalDst,add,name,term==5,term==0 || terms[term][1]!=terms[term-1][1]);
        }
        timeline("solve_mxm.compensated_product",begin,cursor-32);
    };
    if(singleBf16 && (op.getLhs().getType().getDimSize(1)>32 || rhs.get("mxm_iw_columns"))) {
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
        const auto mirrored=[&](mlir::DictionaryAttr p) {
            return !partition(p) && p.getAs<mlir::StringAttr>("hemisphere").getValue()=="both";
        };
        const bool selectPrior=epilogue && prior && partition(prior) && mirrored(lhs) && mirrored(rhs);
        const bool inputEastFirst=(selectPrior?prior:lhs).getAs<mlir::StringAttr>("kind").getValue()!="token_partition_planar";
        const auto sxmToWeight=target.transport_latency(target::StreamEndpoint::SxmResult,
            target::StreamEndpoint::MxmWeight,target::StreamDirection::East,0);
        if(!sxmToWeight)return op.emitError("native K contraction requires SXM-to-MXM routing");
        const int64_t period=std::max<int64_t>(32,target.throughput().mxm0_accumulator_latency);
        const auto iwColumns=rhs.get("mxm_iw_columns")?analysis::decodePlanarRead(rhs):std::nullopt;
        // Native WS consumes one column per edge. The last weight enters
        // the array on D3 for raw BF16. Compute samples its activation one edge after launch.
        const bool direct=iwColumns && !epilogue &&
            target.throughput().tile_rows==hw::kTileRows &&
            target.throughput().lanes_per_tile==hw::kLanesPerTile;
        if(k==32 && !direct)return op.emitError("column-word K32 requires native WS without an epilogue");
        if(nativeNarrow && !direct)return op.emitError("BF16 drain requires native weight columns");
        // With direct IW columns the SXM input pair is unused. Bind the WS
        // activation there, outside the fixed VXM drain streams, so a prior
        // vector result can retire while the next matrix is being computed.
        const int64_t activationBase=direct ? 16 : 4;
        // Native tiles share one result base for the entire program. Use
        // the two free RHS lanes of a unary FP32 -> BF16 VXM conversion
        // for a narrow drain. A full FP32 drain also occupies the next pair.
        const int64_t resultBase=direct ? 26 : 24;
        const int64_t fabric=hw::kMemGroups+hw::kC2cToSxmStreamRegisterColumns;
        const auto hop=[&](int64_t slice) { return fabric-slice/int64_t(hw::kMemSlicesPerGroup); };
        const int64_t capture=96,load=iwColumns?capture:capture+ftlpu::sxm_fifo::output_offset+*sxmToWeight;
        const int64_t compute=load+32+(direct?rtl::Config::raw_bf16_stages-1:0);
        // Native column reads own their load lead. Report the actual
        // earliest MEM issue, not the setup allowance of the SXM path.
        if(direct) {
            timelineStart=load;
            for(int byte=0;byte<2;++byte)
                timelineStart=std::min<int64_t>(timelineStart,load-hop(id(rhs,byte)));
        }
        const auto returning=*target.transport_latency(target::StreamEndpoint::MxmResult,target::StreamEndpoint::Mem,target::StreamDirection::West,0)
            +*target.transport_latency(target::StreamEndpoint::Mem,target::StreamEndpoint::VxmInput,target::StreamDirection::West,0);
        const auto resultLatency=direct?int64_t(native_mxm_backend_offset()+rtl::Config::backend_latency)
                                       :target.mxm_first_result_latency();
        const int64_t arrival=compute+(tiles-1)*period+resultLatency+returning;
        for(int side=0;side<2;++side) {
            const int logicalSide=selectPrior?(inputEastFirst?side:1-side):side;
            const auto columnView=iwColumns?analysis::slicePlanarRows(*iwColumns,logicalSide*32,32):std::nullopt;
            if(iwColumns && !columnView)return op.emitError("invalid MXM column word view");
            const auto activation=analysis::decodePlanarRead(lhs);
            const auto activationView=activation?analysis::slicePlanarRows(*activation,logicalSide*32,32):std::nullopt;
            if(activation && !activationView)return op.emitError("invalid MXM activation word view");
            if(!iwColumns)
                attention_detail::emitSxm(r,loc,capture,side,"transpose",{16,17},{18,19},map,"wide_matrix",-1,-1,-1,tiles,period);
            for(int byte=0;byte<2;++byte) {
                const auto rd=*target.transport_latency(target::StreamEndpoint::Mem,target::StreamEndpoint::SxmInput,target::StreamDirection::East,id(rhs,byte));
                const auto ar=*target.transport_latency(target::StreamEndpoint::Mem,target::StreamEndpoint::MxmActivation,target::StreamDirection::East,id(lhs,byte));
                // RHS is [head,K,N32]; LHS is [head*M32,K] in planar words.
                  if(iwColumns) {
                      const auto delay=target.transport_latency(target::StreamEndpoint::Mem,
                          target::StreamEndpoint::MxmWeight,target::StreamDirection::East,id(rhs,byte));
                      if(!delay)return op.emitError("column words require a MEM-to-MXM weight route");
                      auto access=*columnView;
                      if(direct) {
                          // Shift register loads N-1 first. Reverse the two
                          // within-tile indices only, retaining K tile order.
                          access.offset+=(access.rows/access.rowChunk-1)*access.groupStride+
                                         (access.rowChunk-1)*access.rowStride;
                          access.rowStride=-access.rowStride;
                          access.groupStride=-access.groupStride;
                      }
                      emitPlanarReadDomain(r,loc,target,load-(direct?hop(id(rhs,byte)):*delay),
                          side*target.memory().slices_per_hemisphere+id(rhs,byte),
                          field(rhs,"base_row"),direct ? rtl::Config::raw_weight_lo+byte : 18+byte,field(rhs,"bank"),access,jobs,period);
                      if(direct)op->getPrevNode()->setAttr("delay3",r.getBoolAttr(true));
                  } else if(auto segments=rhs.getAs<mlir::ArrayAttr>("mxm_rhs_segments")) {
                      for(auto attribute:segments) {
                          const auto source=llvm::cast<mlir::DictionaryAttr>(attribute);
                          const int64_t begin=field(source,"logical_begin"),count=field(source,"word_count");
                          if(begin/k!=logicalSide)continue;
                          const auto delay=target.transport_latency(target::StreamEndpoint::Mem,
                              target::StreamEndpoint::SxmInput,target::StreamDirection::East,id(source,byte));
                          if(!delay)return op.emitError("segmented RHS requires a MEM-to-SXM route");
                          direct_domain_detail::emitMem3D(r,loc,target,capture+(begin%k/32)*period-*delay,
                              side*target.memory().slices_per_hemisphere+id(source,byte),"read",
                              field(source,"base_row"),16+byte,32,1,1,count/32,period,32,1,1,0,-1,field(source,"bank"));
                      }
                  } else {
                      direct_domain_detail::emitMem3D(r,loc,target,capture-rd,
                          side*target.memory().slices_per_hemisphere+id(rhs,byte),"read",
                          field(rhs,"base_row")+(partition(rhs)?0:logicalSide*k),16+byte,
                          32,1,1,tiles,period,32,1,1,0,-1,field(rhs,"bank"));
                  }
                const int64_t physicalSlice=side*target.memory().slices_per_hemisphere+id(lhs,byte);
                const auto activationCycle=compute-(direct?hop(id(lhs,byte)):ar);
                if(activationView) {
                    auto read=*activationView;
                    if(blocks>1)read.columnStride=0;
                    emitPlanarReadDomain(r,loc,target,activationCycle,physicalSlice,field(lhs,"base_row"),
                        activationBase+byte,field(lhs,"bank"),read,jobs,period);
                } else
                    direct_domain_detail::emitMem3D(r,loc,target,activationCycle,physicalSlice,"read",
                        field(lhs,"base_row")+(partition(lhs)?0:logicalSide*32),activationBase+byte,
                        32,1,1,jobs,period,blocks>1?0:(partition(lhs)?32:64),1,1,0,-1,field(lhs,"bank"));
                if(direct)op->getPrevNode()->setAttr("delay3",r.getBoolAttr(true));
            }
            if(direct) {
                for(int64_t t=0;t<jobs;++t) {
                    mlir::OperationState state(loc,NativeW8TileOp::getOperationName());
                    const auto attr=[&](llvm::StringRef key,int64_t value) {
                        state.addAttribute(key,r.getI64IntegerAttr(value));
                    };
                    attr("cycle",load+t*period);attr("load_offset",0);attr("compute_offset",compute-load);
                    attr("unit_id",side);attr("tokens",32);attr("weight_stream",rtl::Config::raw_weight_lo);
                    attr("activation_stream",activationBase);attr("result_stream",StreamId::West(resultBase).packed());
                    attr("accumulator_row",0);
                    state.addAttribute("weight_format",r.getStringAttr("raw_bf16"));
                    state.addAttribute("parameter_streams",r.getDenseI32ArrayAttr({19,20,21,22,23}));
                    state.addAttribute("buffer",r.getBoolAttr(t%2));
                    state.addAttribute("bf16_output",r.getBoolAttr(nativeNarrow && t+1==jobs));
                    state.addAttribute("backend",r.getStringAttr(tiles==1?"direct_out":
                        t==0?"store":t+1==tiles?"acc_out":"acc_store"));
                    r.create(state);
                }
            } else {
            attention_detail::MxmDomain3D iw;
            iw.repeat_count=32;iw.repeat_weight_column_stride=1;
            iw.wave_count=tiles;iw.wave_interval=period;iw.weight_buffer_mode="toggle_dim1";
            attention_detail::emitMxm3D(r,loc,load,side,"iw",0,0,0,0,0,1,"stream",true,"vector",0,"bf16","direct16","",iw,18);
            auto cm=iw;cm.repeat_weight_column_stride=0;
            cm.terminal_dimension=1;cm.terminal_accumulator_destination="stream";
            cm.terminal_accumulator_clear=true;cm.terminal_accumulator_output_format="fp32";
            attention_detail::emitMxm3D(r,loc,compute,side,"compute",0,0,4,epilogue?side*16:24,0,1,
                "sram",false,"block",0,"bf16","direct16","",cm);
            }
            for(int byte=0;byte<4;++byte) {
                if(epilogue)mem(prior,byte,side,arrival-1-id(prior,byte)/4,"read",
                    partition(prior)?0:(inputEastFirst?side:1-side)*32,32+side*16+4+byte);
                if((cast || nativeNarrow) && byte>=2)continue;
                const auto wr=epilogue?2+int(bool(cast))+id(out,byte)/4:
                    *target.transport_latency(target::StreamEndpoint::VxmBridgeResult,target::StreamEndpoint::Mem,target::StreamDirection::East,id(out,byte));
                if(blocks==1)
                    mem(out,byte,1-side,arrival+wr,"write",partition(out)?0:(1-side)*32,epilogue?side*8+byte:resultBase+byte);
                else
                    direct_domain_detail::emitMem3D(r,loc,target,arrival+wr,
                        (1-side)*target.memory().slices_per_hemisphere+id(out,byte),"write",
                        field(out,"base_row")+(partition(out)?0:(1-side)*32),resultBase+byte,
                        32,1,1,blocks,period,partition(out)?32:64,1,1,0,-1,field(out,"bank"));
                // One complete output tile followed by the last superlane.
                const int64_t drain=direct?32+target.throughput().tile_rows:64;
                cursor=std::max(cursor,arrival+wr+(blocks-1)*period+drain);
            }
        }
        if(epilogue) {
            auto add=ffn_detail::create_vxm(r,loc,op.getLhs(),epilogue.getRhs(),epilogue.getResult().getType(),arrival-1,0,"add",
                "stream_f32",0,0.f,"stream_f32",4,0.f,"fp32",-1,32,1,"east","west",-1,false,false,true,false,2);
            add->setAttr("lhs_stream_source",r.getStringAttr("local"));add->setAttr("rhs_stream_source",r.getStringAttr("local"));
            ffn_detail::create_vxm(r,loc,op.getLhs(),epilogue.getRhs(),tail.getResult().getType(),arrival-1,1,cast?"multiply":"bypass",
                "previous",0,0.f,"immediate",0,cast?1.f:0.f,cast?"bf16":"fp32",0,32,1,"east","west",-1,false,false,true,false,2);
        }
        timeline("head_matmul.continuous_k",capture,cursor);
    } else if(singleBf16) {
        // Native BF16 operands already occupy two byte planes. FP32 operands
        // retain the existing upper-plane BF16 interpretation. This changes
        // only the MEM source addresses, not MXM arithmetic or accumulation.
        const int lhsPlane=op.getLhs().getType().getElementType().isBF16()?0:2;
        const int rhsPlane=op.getRhs().getType().getElementType().isBF16()?0:2;
        const auto eastFirst=[](mlir::DictionaryAttr p) {
            return p.getAs<mlir::StringAttr>("kind").getValue()!="token_partition_planar";
        };
        const auto mirrored=[](mlir::DictionaryAttr p) {
            const auto kind=p.getAs<mlir::StringAttr>("kind").getValue();
            return p.getAs<mlir::StringAttr>("hemisphere").getValue()=="both" &&
                (p.get("mxm_lhs_head_rows") || kind=="fp16_pair_planar" || kind=="fp32_quad_planar");
        };
        // Replicated A/B contain both logical head halves on either side.
        // Select the local half already held by a partitioned prior sum;
        // this avoids mirroring that sum between successive K reductions.
        const bool selectPriorHalf=epilogue && prior && partition(prior) && mirrored(lhs) && mirrored(rhs);
        const bool inputEastFirst=selectPriorHalf?eastFirst(prior):eastFirst(lhs);
        if(epilogue && (!prior || prior.getAs<mlir::ArrayAttr>("slices").size()!=4 ||
            prior.getAs<mlir::StringAttr>("hemisphere").getValue()!="both" ||
            eastFirst(lhs)!=eastFirst(rhs) || (partition(prior) && eastFirst(prior)!=inputEastFirst) ||
            (!partition(prior) && prior.getAs<mlir::StringAttr>("kind").getValue()!="fp32_quad_planar")))
            return op.emitError("MXM add needs a mirrored FP32 prior or a partition matching the MXM input head order");
        if(target.throughput().mxm_weight_buffers<2 || !target.supports_mxm_weight_activation_overlap())
            return op.emitError("streaming head_matmul requires two overlapping MXM weight buffers");
        const auto sxmToWeight=target.transport_latency(target::StreamEndpoint::SxmResult,
            target::StreamEndpoint::MxmWeight,target::StreamDirection::East,0);
        if(!sxmToWeight)return op.emitError("head_matmul requires SXM-to-MXM weight routing");
        const int64_t capture=96,load=capture+ftlpu::software::sxm_timing::wide_tile::output_offset+*sxmToWeight,compute=load+32,jobs=half*blocks;
        const auto domainMem=[&](mlir::DictionaryAttr p,int byte,int side,int64_t at,
                                llvm::StringRef opcode,int stream,int64_t blockStride,int logicalSide=-1) {
            if(opcode=="read")if(auto source=analysis::decodePlanarRead(p)) {
                if(half!=1)llvm::report_fatal_error("planar matrix access requires one head per hemisphere");
                auto access=analysis::slicePlanarRows(*source,(logicalSide<0?side:logicalSide)*rows,rows);
                if(!access)llvm::report_fatal_error("matrix row view cannot form READ3D");
                if(!blockStride)access->columnStride=0;
                emitPlanarReadDomain(r,loc,target,at,
                    side*target.memory().slices_per_hemisphere+id(p,byte),field(p,"base_row"),
                    stream,field(p,"bank"),*access,blocks);
                return;
            }
            direct_domain_detail::emitMem3D(r,loc,target,at,
                side*target.memory().slices_per_hemisphere+id(p,byte),opcode,
                field(p,"base_row")+(partition(p)?0:(logicalSide<0?side:logicalSide)*rows),stream,
                32,1,1,blocks,32,blockStride,half,blocks*32,32,-1,field(p,"bank"));
        };
        const auto returning=*target.transport_latency(target::StreamEndpoint::MxmResult,target::StreamEndpoint::Mem,target::StreamDirection::West,0)
            +*target.transport_latency(target::StreamEndpoint::Mem,target::StreamEndpoint::VxmInput,target::StreamDirection::West,0);
        const int64_t arrival=compute+target.mxm_first_result_latency()+returning;
        for(int side=0;side<2;++side) {
            // Input ports 16/17 continue past SXM while the next tile arrives.
            // Use different East output ports 18/19 to avoid fabric collisions.
            attention_detail::emitSxm(r,loc,capture,side,"transpose",{16,17},{18,19},map,"wide_matrix",-1,-1,-1,jobs,32);
            for(int byte=0;byte<2;++byte) {
                const auto rd=*target.transport_latency(target::StreamEndpoint::Mem,target::StreamEndpoint::SxmInput,target::StreamDirection::East,id(rhs,byte+rhsPlane));
                const int logicalSide=inputEastFirst?side:1-side;
                domainMem(rhs,byte+rhsPlane,side,capture-rd,"read",16+byte,partition(rhs)?rows:heads*32,
                    selectPriorHalf?logicalSide:side);
                const int lhsHead=selectPriorHalf?logicalSide:side;
                if(auto headRows=lhs.getAs<mlir::ArrayAttr>("mxm_lhs_head_rows")) {
                    const int64_t base=llvm::cast<mlir::IntegerAttr>(headRows[lhsHead]).getInt();
                    // Residue j supplies tokens j, j+8, j+16, j+24. Each
                    // subsequent output-column tile consumes that same input.
                    for(int residue=0;residue<8;++residue) {
                        const auto slice=id(lhs,2*residue+byte);
                        const auto delay=target.transport_latency(target::StreamEndpoint::Mem,
                            target::StreamEndpoint::MxmActivation,target::StreamDirection::East,slice);
                        if(!delay)return op.emitError("missing distributed MEM-to-MXM route");
                        direct_domain_detail::emitMem3D(r,loc,target,compute+residue-*delay,
                            side*target.memory().slices_per_hemisphere+slice,"read",base,
                            4+byte,4,8,1,blocks,32,0,1,1,0,-1,field(lhs,"bank"));
                    }
                } else {
                    const auto ar=*target.transport_latency(target::StreamEndpoint::Mem,
                        target::StreamEndpoint::MxmActivation,target::StreamDirection::East,id(lhs,byte+lhsPlane));
                    domainMem(lhs,byte+lhsPlane,side,compute-ar,"read",4+byte,0,lhsHead);
                }
            }
            attention_detail::MxmDomain3D iw;
            iw.repeat_count=32;iw.repeat_weight_column_stride=1;
            iw.wave_count=jobs;iw.wave_interval=32;iw.weight_buffer_mode="toggle_dim1";
            attention_detail::emitMxm3D(r,loc,load,side,"iw",0,0,0,0,0,1,"stream",true,"vector",0,"bf16","direct16","",iw,18);
            auto cm=iw;cm.repeat_weight_column_stride=0;
            attention_detail::emitMxm3D(r,loc,compute,side,"compute",0,0,4,epilogue?side*16:24,0,1,"stream",true,"block",0,"bf16","direct16","fp32",cm);
            for(int byte=0;byte<4;++byte) {
                if(epilogue) {
                    const int logicalSide=inputEastFirst?side:1-side;
                    direct_domain_detail::emitMem3D(r,loc,target,arrival-1-id(prior,byte)/4,
                        side*target.memory().slices_per_hemisphere+id(prior,byte),"read",
                        field(prior,"base_row")+(partition(prior)?0:logicalSide*rows),32+side*16+4+byte,
                        32,1,1,blocks,32,partition(prior)?rows:heads*32,half,blocks*32,32,-1,field(prior,"bank"));
                }
                if(cast && byte>=2)continue;
                const auto wr=epilogue?2+int(bool(cast))+id(out,byte)/4:
                    *target.transport_latency(target::StreamEndpoint::VxmBridgeResult,target::StreamEndpoint::Mem,target::StreamDirection::East,id(out,byte));
                domainMem(out,byte,1-side,arrival+wr,"write",epilogue?side*8+byte:24+byte,rows);
                cursor=std::max(cursor,arrival+wr+jobs*32+32);
            }
        }
        if(epilogue) {
            auto add=ffn_detail::create_vxm(r,loc,op.getLhs(),epilogue.getRhs(),epilogue.getResult().getType(),arrival-1,0,"add",
                "stream_f32",0,0.f,"stream_f32",4,0.f,"fp32",-1,jobs*32,1,"east","west",-1,false,false,true,false,2);
            add->setAttr("lhs_stream_source",r.getStringAttr("local"));add->setAttr("rhs_stream_source",r.getStringAttr("local"));
            ffn_detail::create_vxm(r,loc,op.getLhs(),epilogue.getRhs(),tail.getResult().getType(),arrival-1,1,cast?"multiply":"bypass",
                "previous",0,0.f,"immediate",0,cast?1.f:0.f,cast?"bf16":"fp32",0,jobs*32,1,"east","west",-1,false,false,true,false,2);
        }
        timeline("head_matmul.sxm_to_mxm",capture,cursor);
    } else for(int64_t pair=0;pair<half;++pair) {
        if(inverse) {
            auto t0=get("solve_mxm.t0"),t1=get("solve_mxm.t1"),p0=get("solve_mxm.p0"),p1=get("solve_mxm.p1");
            const auto start=cursor;int64_t end=start;
            for(int side=0;side<2;++side)for(int byte=0;byte<4;++byte) {
                mem(rhs,byte,side,start-1-id(rhs,byte)/4,"read",address(rhs,pair,side),32+side*16+byte);
                mem(lhs,byte,side,start-1-id(lhs,byte)/4,"read",address(lhs,pair,side),32+side*16+4+byte);
                mem(t0,byte,1-side,start+2+id(t0,byte)/4,"write",0,side*8+byte);
                end=std::max(end,start+2+id(t0,byte)/4+32);
            }
            alu(start-1,"subtract");timeline("unit_lower_inverse.I_minus_L",start,end);cursor=end+32;
            product(lhs,lhs,p0,pair,0,true,true,false,{},"unit_lower_inverse.L2");
            for(int round=0;round<4;++round) {
                const bool last=round==3;
                product(p0,t0,last?out:t1,pair,0,false,false,last,t0,"unit_lower_inverse.update_T");
                if(!last)product(p0,p0,p1,pair,0,false,false,false,{},"unit_lower_inverse.square_P");
                std::swap(t0,t1);std::swap(p0,p1);
            }
        } else for(int64_t block=0;block<blocks;++block) {
            product(lhs,rhs,out,pair,block,true,true,true,{},"head_matmul.TB");
        }
    }
    timeline(inverse?"unit_lower_inverse.mxm":"head_matmul.mxm",timelineStart,cursor);
    mlir::OperationState binding(loc,BindingOp::getOperationName());binding.addTypes(tail.getResult().getType());
    binding.addAttributes({r.getNamedAttr("index",r.getI64IntegerAttr(0)),r.getNamedAttr("access",r.getStringAttr("output")),
        r.getNamedAttr("role",r.getStringAttr("result")),r.getNamedAttr("bytes",r.getI64IntegerAttr(tail.getResult().getType().getNumElements()*(cast || nativeNarrow?2:4))),r.getNamedAttr("placement",out)});
    r.replaceOp(tail,llvm::cast<BindingOp>(r.create(binding)).getValue());
    if(cast)r.eraseOp(epilogue);
    if(epilogue)r.eraseOp(op);
    return mlir::success();
}
