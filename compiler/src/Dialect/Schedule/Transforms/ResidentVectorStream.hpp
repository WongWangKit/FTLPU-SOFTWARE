// One mirrored planar word per iteration. Resident control is shared by
// both chains. Only the last iteration retires the configuration.
mlir::LogicalResult emitResidentVectorStream(mlir::IRRewriter& r,
    llvm::ArrayRef<stream::VxmOp> chain, const target::LPUTargetModel& target,
    Storage lhs, Storage rhs, Storage out, int64_t columns, bool squareSum)
{
    auto op=chain.front(), tail=chain.back();
    const auto loc=op.getLoc();
    auto x=op.getLhs().getType(), y=op.getRhs().getType(), z=tail.getResult().getType();
    const int64_t rows=x.getDimSize(0);
    const auto kind=op.getKind();
    const bool reduce=squareSum || reduceAlongRows(op);
    // A single reader can square its operand in Q1, add an immediate
    // in Q2 and optionally feed the Q3 reciprocal LUT without a spill.
    auto secondStage=chain.size()>1?chain[1]:op;
    const bool squareAdd=(chain.size()==2 || chain.size()==3) && !reduce &&
        kind=="multiply" && !op.getUseImmediate() && op.getLhs()==op.getRhs() &&
        x.getElementType().isF32() && z.getElementType().isF32() &&
        op.getResult().getType().getElementType().isF32() &&
        secondStage.getKind()=="add" && secondStage.getUseImmediate() &&
        !secondStage.getReduce() && secondStage.getLhs()==op.getResult() &&
        secondStage.getResult().getType().getElementType().isF32() &&
        (chain.size()==2 || (tail.getKind()=="reciprocal" && tail.getUseImmediate() &&
                             !tail.getReduce() && tail.getLhs()==secondStage.getResult()));
    const bool square=squareSum || squareAdd || (chain.size()==1 && kind=="multiply" &&
        !op.getUseImmediate() && op.getLhs()==op.getRhs() && !reduce);
    const bool binary=!op.getUseImmediate() && kind!="cast" && !square;
    const bool fullL=x.getElementType().isF32(), fullR=binary && y.getElementType().isF32();
    const bool narrow=z.getElementType().isBF16();
    if (!lhs.both || (binary && !rhs.both) || lhs.tokenPartition || rhs.tokenPartition ||
        out.tokenPartition || tail->hasAttr("ftlpu.vector_result_tile_transpose") ||
        (!fullL && !x.getElementType().isBF16()) ||
        (binary && !fullR && !y.getElementType().isBF16()) ||
        (!narrow && !z.getElementType().isF32()) || rows<1 || rows>native::maxResidentRows ||
        z.getDimSize(0)!=(reduce?1:rows) || z.getDimSize(1)!=x.getDimSize(1) ||
        (op.getReduce() && !reduce))
        return op.emitError("resident VXM needs mirrored BF16/FP32 planar operands and a supported row domain");
    const bool coefficient=binary && y.getDimSize(1)==1 &&
        packedUpdate(op->getParentOfType<mlir::func::FuncOp>());
    if (binary && ((!coefficient && y.getDimSize(1)!=x.getDimSize(1)) ||
        (y.getDimSize(0)!=rows && y.getDimSize(0)!=1)))
        return op.emitError("unsupported resident VXM broadcast");
    // Only the previous stage, the unchanged head LHS and a stage-local
    // immediate are used. In particular, never read Original across frames.
    const bool inlineBasic=[&] {
        if(chain.size()<2 || chain.size()>4 || reduce || narrow || square ||
           (!op.getUseImmediate() && op.getLhs()==op.getRhs()) ||
           op->getParentOfType<mlir::func::FuncOp>()->hasAttr("window_reads"))
            return false;
        bool usesOriginal=false;
        mlir::Value previous=op.getLhs();
        for(auto stage:chain) {
            const auto k=stage.getKind();
            if ((k!="multiply" && k!="add" && k!="max" && k!="negate") ||
                stage.getLhs()!=previous || !stage.getResult().getType().getElementType().isF32() ||
                stage.getReduce()) return false;
            if(stage!=op && !stage.getUseImmediate()) {
                if(stage.getRhs()!=op.getLhs())return false;
                usesOriginal=true;
            }
            previous=stage.getResult();
        }
        // The second slot of a binary FP32 product can also
        // canonicalize a signed zero using its own immediate.
        return usesOriginal || (chain.size()==2 && binary && fullL && fullR &&
            kind=="multiply" && tail.getKind()=="add" && tail.getUseImmediate() &&
            tail.getImmediate().isPosZero());
    }();
    if (!squareAdd && !inlineBasic && (chain.size()>2 || (chain.size()==2 && !squareSum &&
        (tail.getLhs()!=op.getResult() || (!native::lutSuffix(tail.getKind())) ||
         !tail.getUseImmediate() || !op.getResult().getType().getElementType().isF32()))))
        return op.emitError("unsupported resident VXM chain");
    VxmCommand command;
    auto &resident=command.resident;
    auto &cfg=resident.config;
    // Only a pure conversion may round at ingress. Scaling still consumes
    // FP32 operands and retains its original FP32 spill policy.
    const bool convert=fullL && narrow && !binary && !reduce && chain.size()==1 &&
        native::pureConversion(kind,op.getImmediate().convertToFloat()) &&
        op->getParentOfType<mlir::ModuleOp>()->hasAttr("ftlpu.vxm_rne_boundaries");
    cfg.global.compute=convert?rtl::Format::Bf16:rtl::Format::Fp32;
    cfg.global.lhs=fullL?rtl::Format::Fp32:rtl::Format::Bf16;
    cfg.global.rhs=fullR?rtl::Format::Fp32:rtl::Format::Bf16;
    cfg.global.lhs_bits=fullL;
    cfg.global.rhs_bits=fullR;
    const bool rsqrt=tail.getKind()=="rsqrt";
    const bool logarithm=tail.getKind()=="log";
    const bool reciprocal=tail.getKind()=="reciprocal" || rsqrt || logarithm;
    const bool exponential=tail.getKind()=="exp";
    // Q3 and Q7 each have a direct two-stage path through the preceding
    // even head. Keep the LUT and the output port, move the input to
    // that head, and avoid two pass-through stages on every repeat.
    const bool shortReciprocal=reciprocal && !logarithm && !rsqrt && chain.size()==1 &&
        fullL && !binary && !narrow && !reduce &&
        op->getParentOfType<mlir::func::FuncOp>()->hasAttr("ftlpu.row_chain_scratch");
    cfg.global.chain=((reciprocal && !shortReciprocal) || squareSum || squareAdd ||
                      (inlineBasic && chain.size()>2))?1:0;
    const unsigned length=2u<<cfg.global.chain;
    std::fill_n(cfg.active.begin(),length,true);
    unsigned head=0;
    if (squareSum) {
        // Q0 forwards x, Q1 multiplies by Original, Q2 forwards the FP32
        // product and Q3 accumulates in the original feature order.
        if (tail.getRhs()!=op.getResult() || !out.both || columns!=1)
            return op.emitError("resident square sum needs one mirrored FP32 result word");
        cfg.words[3]=24|1;
    } else if (reduce) {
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
        else if (kind=="negate" && !binary) head=static_cast<unsigned>(rtl::VxmOperation::Negate);
        else if (kind=="max") head=5;
        else if (kind!="cast" && !native::lutSuffix(kind) && kind!="rsqrt")
            return op.emitError("unsupported resident VXM operation: ")<<kind;
        if (exponential) cfg.words[1]=6;
        if (reciprocal) cfg.words[3]=logarithm?0x26:rsqrt?7:6;
    }
    int64_t extraMultiplies=0;
    if(inlineBasic) {
        for(unsigned q=1;q<chain.size();++q) {
            auto step=chain[q];
            auto kind=step.getKind();
            unsigned opcode=kind=="multiply"?3:kind=="max"?5:kind=="add"?1:
                static_cast<unsigned>(rtl::VxmOperation::Negate);
            extraMultiplies+=kind=="multiply";
            cfg.words[q]=opcode;
            if(step.getUseImmediate()) {
                cfg.words[q]|=q%2?16:64;
                command.immediate[q]=std::bit_cast<uint32_t>(step.getImmediate().convertToFloat());
            }
        }
    }
    if(convert) head=0;
    cfg.words[0]=head|(binary?0:32);
    if (!binary) command.immediate[0]=head?std::bit_cast<uint32_t>(op.getImmediate().convertToFloat()):0u;
    // Q0 forwards x and Q1 multiplies by Original. Only one MEM port reads x.
    if(square) { cfg.words[0]=32; cfg.words[1]=3; command.immediate[0]=0; }
    if (squareAdd) {
        cfg.words[2]=1|64;
        command.immediate[2]=std::bit_cast<uint32_t>(secondStage.getImmediate().convertToFloat());
    }
    resident.accumulate=reduce;
    resident.output_each=!reduce;
    resident.count=rows;
    resident.interval=1; // execute_ready is asserted after the last pending stage accepts
    const bool sharedLut=reciprocal || exponential;
    const auto [input,latency,ii,frame]=native::resident_vector_timing(
        target.streams().system_register_columns+target.throughput().tile_rows+2,
        target.throughput().tile_rows,rows,length,fullL||fullR,
        int64_t(head==3 || squareSum)+extraMultiplies,sharedLut,sharedLut);
    auto owner=op->getParentOfType<mlir::func::FuncOp>()->getAttrOfType<mlir::IntegerAttr>("ftlpu.paired_column_reader");
    if(owner && (columns!=2 || coefficient || !out.both || owner.getInt()<0 || owner.getInt()>1))
        return op.emitError("paired VXM columns require two independent planar words");
    const int64_t frames=owner?1:columns;
    auto function=op->getParentOfType<mlir::func::FuncOp>();
    if(auto aux=function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch")) {
        if(!owner || reduce || rows%2 || coefficient || !out.both ||
           aux.size()%(binary?3:2) || (binary && y.getDimSize(0)!=rows) ||
           function->hasAttr("native_scale_taps") || function->hasAttr("window_reads"))
            return op.emitError("invalid paired row chain ports");
        const int width=binary?3:2, heads=1+aux.size()/width;
        if((heads!=2 && heads!=4) || rows%heads ||
           (heads==4 && (sharedLut || length!=2)))
            return op.emitError("illegal resident head partition");
        auto scratch=[&](int h,int port) {
            return storageOf(llvm::cast<mlir::DictionaryAttr>(aux[(h-1)*width+port]));
        };
        const int firstQ=shortReciprocal?2:0;
        const int qstride=8/heads;
        if(shortReciprocal) {
            cfg.active[0]=cfg.active[1]=false;
            cfg.active[2]=cfg.active[3]=true;
            cfg.words[2]=cfg.words[0];
            cfg.words[0]=0;
            command.immediate[2]=command.immediate[0];
            command.immediate[0].reset();
        }
        const int64_t count=rows/heads, perSide=target.memory().slices_per_hemisphere;
        const auto group=target.streams().mem_slices_per_register_group;
        const int64_t reverse=target.streams().streams_per_direction;
        // The resident controller releases its last pending stage on
        // acceptance. For full-width products at the tail only, the
        // extra multiplier latency affects result arrival, not admission
        // of the next input. Keep the full latency for the last drain.
        const bool tailProduct=fullL && !narrow && !sharedLut &&
            (square || (inlineBasic && chain.size()==length &&
                        tail.getKind()=="multiply"));
        constexpr int64_t productDelay=hw::config::kVxmMultiplyCycles;
        constexpr int64_t basicDelay=hw::config::kVxmBasicCycles;
        const int64_t overlap=tailProduct?std::max<int64_t>(0,productDelay-basicDelay):0;
        const int64_t skew=sharedLut?2:0;
        int64_t period=ii+skew-overlap;
        // Four unary streams arrive one edge apart at a common LUT.
        // The next execute waits for the last pending request, not for
        // that request's result. Reserve the non-pipelined LUT between
        // consecutive requests on each stage, including its release edge.
        if(heads==2 && fullL && !binary && !narrow && length==2 &&
           ((exponential && head==3 && cfg.words[1]==6) || shortReciprocal)) {
            constexpr int64_t lut=hw::config::kVxmSpecialCycles;
            const int64_t lastInput=2*heads-1;
            const int64_t nextExecute=latency-(lut-basicDelay)+lastInput+1;
            period=std::max(lut+1,nextExecute);
        }
        for(int h=1;h<heads;++h)for(unsigned q=firstQ;q<firstQ+length;++q) {
            cfg.active[q+h*qstride]=cfg.active[q];
            cfg.words[q+h*qstride]=cfg.words[q];
            command.immediate[q+h*qstride]=command.immediate[q];
        }
        // Split only whole contiguous columns. The second half needs its
        // own queues for both operands as well as the retiring result.
        auto mem=[&](Storage h,int b,int side,bool read,int64_t at,
                     int port,int64_t offset,int64_t stride,bool half=false) {
            direct_domain_detail::emitMemDomain(r,loc,target,at,side*perSide+h.slice+b,
                read?"read":"write",h.base+offset,port,half?count/2:count,stride,1,
                1,1,0,1,1,0,-1,h.bank);
        };
        auto copy=[&](Storage src,Storage dst,int planes,int side,int64_t at,
                      int64_t from,int64_t to,int port,bool secondQuarter=false) {
            auto end=at;
            for(int b=0;b<planes;++b) {
                const int64_t hop=(dst.slice+b)/group-(src.slice+b)/group;
                if(!hop)return int64_t(-1);
                // Unary staging finishes before its arithmetic input is
                // consumed, and output assembly starts after the drain.
                // A reverse four-byte copy can reuse two input SR pairs,
                // leaving the intervening pair free for asynchronous RX.
                const bool paired=hop<0 && !binary && reverse==32 && planes==4 &&
                    function->hasAttr("ftlpu.reuse_row_chain_ports");
                // Simultaneous split reads use separate input pairs even
                // when both transfers travel toward the VXM.
                const int bytePort=paired ? (b/2)*4+b%2+(secondQuarter?4:0) : b;
                const int id=port+bytePort+(hop<0?reverse:0);
                mem(src,b,side,true,at,id,from,1);
                mem(dst,b,side,false,at+std::abs(hop),id,to,1);
                end=std::max(end,at+std::abs(hop)+count);
            }
            return end;
        };
        int64_t start=0;
        const auto previousInput=function->getAttrOfType<mlir::IntegerAttr>("ftlpu.previous_row_chain_input");
        const bool keepOutput=function->hasAttr("ftlpu.keep_row_chain_output");
        const bool subdivide=function->hasAttr("ftlpu.subdivide_row_chains");
        const auto continuations=function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_continuations");
        if(bool(continuations)!=function->hasAttr("ftlpu.stream_quarter_pairs") ||
           (continuations && (continuations.size()!=2 || heads!=2 || binary || !fullL ||
             narrow || !previousInput || previousInput.getInt()!=0 || count%2 || subdivide ||
             (lhs.access && (lhs.access->rowStride!=1 || lhs.access->offset ||
                 lhs.access->rowChunk!=rows || lhs.access->columnStride!=rows)))))
            return op.emitError("invalid paired quarter reader");
        if(subdivide && (binary || heads!=4 || !fullL || narrow || !previousInput ||
                         previousInput.getInt()!=0 || (lhs.access &&
                         (lhs.access->rowStride!=1 || lhs.access->offset || lhs.access->rowChunk!=rows ||
                          lhs.access->columnStride!=rows))))
            return op.emitError("invalid subdivided resident row chains");
        // A proven continuation of the unary input scratch, not a
        // generic second RHS view. Both reads stay within this frame.
        auto peer=function->getAttrOfType<mlir::DictionaryAttr>("ftlpu.split_peer_rhs");
        if(peer && (!binary || !fullL || !fullR || narrow || heads!=2 ||
                    !previousInput || previousInput.getInt()!=0 || reverse!=32 ||
                    rhs.access || lhs.access || peer!=aux[1] || group<=0))
            return op.emitError("invalid split peer RHS ports");
        const auto seedWrite=function->getAttrOfType<mlir::DictionaryAttr>("ftlpu.split_seed_write");
        const auto seedRead=function->getAttrOfType<mlir::DictionaryAttr>("ftlpu.split_seed_read");
        const bool heldRhs=function->hasAttr("ftlpu.retained_row_rhs");
        const bool heldLhs=function->hasAttr("ftlpu.retained_row_lhs");
        const bool splitRhs=function->hasAttr("ftlpu.split_half_rhs");
        if(splitRhs && (!binary || !fullL || !fullR || narrow || heads!=4 ||
           !previousInput || previousInput.getInt()!=0 || reverse!=32 ||
           seedWrite || seedRead || peer || continuations || subdivide ||
           heldLhs || heldRhs || lhs.access || rhs.access || length!=2 ||
           function->hasAttr("ftlpu.reuse_row_chain_ports")))
            return op.emitError("invalid split half RHS");
        const bool projectedLhs=function->hasAttr("ftlpu.projected_row_lhs");
        const bool projectedRhs=function->hasAttr("ftlpu.projected_row_rhs");
        auto rotatedBands=[&](bool right) {
            auto p=op->getAttrOfType<mlir::DictionaryAttr>(
                right?"ftlpu.vector_rhs_placement":"ftlpu.vector_lhs_placement");
            return p && p.getAs<mlir::UnitAttr>("rotate_read_bands");
        };
        const bool rotateLeft=rotatedBands(false),rotateRight=rotatedBands(true);
        if((rotateLeft && !projectedLhs) || (rotateRight && !projectedRhs))
            return op.emitError("rotated FP32 bands require a direct projection reader");
        if(projectedLhs && (!projectedRhs || previousInput || !lhs.access ||
           lhs.access->offset || lhs.access->rowStride!=1 || lhs.access->rowChunk!=rows ||
           lhs.access->columnStride))
            return op.emitError("invalid projected row LHS");
        if(projectedRhs && (!binary || !fullL || !fullR || narrow || kind!="add" ||
           reduce || heads!=4 || chain.size()!=1 ||
           (!projectedLhs && (!previousInput || previousInput.getInt()!=0)) ||
           continuations || subdivide || heldLhs || heldRhs || peer || seedRead || seedWrite ||
           !rhs.access || rhs.access->offset || rhs.access->rowStride!=1 ||
           rhs.access->rowChunk!=rows || rhs.access->columnStride))
            return op.emitError("invalid projected row RHS");
        if(heldLhs && (!binary || fullL || fullR || narrow || heads!=4 || seedWrite ||
           seedRead || peer || previousInput || continuations || subdivide || heldRhs ||
           (lhs.access && (lhs.access->offset || lhs.access->rowStride!=1 ||
             lhs.access->rowChunk!=rows || lhs.access->columnStride!=rows))))
            return op.emitError("invalid retained row LHS");
        if(heldRhs && (!binary || !fullR || narrow || heads!=4 || seedWrite ||
           seedRead || peer || previousInput || continuations || subdivide ||
           (rhs.access && (rhs.access->offset || rhs.access->rowStride!=1 ||
             rhs.access->rowChunk!=rows || rhs.access->columnStride!=rows))))
            return op.emitError("invalid retained row RHS");
        if(seedWrite || seedRead) {
            auto home=seedWrite?seedWrite:seedRead;
            auto size=home.getAs<mlir::IntegerAttr>("instruction_count");
            if(!size || size.getInt()!=rows/2 || !fullL || binary || narrow || peer ||
               length!=2 || reverse!=32 || rows%4 || subdivide || continuations ||
               (seedWrite && (heads!=4 || head!=1 || keepOutput || seedWrite!=aux[1])) ||
               (seedRead && (heads!=2 || !shortReciprocal || previousInput ||
                             !keepOutput || seedRead!=aux[0])))
                return op.emitError("invalid split seed reservation");
        }
        int64_t offset[2][2]{};
        Storage home[2][2]{{lhs,rhs},{lhs,rhs}};
        for(int side=0;side<2;++side)for(int i=0;i<(binary?2:1);++i) {
            auto &h=home[side][i];
            auto p=op->getAttrOfType<mlir::DictionaryAttr>(
                i?"ftlpu.vector_rhs_placement":"ftlpu.vector_lhs_placement");
            if(p)if(auto saved=p.getAs<mlir::DictionaryAttr>("native_read_home")) {
                auto binding=storageOf(saved);
                if(int64_t(binding.west)==side)h=binding;
            }
            const int64_t col=side^owner.getInt();
            if(h.access && (h.access->rowStride!=1 || h.access->rowChunk<rows))
                return op.emitError("paired row chain expects contiguous rows");
            offset[side][i]=h.access?h.access->offset+col*h.access->columnStride:col*rows;

            if(subdivide || (splitRhs && i==1)) {
                // Main and retained inputs hold two quarters each.
                // Move each upper quarter to its own queue. Use disjoint SR
                // ranges and wait for the longer of the two hops.
                for(int k : {1,3}) {
                    const auto end=copy(k==1?h:scratch(2,i),scratch(k,i),4,side,
                        0,(k==1?offset[side][i]:0)+count,0,k==1?16:20,k==3);
                    if(end<0)return op.emitError("subdivided input shares an SR group");
                    start=std::max(start,end);
                }
                continue;
            }
            if(seedRead)continue; // the high half is already present in scratch(1,0)
            if(previousInput && i==previousInput.getInt())continue;
            if((projectedRhs && i==1) || (projectedLhs && i==0))continue;
            if(((peer || heldRhs) && i==1) || (heldLhs && !i))continue;
            for(int k=1;k<heads;++k) {
                auto end=copy(h,scratch(k,i),(i?fullR:fullL)?4:2,side,(k-1)*count,
                              offset[side][i]+k*count,0,16+4*i);
                if(end<0)return op.emitError("paired row input shares an SR group");
                start=std::max(start,end);
            }
        }
        auto received=function->getAttrOfType<mlir::ArrayAttr>("ftlpu.peer_receive_halves");
        if(received && (!peer || received.size()!=2 || firstQ!=0 || length!=4 ||
                        continuations || subdivide || heldLhs || heldRhs))
            return op.emitError("invalid parallel peer receive pair");
        auto receive=[&](int part) {
            return storageOf(llvm::cast<mlir::DictionaryAttr>(received[part]));
        };
        if(peer) {
            const Storage staged=scratch(1,1);
            // Match the passive bridge of Scheduler::scalarDomain. The
            // opposite fabrics have independent reverse -> forward routes.
            // Complete each round on every superlane before reversing the
            // MEM queue roles. No VXM command consumes these streams here.
            auto exchange=[&](Storage from,Storage to,bool high,int64_t at,int stream) {
                int64_t last=at;
                for(int side=0;side<2;++side)for(int b=0;b<4;++b) {
                    const int64_t hop=(from.slice+b)/group+(to.slice+b)/group+2;
                    // The unary reader owns the opposite column. Its high
                    // rows are already in staged. D+count on either side
                    // is disjoint from the two live low bases 0 and rows.
                    const int64_t low=(side^owner.getInt()^1)*rows;
                    mem(from,b,side,true,at,reverse+stream+b,high?0:low,1);
                    mem(to,b,1-side,false,at+hop,stream+b,high && !received?count:0,1);
                    last=std::max(last,at+hop+count-1+int64_t(target.throughput().tile_rows));
                }
                return last;
            };
            if(received) {
                // Separate receive queues let the two disjoint SR groups
                // cross together. Retire all lanes before reusing SR16.
                const auto high=exchange(staged,receive(1),true,0,20);
                const auto low=exchange(rhs,receive(0),false,0,16);
                start=std::max(low,high);
            } else {
                start=exchange(staged,rhs,true,0,20);
                start=exchange(rhs,staged,false,start,20);
            }
        }
        // For local staging the frontier is the final destination write.
        // A split peer exchange includes the last superlane in the frontier.
        // In that case start the command only after the local lane has
        // finished writing. Keep both exchange rounds intact. The first
        // arithmetic read still follows the entire train and ICU refill.
        const bool stagedPeer=peer && !received && heads==2 && binary && fullL && fullR &&
            length==4 && firstQ==0 && !continuations && !subdivide;
        // A retained unary input has no local staging train. Its first
        // sample only needs the longest inbound route plus the full ICU
        // refill interval. The command and MEM wave share the same SL skew.
        // A split seed uses two retained halves. A quarter-pair reader
        // switches input homes at mid-count, keeping the same arrival
        // on both sides of the switch. Never borrow a shared port window.
        const bool directUnary=!start && (previousInput || seedRead) &&
            !binary && !peer && !received && !subdivide && fullL && length==2;
        const bool stagedInput=start && ((heads==4 && !peer) || stagedPeer) &&
            !narrow && !sharedLut;
        // Two independent peer receivers include all superlanes in start.
        // Keep the launch after both exchanges and the full refill before
        // the first MEM read. Only the input travel budget can shrink.
        const bool drainedPeer=received && !sharedLut;
        const bool shortenArrival=directUnary || drainedPeer;
        int64_t arrival=input;
        if((stagedInput || shortenArrival) && reverse==32 &&
           !function->hasAttr("ftlpu.reuse_row_chain_ports")) {
            constexpr int64_t refill=hw::kIcuFetchLatencyCycles+
                hw::kIcuMacroReservoirWords*hw::kIcuMacroImemRequestInitiationIntervalCycles+
                hw::kIcuMacroAdmissionLookahead;
            int64_t longest=0;
            for(int64_t slice=0;slice<perSide;++slice) {
                auto delay=target.transport_latency(target::StreamEndpoint::Mem,
                    target::StreamEndpoint::VxmInput,target::StreamDirection::West,slice);
                if(!delay) { longest=input; break; }
                longest=std::max<int64_t>(longest,*delay);
            }
            const auto lead=std::max<int64_t>(0,input-longest-refill);
            const int64_t skewBudget=stagedPeer?
                std::max<int64_t>(0,int64_t(target.throughput().tile_rows)-1):start;
            if(shortenArrival) arrival-=lead;
            else start-=std::min({start,lead,skewBudget});
        }
        resident.count=count;
        const auto duration=arrival+(count-1)*period+latency+target.throughput().tile_rows+3+skew;
        emitResidentDomain(r,loc,command,1,duration,start);
        auto drain=start+duration;
        auto issue=[&](Storage h,int side,bool read,int64_t edge,int port,int planes,int64_t off,bool half=false) {
            using E=target::StreamEndpoint;
            using D=target::StreamDirection;
            for(int b=0;b<planes;++b) {
                const auto delay=target.transport_latency(read?E::Mem:E::VxmResult,
                    read?E::VxmInput:E::Mem,read?D::West:D::East,h.slice+b).value();
                const auto at=edge+(read?-delay:delay)+b/2;
                mem(h,b,read?side:1-side,read,at,port+b%2,off,period,half);
                if(!read)drain=std::max<int64_t>(drain,at+(count-1)*period+1);
            }
        };
        for(int side=0;side<2;++side)for(int h=0;h<heads;++h) {
            const auto edge=start+arrival+(sharedLut?2*h+side:0);
            const auto port=32+side*16+2*(firstQ+qstride*h);
            const int leftHead=rotateLeft?(h^2):h, rightHead=rotateRight?(h^2):h;
            issue(leftHead?scratch(leftHead,0):home[side][0],side,true,edge,port,fullL?4:2,
                  leftHead?0:offset[side][0],bool(continuations));
            if(continuations) {
                auto next=storageOf(llvm::cast<mlir::DictionaryAttr>(continuations[h]));
                issue(next,side,true,edge+period*(count/2),port,4,0,true);
            }
            if(received)issue(receive(h),side,true,edge,port+2,4,0);
            else if(peer)issue(h?rhs:scratch(1,1),side,true,edge,port+2,4,h?count:0);
            else if(binary)issue(rightHead?scratch(rightHead,1):home[side][1],side,true,edge,port+2,fullR?4:2,
                            rightHead?0:offset[side][1]);
            // Only swap the two physical destinations. Arithmetic, ALU ports,
            // input order and the half-word row on each side are unchanged.
            const int writeHead=seedWrite && (h==1 || h==2)?3-h:h;
            issue(h?scratch(writeHead,width-1):out,side,false,edge+latency+(narrow && !convert),8*side+firstQ+qstride*h+length-2,narrow?2:4,
                  h?0:(side^owner.getInt())*rows);
        }
        if(seedWrite) {
            // The split seed binding proves that both source queues and
            // both destination queues are independent. Reuse the two
            // disjoint SR groups of the subdivided reader after the drain.
            // Keep h0 and h2 in place and join the two transfer tails.
            const int64_t begin=drain;
            for(int side=0;side<2;++side) {
                const int64_t low=(side^owner.getInt())*rows+count;
                const auto lo=copy(scratch(2,1),out,4,1-side,begin,0,low,20);
                const auto hi=copy(scratch(3,1),scratch(1,1),4,1-side,begin,0,count,16);
                if(lo<0 || hi<0)
                    return op.emitError("split seed reads its destination SR group");
                drain=std::max({drain,lo,hi});
            }
        } else if(!keepOutput)for(int h=1;h<heads;++h) {
            auto next=drain;
            for(int side=0;side<2;++side) {
                auto end=copy(scratch(h,width-1),out,narrow?2:4,1-side,drain,
                              0,(side^owner.getInt())*rows+h*count,20);
                if(end<0)return op.emitError("paired row output shares an SR group");
                next=std::max(next,end);
            }
            drain=next;
        }
        return mlir::success();
    }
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
                direct_domain_detail::emitMemDomain(r,loc,target,edge+(read?-delay:delay)+byte/2,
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
            direct_domain_detail::emitMemDomain(r,loc,target,edge+(read?-delay:delay),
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
