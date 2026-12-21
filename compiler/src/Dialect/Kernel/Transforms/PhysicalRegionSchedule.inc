using ResourceCalendar=fc::analysis::PhysicalResourceCalendar;
using PhysicalRegion=ResourceCalendar::Region;
ResourceCalendar resourceCalendar;
I physicalRowQuantum=0;
bool separatePlanarStreamDirections=false;

void fencePhysicalRegions(I end) { resourceCalendar.reset(end); }

I physicalStreamFlight() const {
  const auto &ports=s.target.streams();
  return 2*ports.system_register_columns+ports.mem_boundary_register_columns;
}

// A candidate with an existing partner or persistent state cannot be
// recolored or moved independently, even if all its SRAM rows are free.
static bool independentRegion(const Node &node) {
  return !node.recurrent && !node.nativeChunkwiseState && node.parallel<0 &&
      node.projectionSolvePeer<0 && node.projectionConvGroup<0 && node.pointwiseGroup<0 &&
      !node.residentProjectionInput && !node.streamedTransposeJoin;
}

static bool physicalTimelineFence(llvm::StringRef name) {
  // Linked iMEM markers may include the parent kernel's dotted prefix.
  return name.starts_with("imem.drain.") || name.contains(".imem.drain.") ||
         name.starts_with("c2c.window.binding:") || name=="common_barrier.drain_cost";
}

static bool physicalBindingFence(fc::schedule::BindingOp bind) {
  return integer(bind.getOperation(),"ready_cycle") ||
         field(bind.getPlacement(),"page_rows") || bind->hasAttr("runtime_prefetch");
}

static bool physicalPageFence(mlir::Operation *op) {
  return op->hasAttr("weight_page") || op->hasAttr("runtime_prefetch") ||
         op->hasAttr("weight_ready_cycle");
}

static constexpr I physicalIcuRefill() {
  return ftlpu::hw::kIcuFetchLatencyCycles+
      ftlpu::hw::kIcuMacroReservoirWords*ftlpu::hw::kIcuMacroImemRequestInitiationIntervalCycles+
      ftlpu::hw::kIcuMacroAdmissionLookahead;
}

I physicalTapWait() const {
  // A completed transfer already paid the skew through the final superlane.
  return std::max<I>(physicalIcuRefill(),physicalStreamFlight()-(s.target.throughput().tile_rows-1));
}

PhysicalRegion describePhysicalRegion(llvm::ArrayRef<mlir::Operation*> operations,
                                      bool anchoredWeightPage=false,bool knownPlanarRoutes=false,
                                      bool localFifo=false) {
  PhysicalRegion region;
  const auto &topology=s.target.streams();
  const auto &units=s.target.throughput();
  // Mirrored FIFO gathers only use local MEM -> SXM -> MEM routes.
  // Their outward capture IDs and inward VXM inputs are independent.
  knownPlanarRoutes |= localFifo;
  // Only closed raw-macro regions with concrete MEM reads and writes
  // can advance. Their transfer domains reserve the SR endpoints below.
  const bool residentStreams=planner.policies.get("ftlpu.vxm_output_each") && (!weightPingPong || inResidentAttention);
  const bool resident=residentStreams && !anchoredWeightPage &&
      llvm::any_of(operations,[](mlir::Operation *op) {
        auto m=llvm::dyn_cast<fc::schedule::MemTransferOp>(op);
        return m && m.getOpcode()=="read";
      }) && llvm::any_of(operations,[](mlir::Operation *op) {
        auto m=llvm::dyn_cast<fc::schedule::MemTransferOp>(op);
        return m && m.getOpcode()=="write";
      });
  const bool productWindow=activeActivationPage>=0 && llvm::any_of(operations,[](auto *op){
    return llvm::isa<fc::schedule::NativeVxmFramesOp>(op);
  });
  const bool nativeResident=(resident || productWindow || anchoredWeightPage) && llvm::any_of(operations,[](mlir::Operation *op){
    return llvm::isa<fc::schedule::NativeW8TileOp,fc::schedule::NativeVxmFramesOp>(op);
  });
  // A byte stream may be forwarded across the hemisphere boundary. Folding
  // directions and charging both fabrics is conservative for local traffic.
  const I flight=physicalStreamFlight();
  enum class Direction { Either, Forward, Reverse };
  const auto stream=[&](I id,I start,I end,Direction route=Direction::Either) {
    if(id<0 || id>=topology.encoded_streams) {region.fenceReason="unknown_stream";return;}
    const auto reserve=[&](I direction) {
      const I index=id%topology.streams_per_direction+direction*topology.streams_per_direction;
      region.reserveStream(index,start,end+flight);
    };
    // A page, its VXM frames and all sibling transfers share one
    // calendar. Never fold a passive copy onto forward SR alone while
    // the native regions reserve the reverse SR separately. A tap can
    // still be forwarding when the next local MEM read starts.
    if(!separatePlanarStreamDirections && !residentStreams &&
       activeActivationPage<0 && !anchoredWeightPage) {reserve(0);return;}
    // Both fabrics remain reserved for every region without a proved
    // endpoint direction. Local MEM/WS and the mirrored add use packed SRs.
    if((!knownPlanarRoutes && !nativeResident) || route!=Direction::Reverse)reserve(0);
    if((!knownPlanarRoutes && !nativeResident) || route!=Direction::Forward)reserve(1);
  };
  const auto allStreams=[&](I start,I end) {
    for(I id=0;id<topology.streams_per_direction;++id)stream(id,start,end);
  };
  const auto streamRange=[&](I base,I width,I start,I end,Direction route=Direction::Either) {
    if(base<0 || width<=0 || base%topology.streams_per_direction+width>topology.streams_per_direction) {
      region.fenceReason="unmodeled_stream_range";
      return;
    }
    for(I i=0;i<width;++i)stream(base+i,start,end,route);
  };
  // Give a reused ICU time to refill its bounded instruction reservoir.
  // The normal raw encoder and frontend remain responsible for validating
  // admission and the internal fetch cadence of every region.
  const I refill=physicalIcuRefill();
  // A K-tiled raw BF16 domain has independent load/compute queues.
  // The encoder and the ICU still check admission at every boundary.
  // A whole tile is long enough to fetch the successor while issuing.
  const bool tiledWs=nativeResident && resident && !pairedWindows.empty() &&
      units.mxm_rows>=refill && units.mxm_weight_buffers>=2 &&
      s.target.supports_mxm_weight_activation_overlap() &&
      llvm::any_of(operations,[&](mlir::Operation *op) {
        if(!llvm::isa<fc::schedule::NativeW8TileOp>(op))return false;
        auto fmt=op->getAttrOfType<mlir::StringAttr>("weight_format");
        return fmt && fmt.getValue()=="raw_bf16" && !integer(op,"load_offset") &&
               integer(op,"tokens")==units.mxm_rows;
      });
  // All regions sharing a calendar must use one partition of the bank.
  const PhysicalRegion::MemoryTiming timing{
      refill,(3-1)*(I(units.tile_rows)-1),I(s.target.memory().sram_depth_rows),
      std::max<I>(1,std::gcd<I,I>(units.tile_rows,physicalRowQuantum)),!pairedWindows.empty()};
  const auto mem=[&](I side,I slice,I bank,I start,I end,I lo,I hi,
                     bool reading,bool writing,bool delayed=false) {
    const bool prefetched=tiledWs && reading && !writing && end-start>=4*units.mxm_rows;
    region.reserveMemory(timing,side,slice,bank,start,end,lo,hi,reading,writing,prefetched,delayed);
  };
  // A rectangular affine domain reaches its extrema at corners. Blocked
  // outer groups and relocated indirect row bases keep a bank-wide hazard.
  const auto addressRange=[&](mlir::Operation *op,I base,I count,I stride) {
    if(op->hasAttr("outer_group_size"))return ResourceCalendar::Window{-1,-1};
    I lo=base,hi=base;
    const auto axis=[&](I n,I increment) {
      const I extent=(n-1)*increment;
      lo+=std::min<I>(0,extent);
      hi+=std::max<I>(0,extent);
    };
    axis(count,stride);
    axis(integer(op,"wave_count",1),integer(op,"wave_address_stride"));
    axis(integer(op,"group_count",1),integer(op,"group_address_stride"));
    return ResourceCalendar::Window{lo,hi};
  };
  for(auto *op:operations) {
    if(auto timeline=llvm::dyn_cast<fc::schedule::TimelineOp>(op)) {
      if(physicalTimelineFence(timeline.getName()))
        region.fenceReason="synchronization";
      continue;
    }
    if(auto bind=llvm::dyn_cast<fc::schedule::BindingOp>(op)) {
      if(physicalBindingFence(bind))
        region.fenceReason="binding_readiness";
      continue;
    }
    if(llvm::isa<mlir::func::ReturnOp>(op))continue;
    // Route and dequantize are SSA aliases in ScheduleToCommand; they emit
    // no issue. The corresponding data path is reserved at its endpoints.
    if(llvm::isa<fc::stream::RouteOp,fc::stream::DequantizeOp>(op))continue;
    if(!op->hasAttr("cycle")) {region.fenceReason="unmodeled_operation";continue;}
    const bool anchoredRead=anchoredWeightPage && op->hasAttr("weight_page") &&
        llvm::isa<fc::schedule::MemTransferOp>(op) &&
        llvm::cast<fc::schedule::MemTransferOp>(op).getOpcode()=="read";
    if(!anchoredRead && physicalPageFence(op))
      region.fenceReason="weight_page";
    const I start=integer(op,"cycle");
    const I duration=integer(op,"duration",integer(op,"repeat_count",1));
    I end=start+1+(duration-1)*integer(op,"repeat_interval",1)+
        (integer(op,"wave_count",1)-1)*integer(op,"wave_interval",1)+
        (integer(op,"group_count",1)-1)*integer(op,"group_interval",1);
    if(auto dual=llvm::dyn_cast<fc::schedule::MemWriteRead2DOp>(op)) {
      const I a=dual.getCount0()-1,b=dual.getCount1()-1;
      end=start+1+std::max<I>(a*dual.getWriteCycleStride0()+b*dual.getWriteCycleStride1(),
          dual.getReadStartOffset()+a*dual.getReadCycleStride0()+b*dual.getReadCycleStride1());
      const I d0=a*dual.getAddressStride0(),d1=b*dual.getAddressStride1();
      const I lo=I(dual.getAddress())+std::min<I>(0,d0)+std::min<I>(0,d1);
      const I hi=I(dual.getAddress())+std::max<I>(0,d0)+std::max<I>(0,d1);
      mem(dual.getHemisphere(),dual.getSlice(),dual.getBank(),start,end,lo,hi,true,true);
      // Its read stream changes with the outer loop. All IDs cover that
      // induction without expanding the hardware domain.
      allStreams(start,end);
    } else if(auto transfer=llvm::dyn_cast<fc::schedule::MemTransferOp>(op)) {
      auto [lo,hi]=addressRange(op,transfer.getAddress(),transfer.getRepeatCount(),transfer.getAddressStrideAttr().getInt());
      // Remapped and indirect address bindings can move at runtime. Paged
      // uses are fenced separately; leave unresolved physical bases ordered.
      if(transfer.getAddressBinding().has_value())lo=hi=-1;
      const bool read=transfer.getOpcode()=="read";
      auto direct=op->getAttrOfType<mlir::BoolAttr>("delay3");
      mem(transfer.getHemisphere(),transfer.getSlice(),transfer.getBank().value_or(0),
          start,end,lo,hi,read,!read,anchoredWeightPage && direct && direct.getValue());
      // A local weight-stationary train retires these SR bytes at its
      // MXM input. Require every group to line up with a matching capture
      // on this hemisphere. Keep the full fabric flight for other routes.
      const I id=transfer.getPackedStream();
      bool local=false;
      if(read && direct && direct.getValue() && resident && nativeResident &&
         !pairedWindows.empty() && id>=0 && id<topology.streams_per_direction &&
         integer(op,"wave_count",1)==1 && transfer.getRepeatCount()==units.mxm_rows &&
         integer(op,"repeat_interval",1)==1 && integer(op,"group_interval")==units.mxm_rows &&
         units.mxm_weight_buffers>=2 && s.target.supports_mxm_weight_activation_overlap()) {
        const I hop=ftlpu::hw::kMemGroups+ftlpu::hw::kC2cToSxmStreamRegisterColumns
                    -transfer.getSlice()/ftlpu::hw::kMemSlicesPerGroup;
        const I groups=integer(op,"group_count",1);
        std::set<I> captures;
        for(auto *tile:operations) {
          if(!llvm::isa<fc::schedule::NativeW8TileOp>(tile) ||
             integer(tile,"unit_id")!=I(transfer.getHemisphere()) ||
             integer(tile,"load_offset") || integer(tile,"tokens")!=units.mxm_rows)continue;
          auto fmt=tile->getAttrOfType<mlir::StringAttr>("weight_format");
          if(!fmt || fmt.getValue()!="raw_bf16")continue;
          const I wt=integer(tile,"weight_stream"),act=integer(tile,"activation_stream");
          if(id==wt || id==wt+1)captures.insert(integer(tile,"cycle"));
          if(id==act || id==act+1)captures.insert(integer(tile,"cycle")+integer(tile,"compute_offset"));
        }
        local=groups>0 && groups<=I(captures.size());
        for(I g=0;local && g<groups;++g)
          local=captures.count(start+hop+g*units.mxm_rows)!=0;
        if(local)region.reserveStream(id,start,end+hop);
      }
      if(!local)stream(id,start,end,id>=topology.streams_per_direction
          ? Direction::Reverse : Direction::Forward);
    } else if(llvm::isa<fc::schedule::MemReadOp,fc::schedule::MemWriteOp>(op)) {
      // ScheduleToCommand issues one domain per physical slice; for reads
      // the shorter routes launch later so all byte planes arrive together.
      const bool reading=llvm::isa<fc::schedule::MemReadOp>(op);
      const auto placement=op->getAttrOfType<mlir::DictionaryAttr>("placement");
      const auto address=op->getAttrOfType<mlir::DictionaryAttr>("address");
      if(!placement || !address) {region.fenceReason="abstract_mem_placement";continue;}
      auto hemisphere=placement.getAs<mlir::StringAttr>("hemisphere");
      if(!hemisphere)hemisphere=address.getAs<mlir::StringAttr>("hemisphere");
      if(!hemisphere || (hemisphere.getValue()!="west" && hemisphere.getValue()!="east") ||
         !placement.get("slices")) {region.fenceReason="abstract_mem_placement";continue;}
      const I side=hemisphere.getValue()=="west";
      const I bank=field(placement,"bank");
      const V ids=slices(placement);
      const I count=field(placement,"instruction_count");
      if(ids.empty() || count<=0) {region.fenceReason="abstract_mem_placement";continue;}
      const auto direction=op->getAttrOfType<mlir::StringAttr>("direction");
      if(!direction) {region.fenceReason="unknown_mem_route";continue;}
      const bool west=direction.getValue()=="west";
      I longest=0;
      V latencies(ids.size(),0);
      if(reading) {
        using Endpoint=fc::target::StreamEndpoint;
        const auto role=llvm::cast<fc::schedule::MemReadOp>(op).getRole();
        const auto destination=role.starts_with("weight")?Endpoint::MxmWeight:
            role=="activation"?Endpoint::MxmActivation:Endpoint::VxmInput;
        for(size_t i=0;i<ids.size();++i) {
          auto latency=s.target.transport_latency(Endpoint::Mem,destination,
              west?fc::target::StreamDirection::West:fc::target::StreamDirection::East,ids[i]);
          if(!latency) {region.fenceReason="unknown_mem_route";break;}
          longest=std::max(longest,latencies[i]=*latency);
        }
      }
      const I span=(count-1)*integer(op,"repeat_interval",1)+1+
          (integer(op,"wave_count",1)-1)*integer(op,"wave_interval",1)+
          (integer(op,"group_count",1)-1)*integer(op,"group_interval",1);
      // Account for the reversed read base used by ScheduleToCommand. The
      // weight one-vector path already starts at its final (high) row.
      I baseRow=field(placement,"base_row"),stride=field(placement,"address_stride");
      if(reading && stride<0 &&
         !(llvm::cast<fc::schedule::MemReadOp>(op).getRole().starts_with("weight") &&
           units.mxm_prefill_weight_streams==1))
        baseRow-=(count-1)*stride;
      const auto [lo,hi]=addressRange(op,baseRow,count,stride);
      for(size_t i=0;i<ids.size();++i) {
        const I launch=start+longest-latencies[i];
        mem(side,ids[i],bank,launch,launch+span,lo,hi,reading,!reading);
        stream((west?topology.streams_per_direction:0)+integer(op,"stream_base")+I(i),launch,launch+span);
        end=std::max(end,launch+span);
      }
    } else if(nativeResident && llvm::isa<fc::schedule::NativeVxmFramesOp>(op)) {
      // The frame includes capture, all repeats and the final SR drain.
      // Never fill an apparent hole between micros of the same command.
      const I frames=integer(op,"frames"), period=integer(op,"frame_interval");
      if(frames<1 || period<1) {region.fenceReason="unbounded_native_vxm";continue;}
      end=start+frames*period;
      region.usesVxmState=true;
      region.reserveVxm(start,end+refill);
    } else if(nativeResident && llvm::isa<fc::schedule::NativeW8TileOp>(op)) {
      const auto fmt=op->getAttrOfType<mlir::StringAttr>("weight_format");
      if(!fmt || fmt.getValue()!="raw_bf16") {
        auto params=op->getAttrOfType<mlir::DenseI32ArrayAttr>("parameter_streams");
        const I activation=integer(op,"activation_stream");
        if(!anchoredWeightPage || !params || params.size()!=5 || (activation!=14 && activation!=30)) {
          region.fenceReason="native_weight_parameters";continue;
        }
        for(I id:params.asArrayRef())stream(id,start,start+1,Direction::Forward);
      }
      const I tokens=integer(op,"tokens"), compute=start+integer(op,"compute_offset");
      const I tail=units.mxm_pipeline_rows+std::max(units.mxm0_accumulator_latency,units.mxm1_accumulator_latency);
      end=compute+tokens+tail;
      const auto unit=std::to_string(integer(op,"unit_id"));
      const bool ws=resident && !pairedWindows.empty() && integer(op,"load_offset")==0 &&
        fmt && fmt.getValue()=="raw_bf16" && tokens==units.mxm_rows &&
        units.mxm_weight_buffers>=2 && s.target.supports_mxm_weight_activation_overlap();
      // Dequant stages are downstream of the load issue port. Keep
      // result flight, buffer lifetimes and the last write as dependencies.
      region.reserveUnit("mxm.load."+unit,start,ws && tiledWs?start+tokens:(ws?compute:end)+refill);
      region.reserveUnit("mxm."+unit,ws?compute:start,ws && tiledWs?compute+tokens:end+refill);
      if(ws) {
        // Reusing the same buffer still serializes its load with the prior
        // read. Only the other buffer may be filled during computation.
        auto buffer=op->getAttrOfType<mlir::BoolAttr>("buffer");
        region.reserveUnit("mxm.buffer."+unit+(buffer && buffer.getValue()?".1":".0"),
                       start,compute+tokens);
        // Input SR flight is reserved at the MEM read. At the MXM this is a sink.
        for(I b=0;b<2;++b) {
          auto sink=[&](I id,I at,I last) {
            region.reserveStream(id+b,at,last);
          };
          sink(integer(op,"weight_stream"),start,tiledWs?start+tokens:compute);
          sink(integer(op,"activation_stream"),compute,compute+tokens);
        }
      } else {
        streamRange(integer(op,"weight_stream"),2,start,compute,Direction::Forward);
        streamRange(integer(op,"activation_stream"),2,compute,compute+tokens,Direction::Forward);
      }
      // Store and AccStore retire into the local accumulator. They own the
      // MXM pipeline above, but put no bytes on the result stream.
      const auto backend=op->getAttrOfType<mlir::StringAttr>("backend");
      if(!backend || (backend.getValue()!="store" && backend.getValue()!="acc_store")) {
        const auto narrow=op->getAttrOfType<mlir::BoolAttr>("bf16_output");
        // The FP32 return traverses both SR directions. Its high ports
        // cannot be reclaimed by a VXM input before the MEM drain.
        const I width=narrow && narrow.getValue()?2:4;
        I release=end;
        if(tiledWs && width==4)for(auto *other:operations) {
          auto m=llvm::dyn_cast<fc::schedule::MemTransferOp>(other);
          if(!m || m.getOpcode()!="write" || I(m.getHemisphere())!=integer(op,"unit_id"))continue;
          const I offset=I(m.getPackedStream())-integer(op,"result_stream")%topology.streams_per_direction;
          if(offset>=0 && offset<width)
            release=std::max<I>(release,integer(other,"cycle")+m.getRepeatCount());
        }
        // On the native W8 path the accumulator cannot drive the
        // return fabric until the first backend result. Reserve from
        // that edge through the entire train and the existing drain.
        // The corresponding MEM writes carry their own reservations.
        using Timing=fc::target::NativeProjectionTiming;
        I first=compute;
        if(anchoredWeightPage && !fmt && width==2 && backend &&
           backend.getValue()=="acc_out" && Timing::fits(s.target) &&
           integer(op,"load_offset")==Timing::loadOffset &&
           tokens==units.mxm_rows) {
          first+=Timing::resultOffset();
          release=std::max<I>(release,first+tokens);
        }
        streamRange(integer(op,"result_stream"),width,first,release,Direction::Reverse);
      }
    } else if(auto vxm=llvm::dyn_cast<fc::schedule::VxmOp>(op)) {
      // Configuration time precedes lane execution. Hold both chains and
      // their implicit accumulator/feedback and fixed cross-hemisphere ports.
      const I tail=units.vxm_alus+std::max(units.swiglu_write_latency,units.accumulator_to_vxm_latency);
      region.reserveVxm(start,end+tail+refill);
      // Stream/immediate operands and Previous within a closed chain have
      // no register lifetime after its pending outputs drain. Feedback and
      // scalar/accumulator state can survive multiple instructions.
      const auto statelessOperand=[&](llvm::StringRef kind) {
        return kind.starts_with("stream_") || kind=="immediate" ||
            (kind=="previous" && vxm.getQueue()!=0);
      };
      if(!statelessOperand(vxm.getLhsKind()) || !statelessOperand(vxm.getRhsKind()) ||
         vxm.getAccumulatorWrite().value_or(false) || vxm.getAccumulatorReset().value_or(false) ||
         vxm.getAccumulatorResetFirst().value_or(false) || vxm.getLocalScalarWrite().value_or(false))
        region.usesVxmState=true;
      // Until frame placement is fixed, a logical chain may use either fabric.
      streamRange(0,ftlpu::hw::kStreamsPerDirection,start,end+tail,Direction::Reverse);
      streamRange(0,ftlpu::hw::kStreamsPerDirection,start,end+tail,Direction::Forward);
    } else if(llvm::isa<fc::schedule::MxmIssueOp,fc::schedule::MxmDequantOp,
                        fc::schedule::MxmLoadOp,fc::schedule::MxmComputeOp,
                        fc::schedule::MxmAccumulatorReadOp,fc::schedule::MxmAccumulateOp>(op)) {
      // One unit owns its accumulators and resident weight buffers. Keep its
      // different issue queues ordered across regions while retaining all
      // overlap already scheduled within the region.
      const I tail=units.mxm_pipeline_rows+std::max({units.mxm0_accumulator_latency,
          units.mxm1_accumulator_latency,units.accumulator_read_to_vxm_latency,
          units.qk_iw_to_compute_latency});
      if(auto scaleStream=op->getAttrOfType<mlir::IntegerAttr>("scale_load_stream"))
        streamRange(scaleStream.getInt(),2,start,end,Direction::Forward);
      fc::schedule::MxmAccumulateOp accumulator;
      if(auto compute=llvm::dyn_cast<fc::schedule::MxmComputeOp>(op)) {
        // The command takes missing group fields and destination from its
        // accumulator consumer, including the linked (non-SSA) form.
        for(auto *user:compute.getResult().getUsers())
          if(auto acc=llvm::dyn_cast<fc::schedule::MxmAccumulateOp>(user)) {
            accumulator=acc;
            break;
          }
        if(!accumulator)
          for(auto *next=op->getNextNode();next;next=next->getNextNode()) {
            auto acc=llvm::dyn_cast<fc::schedule::MxmAccumulateOp>(next);
            if(acc && acc.getUnitId()==compute.getUnitId() && acc.getStreamBase()==compute.getOutputStreamBase()) {
              accumulator=acc;
              break;
            }
          }
        if(!accumulator) {region.fenceReason="unresolved_accumulator";continue;}
        const I groups=compute.getGroupCount().value_or(accumulator.getGroupCount().value_or(1));
        const I interval=compute.getGroupInterval().value_or(accumulator.getGroupInterval().value_or(1));
        end=start+compute.getDuration()+(compute.getWaveCount().value_or(1)-1)*compute.getWaveInterval().value_or(1)
            +(groups-1)*interval;
      }
      if(auto load=llvm::dyn_cast<fc::schedule::MxmLoadOp>(op)) {
        I count=load.getDuration();
        if(load.getWeightLoadMode().value_or("block")!="vector")
          if(auto read=load.getInput().getDefiningOp<fc::schedule::MemReadOp>())
            count=field(read.getPlacement(),"instruction_count");
        if(count<=0) {region.fenceReason="unknown_weight_load_count";continue;}
        end=start+count+(load.getGroupCount().value_or(1)-1)*load.getGroupInterval().value_or(1);
      }
      region.reserveUnit("mxm."+std::to_string(integer(op,"unit_id")),start,end+tail+refill);
      const auto base=[&](llvm::StringRef attr){return integer(op,attr)%topology.streams_per_direction;};
      const auto str=[&](llvm::StringRef attr,llvm::StringRef fallback) {
        auto x=op->getAttrOfType<mlir::StringAttr>(attr);return x?x.getValue():fallback;
      };
      const auto resultWidth=[&](llvm::StringRef format) -> I {
        // The result stream carries two output byte
        // planes for BF16 and four for FP32.
        return format=="bf16"?I(sizeof(std::uint16_t)):units.mxm_result_streams;
      };
      const auto opcode=str("opcode","");
      const bool load=opcode=="iw" || llvm::isa<fc::schedule::MxmLoadOp>(op);
      if(load) {
        const bool narrow=str("weight_input_mode","direct16")!="direct16";
        const bool column=str("weight_load_mode","block")=="vector";
        const I width=column?(narrow?I(sizeof(std::int8_t)):
            I(sizeof(std::uint16_t))):
            (narrow?units.mxm_int8_load_streams_per_cycle:units.mxm_load_streams_per_cycle);
        streamRange(base(opcode=="iw"?"weight_stream_base":"stream_base"),width,start,end,Direction::Forward);
      } else if(opcode=="compute" || llvm::isa<fc::schedule::MxmComputeOp>(op)) {
        // WS Compute (FP16/BF16) decodes one 16-bit vector, exactly SR[base]
        // and SR[base+1] in Mxm::collect_activation. IS has separate ports.
        const auto format=str("data_format","fp16");
        const I inputs=(format=="bf16" || format=="fp16")?
            I(I(sizeof(std::uint16_t))):units.mxm_activation_streams;
        streamRange(base("activation_stream_base"),inputs,start,end,Direction::Forward);
        const auto destination=accumulator?(accumulator.getDestination()=="local"?"sram":"stream"):
            str("accumulator_destination","stream");
        const auto outputFormat=accumulator?accumulator.getAccumulatorOutputFormat().value_or("fp32"):
            str("accumulator_output_format","fp32");
        I width=destination!="sram"?resultWidth(outputFormat):0;
        if(str("terminal_accumulator_destination",destination)!="sram")
          width=std::max(width,resultWidth(str("terminal_accumulator_output_format",outputFormat)));
        if(width)streamRange(base("output_stream_base"),width,start,end+tail,Direction::Reverse);
      } else if(opcode=="accumulator_read" || llvm::isa<fc::schedule::MxmAccumulatorReadOp>(op)) {
        const I width=llvm::isa<fc::schedule::MxmAccumulatorReadOp>(op)?
            resultWidth(str("data_format","fp32")):units.mxm_result_streams;
        streamRange(base("output_stream_base"),width,start,end+tail);
      } else if(llvm::isa<fc::schedule::MxmAccumulateOp>(op)) {
        if(str("destination","stream")!="local")
          streamRange(base("stream_base"),resultWidth(str("accumulator_output_format","fp32")),start,end+tail);
      } else if(!llvm::isa<fc::schedule::MxmDequantOp>(op)) {
        // Input-stationary modes have different weight and activation ports.
        allStreams(start,end+tail);
      }
    } else if(auto sxm=llvm::dyn_cast<fc::schedule::SxmOp>(op)) {
      const auto port="sxm."+std::to_string(sxm.getHemisphere());
      const auto layout=op->getAttrOfType<mlir::StringAttr>("weight_layout");
      if (sxm.getOpcode()=="transpose" && layout && layout.getValue()=="vector_columns") {
        const I width=s.target.memory().bytes_per_word, skew=units.tile_rows-1;
        const I offset=ftlpu::software::sxm_timing::wide_tile::first_output_cycle(width,units.tile_rows);
        const I last=end-1;
        region.reserveUnit(port,start,last+width+refill);
        for(auto attr:sxm.getSourceStreams())
          stream(llvm::cast<mlir::IntegerAttr>(attr).getInt(),start,last+width+skew);
        for(auto attr:sxm.getDestinationStreams())
          stream(llvm::cast<mlir::IntegerAttr>(attr).getInt(),start+offset,last+offset+width+skew);
      } else {
        const I tail=ftlpu::software::sxm_timing::wide_tile::execution_cycles;
        region.reserveUnit(port,start,end+tail+refill);
        for(auto attr:sxm.getSourceStreams())stream(llvm::cast<mlir::IntegerAttr>(attr).getInt(),start,end+tail,
            localFifo?Direction::Forward:Direction::Either);
        for(auto attr:sxm.getDestinationStreams())stream(llvm::cast<mlir::IntegerAttr>(attr).getInt(),start,end+tail,
            localFifo?Direction::Reverse:Direction::Either);
      }
    } else region.fenceReason="unmodeled_operation";
    region.first=std::min(region.first,start);
    region.end=std::max(region.end,end);
  }
  return region;
}
