// A region is translated rigidly. Its instructions keep their relative
// issue times, data paths and local loop domains. Only the boundary moves.
struct PhysicalRegion {
  using Window = std::pair<I,I>;
  using Intervals=std::map<I,I>;
  std::map<std::string,Window> windows;
  std::map<std::string,Intervals> streamIntervals;
  static void insertInterval(Intervals &intervals,I begin,I end) {
    auto it=intervals.lower_bound(begin);
    if(it!=intervals.begin() && std::prev(it)->second>=begin)it=std::prev(it);
    while(it!=intervals.end() && it->first<=end) {
      begin=std::min(begin,it->first);
      end=std::max(end,it->second);
      it=intervals.erase(it);
    }
    intervals.emplace_hint(it,begin,end);
  }
  template<class F> void visitReservations(const std::string &key,Window envelope,F visit) const {
    // An open boundary may retain a live token through an apparent gap.
    // Closed kernels own their routes end to end. Every forward event (and
    // each tap/consumer) already reserves the full fabric flight time.
    if(closed) {
      auto streams=streamIntervals.find(key);
      if(streams!=streamIntervals.end()) {
        for(const auto &[start,end]:streams->second)visit(start,end);
        return;
      }
    }
    visit(envelope.first,envelope.second);
  }
  // Per bank, each tile-row bucket tracks its first and last read/write.
  // Unknown address domains conservatively cover every bucket of the bank.
  using RowBucket=std::pair<std::string,I>;
  struct RowTouches {
    std::optional<Window> reads,writes;
  };
  std::map<RowBucket,RowTouches> rows;
  I first=std::numeric_limits<I>::max(), end=0;
  std::string fenceReason;
  // Supplied by the caller for an entire SRAM-to-SRAM kernel or transport.
  // A sliced schedule may carry an unrepresented live SR across the cut.
  bool closed=false;
  bool usesVxmState=false;
  bool needsOriginalOrder(const std::string &resource) const {
    if(!closed)return true;
    if(resource.starts_with("mem.") || resource.starts_with("sr."))return false;
    if(resource=="vxm.chain")return usesVxmState;
    return true;
  }
  bool empty() const { return windows.empty(); }
  void reserve(const std::string &key,I from,I until) {
    auto [it,inserted]=windows.emplace(key,Window{from,until});
    if(!inserted) {
      it->second.first=std::min(it->second.first,from);
      it->second.second=std::max(it->second.second,until);
    }
  }
};

static constexpr I physicalIcuRefill() {
  return ftlpu::hw::kIcuFetchLatencyCycles+
      ftlpu::hw::kIcuMacroReservoirWords*ftlpu::hw::kIcuMacroImemRequestInitiationIntervalCycles+
      ftlpu::hw::kIcuMacroAdmissionLookahead;
}

std::map<std::string,I> physicalRelease;
// Coalesced reservations allow a later independent, closed kernel to fit
// entirely in a previously unused interval without interleaving its macros.
std::map<std::string,std::map<I,I>> physicalCalendar;
std::map<std::string,I> physicalOrderedRelease;
std::map<PhysicalRegion::RowBucket,std::pair<I,I>> physicalRowRelease;
// Use one partition for all regions that can share this calendar.
I physicalRowQuantum = 0;
I physicalFence=0;
bool separatePlanarStreamDirections=false;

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
  const I flight=2*topology.system_register_columns+topology.mem_boundary_register_columns;
  enum class Direction { Either, Forward, Reverse };
  const auto stream=[&](I id,I start,I end,Direction route=Direction::Either) {
    if(id<0 || id>=topology.encoded_streams) {region.fenceReason="unknown_stream";return;}
    const auto reserve=[&](I direction) {
      const auto key="sr."+std::to_string(id%topology.streams_per_direction+direction*topology.streams_per_direction);
      region.reserve(key,start,end+flight);
      PhysicalRegion::insertInterval(region.streamIntervals[key],start,end+flight);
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
  const auto mem=[&](I side,I slice,I bank,I start,I end,I lo,I hi,bool reading,bool writing) {
    const auto prefix="mem."+std::to_string(side)+"."+std::to_string(slice);
    const auto queue=prefix+".bank"+std::to_string(bank);
    const bool longRead=tiledWs && reading && !writing && end-start>=4*units.mxm_rows;
    // Even with the next macro prefetched, a short instruction cannot
    // catch a delay3 read still crossing the tile rows (3 vs 1 per hop).
    const I skew=(3-1)*(units.tile_rows-1);
    region.reserve(queue,start,longRead?end:end+refill);
    if(!pairedWindows.empty() && skew>0)
      region.reserve(queue+".drain",longRead?end:start,longRead?end+skew:end);
    // Separate bank ICUs can still contend for the slice datapath.
    region.reserve(prefix+".port",start,end);
    const I depth=s.target.memory().sram_depth_rows;
    if(lo<0 || hi>=depth || hi<lo) {lo=0;hi=depth-1;}
    // Panel output boundaries need not fall on a superlane multiple.
    // Refine the dependency buckets only. The queue, refill, skew and
    // datapath reservations above are independent of the row partition.
    const I bucketSize=std::max<I>(1,std::gcd<I,I>(units.tile_rows,physicalRowQuantum));
    for(I i=lo/bucketSize;i<=hi/bucketSize;++i) {
      auto &touches=region.rows[{queue,i}];
      const auto add=[&](std::optional<PhysicalRegion::Window> &touch) {
        if(!touch)touch=PhysicalRegion::Window{start,end};
        else {
          touch->first=std::min(touch->first,start);
          touch->second=std::max(touch->second,end);
        }
      };
      if(reading)add(touches.reads);
      if(writing)add(touches.writes);
    }
  };
  // A rectangular affine domain reaches its extrema at corners. Blocked
  // outer groups and relocated indirect row bases keep a bank-wide hazard.
  const auto addressRange=[&](mlir::Operation *op,I base,I count,I stride) {
    if(op->hasAttr("outer_group_size"))return PhysicalRegion::Window{-1,-1};
    I lo=base,hi=base;
    const auto axis=[&](I n,I increment) {
      const I extent=(n-1)*increment;
      lo+=std::min<I>(0,extent);
      hi+=std::max<I>(0,extent);
    };
    axis(count,stride);
    axis(integer(op,"wave_count",1),integer(op,"wave_address_stride"));
    axis(integer(op,"group_count",1),integer(op,"group_address_stride"));
    return PhysicalRegion::Window{lo,hi};
  };
  for(auto *op:operations) {
    if(auto timeline=llvm::dyn_cast<fc::schedule::TimelineOp>(op)) {
      const auto name=timeline.getName();
      // Linked iMEM markers may carry the parent kernel's dotted prefix.
      if(name.starts_with("imem.drain.") || name.contains(".imem.drain.") ||
         name.starts_with("c2c.window.binding:") || name=="common_barrier.drain_cost")
        region.fenceReason="synchronization";
      continue;
    }
    if(auto bind=llvm::dyn_cast<fc::schedule::BindingOp>(op)) {
      auto layout=bind.getPlacement();
      if(integer(op,"ready_cycle") || field(layout,"page_rows") || op->hasAttr("runtime_prefetch"))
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
    if(!anchoredRead && (op->hasAttr("weight_page") ||
       op->hasAttr("runtime_prefetch") || op->hasAttr("weight_ready_cycle")))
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
      mem(transfer.getHemisphere(),transfer.getSlice(),transfer.getBank().value_or(0),start,end,lo,hi,read,!read);
      // A local weight-stationary train retires these SR bytes at its
      // MXM input. Require every group to line up with a matching capture
      // on this hemisphere. Keep the full fabric flight for other routes.
      const I id=transfer.getPackedStream();
      auto direct=op->getAttrOfType<mlir::BoolAttr>("delay3");
      if (anchoredWeightPage && direct && direct.getValue()) {
        // An activation uses one-cycle relays. Even a single parameter
        // read using three-cycle relays can be overtaken at the last
        // superlane. Reserve the full differential skew on its MEM port
        // and bank before admitting any independent short domain.
        const I release=end+(3-1)*(units.tile_rows-1);
        const auto port="mem."+std::to_string(transfer.getHemisphere())+"."+
            std::to_string(transfer.getSlice());
        region.reserve(port+".port",start,release);
        region.reserve(port+".bank"+std::to_string(transfer.getBank().value_or(0)),start,release);
      }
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
        if(local) {
          const auto key="sr."+std::to_string(id);
          region.reserve(key,start,end+hop);
          PhysicalRegion::insertInterval(region.streamIntervals[key],start,end+hop);
        }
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
      region.reserve("vxm.chain",start,end+refill);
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
      region.reserve("mxm.load."+unit,start,ws && tiledWs?start+tokens:(ws?compute:end)+refill);
      region.reserve("mxm."+unit,ws?compute:start,ws && tiledWs?compute+tokens:end+refill);
      if(ws) {
        // Reusing the same buffer still serializes its load with the prior
        // read. Only the other buffer may be filled during computation.
        auto buffer=op->getAttrOfType<mlir::BoolAttr>("buffer");
        region.reserve("mxm.buffer."+unit+(buffer && buffer.getValue()?".1":".0"),
                       start,compute+tokens);
        // Input SR flight is reserved at the MEM read. At the MXM this is a sink.
        for(I b=0;b<2;++b) {
          auto sink=[&](I id,I at,I last) {
            auto key="sr."+std::to_string(id+b);
            region.reserve(key,at,last);
            PhysicalRegion::insertInterval(region.streamIntervals[key],at,last);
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
      region.reserve("vxm.chain",start,end+tail+refill);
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
      region.reserve("mxm."+std::to_string(integer(op,"unit_id")),start,end+tail+refill);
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
        region.reserve(port,start,last+width+refill);
        for(auto attr:sxm.getSourceStreams())
          stream(llvm::cast<mlir::IntegerAttr>(attr).getInt(),start,last+width+skew);
        for(auto attr:sxm.getDestinationStreams())
          stream(llvm::cast<mlir::IntegerAttr>(attr).getInt(),start+offset,last+offset+width+skew);
      } else {
        const I tail=ftlpu::software::sxm_timing::wide_tile::execution_cycles;
        region.reserve(port,start,end+tail+refill);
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

I placePhysicalRegion(const PhysicalRegion &region,I floor,std::string &limiter) const {
  if(!region.fenceReason.empty() || region.empty()) {
    limiter=region.empty() && region.fenceReason.empty()?"empty":region.fenceReason;
    return 0;
  }
  I delta=std::max(floor,physicalFence)-region.first;
  limiter="region_floor";
  const auto require=[&](I after,const std::string &reason) {
    if(after>delta) {delta=after;limiter=reason;}
  };
  // Preserve all physical RAW/WAR/WAW edges in graph order. Read/read
  // and disjoint bucket pairs compete for ports but carry no data edge.
  for(const auto &[key,touch]:region.rows) {
    const auto prior=physicalRowRelease.find(key);
    if(prior==physicalRowRelease.end())continue;
    const auto [lastRead,lastWrite]=prior->second;
    if(touch.reads)require(lastWrite-touch.reads->first,key.first+".RAW");
    if(touch.writes)require(std::max(lastWrite,lastRead)-touch.writes->first,key.first+".WAR_WAW");
  }
  for(const auto &[resource,window]:region.windows) {
    // FU-local weight/ACC/register/FIFO state follows original issue order.
    // Open regions may exchange a live stream outside their own boundary.
    const bool ordered=region.needsOriginalOrder(resource);
    const auto &releases=ordered?physicalRelease:physicalOrderedRelease;
    auto prior=releases.find(resource);
    if(prior!=releases.end())require(prior->second-window.first,resource);
  }
  if(region.closed) {
    // Each new conflict raises delta to the end of the conflicting prior
    // interval. This fixed point finds the earliest legal translation of
    // the complete set of resource windows, including the ICU refill tail.
    I previous;
    do {
      previous=delta;
      for(const auto &[resource,window]:region.windows) {
        auto found=physicalCalendar.find(resource);
        if(found==physicalCalendar.end())continue;
        const auto &intervals=found->second;
        region.visitReservations(resource,window,[&](I first,I last) {
          const I begin=first+delta,end=last+delta;
          auto it=intervals.lower_bound(begin);
          if(it!=intervals.begin()) {
            auto prior=std::prev(it);
            if(prior->second>begin)it=prior;
          }
          if(it!=intervals.end() && it->first<end)
            require(it->second-first,resource);
        });
      }
    } while(delta!=previous && delta<0);
  }
  // Resource envelopes can overestimate holds in an already verified
  // schedule. Only advance a region; never delay its original program.
  return std::min<I>(0,delta);
}

void fencePhysicalRegions(I end) {
  physicalFence=std::max(physicalFence,end);
  physicalRelease.clear();
  physicalOrderedRelease.clear();
  physicalCalendar.clear();
  physicalRowRelease.clear();
}

void commitPhysicalRegion(const PhysicalRegion &region,I delta) {
  if(!region.fenceReason.empty()) {fencePhysicalRegions(region.end+delta);return;}
  for(const auto &[resource,window]:region.windows) {
    const I end=window.second+delta;
    auto &release=physicalRelease[resource];
    release=std::max(release,end);
    if(region.needsOriginalOrder(resource)) {
      auto &ordered=physicalOrderedRelease[resource];
      ordered=std::max(ordered,end);
    }
    auto &intervals=physicalCalendar[resource];
    region.visitReservations(resource,window,[&](I first,I last) {
      PhysicalRegion::insertInterval(intervals,first+delta,last+delta);
    });
  }
  for(const auto &[key,touch]:region.rows) {
    auto &release=physicalRowRelease[key];
    if(touch.reads)release.first=std::max(release.first,touch.reads->second+delta);
    if(touch.writes)release.second=std::max(release.second,touch.writes->second+delta);
  }
}
