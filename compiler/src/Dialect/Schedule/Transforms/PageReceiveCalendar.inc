// Rank physical schedules against the same finite FIFO and return fabric.
// Commands are still verified, packetized and independently proved at load.
I stripedPageCycles(I rows) const {
  if(rows<=0)return 0;
  const auto &mem=s.target.memory();
  const I bytes=rows*mem.hemispheres*mem.w8a16_weight_slice_count*mem.bytes_per_word;
  return std::max(s.target.external_read_transfer_cycles(bytes),
                  fc::plan::projectionTransferLowerBound(s.target,bytes));
}
fc::schedule::HoldPageTraffic stripedPageTraffic(I window,I rows,I flight) const {
  return fc::schedule::HoldPageTraffic::striped(window,rows,
      fc::plan::projection_transfer::dataRxDepth(s.target.external_memory()),flight,
      [&](I n){return stripedPageCycles(n);});
}

#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
using ReceivePorts=fc::schedule::HoldPageResources;
struct ReceiveWindow {
  I origin,stop,binding,bank;
  V queues;
  fc::schedule::HoldPageTraffic traffic;
  ReceivePorts fixed;
  struct Use { mlir::Operation *op; uint32_t mask; I edge; };
  std::vector<Use> uses;

  ReceivePorts resources() const {
    auto r=fixed;
    for(auto u:uses)r.use(u.mask,u.edge);
    return r;
  }
  I cost(const ReceivePorts &r) const {
    auto rx=r.receipt();
    return traffic.exposed(std::min(stop-origin,rx.value_or(stop-origin)));
  }
};
using ReceiveCalendar=std::map<I,ReceiveWindow>;

static uint32_t columnPortMask(mlir::Operation *op) {
  auto data=op->getAttrOfType<mlir::DenseI32ArrayAttr>("ftlpu.column_program");
  if(!data || integer(op,"frames")!=1)return ~uint32_t(0);
  auto raw=data.asArrayRef();
  const auto program=ftlpu::decode_vxm_program_image(
      std::vector<uint32_t>(raw.begin(),raw.end())).first;
  uint32_t mask=0;
  auto reserve=[&](unsigned pair,auto format) {
    const unsigned width=2*ftlpu::vxm_column_pairs(format);
    if(pair>=16 || 2*pair+width>32){mask=~uint32_t(0);return;}
    for(unsigned i=0;i<width;++i)mask|=uint32_t(1)<<(2*pair+i);
  };
  for(const auto &run:program.runs) {
    if(!run.command.columns)return ~uint32_t(0);
    for(const auto &col:run.command.columns->columns)if(col.active) {
      for(const auto *arg:{&col.lhs,&col.rhs})
        if(arg->source==ftlpu::VxmColumnSource::Stream)reserve(arg->index,arg->format);
      if(col.emit)reserve(col.output_pair,col.output);
    }
  }
  return mask;
}

// Each epoch is priced separately. In particular, spare time before one
// HOLD cannot compensate for a late page at the next HOLD.
ReceiveCalendar pageReceipts(I through=std::numeric_limits<I>::max()) {
#ifndef FTLPU_EXPERIMENTAL_PAGE_HOLD
  return {};
#endif
  using namespace fc::schedule;
  const auto policy=planner.policies.getAs<mlir::StringAttr>("ftlpu.projection_paging");
  const auto &mem=s.target.memory();
  const auto &ddr=s.target.external_memory();
  const I lanes=fc::plan::projection_transfer::lanesPerSide(s.target);
  if(!policy || policy.getValue()!="bandwidth" || !weightPingPong ||
     !ftlpu::hw::config::kSxmUseFifo ||
     !graphScheduleEnabled || !graphScheduleBoundary.empty() ||
     s.target.streams().streams_per_direction!=32 || lanes<=0 ||
     lanes!=mem.w8a16_weight_slice_count || ddr.ddr_read_latency_jitter_cycles ||
     ddr.dma_fifo_depth_vectors<=0)return {};
  const I sl=s.target.throughput().tile_rows;
  const I guard=commonBarrierDrainCycles(s.target);
  std::map<I,mlir::DictionaryAttr> homes;
  std::map<I,V> cuts;
  uint32_t native=0;
  for(auto &op:s.function.front()) {
    if(auto b=llvm::dyn_cast<BindingOp>(op)) {
      const auto home=b.getPlacement();
      if(b.getAccess()=="input" && home.get("page_rows") &&
         field(home,"page_rows")*mem.hemispheres*lanes*mem.bytes_per_word==integer(&op,"bytes"))
        homes.emplace(b.getIndex(),home);
    } else if(auto tl=llvm::dyn_cast<TimelineOp>(op)) {
      // A prefix candidate owns only completed stops. A provisional
      // drain in the unscheduled suffix must not discard those leases.
      if(integer(&op,"start")>=through)continue;
      auto name=tl.getName();
      if(name.contains("drain."))return {};
      if(!name.consume_front("c2c.window.binding:"))continue;
      I id;
      if(!name.consume_back(".page:0") || name.getAsInteger(10,id))return {};
      cuts[integer(&op,"end")].push_back(id);
    } else if(llvm::isa<NativeW8TileOp>(op)) {
      for(auto key:{"result_stream","activation_stream"}) {
        I id=integer(&op,key)-32;
        if(id<0)continue;
        I width=llvm::StringRef(key)=="result_stream"?4:2;
        if(id+width>32)return {};
        native|=((uint32_t(1)<<width)-1)<<id;
      }
    }
  }
  ReceiveCalendar windows;
  I previous=0;
  for(const auto &[stop,ids]:cuts) {
    if(stop>through)break;
    const I origin=previous+1;
    previous=stop;
    // A joined stop serializes multiple transfers. No single-wave
    // estimate may choose a different route for it.
    if(ids.size()!=1 || origin>=stop || !homes.count(ids.front()))continue;
    const auto home=homes.at(ids.front());
    const I rows=field(home,"page_rows");
    const auto stripes=home.getAs<mlir::ArrayAttr>("slices");
    if(!home.getAs<mlir::StringAttr>("kind") || !home.getAs<mlir::StringAttr>("hemisphere") ||
       !stripes || I(stripes.size())!=lanes ||
       !llvm::all_of(stripes,[](mlir::Attribute id){return llvm::isa<mlir::IntegerAttr>(id);}) ||
       field(home,"bank",-1)<0 || field(home,"bank")>=2 ||
       rows<=0 || rows!=field(home,"instruction_count") ||
       field(home,"page_bank_count")!=2 || field(home,"page_count")!=1 ||
       text(home,"kind")!="w8a16_mxm_weight_striped" ||
       text(home,"hemisphere")!="both")continue;
    windows.emplace(stop,ReceiveWindow{origin,stop,ids.front(),field(home,"bank"),slices(home),
        stripedPageTraffic(stop-origin,rows,physicalStreamFlight()),
        {32,unsigned(lanes),native},{}});
  }
  if(windows.empty())return {};
  // Without a pre-stop FIFO the runtime may hold column ports for the
  // entire program. Never score those ports as per-frame resources.
  bool timedFifo=false;
  for(auto &op:s.function.front()) {
    if(!op.hasAttr("cycle"))continue;
    const I at=integer(&op,"cycle");
    if(at>=through)continue;
    if(llvm::isa<SxmOp>(op)) {
      auto cut=cuts.upper_bound(at);
      if(cut!=cuts.end()) {
        const auto opcode=op.getAttrOfType<mlir::StringAttr>("opcode");
        if(!opcode || opcode.getValue()!="transpose" ||
           at+ftlpu::sxm_fifo::execution_cycles+2*sl>cut->first)return {};
        for(auto key:{"source_streams","destination_streams"}) {
          auto ids=op.getAttrOfType<mlir::ArrayAttr>(key);
          const I base=llvm::StringRef(key)=="source_streams"?0:32;
          if(!ids || ids.size()!=2)return {};
          for(auto a:ids) {
            auto id=llvm::dyn_cast<mlir::IntegerAttr>(a);
            if(!id || id.getInt()<base || id.getInt()>=base+32)return {};
          }
        }
        timedFifo=true;
      }
    }
    auto it=windows.upper_bound(at);
    if(it==windows.end())continue;
    auto &w=it->second;
    const I t=at-w.origin;
    // A late release also constrains the following aperture, including
    // one preceded by a joined stop. Such leases stay immutable.
    auto reserve=[&](uint32_t mask,I edge) {
      if(at>=w.origin-1)w.uses.push_back({&op,mask,edge});
      for(auto carry=at<w.origin-1?it:std::next(it);carry!=windows.end();++carry) {
        auto &next=carry->second;
        const I residual=w.origin+edge-next.origin;
        if(residual<=0)break;
        next.fixed.use(mask,residual);
      }
    };
    if(auto m=llvm::dyn_cast<MemTransferOp>(op)) {
      const I last=t+(I(m.getRepeatCount())-1)*I(m.getRepeatInterval())+
          (integer(&op,"wave_count")-1)*integer(&op,"wave_interval")+
          (integer(&op,"group_count")-1)*integer(&op,"group_interval");
      for(auto port=it;port!=windows.end();++port) {
        auto &next=port->second;
        const I issue=w.origin+last-next.origin;
        if(issue+3*sl<=0)break;
        if(integer(&op,"bank")==next.bank && llvm::is_contained(next.queues,integer(&op,"slice")))
          next.fixed.usePort(issue,sl,op.hasAttr("delay3"));
      }
      const I sr=m.getPackedStream();
      if(sr>=32 && sr<64)reserve(uint32_t(1)<<(sr-32),last+guard);
      if(op.hasAttr("map_stream"))reserve(~uint32_t(0),last+guard);
    } else if(llvm::isa<NativeVxmFramesOp>(op)) {
      // frame_interval includes the final superlane and trailing edge.
      const I edge=t+integer(&op,"frame_interval")-sl-1+guard;
      reserve(columnPortMask(&op),edge);
    } else if(llvm::isa<SxmOp>(op)) {
      for(auto key:{"source_streams","destination_streams"}) {
        auto list=op.getAttrOfType<mlir::ArrayAttr>(key);
        if(!list)return {};
        for(auto arg:list) {
          const I sr=llvm::cast<mlir::IntegerAttr>(arg).getInt();
          if(sr>=32 && sr<64)reserve(uint32_t(1)<<(sr-32),
              t+ftlpu::sxm_fifo::execution_cycles-1+guard);
        }
      }
    }
  }
  if(!timedFifo)return {};
  return windows;
}

auto pageReceiptScorer() {
  return [this,windows=pageReceipts()](mlir::Operation *frame,uint32_t before,
      uint32_t after,const std::vector<mlir::Operation*> &reads,I dest) mutable {
    auto it=windows.upper_bound(integer(frame,"cycle"));
    if(it==windows.end() || before==after)return false;
    auto &w=it->second;
    auto trial=w.fixed;
    I edge=-1;
    for(auto &u:w.uses) {
      if(u.op==frame) {
        if(u.mask!=before)return false;
        edge=u.edge;
      } else if(!llvm::is_contained(reads,u.op))trial.use(u.mask,u.edge);
    }
    // Do not give the next epoch a new dependency on this route.
    if(edge<0 || edge>w.stop-w.origin || reads.empty())return false;
    for(auto *m:reads)if(integer(m,"cycle")<w.origin || integer(m,"cycle")>=w.stop)return false;
    trial.use(after,edge);
    const auto baseline=w.resources();
    if(!trial.receipt() || w.cost(trial)>=w.cost(baseline))return false;
    if(!(before&~after))return false;
    for(auto &u:w.uses) {
      if(u.op==frame)u.mask=after;
      else if(llvm::is_contained(reads,u.op))u.mask=0;
    }
    physicalPlacements.push_back(J{{"role","page_receiver_route"},{"binding",w.binding},
        {"start",w.origin},{"end",w.stop},{"frame",integer(frame,"cycle")},
        {"from",integer(reads.front(),"packed_stream")-32},{"width",I(reads.size())},
        {"to",dest},{"old_rx",baseline.receipt().value_or(w.stop-w.origin)},
        {"new_rx",*trial.receipt()},{"estimated_saved",w.cost(baseline)-w.cost(trial)}});
    return true;
  };
}
#endif
