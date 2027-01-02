// Shared barriers are compacted first. Splitting a pair of independent
// receivers exposes further slack between a load and its compute. Only
// revisit that interval after both single-bank cuts have been validated.
enum class HeadCutStage { Fold, Shared, Independent };
void compactHeadPageCuts(HeadCutStage stage=HeadCutStage::Fold) {
#if defined(FTLPU_EXPERIMENTAL_PAGE_HOLD) && defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS)
  const bool independent=stage==HeadCutStage::Independent;
  using Op=mlir::Operation*;
  using Tile=fc::schedule::NativeW8TileOp;
  using Line=fc::schedule::TimelineOp;
  using Mem=fc::schedule::MemTransferOp;
  using WS=fc::target::NativeProjectionTiming;
  if(!planner.columnQK || !llvm::any_of(planner.nodes,[](const auto &n) {
       return n.planarBf16Product;
     }) ||
     !planner.splitMxmResults || !weightPingPong || !graphScheduleEnabled ||
     !graphScheduleBoundary.empty() || !WS::fits(s.target) || wideWaveCapacity()!=4 ||
     s.target.throughput().mxm_weight_buffers!=2)return;
  const I rows=s.target.throughput().mxm_rows, sl=s.target.throughput().tile_rows;
  if(rows<=0 || rows%2 || sl<=0 || ftlpu::rtl::Config::accumulator_banks!=2 ||
     !(ftlpu::rtl::Config::read_to_write%2))return;
  const I lead=WS::computeOffset(rows);
  const I reuse=lead+1+rows+1-WS::loadOffset-ftlpu::rtl::Config::dequant_stages;
  const I step=std::max<I>(rows,2*((reuse+3)/4));
  const I guard=std::max<I>(physicalStreamFlight(),physicalIcuRefill()+sl-1);
  const I fifo=ftlpu::sxm_fifo::first_output_cycle(rows,sl)+rows+sl-1;
  struct Cut {
    I release=0;
    I ready=0;
    I firstFrame=std::numeric_limits<I>::max();
    I width=0;
    std::set<I> bindings,uses;
    std::set<I> banks;
    std::vector<Mem> firstIssues;
    bool carriedLoad=false;
  };
  std::map<I,Cut> cuts;
  std::set<Op> windows;
  for(auto &op:s.function.front())if(auto line=llvm::dyn_cast<Line>(op)) {
    auto name=line.getName();
    if(name.contains("drain."))return;
    if(!name.consume_front("c2c.window.binding:"))continue;
    const I stop=integer(&op,"end"),width=stop-integer(&op,"start");
    I binding=-1;
    if(!name.consume_back(".page:0") || name.getAsInteger(10,binding) ||
       stop<width || (independent ? width!=1 : width<=1) || binding<0)return;
    auto &cut=cuts[stop];
    if((cut.width && cut.width!=width) || !cut.bindings.insert(binding).second)return;
    cut.width=width;
    windows.insert(&op);
  }
  if(cuts.size()<2)return;
  const I skew=2*(sl-1);
  const I hazard=std::max(guard+skew,physicalIcuRefill()+WS::hop(0));
  if(independent) {
    if(dynamicPageSlices.empty())return;
    // A narrow panel may never read whole padding lanes. Protect both
    // hemispheres of every physical page slice, including those lanes.
    for(auto &op:s.function.front())if(auto m=llvm::dyn_cast<Mem>(op)) {
      const I t=integer(&op,"cycle");
      auto next=cuts.upper_bound(t);
      if(next==cuts.begin())return;
      auto &[stop,cut]=*std::prev(next);
      if(op.hasAttr("weight_page")) {
        if(!dynamicPageSlices.count(m.getSlice()))return;
        cut.banks.insert(integer(&op,"bank"));
      }
      if(t-stop<hazard)cut.firstIssues.push_back(m);
    }
    for(const auto &[stop,c]:cuts)if(c.bindings.size()!=1 || c.banks.size()!=1)return;
  } else if(cuts.begin()->second.bindings.size()<2)return;
  bool timed=false;
  auto at=[](Op op){return integer(op,"cycle");};
  for(auto &op:s.function.front()) {
    if(llvm::isa<Line,fc::schedule::BindingOp>(op))continue;
    if(!op.hasAttr("cycle") || op.hasAttr("ready_cycle"))return;
    const I t=at(&op);
    auto next=cuts.upper_bound(t);
    if(next==cuts.begin())return;
    auto &here=std::prev(next)->second;
    auto protect=[&](I limit) {
      if(next!=cuts.end())next->second.release=std::max(next->second.release,limit);
    };
    if(auto m=llvm::dyn_cast<Mem>(op)) {
      const I waves=integer(&op,"wave_count"),groups=integer(&op,"group_count");
      if(!m.getRepeatCount() || waves<1 || groups<1)return;
      if(op.hasAttr("weight_page")) {
        auto pf=op.getAttrOfType<mlir::BoolAttr>("runtime_prefetch");
        const I binding=integer(&op,"address_binding",-1);
        const I ready=integer(&op,"weight_ready_cycle",std::prev(next)->first);
        if(!pf || !pf.getValue() || !here.bindings.count(binding) ||
           ready<std::prev(next)->first || ready>t)return;
        here.uses.insert(binding);
        here.ready=std::max(here.ready,ready);
      }
      const I end=t+(m.getRepeatCount()-1)*I(m.getRepeatInterval())+1+
          (waves-1)*integer(&op,"wave_interval")+(groups-1)*integer(&op,"group_interval");
      // HOLD freezes the compute-side wave on every superlane. A
      // non-receiver WS input queue can keep its skewed tail in flight
      // after the last issue plus refill. The linker separately checks
      // C2C lanes and any active page leases. Returns and shared queues
      // still have to drain across the whole device.
      const auto delayed=op.getAttrOfType<mlir::BoolAttr>("delay3");
      const auto sr=m.getPackedStream();
      const bool weight=op.hasAttr("weight_page") && (sr==24 || sr==26);
      const bool activation=(sr==30 || sr==31) && m.getRepeatCount()==rows;
      const bool heldInput=independent && delayed && delayed.getValue() &&
          waves==1 && groups==1 && m.getOpcode()=="read" && (weight || activation) &&
          next!=cuts.end() && (!dynamicPageSlices.count(m.getSlice()) ||
                 !next->second.banks.count(integer(&op,"bank")));
      const I drain=op.hasAttr("delay3")?3*(sl-1)+1:m.getOpcode()=="read"?sl:sl+guard;
      protect(end+(heldInput?physicalIcuRefill():std::max(guard,drain)));
      if(heldInput) {
        // The cut can move towards any preceding input. Its distance
        // before compaction cannot bound reuse after the move.
        // Equal skew cancels. Across a mode change the final SL may
        // catch up by 2*(SL-1) cycles. Check the queue and the arrival
        // at the common MXM port, including a possible passive return.
        for(auto use:next->second.firstIssues) {
          const I offset=at(use.getOperation())-next->first;
          const bool same=use.getHemisphere()==m.getHemisphere();
          const auto d=use->getAttrOfType<mlir::BoolAttr>("delay3");
          const bool skewed=d && d.getValue();
          if(same && use.getSlice()==m.getSlice() && integer(use.getOperation(),"bank")==integer(&op,"bank"))
            protect(end+physicalIcuRefill()+(skewed?0:skew)-offset);
          if(use.getPackedStream()!=sr+(same?0:s.target.streams().streams_per_direction))continue;
          const I gap=same && skewed && use.getOpcode()=="read" ?
              physicalIcuRefill()+WS::hop(m.getSlice())-WS::hop(use.getSlice()):guard+skew;
          protect(end+gap-offset);
        }
      }
    } else if(llvm::isa<fc::schedule::SxmOp>(op)) {
      protect(t+fifo+guard+sl+WS::hop(0));
    } else if(llvm::isa<fc::schedule::NativeVxmFramesOp>(op)) {
      const I duration=integer(&op,"frame_interval");
      if(!op.hasAttr("ftlpu.column_program") || integer(&op,"frames")!=1 || duration<=0)return;
      here.firstFrame=std::min(here.firstFrame,t);
      // Keep the last timed column outside the entire receive-lane
      // exclusion interval, including the farthest reverse path.
      protect(t+duration+std::max(guard,cuts.begin()->second.width));
      timed=true;
    } else if(llvm::isa<Tile>(op)) {
      const I mac=t+integer(&op,"compute_offset"), n=integer(&op,"tokens");
      if(n<=0 || n>rows || mac<=t || op.hasAttr("second_scale_at"))return;
      const bool raw=op.hasAttr("weight_format");
      if(raw)protect(mac+n+WS::resultOffset()+sl+guard);
      if(next!=cuts.end() && mac>=next->first) {
        if(raw || n!=rows || integer(&op,"load_offset")!=WS::loadOffset ||
           (std::next(next)!=cuts.end() && mac>=std::next(next)->first))return;
        // The carried load and its parameter are in this epoch. Its
        // activation belongs to the next. Preserve both buffer phases.
        next->second.carriedLoad=true;
        protect(next->first-(integer(&op,"compute_offset")-lead));
      } else {
        const auto mode=op.getAttrOfType<mlir::StringAttr>("backend");
        if(!mode)return;
        const bool resident=!raw && (mode.getValue()=="store" || mode.getValue()=="acc_store");
        protect(resident?mac+step:mac+n+WS::resultOffset()+sl);
      }
    } else return;
  }
  if(!timed)return;
  #include "FoldCaptureSuffix.inc"
  I saved=0;
  std::map<I,I> deltas;
  I previousStop=0;
  for(const auto &[stop,c]:cuts) {
    if(c.bindings!=c.uses || c.firstFrame<=c.ready || (!independent && c.release>=stop))return;
    const I skip=(independent && !c.carriedLoad) ? 0 :
        std::max<I>(0,stop-std::max<I>(1,c.release));
    if(independent && previousStop && stop-skip-previousStop<hazard)return;
    previousStop=stop;
    saved+=skip;
    deltas.emplace(stop,saved);
  }
  if(independent && !saved)return;
  auto map=[&](I t) {
    auto next=deltas.upper_bound(t);
    const I current=t-(next==deltas.begin()?0:std::prev(next)->second);
    if(next==deltas.end())return current;
    return std::min(current,next->first-next->second);
  };
  for(auto &op:s.function.front()) {
    if(llvm::isa<Line>(op)) {
      const I end=map(integer(&op,"end"));
      const bool marker=windows.count(&op);
      s.set(&op,"start",marker?end-1:map(integer(&op,"start")));
      s.set(&op,"end",end);
    } else if(op.hasAttr("cycle")) {
      const I t=at(&op),v=map(t);
      if(llvm::isa<Tile>(op))s.set(&op,"compute_offset",map(t+integer(&op,"compute_offset"))-v);
      if(op.hasAttr("weight_ready_cycle"))s.set(&op,"weight_ready_cycle",map(integer(&op,"weight_ready_cycle")));
      s.set(&op,"cycle",v);
    }
  }
  for(auto records:{&nodeRanges,&physicalPlacements,&s.transportDomains})
    for(auto &r:*records)if(auto obj=r.getAsObject())
      for(llvm::StringRef field:{"start","serial_start","nominal_start","nominal_end","end"})
        if(auto t=obj->getInteger(field)) {
          I at=*t;
          // A physical opening owns the machine until the following
          // all-of. Its last issue may be earlier than that boundary.
          if(field=="end" && obj->getString("role").value_or("")=="output_accumulation_epoch") {
            auto cut=cuts.lower_bound(at);
            if(cut!=cuts.end() && at==cut->first-cut->second.width)at=cut->first;
          }
          (*obj)[field]=map(at);
        }
  s.cursor=map(s.cursor);
  if(!independent) {
    #include "IndependentWeightReceivers.inc"
    if(planner.policies.get("ftlpu.stagger_page_receivers"))
      compactHeadPageCuts(HeadCutStage::Independent);
  }
#endif
}
