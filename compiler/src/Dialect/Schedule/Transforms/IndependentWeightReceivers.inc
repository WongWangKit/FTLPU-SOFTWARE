// The two WS trains have already been compacted. A shared readiness
// point is necessary on a draining target. On a HOLD target, defer the
// second wait to the first physical read of its independent bank. Neither
// NMX2 nor any SRAM access moves. Keep the original rendezvous unless the
// actual NVX2, FIFO and weight queue calendars admit the additional cut.
auto staggerPageReceivers=[&]() {
  const auto scope=planner.policies.get("ftlpu.stagger_page_receivers");
  if(!scope)return;
  const auto paging=planner.policies.getAs<mlir::StringAttr>("ftlpu.projection_paging");
  if(!llvm::isa<mlir::UnitAttr>(scope) || !paging || paging.getValue()!="bandwidth")
    throw std::runtime_error("invalid independent weight receiver policy");
  if(windows.size()>size_t(s.target.icu_memory().common_barrier_capacity))return;
  struct Weight {
    Op window=nullptr;
    I first=std::numeric_limits<I>::max(),last=0,bank=-1,ready=-1;
    std::vector<Op> reads;
    std::set<I> ids;
    bool valid=true;
  };
  std::map<I,std::vector<I>> byStop;
  std::map<I,Weight> leases;
  for(auto line:windows) {
    auto name=llvm::cast<Line>(line).getName();
    I binding=-1;
    const I stop=integer(line,"end");
    if(!name.consume_front("c2c.window.binding:") || !name.consume_back(".page:0") ||
       name.getAsInteger(10,binding) || leases.count(binding) ||
       stop!=integer(line,"start")+1)return;
    byStop[stop].push_back(binding);
    leases[binding].window=line;
  }
  for(auto &op:s.function.front())if(op.hasAttr("weight_page")) {
    auto m=llvm::dyn_cast<Mem>(op);
    const I binding=integer(&op,"address_binding",-1);
    if(!m || !leases.count(binding))return;
    auto &p=leases.at(binding);
    const I bank=integer(&op,"bank"),ready=integer(&op,"weight_ready_cycle",-1);
    if(!p.reads.empty() && (p.bank!=bank || p.ready!=ready))p.valid=false;
    if(integer(&op,"weight_page")!=0 || ready<0 || ready>at(&op) ||
       m.getOpcode()!="read" || integer(&op,"wave_count")!=1 ||
       integer(&op,"group_count")!=1)p.valid=false;
    p.first=std::min(p.first,at(&op));
    p.last=std::max<I>(p.last,at(&op)+(m.getRepeatCount()-1)*m.getRepeatInterval()+1);
    p.reads.push_back(&op);
    p.ids.insert(m.getSlice());
    p.bank=bank;p.ready=ready;
  }
  for(const auto &[start,bindings]:byStop) {
    if(bindings.size()!=2)continue;
    auto *a=&leases.at(bindings[0]),*b=&leases.at(bindings[1]);
    if(a->first>b->first)std::swap(a,b);
    if(!a->valid || !b->valid || a->ids.empty() || a->ids!=b->ids ||
       a->bank<0 || b->bank<0 || a->bank==b->bank ||
       a->ready!=a->first || b->ready!=a->ready || a->first<=start)continue;
    const I cut=b->first-(a->first-start);
    auto next=byStop.upper_bound(start);
    if(cut<=start+rows || a->last>cut ||
       (next!=byStop.end() && b->last>=next->first))continue;
    bool legal=true;
    I available=start+1;
    for(auto &op:s.function.front()) {
      if(!op.hasAttr("cycle"))continue;
      const I t=at(&op);
      if(t<start || t>b->first)continue;
      if(llvm::isa<fc::schedule::NativeVxmFramesOp>(op)) {
        if(t+integer(&op,"frame_interval")+sl>cut)legal=false;
      } else if(llvm::isa<fc::schedule::SxmOp>(op)) {
        if(t+fifo+guard+sl+WS::hop(0)>cut)legal=false;
      } else if(auto m=llvm::dyn_cast<Mem>(op)) {
        if(t>=b->first || integer(&op,"bank")!=b->bank ||
           !b->ids.count(m.getSlice()))continue;
        const I end=t+(m.getRepeatCount()-1)*I(m.getRepeatInterval())+1+
            (integer(&op,"wave_count")-1)*integer(&op,"wave_interval")+
            (integer(&op,"group_count")-1)*integer(&op,"group_interval");
        available=std::max(available,end+(op.hasAttr("delay3")?3:1)*(sl-1)+1);
      }
    }
    // One full matrix word of possible overlap. The common linker still
    // has to prove the actual MEM/SR route and all prior page releases.
    if(!legal || cut-available<rows)continue;
    for(Op read:b->reads)s.set(read,"weight_ready_cycle",b->first);
    s.set(b->window,"start",cut-1);
    s.set(b->window,"end",cut);
  }
};
staggerPageReceivers();
