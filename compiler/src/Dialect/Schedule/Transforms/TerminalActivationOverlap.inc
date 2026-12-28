// Overlap the last independent column packet and its local / peer transfers
// with the leading K panel of a following projection. Keep the entire
// producer where it was. Move the consumer only up to the point where
// both its physical MXM buffers and all earlier values are available.
void overlapTerminalActivation() {
#if defined(FTLPU_EXPERIMENTAL_PAGE_HOLD) && defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS)
  using WS=fc::target::NativeProjectionTiming;
  using Op=mlir::Operation *;
  namespace sch=fc::schedule;
  const I m=planner.columnRows();
  if(!planner.columnPipeline || !planner.splitMxmResults || !planner.independentHalfScales ||
     !graphScheduleEnabled || !graphScheduleBoundary.empty() || !weightPingPong ||
     terminalSumPackets.empty() || !WS::supportsLongSweep(s.target,m))return;
  const auto reject=[](int line){
    if(std::getenv("FTLPU_GRAPH_PROGRESS"))llvm::errs()<<"column overlap fallback "<<line<<"\n";
  };
  auto at=[](Op p){return integer(p,"cycle");};
  const I skew=s.target.throughput().tile_rows-1;
  const I guard=physicalStreamFlight(), refill=physicalIcuRefill();
  std::set<Op> sums;
  for(const auto &f:terminalSumPackets)sums.insert(f.command);
  I last=-1,tail=0;
  std::map<I,Op> cuts;
  std::vector<Op> vectors,matrix,transfers;
  for(auto &op:s.function.front()) {
    if(auto line=llvm::dyn_cast<sch::TimelineOp>(op)) {
      if(line.getName().contains("drain."))return;
      if(line.getName().starts_with("c2c.window.binding:")) {
        I end=integer(&op,"end");
        if(end!=integer(&op,"start")+1 || !cuts.emplace(end,&op).second)return;
      }
    } else if(llvm::isa<sch::NativeVxmFramesOp>(op)) {
      if(!op.hasAttr("ftlpu.column_program") || integer(&op,"frames")!=1)return;
      if(!sums.count(&op))last=std::max(last,at(&op));
      vectors.push_back(&op);
    } else if(llvm::isa<sch::NativeW8TileOp>(op)) {
      if(integer(&op,"tokens")!=m || op.hasAttr("second_scale_at"))return;
      matrix.push_back(&op);
    } else if(llvm::isa<sch::MemTransferOp>(op)) {
      if(integer(&op,"group_count")!=1 || integer(&op,"wave_count")!=1)return;
      transfers.push_back(&op);
    } else if(!llvm::isa<sch::BindingOp>(op))return;
  }
  auto boundary=cuts.upper_bound(last);
  if(last<0 || boundary==cuts.begin() || boundary==cuts.end() ||
     std::next(boundary)==cuts.end())return;
  const I stop=boundary->first,next=std::next(boundary)->first;
  for(Op p:vectors) {
    if(at(p)>=stop) {
      if(at(p)<next)return reject(__LINE__);
      continue;
    }
    tail=std::max(tail,at(p)+integer(p,"frame_interval")+guard);
  }
  I prior=0,head=next, earliest=0;
  // Verify each matrix unit independently. A phase inversion applies to
  // the entire suffix of that unit, including non-output K panels.
  std::map<I,std::map<bool,I>> free;
  std::map<I,std::pair<I,Op>> first;
  auto phase=[](Op p){return p->getAttrOfType<mlir::BoolAttr>("buffer").getValue();};
  for(Op p:matrix) {
    const I id=integer(p,"unit_id"),t=at(p),c=t+integer(p,"compute_offset");
    if(t<stop) {
      if(c>=stop)return reject(__LINE__);
      auto &end=free[id][phase(p)];
      end=std::max(end,c+m);
      prior=std::max(prior,end);
    } else {
      auto f=first.try_emplace(id,t,p).first;
      if(t<f->second.first)f->second={t,p};
      head=std::min(head,c);
    }
  }
  if(!prior || head>=next || prior>=last || tail>stop || head<=prior ||
     first.size()!=size_t(s.target.throughput().mxms_per_hemisphere*2))return reject(__LINE__);
  std::set<I> invert;
  I advance=std::min(head-prior,next-tail);
  if(advance<=0)return;
  for(auto &[unit,site]:first) {
    auto [t,p]=site;
    if(!free.count(unit) || t>=next ||
       p->getAttrOfType<mlir::StringAttr>("backend").getValue()!="store" ||
       integer(p,"load_offset")!=WS::loadOffset)return reject(__LINE__);
    const bool b=phase(p);
    if(free[unit][b]>free[unit][!b])invert.insert(unit);
  }
  for(Op p:matrix)if(at(p)>=stop) {
    const I unit=integer(p,"unit_id");
    const I consume=at(p)+integer(p,"load_offset")+I(ftlpu::rtl::Config::dequant_stages);
    advance=std::min(advance,consume-free[unit][phase(p)^bool(invert.count(unit))]);
  }
  // Retain the entire old MEM/SR tail, even on a remote hemisphere.
  // Different banks have independent queues. Only independent SR and
  // bank/plane sets may run concurrently, even for disjoint addresses.
  using Port=std::tuple<I,I,I>;
  std::map<Port,I> released;
  std::map<I,I> streamEnd;
  const I directions=s.target.streams().streams_per_direction;
  for(Op p:transfers)if(at(p)<stop) {
    const I end=at(p)+(integer(p,"repeat_count")-1)*integer(p,"repeat_interval")+1;
    const I release=end+(p->hasAttr("delay3")?3:1)*skew+std::max(guard,refill);
    auto &queue=released[{integer(p,"hemisphere"),integer(p,"bank"),integer(p,"slice")}];
    auto &stream=streamEnd[integer(p,"packed_stream")%directions];
    queue=std::max(queue,release);
    stream=std::max(stream,release);
    tail=std::max(tail,release);
    if(p->hasAttr("address_binding") || p->hasAttr("runtime_prefetch"))
      earliest=std::max(earliest,release);
  }
  for(Op p:transfers)if(at(p)>=stop) {
    const I t=at(p);
    if(t<next && (!p->hasAttr("delay3") ||
        llvm::cast<sch::MemTransferOp>(p).getOpcode()!="read"))return reject(__LINE__);
    auto key=Port{integer(p,"hemisphere"),integer(p,"bank"),integer(p,"slice")};
    advance=std::min(advance,t-std::max(released[key],streamEnd[integer(p,"packed_stream")%directions]));
  }
  // The following HOLD and any subsequent reduction remain past the last
  // old activation. The common transport calendar still validates each
  // page's actual RX streams and DMA release at link time.
  advance=std::min({advance,stop-earliest,next-tail});
  if(advance<=0)return reject(__LINE__);
  auto shift=[&](I t){return t>=stop?t-advance:t;};
  for(auto &op:s.function.front()) {
    if(auto l=llvm::dyn_cast<sch::TimelineOp>(op)) {
      I end=shift(integer(&op,"end"));
      if(l.getName().starts_with("c2c.window.binding:"))s.set(&op,"start",end-1);
      else s.set(&op,"start",std::min(end,shift(integer(&op,"start"))));
      s.set(&op,"end",end);
    } else if(op.hasAttr("cycle") && at(&op)>=stop) {
      if(llvm::isa<sch::NativeW8TileOp>(op) && invert.count(integer(&op,"unit_id")))
        op.setAttr("buffer",s.b.getBoolAttr(!phase(&op)));
      s.set(&op,"cycle",at(&op)-advance);
    }
  }
  for(auto records:{&nodeRanges,&physicalPlacements,&s.transportDomains})
    for(auto &r:*records)if(auto obj=r.getAsObject()) {
      auto begin=obj->getInteger("nominal_start").value_or(obj->getInteger("start").value_or(0));
      if(begin>=stop)
        for(auto field:{"start","serial_start","nominal_start","nominal_end","end"})
          if(auto t=obj->getInteger(field))(*obj)[field]=shift(*t);
    }
  s.cursor-=advance;
  if(std::getenv("FTLPU_GRAPH_PROGRESS"))
    llvm::errs()<<"terminal column overlap "<<advance<<"\n";
#endif
}
