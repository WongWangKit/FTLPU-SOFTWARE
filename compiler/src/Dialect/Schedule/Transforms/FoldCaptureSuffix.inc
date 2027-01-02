// A short vector epilogue and the trailing transpose can share the
// idle part of a Store epoch. Move only closed instruction packets.
// Discover the legal displacement from actual command endpoints.
auto foldCaptureSuffix=[&](I start,I stop,const Cut &cut)->bool {
  using Frame=fc::schedule::NativeVxmFramesOp;
  using Fifo=fc::schedule::SxmOp;
  const I reverse=s.target.streams().streams_per_direction;
  if(reverse!=32 || cut.bindings.size()<2)return false;
  std::vector<Op> frames,mem;
  Op last=nullptr;
  I floor=start,prior=start;
  for(auto &op:s.function.front()) {
    if(!op.hasAttr("cycle") || at(&op)<start || at(&op)>=stop)continue;
    if(llvm::isa<Tile>(op)) {
      if(op.hasAttr("weight_format"))return false;
      const I mac=at(&op)+integer(&op,"compute_offset");
      if(mac<stop)floor=std::max(floor,mac+step);
    } else if(llvm::isa<Frame>(op))frames.push_back(&op);
    else if(llvm::isa<Mem>(op))mem.push_back(&op);
    else if(llvm::isa<Fifo>(op)) {
      if(!last || at(&op)>at(last)) {
        if(last)prior=std::max(prior,at(last)+fifo+guard+sl+WS::hop(0));
        last=&op;
      } else prior=std::max(prior,at(&op)+fifo+guard+sl+WS::hop(0));
    } else return false;
  }
  if(!last || frames.empty() || at(last)+fifo+guard+sl+WS::hop(0)!=cut.release ||
     floor>=cut.release || prior>=cut.release)return false;
  llvm::sort(frames,[&](Op a,Op b){return at(a)<at(b);});
  I until=frames.size();
  while(until && at(frames[until-1])>=at(last))--until;
  if(!until)return false;
  I first=until;
  while(first && integer(frames[first-1],"frame_interval")<rows/2)--first;
  if(first==until)return false;
  auto end=[&](Op op)->I {
    return at(op)+(integer(op,"repeat_count")-1)*integer(op,"repeat_interval")+1+
      (integer(op,"wave_count")-1)*integer(op,"wave_interval")+
      (integer(op,"group_count")-1)*integer(op,"group_interval");
  };
  std::set<Op> turn,tail;
  std::set<I> turnLines,tailLines;
  Op line=last->getNextNode();
  while(line && llvm::isa<Mem>(line)) {
    turn.insert(line);
    line=line->getNextNode();
  }
  if(turn.empty() || !line || !llvm::isa<Line>(line))return false;
  const auto name=llvm::cast<Line>(line).getName();
  for(I i=0;i<I(planner.nodes.size());++i)
    if(name==planner.nodes[i].name && planner.nodes[i].gatheredFifo)turnLines.insert(i);
  if(turnLines.size()!=1)return false;
  for(I i=first;i<until;++i) {
    auto frame=frames[i];
    const I limit=at(frame)+integer(frame,"frame_interval");
    if(limit>at(last))return false;
    I count=0;
    for(Op q=frame->getNextNode();q && llvm::isa<Mem>(q);q=q->getNextNode()) {
      if(at(q)<at(frame) || end(q)>limit || !tail.insert(q).second)return false;
      ++count;
    }
    if(!count)return false;
    I ids=0;
    for(auto &r:nodeRanges)if(auto obj=r.getAsObject())
      if(obj->getInteger("nominal_start").value_or(-1)==at(frame))
        if(auto id=obj->getInteger("node")) {
          tailLines.insert(*id);++ids;
        }
    if(!ids)return false;
  }
  // A transpose can reach the far side. A local column read
  // terminates at the VXM, on the reverse lane, while all fixed
  // matrix inputs travel on the forward lanes.
  std::set<I> fixedStreams;
  for(auto &op:s.function.front())if(llvm::isa<Tile>(op) && at(&op)>=start && at(&op)<stop) {
    for(auto key:{"weight_stream","activation_stream"})for(I i=0;i<2;++i)
      fixedStreams.insert((integer(&op,key)+i)%reverse);
    if(auto p=op.getAttrOfType<mlir::DenseI32ArrayAttr>("parameter_streams"))
      for(auto x:p.asArrayRef())fixedStreams.insert(x%reverse);
  }
  struct Use {I side,bank,slice,wire,lo,hi,begin,end,skew;bool read;};
  auto use=[&](Op q) {
    auto m=llvm::cast<Mem>(q);
    I base=integer(q,"address");
    I high=base+(I(m.getRepeatCount())-1)*integer(q,"address_stride");
    if(q->hasAttr("address_binding") || integer(q,"group_count")!=1 ||
       integer(q,"wave_count")!=1 || q->hasAttr("outer_group_size")) {
      base=0;high=s.target.memory().sram_depth_rows;
    }
    return Use{I(m.getHemisphere()),integer(q,"bank"),I(m.getSlice()),
      I(m.getPackedStream()),std::min(base,high),std::max(base,high),
      at(q),end(q),q->hasAttr("delay3")?2*(sl-1):0,m.getOpcode()=="read"};
  };
  std::vector<Use> a,b,c;
  for(auto q:mem) {
    auto x=use(q);
    if(!turn.count(q) && !tail.count(q)) {c.push_back(x);continue;}
    if(x.skew || q->hasAttr("weight_page") || q->hasAttr("address_binding") ||
       q->hasAttr("runtime_prefetch") || fixedStreams.count(turn.count(q)?x.wire%reverse:x.wire) ||
       (tail.count(q) && (x.read!=(x.wire>=reverse) ||
                         (!x.read && llvm::cast<Mem>(q).getOpcode()!="write"))))return false;
    (turn.count(q)?a:b).push_back(x);
  }
  if(turn.size()!=a.size() || tail.size()!=b.size())return false;
  // Preserve every alias with at least one write. A non-aliased
  // command can cross its neighbour only after a full queue refill.
  auto fit=[&](const std::vector<Use> &x,const std::vector<Use> &y,I d) {
    for(auto &p:x)for(auto &q:y) {
      const bool same=p.side==q.side && p.bank==q.bank && p.slice==q.slice;
      const bool wire=p.wire%reverse==q.wire%reverse;
      if(!same && !wire)continue;
      const bool alias=same && (!p.read || !q.read) && p.lo<=q.hi && q.lo<=p.hi;
      const I gap=alias || wire ? guard : physicalIcuRefill();
      if(p.end+d+p.skew+gap<=q.begin && (!alias || p.end<=q.begin))continue;
      if(q.end+q.skew+gap<=p.begin+d && (!alias || q.end<=p.begin))continue;
      return false;
    }
    return true;
  };
  const I lastVector=at(frames[until-1])+integer(frames[until-1],"frame_interval");
  I from=std::max<I>(prior,at(frames[first])-rows/2);
  if(first)from=std::max(from,at(frames[first-1])+integer(frames[first-1],"frame_interval"));
  const I leading=at(last)-integer(line,"start");
  I space=cut.release-lastVector-std::max(guard,cut.width);
  if(until<I(frames.size()))space=std::min<I>(space,at(frames[until])-lastVector-physicalIcuRefill()+1);
  I advance=0,delay=0;
  for(I t=from+leading;t<=at(frames[until-1]);++t) {
    const I d=at(last)-t;
    if(d<=0 || !fit(a,c,-d))continue;
    for(I pad=0;pad<=rows && pad<space;++pad) {
      if(!fit(a,b,-d-pad) || !fit(b,c,pad))continue;
      advance=d;delay=pad;break;
    }
    if(advance)break;
  }
  if(!advance)return false;
  turn.insert(last);
  tail.insert(frames.begin()+first,frames.begin()+until);
  for(Op q:turn)s.set(q,"cycle",at(q)-advance);
  for(Op q:tail)s.set(q,"cycle",at(q)+delay);
  for(auto key:{"start","end"})s.set(line,key,integer(line,key)-advance);
  for(auto list:{&nodeRanges,&physicalPlacements,&s.transportDomains})
    for(auto &r:*list)if(auto obj=r.getAsObject())if(auto id=obj->getInteger("node")) {
      I d=turnLines.count(*id)?-advance:tailLines.count(*id)?delay:0;
      if(!d)continue;
      for(auto key:{"start","end","nominal_start","nominal_end"})
        if(auto v=obj->getInteger(key))(*obj)[key]=*v+d;
      if(auto v=obj->getInteger("advanced_by"))(*obj)["advanced_by"]=*v-d;
    }
  return true;
};
if(stage==HeadCutStage::Fold) {
  bool changed=false;
  for(auto i=std::next(cuts.begin());i!=cuts.end();++i)
    changed|=foldCaptureSuffix(std::prev(i)->first,i->first,i->second);
  if(changed){compactHeadPageCuts(HeadCutStage::Shared);return;}
}
