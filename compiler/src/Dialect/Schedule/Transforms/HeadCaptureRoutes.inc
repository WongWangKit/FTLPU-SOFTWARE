// Keep a split, zero-padded rotary capture off the fourth score input
// when the capture would mask the last available four-head reduction.
// Change only the pair number. The SXM, its full input and its single
// physical return keep their side, addresses, queues and original cycles.
const I captureLanes=s.target.streams().streams_per_direction;
const I capturePair=20;
auto scoreCaptureConflict=[&](I lo,I hi,I stop,I limit) {
  if(!fillPrefix || !planner.columnQK || !planner.splitMxmResults || captureLanes!=32 || word!=s.target.throughput().mxm_rows ||
     physicalStreamFlight()>guard || lo<stop+guard || hi>limit)return false;
  for(const auto &job:jobs)if(job.unit==5) {
    const I last=limit-guard-(job.end-job.at);
    if(last<stop+guard)continue;
    bool paired[2]={};
    for(auto op:job.ops)if(auto m=llvm::dyn_cast<MemTransferOp>(op)) {
      I sr=m.getPackedStream();
      if(m.getHemisphere()!=0 || m.getOpcode()!="read" ||
         (sr!=46 && sr!=47) || I(m.getRepeatCount())!=word ||
         m.getRepeatInterval()!=1)continue;
      const I at=last+integer(op,"cycle")-job.at;
      if(at<hi+guard && lo<at+word+guard)paired[sr-46]=true;
    }
    if(paired[0] && paired[1])return true;
  }
  return false;
};
// Check the source and destination phases in the SXM clock domain.
// A bridge continues to occupy the passive reverse SR on the source
// side even when the identity-side tap has already been removed.
auto splitCapture=[&](const std::vector<Op> &ops,I input,I output,I delta,
                      I stop,I limit) {
  using WS=fc::target::NativeProjectionTiming;
  Op sx=nullptr;
  for(Op op:ops)if(llvm::isa<SxmOp>(op)) {
    if(sx)return false;
    sx=op;
  }
  if(!sx || integer(sx,"hemisphere")!=0 || llvm::cast<SxmOp>(sx).getOpcode()!="transpose" ||
     sx->getAttr("source_streams")!=s.b.getI64ArrayAttr({input,input+1}) ||
     sx->getAttr("destination_streams")!=s.b.getI64ArrayAttr({output+32,output+33}))return false;
  const I at=integer(sx,"cycle");
  const I emit=at+ftlpu::sxm_fifo::first_output_cycle(word,sl);
  I consumed[2]={},runs[2]={},padded[2]={},writes[2]={};
  I origin=-1,retire=-1,owner=-1;
  for(Op op:ops) {
    if(op==sx || llvm::isa<TimelineOp>(op))continue;
    auto m=llvm::dyn_cast<MemTransferOp>(op);
    if(!m || op->hasAttr("delay3") || op->hasAttr("address_binding") ||
       op->hasAttr("runtime_prefetch") || op->hasAttr("weight_page") ||
       integer(op,"wave_count")!=1 || integer(op,"group_count")!=1 ||
       m.getRepeatInterval()!=1 || !m.getRepeatCount())return false;
    const I sr=m.getPackedStream(),byte=sr%2,t=integer(op,"cycle");
    const I side=m.getHemisphere(),n=m.getRepeatCount(),stride=integer(op,"address_stride");
    const I hop=WS::hop(integer(op,"slice"));
    if(t+delta<stop+guard || t+n+delta>limit)return false;
    if(m.getOpcode()=="read") {
      if(sr!=input+byte || side || padded[byte] || t+hop!=at+consumed[byte])return false;
      if(stride==1)++runs[byte];
      else if(!stride)padded[byte]=n;
      else return false;
      consumed[byte]+=n;
    } else {
      const I travel=side?WS::hop(0)*2+2-hop:hop;
      if(m.getOpcode()!="write" || sr!=output+byte+(side?0:32) ||
         stride!=1 || n!=word || t!=emit+travel ||
         (owner>=0 && (owner!=side || origin!=t)))return false;
      owner=side;origin=t;retire=t+word;
      ++writes[byte];
    }
  }
  for(I b=0;b<2;++b)if(consumed[b]!=word || runs[b]<2 || !padded[b] ||
      padded[b]!=padded[0] || writes[b]!=1)return false;
  return scoreCaptureConflict(origin+delta,retire+delta,stop,limit);
};
// The exact candidate (including both directions of a bridge) is still
// admitted by the normal per-epoch calendar. Never prefer a later start.
auto canRouteHeadCapture=[&](const Job &job,CaptureRoute ports,I stamp,I limit,I start) {
  if(job.unit!=4 || job.id>=root || !planner.nodes[job.id].gatheredFifo ||
     start+job.end-job.at+word+guard<=limit)return false;
  (void)ports;
  return splitCapture(job.ops,16,4,start-job.at,stamp,limit);
};
// The last projection may already own a capture. Recolour it before
// building the window calendars, synchronising the following members'
// reverse-port budgets in its existing activation window.
auto routeTerminalCapture=[&]() {
  if(!fillPrefix || !priorStop || vectorEnd<=priorStop || captureLanes!=32)return;
  I limit=priorStop;
  for(const auto &[name,line]:lines)
    if(llvm::StringRef(name).ends_with(".linear_projection") &&
       integer(line,"start")>=priorStop && integer(line,"end")<=left)
      limit=std::max(limit,integer(line,"end"));
  if(limit<=priorStop)return;
  std::map<I,llvm::json::Object*> budgets;
  for(auto &r:physicalPlacements)if(auto obj=r.getAsObject()) {
    if(obj->getString("role").value_or("")!="reverse_sr_budget")continue;
    const I id=obj->getInteger("node").value_or(-1);
    if(id<0 || id>=I(planner.nodes.size()) || !budgets.emplace(id,obj).second)return;
  }
  auto uses=[&](I sr){return sr%captureLanes/2==capturePair/2;};
  for(auto &op:s.function.front())if(llvm::isa<NativeW8TileOp>(op) &&
      integer(&op,"cycle")<left &&
      integer(&op,"cycle")+integer(&op,"compute_offset")>=priorStop) {
    auto params=op.getAttrOfType<mlir::DenseI32ArrayAttr>("parameter_streams");
    if(!params || llvm::any_of(params.asArrayRef(),uses))return;
    for(auto name:{"weight_stream","activation_stream"})
      for(I b=0;b<2;++b)if(uses(integer(&op,name)+b))return;
  }
  for(auto [id,budget]:budgets) {
    const auto &n=planner.nodes[id];
    if(id>=first || n.activationWindow<0 || !n.gatheredFifo || n.deviceTaskDrain ||
       !lines.count(n.name))continue;
    Op line=lines.at(n.name);
    if(integer(line,"start")<priorStop || integer(line,"end")>limit)continue;
    std::vector<Op> ops;
    Op sx=line->getPrevNode();
    while(sx && llvm::isa<MemTransferOp>(sx)) {
      ops.push_back(sx);sx=sx->getPrevNode();
    }
    if(!sx || !llvm::isa<SxmOp>(sx))continue;
    ops.push_back(sx);
    std::reverse(ops.begin(),ops.end());
    if(!splitCapture(ops,14,14,0,priorStop,limit))continue;
    Calendar replacement;
    for(Op op:ops)if(auto m=llvm::dyn_cast<MemTransferOp>(op)) {
      I t=integer(op,"cycle"),side=m.getHemisphere(),sr=m.getPackedStream()+capturePair-14;
      auto reserve=[&](Port key) {
        replacement[key].push_back({key,t,t+I(m.getRepeatCount()),guard});
      };
      reserve({side+2,sr,0});
      if(m.getOpcode()=="write" && sr<captureLanes)reserve({3-side,sr+captureLanes,0});
    }
    for(const auto &[port,slots]:replacement)for(auto &slot:slots)
      if(prefix.count(port))for(auto &other:prefix.at(port)) {
        const I gap=std::max(guard+2*(sl-1),other.guard);
        if(slot.lo<other.hi+gap && other.lo<slot.hi+gap)return;
      }
    std::map<I,V> earlier;
    for(auto [k,obj]:budgets)if(k>=id && planner.nodes[k].activationWindow==n.activationWindow) {
      auto prev=obj->getArray("earlier"),member=obj->getArray("member");
      if(!prev || !member || obj->getInteger("required").value_or(-1)!=
         s.target.streams().c2c_streams_per_direction)return;
      std::set<I> used;
      for(auto &sr:*prev)used.insert(sr.getAsInteger().value_or(-1));
      if(used.size()!=prev->size())return;
      for(I b=0;b<2;++b) {
        if(used.count(32+capturePair+b))return;
        if(k==id) {
          if(used.count(46+b) || member->size()!=2 ||
             (*member)[b].getAsInteger().value_or(-1)!=46+b)return;
        } else {
          if(!used.erase(46+b))return;
          used.insert(32+capturePair+b);
        }
      }
      earlier[k]=V(used.begin(),used.end());
      for(auto &sr:*member)if(!used.insert(k==id?sr.getAsInteger().value_or(-1)+capturePair-14:
                                          sr.getAsInteger().value_or(-1)).second)return;
      if(captureLanes-I(used.size())!=obj->getInteger("free").value_or(-1) ||
         captureLanes-I(used.size())<I(s.target.streams().c2c_streams_per_direction))return;
    }
    for(const auto &[port,slots]:replacement)
      prefix[port].insert(prefix[port].end(),slots.begin(),slots.end());
    for(auto &[k,ids]:earlier)(*budgets.at(k))["earlier"]=s.array(ids);
    (*budget)["member"]=s.array({32+capturePair,33+capturePair});
    sx->setAttr("source_streams",s.b.getI64ArrayAttr({capturePair,capturePair+1}));
    sx->setAttr("destination_streams",s.b.getI64ArrayAttr({32+capturePair,33+capturePair}));
    for(Op op:ops)if(auto m=llvm::dyn_cast<MemTransferOp>(op))
      s.set(op,"packed_stream",m.getPackedStream()+capturePair-14);
    return;
  }
};
routeTerminalCapture();
