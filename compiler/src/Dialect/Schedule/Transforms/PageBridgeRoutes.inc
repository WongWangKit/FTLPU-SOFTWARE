// A passive bridge is indivisible: reverse read, preserving local tap
// and consuming forward write, on the same numbered SR for each byte.
// Give all such copies sharing a pair in one HOLD epoch a common route.
// Neither the domain times nor the MEM allocations can be changed here.
void routePageBridges() {
#if defined(FTLPU_EXPERIMENTAL_PAGE_HOLD) && defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS)
  if(s.transferRegions.empty() || s.target.memory().hemispheres!=2 ||
     ftlpu::hw::kStreamsPerDirection!=32 || ftlpu::hw::kVxmAluCount!=16)return;
  auto windows=pageReceipts();
  if(windows.empty())return;
  using namespace fc::schedule;
  using Op=mlir::Operation*;
  using Mask=uint32_t;
  const I guard=fc::schedule::commonBarrierDrainCycles(s.target);
  const I group=s.target.streams().mem_slices_per_register_group;
  if(group<=0 || guard<physicalStreamFlight())return;
  struct Live { I first,last; Mask mask; Op op=nullptr; };
  std::vector<Live> busy,results;
  std::vector<Op> fifos;
  std::set<Op> live;
  Mask fixed=0;
  auto port=[&](I id,I width) -> Mask {
    if(id<0 || id+width>32)return ~Mask(0);
    return ((Mask(1)<<width)-1)<<id;
  };
  fixed|=port(ftlpu::rtl::Config::raw_weight_lo,1)|port(ftlpu::rtl::Config::raw_weight_hi,1);
  Mask inputPorts=fixed;
  // The same number must be clear on both sides and in both directions.
  // Keep MXM fixed. Protect both ports for the entire FIFO operation.
  for(auto &op:s.function.front()) {
    if(!op.hasAttr("cycle"))continue;
    const I at=integer(&op,"cycle");
    if(llvm::isa<NativeW8TileOp>(op)) {
      fixed|=port(integer(&op,"weight_stream"),1)|port(integer(&op,"activation_stream"),2)|
             port(integer(&op,"result_stream")-32,4);
      auto params=op.getAttrOfType<mlir::DenseI32ArrayAttr>("parameter_streams");
      if(!params)return;
      inputPorts|=port(integer(&op,"weight_stream"),1)|port(integer(&op,"activation_stream"),2);
      for(I id:params.asArrayRef()) {
        fixed|=port(id,1);
        inputPorts|=port(id,1);
      }
      // An internal ACC update produces no external result. Unknown
      // backends retain the original program-wide exclusion.
      const auto mode=op.getAttrOfType<mlir::StringAttr>("backend");
      const Mask result=port(integer(&op,"result_stream")-32,4);
      const I count=integer(&op,"tokens");
      if(mode && count>0 && (mode.getValue()=="acc_out" || mode.getValue()=="direct_out")) {
        const I compute=at+integer(&op,"compute_offset");
        results.push_back({compute,compute+fc::target::NativeProjectionTiming::resultOffset()+
            count+s.target.throughput().tile_rows-2,result});
      } else if(!mode || (mode.getValue()!="store" && mode.getValue()!="acc_store"))
        inputPorts|=result;
    } else if(llvm::isa<SxmOp>(op)) {
      auto code=op.getAttrOfType<mlir::StringAttr>("opcode");
      if(!code || code.getValue()!="transpose")return;
      fifos.push_back(&op);
      Mask fifo=0;
      for(auto key:{"source_streams","destination_streams"}) {
        auto ids=op.getAttrOfType<mlir::ArrayAttr>(key);
        if(!ids || ids.size()!=2)return;
        for(auto arg:ids) {
          auto id=llvm::dyn_cast<mlir::IntegerAttr>(arg);
          if(!id || id.getInt()<0 || id.getInt()>=64)return;
          fifo|=port(id.getInt()%32,1);
        }
      }
      busy.push_back({at,at+ftlpu::sxm_fifo::execution_cycles-1,fifo});
    } else if(llvm::isa<NativeVxmFramesOp>(op)) {
      busy.push_back({at,at+integer(&op,"frame_interval")-1,columnPortMask(&op)});
    } else if(auto m=llvm::dyn_cast<MemTransferOp>(op)) {
      const I sr=m.getPackedStream();
      if(sr<0 || sr>=64 || op.hasAttr("map_stream"))return;
      live.insert(&op);
      const I last=at+(I(m.getRepeatCount())-1)*I(m.getRepeatInterval())+
          (integer(&op,"wave_count")-1)*integer(&op,"wave_interval")+
          (integer(&op,"group_count")-1)*integer(&op,"group_interval");
      busy.push_back({at,last,port(sr%32,1),&op});
    } else return;
  }
  // MXM return ports are permanently excluded from C2C. A transpose
  // with a single, proved sink can return on that fabric while the MXM
  // has no output there. Keep inputs, clocks, addresses and terminal
  // semantics intact. Check both fabrics for the whole operation.
  using WS=fc::target::NativeProjectionTiming;
  const I word=ftlpu::sxm_fifo::width;
  struct Return { I first,last,side; Mask mask; };
  std::vector<Return> routed;
  auto relocate=[&](Op sx) {
    const I at=integer(sx,"cycle"),side=integer(sx,"hemisphere");
    auto it=windows.upper_bound(at);
    if(it==windows.end() || side<0 || side>1)return;
    auto &w=it->second;
    const I emit=at+ftlpu::sxm_fifo::output_offset;
    const I last=at+ftlpu::sxm_fifo::execution_cycles-1;
    if(at<w.origin || last+guard>w.stop)return;
    auto ids=sx->getAttrOfType<mlir::ArrayAttr>("destination_streams");
    if(!ids || ids.size()!=2)return;
    const I from=llvm::cast<mlir::IntegerAttr>(ids[0]).getInt()-32;
    if(from<0 || from>30 || from%2 ||
       llvm::cast<mlir::IntegerAttr>(ids[1]).getInt()!=from+33)return;
    // Match by actual phase on the linear return route, including the
    // passive crossing. Reject partial, duplicated and preserving sinks.
    Op sink[2]={};
    Mask blocked=inputPorts;
    for(const auto &b:busy) {
      if(b.first>last+guard || b.last+guard<at)continue;
      blocked|=b.mask;
      if(!b.op || !(b.mask&port(from,2)))continue;
      auto m=llvm::cast<MemTransferOp>(b.op);
      const I sr=m.getPackedStream();
      const bool local=sr>=32;
      if(m.getOpcode()=="read" || I(m.getHemisphere())!=(local?side:1-side))continue;
      const I hop=WS::hop(integer(b.op,"slice"));
      const I start=emit+(local?hop:2*WS::hop(0)+2-hop);
      if(b.last<start || b.first>=start+word)continue;
      if(sink[sr%2] || m.getOpcode()!="write" || b.first!=start ||
         b.last!=start+word-1 || I(m.getRepeatCount())!=word ||
         m.getRepeatInterval()!=1 || integer(b.op,"group_count")!=1 ||
         integer(b.op,"wave_count")!=1 || integer(b.op,"address_stride")!=1 ||
         b.op->hasAttr("delay3") || b.op->hasAttr("outer_group_size") ||
         b.op->hasAttr("address_binding") || b.op->hasAttr("runtime_prefetch") ||
         b.op->hasAttr("weight_page") || b.last+guard>w.stop)return;
      sink[sr%2]=b.op;
    }
    if(!sink[0] || !sink[1] || integer(sink[0],"hemisphere")!=integer(sink[1],"hemisphere") ||
       integer(sink[0],"cycle")!=integer(sink[1],"cycle"))return;
    for(const auto &b:results)
      if(b.first<=last+guard && b.last+guard>=at)blocked|=b.mask;
    // Opposite sources use disjoint directed paths: local reverse and
    // opposite forward. Reuse only between these fully matched trains.
    for(const auto &b:routed)
      if(side==b.side && b.first<=last+guard && b.last+guard>=at)blocked|=b.mask;
    I dest=-1;
    for(I id=0;id<32;id+=2) {
      const auto pair=port(id,2);
      if(!(pair&blocked) && (pair&w.fixed.native)==pair){dest=id;break;}
    }
    if(dest<0)return;
    auto member=[&](Op p){return p==sx || p==sink[0] || p==sink[1];};
    auto old=w.resources().receipt();
    auto trial=w.fixed;
    I count=0;
    for(auto &u:w.uses) {
      if(!member(u.op)){trial.use(u.mask,u.edge);continue;}
      if(u.edge>w.stop-w.origin || (u.mask&~port(from,2)))return;
      trial.use((u.mask>>from)<<dest,u.edge);
      ++count;
    }
    const auto next=trial.receipt();
    if(count!=(integer(sink[0],"hemisphere")==side?4:2) || !old || !next ||
       w.traffic.ready(*next)>=w.traffic.ready(*old))return;
    for(auto &u:w.uses)if(member(u.op))u.mask=(u.mask>>from)<<dest;
    sx->setAttr("destination_streams",s.b.getI64ArrayAttr({32+dest,33+dest}));
    for(Op p:sink)s.set(p,"packed_stream",integer(p,"packed_stream")-from+dest);
    routed.push_back({at,last,side,port(dest,2)});
    physicalPlacements.push_back(J{{"role","page_fifo_route"},{"binding",w.binding},
        {"start",at},{"end",last+1},{"side",side},{"from",from},{"to",dest},
        {"old_rx",*old},{"new_rx",*next},
        {"ready_gain",w.traffic.ready(*old)-w.traffic.ready(*next)}});
  };
  if(WS::fits(s.target)) {
    // Later releases may mask an earlier one. Keep the original busy
    // reservations in place as a conservative bound for following moves.
    llvm::stable_sort(fifos,[](Op a,Op b){return integer(a,"cycle")>integer(b,"cycle");});
    for(Op op:fifos)relocate(op);
  }
  struct Batch { I first,last; std::vector<Op> ops; };
  std::map<std::pair<I,I>,Batch> batches;
  for(const auto &r:s.transferRegions) {
    if(!live.count(r.first) || !live.count(r.last) || r.report>=s.transportDomains.size())continue;
    auto *report=s.transportDomains[r.report].getAsObject();
    if(!report || report->getString("route")!="passive_sr_multicast" ||
       report->getInteger("byte_planes")!=2)continue;
    const I start=integer(r.first,"cycle"),from=integer(r.first,"packed_stream")-32;
    auto it=windows.upper_bound(start);
    if(it==windows.end() || from<0 || from>30 || from%2)continue;
    const auto &w=it->second;
    std::vector<Op> ops;
    for(Op p=r.first;p && live.count(p) && ops.size()<6;p=p->getNextNode()) {
      ops.push_back(p);
      if(p==r.last)break;
    }
    if(ops.size()!=6 || ops.back()!=r.last)continue;
    const I count=integer(r.first,"repeat_count");
    I last=start;
    auto closed=[&]() {
      if(count<=0)return false;
      for(Op p:ops) {
        if(integer(p,"repeat_count")!=count || integer(p,"repeat_interval")!=1 ||
           integer(p,"group_count")!=1 || integer(p,"wave_count")!=1 ||
           p->hasAttr("runtime_prefetch") || p->hasAttr("delay3") || p->hasAttr("weight_page") ||
           p->hasAttr("address_binding") || p->hasAttr("outer_group_size") ||
           integer(p,"cycle")<start)return false;
        last=std::max(last,integer(p,"cycle")+count-1);
      }
      for(I i=0;i<2;++i) {
        Op a=ops[3*i],b=ops[3*i+1],c=ops[3*i+2];
        const I x=integer(a,"slice")/group,y=integer(b,"slice")/group;
        if(x<=y || llvm::cast<MemTransferOp>(a).getOpcode()!="read" ||
           llvm::cast<MemTransferOp>(b).getOpcode()!="write" ||
           llvm::cast<MemTransferOp>(c).getOpcode()!="write_tap" ||
           integer(a,"packed_stream")!=32+from+i || integer(b,"packed_stream")!=from+i ||
           integer(c,"packed_stream")!=32+from+i ||
           integer(a,"hemisphere")!=integer(c,"hemisphere") ||
           integer(a,"hemisphere")+integer(b,"hemisphere")!=1 ||
           integer(a,"cycle")!=start || integer(b,"cycle")!=start+x+y+2 ||
           integer(c,"cycle")!=start+x-y)return false;
        for(auto key:{"bank","slice","address","address_stride"})
          if(integer(b,key)!=integer(c,key))return false;
      }
      return start>=w.origin && last+guard<=w.stop;
    };
    if(!closed())continue;
    auto &q=batches.try_emplace({w.stop,from},Batch{start,last,{}}).first->second;
    q.first=std::min(q.first,start);
    q.last=std::max(q.last,last);
    q.ops.insert(q.ops.end(),ops.begin(),ops.end());
  }
  if(std::getenv("FTLPU_GRAPH_PROGRESS"))
    llvm::errs()<<"page bridge groups="<<batches.size()<<" fixed="<<fixed<<"\n";
  for(const auto &[key,q]:batches) {
    auto &w=windows.at(key.first);
    const I from=key.second;
    Mask blocked=fixed;
    // A consumer outside the closed region might also tap the original
    // read. Reject even an ambiguous hit anywhere in its flight envelope.
    for(const auto &b:busy)
      if(b.first<=q.last+guard && b.last+guard>=q.first &&
         !llvm::is_contained(q.ops,b.op))blocked|=b.mask;
    if(blocked&port(from,2))continue;
    blocked|=port(from,2);
    auto base=w.fixed;
    I moved=0,release=0;
    for(const auto &u:w.uses)
      if(llvm::is_contained(q.ops,u.op)) {
        ++moved;
        release=std::max(release,u.edge);
      }
      else base.use(u.mask,u.edge);
    if(moved!=I(q.ops.size()/3*2))continue;
    auto old=w.resources().receipt();
    if(!old)continue;
    I dest=-1,best=*old;
    for(I id=0;id<32;id+=2) {
      if(blocked&port(id,2))continue;
      auto trial=base;
      trial.use(port(id,2),release);
      if(auto rx=trial.receipt();rx && *rx<best) {
        dest=id;
        best=*rx;
      }
    }
    if(std::getenv("FTLPU_GRAPH_PROGRESS"))
      llvm::errs()<<"page bridge binding="<<w.binding<<" dest="<<dest
                  <<" old="<<*old<<" new="<<best<<"\n";
    if(dest<0 || w.traffic.ready(best)>=w.traffic.ready(*old))continue;
    for(auto &u:w.uses)if(llvm::is_contained(q.ops,u.op))
      u.mask=port(dest+integer(u.op,"packed_stream")%2,1);
    for(Op p:q.ops)s.set(p,"packed_stream",integer(p,"packed_stream")-from+dest);
    busy.push_back({q.first,q.last,port(dest,2)});
    physicalPlacements.push_back(J{{"role","page_bridge_route"},{"binding",w.binding},
        {"start",q.first},{"end",q.last+1},{"from",from},{"to",dest},
        {"domains",I(q.ops.size()/6)},{"old_rx",*old},{"new_rx",best},
        {"ready_gain",w.traffic.ready(*old)-w.traffic.ready(best)}});
  }
#endif
}
