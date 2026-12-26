// The carried final panel writes throughout the beginning of the next
// Store epoch. A disjoint reduction or copy can use the idle suffix of
// this epoch instead. Propose closed packets without changing the program.
std::set<Op> earlierOps;
std::map<Op,I> earlierLines;
std::map<I,I> earlierFrames,earlierCopies;
std::map<Op,I> packetDelta;
#ifdef FTLPU_EXPERIMENTAL_PAGE_HOLD
if(retainRoutes && !q.vectors.empty() && !p.vectors.empty()) {
  using Mem=fc::schedule::MemTransferOp;
  using Line=fc::schedule::TimelineOp;
  const I reverse=s.target.streams().streams_per_direction;
  const I sl=s.target.throughput().tile_rows;
  const I guard=std::max<I>(physicalIcuRefill()+sl-1,flight);
  const auto end=[&](Op op) {
    return at(op)+(integer(op,"repeat_count")-1)*integer(op,"repeat_interval")+1+
        (integer(op,"wave_count")-1)*integer(op,"wave_interval")+
        (integer(op,"group_count")-1)*integer(op,"group_interval");
  };
  auto same=[&](Mem a,Mem b) {
    return a.getHemisphere()==b.getHemisphere() && a.getSlice()==b.getSlice() &&
           integer(a.getOperation(),"bank")==integer(b.getOperation(),"bank");
  };
  auto collides=[&](Op op) {
    return at(op)<finish+flight && llvm::any_of(moved,[&](Op r) {
      auto a=llvm::cast<Mem>(r);
      return a.getOpcode()=="write" && same(a,llvm::cast<Mem>(op));
    });
  };
  auto attempt=[&]() {
    if(reverse!=32 || sl<1 || q.stop>=firstDrain)return false;
    Op frame=*std::min_element(q.vectors.begin(),q.vectors.end(),
                               [&](Op x,Op y){return at(x)<at(y);});
    I firstTick=nextBegin,lastTick=q.stop;
    std::set<Op> packets;
    auto select=[&](const std::vector<Op> &group) {
      for(auto op:group) {
        auto m=llvm::cast<Mem>(op);
        if(!llvm::is_contained(q.mem,op) || at(op)<q.stop || end(op)>nextBegin ||
           !packets.insert(op).second ||
           op->hasAttr("address_binding") || op->hasAttr("delay3") ||
           op->hasAttr("weight_page") || op->hasAttr("runtime_prefetch") ||
           m.getRepeatInterval()!=1 || integer(op,"group_count")!=1 ||
           integer(op,"wave_count")!=1 || !m.getRepeatCount() ||
           (m.getRepeatCount()>1 && integer(op,"address_stride")!=1) ||
           dynamicPageSlices.count(m.getSlice()) ||
           (m.getOpcode()!="write" && m.getOpcode()!="read"))return false;
        firstTick=std::min(firstTick,at(op));
        lastTick=std::max(lastTick,end(op));
      }
      return true;
    };
    std::vector<Op> members;
    I frameEnd=0;
    for(Op op=frame->getNextNode();op && llvm::isa<Mem>(op);op=op->getNextNode())
      members.push_back(op);
    if(llvm::any_of(members,collides)) {
      if(!frame->hasAttr("ftlpu.column_program") || integer(frame,"frames")!=1 ||
         members.size()!=10 || !select(members))return false;
      const I t=at(frame),until=t+integer(frame,"frame_interval");
      I read=0;
      for(auto op:members) {
        auto m=llvm::cast<Mem>(op);
        if(at(op)<t || end(op)>until)return false;
        if(m.getOpcode()=="read") {
          if(m.getHemisphere()!=0 || m.getPackedStream()!=reverse+read ||
             m.getRepeatCount()<=1)return false;
          ++read;
        } else if(m.getRepeatCount()!=1)return false;
      }
      if(read!=2)return false;
      firstTick=std::min(firstTick,t);
      lastTick=std::max(lastTick,until);
      frameEnd=until;
      for(auto &r:nodeRanges)if(auto obj=r.getAsObject())
        if(obj->getInteger("nominal_start").value_or(-1)==t)
          if(auto id=obj->getInteger("node"))earlierFrames[*id]=t;
      if(earlierFrames.size()!=1)return false;
    }
    // Materialization emits both complete side copies before its own
    // timeline. Never separate the two byte planes or move a single read.
    for(auto op:q.mem)if(!packets.count(op) && collides(op) &&
                         llvm::cast<Mem>(op).getPackedStream()==reverse+20) {
      Op line=op;
      while(line && llvm::isa<Mem>(line))line=line->getNextNode();
      if(!line || !llvm::isa<Line>(line) ||
         !llvm::cast<Line>(line).getName().starts_with("mem_materialize."))return false;
      std::vector<Op> group;
      for(Op u=line->getPrevNode();u && llvm::isa<Mem>(u);u=u->getPrevNode())group.push_back(u);
      if(group.size()!=8 || !select(group))return false;
      const I start=integer(line,"start"),stop=integer(line,"end");
      // Materialization may reserve the transport before the ingress
      // closes. The actual eight issues, not this bookkeeping edge, must
      // all belong to q. Keep the full reservation in the destination.
      if(start<0 || start>=stop || stop>nextBegin)return false;
      if(!earlierLines.empty())return false;
      const I delta=tail-guard-stop;
      for(auto u:group) {
        auto m=llvm::cast<Mem>(u);
        if(at(u)<start || end(u)>stop || m.getPackedStream()%reverse/2!=10)return false;
        if(frameEnd)for(auto v:members) {
          auto n=llvm::cast<Mem>(v);
          if(same(m,n) || m.getPackedStream()%reverse==n.getPackedStream()%reverse)
            return false;
        }
        if(m.getOpcode()=="read")earlierCopies[at(u)]=delta;
        packetDelta[u]=delta;
      }
      lastTick=std::max(lastTick,stop);
      earlierLines[line]=delta;
    }
    if(packets.empty() || firstTick<q.stop || lastTick>nextBegin)return false;
    // Translate the independent packets rigidly, including the last SL.
    if(frameEnd) {
      packetDelta[frame]=tail-guard-frameEnd;
      for(auto u:members)packetDelta[u]=packetDelta[frame];
      earlierFrames.begin()->second=packetDelta[frame];
    }
    I begin=tail,ready=p.stop+guard;
    for(auto [u,d]:packetDelta)begin=std::min(begin,at(u)+d);
    for(auto [line,d]:earlierLines)begin=std::min(begin,integer(line,"start")+d);
    for(auto v:p.vectors)
      ready=std::max(ready,at(v)+integer(v,"frame_interval")+guard);
    if(begin<ready)return false;
    for(auto u:packets) {
      auto a=llvm::cast<Mem>(u);
      const I wire=a.getPackedStream()%reverse;
      for(auto tile:p.tiles) {
        if(tile->hasAttr("weight_format"))return false;
        for(auto key:{"weight_stream","activation_stream"})
          for(I b=0;b<2;++b)if((integer(tile,key)+b)%reverse==wire)return false;
        if(auto streams=tile->getAttrOfType<mlir::DenseI32ArrayAttr>("parameter_streams"))
          for(I id:streams.asArrayRef())if(id%reverse==wire)return false;
      }
      for(auto fifo:p.fifos)for(auto key:{"source_streams","destination_streams"}) {
        auto streams=fifo->getAttrOfType<mlir::ArrayAttr>(key);
        if(!streams)return false;
        for(auto stream:streams)
          if(llvm::cast<mlir::IntegerAttr>(stream).getInt()%reverse==wire)return false;
      }
    }
    // A live queue near the tail can block the very last candidate.
    // Translate all selected packets together to the last safe edge.
    // Jump across the entire conflicting interval, never split a frame
    // and never skip a data hazard merely because it is no longer live.
    I extra=0;
    for(;;) {
      I next=extra;
      for(auto u:packets) {
        auto a=llvm::cast<Mem>(u);
        const I t=at(u)+packetDelta.at(u)-extra;
        const I until=end(u)+packetDelta.at(u)-extra;
        const I wire=a.getPackedStream()%reverse;
        for(auto epoch:{&p,static_cast<const Epoch*>(&q)})for(auto other:epoch->mem) {
        if(packets.count(other))continue;
        auto b=llvm::cast<Mem>(other);
        const I release=end(other)+(other->hasAttr("delay3")?2*(sl-1):0);
        if(release+guard<=t)continue;
        const bool queue=same(a,b);
        if((queue || b.getPackedStream()%reverse==wire) &&
           at(other)<until+guard) {
          next=std::max(next,extra+until+guard-at(other));
          continue;
        }
        // An original successor remains a successor. Its distance from
        // the packet only grows. The new queue interval and both guards
        // were already checked above, independently of address aliases.
        if(!queue || at(other)>=end(u) ||
           (a.getOpcode()=="read" && b.getOpcode()=="read"))continue;
        if(integer(other,"group_count")!=1 || integer(other,"wave_count")!=1 ||
           other->hasAttr("address_binding") || integer(other,"address_stride")<0)return false;
        const I lo=integer(other,"address");
        const I hi=lo+1+(I(b.getRepeatCount())-1)*integer(other,"address_stride");
        const I base=integer(u,"address");
        if(base<hi && lo<base+I(a.getRepeatCount()))return false;
        }
      }
      if(next==extra)break;
      if(begin-next<ready)return false;
      extra=next;
    }
    for(auto &[op,d]:packetDelta)d-=extra;
    for(auto &[line,d]:earlierLines)d-=extra;
    for(auto &[key,d]:earlierFrames)d-=extra;
    for(auto &[key,d]:earlierCopies)d-=extra;
    earlierOps=std::move(packets);
    if(!earlierFrames.empty())earlierOps.insert(frame);
    return true;
  };
  if(!attempt()) {
    earlierOps.clear();earlierLines.clear();earlierFrames.clear();earlierCopies.clear();
    packetDelta.clear();
  }
}
#endif
