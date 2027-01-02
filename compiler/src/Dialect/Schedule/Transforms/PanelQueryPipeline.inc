// Unrelated transport domains may precede or follow a pipelined
// interval. A domain intersecting it (including a straddling transfer)
// keeps the original schedule. A translated suffix also owns its records.
bool clearPanelTransfers(I begin,I end) {
  if(end<=begin)return false;
  for(auto &e:s.transportDomains) {
    auto r=e.getAsObject();
    if(!r)return false;
    auto lo=r->getInteger("start"),hi=r->getInteger("end");
    if(!lo || !hi || *lo<0 || *lo>=*hi || (*hi>begin && *lo<end))return false;
  }
  return true;
}
void translatePanelTransfers(I end,I delta) {
  for(auto &e:s.transportDomains) {
    auto r=e.getAsObject();
    if(*r->getInteger("start")>=end)
      for(auto k:{"start","end"})(*r)[k]=*r->getInteger(k)+delta;
  }
}

// Overlap otherwise independent BF16 panel products and column reductions.
// No operation is synthesized here. Bound SRAM, operand order, accumulator
// parts and LUT rounding stay with their original commands. All proposals
// use the same ICU, MEM, SR, FIFO and row hazard calendar as graph placement.
llvm::json::Array pipelinePanelQueries(const std::set<I> &pairedCaptures) {
  llvm::json::Array report;
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
  using Op=mlir::Operation*;
  using M=fc::schedule::MemTransferOp;
  using W=fc::schedule::NativeW8TileOp;
  using X=fc::schedule::SxmOp;
  using F=fc::schedule::NativeVxmFramesOp;
  using T=fc::schedule::TimelineOp;
  using B=fc::schedule::BindingOp;
  if(!planner.panelQueryPipeline || !planner.panelFifoOverlap ||
     !planner.panelDirectFifo || !planner.paddedPanelKeyWords ||
     !planner.panelSoftmaxColumns || !planner.foldPanelReductions ||
     !ftlpu::hw::config::kSxmUseFifo || !graphScheduleEnabled ||
     !graphScheduleBoundary.empty() ||
     weightPingPong || planner.persistentState || !pairedWindows.empty() ||
     !fc::target::NativeProjectionTiming::fits(s.target) ||
     s.target.streams().streams_per_direction!=32 ||
     !planner.policies.get("ftlpu.vxm_output_each")) return report;
  const auto ports=planner.panelBankedColumns ? ResourceCalendar::MemoryPorts::IndependentBanks :
                                             ResourceCalendar::MemoryPorts::SharedSlice;
  const I word=s.target.memory().bytes_per_word;
  const I guard=physicalStreamFlight()+s.target.throughput().tile_rows+
                physicalIcuRefill();
  const I count=planner.nodes.size();
  std::map<std::string,Op> lines;
  for(auto &op:s.function.front()) {
    if(op.hasAttr("ready_cycle") || physicalPageFence(&op))return report;
    if(auto b=llvm::dyn_cast<B>(op);b && physicalBindingFence(b))return report;
    if(auto t=llvm::dyn_cast<T>(op)) {
      if(physicalTimelineFence(t.getName()) && !t.getName().starts_with("imem.drain."))
        return report;
      if(!lines.emplace(t.getName().str(),&op).second)return report;
    }
  }
  for(const auto &n:planner.nodes)if(n.deviceTaskDrain || n.activationWindow>=0 ||
      (n.function && n.function->hasAttr("ftlpu.imem_drain_after")))return report;
  auto shift=[&](Op op,I delta) {
    for(auto k:{"cycle","start","end","result_cycle"})
      if(op->hasAttr(k))s.set(op,k,integer(op,k)+delta);
  };
  auto suffix=[&](Op begin,I id,I delta) {
    for(auto p=begin;p;p=p->getNextNode())shift(p,delta);
    for(auto arr:{&nodeRanges,&physicalPlacements})
      for(auto &e:*arr)if(auto r=e.getAsObject()) {
        auto node=r->getInteger("node");
        if(!node || *node<id)continue;
        for(auto k:{"nominal_start","nominal_end","serial_start","start","end"})
          if(auto t=r->getInteger(k))(*r)[k]=*t+delta;
      }
    s.cursor+=delta;
  };
  auto nominal=[&](I id)->I {
    for(auto &e:nodeRanges)if(auto r=e.getAsObject())
      if(r->getInteger("node")==id)return r->getInteger("nominal_start").value_or(-1);
    return -1;
  };
  auto frameAt=[&](I cycle)->Op {
    if(cycle<0)return nullptr;
    for(auto &op:s.function.front()) if(llvm::isa<F>(op) &&
        integer(&op,"cycle")==cycle) return &op;
    return nullptr;
  };
  // The preceding producer may finish after the first issue of a new
  // region. Drain all its physical ports before admitting the moved work.
  auto leftLimit=[&](Op start,I cycle) {
    I bound=cycle+guard;
    for(Op p=start->getPrevNode();p;p=p->getPrevNode()) {
      if(p->hasAttr("end"))bound=std::max(bound,integer(p,"end")+guard);
      if(!p->hasAttr("cycle"))continue;
      auto region=describePhysicalRegion({p},false,true,false,/*exactRows=*/false,/*directToVxm=*/false,/*fixedPanel=*/true);
      if(!region.fenceReason.empty())return s.cursor;
      bound=std::max(bound,region.end+guard);
    }
    return bound;
  };
  auto validMem=[&](Op op) {
    auto m=llvm::dyn_cast<M>(op);
    return m && !m.getAddressBinding() && !op->hasAttr("runtime_prefetch") &&
           !op->hasAttr("outer_group_size") && !op->hasAttr("result_cycle") &&
           integer(op,"group_count",1)==1 && integer(op,"wave_count",1)==1 &&
           integer(op,"repeat_interval",1)==1 && integer(op,"repeat_count")>0;
  };
  auto raw=[&](Op op) {
    auto f=op->getAttrOfType<mlir::StringAttr>("weight_format");
    auto backend=op->getAttrOfType<mlir::StringAttr>("backend");
    return llvm::isa<W>(op) && f && f.getValue()=="raw_bf16" && backend &&
           !integer(op,"load_offset") && integer(op,"tokens")>0 &&
           integer(op,"tokens")<=word && integer(op,"activation_stream")>=24 &&
           integer(op,"result_stream")>=56;
  };
  auto fixed=[&](ResourceCalendar &calendar,llvm::ArrayRef<Op> ops,I &release,I quantum=0) {
    auto a=describePhysicalRegion(ops,false,true,false,/*exactRows=*/false,/*directToVxm=*/false,/*fixedPanel=*/true,-1,quantum);
    if(!a.fenceReason.empty() || a.empty())return false;
    a.closed=true;
    release=std::max(release,a.end);
    calendar.commit(a,0);
    return true;
  };
  struct Packet {
    std::vector<Op> ops;
    I delta=0;
    std::string limit;
  };
  // Retain the actual limiting resource, not just the distance advanced.
  // Adjacent packets limited only by the preceding packet form one run.
  auto explain=[&](const std::vector<Packet> &packets) {
    llvm::json::Array reasons;
    I i=0;
    for(const auto &p:packets) {
      if(!i || p.delta!=packets[i-1].delta)
        reasons.push_back(J{{"packet",i},{"limit",p.limit},{"advance",-p.delta}});
      ++i;
    }
    return reasons;
  };
  // Preserve every established load/compute gap. A later K packet can
  // wait for its own probability rows, never overtake a prior packet.
  auto place=[&](ResourceCalendar &calendar,std::vector<Packet> &packets,I floor,I quantum=0) {
    I previous=std::numeric_limits<I>::min();
    for(auto &p:packets) {
      auto a=describePhysicalRegion(p.ops,false,true,false,/*exactRows=*/false,/*directToVxm=*/false,/*fixedPanel=*/true,-1,quantum);
      if(!a.fenceReason.empty() || a.empty())return false;
      a.closed=true;
      p.delta=calendar.place(a,std::max(floor,a.first+previous),p.limit);
      if(p.delta>=0)return false;
      previous=p.delta;
    }
    return true;
  };
  auto pipeContext=[&](I id) {
    const auto &node=planner.nodes[id];
    const I words=I(node.inputs.size())/2;
    if(!node.planarBf16Product || words<2 || I(node.inputs.size())!=2*words ||
       node.outputs.size()!=1 || node.outputs.front().dtype!="bf16" ||
       !lines.count(node.name) || llvm::is_contained(node.stagedInputs,true))return;
    Op endLine=lines.at(node.name);
    Op lastFifo=endLine->getPrevNode();
    while(lastFifo && !llvm::isa<T>(lastFifo))lastFifo=lastFifo->getPrevNode();
    if(!lastFifo || node.inputs[1].refs.empty())return;
    I fifo=node.inputs[1].refs.front().node;
    if(fifo<1 || fifo>=id || !planner.nodes[fifo].gatheredFifo ||
       planner.nodes[fifo].inputs.empty() || planner.nodes[fifo].inputs.front().refs.empty())return;
    I first=planner.nodes[fifo].inputs.front().refs.front().node;
    if(first<0 || first>=fifo)return;
    const I begin=nominal(first);
    Op start=frameAt(begin);
    if(!start)return;
    ResourceCalendar calendar(ports);
    // Producer writes and reverse panel reads share this calendar.
    // Their starts can abut at a non-multiple of the SL group height.
    const I quantum=planner.panelOperandRows && !node.outputs.front().shape.empty()
        ? node.outputs.front().shape.front() : 0;
    I release=begin,frames=0,captures=0,outputs=0;
    std::vector<Op> group;
    for(Op o=start;o;o=o->getNextNode()) {
      if(llvm::isa<B>(o))continue;
      if(llvm::isa<T>(o)) {
        if(physicalTimelineFence(llvm::cast<T>(o).getName()) || ++outputs!=captures)return;
        if(pairedCaptures.count(first+2*(outputs-1))) {
          if(outputs>=words || frames!=outputs)return;
          ++frames;
          continue;
        }
        if(outputs!=frames || !fixed(calendar,group,release,quantum))return;
        group.clear();
        if(o==lastFifo)break;
        continue;
      }
      if(llvm::isa<F>(o)) {
        if(!o->hasAttr("ftlpu.column_program") || integer(o,"frames")!=1)return;
        ++frames;
      } else if(llvm::isa<X>(o)) {
        if(llvm::cast<X>(o).getOpcode()!="transpose")return;
        ++captures;
      } else if(!validMem(o))return;
      group.push_back(o);
    }
    if(!group.empty() || words!=outputs)return;
    const I contextOwner=panelContextOwner(id);
    // Split the already emitted NMX2 chain only at true K boundaries.
    // Each packet carries all its reverse weight and activation reads.
    std::vector<Packet> packets;
    std::vector<Op> pending;
    for(Op o=lastFifo->getNextNode();o!=endLine;o=o->getNextNode()) {
      if(!o)return;
      if(llvm::isa<B>(o))continue;
      if(raw(o)) {
        const I k=I(packets.size());
        const auto backend=o->getAttrOfType<mlir::StringAttr>("backend");
        if(k>=words || integer(o,"unit_id")!=contextOwner || pending.empty() ||
           backend.getValue()!=(k==0?"store":k+1==words?"acc_out":"acc_store"))return;
        pending.push_back(o);
        packets.push_back({std::move(pending)});
        pending.clear();
      } else if(validMem(o)) {
        auto m=llvm::cast<M>(o);
        if(m.getOpcode()=="read" && I(packets.size())<words)pending.push_back(o);
        else if(m.getOpcode()=="write" && I(packets.size())==words)
          packets.back().ops.push_back(o);
        else return;
      } else return;
    }
    if(!pending.empty() || I(packets.size())!=words ||
       !place(calendar,packets,leftLimit(start,begin),quantum))return;
    const I end=integer(endLine,"end"),old=integer(endLine,"start");
    const I delta=std::max(packets.back().delta,release+guard-end);
    if(delta>=0 || old+packets.front().delta<=begin ||
       !clearPanelTransfers(begin,end))return;
    translatePanelTransfers(end,delta);
    for(auto &p:packets)for(auto op:p.ops)shift(op,p.delta);
    s.set(endLine,"start",old+packets.front().delta);
    s.set(endLine,"end",end+delta);
    for(auto &e:nodeRanges)if(auto r=e.getAsObject();r && r->getInteger("node")==id) {
      (*r)["start"]=old+packets.front().delta;
      (*r)["end"]=end+delta;
    }
    suffix(endLine->getNextNode(),id+1,delta);
    report.push_back(J{{"strategy","column_fifo_accumulator"},{"node",id},{"leases",explain(packets)},
        {"producer",first},{"packets",words},{"saved_cycles",-delta},
        {"memory_row_step",ResourceCalendar::rowStep(s.target.throughput().tile_rows,physicalRowQuantum,quantum)},
        {"first_advance",-packets.front().delta},{"last_advance",-packets.back().delta}});
  };
  for(I id=0;id<count;++id)pipeContext(id);
  // Chain full score waves on alternate resident weight banks. A wave
  // translates as a unit, including all four dot products, the local
  // multicast reads and the actual return writes. Partial waves retain
  // their own drained boundary and their previous bank selection.
  const auto score=[&](I n) {
    if(n<0 || n>=count)return false;
    const auto &p=planner.nodes[n];
    return p.planarBf16Product && p.inputs.size()==2 &&
           p.outputs.size()==1 && p.outputs.front().dtype=="f32";
  };
  const auto pipeBanks=[&](I first,I next) {
    const I units=s.target.memory().hemispheres*s.target.throughput().mxms_per_hemisphere;
    if(!planner.mxmBufferOverlap || units!=4 || first<=0 || next-first<2*units ||
       s.target.throughput().mxm_weight_buffers<2 ||
       !s.target.supports_mxm_weight_activation_overlap() ||
       !lines.count(planner.nodes[first-1].name))return;
    auto edge=lines.at(planner.nodes[first-1].name);
    I start=integer(edge,"end"),last=start,previous=0,drained=start;
    ResourceCalendar calendar(ports);
    Op o=edge->getNextNode();
    struct Wave {
      std::vector<Op> ops;
      Op cut;
      I delta;
    };
    std::vector<Wave> waves;
    for(I begin=first;begin+units<=next;begin+=units) {
      Wave w{};
      std::set<I> owners;
      I heads=0,maxEnd=0;
      for(;o;o=o->getNextNode()) {
        if(llvm::isa<B>(o))continue;
        if(auto t=llvm::dyn_cast<T>(o)) {
          if(t.getName().starts_with("imem.drain.")) {w.cut=o;break;}
          if(heads==units || t.getName()!=planner.nodes[begin+heads].name ||
             physicalTimelineFence(t.getName()) || integer(o,"start")<last)return;
          maxEnd=std::max(maxEnd,integer(o,"end"));
          ++heads;
        } else if(raw(o)) {
          auto bank=o->getAttrOfType<mlir::BoolAttr>("buffer");
          auto narrow=o->getAttrOfType<mlir::BoolAttr>("bf16_output");
          auto unit=integer(o,"unit_id");
          if(!bank || bank.getValue() || !narrow || narrow.getValue() ||
             unit<0 || unit>=units || !owners.insert(unit).second ||
             integer(o,"tokens")!=word ||
             o->getAttrOfType<mlir::StringAttr>("backend").getValue()!="direct_out")return;
        } else if(!validMem(o))return;
        w.ops.push_back(o);
      }
      if(!w.cut || heads!=units || I(owners.size())!=units ||
         integer(w.cut,"end")!=maxEnd || maxEnd<=last)return;
      for(I j=begin;j<begin+units;++j) {
        const auto &n=planner.nodes[j];
        if(llvm::is_contained(n.stagedInputs,true))return;
        for(const auto &a:n.inputs)
          for(Key p:a.refs.producers())if(p.first>=first)return;
      }
      auto region=describePhysicalRegion(w.ops,false,true,false,/*exactRows=*/false,/*directToVxm=*/false,/*fixedPanel=*/true,I(waves.size()%2));
      if(!region.fenceReason.empty() || region.empty())return;
      region.closed=true;
      std::string reason;
      w.delta=waves.empty()?0:calendar.place(region,previous+word,reason);
      // The surviving final cut must also drain all earlier waves.
      // Preserve the original release margin even for asymmetric routes.
      if(region.first+w.delta<start || maxEnd+w.delta<drained)return;
      drained=maxEnd+w.delta;
      calendar.commit(region,w.delta);
      previous=region.first+w.delta;
      last=maxEnd;
      waves.push_back(std::move(w));
      o=o->getNextNode();
    }
    const I delta=waves.back().delta;
    if(delta>=0 || !clearPanelTransfers(start,last))return;
    translatePanelTransfers(last,delta);
    for(I i=0;i<I(waves.size());++i) {
      const auto &w=waves[i];
      for(Op p:w.ops) {
        if(llvm::isa<W>(p))p->setAttr("buffer",s.b.getBoolAttr(i%2));
        shift(p,w.delta);
      }
      if(i+1==I(waves.size()))shift(w.cut,w.delta);
      else {
        lines.erase(llvm::cast<T>(w.cut).getName().str());
        w.cut->erase();
      }
    }
    const I stop=first+I(waves.size())*units;
    for(auto arr:{&nodeRanges,&physicalPlacements})
      for(auto &e:*arr)if(auto r=e.getAsObject()) {
        auto id=r->getInteger("node");
        if(!id || *id<first || *id>=stop)continue;
        const I d=waves.at((*id-first)/units).delta;
        for(auto key:{"nominal_start","nominal_end","serial_start","start","end"})
          if(auto t=r->getInteger(key))(*r)[key]=*t+d;
      }
    suffix(o,stop,delta);
    report.push_back(J{{"strategy","score_weight_banks"},{"node",first},{"producer",first-1},
         {"packets",I(waves.size())},{"saved_cycles",-delta},
         {"first_advance",0},{"last_advance",-delta}});
  };
  for(I first=0;first<count;) {
    if(!score(first)){++first;continue;}
    I next=first;
    while(score(next))++next;
    pipeBanks(first,next);
    first=next;
  }
  // A later query may have been scored speculatively. Pull the preceding
  // query's independent scale/max train into that wave. Each folded frame
  // owns exactly two graph nodes. Preserve their order and every original
  // refill interval. Never move a consumer over one of its own products.
  auto pipeScores=[&](I id) {
    if(!score(id-1) || score(id))return;
    I first=id-1;
    while(score(first-1))--first;
    if(first==0 || id-first<2 || !lines.count(planner.nodes[first-1].name))return;
    const I begin=nominal(id);
    Op frame=frameAt(begin);
    if(!frame)return;
    const I productsInWave=id-first;
    // An ordered gather for the cross-panel feedback can start before
    // the next arithmetic frame. Leave its immediately preceding frame
    // in the untouched suffix so no copy changes its relative timing.
    const I n=productsInWave-(s.transportDomains.empty()?0:1);
    if(id+2*n>=count)return;
    for(I i=0;i<n;++i) {
      const auto &scale=planner.nodes[id+2*i],&mx=planner.nodes[id+2*i+1];
      if(!scale.function || !mx.function || !independentRegion(scale) ||
         !independentRegion(mx) || !scale.function->hasAttr("ftlpu.column_rows") ||
         !mx.function->hasAttr("ftlpu.column_rows") ||
         scale.inputs.empty() || scale.inputs.front().refs.empty() ||
         nominal(id+2*i)!=nominal(id+2*i+1))return;
      for(const auto &x:scale.inputs)
        for(Key src:x.refs.producers())if(src.first>=first || !score(src.first))return;
      for(const auto &x:mx.inputs)
        for(Key src:x.refs.producers())if(src.first!=id+2*i)return;
    }
    auto edge=lines.at(planner.nodes[first-1].name);
    const I start=integer(edge,"end");
    std::vector<Op> cuts;
    ResourceCalendar calendar(ports);
    I release=start,products=0;
    for(Op o=edge->getNextNode();o!=frame;o=o->getNextNode()) {
      if(!o)return;
      if(llvm::isa<B>(o))continue;
      if(auto t=llvm::dyn_cast<T>(o)) {
        if(t.getName().starts_with("imem.drain."))cuts.push_back(o);
        else if(physicalTimelineFence(t.getName()))return;
        continue;
      }
      if(raw(o)) {
        if(o->getAttrOfType<mlir::StringAttr>("backend").getValue()!="direct_out")return;
        ++products;
      } else if(!validMem(o))return;
      if(!fixed(calendar,{o},release))return;
    }
    if(products!=productsInWave || cuts.empty() || integer(cuts.back(),"end")!=begin)return;
    std::vector<Packet> packets;
    Op after=frame;
    std::vector<size_t> packetAt;
    for(I i=0;i<n;++i) {
      // Paired words share the exact frame and all its resource leases.
      if(i && nominal(id+2*i)==nominal(id+2*i-2)) {
        packetAt.push_back(packetAt.back());
        continue;
      }
      packetAt.push_back(packets.size());
      while(after && llvm::isa<B>(after))after=after->getNextNode();
      if(!after || !llvm::isa<F>(after) || !after->hasAttr("ftlpu.column_program") ||
         integer(after,"frames")!=1 || integer(after,"cycle")!=nominal(id+2*i))return;
      Packet p;
      p.ops.push_back(after);
      for(after=after->getNextNode();after && !llvm::isa<F>(after);after=after->getNextNode()) {
        if(llvm::isa<B>(after))continue;
        if(!validMem(after))return;
        p.ops.push_back(after);
      }
      packets.push_back(std::move(p));
    }
    if(!after || integer(after,"cycle")!=nominal(id+2*n) ||
       !place(calendar,packets,leftLimit(edge->getNextNode(),start)))return;
    I delta=std::max(packets.back().delta,release+guard-integer(after,"cycle"));
    if(delta>=0 || !clearPanelTransfers(start,integer(after,"cycle")))return;
    translatePanelTransfers(integer(after,"cycle"),delta);
    // The internal iMEM subdivision hints no longer denote drained
    // boundaries. Earlier and later drained boundaries remain intact.
    for(auto c:cuts) {
      lines.erase(llvm::cast<T>(c).getName().str());
      c->erase();
    }
    for(const auto &p:packets)for(auto op:p.ops)shift(op,p.delta);
    for(auto arr:{&nodeRanges,&physicalPlacements})
      for(auto &e:*arr)if(auto r=e.getAsObject()) {
        auto index=r->getInteger("node");
        if(!index || *index<id || *index>=id+2*n)continue;
        const I d=packets[packetAt.at((*index-id)/2)].delta;
        for(auto k:{"nominal_start","nominal_end","serial_start","start","end"})
          if(auto t=r->getInteger(k))(*r)[k]=*t+d;
      }
    suffix(after,id+2*n,delta);
    report.push_back(J{{"strategy","query_score_columns"},{"node",id},{"leases",explain(packets)},
        {"producer",first},{"packets",I(packets.size())},{"saved_cycles",-delta},
        {"first_advance",-packets.front().delta},{"last_advance",-packets.back().delta}});
  };
  for(I id=1;id<count;++id)pipeScores(id);
#endif
  return report;
}
