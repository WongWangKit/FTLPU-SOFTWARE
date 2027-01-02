// Place already allocated attention trains into idle resources of
// earlier weight epochs. Never change the stops or extend an epoch.
// Match the original prefix's two-way FIFO routes. The core-only
// route would alias parameter reads while a projection is active.
#include "HeadCaptureRoutes.inc"
auto placeBeforeTail=[&]() {
  if(!fillPrefix || !priorStop || s.target.streams().streams_per_direction!=32)return;
  struct Epoch {
    I stop=0,end=0;
    std::set<I> units;
    std::map<I,I> retiring;
    std::vector<std::pair<I,I>> compute;
    bool enabled=false;
    Calendar busy;
  };
  using Word=std::tuple<I,I,I,I>;
  std::map<I,Epoch> windows;
  std::map<Word,std::pair<I,I>> live;
  for(auto &op:s.function.front())if(auto tl=llvm::dyn_cast<TimelineOp>(op)) {
    auto name=tl.getName();
    if(integer(&op,"start")>=left)continue;
    if(name.contains("drain."))return;
    if(!name.starts_with("c2c.window.binding:"))continue;
    I start=integer(&op,"start"),stop=integer(&op,"end");
    if(!windows.empty())windows.rbegin()->second.end=start;
    windows[stop].stop=stop;
  }
  if(windows.size()<2 || windows.rbegin()->first!=priorStop)return;
  // Keep the existing final-page placement candidate. Earlier epochs
  // must also protect data read or overwritten on that last page.
  windows.rbegin()->second.end=left;
  I terminalEnd=priorStop;
  for(const auto &[name,line]:lines)
    if(llvm::StringRef(name).ends_with(".linear_projection") &&
       integer(line,"start")>=priorStop && integer(line,"end")<=left)
      terminalEnd=std::max(terminalEnd,integer(line,"end"));
  for(auto &op:s.function.front()) {
    if(!op.hasAttr("cycle"))continue;
    I at=integer(&op,"cycle");
    if(at>=left)continue;
    auto it=windows.upper_bound(at);
    if(it==windows.begin())return;
    auto &w=std::prev(it)->second;
    auto reserve=[&](Port p,I lo,I hi,I margin) {
      w.busy[p].push_back({p,lo,hi,margin});
    };
    if(llvm::isa<NativeW8TileOp>(op)) {
      const I unit=integer(&op,"unit_id");
      w.units.insert(unit);
      auto tail=windows.upper_bound(at+integer(&op,"compute_offset"));
      if(tail==windows.begin())return;
      auto &target=std::prev(tail)->second;
      const I begin=at+integer(&op,"compute_offset");
      if(&target!=&w && op.getAttrOfType<mlir::StringAttr>("backend").getValue()=="acc_out")
        target.retiring[unit]=std::max(target.retiring[unit],begin+integer(&op,"tokens")+
            fc::target::NativeProjectionTiming::resultOffset()+guard);
      else target.units.insert(unit);
      target.compute.emplace_back(begin,begin+integer(&op,"tokens"));
      continue;
    }
    if(llvm::isa<SxmOp>(op)) {
      reserve({5,integer(&op,"hemisphere"),0},at,at+word,guard);continue;
    }
    if(llvm::isa<NativeVxmFramesOp>(op)) {
      if(integer(&op,"frames")!=1 || !op.hasAttr("ftlpu.column_program"))return;
      w.enabled=true;
      reserve({7,0,0},at,at+integer(&op,"frame_interval"),physicalIcuRefill());continue;
    }
    auto m=llvm::dyn_cast<MemTransferOp>(op);
    if(!m)return;
    I side=m.getHemisphere(),id=integer(&op,"slice"),bank=integer(&op,"bank");
    I sr=m.getPackedStream(),n=m.getRepeatCount();
    I waves=integer(&op,"wave_count"),groups=integer(&op,"group_count");
    // The candidate is a normal (one cycle per SL) transfer. A
    // delay3 macro can run 2*SL later relative to that transfer,
    // never earlier. The SR still needs full fabric protection.
    const I lag=op.hasAttr("delay3")?2*(sl-1):0;
    I hi=at+(n-1)*m.getRepeatInterval()+1+(waves-1)*integer(&op,"wave_interval")+
         (groups-1)*integer(&op,"group_interval");
    if(hi>w.end || n<=0 || waves<=0 || groups<=0)return;
    reserve({side,id,bank},at,hi+lag,physicalIcuRefill());
    reserve({2+side,sr,0},at-lag,hi+lag,guard);
    if(m.getOpcode()!="read" && sr<32)
      reserve({3-side,sr+32,0},at-lag,hi+lag,guard);
    for(I g=0;g<groups;++g)for(I u=0;u<waves;++u) {
      I row=integer(&op,"address")+g*integer(&op,"group_address_stride")+
            u*integer(&op,"wave_address_stride");
      for(I beat=0;beat<n;++beat,row+=integer(&op,"address_stride")) {
        auto &ends=live[{side,id,bank,row}];
        if(m.getOpcode()!="read")ends.first=std::max(ends.first,hi+lag+guard);
        ends.second=std::max(ends.second,hi+lag+guard);
      }
    }
  }
  // Prefer a unique recurrent vacancy, inferred from the issued
  // projection programs. Do not infer an idle core from the shape.
  I spare=-1;
  if(planner.policies.get("ftlpu.head_slot_priority")) {
    const I count=2*s.target.throughput().mxms_per_hemisphere;
    I occurrences=0;
    for(const auto &[stamp,w]:windows) {
      if((stamp!=priorStop && !w.enabled) || I(w.units.size())!=count-1)continue;
      I unit=0;
      while(unit<count && w.units.count(unit))++unit;
      if(unit==count || (spare>=0 && unit!=spare)) {
        spare=-1;
        break;
      }
      spare=unit;
      ++occurrences;
    }
    if(occurrences<2)spare=-1;
  }
  // Price each legal prefix on its actual issue queues before choosing
  // an order. Pinning a newly ready job can postpone the next receive wave,
  // even when the associated matrix load and the command queue both fit.
  const auto ingress=pageReceipts(priorStop);
  std::map<I,ReceivePorts> initialPorts;
  for(const auto &[stop,epoch]:ingress)
    if(stop<=priorStop)initialPorts.emplace(stop,epoch.resources());
  receiveEpochs=I(initialPorts.size());
  const auto transportGuard=fc::schedule::commonBarrierDrainCycles(s.target);
  auto charge=[&](auto &ports,const Job &job,I start,CaptureRoute route) -> I {
    auto pos=ports.upper_bound(start);
    if(pos==ports.end())return 0;
    const auto &w=ingress.at(pos->first);
    if(start<w.origin-1)return 0;
    auto &r=pos->second;
    const I before=w.cost(r);
    for(auto op:job.ops) {
      const I at=start+integer(op,"cycle")-job.at-w.origin;
      if(auto m=llvm::dyn_cast<MemTransferOp>(op)) {
        const I last=at+(I(m.getRepeatCount())-1)*I(m.getRepeatInterval());
        if(integer(op,"bank")==w.bank && llvm::is_contained(w.queues,integer(op,"slice")))
          r.usePort(last,sl,op->hasAttr("delay3"));
        I sr=m.getPackedStream();
        if(job.unit==4)sr+=m.getOpcode()=="read"?route.input-16:route.output-4;
        if(sr>=32 && sr<64)r.use(uint32_t(1)<<(sr-32),last+transportGuard);
      } else if(llvm::isa<NativeVxmFramesOp>(op)) {
        r.use(columnPortMask(op),at+integer(op,"frame_interval")-sl-1+transportGuard);
      } else if(llvm::isa<SxmOp>(op) && route.output>=0 && route.output<=30)
        r.use(uint32_t(3)<<route.output,at+ftlpu::sxm_fifo::execution_cycles-1+transportGuard);
    }
    return w.cost(r)-before;
  };
  // Keep independent calendars. Context-first prioritizes draining PV.
  // Score-first may free a later page for a complete softmax chain.
  for(bool protect:{false,true})for(I scheme=0;scheme<(spare<0?2:4);++scheme) {
    const bool scoreFirst=scheme%2;
    if(protect && initialPorts.empty())continue;
    auto wave=initialPorts;
    I cost=0;
    V priority(size,1);
    for(I i=0;i<size;++i) {
      if(i<sweep)priority[i]=2;
      else if(jobs[i].unit<4 && planner.nodes[jobs[i].id].outputs.front().dtype==
              (scoreFirst?"f32":"bf16"))priority[i]=0;
    }
    // A train with just one possible engine cannot move into a full
    // projection. Let its dependencies claim the thin epochs first.
    // The calendar still checks the actual unit, both buffers, both
    // streams and every access to the shared MEM queues.
    if(scheme>=2)for(I i=sweep;i<size;++i)
      if(jobs[i].unit==spare)priority[i]=-1;
    auto candidate=windows;
    std::map<I,CaptureRoute> routes;
    std::map<I,I> admitted;
    std::set<I> alternate;
    const auto order=orderBy(deps,priority);
    I scoreFloor=0;
    // First keep the normal score/context frontier unchanged. Then
    // search the remaining holes for standalone captures whose inbound
    // and return ports can use different stream numbers. Preserve the
    // first selection too: an extra admitted FIFO is not a speed metric.
    for(I passIndex=0;passIndex<3;++passIndex) {
      const bool supplement=passIndex==1;
      for(I i:order) {
        auto &j=jobs[i];
        if(admitted.count(i) || (supplement && (i>=sweep || j.unit!=4)))continue;
        I duration=j.end-j.at,ready=0;
        bool legal=true;
        for(I pred:deps[i]) {
          if(!admitted.count(pred)){legal=false;break;}
          ready=std::max(ready,admitted.at(pred)+jobs[pred].end-jobs[pred].at+guard);
        }
        bool isScore=j.unit<4 && planner.nodes[j.id].outputs.front().dtype=="f32";
        if(isScore)ready=std::max(ready,scoreFloor);
        if(!legal)continue;
        const auto ports=captureRoute(j,false);
        auto spans=j.busy;
        for(auto &x:spans) {
          auto &[kind,id,bank]=x.key;
          if(j.unit==4 && (kind==2 || kind==3) &&
             id!=ports.input && id!=ports.input+1 &&
             id%32!=ports.output && id%32!=ports.output+1)legal=false;
          if(kind>=2)x.guard=std::max(x.guard,guard);
        }
        if(j.unit==5)spans.push_back({{7,0,0},0,duration,physicalIcuRefill()});
        // A BF16 DirectOut streams one raw word into a selected WS buffer.
        // Load and raw dequant can overlap a previous compute on the other
        // buffer. Compute and backend retain the same relative latency.
        I load=-1,mac=-1,tokens=0;
        for(auto op:j.ops)if(llvm::isa<NativeW8TileOp>(op)) {
          auto raw=op->getAttrOfType<mlir::StringAttr>("weight_format");
          auto buffer=op->getAttrOfType<mlir::BoolAttr>("buffer");
          if(raw && raw.getValue()=="raw_bf16" && buffer && !buffer.getValue() &&
             integer(op,"load_offset")==0 && integer(op,"unit_id")==j.unit) {
            load=integer(op,"cycle")-j.at;
            mac=load+integer(op,"compute_offset");tokens=integer(op,"tokens");
          }
        }
        const bool overlap=j.unit<4 && load>=0 && mac>=load+word &&
            tokens>0 && tokens<=word;
        if(j.unit<4 && !overlap)spans.push_back({{6,j.unit,0},0,duration,guard});
        if(overlap) {
          spans.push_back({{6,j.unit,0},load,load+word,guard});
          spans.push_back({{6,j.unit,1},mac,mac+tokens,guard});
        }
        for(auto op:j.ops) {
          auto m=llvm::dyn_cast<MemTransferOp>(op);
          if(!m)continue;
          if(op->hasAttr("address_binding") || op->hasAttr("runtime_prefetch"))legal=false;
          if(j.unit==4 && m.getOpcode()=="read" &&
             m.getPackedStream()!=16 && m.getPackedStream()!=17)legal=false;
          I row=integer(op,"address");
          for(I r=0;r<I(m.getRepeatCount());++r,row+=integer(op,"address_stride")) {
            auto it=live.find({m.getHemisphere(),integer(op,"slice"),integer(op,"bank"),row});
            if(it!=live.end()) {
              const I available=m.getOpcode()=="read"?it->second.first:it->second.second;
              ready=std::max(ready,available-(integer(op,"cycle")-j.at));
            }
          }
        }
        if(!legal)continue;
        // A moved output keeps its physical word until the original reader
        // runs. All earlier logical and physical predecessors must move too.
        I offset=-1,length=0;
        if(j.unit<4)for(auto op:j.ops)if(llvm::isa<NativeW8TileOp>(op)) {
          offset=integer(op,"cycle")-j.at+integer(op,"compute_offset");
          length=integer(op,"tokens");
        }
        // Launch a DirectOut inside an actual projection Compute run when
        // possible. A page boundary, load or final WS drain alone does not
        // mean the matrix engines are doing useful work.
        for(I pass=offset<0;pass<2 && !admitted.count(i);++pass)
        for(auto &[stamp,w]:candidate) {
          // The last value projection already shares its epoch with
          // the resident core, including NVX3. Admit all three types up
          // to the real projection retirement. Earlier epochs must have
          // an existing column command to preserve C2C admission.
          const bool terminal=stamp==priorStop;
          if((!terminal && !w.enabled) || w.units.empty() || w.units.count(j.unit))continue;
          const I limit=terminal?std::min(w.end,terminalEnd):w.end;
          // Try both proven projection stream pairs. Keep the pair as
          // part of the placement so emission cannot silently revert to
          // a route that another capture has since acquired.
          I best=limit;
          CaptureRoute selected{};
          std::vector<Span> winner;
          bool second=false;
          const CaptureRoute choices[]={{14,14},{20,20},{22,22},{14,22},{22,14},{14,4},{22,4}};
          const auto &node=planner.nodes[j.id];
          const bool earlyMirror=terminal && j.unit==4 && j.id<root &&
                node.fifoCaptureSide==1 && node.mirroredJoin && node.inputs.size()==1 &&
                node.inputs.front().shape==V{word,word};
          for(auto route:choices) {
            if(route.input==20 && (best==limit || !canRouteHeadCapture(j,ports,stamp,limit,best)))continue;
            if(j.unit!=4 && route.input!=14)break;
            const bool mirror=earlyMirror && route.input==14 && route.output==22;
            if(!mirror && supplement!=(route.input!=route.output))continue;
            // Keep the low return pair only on the route where it was
            // already selected for this capture and physical hemisphere.
            if(route.output==4 && ports.output!=4)continue;
            auto proposed=spans;
            if(j.unit==4)for(auto &x:proposed) {
              auto &[kind,id,bank]=x.key;
              if(kind!=2 && kind!=3)continue;
              if(id==ports.input || id==ports.input+1)id+=route.input-ports.input;
              else id+=route.output-ports.output;
            }
            for(I buffer=0;buffer<=(overlap?1:0);++buffer) {
            if(overlap)proposed.push_back({{8,j.unit,buffer},load,mac+tokens,guard});
            I start=std::max(ready,stamp+guard);
            if(j.unit<4 && w.retiring.count(j.unit))
              start=std::max(start,w.retiring.at(j.unit));
            while(start+duration+guard<=limit) {
              I next=start;
              for(auto &x:proposed) {
                auto it=w.busy.find(x.key);
                if(it==w.busy.end())continue;
                for(auto &y:it->second) {
                  I margin=std::max(x.guard,y.guard);
                  if(start+x.lo<y.hi+margin && start+x.hi+margin>y.lo)
                    next=std::max(next,y.hi+margin-x.lo);
                }
              }
              if(next==start && !pass) {
                I earliest=limit;
                for(auto [lo,hi]:w.compute)
                  if(start+offset<hi)
                    earliest=std::min(earliest,std::max(start,lo+1-length-offset));
                next=earliest;
              }
              if(next==start)break;
              start=next;
            }
            if(start+duration+guard<=limit && ((route.input==20 || (mirror && best<limit && selected.input==14)) ? start==best : start<best)) {
              best=start;selected=route;winner=proposed;second=buffer!=0;
            }
            if(overlap)proposed.pop_back();
            }
          }
          if(best==limit)continue;
          const I start=best;
          if(!wave.empty()) {
            auto it=wave.upper_bound(start);
            if(it!=wave.end()) {
              auto original=it->second;
              I delta=charge(wave,j,start,selected);
              if(protect && delta>0){it->second=original;continue;}
              cost+=delta;
            }
          }
          if(isScore && j.id<root+2)scoreFloor=start+1;
          if(j.unit==4)routes.emplace(i,selected);
          for(auto x:winner) {
            x.lo+=start;x.hi+=start;
            w.busy[x.key].push_back(x);
          }
          if(second)alternate.insert(i);
          admitted[i]=start;
          break;
        }
      }
      if(!admitted.empty() && !llvm::is_contained(reservations,admitted)) {
        receivePenalty.push_back(cost);
        if(!initialPorts.empty() && std::getenv("FTLPU_GRAPH_PROGRESS"))
          llvm::errs()<<"receive pressure "<<cost<<" protected="<<protect<<" jobs="<<admitted.size()<<"\n";
        reservations.push_back(admitted);
        windowRoutes.push_back(routes);
        alternateWeights.push_back(alternate);
      }
    }
  }
};
placeBeforeTail();
