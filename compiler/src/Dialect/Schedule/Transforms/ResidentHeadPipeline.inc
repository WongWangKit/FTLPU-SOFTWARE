// Pack the register-allocated, page-free interval between projections.
// A job owns one physical issue train. Preserve the original operations,
// including all lane delays, and change only their common origin.
void pipelineResidentHeads() {
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
  using Op=mlir::Operation*;
  using fc::schedule::MemTransferOp;
  using fc::schedule::NativeVxmFramesOp;
  using fc::schedule::NativeW8TileOp;
  using fc::schedule::SxmOp;
  using fc::schedule::TimelineOp;
  if(!planner.columnQK || !planner.splitMxmResults || !graphScheduleEnabled ||
     !graphScheduleBoundary.empty() || wideWaveCapacity()!=4 || !weightPingPong)return;
  using Port=std::tuple<I,I,I>;
  struct Span { Port key; I lo,hi,guard; };
  struct Job {
    I id=0,at=0,end=0,unit=-1,placed=0;
    std::vector<Op> ops;
    std::vector<Span> busy;
    V ids;
  };
  const I word=s.target.memory().bytes_per_word,sl=s.target.throughput().tile_rows;
  const I guard=std::max<I>(2*sl,physicalIcuRefill()+sl);
  std::map<std::string,Op> lines;
  std::map<I,llvm::json::Object*> report;
  I first=-1,last=-1;
  for(auto &r:nodeRanges)if(auto obj=r.getAsObject())
    if(auto id=obj->getInteger("node")) {
      report[*id]=obj;
      if(obj->getInteger("mxm_unit")) {
        if(first<0)first=*id;
        last=*id;
      }
    }
  if(first<0 || first==last)return;
  I left=report[first]->getInteger("start").value_or(-1);
  I right=s.cursor,stop=0,next=s.cursor;
  for(auto &op:s.function.front()) {
    if(op.hasAttr("ready_cycle") || (op.hasAttr("weight_ready_cycle") &&
        (!op.hasAttr("cycle") || integer(&op,"cycle")>=left)))return;
    if(auto line=llvm::dyn_cast<TimelineOp>(op)) {
      const auto name=line.getName();
      if(!lines.emplace(name.str(),&op).second && integer(&op,"start")>=left &&
         !name.contains("drain.") && !name.starts_with("c2c."))return;
      if(name.starts_with("c2c.window.binding:") && integer(&op,"start")>=left) {
        if(right==s.cursor){right=integer(&op,"start");stop=integer(&op,"end");}
        else next=std::min(next,integer(&op,"start"));
      }
    }
  }
  if(left<0 || !stop || next==s.cursor || left>=right)return;
  // Include a contiguous suffix of standalone panel captures. The FIFO
  // accepts the next matrix after W input beats while the first drains.
  const I root=first;
  while(first>0) {
    const auto &prior=planner.nodes[first-1];
    if(!prior.gatheredFifo || prior.activationWindow>=0 || prior.deviceTaskDrain ||
       !lines.count(prior.name) || integer(lines.at(prior.name),"end")!=left)break;
    left=integer(lines.at(prior.name),"start");
    --first;
  }
  while(last+1<I(planner.nodes.size()) && planner.nodes[last+1].gatheredFifo)++last;
  // Operations outside the region keep their original time domains.
  for(auto &op:s.function.front())if(auto tl=llvm::dyn_cast<TimelineOp>(op))
    if(integer(&op,"start")<left && integer(&op,"end")>left)return;
  std::vector<Job> jobs;
  std::map<I,I> owner;
  std::map<I,I> frames;
  std::map<Op,I> byLine;
  for(I id=first;id<=last;++id) {
    const auto &n=planner.nodes[id];
    if(!report.count(id) || n.deviceTaskDrain || n.activationWindow>=0 ||
       n.parallel>=0 || n.recurrent)return;
    auto &r=*report.at(id);
    Job j;j.id=id;
    if(n.gatheredFifo || n.planarBf16Product) {
      if(!lines.count(n.name))return;
      auto tl=lines.at(n.name);
      j.at=integer(tl,"start");j.end=integer(tl,"end");
      j.unit=n.gatheredFifo?4:r.getInteger("mxm_unit").value_or(-1);
      if(j.unit<0 || (j.unit!=4 && (r.getInteger("staged_operands").value_or(1) ||
         r.getInteger("bf16_reduction_words").value_or(0)!=1)))return;
      byLine[tl]=jobs.size();
    } else {
      j.unit=5;j.at=r.getInteger("nominal_start").value_or(-1);
      j.end=r.getInteger("nominal_end").value_or(-1);
      if(frames.count(j.at)) {
        I k=frames.at(j.at);
        if(k+1!=I(jobs.size()))return;
        jobs[k].ids.push_back(id);owner[id]=k;
        jobs[k].end=std::max(jobs[k].end,j.end);
        continue;
      }
      frames[j.at]=jobs.size();
    }
    if(j.at<left || j.end<=j.at || j.end>right)return;
    owner[id]=jobs.size();j.ids.push_back(id);jobs.push_back(j);
  }
  if(jobs.back().end!=right || frames.empty())return;
  std::vector<Op> train,drains;
  I frame=-1;
  for(auto &op:s.function.front()) {
    if(auto line=llvm::dyn_cast<TimelineOp>(op)) {
      auto t=integer(&op,"start");
      if(t<left || t>=right)continue;
      if(line.getName().starts_with("imem.drain.")){drains.push_back(&op);continue;}
      if(!byLine.count(&op))return;
      auto &j=jobs[byLine.at(&op)];
      j.ops=std::move(train);train.clear();j.ops.push_back(&op);frame=-1;
    } else if(op.hasAttr("cycle")) {
      auto t=integer(&op,"cycle");
      if(t<left || t>=right)continue;
      if(llvm::isa<NativeVxmFramesOp>(op)) {
        if(!frames.count(t) || !train.empty())return;
        frame=frames.at(t);
      }
      if(frame>=0 && t>=jobs[frame].end)frame=-1;
      if(frame>=0)jobs[frame].ops.push_back(&op);
      else train.push_back(&op);
    }
  }
  if(!train.empty())return;
  #include "DirectHeadReturns.inc"
  #include "LocalMatrixReturns.inc"
  // MEM ordering protects aliasing even between different logical owners.
  // The calendar also covers the unobserved side of a passive return.
  using Calendar=std::map<Port,std::vector<Span>>;
  // Fill a vacant matrix engine of the final value page. No new
  // transfers may cross its rendezvous. Reserve the prefix's real queues
  // and SRs, including the passive side of any FIFO returns.
  I priorStop=0,vectorEnd=0;
  std::set<I> occupiedUnits;
  Calendar prefix;
  auto admitPrefix=[&]() {
    for(auto &op:s.function.front())if(auto tl=llvm::dyn_cast<TimelineOp>(op))
      if(tl.getName().starts_with("c2c.window.binding:") && integer(&op,"end")<=left)
        priorStop=std::max(priorStop,integer(&op,"end"));
    if(!priorStop || left-priorStop<word+2*guard)return false;
    for(auto &op:s.function.front()) {
      if(!op.hasAttr("cycle"))continue;
      const I at=integer(&op,"cycle");
      if(at<priorStop || at>=left)continue;
      if(llvm::isa<NativeW8TileOp>(op)) {
        occupiedUnits.insert(integer(&op,"unit_id"));
        continue;
      }
      if(llvm::isa<SxmOp>(op))continue;
      if(llvm::isa<NativeVxmFramesOp>(op)) {
        if(integer(&op,"frames")!=1 || integer(&op,"frame_interval")<=0)return false;
        vectorEnd=std::max(vectorEnd,at+integer(&op,"frame_interval"));
        continue;
      }
      auto m=llvm::dyn_cast<MemTransferOp>(op);
      if(!m)return false;
      const I waves=integer(&op,"wave_count"),groups=integer(&op,"group_count");
      if(waves<1 || groups<1 || !m.getRepeatCount())return false;
      I h=m.getHemisphere(),sr=m.getPackedStream();
      I end=at+(integer(&op,"repeat_count")-1)*m.getRepeatInterval()+1+
          (waves-1)*integer(&op,"wave_interval")+(groups-1)*integer(&op,"group_interval");
      if(end>left)return false;
      auto reserve=[&](Port p) {
        prefix[p].push_back({p,at,end,op.hasAttr("delay3")?3*sl+physicalIcuRefill():guard});
      };
      reserve({h,integer(&op,"slice"),integer(&op,"bank")});
      reserve({2+h,sr,0});
      if(m.getOpcode()!="read" && sr<32)reserve({3-h,sr+32,0});
    }
    return !occupiedUnits.empty() && occupiedUnits.size()<4;
  };
  const bool fillPrefix=admitPrefix();
  #include "InterleavedColumnHeads.inc"
  auto canAdvance=[&](const Job &j) {
    if(!fillPrefix || j.unit>=4 || occupiedUnits.count(j.unit))return false;
    for(auto &v:planner.nodes[j.id].inputs)
      for(auto key:v.refs.producers()) {
        if(key.first<0 || key.first>=first)return false;
        const auto &src=planner.nodes[key.first];
        if(!src.gatheredFifo || !lines.count(src.name) ||
           integer(lines.at(src.name),"end")>priorStop)return false;
      }
    // A new direct output must not change the lifetime of a word used
    // anywhere in the preceding page, even when its queue has a hole.
    for(auto op:j.ops) {
      if(auto m=llvm::dyn_cast<MemTransferOp>(op)) {
        auto it=prefix.find({m.getHemisphere(),integer(op,"slice"),integer(op,"bank")});
        if(it!=prefix.end())for(auto &use:it->second)if(use.hi>vectorEnd)return false;
      } else if(llvm::isa<NativeW8TileOp>(op) &&
         (integer(op,"unit_id")!=j.unit ||
          op->getAttrOfType<mlir::StringAttr>("backend").getValue()!="direct_out"))return false;
    }
    return true;
  };
  std::map<I,I> reserved;
  bool terminalOccupied=false;
  bool tryEpochs=false;
  // Keep the allocator's declared capture hemisphere. The same routing
  // description is used for calendar admission and for final lowering.
  // The paired inward and outward return differ by one register bank.
  struct CaptureRoute { I input,output; };
  auto captureRoute=[&](const Job &j,bool outputPage)->CaptureRoute {
    const auto &n=planner.nodes[j.id];
    if(!outputPage && n.fifoCaptureSide==1 && n.mirroredJoin &&
       s.target.streams().streams_per_direction==32)
      return {18,4};
    if(n.fifoCaptureSide==1 && n.mirroredJoin && n.inputs.size()==1 &&
       n.inputs.front().shape==V{word,word} && s.target.streams().streams_per_direction==32)
      return {14,22};
    if(outputPage)return {22,20};
    if(n.fifoCaptureSide==1 && n.mirroredJoin && n.inputs.size()==2 &&
       n.in.empty() && s.target.streams().streams_per_direction==32)
      return {18,22};
    return {16,20};
  };
  // A vector train occupies one configuration queue. Independent heads
  // need not execute in enumeration order. Model the full frame and ICU
  // refill, including the two halves of every fused FP32 column.
  bool vectorHoles=false;
  auto pack=[&](I from,I floor,I macReady,Calendar calendar,const V *order=nullptr,bool holes=false)->I {
    std::map<std::tuple<I,I,I,I>,std::pair<I,I>> words;
    std::map<I,I> available;
    I done=floor;
    for(I pos=from;pos<I(jobs.size());++pos) {
      const I index=order?(*order)[pos]:pos;
      auto &j=jobs[index];
      if(!from && tryEpochs && reserved.count(index)) {
        j.placed=reserved.at(index);continue;
      }
      j.busy.clear();
      I start=std::max(floor+(j.id==first?0:guard),available[j.unit]);
      if(!from && !(tryEpochs && terminalOccupied) && canAdvance(j))start=std::max(std::max(priorStop,vectorEnd)+guard,available[j.unit]);
      else if(j.unit<4)start=std::max(start,macReady);
      auto occupy=[&](Port p,I t,I end,I gap) {
        j.busy.push_back({p,t-j.at,end-j.at,gap});
      };
      for(I id:j.ids)for(auto &in:planner.nodes[id].inputs)
        for(auto src:in.refs.producers())if(src.first>=first) {
          if(!owner.count(src.first))return I(-1);
          auto &prev=jobs[owner.at(src.first)];
          if(&prev==&j)continue;
          if(owner.at(src.first)>=index)return I(-1);
          start=std::max(start,prev.placed+prev.end-prev.at);
        }
      I commands=0;
      std::vector<std::tuple<std::tuple<I,I,I,I>,bool,I>> touches;
      for(auto op:j.ops) {
        if(llvm::isa<TimelineOp>(op))continue;
        I t=integer(op,"cycle");
        if(t<j.at || t>=j.end)return I(-1);
        if(!llvm::isa<MemTransferOp>(op)) {
          if(!(j.unit<4?llvm::isa<NativeW8TileOp>(op):j.unit==4?
               llvm::isa<SxmOp>(op):llvm::isa<NativeVxmFramesOp>(op)))return I(-1);
          if(j.unit==5)j.end=std::max(j.end,t+integer(op,"frame_interval"));
          ++commands;continue;
        }
        auto m=llvm::cast<MemTransferOp>(op);
        if((m->hasAttr("delay3") && (j.unit>=4 || m.getOpcode()!="read")) || integer(op,"wave_count")!=1 ||
           integer(op,"group_count")!=1 || m.getRepeatInterval()!=1)return I(-1);
        const I count=integer(op,"repeat_count"),h=m.getHemisphere(),sr=m.getPackedStream();
        const I until=t+count;
        const bool bridge=j.unit==4 && m.getOpcode()!="read";
        if(bridge && sr!=4 && sr!=5 && sr!=36 && sr!=37)return I(-1);
        I route=sr;
        if(j.unit==4) {
          if(!bridge && sr!=16 && sr!=17)return I(-1);
          const auto ports=captureRoute(j,from!=0);
          route+=bridge?ports.output-4:ports.input-16;
        }
        if(count<=0 || count>word || until>j.end)return I(-1);
        occupy({h,integer(op,"slice"),integer(op,"bank")},t,until,m->hasAttr("delay3")?3*sl+physicalIcuRefill():physicalIcuRefill());
        // A delay3 reader injects two cycles later per SL than an
        // ordinary VXM return. At a forward MEM sink the last reader
        // can still be in flight by the difference in column positions.
        // Bound every possible upstream injection by the first group.
        I srGuard=guard;
        if(m.getOpcode()!="read" && sr<32 && j.unit==5 &&
           (sr==ftlpu::rtl::Config::raw_weight_lo || sr==ftlpu::rtl::Config::raw_weight_hi)) {
          using Timing=fc::target::NativeProjectionTiming;
          const I distance=Timing::hop(0)-Timing::hop(integer(op,"slice"));
          srGuard=std::max(srGuard,2*(sl-1)+distance);
        }
        occupy({2+h,route,0},t,until,srGuard);
        if(m.getOpcode()!="read" && sr<32 && (j.unit==4 || j.unit<4))
          occupy({3-h,route+32,0},t,until,guard);
        const bool write=m.getOpcode()!="read";
        for(I r=0;r<count;++r) {
          auto key=std::make_tuple(h,integer(op,"slice"),integer(op,"bank"),
              integer(op,"address")+r*integer(op,"address_stride"));
          auto it=words.find(key);
          if(it!=words.end())start=std::max(start,(write?it->second.second:it->second.first)-(t-j.at));
          touches.emplace_back(key,write,until-j.at+guard);
        }
      }
      if(commands!=1)return I(-1);
      if(j.unit==4) {
        for(auto op:j.ops)if(llvm::isa<SxmOp>(op)) {
          auto dst=op->getAttrOfType<mlir::ArrayAttr>("destination_streams");
          if(!dst || dst.size()!=2 ||
             llvm::cast<mlir::IntegerAttr>(dst[0]).getInt()!=36 ||
             llvm::cast<mlir::IntegerAttr>(dst[1]).getInt()!=37)return I(-1);
          occupy({5,integer(op,"hemisphere"),0},integer(op,"cycle"),integer(op,"cycle")+word,guard);
        }
      }
      // A direct BF16 train owns one physical unit through return.
      // Its shared load bus and the return are reserved above as well.
      if(vectorHoles && j.unit==5)
        occupy({7,0,0},j.at,j.end,physicalIcuRefill());
      if(holes && j.unit<4)occupy({6,j.unit,0},j.at,j.end,0);
      for(;;) {
        I trial=start;
        for(auto &x:j.busy)for(auto &y:calendar[x.key]) {
          const I gap=std::max(x.guard,y.guard);
          if(trial+x.lo<y.hi+gap && trial+x.hi+gap>y.lo)
            trial=std::max(trial,y.hi+gap-x.lo);
        }
        if(start==trial)break;
        start=trial;
      }
      j.placed=start;
      const I end=start+j.end-j.at;
      for(auto x:j.busy) {
        x.lo+=start;x.hi+=start;
        calendar[x.key].push_back(x);
      }
      for(auto &[key,write,until]:touches) {
        auto &p=words[key];if(write)p.first=std::max(p.first,start+until);
        p.second=std::max(p.second,start+until);
      }
      if(!holes || (j.unit==5 && !vectorHoles))available[j.unit]=j.unit==4 ? start+word+guard :
                        end+(j.unit==5?physicalIcuRefill():0);
      done=std::max(done,end);
    }
    return done;
  };
  std::vector<std::map<I,I>> reservations(1);
  V receivePenalty{0};
  I receiveEpochs=0;
  std::vector<std::map<I,CaptureRoute>> windowRoutes(1);
  std::vector<std::set<I>> alternateWeights(1);
  std::vector<std::pair<I,V>> groupOrders;
  auto times=[&]() {
    V t;
    for(const auto &j:jobs)t.push_back(j.placed);
    return t;
  };
  I selectedEpoch=0;
  I done=pack(0,left,left,fillPrefix?prefix:Calendar{});
  if(done<=left)return;
  std::vector<std::vector<Span>> baseProfile;
  for(const auto &job:jobs)baseProfile.push_back(job.busy);
  std::vector<std::map<I,I>> lags(jobs.size());
  groupOrders.emplace_back(0,times());
  // Late input panels can block an early reduction for an entire FIFO
  // sweep. Try demand order and bounded lookahead on the *same* allocated
  // graph. Order every candidate by its physical hazards as well:
  // a logically unrelated zero row or staging word can still alias.
  const I sweep=owner.at(root);
  std::vector<std::set<I>> deps(jobs.size());
  // All orderings share a single stable traversal. Dependencies (including
  // physical aliases) always precede consumers regardless of demand rank.
  auto orderBy=[&](const auto &edges,const V &key) {
    V rank,order,seen(key.size());
    for(I i=0;i<I(key.size());++i)rank.push_back(i);
    std::stable_sort(rank.begin(),rank.end(),[&](I a,I b){return key[a]<key[b];});
    auto append=[&](auto &&self,I i)->void {
      if(seen[i])return;
      seen[i]=1;
      for(I p:edges[i])self(self,p);
      order.push_back(i);
    };
    for(I i:rank)append(append,i);
    return order;
  };
  // Direct operations load one BF16 word and then consume exactly one
  // WS buffer. Two consecutive load distances cover an entire lifetime.
  // With fixed latency the same Compute reservation also protects Backend.
  std::map<I,Op> direct;
  const bool rolling=[&]() {
    if(!fillPrefix || s.target.throughput().mxm_weight_buffers!=2 ||
       word!=s.target.throughput().mxm_rows)return false;
    for(I i=0;i<I(jobs.size());++i)if(jobs[i].unit<4) {
      for(Op op:jobs[i].ops)if(llvm::isa<NativeW8TileOp>(op)) {
        auto fmt=op->getAttrOfType<mlir::StringAttr>("weight_format");
        auto backend=op->getAttrOfType<mlir::StringAttr>("backend");
        auto buf=op->getAttrOfType<mlir::BoolAttr>("buffer");
        const I k=integer(op,"compute_offset"),n=integer(op,"tokens");
        if(!fmt || fmt.getValue()!="raw_bf16" || !backend || backend.getValue()!="direct_out" ||
           !buf || buf.getValue() || integer(op,"load_offset") ||
           integer(op,"unit_id")!=jobs[i].unit || n<=0 || n>word ||
           k<word || k>word+guard || !direct.emplace(i,op).second)return false;
      }
      if(!direct.count(i))return false;
    }
    return true;
  }();
  if(sweep<I(jobs.size())) {
    struct History { I write=-1,writeEnd=0; std::map<I,I> readers; };
    std::map<std::tuple<I,I,I,I>,History> history;
    for(I i=0;i<I(jobs.size());++i) {
      auto edge=[&](I p,I lag) {
        if(p<0 || p>=i)return;
        deps[i].insert(p);
        auto [it,inserted]=lags[i].emplace(p,lag);
        if(!inserted)it->second=std::max(it->second,lag);
      };
      for(I id:jobs[i].ids)for(auto &v:planner.nodes[id].inputs)
        for(auto key:v.refs.producers())if(key.first>=first) {
          I pred=owner.at(key.first);
          edge(pred,jobs[pred].end-jobs[pred].at);
        }
      for(auto op:jobs[i].ops)if(auto m=llvm::dyn_cast<MemTransferOp>(op))
        for(I r=0;r<integer(op,"repeat_count");++r) {
          auto &h=history[{m.getHemisphere(),integer(op,"slice"),integer(op,"bank"),
              integer(op,"address")+r*integer(op,"address_stride")}];
          const I at=integer(op,"cycle")-jobs[i].at;
          const I end=at+integer(op,"repeat_count")+guard;
          edge(h.write,h.writeEnd-at);
          if(m.getOpcode()=="read") {
            h.readers[i]=std::max(h.readers[i],end);
          } else {
            for(auto [p,until]:h.readers)edge(p,until-at);
            h.readers.clear();h.writeEnd=h.write==i?std::max(h.writeEnd,end):end;h.write=i;
          }
        }
    }
    const I size=jobs.size();
    V best=times(),demand(sweep,size),panelRank(sweep);
    for(I i=sweep;i<size;++i)for(I p:deps[i])
      if(p<sweep)demand[p]=std::min(demand[p],i);
    const auto panels=orderBy(deps,demand);
    for(I i=0;i<sweep;++i)panelRank[panels[i]]=i;
    // A physical drain ends each search domain. Never use a nominal
    // cycle count to decide whether an operand can move.
    for(I headroom=0;headroom<=sweep;headroom=headroom?headroom*2:1) {
      V order;
      I cursor=0,required=0;
      for(I i=sweep;i<I(jobs.size());++i) {
        for(I p:deps[i])if(p<sweep)required=std::max(required,panelRank[p]+1);
        while(cursor<sweep && cursor<required+headroom)order.push_back(panels[cursor++]);
        order.push_back(i);
      }
      while(cursor<sweep)order.push_back(panels[cursor++]);
      I finish=pack(0,left,left,fillPrefix?prefix:Calendar{},&order);
      if(finish<=left)continue;
      groupOrders.emplace_back(0,times());
      if(finish<done){done=finish;best=groupOrders.back().second;}
    }
    // Some ranking policies preserve vector issue order. This is a hint,
    // never a physical edge that would prevent an independent early head.
    auto serial=deps;
    V height(size),release(size);
    I vector=-1;
    for(I i=0;i<size;++i) {
      if(jobs[i].unit==5) {
        if(vector>=0)serial[i].insert(vector);
        vector=i;
      }
      for(I pred:serial[i])
        release[i]=std::max(release[i],release[pred]+jobs[pred].end-jobs[pred].at);
    }
    for(I i=size-1;i>=0;--i) {
      height[i]+=jobs[i].end-jobs[i].at;
      for(I pred:serial[i])height[pred]=std::max(height[pred],height[i]);
    }
    #include "HeadEpochPlacement.inc"
    auto activate=[&](I plan) {
      reserved=reservations[plan];
      tryEpochs=!reserved.empty();
      terminalOccupied=llvm::any_of(reserved,[&](const auto &r){return r.second>=priorStop;});
    };
    // Find the first vector consumer of every train, including indirect
    // dependencies through a score matrix or a physical queue alias.
    V deadline(size,size);
    for(I i=size-1;i>=0;--i) {
      if(jobs[i].unit==5)deadline[i]=i;
      for(I pred:serial[i])deadline[pred]=std::min(deadline[pred],deadline[i]);
    }
    // Compare complete legal placements. A suffix search may reuse a
    // prefix only with the very same early reservations and stream routes.
    std::set<std::tuple<I,bool,V>> tried;
    auto evaluate=[&](I plan,const V &priority,bool compete) {
      auto order=orderBy(vectorHoles?deps:serial,priority);
      for(I i=I(priority.size());i<size;++i)order.push_back(i);
      if(!tried.emplace(plan,vectorHoles,order).second)return;
      I finish=pack(0,left,left,fillPrefix?prefix:Calendar{},&order,true);
      if(finish<=left)return;
      groupOrders.emplace_back(plan,times());
      if(compete && finish+receivePenalty[plan]<done+receivePenalty[selectedEpoch]) {
        done=finish;best=groupOrders.back().second;selectedEpoch=plan;
      }
    };
    for(I plan=0;plan<I(reservations.size());++plan) {
      activate(plan);
      const I variants=tryEpochs?11:7;
      const I holes=tryEpochs || reservations.size()==1 ? 5:0;
      for(I trial=0;trial<variants+holes;++trial) {
        vectorHoles=trial>=variants;
        const I variant=vectorHoles?trial-variants:trial;
        auto key=[&](I i) {
          if(variant==0)return -height[i];
          if(variant==1)return release[i];
          if(variant==2)return release[i]-height[i];
          if(variant==3)return best[i];
          // Try prioritizing the next softmax and its direct dependencies.
          // The ready-list traversal pulls in aliased predecessors as well.
          if(variant==4)return jobs[i].unit==5?i:size+i;
          if(variant==5)return jobs[i].unit<4?i:size+i;
          if(variant==6)return jobs[i].unit==4?release[i]+word:release[i];
          // Start independent captures at bounded distances ahead of the
          // consumer. Use the best physical placement as the demand time.
          const I demand=deadline[i]<size ? best[deadline[i]] : done;
          const I lead=word*(I(1)<<(variant-7));
          return jobs[i].unit==4?demand-lead:demand;
        };
        V priority;
        for(I i=0;i<size;++i)priority.push_back(key(i));
        evaluate(plan,priority,true);
      }
    }
    activate(selectedEpoch);
    vectorHoles=true;
    // Optimize the retirement of the final score wave independently.
    // A whole-interval priority order may reserve a late context drain
    // before the previous wave has even acquired its activation port.
    // All dependency edges point forward, so a contiguous prefix can
    // be repacked without the suffix, which overlapFirstK rebuilds.
    I lastScore=-1;
    for(I i=sweep;i<size;++i)if(jobs[i].unit<4 &&
       planner.nodes[jobs[i].id].outputs.front().dtype=="f32")lastScore=i;
    if(lastScore>=sweep && lastScore+1<size && jobs[lastScore+1].unit==5) {
      // A probability capture and a value drain consume the same
      // context deadline, whereas score loads unblock the vector chain.
      // Compare complete placements with distinct upstream demand for
      // those paths, using the same hazard graph and port calendar.
      V context(size,size);
      for(I i=lastScore;i>=0;--i) {
        if(jobs[i].unit<4 && planner.nodes[jobs[i].id].outputs.front().dtype=="bf16")
          context[i]=i;
        for(I pred:deps[i])context[pred]=std::min(context[pred],context[i]);
      }
      for(I mode=0;mode<(tryEpochs?15:7);++mode) {
        auto priority=[&](I i) {
          if(mode==0)return best[i];
          if(mode==1)return deadline[i]<size?best[deadline[i]]:best[i]-word;
          if(mode==2)return jobs[i].unit<4?best[i]-2*word:best[i];
          if(mode==3)return jobs[i].unit==4?best[i]-word:best[i];
          if(mode>=7) {
            const I lookahead=word*(I(1)<<((mode-7)%4));
            if(jobs[i].unit==5)return best[i];
            if(deadline[i]<size && (context[i]==size || deadline[i]<context[i]))
              return best[deadline[i]]-lookahead-(jobs[i].end-jobs[i].at);
            if(context[i]<size) {
              const I lead=mode<11?word:2*word;
              return best[context[i]]-lead-(jobs[i].unit==4?word:I(0));
            }
            return best[i];
          }
          // Include upstream capture latency in the context priority.
          // Demand can be one or several panel times ahead of Compute.
          const I early=word*(I(1)<<(mode-4));
          return jobs[i].unit<4 && planner.nodes[jobs[i].id].outputs.front().dtype=="bf16"?
                 best[i]-early:best[i];
        };
        V keys;
        for(I i=0;i<=lastScore;++i)keys.push_back(priority(i));
        evaluate(selectedEpoch,keys,false);
      }
    }
    #include "HeadTrainFrontier.inc"
    vectorHoles=false;
    tryEpochs=false;
    for(I i=0;i<I(jobs.size());++i)jobs[i].placed=best[i];
  }
  // Score each cut with a whole prefix, including its exact reservation
  // set. Nothing in the suffix may own an early train. Once the prefix
  // drains, shifting its rendezvous translates the entire suffix and
  // its page calendar equally. Pinned work still pays earlier page stalls.
  const I jobCount=jobs.size();
  V earliest(jobCount,right),winner(jobCount,-1);
  for(I c=0;c<I(groupOrders.size());++c) {
    const auto &[plan,placement]=groupOrders[c];
    const auto &holds=reservations[plan];
    I retired=left;
    for(I i=0;i<jobCount;++i) {
      if(i>0 && (holds.empty() || holds.rbegin()->first<i) &&
         (winner[i]<0 || retired+receivePenalty[plan] <
             earliest[i]+receivePenalty[groupOrders[winner[i]].first]) && retired<right) {
        earliest[i]=retired;winner[i]=c;
      }
      retired=std::max(retired,placement[i]+jobs[i].end-jobs[i].at);
    }
  }
  // A first-K Store chain can run concurrently with independent softmax
  // trains. DirectOut does not touch accumulator SRAM. Require a complete
  // reload on the continuation, so no WS buffer survives across DirectOut.
  I cut=jobs.size(),pageAt=0,pageEnd=0;
  V choice;
  I pageEpoch=selectedEpoch;
  bool captureOnly=false;
  auto overlapFirstK=[&]() {
    if(last+2>=I(planner.nodes.size()) || stop<=right || next<=stop ||
       next>=s.cursor || planner.nodes[last+1].deviceTaskDrain)return;
    const auto backend=[](Op op){return op->getAttrOfType<mlir::StringAttr>("backend").getValue();};
    std::map<I,I> stores;
    std::set<I> resumes;
    std::map<I,I> firstAcc;
    Calendar epoch;
    Calendar fifoEpoch;
    std::set<std::tuple<I,I,I,I>> pageReads;
    I nextEnd=s.cursor;
    for(auto &op:s.function.front())if(auto tl=llvm::dyn_cast<TimelineOp>(op))
      if(integer(&op,"start")>next && tl.getName().starts_with("c2c.window.binding:"))
        nextEnd=std::min(nextEnd,integer(&op,"start"));
    for(auto &op:s.function.front()) {
      if(auto tl=llvm::dyn_cast<TimelineOp>(op)) {
        I t=integer(&op,"start");
        if(t>=stop && t<next && (!tl.getName().ends_with(".linear_projection") ||
           integer(&op,"end")>next))return;
      }
      if(!op.hasAttr("cycle"))continue;
      const I at=integer(&op,"cycle");
      if(at<stop || at>=nextEnd)continue;
      if(llvm::isa<NativeW8TileOp>(op)) {
        const I unit=integer(&op,"unit_id");
        if(integer(&op,"load_offset")<0 || integer(&op,"compute_offset")<=0)return;
        auto mode=backend(&op);
        if(at>=next) {
          if(resumes.insert(unit).second) {
            auto it=firstAcc.find(unit);
            if(it==firstAcc.end())return;
            // Grouped output bands can start a fresh, independent ACC
            // context on the following page. Never reuse a live row.
            I base=integer(&op,"accumulator_row");
            if(mode=="store") {
              if(std::abs(base-it->second)<word)return;
            } else if((mode!="acc_store" && mode!="acc_out") || base!=it->second)return;
          }
        } else {
          if(mode!=(stores[unit]++?"acc_store":"store"))return;
          const I base=integer(&op,"accumulator_row");
          if(firstAcc.emplace(unit,base).first->second!=base)return;
          // No streaming returns in an accumulation-only page.
          if(integer(&op,"activation_stream")<24 ||
             integer(&op,"weight_stream")<24)return;
        }
      } else if(at<next) {
        auto m=llvm::dyn_cast<MemTransferOp>(op);
        if(!m || m.getOpcode()!="read" || integer(&op,"wave_count")!=1 ||
           integer(&op,"group_count")!=1)return;
        const I sr=m.getPackedStream();
        if(sr<24 || sr>=32)return;
        const I count=integer(&op,"repeat_count"),h=m.getHemisphere();
        const I slice=integer(&op,"slice"),bank=integer(&op,"bank");
        const I lag=m->hasAttr("delay3")?3*(sl-1):0;
        const I end=at+(count-1)*m.getRepeatInterval()+1;
        if(end>next)return;
        Port key{h,slice,bank};
        const Span block{key,at-stop-lag,end-stop+lag,guard};
        epoch[key].push_back(block);
        // Capture-only pages historically reserve both banks of the
        // activation slice. Keep the stronger constraint on that path.
        fifoEpoch[{h,slice,bank}].push_back(block);
        fifoEpoch[{h,slice,bank^1}].push_back(block);
        for(I r=0;r<count;++r)
          pageReads.emplace(h,slice,bank,integer(&op,"address")+r*integer(&op,"address_stride"));
      }
    }
    if(stores.empty() || stores.size()!=resumes.size())return;
    for(auto [unit,count]:stores)if(!resumes.count(unit))return;
    // Admission is by actual readers, not by a head number or percentage
    // of K. Never move a page ahead of a late write to any of its words.
    I ready=first-1;
    for(const auto &v:planner.nodes[last+1].inputs)
      for(auto key:v.refs.producers())ready=std::max(ready,key.first);
    const V original=times();
    I best=done+guard+next-right;
    bool onlyFifo=true;
    for(I i=I(jobs.size())-1;i>=0;--i) {
      auto &j=jobs[i];
      if(llvm::any_of(j.ids,[&](I id){return id<=ready;}))break;
      for(auto op:j.ops) {
        if(llvm::isa<NativeW8TileOp>(op) && backend(op)!="direct_out")return;
        if(auto m=llvm::dyn_cast<MemTransferOp>(op)) {
          if(m.getOpcode()=="read") {
            if(j.unit==4 && m.getPackedStream()!=16 && m.getPackedStream()!=17)return;
            continue;
          }
          for(I r=0;r<integer(op,"repeat_count");++r)
            if(pageReads.count({m.getHemisphere(),integer(op,"slice"),integer(op,"bank"),
                integer(op,"address")+r*integer(op,"address_stride")}))return;
        }
      }
      // The same epoch, memory hazards and routing constraints apply
      // whether the remaining work is a capture or a whole vector train.
      onlyFifo &= j.unit==4;
      if((!onlyFifo && j.unit!=5) || winner[i]<0)continue;
      const I begin=earliest[i]+guard+stop-right;
      const auto &[plan,prefixTimes]=groupOrders[winner[i]];
      if(begin>=done || begin+next-stop+receivePenalty[plan]>=best+receivePenalty[pageEpoch])continue;
      for(I k=0;k<i;++k)jobs[k].placed=prefixTimes[k];
      auto placeTail=[&](bool holes,const V *order) {
        auto busy=onlyFifo?fifoEpoch:epoch;
        for(auto &[key,spans]:busy)for(auto &s:spans){s.lo+=begin;s.hi+=begin;}
        const I retired=begin+next-stop;
        const I finish=pack(i,begin+guard,retired+guard,std::move(busy),order,holes);
        if(finish<=0)return;
        const I retire=std::max(finish+guard,retired);
        if(retire+receivePenalty[plan]<best+receivePenalty[pageEpoch] && retire<next) {
          best=retire;cut=i;pageAt=begin;pageEnd=retire;
          choice=times();pageEpoch=plan;captureOnly=onlyFifo;
        }
      };
      placeTail(false,nullptr);
      placeTail(true,nullptr);
      if(!onlyFifo) {
        // Move independent reductions ahead of waiting matrices. Never
        // change the inputs of the saved prefix or its reservations.
        V priority(jobCount);
        for(I j=i;j<jobCount;++j)priority[j]=1+(jobs[j].unit<4);
        const auto demand=orderBy(deps,priority);
        placeTail(true,&demand);
      }
      for(I k=0;k<jobCount;++k)jobs[k].placed=original[k];
    }
  };
  overlapFirstK();
  // Consecutive direct products can share the delay-3 raw load path.
  // Certify both source streams at the common load sink. A partial
  // proof leaves the original port and buffer margins on every job.
  std::map<I,I> panelSide;
  if(rolling)for(auto [i,tile]:direct) {
    using WS=fc::target::NativeProjectionTiming;
    using Config=ftlpu::rtl::Config;
    const auto &job=jobs[i];
    if(integer(tile,"load_offset"))continue;
    I side=-1,cursor[2]={};
    bool ok=true;
    for(auto op:job.ops)if(auto m=llvm::dyn_cast<MemTransferOp>(op)) {
      const I sr=m.getPackedStream();
      if(sr!=Config::raw_weight_lo && sr!=Config::raw_weight_hi)continue;
      if(side<0)side=m.getHemisphere();
      const I byte=sr==Config::raw_weight_hi;
      if(m.getOpcode()!="read" || !op->hasAttr("delay3") ||
         I(m.getHemisphere())!=side || m.getRepeatInterval()!=1 ||
         integer(op,"cycle")+WS::hop(integer(op,"slice"))!=integer(tile,"cycle")+cursor[byte]) {
        ok=false;
        break;
      }
      cursor[byte]+=m.getRepeatCount();
    }
    if(ok && cursor[0]==word && cursor[1]==word)panelSide[i]=side;
  }
  #include "OutputStripePipeline.inc"
  #include "CompactHeadPrefix.inc"
  done+=guard;
  const I saved=pageEnd ? next-pageEnd : right-done;
  if(saved<=0)return;
  reserved=reservations[pageEpoch];
  // Color the final chosen prefix, not a speculative order. The output
  // projection has its own preload proof and takes no buffer from here.
  if(rolling) {
    std::map<I,std::map<I,I>> issue;
    for(auto [i,op]:direct) {
      const auto &j=jobs[i];
      if(reserved.count(i) || (pageEnd && !bufferedOutputJobs.count(i) &&
          (outputJobs.empty()?i>=cut:outputJobs.count(i))))continue;
      const I t=(pageEnd?choice[i]:j.placed)+integer(op,"cycle")-j.at;
      if(!issue[j.unit].emplace(t,i).second)return;
    }
    for(const auto &[unit,loads]:issue) {
      I lastLoad=-word,lastEnd=0,until[2]={0,0};
      for(auto [t,i]:loads) {
        Op op=direct.at(i);
        const I start=t+integer(op,"compute_offset");
        const I finish=start+integer(op,"tokens");
        if(t<lastLoad+word || start<lastEnd)return;
        const I buffer=until[0]>t;
        if(until[buffer]>t)return;
        if(buffer)alternateWeights[pageEpoch].insert(i);
        until[buffer]=finish;lastEnd=finish;lastLoad=t;
      }
    }
  }
  rerouted.clear();
  commitColumnPairs();
  const I pageShift=pageEnd ? stop-pageAt : saved;
  auto advance=[&](I t) {
    if(outputAdvance.empty())return t<next?pageShift:saved;
    auto it=outputAdvance.upper_bound(t);
    return it==outputAdvance.begin()?I(0):std::prev(it)->second;
  };
  if(pageEnd)for(I i=0;i<I(jobs.size());++i)jobs[i].placed=choice[i];
  auto move=[&](Op op,I delta) {
    if(op->hasAttr("cycle"))s.set(op,"cycle",integer(op,"cycle")+delta);
    else for(auto key:{"start","end"})s.set(op,key,integer(op,key)+delta);
  };
  for(auto &op:s.function.front())
    if((op.hasAttr("cycle") && integer(&op,"cycle")>=right) ||
       (llvm::isa<TimelineOp>(op) && integer(&op,"start")>=right)) {
      I at=integer(&op,op.hasAttr("cycle")?"cycle":"start");
      move(&op,-advance(at));
    }
  for(auto op:drains)op->erase();
  for(auto &j:jobs) {
    for(auto op:j.ops) {
      move(op,j.placed-j.at);
      const auto id=owner.at(j.id);
      if(llvm::isa<NativeW8TileOp>(op) && alternateWeights.at(pageEpoch).count(id))
        op->setAttr("buffer",s.b.getBoolAttr(true));
      if(j.unit!=4)continue;
      const auto ports=reserved.count(id)?windowRoutes.at(pageEpoch).at(id):
                                            captureRoute(j,pageEnd && (outputJobs.empty()?id>=cut:outputJobs.count(id)!=0));
      if(auto m=llvm::dyn_cast<MemTransferOp>(op)) {
        const I shift=m.getOpcode()=="read"?ports.input-16:ports.output-4;
        s.set(op,"packed_stream",m.getPackedStream()+shift);
      } else if(llvm::isa<SxmOp>(op)) {
        op->setAttr("source_streams",s.b.getI64ArrayAttr({ports.input,ports.input+1}));
        op->setAttr("destination_streams",s.b.getI64ArrayAttr({32+ports.output,33+ports.output}));
      }
    }
    for(auto id:j.ids)for(auto key:{"nominal_start","nominal_end","start","end"})
      if(auto t=report[id]->getInteger(key))(*report[id])[key]=*t+j.placed-j.at;
  }
  for(auto &[id,r]:report)if(id>last)
    for(auto key:{"nominal_start","nominal_end","start","end"})
      if(auto t=r->getInteger(key))(*r)[key]=*t-advance(*t);
  for(auto ar:{&physicalPlacements,&s.transportDomains})
    for(auto &r:*ar)if(auto obj=r.getAsObject())
      for(auto key:{"start","end","serial_start"})
        if(auto t=obj->getInteger(key);t && *t>=right)(*obj)[key]=*t-advance(*t);
  for(auto [i,start]:reserved) {
    const auto &j=jobs[i];
    physicalPlacements.push_back(J{{"node",j.id},{"role","head_in_projection_epoch"},
        {"start",start},{"end",start+j.end-j.at},{"resource",j.unit}});
  }
  if(!outputAdvance.empty()){
    I node=last;
    for(auto it=outputAdvance.begin();std::next(it)!=outputAdvance.end();++it)
      physicalPlacements.push_back(J{{"node",++node},{"role","output_accumulation_epoch"},
          {"first_node",jobs[cut].id},{"start",it->first+stop-right-it->second},
          {"end",std::next(it)->first-std::next(it)->second}});
  } else if(pageEnd)physicalPlacements.push_back(J{{"node",last+1},
      {"role",captureOnly?"capture_during_first_k":"first_k_during_attention"},
      {"first_node",jobs[cut].id},{"start",pageAt},{"end",pageAt+next-stop},{"tail_end",pageEnd}});
  if(receiveEpochs && receivePenalty.size()>1)
    physicalPlacements.push_back(J{{"node",first},{"role","page_prefix_choice"},
        {"start",0},{"end",priorStop},{"epochs",receiveEpochs},
        {"candidates",I(receivePenalty.size()-1)},{"admitted",I(reservations[pageEpoch].size())},
        {"selected_penalty",receivePenalty[pageEpoch]},
        {"maximum_penalty",*std::max_element(receivePenalty.begin(),receivePenalty.end())}});
  physicalPlacements.push_back(J{{"node",first},{"role","resident_head_pipeline"},
      {"start",left},{"end",!outputAdvance.empty()?outputAdvance.rbegin()->first-outputAdvance.rbegin()->second:(pageEnd?pageEnd:done)},{"saved",saved},{"first_product",root}});
  s.cursor-=saved;
#endif
}
