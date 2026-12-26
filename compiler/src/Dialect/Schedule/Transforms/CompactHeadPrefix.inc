// Once the output cut is known, compact its resident prefix. Keep the
// port order for the initial solution, then search legal orderings.
// Only unpinned trains are variable. All later epochs translate together.
auto compactHeadPrefix=[&]() {
  if(!rolling || outputAdvance.empty() || outputAdvance.begin()->first!=right ||
     choice.size()!=jobs.size() || outputJobs.empty() || !pageEpoch)return;
  const auto &pinned=reservations[pageEpoch];
  const I bound=right-outputAdvance.begin()->second;
  const I lower=left+guard;
  struct Visit {
    I job,lo,hi,margin;
    bool raw,skewed;
    I source,sink;
  };
  struct Edge { I from,to,lag; };
  std::map<Port,std::vector<Visit>> calendar;
  std::vector<Edge> edges;
  V launch(jobCount,lower);
  auto movable=[&](I i){return !pinned.count(i) && !outputJobs.count(i);};
  using Config=ftlpu::rtl::Config;
  using Timing=fc::target::NativeProjectionTiming;
  V bufferGap(4);
  for(auto [i,tile]:direct)if(movable(i)) {
    auto &gap=bufferGap[jobs[i].unit];
    gap=std::max<I>(gap,(integer(tile,"compute_offset")-word+1)/2);
  }
  for(I i=0;i<jobCount;++i) {
    const auto &j=jobs[i];
    if(!movable(i)){launch[i]=choice[i];continue;}
    if(choice[i]<lower || choice[i]+j.end-j.at>bound)return;
    for(auto [p,lag]:lags[i]) {
      if(outputJobs.count(p))return;
      edges.push_back({p,i,lag});
    }
    auto add=[&](Port port,I lo,I hi,I gap,bool raw=false,bool skewed=false,
                 I source=-1,I sink=-1) {
      calendar[port].push_back({i,lo,hi,gap,raw,skewed,source,sink});
    };
    I side=-1;
    if(j.unit<4) {
      auto tile=direct.at(i);
      const I load=integer(tile,"cycle")-j.at;
      const I compute=load+integer(tile,"compute_offset");
      if(!panelSide.count(i))return;
      side=panelSide.at(i);
      // Keep enough distance for A/B/A even for a full-width compute.
      // Buffer coloring is also checked on the final time line.
      add({9,side,0},load,load+word,0);
      add({6,j.unit,0},load,load+word,bufferGap[j.unit]);
      add({6,j.unit,1},compute,compute+integer(tile,"tokens"),0);
    }
    if(j.unit==5)add({7,0,0},0,j.end-j.at,physicalIcuRefill());
    for(auto x:baseProfile[i]) {
      auto [kind,id,bank]=x.key;
      const bool panel=side>=0 && kind==side+2 &&
          (id==Config::raw_weight_lo || id==Config::raw_weight_hi);
      // A grouped raw input is injected at the outer edge of its
      // source. A non-tapping scalar return terminates at the inner
      // edge of its sink. Their paths can be disjoint even on one SR.
      I source=-1,sink=-1;
      bool skewed=false;
      for(auto op:j.ops)if(auto m=llvm::dyn_cast<MemTransferOp>(op)) {
        if(integer(op,"cycle")!=j.at+x.lo || m.getRepeatCount()!=x.hi-x.lo)continue;
        const I slice=integer(op,"slice"),group=Timing::hop(0)-Timing::hop(slice);
        if(kind<2 && m.getHemisphere()==kind && slice==id &&
           integer(op,"bank")==bank && m.getOpcode()=="read" && op->hasAttr("delay3"))
          skewed=true;
        if(kind!=2+I(m.getHemisphere()) || id!=I(m.getPackedStream()))continue;
        if(panel)source=group;
        if(j.unit==5 && m.getOpcode()=="write" && !op->hasAttr("delay3") &&
           m.getRepeatCount()==1 && (id==Config::raw_weight_lo || id==Config::raw_weight_hi))
          sink=group;
      }
      add(x.key,x.lo,x.hi,x.guard,panel,skewed,source,sink);
    }
  }
  auto disjoint=[](const Visit &a,const Visit &b) {
    return a.job==b.job || (a.raw && b.raw) ||
        (a.source>=0 && b.sink>=0 && b.sink<=a.source) ||
        (b.source>=0 && a.sink>=0 && a.sink<=b.source);
  };
  auto margin=[&](const Visit &a,const Visit &b)->I {
    // The same delay3 skew on both reads cancels exactly on every SL.
    // Normal MEM accesses advance one cycle per superlane, delayed
    // reads advance three. Only the producer can eat into the interval.
    // Enforce refill on *every* lane, even at a mode change.
    if(a.skewed || b.skewed)
      return physicalIcuRefill()+(a.skewed && !b.skewed ? 2*(sl-1) : 0);
    // For an injected raw word the first overlapping tap is downstream.
    // A preceding point write has already consumed its stream. In the
    // reverse order allow the entire differential skew and flight.
    if(a.sink>=0 && b.source>=0)return 0;
    if(a.source>=0 && b.sink>=0)
      return std::max<I>(guard,2*(sl-1)+b.sink-a.source);
    return std::max(a.margin,b.margin);
  };
  for(auto &[port,v]:calendar) {
    llvm::sort(v,[&](const Visit &a,const Visit &b) {
      return choice[a.job]+a.lo<choice[b.job]+b.lo;
    });
    for(size_t k=0;k<v.size();++k)for(size_t l=k+1;l<v.size();++l) {
      const auto &a=v[k],&b=v[l];
      if(disjoint(a,b))continue;
      // The original issue clock still governs every mixed transfer.
      edges.push_back({a.job,b.job,a.hi+margin(a,b)-b.lo});
    }
  }
  // Signed lags permit a later load to precede an earlier result. Each
  // relaxation is bounded by the incumbent and keeps the same port order.
  for(I pass=0;;++pass) {
    if(pass>=jobCount)return;
    bool changed=false;
    for(auto [from,to,lag]:edges) {
      const I t=launch[from]+lag;
      if(t<=launch[to])continue;
      if(t>choice[to])return;
      launch[to]=t;changed=true;
    }
    if(!changed)break;
  }
  I finish=lower;
  for(I i=0;i<jobCount;++i)if(!outputJobs.count(i))
    finish=std::max(finish,launch[i]+jobs[i].end-jobs[i].at);
  // A shortest placement in the current port order may still serialize
  // independent heads. Compile each pair of leases to the open range of
  // forbidden relative starts. This keeps disjoint holes in the same port
  // and never approximates a compound transfer by a bounding box.
  V active,span(jobCount);
  for(I i=0;i<jobCount;++i)if(movable(i)) {
    active.push_back(i);
    span[i]=jobs[i].end-jobs[i].at;
  }
  struct Hole { I peer,lo,hi; };
  std::vector<std::vector<Hole>> clashes(jobCount);
  for(auto &[port,v]:calendar)for(auto a:v)for(auto b:v) {
    if(disjoint(a,b))continue;
    clashes[a.job].push_back({b.job,b.lo-a.hi-margin(a,b),b.hi-a.lo+margin(b,a)});
  }
  for(auto &list:clashes) {
    llvm::sort(list,[](auto a,auto b){
      return std::tie(a.peer,a.lo)<std::tie(b.peer,b.lo);
    });
    size_t used=0;
    for(auto x:list) {
      if(used && list[used-1].peer==x.peer && x.lo<list[used-1].hi)
        list[used-1].hi=std::max(list[used-1].hi,x.hi);
      else list[used++]=x;
    }
    list.resize(used);
  }
  std::vector<std::vector<std::pair<I,I>>> prior(jobCount),after(jobCount);
  for(I j:active)for(auto [pred,d]:lags[j]) {
    if(!movable(pred)) {
      if(launch[pred]+d>lower)return;
      continue;
    }
    prior[j].emplace_back(pred,d);after[pred].emplace_back(j,d);
  }
  V order,priority=launch,test=launch,placed(jobCount);
  order.reserve(active.size());
  auto tryOrder=[&](bool reverse,I room=0)->bool {
    const I limit=finish+room;
    order=active;
    std::fill(placed.begin(),placed.end(),I(0));
    std::stable_sort(order.begin(),order.end(),[&](I a,I b) {
      return reverse ? priority[a]+span[a]>priority[b]+span[b] : priority[a]<priority[b];
    });
    I edge=reverse?limit:lower;
    auto place=[&](auto &&self,I j)->bool {
      if(placed[j])return true;
      I t=reverse?limit-span[j]:lower;
      for(auto [other,d]:(reverse?after:prior)[j]) {
        if(!self(self,other))return false;
        t=reverse?std::min(t,test[other]-d):std::max(t,test[other]+d);
      }
      for(;;) {
        if(t<lower || t+span[j]>limit)return false;
        I old=t;
        for(auto x:clashes[j])if(placed[x.peer]) {
          const I delta=t-test[x.peer];
          if(x.lo<delta && delta<x.hi)t=test[x.peer]+(reverse?x.lo:x.hi);
        }
        if(t==old)break;
      }
      placed[j]=1;test[j]=t;
      edge=reverse?std::min(edge,t):std::max(edge,t+span[j]);
      return true;
    };
    for(I j:order)if(!place(place,j))return false;
    const I shift=reverse?edge-lower:0;
    const I end=reverse?limit-shift:edge;
    if(end<finish) {
      finish=end;
      for(I j:active)launch[j]=test[j]-shift;
    }
    return true;
  };
  for(I scale:{4,2,1})for(I j:active)for(I direction:{-1,1}) {
    priority=launch;
    priority[j]+=direction*scale*word;
    tryOrder(true);
    tryOrder(false);
  }
  // Moving an early producer can first lengthen the reverse placement
  // and only shorten the schedule after the dependent jobs are repacked.
  // Keep intermediate orders private, compare complete feasible finishes.
  for(I scale:{1,2,4})for(I j:active)for(I direction:{-1,1}) {
    priority=launch;
    priority[j]+=direction*scale*word;
    for(bool backward:{true,false}) {
      if(!tryOrder(backward,scale*word))break;
      priority=test;
    }
  }
  // Reinsert complete groups, rather than a single late gather. A raw
  // score, its paired exponent and a FIFO may have to cross *together*
  // to avoid just transferring a stall to the next busy resource.
  // The active order is topological after each pass. Never commit the
  // intermediate (temporarily longer) placements.
  if (active.size() >= size_t(2*wideWaveCapacity())) {
    I stagnant=0;
    for (I round=0;round<4 && stagnant<2;++round) {
      const I incumbent=finish;
      for (I kind : {4,5,0}) {
        for (I direction : {-1,1}) {
          for (I j:active) {
            if (std::max<I>(jobs[j].unit,0)!=kind &&
                !(kind==0 && jobs[j].unit<4))continue;
            const I band=word*(round+1);
            priority=launch;
            for (I i:active) {
              if (jobs[i].unit!=jobs[j].unit && (kind!=0 || jobs[i].unit>=4))continue;
              const I distance=direction*(launch[i]-launch[j]);
              if(distance>=0 && distance<band)priority[i]+=direction*2*band;
            }
            for(int pass=0;pass<4;++pass) {
              if(!tryOrder(bool((pass+round)%2),4*band))break;
              priority=test;
            }
          }
        }
      }
      stagnant=finish==incumbent?stagnant+1:0;
    }
  }
  // A port conflict can hide a longer chain of three or more consumers.
  // Enumerate a bounded set of alternative launch orders in local windows,
  // keeping the best feasible launch even when a trial temporarily regresses.
  if(active.size()>=size_t(2*wideWaveCapacity())) {
    uint32_t seq=uint32_t(active.size());
    auto pick=[&](I count)->I {
      seq=seq*1664525u+1013904223u;
      return I((uint64_t(seq)*count)>>32);
    };
    const I attempts=std::min<I>(8000,48*active.size());
    for(I n=0;n<attempts;++n) {
      priority=launch;
      const I band=(1+pick(6))*word;
      const I count=2+pick(7);
      for(I k=0;k<count;++k) {
        I j=active[pick(active.size())];
        priority[j]+=pick(2*band)-band;
      }
      for(I pass=0;pass<4;++pass) {
        if(!tryOrder((n+pass)%2,band*4))break;
        priority=test;
      }
    }
  }
  const I gain=bound-finish-guard;
  if(gain<=0)return;
  for(I i:outputJobs)launch[i]-=gain;
  for(I i=0;i<jobCount;++i)for(auto [p,lag]:lags[i])
    if(launch[i]<launch[p]+lag)return;
  choice=std::move(launch);
  for(auto &[_,advance]:outputAdvance)advance+=gain;
  pageAt-=gain;pageEnd-=gain;
};
compactHeadPrefix();
