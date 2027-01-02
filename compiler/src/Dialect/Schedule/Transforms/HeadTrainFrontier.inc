// Refine the competing schedules at each projection frontier. A candidate
// keeps every instruction, route and unit of a job, including the skew of
// its return. The only degree of freedom here is the origin of the train.
// The calendar is indexed once so a search never has to rebuild address
// histories for every order.
auto improveFrontiers=[&]() {
  if(!fillPrefix)return;
  std::map<Port,I> ports;
  struct Lease { I port,lo,hi,margin; };
  struct Interval { I lo,hi,margin; };
  std::vector<std::vector<Lease>> leases(size);
  for(I i=0;i<size;++i) {
    const auto &j=jobs[i];
    auto add=[&](Port key,I lo,I hi,I margin) {
      auto [it,_]=ports.emplace(key,I(ports.size()));
      leases[i].push_back({it->second,lo,hi,margin});
    };
    for(auto x:baseProfile[i])add(x.key,x.lo,x.hi,x.guard);
    if(j.unit<4) {
      if(rolling) {
        auto m=direct.at(i);
        const I load=integer(m,"cycle")-j.at;
        const I mac=load+integer(m,"compute_offset");
        add({6,j.unit,0},load,load+word,guard);
        add({6,j.unit,1},mac,mac+integer(m,"tokens"),guard);
      } else add({6,j.unit,0},0,j.end-j.at,0);
    }
    if(j.unit==5)add({7,0,0},0,j.end-j.at,physicalIcuRefill());
  }
  std::vector<std::vector<Interval>> tables(ports.size());
  std::vector<std::vector<std::pair<I,I>>> preds(size),successors(size);
  V duration(size);
  for(I i=0;i<size;++i) {
    duration[i]=jobs[i].end-jobs[i].at;
    for(auto [pred,lag]:lags[i]) { preds[i].emplace_back(pred,lag);successors[pred].emplace_back(i,lag); }
  }
  // An independent train can be selected in either direction. Working
  // backwards from a drain often leaves earlier load and transpose slots
  // free for scores which gate the next softmax.
  auto schedule=[&](I n,const V &order,const V &fixed,bool backward) {
    for(auto &x:tables)x.clear();
    V place=fixed;
    I span=0;
    for(I k=0;k<n;++k) {
      const I i=order[backward?n-1-k:k];
      if(fixed[i])continue;
      I t=0;
      if(!backward) {
        for(auto [p,d]:preds[i])if(!fixed[p])t=std::max(t,place[p]+d);
      } else {
        for(auto [p,d]:successors[i])if(p<n && !fixed[p])
          t=std::max(t,place[p]+duration[p]+d-duration[i]);
      }
      auto relative=[&](Lease x){
        if(backward){x.lo=duration[i]-x.lo;x.hi=duration[i]-x.hi;std::swap(x.lo,x.hi);}
        return x;
      };
      for(;;) {
        I trial=t;
        for(auto q:leases[i]) {
          const auto x=relative(q);
          for(auto it=tables[x.port].rbegin();it!=tables[x.port].rend();++it) {
            const I margin=std::max(x.margin,it->margin);
            if(trial+x.lo<it->hi+margin && trial+x.hi+margin>it->lo)
              trial=it->hi+margin-x.lo;
          }
        }
        if(t==trial)break;
        t=trial;
      }
      for(auto q:leases[i]) {
        const auto x=relative(q);
        tables[x.port].push_back({t+x.lo,t+x.hi,x.margin});
      }
      place[i]=t;
      span=std::max(span,t+duration[i]);
    }
    for(I i=0;i<n;++i)if(!fixed[i])
      place[i]=left+guard+(backward?span-place[i]-duration[i]:place[i]);
    return std::pair{left+guard+span,std::move(place)};
  };
  // Try a short look-ahead in component ticks, independent of the
  // number of heads. Reprioritise load, capture and context trains by
  // their measured distance from a consumer. Each prefix includes all
  // dependencies and ends before the next independent score wave.
  V cuts{size};
  for(I j=sweep+1;j<size;++j)
    if(jobs[j-1].unit==4 && 2*(j-sweep)>=size-sweep &&
       ((jobs[j].unit<4 && planner.nodes[jobs[j].id].outputs.front().dtype=="f32") ||
        (jobs[j].unit==5 && (planner.nodes[jobs[j-1].id].inputs.size()>1 || jobs[j-2].unit<5))))
      cuts.push_back(j);
  // The closing scores can be a contiguous wave without intervening
  // captures. Give those matrix loads a dedicated frontier too. Otherwise
  // the final context train competes with them before the first O page.
  for(I j=sweep+1;j<size;++j)
    if(jobs[j].unit==5 && jobs[j-1].unit<4 &&
       planner.nodes[jobs[j-1].id].outputs.front().dtype=="f32" &&
       j>sweep+wideWaveCapacity() && jobs[j-1-wideWaveCapacity()].unit<4) {
      cuts.push_back(j);
      // A probability group can move with the last scores. Let the page
      // solver compare cuts before and after its physical return FIFOs.
      I k=j;
      while(k<size && jobs[k].unit==5)++k;
      if(k<size && jobs[k].unit==4) {
        cuts.push_back(k);
        while(k<size && jobs[k].unit==4)++k;
        if(k<size)cuts.push_back(k);
      }
    }
  llvm::sort(cuts);
  cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
  for(I plan=1;plan<I(reservations.size());++plan) {
    const auto &pinned=reservations[plan];
    V fixed(size);
    for(auto [i,t]:pinned)fixed[i]=t;
    for(I n:cuts) {
      // Independently issued captures may have late logical IDs. Their
      // placement stays fixed even for a shorter attention frontier.
      I limit=right;
      V ref;
      for(const auto &[p,starts]:groupOrders)if(p==plan) {
        I end=left;
        for(I j=0;j<n;++j)end=std::max(end,starts[j]+duration[j]);
        if(end<limit){limit=end;ref=starts;}
      }
      if(ref.empty())continue;
      const I base=limit;
      V key(n);
      std::set<V> evaluated[2];
      auto consider=[&](bool reverse) {
        auto order=orderBy(deps,key);
        if(!evaluated[reverse].insert(order).second)return;
        auto [end,starts]=schedule(n,order,fixed,reverse);
        if(end>=limit)return;
        limit=end;
        ref=std::move(starts);
      };
      for(I round=0;round<2;++round) {
        for(I bias:{-2,-1,0,1,2})
          for(I unit:{4,5,0}) {
            if(!bias && unit!=5)continue;
            for(I j=0;j<n;++j) {
              const auto u=jobs[j].unit;
              key[j]=ref[j]+((u==unit || (!unit && u<4))?bias*word:0);
            }
            consider(true);
            consider(false);
          }
      }
      // Search around the critical frontier, rather than changing all
      // train priorities at once. A forward pass is paired with a late
      // packing pass. Only strictly shorter alternatives replace ref.
      for(I step:{4,1}) {
        for(I j=sweep;j<n;++j) {
          if(fixed[j] || (jobs[j].unit==5 && jobs[j-1].unit==5))continue;
          for(I sign:{-1,1}) {
            for(I u=0;u<n;++u)key[u]=ref[u];
            key[j]+=sign*step*word;
            consider(sign>0);
          }
        }
      }
      // Reconsider the release of the standalone panel sweep. Distinct
      // producers can share an address long before their last logical use.
      // Equal makespans prefer a compact prefix of ready consumers.
      auto pressure=[&](const V &t) {
        I cost=0;
        for(I j=0;j<n;++j)cost+=t[j]*(jobs[j].unit==5?2:1);
        return cost;
      };
      I cost=pressure(ref);
      for(auto &seen:evaluated)seen.clear();
      auto refine=[&](bool reverse) {
        auto order=orderBy(deps,key);
        if(!evaluated[reverse].insert(order).second)return;
        auto [end,starts]=schedule(n,order,fixed,reverse);
        if(end>limit)return;
        I value=pressure(starts);
        if(end==limit && value>=cost)return;
        limit=end;cost=value;ref=std::move(starts);
      };
      for(I range:{8,3,1}) {
        for(I j=0;j<n;++j) {
          if(fixed[j] || (j && jobs[j].unit==5 && jobs[j-1].unit==5))continue;
          for(I direction:{1,-1}) {
            for(I u=0;u<n;++u)key[u]=ref[u];
            key[j]+=direction*range*word;
            refine(false);
            refine(true);
          }
        }
      }
      if(limit>=base)continue;
      if(n<size)for(I j=n;j<size;++j)ref[j]=fixed[j]?fixed[j]:right;
      else if(limit+receivePenalty[plan]<done+receivePenalty[selectedEpoch]){done=limit;selectedEpoch=plan;best=ref;}
      groupOrders.emplace_back(plan,std::move(ref));
    }
  }
};
improveFrontiers();
