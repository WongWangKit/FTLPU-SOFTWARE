// A K-major output wave reads the same prefix of the concatenated
// context four times (once per independent accumulator). Find a sequence
// of cuts on the *physical* hazard DAG. Each cut has its own activation,
// MEM and control calendar. A PV may fill the other weight buffer while
// the final WS panel computes. Its own compute follows the WS train.
std::map<I,I> outputAdvance;
std::set<I> outputJobs,bufferedOutputJobs;
auto interleaveOutputWave=[&]() {
  const I depth=s.target.throughput().mxm_accumulator_blocks;
  const I units=wideWaveCapacity();
  if(depth<2 ||
     I(planner.nodes.size())<last+1+2*depth || earliest.empty())return;
  struct Page {
    I begin,stop,limit;
    Calendar ports;
    std::map<I,I> count;
    std::map<I,std::vector<Op>> trains;
    std::map<I,I> pvLoad;
  };
  std::vector<Page> pages;
  for(auto &op:s.function.front())if(auto line=llvm::dyn_cast<TimelineOp>(op))
    if(line.getName().starts_with("c2c.window.binding:") && integer(&op,"start")>=right)
      pages.push_back({integer(&op,"start"),integer(&op,"end"),0,{},{},{},{}});
  llvm::sort(pages,[](const auto &a,const auto &b){return a.begin<b.begin;});
  if(I(pages.size())<2*depth || pages.front().begin!=right)return;
  std::set<I> required;
  I ready=first-1;
  for(I a=0;a<depth;++a) {
    auto &p=pages[a];
    const auto &n=planner.nodes[last+1+a];
    if(n.deviceTaskDrain || n.inputs.size()!=2 || n.inputs[0].external() ||
       n.inputs[1].dtype!="i8" || p.stop-p.begin!=stop-right)return;
    for(auto key:n.inputs[0].refs.producers()) {
      ready=std::max(ready,key.first);
      if(key.first>=first) {
        if(!owner.count(key.first))return;
        required.insert(owner.at(key.first));
      }
    }
    p.limit=pages[a+1].begin;
    if(p.limit<=p.stop)return;
  }
  I initial=0;
  while(initial<jobCount && llvm::any_of(jobs[initial].ids,[&](I id){return id<=ready;}))++initial;
  if(!initial || initial>=jobCount)return;
  // Do not cross a late alias of any input (including a scale or zero
  // panel). None of the opening pages is allowed to spill an accumulator.
  using Word=std::tuple<I,I,I,I>;
  std::set<Word> touched;
  for(auto &op:s.function.front()) {
    if(!op.hasAttr("cycle"))continue;
    const I at=integer(&op,"cycle");
    if(at<stop || at>=pages[depth].begin)continue;
    I a=0;
    while(at>=pages[a].limit)++a;
    auto &p=pages[a];
    if(at<p.stop)return;
    if(llvm::isa<NativeW8TileOp>(op)) {
      I unit=integer(&op,"unit_id"),t=at+integer(&op,"compute_offset");
      auto mode=op.getAttrOfType<mlir::StringAttr>("backend");
      if(!mode || mode.getValue()!=(p.count[unit]++?"acc_store":"store") ||
          integer(&op,"accumulator_row")!=a*word || t+integer(&op,"tokens")>p.limit ||
          integer(&op,"activation_stream")<24 || integer(&op,"weight_stream")<24)return;
      p.trains[unit].push_back(&op);
      continue;
    }
    auto m=llvm::dyn_cast<MemTransferOp>(op);
    if(!m || m.getOpcode()!="read" || integer(&op,"wave_count")!=1 ||
       integer(&op,"group_count")!=1 || m.getPackedStream()<24 || m.getPackedStream()>=32)return;
    const I h=m.getHemisphere(),b=integer(&op,"bank"),id=integer(&op,"slice");
    const I until=at+(m.getRepeatCount()-1)*m.getRepeatInterval()+1;
    const I lag=op.hasAttr("delay3")?3*(sl-1):0;
    if(until>p.limit)return;
    for(Port k:{Port{h,id,b},Port{2+h,m.getPackedStream(),0}})
      p.ports[k].push_back({k,at-p.stop-lag,until-p.stop+lag,guard});
    for(I r=0;r<I(m.getRepeatCount());++r)
      touched.emplace(h,id,b,integer(&op,"address")+r*integer(&op,"address_stride"));
  }
  for(I a=0;a<depth;++a)if(I(pages[a].count.size())!=units &&
      !(a==depth-1 && pages[a].count.size()==1 && pages[a].count.count(0)))return;
  // Cache the relative reservations once. The normal packer uses a
  // different FIFO pair inside an output page. Rebuild that profile even
  // for jobs which were not part of its winning cut.
  auto original=times();
  auto restore=llvm::make_scope_exit([&]{
    for(I i=0;i<jobCount;++i)jobs[i].placed=original[i];
  });
  if(pack(initial,stop+guard,next+guard,{},nullptr,true)<=0)return;
  for(I i=initial;i<jobCount;++i) {
    auto &j=jobs[i];
    if(llvm::any_of(j.ids,[&](I id){return id<=ready;}))initial=i+1;
    for(auto op:j.ops) {
      if(llvm::isa<NativeW8TileOp>(op) &&
          op->getAttrOfType<mlir::StringAttr>("backend").getValue()!="direct_out")return;
      if(auto m=llvm::dyn_cast<MemTransferOp>(op)) {
        if(m.getOpcode()=="read")continue;
        for(I r=0;r<I(m.getRepeatCount());++r)
          if(touched.count({m.getHemisphere(),integer(op,"slice"),integer(op,"bank"),
              integer(op,"address")+r*integer(op,"address_stride")})) {
            required.insert(i);
            initial=i+1;
          }
      }
    }
  }
  if(initial>=jobCount)return;
  // Match the full native load train, including the next page. A carried
  // weight may not survive DirectOut. The last WS panel must use the
  // opposite buffer, with its predecessor completely consumed. A change
  // from quantized to raw weights must also drain the dequant pipeline.
  using WS=fc::target::NativeProjectionTiming;
  using Config=ftlpu::rtl::Config;
  auto loadAt=[](Op op)->I{return integer(op,"cycle")+integer(op,"load_offset");};
  auto computeAt=[](Op op)->I{return integer(op,"cycle")+integer(op,"compute_offset");};
  auto freshWs=[&](Op op){
    auto fp=op->getAttrOfType<mlir::BoolAttr>("bf16_output");
    return fp && !fp.getValue() && !op->hasAttr("weight_format") &&
        integer(op,"tokens")==word && integer(op,"load_offset")==WS::loadOffset &&
        integer(op,"compute_offset")>=WS::computeOffset(word);
  };
  if(WS::fits(s.target) && word==s.target.throughput().mxm_rows &&
     s.target.throughput().mxm_weight_buffers==2) {
    // The first closing page is outside the interleaved set.
    for(auto &op:s.function.front())if(llvm::isa<NativeW8TileOp>(op)) {
      const I t=integer(&op,"cycle");
      if(t>=pages[depth].stop && t<pages[depth+1].begin)
        pages[depth].trains[integer(&op,"unit_id")].push_back(&op);
    }
    for(I a=0;a<depth;++a)for(auto &[u,seq]:pages[a].trains) {
      I after=a+1;
      if(after==depth-1 && !pages[after].count.count(u))++after;
      auto &following=pages[after].trains[u];
      if(seq.size()<2 || following.empty())continue;
      const auto earlier=[&](Op x,Op y){return computeAt(x)<computeAt(y);};
      llvm::sort(seq,earlier);
      auto nextWs=*std::min_element(following.begin(),following.end(),earlier);
      if(!freshWs(nextWs) || loadAt(nextWs)<pages[after].stop)continue;
      bool valid=true;
      Op previous=nullptr;
      for(auto op:seq) {
        auto buffer=op->getAttrOfType<mlir::BoolAttr>("buffer");
        if(!buffer || !freshWs(op) ||
           (previous && (buffer==previous->getAttr("buffer") ||
                         computeAt(op)<computeAt(previous)+word ||
                         loadAt(op)<loadAt(previous)+word))) {valid=false;break;}
        previous=op;
      }
      if(!valid)continue;
      auto tail=seq.back();
      const I release=std::max<I>(computeAt(tail),loadAt(tail)+word+I(Config::dequant_stages));
      pages[a].pvLoad.emplace(u,release-pages[a].stop);
    }
  }
  // A short final opening can leave three units idle. Only lend a unit
  // whose first use after the entire opening starts with a fresh WS load.
  // DirectOut keeps the pending output accumulators untouched.
  std::set<I> idle;
  if(rolling)for(I u=0;u<units;++u) {
    if(pages[depth-1].count.count(u))continue;
    auto &seq=pages[depth].trains[u];
    if(seq.empty())continue;
    auto first=*std::min_element(seq.begin(),seq.end(),
        [&](Op x,Op y){return computeAt(x)<computeAt(y);});
    if(freshWs(first) && loadAt(first)>=pages[depth].stop)idle.insert(u);
  }
  auto pvStart=[&](const Page &p,const Job &job)->I {
    const I serial=p.limit-p.stop+guard;
    auto found=p.pvLoad.find(job.unit);
    if(found==p.pvLoad.end())return serial;
    Op pv=nullptr;
    for(auto op:job.ops)if(llvm::isa<NativeW8TileOp>(op)) {
      if(pv)return serial;
      pv=op;
    }
    if(!pv || integer(pv,"unit_id")!=job.unit)return serial;
    auto format=pv->getAttrOfType<mlir::StringAttr>("weight_format");
    auto bf=pv->getAttrOfType<mlir::BoolAttr>("bf16_output");
    auto buffer=pv->getAttrOfType<mlir::BoolAttr>("buffer");
    const auto tail=p.trains.at(job.unit).back();
    if(!format || format.getValue()!="raw_bf16" || !bf ||
       !buffer || buffer==tail->getAttr("buffer") || loadAt(pv)<job.at ||
       computeAt(pv)<loadAt(pv)+word+I(Config::bf16_direct_stages)-1 ||
       computeAt(pv)+integer(pv,"tokens")+fc::matmul::backend_offset()>job.end)
      return serial;
    // Backend and Compute have the same fixed offset for both formats.
    // DirectOut does not read or write any of the open ACC contexts.
    I t=std::max<I>({guard,found->second-(loadAt(pv)-job.at),
        computeAt(tail)+word-p.stop-(computeAt(pv)-job.at)});
    // WS uses delay3. Protect both edges of a displaced PV read against
    // every conflicting WS MEM queue and SR, including split operands.
    for(const auto &x:job.busy) {
      auto it=p.ports.find(x.key);
      if(it!=p.ports.end())for(const auto &old:it->second)
        t=std::max(t,old.hi+std::max(x.guard,old.guard)+3*(sl-1)-x.lo);
    }
    return std::min(t,serial);
  };
  const I infinity=s.cursor+right;
  struct Path { I end,firstCut,group; V pos,starts; };
  // A cut is a downward-closed set of the physical dependency graph.
  // A context awaiting a matrix engine need not hold back an independent
  // probability. Budget its gather in a later epoch if its users permit.
  auto solve=[&](const V &order,bool preload) {
    V rank(jobCount);
    for(I k=0;k<jobCount;++k)rank[order[k]]=k;
    std::vector<Path> state(jobCount+1,Path{infinity,0,0,{},{}});
    auto earlier=[&](I end,I plan,const Path &prior) {
      return end+receivePenalty[plan]<prior.end+receivePenalty[prior.group];
    };
    for(const auto &[plan,pos]:groupOrders) {
      const auto &pinned=reservations[plan];
      I drain=left,prefix=initial;
      for(auto [id,time]:pinned)prefix=std::max(prefix,rank[id]+1);
      for(I k=0;k<jobCount;++k) {
        I j=order[k];
        if(k>=prefix && earlier(drain+guard,plan,state[k]))
          state[k]={drain+guard,k,plan,pos,{}};
        drain=std::max(drain,pos[j]+jobs[j].end-jobs[j].at);
      }
    }
    // Each remaining opening has an immutable minimum duration even
    // with perfect overlap. Skip cuts that cannot beat the incumbent.
    const I incumbent=pages[depth].begin-(pageEnd?next-pageEnd:right-done-guard)
                      +receivePenalty[pageEpoch];
    I deadline=incumbent;
    for(I a=0;a<depth;++a)deadline-=pages[a].limit-pages[a].begin;
    for(I a=0;a<depth;++a) {
      auto &p=pages[a];
      deadline+=p.limit-p.begin;
      auto nextState=std::vector<Path>(jobCount+1,Path{infinity,0,0,{},{}});
      for(I i=initial;i<=jobCount;++i)if(state[i].end!=infinity) {
        const I cost=receivePenalty[state[i].group];
        if(state[i].end+p.limit-p.begin+cost>=deadline)continue;
        auto path=state[i];path.starts.push_back(path.end);
        I base=path.end+p.stop-p.begin;
        auto cal=p.ports;
        I span=p.limit-p.stop;
        auto record=[&](I j){
          if(!earlier(base+span,path.group,nextState[j]))return;
          path.end=base+span;
          nextState[j]=path;
        };
        record(i);
        // Keep the first complete opening eligible for all-of ingress.
        // A DirectOut in this part would occupy a raw load bank at the
        // join. It may instead start on the following opening.
        const bool keepJoin=rolling && !a && !idle.empty() &&
            pages[0].count==pages[1].count;
        for(I k=i;k<jobCount;++k) {
          I j=order[k];
          auto &job=jobs[j];
          if(keepJoin && job.unit<units)break;
          I t=guard;
          const bool vacant=a==depth-1 && idle.count(job.unit);
          if(job.unit<4 && !vacant)t=preload?pvStart(p,job):guard+p.limit-p.stop;
          // A single raw preload can overlap the last WS compute.
          // A second one on this unit must wait until the WS return
          // has fully drained, even if the load port is already free.
          if (rolling && !vacant && job.unit<units && k>i && p.trains.count(job.unit)) {
            for (I prev=i;prev<k;++prev) if (jobs[order[prev]].unit==job.unit) {
              I lastBackend=0;
              for (const auto &[u,tiles]:p.trains)
                for (auto op:tiles)
                  lastBackend=std::max<I>(lastBackend,computeAt(op)+integer(op,"tokens")+
                      fc::matmul::backend_offset());
              const I arrival=loadAt(direct.at(j))-job.at;
              t=std::max(t,lastBackend+guard-p.stop-arrival);
              break;
            }
          }
          for(auto [pred,lag]:lags[j])if(rank[pred]>=i)
            t=std::max(t,path.pos[pred]-base+lag);
          auto busy=job.busy;
          // Once the last disjoint WS load has been proven, successive
          // raw trains can alternate buffers just as on an unused unit.
          // The first direct compute follows the WS tail. The next raw
          // load cannot arrive before the prior word ends at the
          // MXM sink. Keep the original flight for any mixed stream.
          // Full panel separation retires the preceding WS compute.
          if(vacant || (rolling && preload && job.unit<units &&
                        p.pvLoad.count(job.unit))) {
            auto op=direct.at(j);
            const I load=loadAt(op)-job.at, mac=computeAt(op)-job.at;
            const bool common=panelSide.size()==direct.size() && panelSide.count(j);
            for(auto &x:busy) {
              if(x.key==Port{6,job.unit,0}) {
                x.lo=load;x.hi=load+word;
                x.guard=common?(mac-load-word+1)/2:guard;
              }
              if(common && (x.key==Port{2+panelSide.at(j),I(Config::raw_weight_lo),0} ||
                            x.key==Port{2+panelSide.at(j),I(Config::raw_weight_hi),0}))
                x.guard=0;
            }
            if(common)busy.push_back({{9,panelSide.at(j),0},load,load+word,0});
            busy.push_back({{6,job.unit,1},mac,mac+integer(op,"tokens"),guard});
          }
          if(job.unit==5)busy.push_back({{7,0,0},0,job.end-job.at,physicalIcuRefill()});
          for(;;){
            I trial=t;
            for(const auto &x:busy)for(const auto &old:cal[x.key]) {
              const I margin=std::max(x.guard,old.guard);
              if(t+x.lo<old.hi+margin && t+x.hi+margin>old.lo)
                trial=std::max(trial,old.hi+margin-x.lo);
            }
            if(trial==t)break;
            t=trial;
          }
          for(auto x:busy){
            x.lo+=t;x.hi+=t;cal[x.key].push_back(x);
          }
          path.pos[j]=base+t;
          span=std::max(span,t+job.end-job.at+guard);
          if(base+span+cost>=deadline)break;
          record(k+1);
        }
      }
      state.swap(nextState);
    }
    const auto &path=state.back();
    const I until=pages[depth].begin;
    if(path.end==infinity || I(path.starts.size())!=depth || path.end>=until ||
       path.end+receivePenalty[path.group]>=incumbent)return;
    outputJobs.clear();outputAdvance.clear();
    bufferedOutputJobs.clear();
    for(I k=path.firstCut;k<jobCount;++k) {
      I j=order[k];
      outputJobs.insert(j);
      if(rolling && jobs[j].unit<units)bufferedOutputJobs.insert(j);
    }
    cut=order[path.firstCut];choice=path.pos;pageEpoch=path.group;captureOnly=false;
    for(I a=0;a<depth;++a)outputAdvance.emplace(pages[a].begin,pages[a].begin-path.starts[a]);
    outputAdvance.emplace(until,until-path.end);
    pageAt=path.starts.front()+stop-right;pageEnd=next-(until-path.end);
  };
  // Concatenating adjacent context slices is a view. A gather with
  // just one input can therefore have several distinct PV predecessors.
  // Rank the gather with them, not with the upstream probability FIFOs.
  auto contextReturn=[&](const Job &job) {
    if(job.unit!=4)return false;
    for(auto &input:planner.nodes[job.id].inputs)if(!input.external())
      for(auto [id,port]:input.refs.producers())if(id>=first && id<job.id) {
        const auto &src=planner.nodes[id];
        if(src.planarBf16Product && src.outputs.at(port).dtype=="bf16")return true;
      }
    return false;
  };
  std::set<V> seen;
  // Test the actual readiness order of each prefix, not only source order.
  // The next cut may fall between two independent head products.
  if(initial<jobCount && !idle.empty()) {
    for(I n:{initial,initial+6*units,initial+10*units,initial+14*units}) {
      if(n>=jobCount)continue;
      I best=right;V key;
      for(auto &[plan,ref]:groupOrders)if(plan==selectedEpoch) {
        I t=left;
        for(I j=0;j<n;++j)t=std::max(t,ref[j]+jobs[j].end-jobs[j].at);
        if(t>=best)continue;
        key=ref;best=t;
      }
      if(key.empty())continue;
      for(I i=0;i<initial;++i)key[i]=i-right;
      for(I i=n;i<jobCount;++i)if(!reservations[selectedEpoch].count(i)) {
        auto &job=jobs[i];
        key[i]=right+i;
        if(job.unit<4 && planner.nodes[job.id].outputs.front().dtype!="f32")
          key[i]+=jobCount;
        if(contextReturn(job))key[i]+=jobCount;
      }
      auto rank=orderBy(deps,key);
      if(seen.insert(rank).second)solve(rank,true);
    }
  }
  // The full-width openings can usually preload one context per
  // hemisphere. Supply a demand order that feeds them in pairs, with
  // the other contexts queued behind the independent probability waves.
  // Gather priority is inherited from the latest context it consumes.
  if(!idle.empty()) {
    V ends,contexts;
    for(I j=initial;j<jobCount;++j) {
      if(jobs[j].unit<4 && planner.nodes[jobs[j].id].outputs.front().dtype=="bf16")
        contexts.push_back(j);
      if(jobs[j].unit==4 && !contextReturn(jobs[j]) &&
         (j+1==jobCount || jobs[j+1].unit!=4 || contextReturn(jobs[j+1])))
        ends.push_back(j);
    }
    // Keep enough products on the full openings to avoid an overfull
    // last load port. The earliest free raw buffer is near the end of
    // each WS train, often between a probability and its transposes.
    if(ends.size()>=size_t(depth) && units>1 && depth>=2) {
      I waves=I(ends.size())-1;
      for(I early:{depth-1,depth,depth+1,depth-2,depth+2})for(I bias:{0,1,2})for(I mode:{0,1,2}) {
        V key(jobCount);
        for(I j=0;j<jobCount;++j)key[j]=j*jobCount;
        for(I l=0;l<I(contexts.size());++l) {
          I wave=l/(units/2);
          I tail=wave<early?std::min<I>(waves,((wave+1)*waves+depth-2)/(depth-1)):waves+1;
          I j=contexts[l];
          I after=tail>waves?jobCount:ends[tail]-bias*units;
          key[j]=std::max(key[j],after*jobCount+l+1);
        }
        for(I j=initial;j<jobCount;++j)if(contextReturn(jobs[j])) {
          for(I pred:deps[j])key[j]=std::max(key[j],key[pred]+1);
          if(mode==1)key[j]=std::max(key[j],ends.back()*jobCount);
          if(mode==2)key[j]=std::max(key[j],ends[waves/2]*jobCount);
        }
        auto rank=orderBy(deps,key);
        if(seen.insert(rank).second)solve(rank,true);
      }
    }
    for(I step:{1,2})for(I gap:{0,1,2})for(I ports:{units/2,units}) {
      if(ports<1)continue;
      V key(jobCount);
      for(I j=0;j<jobCount;++j)key[j]=j*jobCount;
      for(I i=0;i<I(contexts.size());++i) {
        I j=contexts[i],g=gap+step*(i/ports);
        I late=g<I(ends.size())?ends[g]:jobCount;
        key[j]=std::max(key[j],late*jobCount+i+1);
      }
      for(I j=initial;j<jobCount;++j)if(contextReturn(jobs[j]))
        for(I pred:deps[j])key[j]=std::max(key[j],key[pred]+1);
      auto rank=orderBy(deps,key);
      if(seen.insert(rank).second)solve(rank,true);
    }
  }
  // Issue late heads in two independent streams. Keep FIFO and NVX2
  // work upstream of the final short opening, then drain pending context
  // work on the physical units free in that opening.
  for(bool siblingFirst:{false,true})for(I shift:{0,1,2,4,8,16,32,-1,-2,-3,-4,-5,-6,-7}) {
    V order,key(jobCount);
    for(I i=0;i<jobCount;++i)key[i]=i;
    I skip=shift<0?(-shift-1)*units:0;
    if(shift)for(I j=initial;j<jobCount;++j) {
      auto &job=jobs[j];
      if(shift<0) {
        if(job.unit<4 && planner.nodes[job.id].outputs.front().dtype=="f32") {
          if(shift<=-5 && job.unit!=0 && j>=initial+4*units)key[j]+=units*(-shift-4);
          continue;
        }
        if(job.unit<4 && --skip<0)key[j]+=jobCount;
        else if(contextReturn(job) && skip<0)key[j]+=jobCount;
        continue;
      }
      if(job.unit<4 && planner.nodes[job.id].outputs.front().dtype=="f32")
        key[j]-=shift*units;
      else if(job.unit<4 || (contextReturn(job)))
        key[j]+=shift*units;
    }
    // If the leading unit uses the same queue as the last WS activation,
    // its sibling may take the shared BF16 load port first. Reorder only
    // the demand list. Dependency visits and actual unit IDs are unchanged.
    if(siblingFirst) {
      V prior(units,-1);
      for(I j=initial;j<jobCount;++j) {
        const I u=jobs[j].unit;
        if(u>=units || planner.nodes[jobs[j].id].outputs.front().dtype!="bf16")continue;
        if(prior[u^1]>=0) {
          std::swap(key[j],key[prior[u^1]]);
          prior[u^1]=-1;
        } else prior[u]=j;
      }
    }
    std::vector<bool> used(jobCount);
    auto append=[&](auto &&self,I j)->void {
      if(used[j])return;
      used[j]=true;
      for(I p:deps[j])self(self,p);
      order.push_back(j);
    };
    V priority;
    for(I i=0;i<initial;++i)append(append,i);
    for(auto [id,time]:reservations[selectedEpoch])append(append,id);
    for(I j=initial;j<jobCount;++j)priority.push_back(j);
    std::stable_sort(priority.begin(),priority.end(),[&](I a,I b){return key[a]<key[b];});
    for(I j:priority)append(append,j);
    if(seen.insert(order).second) {
      if(!siblingFirst && !shift)solve(order,false);
      solve(order,true);
    }
  }
  // Explore the actual last full page and its narrow successor.
  // Late probability FIFOs compete with output gathers on the same
  // transpose unit. Try doing the earlier probability pair first and
  // lending the next page one or more complete pairs of products.
  if(rolling && !idle.empty() && !outputJobs.empty() && depth>=2 &&
     outputAdvance.count(pages[depth-2].begin) && outputAdvance.count(pages[depth-1].begin)) {
    const auto seedJobs=outputJobs;
    const auto pos=choice;
    const I full=pages[depth-2].stop-outputAdvance.at(pages[depth-2].begin);
    const I narrow=pages[depth-1].stop-outputAdvance.at(pages[depth-1].begin);
    V products,captures;
    for(I j:seedJobs)if(pos[j]>=full) {
      if(jobs[j].unit<units)products.push_back(j);
      else if(jobs[j].unit==4 && !contextReturn(jobs[j]))captures.push_back(j);
    }
    I count=0;
    for(I j:products)if(pos[j]<narrow)++count;
    for(I debt=0;debt<=units && debt<count;debt+=2)
      for(I rank=0;rank<units && rank<=I(captures.size());++rank)
        for(I rotate:{0,1,2})for(I lead:{0,1,2}) {
          V key=pos;
          // Keep the scored prefix closed under the same physical DAG.
          for(I j=0;j<jobCount;++j)if(!seedJobs.count(j))key[j]=j-right;
          I split=count-debt;
          for(I i=0;i<I(products.size());++i) {
            I offset=i-split;
            if(rotate && offset>=0 && offset<units)offset=(offset+units/2)%units;
            if(rotate==2 && (offset==units/2 || offset==units))offset=units+units/2-offset;
            key[products[i]]=narrow+offset*word;
          }
          for(I i=0;i<I(captures.size());++i) {
            if(i+rank>=I(captures.size()))key[captures[i]]=narrow+lead*word+i-I(captures.size());
            else key[captures[i]]=std::min(pos[captures[i]],narrow-word*units)+i;
          }
          for(I j:seedJobs)if(pos[j]>=full && contextReturn(jobs[j])) {
            key[j]=pos[j]<narrow?full:std::max(narrow+lead*word,pos[j]);
            for(I p:deps[j])key[j]=std::max(key[j],key[p]+1);
          }
          auto order=orderBy(deps,key);
          if(seen.insert(order).second)solve(order,true);
        }
  }
  // Source order may put an unrelated context in front of the last
  // needed gather. Move only the true input closure ahead of the cut.
  // Recheck earlier jobs for a scale or activation alias as well.
  if(rolling && !idle.empty() && !required.empty()) {
    for(I i=0;i<initial;++i)for(auto op:jobs[i].ops)
      if(auto m=llvm::dyn_cast<MemTransferOp>(op);m && m.getOpcode()!="read")
        for(I r=0;r<I(m.getRepeatCount());++r)
          if(touched.count({m.getHemisphere(),integer(op,"slice"),integer(op,"bank"),
              integer(op,"address")+r*integer(op,"address_stride")}))required.insert(i);
    for(I j=jobCount-1;j>=0;--j)
      if(required.count(j))required.insert(deps[j].begin(),deps[j].end());
    if(I(required.size())<initial) {
      I from=0;
      while(from<initial && required.count(from))++from;
      if(!from || pack(from,stop+guard,next+guard,{},nullptr,true)<=0)return;
      initial=I(required.size());
      std::set<V> refined;
      for(const V &original:seen) {
        auto order=original;
        std::stable_partition(order.begin(),order.end(),[&](I j){return required.count(j);});
        if(refined.insert(order).second)solve(order,true);
      }
    }
  }
};
interleaveOutputWave();
