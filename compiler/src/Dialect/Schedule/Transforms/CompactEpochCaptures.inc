// A grouped weight rendezvous exposes slots in the earlier panels of
// the same lease. Refit the complete FIFO train after pruning its unused
// return. No transfer moves across a rendezvous. Only a serial
// NVX2 epoch can use the alternate pair.
#if defined(FTLPU_EXPERIMENTAL_PAGE_HOLD) && defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS)
{
  auto compactCaptures=[&]() {
    using Op=mlir::Operation*;
    using Tile=fc::schedule::NativeW8TileOp;
    using Line=fc::schedule::TimelineOp;
    using Mem=fc::schedule::MemTransferOp;
    using Sx=fc::schedule::SxmOp;
    using WS=fc::target::NativeProjectionTiming;
    if(!groupedIngress || !planner.columnQK || !planner.splitMxmResults)return;
    const I rows=s.target.throughput().mxm_rows,sl=s.target.throughput().tile_rows;
    const I lanes=s.target.streams().streams_per_direction;
    const I refill=physicalIcuRefill(),guard=std::max<I>(physicalStreamFlight(),sl-1+refill);
    const I duration=ftlpu::sxm_fifo::first_output_cycle(rows,sl)+rows+sl-1;
    if(rows!=s.target.memory().bytes_per_word || lanes!=32)return;
    auto at=[](Op op){return integer(op,"cycle");};
    auto finish=[&](Op m) {
      return at(m)+1+(integer(m,"repeat_count")-1)*integer(m,"repeat_interval")+
             (integer(m,"group_count")-1)*integer(m,"group_interval")+
             (integer(m,"wave_count")-1)*integer(m,"wave_interval");
    };
    struct Epoch {
      I begin=0,count=0,ready=0,drain=0;
      bool hasColumns=false;
      std::vector<Op> mem,fifo,tiles;
    };
    std::map<I,Epoch> epochs;
    std::map<std::string,I> panels;
    for(I i=0;i<I(planner.nodes.size());++i) {
      const auto &n=planner.nodes[i];
      if(n.gatheredFifo && n.mirroredJoin && n.in.empty() && n.activationWindow>=0 &&
         !n.deviceTaskDrain && !n.drainedFifoTile)panels[n.name]=i;
    }
    I limit=s.cursor;
    for(auto &op:s.function.front()) {
      if(op.hasAttr("ready_cycle") || op.hasAttr("second_scale_at"))return;
      if(auto line=llvm::dyn_cast<Line>(op)) {
        const auto name=line.getName();
        if(name.contains("drain."))limit=std::min(limit,integer(&op,"start"));
        if(!name.starts_with("c2c.window.binding:"))continue;
        auto &p=epochs[integer(&op,"end")];
        I start=integer(&op,"start");
        if(p.count && p.begin!=start)return;
        p.begin=start;++p.count;
      } else if(llvm::isa<Tile>(op) && op.hasAttr("weight_format"))
        limit=std::min(limit,at(&op));
    }
    if(epochs.size()<2 || panels.empty())return;
    for(auto &op:s.function.front())if(op.hasAttr("cycle") && at(&op)<limit) {
      auto pos=epochs.upper_bound(at(&op));
      if(pos==epochs.begin())return;
      auto &p=std::prev(pos)->second;
      if(llvm::isa<Mem>(op)) {
        p.mem.push_back(&op);
        if(op.hasAttr("weight_page")) {
          const I ready=integer(&op,"weight_ready_cycle",at(&op));
          if(ready<std::prev(pos)->first || ready>at(&op))return;
          p.ready=std::max(p.ready,ready);
        }
      } else if(llvm::isa<Tile>(op)) {
        p.tiles.push_back(&op);
        const I compute=at(&op)+integer(&op,"compute_offset");
        // A carried panel belongs to the earlier Load epoch, but its
        // activation, Compute and Backend belong to the following one.
        auto &owner=std::prev(epochs.upper_bound(compute))->second;
        owner.drain=std::max<I>(owner.drain,compute+integer(&op,"tokens")+fc::matmul::backend_offset());
        p.drain=std::max<I>(p.drain,at(&op)+integer(&op,"load_offset")+rows+
                            ftlpu::rtl::Config::dequant_stages);
        if(pos!=epochs.end() && compute>=pos->first) {
          if(compute<=pos->first || integer(&op,"tokens")!=rows ||
             epochs.upper_bound(compute)!=std::next(pos))return;
          p.drain=std::max<I>(p.drain,pos->second.begin-
                            (integer(&op,"compute_offset")-WS::computeOffset(rows)-1));
        }
      } else if(llvm::isa<Sx>(op))p.fifo.push_back(&op);
      else if(llvm::isa<fc::schedule::NativeVxmFramesOp>(op)) {
        if(integer(&op,"frames")!=1 || !op.hasAttr("ftlpu.column_program"))return;
        p.hasColumns=true;
        p.drain=std::max(p.drain,at(&op)+integer(&op,"frame_interval")+guard);
      } else return;
    }
    struct Touch {
      Op op;
      I start,end,side,slice,bank,sr,lo,hi;
      bool read;
    };
    auto access=[&](Op o) {
      auto m=llvm::cast<Mem>(o);
      I lo=0,hi=s.target.memory().sram_depth_rows-1;
      if(integer(o,"group_count")==1 && integer(o,"wave_count")==1 &&
         !o->hasAttr("address_binding") && !o->hasAttr("outer_group_size")) {
        lo=integer(o,"address");
        hi=lo+(integer(o,"repeat_count")-1)*integer(o,"address_stride");
        if(hi<lo)std::swap(hi,lo);
      }
      return Touch{o,at(o),finish(o)+(o->hasAttr("delay3")?2*(sl-1):0),
                   I(m.getHemisphere()),I(m.getSlice()),integer(o,"bank"),
                   I(m.getPackedStream()),lo,hi,m.getOpcode()=="read"};
    };
    // Retain the allocator's reverse-C2C budget independently of the
    // linked-image proof. Only the last member of the activation window
    // may switch ports: there can be no later, stale earlier-set.
    std::map<I,llvm::json::Object*> budgets;
    std::map<I,I> lastMember;
    for(auto &r:physicalPlacements)if(auto obj=r.getAsObject()) {
      if(obj->getString("role").value_or("")!="reverse_sr_budget")continue;
      auto id=obj->getInteger("node");
      if(!id || *id<0 || *id>=I(planner.nodes.size()) ||
         !budgets.emplace(*id,obj).second)return;
      I window=planner.nodes[*id].activationWindow;
      lastMember[window]=std::max<I>(lastMember[window],*id);
    }
    auto freeAfter=[&](I node,I original,I proposed)->I {
      if(!budgets.count(node) || lastMember.at(planner.nodes[node].activationWindow)!=node)return -1;
      auto &obj=*budgets.at(node);
      auto prev=obj.getArray("earlier"),member=obj.getArray("member");
      if(!prev || !member || member->size()!=2 ||
         obj.getInteger("required").value_or(-1)!=s.target.streams().c2c_streams_per_direction)return -1;
      std::set<I> ids;
      for(const auto &x:*prev) {
        I sr=x.getAsInteger().value_or(-1);
        if(sr<lanes || sr>=2*lanes || !ids.insert(sr).second)return -1;
      }
      I old=lanes-I(ids.size()),free=old;
      for(I b=0;b<2;++b) {
        if((*member)[b].getAsInteger().value_or(-1)!=lanes+original+b)return -1;
        old-=!ids.count(lanes+original+b);
        free-=!ids.count(lanes+proposed+b);
      }
      if(obj.getInteger("free").value_or(-1)!=old ||
         free<I(s.target.streams().c2c_streams_per_direction))return -1;
      return free;
    };
    std::map<I,I> shifts,nodeShift;
    std::map<Op,I> moved,rewire;
    for(auto it=epochs.begin();std::next(it)!=epochs.end();++it) {
      auto &p=it->second;
      const auto &q=std::next(it)->second;
      const I stop=it->first,cut=q.begin;
      if(cut>=limit)break;
      if(p.count<2 || q.count<2 || !p.ready || p.fifo.empty() ||
         p.tiles.empty() || p.drain>=cut)continue;
      std::vector<Touch> accesses;
      for(Op o:p.mem)accesses.push_back(access(o));
      std::map<Op,I> delta,redirect;
      std::map<I,I> adjusted;
      std::map<I,std::pair<I,I>> revised;
      auto shift=[&](Op o)->I{return delta.count(o)?delta.at(o):0;};
      llvm::sort(p.fifo,[&](Op a,Op b){return at(a)<at(b);});
      auto refit=[&](Op sx,bool alternate) {
        const I side=integer(sx,"hemisphere");
        auto src=sx->getAttrOfType<mlir::ArrayAttr>("source_streams");
        if(!src || src.size()!=2 || side<0 || side>1)return;
        const I pair=llvm::cast<mlir::IntegerAttr>(src[0]).getInt();
        if((pair!=14 && pair!=22) || src!=s.b.getI64ArrayAttr({pair,pair+1}) ||
           sx->getAttr("destination_streams")!=s.b.getI64ArrayAttr({pair+lanes,pair+lanes+1}) ||
           llvm::cast<Sx>(sx).getOpcode()!="transpose")return;
        const I route=alternate?(pair==14?22:14):pair;
        auto uses=[&](I sr){return sr%lanes/2==route/2;};
        for(Op t:p.tiles) {
          auto ids=t->getAttrOfType<mlir::DenseI32ArrayAttr>("parameter_streams");
          if(!ids || llvm::any_of(ids.asArrayRef(),uses))return;
          for(auto key:{"weight_stream","activation_stream"})
            for(I b=0;b<2;++b)if(uses(integer(t,key)+b))return;
        }
        std::set<Op> own;
        std::vector<Touch> train;
        I beats[3][2]={};
        Op line=sx->getNextNode();
        while(line && llvm::isa<Mem>(line)) {
          auto x=access(line);
          const bool tap=llvm::cast<Mem>(line).getOpcode()=="write_tap";
          if(x.sr%lanes/2!=pair/2 || (x.read && (x.side!=side || x.sr>=lanes)) ||
             (!x.read && (x.side==side)!=(x.sr>=lanes)) || (tap && x.side!=side) ||
             (!x.read && !tap && llvm::cast<Mem>(line).getOpcode()!="write") ||
             integer(line,"wave_count")!=1 || integer(line,"group_count")!=1 ||
             integer(line,"repeat_interval")!=1 || line->hasAttr("delay3") ||
             line->hasAttr("address_binding") || line->hasAttr("runtime_prefetch") ||
             dynamicPageSlices.count(x.slice) || x.start<stop || x.end>cut)return;
          beats[x.read?0:tap?1:2][x.sr%2]+=x.end-x.start;
          own.insert(line);train.push_back(x);
          line=line->getNextNode();
        }
        if(!line || !llvm::isa<Line>(line))return;
        auto id=panels.find(llvm::cast<Line>(line).getName().str());
        if(id==panels.end())return;
        for(I b=0;b<2;++b)
          if(beats[0][b]!=rows || beats[2][b]!=rows ||
             beats[1][b]!=beats[1][0] || (beats[1][b] && beats[1][b]!=rows))return;
        const I available=alternate?freeAfter(id->second,pair,route):0;
        if(alternate && (beats[1][0] || available<0))return;
        const I start=integer(line,"start"),end=integer(line,"end");
        if(start<stop || at(sx)<start || at(sx)+duration>end ||
           llvm::any_of(train,[&](auto x){return x.start<start || x.end>end;}))return;
        I d=p.ready+guard-start;
        // Both directions of the pair remain reserved, including the
        // passive bridge when the corresponding local tap was pruned.
        for(;;) {
          const I before=d;
          if(d>=0)return;
          for(Op prior:p.fifo)if(prior!=sx) {
            const bool same=integer(prior,"hemisphere")==side;
            auto input=prior->getAttrOfType<mlir::ArrayAttr>("source_streams");
            if(!input || input.size()!=2)return;
            const I base=llvm::cast<mlir::IntegerAttr>(input[0]).getInt();
            const bool shared=uses(redirect.count(prior)?redirect.at(prior):base);
            const I stamp=at(prior)+shift(prior);
            const I gap=rows+(shared?2:1)*guard;
            if(same && at(sx)+d+gap>stamp && at(sx)+d<stamp+gap)
              d=stamp+gap-at(sx);
            else if(!same && shared && start+d<stamp+duration+guard && end+d+guard>stamp)
              d=stamp+duration+guard-start;
          }
          for(auto &other:accesses) {
            if(own.count(other.op))continue;
            const I off=shift(other.op),lo=other.start+off,hi=other.end+off;
            const I wire=redirect.count(other.op)?redirect.at(other.op):other.sr;
            if(uses(wire) && start+d<hi+guard && lo<end+d+guard)
              d=std::max(d,hi+guard-start);
            for(const auto &x:train) {
              if(x.side!=other.side || x.slice!=other.slice || x.bank!=other.bank)continue;
              if((!x.read || !other.read) && x.lo<=other.hi && other.lo<=x.hi) {
                if(other.end<=x.start)d=std::max(d,hi+guard-x.start);
                else if(x.end>other.start || x.end+d+guard>lo)return;
              } else if(x.start+d<hi+refill && lo<x.end+d+refill)
                d=std::max(d,hi+refill-x.start);
            }
          }
          if(d==before)break;
        }
        delta[line]=delta[sx]=adjusted[id->second]=d;
        if(alternate) {
          redirect[sx]=route;
          revised[id->second]={route,available};
        }
        for(Op m:own) {
          delta[m]=d;
          if(alternate)redirect[m]=integer(m,"packed_stream")-pair+route;
        }
      };
      for(Op sx:p.fifo) {
        refit(sx,false);
        // A column command already forces E=C. Preserve both the
        // all-of floor and all releases. Never borrow C2C lanes in
        // a page eligible for asynchronous prefetch.
        if(!delta.count(sx) && p.hasColumns)refit(sx,true);
      }
      if(delta.empty())continue;
      I drain=p.drain;
      for(auto &x:accesses)drain=std::max(drain,x.end+shift(x.op)+guard);
      for(Op sx:p.fifo)drain=std::max(drain,at(sx)+shift(sx)+duration+guard);
      for(auto [o,d]:delta)if(llvm::isa<Line>(o))
        drain=std::max(drain,integer(o,"end")+d+guard);
      if(drain>=cut)continue;
      for(auto [node,lease]:revised) {
        auto &obj=*budgets.at(node);
        const I first=lanes+lease.first;
        obj["member"]=s.array({first,first+1});
        obj["free"]=lease.second;
      }
      shifts.emplace(cut,cut-drain);
      moved.insert(delta.begin(),delta.end());
      rewire.insert(redirect.begin(),redirect.end());
      nodeShift.insert(adjusted.begin(),adjusted.end());
    }
    if(shifts.empty())return;
    I total=0;
    for(auto &[cut,d]:shifts)d=total+=d;
    auto remap=[&](I t) {
      auto it=shifts.upper_bound(t);
      return it==shifts.begin()?t:t-std::prev(it)->second;
    };
    for(auto &op:s.function.front()) {
      I d=moved.count(&op)?moved.at(&op):0;
      if(llvm::isa<Line>(op)) {
        for(auto key:{"start","end"})s.set(&op,key,remap(integer(&op,key)+d));
      } else if(op.hasAttr("cycle")) {
        if(auto it=rewire.find(&op);it!=rewire.end()) {
          const I id=it->second;
          if(llvm::isa<Sx>(op)) {
            op.setAttr("source_streams",s.b.getI64ArrayAttr({id,id+1}));
            op.setAttr("destination_streams",s.b.getI64ArrayAttr({id+lanes,id+lanes+1}));
          } else s.set(&op,"packed_stream",id);
        }
        const I tick=remap(at(&op)+d);
        if(llvm::isa<Tile>(op))s.set(&op,"compute_offset",remap(at(&op)+integer(&op,"compute_offset"))-tick);
        if(op.hasAttr("weight_ready_cycle"))s.set(&op,"weight_ready_cycle",remap(integer(&op,"weight_ready_cycle")));
        s.set(&op,"cycle",tick);
      }
    }
    for(auto records:{&nodeRanges,&physicalPlacements,&s.transportDomains})
      for(auto &r:*records)if(auto obj=r.getAsObject()) {
        auto id=obj->getInteger("node");
        I d=id && nodeShift.count(*id)?nodeShift.at(*id):0;
        for(auto k:{"start","end","nominal_start","nominal_end"})
          if(auto t=obj->getInteger(k))(*obj)[k]=remap(*t+d);
        if(auto t=obj->getInteger("serial_start")) {
          (*obj)["serial_start"]=remap(*t);
          if(auto a=obj->getInteger("start"))(*obj)["advanced_by"]=obj->getInteger("serial_start").value()-*a;
        }
      }
    s.cursor=remap(s.cursor);
  };
  compactCaptures();
}
#endif
