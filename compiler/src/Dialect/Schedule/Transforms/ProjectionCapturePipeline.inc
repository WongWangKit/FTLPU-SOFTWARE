// Close the gap between two vector-column transposes in a projection
// epoch. The FIFO can accept another word while returning the first;
// the input and the passive return must retain separate routes.
void packProjectionCaptures() {
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
  using fc::schedule::TimelineOp;
  using fc::schedule::MemTransferOp;
  using fc::schedule::NativeW8TileOp;
  using fc::schedule::SxmOp;
  using fc::schedule::NativeVxmFramesOp;
  using Op=mlir::Operation*;
  if(!planner.columnQK || !planner.splitMxmResults || !weightPingPong ||
     !graphScheduleEnabled || !graphScheduleBoundary.empty() ||
     !llvm::any_of(planner.nodes,[](const auto &n){return n.planarBf16Product;}))return;
  const I word=s.target.memory().bytes_per_word,sl=s.target.throughput().tile_rows;
  const I guard=std::max<I>(physicalStreamFlight(),sl-1+physicalIcuRefill());
  const I fifo=ftlpu::sxm_fifo::first_output_cycle(word,sl)+word+sl-1;
  auto at=[](Op o){return integer(o,"cycle");};
  std::map<I,I> epochs,cuts;
  std::map<I,std::vector<Op>> events;
  std::map<std::string,I> ids;
  std::map<Op,I> earlier;
  std::map<I,I> moved;
  I limit=s.cursor;
  for(I n=0;n<I(planner.nodes.size());++n)
    if(planner.nodes[n].gatheredFifo)ids.emplace(planner.nodes[n].name,n);
  for(auto &op:s.function.front()) {
    if(op.hasAttr("ready_cycle") || op.hasAttr("weight_ready_cycle"))return;
    if(auto tl=llvm::dyn_cast<TimelineOp>(op)) {
      if(tl.getName().starts_with("c2c.window.binding:"))
        epochs.emplace(integer(&op,"end"),integer(&op,"start"));
      if(tl.getName().contains("drain."))limit=std::min(limit,integer(&op,"start"));
    }
    if(llvm::isa<NativeW8TileOp>(op) &&
       op.getAttrOfType<mlir::StringAttr>("backend").getValue()=="direct_out")
      limit=std::min(limit,at(&op));
  }
  for(auto &op:s.function.front())if(op.hasAttr("cycle")) {
    auto it=epochs.upper_bound(at(&op));
    if(it==epochs.begin())return;
    events[std::prev(it)->first].push_back(&op);
  }
  struct Capture {
    Op sxm=nullptr,line=nullptr;
    I id=-1,start=0,end=0,advance=0;
    std::vector<Op> mem;
  };
  auto close=[&](I stop,I cut,const std::vector<Op> &ops) {
    std::vector<Capture> pair;
    std::set<Op> members;
    I floor=stop;
    for(auto op:ops)if(auto sx=llvm::dyn_cast<SxmOp>(op)) {
      if(sx.getOpcode()!="transpose" || integer(op,"hemisphere")!=0)return;
      auto layout=op->getAttrOfType<mlir::StringAttr>("weight_layout");
      if(!layout || layout.getValue()!="vector_columns" ||
         op->getAttr("source_streams")!=s.b.getI64ArrayAttr({14,15}) ||
         op->getAttr("destination_streams")!=s.b.getI64ArrayAttr({46,47}))return;
      Capture c;c.sxm=op;
      Op n=op->getNextNode();
      while(n && llvm::isa<MemTransferOp>(n)) {
        auto m=llvm::cast<MemTransferOp>(n);
        I sr=m.getPackedStream(),side=m.getHemisphere();
        if(m.getRepeatInterval()!=1 || integer(n,"group_count")!=1 ||
           integer(n,"wave_count")!=1 || n->hasAttr("delay3") ||
           dynamicPageSlices.count(m.getSlice()) || !members.insert(n).second)return;
        if(m.getOpcode()=="read") {
          if(side!=0 || (sr!=14 && sr!=15))return;
        } else if(m.getRepeatCount()!=word ||
            (!(side==0 && m.getOpcode()=="write_tap" && (sr==46 || sr==47)) &&
            !(side==1 && m.getOpcode()=="write" && (sr==14 || sr==15))))return;
        c.mem.push_back(n);n=n->getNextNode();
      }
      if(!n || !llvm::isa<TimelineOp>(n) || c.mem.empty())return;
      auto id=ids.find(llvm::cast<TimelineOp>(n).getName().str());
      if(id==ids.end())return;
      c.line=n;c.id=id->second;c.start=integer(n,"start");c.end=integer(n,"end");
      if(c.start<stop || c.end>cut || at(op)<c.start || at(op)+fifo>c.end)return;
      for(auto m:c.mem)if(at(m)<c.start || at(m)+integer(m,"repeat_count")>c.end)return;
      pair.push_back(c);
    }
    if(pair.size()!=2 || pair[0].end>pair[1].start)return;
    struct Use { I side,slice,bank,begin,end;bool read; };
    std::vector<Use> fixed;
    for(auto op:ops) {
      if(llvm::isa<SxmOp>(op) || members.count(op))continue;
      if(auto m=llvm::dyn_cast<MemTransferOp>(op)) {
        const I sr=m.getPackedStream();
        if(sr==14 || sr==15 || sr==46 || sr==47)return;
        I end=at(op)+(I(m.getRepeatCount())-1)*m.getRepeatInterval()+1+
          (integer(op,"wave_count")-1)*integer(op,"wave_interval")+
          (integer(op,"group_count")-1)*integer(op,"group_interval");
        // Delay3 is used by the weights, activations and scale reads.
        // Reserve the skew of the entire train against the FIFO, which
        // has unit skew. Neither operation may straddle the other.
        const I skew=op->hasAttr("delay3")?3*(sl-1):0;
        if(skew && m.getOpcode()!="read")return;
        fixed.push_back({I(m.getHemisphere()),I(m.getSlice()),integer(op,"bank"),
                         at(op)-skew,end+skew,m.getOpcode()=="read"});
        end+=skew;
        floor=std::max(floor,end+sl-1+physicalIcuRefill());
      } else if(llvm::isa<NativeW8TileOp>(op)) {
        floor=std::max<I>(floor,at(op)+integer(op,"compute_offset")+
                           integer(op,"tokens")+fc::matmul::backend_offset());
      } else if(llvm::isa<NativeVxmFramesOp>(op) && integer(op,"frames")==1)
        floor=std::max(floor,at(op)+integer(op,"frame_interval")+guard);
      else return;
    }
    if(floor>=cut)return;
    I earliest=stop+guard;
    for(auto &c:pair) {
      // Only reads may trade places on a physical queue. Keep the
      // original order around every write, even to an unrelated word.
      I shift=c.start-earliest;
      if(shift<0)return;
      for(;;) {
        I prev=shift;
        for(auto op:c.mem) {
          auto m=llvm::cast<MemTransferOp>(op);
          for(auto u:fixed) {
            if(u.side!=I(m.getHemisphere()) || u.slice!=I(m.getSlice()) ||
               u.bank!=integer(op,"bank"))continue;
            if(at(op)+I(m.getRepeatCount())<=u.begin)continue;
            if(u.read && m.getOpcode()=="read" &&
               at(op)+I(m.getRepeatCount())-shift+guard<=u.begin)continue;
            shift=std::min(shift,at(op)-u.end-guard);
          }
        }
        if(shift<0) {
          if(&c!=&pair.front())return;
          shift=0;break;
        }
        if(shift==prev)break;
      }
      c.advance=shift;
      earliest=std::max(at(c.sxm),c.start)-shift+word+guard;
      floor=std::max(floor,std::max(c.end,at(c.sxm)+fifo+guard)-shift);
      for(auto op:c.mem) {
        auto m=llvm::cast<MemTransferOp>(op);
        I end=at(op)-shift+I(m.getRepeatCount());
        // An output pair of the first transpose can be the input
        // queue of the second even when their row ranges are disjoint.
        // Reserve the whole macro before fitting the next capture.
        if(&c==&pair.front())
          fixed.push_back({I(m.getHemisphere()),I(m.getSlice()),integer(op,"bank"),
                           at(op)-shift,end,false});
        floor=std::max(floor,end+guard);
        // All runs on either leg of the next train must follow this
        // train's last issue on that leg, including the far write.
        if(m.getOpcode()=="read")earliest=std::max(earliest,end+guard);
        else earliest=std::max<I>(earliest,end+guard-
                      ftlpu::sxm_fifo::first_output_cycle(word,sl));
      }
    }
    if(floor>=cut)return;
    cuts[cut]=cut-floor;
    for(auto &c:pair) {
      moved[c.id]=earlier[c.sxm]=earlier[c.line]=c.advance;
      for(auto op:c.mem)earlier[op]=c.advance;
    }
  };
  for(auto it=epochs.begin();it!=epochs.end();++it) {
    auto next=std::next(it);
    if(next==epochs.end() || next->second>=limit)break;
    close(it->first,next->second,events[it->first]);
  }
  if(cuts.empty())return;
  I total=0;
  for(auto &[cut,delta]:cuts)delta=total+=delta;
  auto advance=[&](I t)->I {
    auto it=cuts.upper_bound(t);return it==cuts.begin()?0:std::prev(it)->second;
  };
  for(auto &op:s.function.front()) {
    if(auto line=llvm::dyn_cast<TimelineOp>(op)) {
      I shift=advance(integer(&op,"start"))+earlier[&op];
      for(auto key:{"start","end"})s.set(&op,key,integer(&op,key)-shift);
    } else if(op.hasAttr("cycle"))s.set(&op,"cycle",at(&op)-advance(at(&op))-earlier[&op]);
  }
  for(auto ar:{&nodeRanges,&physicalPlacements,&s.transportDomains})
    for(auto &record:*ar)if(auto obj=record.getAsObject()) {
      I id=obj->getInteger("node").value_or(-1);
      for(auto key:{"start","end","nominal_start","nominal_end","serial_start","tail_end"})
        if(auto t=obj->getInteger(key)) {
          I shift=advance(*t);
          if(moved.count(id) && llvm::StringRef(key)!="serial_start")
            shift+=moved.at(id);
          (*obj)[key]=*t-shift;
        }
      if(auto x=obj->getInteger("advanced_by");x && moved.count(id))
        (*obj)["advanced_by"]=*x+moved.at(id);
    }
  s.cursor-=total;
#endif
}
