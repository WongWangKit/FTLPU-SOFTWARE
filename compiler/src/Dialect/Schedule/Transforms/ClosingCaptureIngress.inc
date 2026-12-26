// Retire the last context captures against the first closing projection's
// actual operand reads. The projection has TWO independent weight leases.
// Do not change the formation of that rendezvous or hold an MXM operation
// across it. Translate a suffix of whole SXM packets as one rigid train.
auto retireClosingCaptures=[&]() {
  if(!closingWave || closingWave+2>=pages.size() || lastOpeningWidth!=1)return;
  const auto &p=pages[closingWave-1],&q=pages[closingWave],&next=pages[closingWave+1];
  if(!p.eligible || !q.eligible || !next.eligible || p.fifos.empty() ||
     !p.frames.empty() || !q.frames.empty() || !next.frames.empty() ||
     !q.fifos.empty() || !next.fifos.empty() || q.tiles.empty() ||
     !joins.count(next.line) || joins.at(next.line)!=q.line)return;
  const I cut=integer(q.line,"start"),stop=integer(q.line,"end");
  const I begin=integer(p.line,"end"),limit=integer(pages[closingWave+2].line,"start");
  if(begin>=cut || cut>=stop || stop>=limit || integer(next.line,"end")!=stop ||
     integer(next.line,"start")!=cut)return;
  const I slTail=sl-1,skew=2*slTail,pad=guard+skew;
  const I firstClosing=field(q.home,"page_consumer_node");
  if(firstClosing<0 || firstClosing>=I(planner.nodes.size()))return;
  const auto &projection=planner.nodes[firstClosing];
  if(projection.inputs.size()!=2 || projection.inputs.front().external())return;
  std::map<std::string,I> names;
  for(auto key:projection.inputs.front().refs.producers()) {
    if(key.first<0 || key.first>=firstClosing || key.second!=0)return;
    const auto &node=planner.nodes[key.first];
    if(node.gatheredFifo && node.mirroredJoin && !node.deviceTaskDrain)
      names.emplace(node.name,key.first);
  }
  if(names.empty())return;
  // Re-read all times after the earlier joins. The old Page::stop/ready
  // and release belong to the uncompressed schedule.
  I release=begin,ready=stop,readEnd=limit;
  const I activation=integer(q.tiles.front(),"activation_stream");
  std::set<I> reserved;
  std::vector<Op> closingReads;
  std::map<Op,Op> owners;
  std::vector<Op> captures;
  for(auto &op:s.function.front()) {
    if(auto line=llvm::dyn_cast<Line>(op)) {
      if(integer(&op,"start")<begin || integer(&op,"end")>cut ||
         !names.count(line.getName().str()))continue;
      Op prev=op.getPrevNode();
      while(prev && llvm::isa<Mem>(prev))prev=prev->getPrevNode();
      if(prev && llvm::isa<fc::schedule::SxmOp>(prev) &&
         llvm::is_contained(p.fifos,prev)) {
        owners.emplace(prev,&op);
        captures.push_back(&op);
      }
      continue;
    }
    if(!op.hasAttr("cycle"))continue;
    const I t=at(&op);
    if(t<begin || t>=limit)continue;
    if(t<cut) {
      if(llvm::isa<Tile>(op)) {
        const I done=compute(&op)+integer(&op,"tokens")+fc::matmul::backend_offset();
        const I loaded=t+integer(&op,"load_offset")+word+I(ftlpu::rtl::Config::dequant_stages);
        release=std::max(release,std::max(done,loaded)+3*slTail+guard);
      } else if(!llvm::isa<Mem,fc::schedule::SxmOp>(op))return;
      continue;
    }
    if(t<stop)return;
    if(llvm::isa<Tile>(op)) {
      auto params=op.getAttrOfType<mlir::DenseI32ArrayAttr>("parameter_streams");
      if(!params || op.hasAttr("weight_format") ||
         integer(&op,"activation_stream")!=activation)return;
      for(I sr:params.asArrayRef())reserved.insert(sr%lanes);
      for(auto key:{"activation_stream","weight_stream","result_stream"}) {
        const I first=integer(&op,key);
        for(I i=0;i<(llvm::StringRef(key)=="result_stream"?4:2);++i)
          reserved.insert((first+i)%lanes);
      }
      continue;
    }
    auto m=llvm::dyn_cast<Mem>(op);
    if(!m || integer(&op,"group_count")!=1 || integer(&op,"wave_count")!=1)return;
    if(m.getOpcode()!="read")readEnd=std::min(readEnd,t);
    else closingReads.push_back(&op);
    if(op.hasAttr("weight_ready_cycle"))ready=std::max(ready,integer(&op,"weight_ready_cycle"));
    reserved.insert(m.getPackedStream()%lanes);
  }
  if(captures.empty() || release>=cut || ready>=readEnd)return;
  llvm::sort(captures,[&](Op a,Op b){return integer(a,"start")>integer(b,"start");});
  using Key=std::tuple<I,I,I>;
  auto queue=[](Op m)->Key {
    return {integer(m,"hemisphere"),integer(m,"slice"),integer(m,"bank")};
  };
  std::set<Op> moved,best;
  std::vector<Op> transfers;
  I bestSave=0,bestDelay=0,tail=0,deadline=readEnd;
  for(Op tl:captures) {
    const I head=integer(tl,"start"),end=integer(tl,"end");
    if(head<begin || end<=head || end>cut || (tail && end>=tail))break;
    tail=std::max(tail,end);
    moved.insert(tl);
    std::set<std::pair<I,I>> outputs;
    I inputs=0;
    bool valid=true;
    Op op=tl->getPrevNode();
    while(op && llvm::isa<Mem>(op)) {
      auto m=llvm::cast<Mem>(op);
      auto [h,id,bank]=queue(op);
      const I sr=m.getPackedStream(),stride=integer(op,"address_stride");
      if(!llvm::is_contained(p.mem,op) || op->hasAttr("delay3") ||
         op->hasAttr("address_binding") || op->hasAttr("weight_page") ||
         integer(op,"group_count")!=1 || integer(op,"wave_count")!=1 ||
         m.getRepeatInterval()!=1 || at(op)<head || finish(op)>end ||
         reserved.count(sr%lanes) || llvm::is_contained(slices(q.home),id) ||
         llvm::is_contained(slices(next.home),id)) {valid=false;break;}
      if(m.getOpcode()=="read") {
        if(stride<0 || stride>1){valid=false;break;}
        inputs+=m.getRepeatCount();
      } else {
        if((m.getOpcode()!="write_tap" && m.getOpcode()!="write") ||
           m.getRepeatCount()!=word || stride!=1 ||
           !outputs.emplace(h,id).second || finish(op)+slTail>end){valid=false;break;}
        // Both byte planes on each side need a real matching operand in
        // the first closing page. No partial overlap or earlier alias.
        bool found=false;
        for(Op read:closingReads)if(queue(read)==queue(op)) {
          const I lo=integer(read,"address"),base=integer(op,"address");
          const I step=integer(read,"address_stride");
          auto r=llvm::cast<Mem>(read);
          if(step<0){valid=false;break;}
          if(lo>=base+word || lo+(I(r.getRepeatCount())-1)*step<base)continue;
          if(r.getOpcode()!="read" || r.getPackedStream()<activation ||
             r.getPackedStream()>=activation+2 || lo!=base || step!=1 ||
             r.getRepeatCount()!=word || r.getRepeatInterval()!=1 ||
             !read->hasAttr("delay3")){valid=false;break;}
          deadline=std::min(deadline,at(read));
          found=true;
        }
        if(!found || !valid){valid=false;break;}
      }
      moved.insert(op);
      transfers.push_back(op);
      op=op->getPrevNode();
    }
    if(!valid || inputs!=2*word || outputs.size()!=4 || !op ||
       !owners.count(op) || owners.at(op)!=tl || at(op)<head ||
       at(op)+ftlpu::sxm_fifo::first_output_cycle(word,sl)+word+slTail>end)break;
    moved.insert(op);
    // Everything left on the opening side must have drained by the
    // new guard. An older capture may still be returning while the
    // original next FIFO starts, so check its entire route too.
    I drain=release;
    for(Op fifo:p.fifos)if(!moved.count(fifo))
      drain=std::max<I>(drain,at(fifo)+ftlpu::sxm_fifo::first_output_cycle(word,sl)+
                             word+slTail+guard);
    for(Op m:p.mem)if(!moved.count(m)) {
      drain=std::max<I>(drain,finish(m)+(m->hasAttr("delay3")?3*slTail:slTail)+guard);
      for(Op packet:transfers)if(queue(m)==queue(packet) && finish(m)>at(packet)) {
        // Preserve all original producer and anti-dependences. Same
        // queue, disjoint words can retire before the displaced packet.
        auto a=llvm::cast<Mem>(m),b=llvm::cast<Mem>(packet);
        if(a.getOpcode()=="read" && b.getOpcode()=="read")continue;
        const I x=integer(m,"address"),y=integer(packet,"address");
        const I dx=integer(m,"address_stride"),dy=integer(packet,"address_stride");
        if(integer(m,"group_count")!=1 || integer(m,"wave_count")!=1 || dx<0 ||
           (x+(I(a.getRepeatCount())-1)*dx>=y && y+(I(b.getRepeatCount())-1)*dy>=x))
          valid=false;
      }
    }
    if(!valid || drain+bestSave>=cut)continue;
    // Solve the earliest free issue offset on both real banks. Equal
    // relative offsets preserve all FIFO stream, tap and refill phases.
    // A closing read may be skewed relative to the ordinary captures.
    I shift=ready+guard-head;
    while(tail+shift+guard<=deadline) {
      const I before=shift;
      for(Op packet:transfers)for(Op read:closingReads)if(queue(packet)==queue(read)) {
        if(at(packet)+shift<finish(read)+pad && finish(packet)+shift+pad>at(read))
          shift=std::max<I>(shift,finish(read)+pad-at(packet));
      }
      if(shift==before)break;
    }
    if(tail+shift+guard>deadline)continue;
    bestSave=cut-drain;
    bestDelay=shift-bestSave;
    best=moved;
  }
  if(bestSave<=0 || bestDelay<=0)return;
  auto shift=[&](I t){return t>=cut?t-bestSave:t;};
  std::map<I,std::pair<I,I>> postponed;
  for(auto &op:s.function.front()) {
    if(auto tl=llvm::dyn_cast<Line>(op)) {
      const I a=integer(&op,"start"),b=integer(&op,"end");
      if(best.count(&op)) {
        const I id=names.at(tl.getName().str());
        postponed.emplace(id,std::make_pair(a,b));
        s.set(&op,"start",a+bestDelay);
        s.set(&op,"end",b+bestDelay);
      } else {
        s.set(&op,"start",shift(a));
        s.set(&op,"end",shift(b));
      }
    } else if(op.hasAttr("cycle")) {
      if(op.hasAttr("weight_ready_cycle"))
        s.set(&op,"weight_ready_cycle",shift(integer(&op,"weight_ready_cycle")));
      s.set(&op,"cycle",best.count(&op)?at(&op)+bestDelay:shift(at(&op)));
    }
  }
  for(auto records:{&nodeRanges,&physicalPlacements,&s.transportDomains})
    for(auto &r:*records)if(auto obj=r.getAsObject()) {
      auto found=postponed.find(obj->getInteger("node").value_or(-1));
      for(auto key:{"start","end","nominal_start","nominal_end","serial_start"})
        if(auto t=obj->getInteger(key)) {
          const bool deferred=found!=postponed.end() &&
              found->second.first<=*t && *t<=found->second.second;
          (*obj)[key]=deferred?*t+bestDelay:shift(*t);
        }
    }
  for(auto [node,range]:postponed)
    physicalPlacements.push_back(J{{"node",node},{"role","closing_word_capture"},
        {"start",range.first+bestDelay},{"end",range.second+bestDelay}});
  s.cursor-=bestSave;
};
retireClosingCaptures();
