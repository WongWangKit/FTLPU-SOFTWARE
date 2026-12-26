// Only after the resident-head packing decision: if the final opening
// page has no direct products, its last loaded panel survives the stop.
// Keep every Load, all head work and the earlier ACC operations in
// their original epoch. Only the final activation on each participating
// side and its consumers may cross. Ineligible cuts keep the original.
auto retainOpeningPanel=[&]() {
  using Config=ftlpu::rtl::Config;
  if(closingWave==pages.size() || !closingWave || closingWave+1>=pages.size() ||
     Config::accumulator_banks!=2 || !(Config::read_to_write%2) || word%2)return;
  const auto &p=pages[closingWave-1],&q=pages[closingWave];
  if(!p.eligible || !q.eligible || !p.frames.empty() || !q.frames.empty() ||
     !q.fifos.empty() || p.tiles.empty() || q.tiles.empty() ||
     llvm::any_of(p.tiles,[&](Op op){return op->hasAttr("weight_format");}))return;
  const I start=integer(p.line,"end"),cut=integer(q.line,"start"),stop=integer(q.line,"end");
  if(start>=cut || cut>=stop || p.reads.empty() || q.reads.empty())return;
  const I producer=field(p.home,"page_consumer_node");
  // No change to the overlap frontier. In particular this is not a
  // general-purpose cut through a mixed VXM or DirectOut interval.
  bool opening=false;
  for(const auto &entry:physicalPlacements)if(const auto *obj=entry.getAsObject())
    if(obj->getInteger("node")==producer &&
       obj->getString("role").value_or("")=="output_accumulation_epoch" &&
       obj->getInteger("start")==start && obj->getInteger("end")==cut)opening=true;
  if(!opening)return;
  const I units=lastOpeningWidth;
  const I sides=(units+perSide-1)/perSide;
  const I lead=WS::computeOffset(word);
  const I dequant=I(Config::dequant_stages);
  const I reuse=lead+1+word+1-WS::loadOffset-dequant;
  const I period=std::max<I>(word,2*((reuse+3)/4));
  I tail=-1,first=-1,drain=start;
  std::set<Op> retained;
  auto buffer=[](Op op){return op->getAttrOfType<mlir::BoolAttr>("buffer");};
  for(I u=0;u<units;++u) {
    std::vector<Op> old,fresh;
    for(bool next:{false,true}) {
      auto &train=next?fresh:old;
      for(Op tile:(next?q.tiles:p.tiles)) {
        if(integer(tile,"unit_id")!=u)continue;
        if(tile->hasAttr("weight_format") || integer(tile,"tokens")!=word ||
           integer(tile,"load_offset")!=WS::loadOffset || !buffer(tile) ||
           integer(tile,"activation_stream")!=integer(p.tiles.front(),"activation_stream") ||
           integer(tile,"accumulator_row")!=(next?0:(outputDepth-1)*word))return;
        train.push_back(tile);
      }
      if(train.size()<2)return;
      llvm::sort(train,[&](Op a,Op b){return compute(a)<compute(b);});
    }
    auto last=old.back();
    if(backend(last)!="acc_store" || backend(fresh.front())!="acc_store" ||
       buffer(last)==buffer(fresh.front()) || buffer(last)!=buffer(fresh[1]) ||
       buffer(last)==buffer(old[old.size()-2]) ||
       (tail>=0 && tail!=compute(last)) || (first>=0 && first!=compute(fresh.front())))return;
    tail=compute(last);
    first=compute(fresh.front());
    retained.insert(last);
    for(auto tile:old) {
      drain=std::max<I>(drain,at(tile)+WS::loadOffset+word+dequant);
      if(tile!=last)drain=std::max<I>(drain,compute(tile)+word+fc::matmul::backend_offset());
    }
    // The second reload is the first overwrite of the retained buffer.
    if(at(fresh.front())<=stop || first-period<=stop ||
       at(fresh[1])+WS::loadOffset+dequant<first-period+word)return;
  }
  if(I(retained.size())!=units || tail+word+fc::matmul::backend_offset()>cut)return;
  for(Op fifo:p.fifos)
    drain=std::max<I>(drain,at(fifo)+ftlpu::sxm_fifo::first_output_cycle(word,sl)+word+sl-1+guard);
  const I act=integer(p.tiles.front(),"activation_stream");
  auto activation=[&](Op op,I stamp) {
    auto m=llvm::cast<Mem>(op);
    auto skew=op->getAttrOfType<mlir::BoolAttr>("delay3");
    return m.getOpcode()=="read" && skew && skew.getValue() &&
           !op->hasAttr("address_binding") && !op->hasAttr("outer_group_size") &&
           integer(op,"group_count")==1 && integer(op,"wave_count")==1 &&
           m.getRepeatCount()==word && m.getRepeatInterval()==1 &&
           integer(op,"address_stride")==1 &&
           at(op)+WS::hop(m.getSlice())==stamp;
  };
  std::map<std::pair<I,I>,Op> inputs,successors;
  for(Op op:p.mem) {
    auto m=llvm::cast<Mem>(op);
    const I sr=m.getPackedStream();
    if(sr>=act && sr<act+2 && activation(op,tail)) {
      if(m.getHemisphere()>=sides ||
         !inputs.emplace(std::make_pair(m.getHemisphere(),sr),op).second)return;
    } else {
      if(m.getOpcode()!="read" && finish(op)+guard>tail)return;
      drain=std::max(drain,finish(op));
    }
  }
  const I saved=cut-drain;
  if(saved<=0 || drain<tail || first-period-saved<=tail ||
     I(inputs.size())!=2*sides)return;
  const I delay=first-period-saved-tail;
  const I head=first-period;
  // Check the new operand against the real MEM queue, including another
  // byte from the same side or a scale. At the MXM boundary both reads
  // incur exactly +3*SL, so their separation is independent of the lane.
  for(Op op:q.mem) {
    if(at(op)>=head+word+guard+2*(sl-1))continue;
    auto m=llvm::cast<Mem>(op);
    const I sr=m.getPackedStream();
    if(sr>=act && sr<act+2 && m.getHemisphere()<sides) {
      if(!activation(op,first) ||
         !successors.emplace(std::make_pair(m.getHemisphere(),sr),op).second)return;
    }
    for(const auto &[port,old]:inputs) {
      auto a=llvm::cast<Mem>(old);
      if(at(old)+delay+saved<=stop || dynamicPageSlices.count(a.getSlice()))return;
      if(port.first!=m.getHemisphere()) {
        if(sr==lanes+port.second)return;
        continue;
      }
      if(m.getSlice()==a.getSlice() && integer(op,"bank")==integer(old,"bank") &&
         at(op)<head-WS::hop(a.getSlice())+word+guard+2*(sl-1))return;
    }
  }
  if(inputs.size()!=successors.size())return;
  for(const auto &[port,op]:inputs)if(!successors.count(port))return;
  Op span=nullptr;
  for(auto &op:s.function.front())if(auto tl=llvm::dyn_cast<Line>(op))
    if(tl.getName().ends_with(".linear_projection") &&
       integer(&op,"start")==start && integer(&op,"end")==cut) {
      if(span)return;
      span=&op;
    }
  if(!span)return;
  // Commit only after the complete proof. The opening admission interval
  // ends at the new cut; the owner projection ends at its delayed return.
  auto shift=[&](I t){return t>=cut?t-saved:t;};
  for(auto &op:s.function.front()) {
    if(llvm::isa<Line>(op)) {
      s.set(&op,"start",shift(integer(&op,"start")));
      I end=integer(&op,"end");
      s.set(&op,"end",&op==span?end+delay:shift(end));
    } else if(op.hasAttr("cycle")) {
      if(retained.count(&op))s.set(&op,"compute_offset",integer(&op,"compute_offset")+delay);
      if(op.hasAttr("weight_ready_cycle"))
        s.set(&op,"weight_ready_cycle",shift(integer(&op,"weight_ready_cycle")));
      if(at(&op)>=cut)s.set(&op,"cycle",shift(at(&op)));
    }
  }
  for(const auto &[port,op]:inputs)s.set(op,"cycle",at(op)+delay);
  for(auto records:{&nodeRanges,&physicalPlacements,&s.transportDomains})
    for(auto &r:*records)if(auto obj=r.getAsObject()) {
      const bool owner=obj->getInteger("node")==producer &&
          obj->getString("role").value_or("")!="output_accumulation_epoch";
      for(auto key:{"start","end","nominal_start","nominal_end","serial_start"})
        if(auto t=obj->getInteger(key)) {
          const bool last=llvm::StringRef(key)=="nominal_end" || llvm::StringRef(key)=="end";
          (*obj)[key]=owner && last && *t>tail?*t+delay:shift(*t);
        }
    }
  s.cursor-=saved;
};
retainOpeningPanel();
