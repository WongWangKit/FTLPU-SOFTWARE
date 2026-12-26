// Join two fully identified closing pages or the final independent
// K chain. Keep the opening wave and its resident attention jobs intact.
// The common bank, queue, flight and lease checks in pairPageIngress
// apply after this per-unit proof and before either page can be changed.
const I outputDepth=s.target.throughput().mxm_accumulator_blocks;
const I outputUnits=perSide*s.target.memory().hemispheres;
I lastOpeningWidth=outputUnits;
const auto closingWave=[&]() -> size_t {
  // The physical stage has no Plan attributes. Recover the grouped wave
  // from all actual Stores and AccOuts on the independent ACC contexts.
  if(outputDepth<2 || outputUnits<2 || I(pages.size())<2*outputDepth+2)return pages.size();
  const size_t first=pages.size()-2*outputDepth-2;
  for(I j=0;j<2*outputDepth;++j) {
    std::set<I> units,active;
    for(auto op:pages[first+j].tiles) {
      if(backend(op)=="direct_out" && j<outputDepth)continue;
      const I u=integer(op,"unit_id");
      if(u<0 || u>=outputUnits || integer(op,"accumulator_row")!=(j%outputDepth)*word ||
         integer(op,"tokens")!=word || op->hasAttr("weight_format"))return pages.size();
      active.insert(u);
      if(backend(op)!="acc_store" &&
         (backend(op)!=(j<outputDepth?"store":"acc_out") ||
          !units.insert(u).second))return pages.size();
    }
    if(j==outputDepth-1 && units.size()==1 && units.count(0))lastOpeningWidth=1;
    const I width=j%outputDepth==outputDepth-1?lastOpeningWidth:outputUnits;
    if(active!=units || I(units.size())!=width || !units.count(0))return pages.size();
  }
  if(lastOpeningWidth==1)for(size_t k=pages.size()-2;k<pages.size();++k) {
    std::set<I> units;
    for(auto tile:pages[k].tiles) {
      const I u=integer(tile,"unit_id");
      if(u<0 || u>=outputUnits || integer(tile,"accumulator_row")!=0 ||
         tile->hasAttr("weight_format") || integer(tile,"tokens")!=word)return pages.size();
      if(backend(tile)!="acc_store" &&
         (backend(tile)!=(k+1==pages.size()?"acc_out":"store") ||
          !units.insert(u).second))return pages.size();
    }
    if(I(units.size())!=outputUnits)return pages.size();
  }
  return first+outputDepth;
}();
const auto pairOutputIngress=[&](size_t i,I &advance) {
  if(i<=closingWave)return false;
  const auto &p=pages[i-1],&q=pages[i];
  if(!p.frames.empty() || !q.frames.empty() || !p.fifos.empty() || !q.fifos.empty())
    return false;
  const bool independent=i+1==pages.size();
  const I units=independent && lastOpeningWidth==outputUnits?1:outputUnits;
  const I nextUnits=i==closingWave+outputDepth-1?lastOpeningWidth:units;
  const I firstBase=integer(p.tiles.front(),"accumulator_row");
  const I nextBase=integer(q.tiles.front(),"accumulator_row");
  if(firstBase<0 || firstBase%word || nextBase!=firstBase+(independent?0:word))return false;
  I limit=advance;
  std::vector<Op> tails(units);
  for(bool second:{false,true}) {
    const auto &page=second?q:p;
    const I base=second?nextBase:firstBase;
    const I width=second?nextUnits:units;
    std::vector<std::vector<Op>> trains(width);
    for(auto tile:page.tiles) {
      auto bf=tile->getAttrOfType<mlir::BoolAttr>("bf16_output");
      const I u=integer(tile,"unit_id");
      if(!bf || bf.getValue() || u<0 || u>=width || tile->hasAttr("weight_format") ||
         integer(tile,"tokens")!=word || integer(tile,"accumulator_row")!=base ||
         integer(tile,"load_offset")!=WS::loadOffset)return false;
      trains[u].push_back(tile);
    }
    for(I u=0;u<width;++u) {
      auto &train=trains[u];
      if(train.size()<2 || train.size()*width!=page.tiles.size())return false;
      llvm::sort(train,[&](Op a,Op b){return compute(a)<compute(b);});
      auto buffer=[](Op op){return op->getAttrOfType<mlir::BoolAttr>("buffer");};
      for(size_t k=0;k<train.size();++k) {
        const bool open=independent && !second;
        const auto mode=open && !k?"store":
                        !open && k+1==train.size()?"acc_out":"acc_store";
        if(backend(train[k])!=mode || !buffer(train[k]) ||
           (k && (compute(train[k])<compute(train[k-1])+word ||
                  buffer(train[k])==buffer(train[k-1]))))return false;
      }
      if(!second) {
        const auto tail=train.back(),prior=train[train.size()-2];
        // Only the last activation and result move with the second
        // page. The entire Load finishes on the first side of the cut.
        if(compute(tail)<q.stop || compute(prior)+word>q.begin)return false;
        tails[u]=tail;
        if(u>=nextUnits && compute(tail)+word+fc::matmul::backend_offset()>pages[i+1].begin)
          return false;
        limit=std::min<I>({limit,integer(tail,"compute_offset")-WS::computeOffset(word)-1,
                           compute(tail)-compute(prior)-word-2});
      } else {
        const auto prev=tails[u],first=train.front();
        if(buffer(prev)==buffer(first) || compute(prev)+word>compute(first) ||
           integer(prev,"activation_stream")!=integer(first,"activation_stream"))return false;
      }
    }
  }
  advance=limit;
  return true;
};
