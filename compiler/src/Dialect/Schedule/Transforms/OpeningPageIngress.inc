// An all-of for the first two independent full openings. The only thing
// allowed to outlive the new boundary is a read-only WS train. In particular
// a raw head can follow the second opening, but must not straddle the join.
// pairPageIngress also checks both leases and the actual MEM/SR routes.
const auto pairOpeningIngress=[&](size_t i,I &advance) {
  if(prefix || closingWave==pages.size() || outputDepth<2 ||
     i!=closingWave-outputDepth+1 || i+1>=pages.size())return false;
  const auto &p=pages[i-1],&q=pages[i];
  if(!p.home.get("paired_w8_stripes") || !q.home.get("paired_w8_stripes") ||
     slices(p.home)!=slices(q.home) ||
     field(p.home,"instruction_count")!=field(q.home,"instruction_count") ||
     p.stop>=p.ready || q.stop>=q.ready || p.release>q.begin ||
     q.release>pages[i+1].begin)return false;
  auto load=[&](Op op){return at(op)+integer(op,"load_offset");};
  auto buffer=[](Op op){return op->getAttrOfType<mlir::BoolAttr>("buffer");};
  std::vector<std::vector<Op>> left(outputUnits),right(outputUnits);
  std::vector<Op> direct;
  for(auto *page:{&p,&q}) {
    for(auto op:page->tiles) {
      const I u=integer(op,"unit_id");
      const auto bf=op->getAttrOfType<mlir::BoolAttr>("bf16_output");
      if(!bf || u<0 || u>=outputUnits || !buffer(op) || at(op)<page->stop)return false;
      if(backend(op)=="direct_out") {
        if(page==&p || !bf.getValue() || !op->hasAttr("weight_format"))return false;
        direct.push_back(op);
        continue;
      }
      if(op->hasAttr("weight_format") || bf.getValue() ||
         integer(op,"accumulator_row")!=(page==&p?0:word) ||
         integer(op,"tokens")!=word || integer(op,"load_offset")!=WS::loadOffset)
        return false;
      (page==&p?left:right)[u].push_back(op);
    }
  }
  const I skew=2*(sl-1),margin=guard+skew;
  I limit=advance,lastCompute=0;
  for(I u=0;u<outputUnits;++u) {
    auto &a=left[u],&b=right[u];
    if(a.size()<2 || a.size()!=left.front().size() || a.size()!=b.size())return false;
    for(auto *train:{&a,&b}) {
      llvm::sort(*train,[&](Op x,Op y){return compute(x)<compute(y);});
      for(size_t k=0;k<train->size();++k) {
        auto op=(*train)[k];
        if(backend(op)!=(k?"acc_store":"store") ||
           load(op)+word>compute(op) ||
           (k && (buffer(op)==buffer((*train)[k-1]) ||
                  compute((*train)[k-1])+word>compute(op))))return false;
      }
    }
    auto prev=a[a.size()-2],tail=a.back(),first=b.front();
    if(buffer(tail)==buffer(first) || buffer(prev)!=buffer(first) ||
       compute(tail)+word>q.begin || compute(b.back())+word>pages[i+1].begin ||
       integer(tail,"activation_stream")!=integer(first,"activation_stream") ||
       integer(tail,"weight_stream")!=integer(first,"weight_stream"))return false;
    // Keep the old buffer through its last Compute. Protect both Loads
    // against the dequant pipeline and the two distinct ACC contexts
    // through the last Backend. Neither Compute is retimed within its page.
    const I done=compute(tail)+word;
    lastCompute=std::max(lastCompute,done);
    limit=std::min<I>({limit,load(first)-compute(prev)-word-margin,
        load(first)-load(tail)-word-I(ftlpu::rtl::Config::dequant_stages)-margin,
        load(b[1])-done-margin,compute(first)-done-fc::matmul::backend_offset()-guard});
  }
  for(auto op:direct) {
    const I u=integer(op,"unit_id");
    if(compute(op)<compute(right[u].back())+word ||
       compute(op)+integer(op,"tokens")+fc::matmul::backend_offset()>pages[i+1].begin)
      return false;
    limit=std::min(limit,at(op)-lastCompute-margin);
  }
  for(auto frame:q.frames)limit=std::min(limit,at(frame)-lastCompute-margin);
  if(limit<=0)return false;
  advance=limit;
  return true;
};
