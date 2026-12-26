// Reserve a third, short page in the unused rows of the first bank.
// Its lease covers the entire ACC chain even if the scheduler ultimately
// keeps the third rendezvous separate. Do this before binding any MEM
// instructions, using the same slot planner as the normal ping-pong path.
#if defined(FTLPU_EXPERIMENTAL_PAGE_HOLD) && defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS)
if(!selected && !resident && weightGroup<0 && operand==1 && lastConsumer==ni &&
   p.columnQK && p.groupedOutputPipeline && p.splitMxmResults && bankCount==2 &&
   count==weightPolicy.slice_count && node.in.size()==2 && node.inputs.size()==2 &&
   node.inputs.front().external() && node.inputs.front().dtype=="bf16") {
  auto tryTailSlot=[&]() {
    auto reduction=[&](I id)->mlir::DictionaryAttr {
      auto &n=p.nodes[id];
      if(!n.function || n.in.size()!=2 || n.inputs.size()!=2 ||
         n.residentWaveHead>=0 || n.projectionWeightGroup>=0 ||
         !n.inputs.front().external() || !n.inputs.back().external() ||
         n.inputs.front().dtype!="bf16" || n.inputs.back().dtype!="i8" ||
         text(n.in[1],"kind")!="w8a16_mxm_weight_striped")return {};
      auto tasks=n.function.getOps<fc::tensor::ProjectionTaskOp>();
      if(!llvm::hasSingleElement(tasks))return {};
      auto cfg=(*tasks.begin()).getConfig();
      if(!cfg.contains("paired_w8_stripes"))return {};
      return cfg.getAs<mlir::DictionaryAttr>("acc_reduction");
    };
    auto tail=reduction(ni);
    if(!tail || !tail.get("chain"))return;
    const I k=field(tail,"first_k"),total=field(tail,"total_k");
    if(k<=0 || k>=total || total-k!=node.inputs[1].shape.front())return;
    // Vector consumers and captures may be interleaved with the three
    // projections. Follow the prior physical weights, not node offsets.
    V prefix;
    for(I j=ni-1;j>=0 && prefix.size()<2;--j)
      if(llvm::any_of(p.nodes[j].in,[&](auto h){
        return text(h,"kind")=="w8a16_mxm_weight_striped";
      }))prefix.push_back(j);
    if(prefix.size()!=2)return;
    const I head=prefix.back(),middle=prefix.front();
    auto a=reduction(head),b=reduction(middle);
    if(!a || !b || a.get("chain")!=tail.get("chain") || b.get("chain")!=tail.get("chain") ||
       field(a,"first_k")!=0 || field(a,"total_k")!=total || field(b,"total_k")!=total ||
       field(b,"first_k")!=p.nodes[head].inputs[1].shape.front() ||
       k!=field(b,"first_k")+p.nodes[middle].inputs[1].shape.front())return;
    auto first=p.nodes[head].in[1],second=p.nodes[middle].in[1];
    const I bank=field(first,"bank"),used=field(first,"instruction_count");
    if(bank!=nextSlot || bank==field(second,"bank") || used<=0 || rows<=0 ||
       field(first,"base_row")!=weightPolicy.base_row || slices(first)!=group ||
       slices(second)!=group || used+rows>weightPolicy.rows ||
       field(second,"page_release_before_node")>head)return;
    fc::target::weight_pages::Slot extra{bank,0,1,weightPolicy.base_row+used,rows};
    const auto freeAt=slots.earliestReuse(extra,0);
    if(!freeAt || *freeAt>head)return;
    for(I j=head;j<=ni;++j)for(auto workspace:p.nodes[j].workspaces)
      if(field(workspace,"bank")==bank && field(workspace,"base_row")<extra.base_row+rows &&
         extra.base_row<field(workspace,"base_row")+field(workspace,"instruction_count") &&
         llvm::any_of(slices(workspace),[&](I slice){return contains(group,slice);}))return;
    if(!slots.reserve(extra,{head,ni+1}))return;
    selected=extra;
    release=*freeAt;
  };
  tryTailSlot();
}
#endif
