void planPlanarRotary(I ni) {
  auto &node=planner.nodes[ni];const auto &value=node.inputs[0];
  const I rows=value.shape[0],blocks=value.shape[1]/32;
  std::vector<mlir::DictionaryAttr> busy;
  auto &words=rotaryWords[ni];
  for(I block=0;block<blocks;++block)for(I row=0;row<rows;++row) {
    const I at=row*value.shape[1]+block*32;const auto ref=value.refs.at(at);
    auto p=cache.at({ref.node,ref.output});
    const auto &shape=planner.nodes[ref.node].outputs[ref.output].shape;
    const bool attentionContext=p.get("dense_attention_role") &&
        (text(p,"dense_attention_role")=="flash_context" || text(p,"dense_attention_role")=="context");
    bool valid=shape.size()==2 && shape[1]%32==0 && ref.index%32==0 &&
        (attentionContext || (slices(p).size()==2 && !p.get("storage_shape")));
    for(I lane=0;valid && lane<32;++lane) {
      const auto r=value.refs[at+lane];valid=r.node==ref.node && r.output==ref.output && r.index==ref.index+lane;
    }
    if(!valid)throw std::runtime_error("planar rotary requires contiguous BF16 producer words");
    const I column=ref.index%shape[1];I side,address;
    if(attentionContext) {
      const auto mapped=densePhysical(p,shape,ref.index);
      for(I lane=0;lane<32;++lane) {
        const auto element=densePhysical(p,shape,ref.index+lane);
        if(element.home!=mapped.home || element.index!=mapped.index+lane)
          throw std::runtime_error("Flash-to-RoPE requires whole contiguous producer words");
      }
      if(mapped.index%32)throw std::runtime_error("unaligned Flash-to-RoPE source");
      p=mapped.home;side=text(p,"hemisphere")=="both"?block%2:I(text(p,"hemisphere")=="west");
      address=field(p,"base_row")+mapped.index/32;
    } else if(text(p,"kind")=="fp16_hemisphere_pair_planar") {
      side=column/32%2;address=field(p,"base_row")+(column/64)*shape[0]+ref.index/shape[1];
    } else if(text(p,"kind")=="fp16_pair_planar") {
      side=text(p,"hemisphere")=="both"?block%2:I(text(p,"hemisphere")=="west");
      address=field(p,"base_row")+(column/32)*shape[0]+ref.index/shape[1];
    } else throw std::runtime_error("unsupported native planar rotary input layout");
    p=s.change(p,J{{"kind","fp16_pair_planar"},{"hemisphere",side?"west":"east"}});
    words.push_back({p,address,side});if(!llvm::is_contained(busy,p))busy.push_back(p);
  }
  const auto coefRef=node.inputs[1].refs.front();
  auto coefficient=cache.at({coefRef.node,coefRef.output});busy.push_back(coefficient);
  node.in={coefficient};
  node.accessPlans.push_back(J{{"operand",0},{"strategy","rotary_native_producer_addresses"},
      {"vectors",blocks*rows},{"copied_vectors",0}});
  const auto readQueues=busy;
  for(I block=0;block<blocks;++block) {
    const I side=words[block*rows].side;
    for(I row=0;row<rows;++row)if(words[block*rows+row].side!=side)
      throw std::runtime_error("rotary word must retain one hemisphere across its token tile");
    // During tile overlap, final SXM writes also coexist with producer and
    // coefficient reads. Separate ICU queues, not merely row ranges.
    const Key result{ni,block};
    if (oppositeRotaryDrains.count(result))
      constrainedHomes[result]={"fp16_pair_planar",side?"east":"west"};
    auto excluded=rotaryTileOverlap()?readQueues:std::vector<mlir::DictionaryAttr>{};
    reserveProjectionReaders(result,excluded);
    node.out.push_back(allocate(result,node.outputs[block],side?"east":"west",1,{},excluded));
    busy.push_back(node.out.back());
  }
  Tensor scratch;scratch.shape={rotaryTileOverlap()?32:blocks*32,32};scratch.dtype="bf16";
  if(rotaryTileOverlap()) {
    // X_A, X_B, Y_A, Y_B: one 32x32 BF16 tile in each hemisphere.
    for(I slot=0;slot<4;++slot) {
      const Key key{ni,-1-slot};last[key]=ni;
      auto p=allocate(key,scratch,"both",1,{},busy);
      node.workspaces.push_back(p);busy.push_back(p);
    }
    return;
  }
  last[{ni,-1}]=last[{ni,-2}]=ni;
  auto x=allocate({ni,-1},scratch,"both",1,{},busy);busy.push_back(x);
  auto y=allocate({ni,-2},scratch,"both",1,{},busy);
  node.workspaces={x,y};
}
