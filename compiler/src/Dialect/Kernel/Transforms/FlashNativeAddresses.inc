// Included in Linker. Resolve whole BF16 words before schedule emission.
// The descriptor is a compiler access plan, not a new ICU/FU instruction.
bool planFlashQueryAddresses(I ni, I operand) {
  auto &node=planner.nodes[ni];
  if(operand!=0 || node.inputSlots[operand].size()!=1 ||
      !llvm::isa<fc::kernel::AttentionCoreOp>(node.inputSlots[operand][0].op))return false;
  const auto destination=node.in[operand];
  if(!destination.get("dense_attention_role") || text(destination,"dense_attention_role")!="flash_query")return false;
  const auto &value=node.inputs[operand];
  if(value.dtype!="bf16" || value.shape.size()!=2 || value.shape[0]!=32 ||
      value.shape[1]%32 || I(value.refs.size())!=value.size())return false;
  struct Word { mlir::DictionaryAttr home; I row; };
  std::map<std::pair<I,I>,Word> words;
  for(I at=0;at<value.size();at+=32) {
    auto ref=value.refs[at];
    auto found=cache.find({ref.node,ref.output});
    if(ref.node<0 || found==cache.end())return false;
    auto home=found->second;
    const auto &producer=planner.nodes[ref.node].outputs[ref.output];
    const auto kind=text(home,"kind");
    const bool paired=kind=="fp16_hemisphere_pair_planar";
    if(producer.dtype!="bf16" || producer.shape.size()!=2 ||
        (kind!="fp16_pair_planar" && !paired) || slices(home).size()!=2 ||
        home.get("dense_attention_role") || home.get("storage_shape") ||
        home.get("storage_offset") || home.get("planar_read") ||
        field(home,"bank_tile_rows") || field(home,"address_stride")!=1 ||
        ref.index<0 || ref.index+32>producer.size() || ref.index%32 ||
        producer.shape[1]%(paired?64:32))return false;
    for(I lane=0;lane<32;++lane) {
      auto next=value.refs[at+lane];
      if(next.node!=ref.node || next.output!=ref.output || next.index!=ref.index+lane)return false;
    }
    auto dest=densePhysical(destination,value.shape,at);
    const I side=text(dest.home,"hemisphere")=="west";
    const I column=ref.index%producer.shape[1],token=ref.index/producer.shape[1];
    I sourceSide=side;
    if(paired) {
      if(text(home,"hemisphere")!="both")return false;
      sourceSide=(column/32)%2;
    } else if(text(home,"hemisphere")!="both")sourceSide=text(home,"hemisphere")=="west";
    const I row=column/(paired?64:32)*producer.shape[0]+token;
    home=s.change(home,J{{"kind","fp16_pair_planar"},{"hemisphere",sourceSide?"west":"east"}});
    // Disjoint addresses still share one ICU. Native Q reads may overlap the
    // core's softmax/PV, so exclude every other active workspace queue.
    for(auto busy:node.workspaces)if(overlap(home,busy))return false;
    for(I other=1;other<I(node.in.size());++other)if(overlap(home,node.in[other]))return false;
    if(row<0 || row>=field(home,"instruction_count") ||
        !words.emplace(std::pair<I,I>{side,dest.index/32},Word{home,row}).second)return false;
  }
  llvm::SmallVector<mlir::Attribute> segments;
  for(auto it=words.begin();it!=words.end();) {
    const auto begin=it->first;const auto source=it->second;
    I count=1,stride=0;
    auto next=std::next(it);
    while(next!=words.end() && next->first.first==begin.first &&
        next->first.second==begin.second+count && next->second.home==source.home) {
      const I step=next->second.row-source.row;
      if(count==1)stride=step;
      if(step!=count*stride)break;
      ++count;++next;
    }
    auto descriptor=s.change(source.home,J{{"base_row",field(source.home,"base_row")+source.row},
        {"instruction_count",count},{"address_stride",count==1?1:stride},
        {"logical_side",begin.first},{"logical_row",begin.second}});
    segments.push_back(descriptor);it=next;
  }
  mlir::NamedAttrList attrs(destination);
  attrs.set("flash_source_segments",s.b.getArrayAttr(segments));
  node.in[operand]=attrs.getDictionary(&s.context);
  for(auto &slot:node.inputSlots[operand])slot.set(node.in[operand]);
  node.stagedInputs[operand]=true;
  node.accessPlans.push_back(J{{"operand",operand},{"strategy","flash_native_query_addresses"},
      {"segments",I(segments.size())},{"vectors",I(words.size())},{"copied_vectors",0}});
  return true;
}

// A diagnostic C2C gather can describe Flash rows, including a view whose
// rotated tail comes from ordinary planar producers. Check every lane;
// this cannot stand in for an on-device conversion.
mlir::DictionaryAttr flashOutputPieces(const Tensor &value) {
  if(value.dtype!="bf16" || value.size()%32 || I(value.refs.size())!=value.size())return {};
  if(!llvm::any_of(value.refs,[&](const Ref &ref) {
      auto found=cache.find({ref.node,ref.output});
      return found!=cache.end() && found->second.get("dense_attention_role") && text(found->second,"dense_attention_role")=="flash_context";
    }))return {};
  const auto mapWord=[&](const Ref &ref)->std::optional<DensePhysicalElement> {
    auto found=cache.find({ref.node,ref.output});
    if(ref.node<0 || found==cache.end())return {};
    auto home=found->second;
    const auto &producer=planner.nodes[ref.node].outputs[ref.output];
    if(home.get("dense_attention_role") && text(home,"dense_attention_role")=="flash_context")return densePhysical(home,producer.shape,ref.index);
    const auto kind=text(home,"kind");const bool paired=kind=="fp16_hemisphere_pair_planar";
    if(producer.dtype!="bf16" || producer.shape.size()!=2 || producer.shape[1]%32 ||
        (kind!="fp16_pair_planar" && !paired) || slices(home).size()!=2 ||
        home.get("dense_attention_role") || home.get("storage_shape") || home.get("storage_offset") ||
        home.get("planar_read") || field(home,"bank_tile_rows") || field(home,"address_stride")!=1 ||
        ref.index<0 || ref.index>=producer.size())return {};
    const I column=ref.index%producer.shape[1],token=ref.index/producer.shape[1];
    const I side=paired?column/32%2:I(text(home,"hemisphere")=="west");
    const I row=column/(paired?64:32)*producer.shape[0]+token;
    if(row>=field(home,"instruction_count"))return {};
    home=s.change(home,J{{"kind","fp16_pair_planar"},{"hemisphere",side?"west":"east"}});
    return DensePhysicalElement{home,{field(home,"instruction_count"),32},row*32+column%32};
  };
  llvm::SmallVector<mlir::Attribute> pieces;
  std::set<std::tuple<I,I,I,I>> physicalRows;
  for(I at=0;at<value.size();at+=32) {
    const auto ref=value.refs[at];
    const auto first=mapWord(ref);if(!first)return {};
    const auto mapped=*first;
    if(mapped.index%32)return {};
    for(I lane=0;lane<32;++lane) {
      const auto next=value.refs[at+lane];
      if(next.node!=ref.node || next.output!=ref.output || next.index!=ref.index+lane)return {};
      const auto element=mapWord(next);
      if(!element || element->home!=mapped.home || element->index!=mapped.index+lane)return {};
    }
    const I base=field(mapped.home,"base_row")+mapped.index/32;
    for(I slice:slices(mapped.home))
      if(!physicalRows.emplace(I(text(mapped.home,"hemisphere")=="west"),slice,
          field(mapped.home,"bank"),base).second)return {};
    auto p=s.change(mapped.home,J{{"base_row",base},{"instruction_count",1},
        {"address_stride",1},{"storage_shape",s.array({1,32})}});
    bool merged=false;
    if(!pieces.empty()) {
      auto previous=llvm::cast<mlir::DictionaryAttr>(pieces.back());
      const I count=field(previous,"instruction_count");
      const I stride=count==1?base-field(previous,"base_row"):field(previous,"address_stride");
      if(stride>0 && text(previous,"hemisphere")==text(p,"hemisphere") &&
          slices(previous)==slices(p) && field(previous,"bank")==field(p,"bank") &&
          base==field(previous,"base_row")+count*stride) {
        pieces.back()=s.change(previous,J{{"instruction_count",count+1},{"address_stride",stride},
            {"storage_shape",s.array({1,(count+1)*32})}});
        merged=true;
      }
    }
    if(!merged)pieces.push_back(p);
  }
  if(pieces.empty() || pieces.size()>65536)return {};
  mlir::NamedAttrList attrs(llvm::cast<mlir::DictionaryAttr>(pieces.front()));
  attrs.erase("storage_shape");
  attrs.set("output_pieces",s.b.getArrayAttr(pieces));
  return attrs.getDictionary(&s.context);
}
