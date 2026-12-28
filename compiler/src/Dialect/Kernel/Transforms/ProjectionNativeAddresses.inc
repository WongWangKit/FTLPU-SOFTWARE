// A shared activation or its peer replica must remain readable on every
// weight page of the family. Pages may use different weight and scale ICUs.
void excludeProjectionReadQueues(const Node &page,std::vector<mlir::DictionaryAttr> &busy) const {
  auto add=[&](mlir::DictionaryAttr home) {
    if (home && !llvm::is_contained(busy,home)) busy.push_back(home);
  };
  for (size_t i=1;i<page.in.size();++i) add(page.in[i]);
  for (auto home:page.workspaces) add(home);
  // Native block scales are immutable external inputs, not task
  // workspaces. The activation must avoid both banks of each IW and
  // parameter slice: the two banks share the physical read port.
  if(page.inputSlots.empty() || page.inputSlots[0].empty())return;
  auto op=llvm::dyn_cast_or_null<fc::tensor::ProjectionTaskOp>(page.inputSlots[0][0].op);
  if(!op || page.in.size()<2)return;
  auto scale=op.getConfig().getAs<mlir::DictionaryAttr>("w8_scale_home");
  if(!scale)return;
  mlir::Builder b(op.getContext());
  for(auto home:{scale,page.in[1]})if(home) {
    mlir::NamedAttrList view(home);
    for(I bank=0;bank<s.target.memory().banks_per_slice;++bank) {
      view.set("bank",b.getI64IntegerAttr(bank));
      add(view.getDictionary(op.getContext()));
    }
  }
}
// Long X panels can span more rows than one bank when concatenated.
// Keep each externally loaded, mirrored K word at its own physical home.
bool isLongProjectionIngress(Key source) const {
  if (!planner.directColumnRows || source.second || source.first<0) return false;
  const auto &src=planner.nodes.at(source.first);
  const V shape{planner.columnRows(),s.target.memory().bytes_per_word};
  return !src.module && src.mirroredJoin && src.inputs.size()==1 && src.outputs.size()==1 &&
      src.inputs[0].external() && src.inputs[0].dtype=="bf16" && src.inputs[0].shape==shape &&
      src.outputs[0].dtype=="bf16" && src.outputs[0].shape==shape;
}
void reserveProjectionReaders(Key source,std::vector<mlir::DictionaryAttr> &busy) const {
  auto users=tileReaders.find(source);
  if (users==tileReaders.end()) return;
  for (Key port:users->second)
    if (stripedProjectionPorts.count(port) ||
        ((planner.nodes[source.first].residentActivationTileCommands || splitRowProjectionSource(source) ||
          isLongProjectionIngress(source)) &&
         projectionWordReaders.count(source) && projectionWordReaders.at(source).count(port.first)))
      excludeProjectionReadQueues(planner.nodes[port.first],busy);
}

// A K-page partial is interleaved across the two hemispheres by N word.
// The fixed FP32 add reads a copy on each side. Keep the producing side
// in place when its MEM queues can feed the add alongside the other port.
mlir::DictionaryAttr nativePageSumOwner(Node &node,I i) {
  if (node.parallel>=0 || node.inputs.size()!=2 || node.in.size()!=2 || node.out.size()!=1 ||
      node.stagedInputs.size()!=2) return {};
  const I word=s.target.memory().bytes_per_word;
  const auto &v=node.inputs[i];
  auto staging=node.in[i];
  if (node.stagedInputs[i] || v.refs.empty() || v.dtype!="f32" || v.shape.size()!=2 ||
      v.shape[1]>word || text(staging,"kind")!="fp32_quad_planar" ||
      text(staging,"hemisphere")!="both" || staging.get("planar_read")) return {};
  const auto first=v.refs.front();
  auto src=cache.at({first.node,first.output});
  const auto &shape=planner.nodes[first.node].outputs[first.output].shape;
  const auto planes=slices(src);
  if (text(src,"kind")!="fp32_hemisphere_pair_planar" || text(src,"hemisphere")!="both" ||
      !v.shape[0] || shape.size()!=2 || shape[1]%(2*word) || planes.size()!=4 ||
      field(src,"bank_tile_rows") || field(src,"address_stride")!=1 ||
      src.get("storage_shape") || src.get("storage_offset") || src.get("planar_read") || first.index<0) return {};
  // The fixed ingress emits one consecutive four-slice READ3D group.
  if (std::adjacent_find(planes.begin(),planes.end(),[](I a,I b){return b!=a+1;})!=planes.end()) return {};
  const I col=first.index%shape[1], row=first.index/shape[1];
  if (col%word || row+v.shape[0]>shape[0]) return {};
  bool sameWord=true;
  for (I j=0;sameWord && j<v.size();++j) {
    const auto ref=v.refs[j];
    sameWord=ref.node==first.node && ref.output==first.output &&
        ref.index==first.index+(j/v.shape[1])*shape[1]+j%v.shape[1];
  }
  if (!sameWord) return {};
  const I offset=(col/(2*word))*shape[0]+row;
  if (offset+v.shape[0]>field(src,"instruction_count")) return {};
  return s.change(src,J{{"kind","fp32_quad_planar"},{"hemisphere",col/word%2?"west":"east"},
      {"base_row",field(src,"base_row")+offset},{"instruction_count",v.shape[0]}});
}

void planNativePageSumReads(Node &node) {
  for (I i=0;i<2;++i)
    if (auto owner=nativePageSumOwner(node,i))
      bindLocalPointwiseRead(node,i,owner,node.inputs[i].refs.front().node);
}

// One captured K word per pixel is already exactly the input consumed by
// the native MXM schedule. The blocks need not share a bank or base row.
bool planCapturedProjectionWords(I ni,fc::tensor::ProjectionTaskOp op,const Tensor &value) {
  auto &node=planner.nodes.at(ni);
  const I tile=s.target.throughput().mxm_rows, m=value.shape[0], k=value.shape[1];
  const bool longSweep=planner.columnPipeline && planner.independentHalfScales &&
      m==planner.columnRows() && op.getConfig().get("acc_reduction") &&
      fc::target::NativeProjectionTiming::supportsLongSweep(s.target,m);
  if (m<=0 || (m>tile && !longSweep) || tile!=s.target.memory().bytes_per_word || k%tile || k%64 ||
      value.refs.size()!=size_t(m*k) || node.inputs[1].dtype!="i8" ||
      op.getConfig().get("linear_tiling")) return false;
  auto policy=fc::target::mxm_execution_policy_from_operation(op.getOperation());
  if (mlir::failed(policy)) return false;
  const I sideK=node.independentActivationSides?node.inputs[1].shape.at(0):k;
  if(node.independentActivationSides &&
     (sideK<=0 || sideK%tile || k<=sideK || k>2*sideK ||
      (k!=2*sideK && !planner.usedUnequalTails) ||
      node.inputs[1].shape!=V{sideK,2*tile} ||
      !op.getConfig().get("acc_reduction")))return false;
  auto strategy=fc::target::plan_mxm_execution_strategy(
      {m,node.inputs[1].shape[1],sideK,true,true,true,true},s.target,*policy);
  if (mlir::failed(strategy) || !strategy->uses_local_dequant()) return false;
  llvm::SmallVector<mlir::Attribute> words;
  for (I col=0;col<k;col+=tile) {
    const auto first=value.refs[col];
    const auto &src=planner.nodes[first.node];
    const Key key{first.node,first.output};
    const bool split=splitRowProjectionSource(key);
    const bool mirrored=(src.residentActivationTileCommands || split ||
        (longSweep && isLongProjectionIngress(key))) && projectionWordReaders.count(key) &&
        llvm::any_of(projectionWordReaders.at(key),[&](I i){return &planner.nodes[i]==&node;});
    if ((!(src.gatheredFifo && src.mirroredJoin) && !sharedPlanarResults.count(key) && !mirrored) ||
        first.index!=0 || (split ? !mirrored : src.outputs[first.output].shape!=V{m,tile}))
      return false;
    auto home=cache.at({first.node,first.output});
    if(text(home,"kind")!="fp16_pair_planar" || text(home,"hemisphere")!="both" ||
       slices(home).size()!=2 || field(home,"instruction_count")!=m || field(home,"address_stride")!=1 ||
       field(home,"bank_tile_rows") || home.get("planar_read") || home.get("storage_shape") ||
       home.get("storage_offset")) return false;
    if (op.getConfig().get("rhs_block_scales")) {
      const auto scale=op.getConfig().getAs<mlir::DictionaryAttr>("w8_scale_home");
      if (!scale) return false;
      // The IW/scale loader can use a different bank of the same slice.
      // Its physical read port is still shared with the activation.
      for (I slice:slices(home))
        if (llvm::is_contained(slices(scale),slice) ||
            llvm::is_contained(slices(node.in[1]),slice)) return false;
    }
    if (overlap(home,node.in[1]) || llvm::any_of(node.workspaces,[&](auto p){return overlap(p,home);}))
      return false;
    // A non-final reduction page keeps its partial in the MXM. Its
    // provisional output layout has no physical MEM write. Use the same
    // test as output allocation, retaining every real drain constraint.
    for (I oi=0;oi<I(node.out.size());++oi)
      if (!retainsMxmAccumulator({ni,oi}) && overlap(node.out[oi],home)) return false;
    for (I slice:slices(home)) if (!s.target.transport_latency(fc::target::StreamEndpoint::Mem,
        fc::target::StreamEndpoint::MxmActivation,fc::target::StreamDirection::East,slice)) return false;
    if(!matchesProjectionWord(value,col,split))return false;
    for(I side=0;side<2;++side) {
      if(node.independentActivationSides && col/sideK!=side) continue;
      words.push_back(s.change(home,J{{"hemisphere",side?"west":"east"},
          {"logical_side",side},{"logical_block",(col%sideK)/tile},{"logical_row_stride",1}}));
    }
  }
  mlir::NamedAttrList placement(node.in[0]);
  placement.set("projection_source_segments",s.b.getArrayAttr(words));
  if(node.independentActivationSides && k<2*sideK)
    placement.set("projection_west_blocks",s.b.getI64IntegerAttr((k-sideK)/tile));
  auto input=placement.getDictionary(&s.context);
  node.inputSlots[0][0].set(input);node.in[0]=input;node.stagedInputs[0]=true;
  node.accessPlans.push_back(J{{"operand",0},{"strategy","captured_fifo_words"},{"copied_vectors",0}});
  return true;
}

bool planProjectionNativeAddresses(I ni,I operand) {
  auto &node=planner.nodes[ni];
  if(operand!=0 || node.inputSlots[operand].size()!=1 || node.projectionPageFamily<0 ||
      node.parallel>=0 || node.projectionSolvePeer>=0 || node.projectionConvGroup>=0)return false;
  auto op=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(node.inputSlots[operand][0].op);
  const auto &value=node.inputs[operand];
  if (op && (node.causalWindowProjection || op.getConfig().get("rhs_block_scales")) &&
      op.getKind()=="linear" && value.shape.size()==2 &&
      value.dtype=="bf16" && planCapturedProjectionWords(ni,op,value)) return true;
  if(!op || op.getKind()!="linear" || value.dtype!="bf16" || value.shape.size()!=2 ||
      value.shape[0]!=32 || value.shape[1]<=0 || value.shape[1]%64 || I(value.refs.size())!=value.size())return false;
  // A concatenation of planar producer outputs is already addressable block
  // by block. Keep those native local words just as for attention context;
  // only the missing hemisphere needs replication. Ordinary single-home
  // inputs continue to use their existing alias/layout path.
  const auto first=value.refs.front();
  const bool segmented=llvm::any_of(value.refs,[&](const Ref &ref) {
    return ref.node!=first.node || ref.output!=first.output;
  });
  const auto firstHome=cache.find({first.node,first.output});
  // A single live token can be repeated across an entire MXM M tile.
  // Keep its physical BF16 words and use a zero address step along M.
  const bool repeatedRow=!segmented && firstHome!=cache.end() &&
      text(firstHome->second,"kind")=="fp16_pair_planar" &&
      text(firstHome->second,"hemisphere")=="both" &&
      value.refs[value.shape[1]].index==first.index;
  if(repeatedRow) {
    const auto config=op.getConfig();
    const auto grouped=config.getAs<mlir::IntegerAttr>("output_groups_per_tile");
    const auto overlapWeights=config.getAs<mlir::BoolAttr>("overlap_weights");
    if(!llvm::isa<mlir::Float8E4M3FNType>(op.getWeight().getType().getElementType()) ||
        (grouped && grouped.getInt()!=1) || (overlapWeights && overlapWeights.getValue()) ||
        config.get("linear_tiling"))return false;
    for(auto slice:slices(firstHome->second))
      if(!s.target.transport_latency(fc::target::StreamEndpoint::Mem,fc::target::StreamEndpoint::MxmActivation,
          fc::target::StreamDirection::East,slice))return false;
  }
  if(!repeatedRow && !segmented && !llvm::any_of(value.refs,[&](const Ref &ref) {
      auto found=cache.find({ref.node,ref.output});
      return found!=cache.end() && found->second.get("dense_attention_role") &&
          text(found->second,"dense_attention_role")=="flash_context";
    }))return false;
  const I family=node.projectionPageFamily,blocks=value.shape[1]/32;
  if(auto found=projectionNativeInputs.find(family);found!=projectionNativeInputs.end()) {
    for(auto attr:found->second.getAs<mlir::ArrayAttr>("projection_source_segments")) {
      auto source=llvm::cast<mlir::DictionaryAttr>(attr);
      for(I other=1;other<I(node.in.size());++other)if(overlap(source,node.in[other])) {
        if (stripedProjectionPorts.count({ni,operand})) throw GraphSramAllocationFailure(
            "shared projection word overlaps input "+std::to_string(other)+" at "+node.name);
        return false;
      }
      for(auto other:node.workspaces)if(overlap(source,other)) {
        if (stripedProjectionPorts.count({ni,operand})) throw GraphSramAllocationFailure(
            "shared projection word overlaps a private workspace at "+node.name);
        return false;
      }
    }
    const auto &original=planner.nodes[family].inputs[0];
    if(original.shape!=value.shape || original.refs.size()!=value.refs.size())return false;
    for(I i=0;i<value.size();++i) {
      const auto a=original.refs[i],b=value.refs[i];
      if(a.node!=b.node || a.output!=b.output || a.index!=b.index)return false;
    }
    node.in[operand]=found->second;node.inputSlots[operand][0].set(found->second);
    node.stagedInputs[operand]=true;
    node.accessPlans.push_back(J{{"operand",operand},{"strategy","projection_native_addresses"},
        {"replica_reused",true},{"copied_vectors",0},{"page_family",family}});
    return true;
  }
  struct Word {mlir::DictionaryAttr home;I address;};
  std::vector<Word> words;
  std::vector<mlir::DictionaryAttr> busy=node.workspaces;
  busy.insert(busy.end(),node.in.begin()+1,node.in.end());
  for(I block=0;block<blocks;++block) {
    Word word{};
    for(I row=0;row<32;++row) {
      const I at=row*value.shape[1]+block*32;const auto ref=value.refs[at];
      auto found=cache.find({ref.node,ref.output});
      if(ref.node<0 || found==cache.end())return false;
      auto home=found->second;const auto &producer=planner.nodes[ref.node].outputs[ref.output];
      if(producer.dtype!="bf16" || producer.shape.size()!=2 || producer.shape[1]%32 ||
          slices(home).size()!=2 || ref.index<0 || ref.index+32>producer.size() || ref.index%32 ||
          home.get("storage_shape") || home.get("storage_offset") || home.get("planar_read"))return false;
      for(I lane=0;lane<32;++lane) {
        const auto next=value.refs[at+lane];
        if(next.node!=ref.node || next.output!=ref.output || next.index!=ref.index+lane)return false;
      }
      I address=0;
      if(home.get("dense_attention_role")) {
        if(text(home,"dense_attention_role")!="flash_context")return false;
        const auto mapped=densePhysical(home,producer.shape,ref.index);
        if(mapped.index%32)return false;
        for(I lane=0;lane<32;++lane) {
          const auto element=densePhysical(home,producer.shape,ref.index+lane);
          if(element.home!=mapped.home || element.index!=mapped.index+lane)return false;
        }
        home=mapped.home;address=field(home,"base_row")+mapped.index/32;
      } else {
        const auto kind=text(home,"kind");const bool paired=kind=="fp16_hemisphere_pair_planar";
        if((kind!="fp16_pair_planar" && !paired) || field(home,"bank_tile_rows") ||
            field(home,"address_stride")!=1 || (paired && producer.shape[1]%64))return false;
        const I column=ref.index%producer.shape[1],token=ref.index/producer.shape[1];
        address=field(home,"base_row")+column/(paired?64:32)*producer.shape[0]+token;
        if(paired)home=s.change(home,J{{"kind","fp16_pair_planar"},{"hemisphere",column/32%2?"west":"east"}});
      }
      for(auto other:node.in)if(other!=node.in[0] && overlap(home,other))return false;
      for(auto other:node.workspaces)if(overlap(home,other))return false;
      if(row==0)word={home,address};
      else if(home!=word.home || address!=word.address+(repeatedRow?0:row))return false;
    }
    words.push_back(word);
    if(!llvm::is_contained(busy,word.home))busy.push_back(word.home);
  }
  if (stripedProjectionPorts.count({ni,operand})) {
    // Validate the saved local/peer routes before allocating a replica.
    for (I block=0;block<blocks;++block) {
      const auto ref=value.refs[block*32];
      const Key source{ref.node,ref.output};
      const auto rule=projectionWordOwners.at(source);
      const auto kind=text(rule,"kind");
      const I width=planner.nodes[ref.node].outputs[ref.output].shape[1];
      const I column=ref.index%width;
      std::string side;
      if (kind=="mirrored_channel_words") side="both";
      else if (kind=="rotary_result_side") side=text(cache.at(source),"hemisphere");
      else if (kind=="flash_kv_head_parity")
        side=(column/field(rule,"head_dim")/field(rule,"query_heads_per_kv"))%2 ? "west" : "east";
      else if (kind=="alternating_channel_words") side=(column/32)%2 ? "west" : "east";
      if ((side!="east" && side!="west" && !(side=="both" && kind=="mirrored_channel_words")) ||
          text(words[block].home,"hemisphere")!=side)
        throw GraphSramAllocationFailure("saved MXM word owner conflicts with physical source at "+node.name);
    }
  }
  I lastPage=ni;
  while(lastPage+1<I(planner.nodes.size()) && planner.nodes[lastPage+1].projectionPageFamily==family)++lastPage;
  auto replica=words.front().home;
  if(!repeatedRow) {
    if (stripedProjectionPorts.count({ni,operand}))
      for (I page=ni+1;page<=lastPage;++page) excludeProjectionReadQueues(planner.nodes[page],busy);
    const Key replicaKey{family,-60};last[replicaKey]=lastPage;
    replica=allocate(replicaKey,value,"both",1,node.in[0],busy);
  }
  llvm::SmallVector<mlir::Attribute> descriptors;
  auto &copies=projectionReplicas[ni];
  I copied=0;
  for(I block=0;block<blocks;++block) {
    const auto word=words[block];const auto owner=text(word.home,"hemisphere");
    for(I side=0;side<2;++side) {
      const auto sideName=side?"west":"east";
      const bool local=owner=="both" || owner==sideName;
      auto source=s.change(local?word.home:replica,J{{"hemisphere",sideName}});
      const I address=local?word.address:field(replica,"base_row")+block*32;
      descriptors.push_back(s.change(source,J{{"base_row",address},{"logical_side",side},
          {"logical_block",block},{"instruction_count",32},{"logical_row_stride",repeatedRow?0:1}}));
      if(!local) {
        // Consecutive source/destination words share one complete copy
        // domain; no unfinished MEM instruction is revisited later.
        bool merged=false;
        // Alternating hemispheres are independent copy queues. Coalesce each
        // affine sequence without requiring adjacency in logical K order.
        for(auto &previous:copies) {
          if(previous.source!=word.home || previous.destination!=source || previous.count!=32)continue;
          const I srcStep=word.address-previous.sourceRow;
          const I dstStep=address-previous.destinationRow;
          if(previous.blocks==1 && srcStep>=32 && dstStep>=32) {
            previous.sourceStep=srcStep;previous.destinationStep=dstStep;
          } else if(srcStep!=previous.blocks*previous.sourceStep ||
                    dstStep!=previous.blocks*previous.destinationStep)continue;
          ++previous.blocks;merged=true;break;
        }
        if(!merged)copies.push_back({word.home,source,word.address,address,32});
        copied+=32;
      }
    }
  }
  mlir::NamedAttrList attrs(replica);attrs.set("projection_source_segments",s.b.getArrayAttr(descriptors));
  auto input=attrs.getDictionary(&s.context);
  projectionNativeInputs[family]=input;
  node.in[operand]=input;node.inputSlots[operand][0].set(input);node.stagedInputs[operand]=true;
  node.accessPlans.push_back(J{{"operand",operand},{"strategy","projection_native_addresses"},
      {"replica_reused",false},{"copied_vectors",copied},{"direct_vectors",2*blocks*32-copied},
      {"page_family",family},{"segments",I(descriptors.size())},{"row_stride",repeatedRow?0:1}});
  return true;
}
