// Included inside the whole-graph memory planner. These decisions are made
// from logical tensor references and allocation contracts, before ICU/FU
// emission. Consumers declare support; unsupported views keep a named copy.
mlir::DictionaryAttr withPlanarRead(mlir::DictionaryAttr home,
                                  const fc::analysis::PlanarReadPlan &plan) {
  mlir::NamedAttrList attrs(home);
  attrs.set("planar_read",fc::analysis::encodePlanarRead(s.b,plan));
  return attrs.getDictionary(&s.context);
}

bool acceptsPlanarRead(const Node &node, I operand) const {
  if(operand<0 || operand>=I(node.inputSlots.size()) || node.inputSlots[operand].empty())return false;
  const auto update=node.function->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_packed_update");
  if(update && update.getValue())return true;
  // The fixed-port packed chain already emits READ3D from an affine planar
  // descriptor. A slice or repeated coefficient row need not be copied into
  // a new allocation simply because it uses the ordinary pointwise path.
  if(node.function->hasAttr("ftlpu.vector_bf16_spill") &&
     node.function->hasAttr("ftlpu.vector_independent_ports") &&
     llvm::all_of(node.inputSlots[operand],[](const auto &slot) {
       auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
       if(!op || op.getReduce())return false;
       const auto k=op.getKind();
       return k=="add" || k=="subtract" || k=="multiply" || k=="max" ||
           k=="negate" || k=="exp" || k=="reciprocal" || k=="rsqrt" || k=="log" || k=="sigmoid";
     }))return true;
  return operand<2 && node.inputSlots[operand].size()==1 &&
      llvm::isa<fc::kernel::VectorAluOp>(node.inputSlots[operand][0].op) &&
      llvm::cast<fc::kernel::VectorAluOp>(node.inputSlots[operand][0].op).getKind()=="head_matmul" &&
      node.inputs[operand].shape.size()==2 && node.inputs[operand].shape[0]==64;
}

using ReadPlan=fc::analysis::PlanarReadPlan;

// Prove the relative word sequence without a physical MEM placement.
std::optional<ReadPlan> planarReadForRefs(const Tensor &value,I lanes,I capacity,
    const std::optional<ReadPlan> &sourceView,std::string &reason,
    const ReadPlan *requiredView=nullptr) const {
  if (value.refs.empty() || value.shape.size()!=2) {
    reason="no_matrix_view";
    return {};
  }
  const auto first=value.refs.front();
  if (first.node<0) { reason="no_producer"; return {}; }
  const auto &shape=planner.nodes[first.node].outputs[first.output].shape;
  if (shape.size()!=2) { reason="no_matrix_view"; return {}; }
  return fc::plan::proveRelativeWordView(value.refs,value.shape[0],value.shape[1],
      shape[0],shape[1],lanes,capacity,sourceView,reason,requiredView);
}

std::optional<ReadPlan> analyzePlanarView(const Tensor &value,mlir::DictionaryAttr home,
    std::string &reason,bool localPort=false) {
  const auto fail=[&](const char *why)->std::optional<ReadPlan> {
    reason=why;return std::nullopt;
  };
  if(value.refs.empty() || value.shape.size()!=2)return fail("no_matrix_view");
  const auto first=value.refs.front();
  const auto &producer=planner.nodes[first.node].outputs[first.output];
  // Native attention uses head ownership and token ordering that differ
  // from an ordinary mirrored column-major planar matrix. Byte-plane count
  // alone cannot establish an affine read view; use densePhysical transport.
  if(home.get("dense_attention_role"))return fail("native_attention_ownership");
  const auto kind=text(home,"kind");
  const bool scalarWords=kind=="fp16_scalar_broadcast_planar" || kind=="fp32_scalar_broadcast_planar";
  const bool packedWords=kind=="fp16_pair_planar" || kind=="fp32_quad_planar";
  if((!scalarWords && !packedWords) || (!localPort && text(home,"hemisphere")!="both"))return fail("ownership_or_storage_format");
  if(slices(home).size()!=size_t(value.bytes()) || value.dtype!=producer.dtype)
    return fail("byte_plane_or_precision_change");
  if(producer.shape.size()!=2 || home.get("storage_shape") || home.get("storage_offset"))
    return fail("physical_shape_view_requires_legalization");
  const I lanes=scalarWords?1:s.target.memory().bytes_per_word;
  return planarReadForRefs(value,lanes,field(home,"instruction_count"),
                           fc::analysis::decodePlanarRead(home),reason);
}

// The existing fixed-port VXM schedule can read its local producer in place
// and fill only the peer's staging rows. Both source views and the other
// operand still have to clear the physical MEM queue checks.
void bindLocalPointwiseRead(Node &node,I i,mlir::DictionaryAttr owner,I sourceNode) {
  auto other=node.in[1-i];
  auto native=other.getAs<mlir::DictionaryAttr>("native_read_home");
  if (overlap(owner,other) || (native && overlap(owner,native)) || overlap(owner,node.out.front()) ||
      llvm::any_of(node.workspaces,[&](auto p){return overlap(owner,p);})) {
    for (auto &entry:node.accessPlans) if (auto *plan=entry.getAsObject(); plan && plan->getInteger("input")==i)
      (*plan)["reason"]="mem_icu_queue_conflict";
    return;
  }
  mlir::NamedAttrList ports(node.in[i]);
  ports.set("native_read_home",owner);
  node.in[i]=ports.getDictionary(&s.context);
  for (auto &slot:node.inputSlots[i]) slot.set(node.in[i]);
  for (auto &entry:node.accessPlans) if (auto *plan=entry.getAsObject(); plan && plan->getInteger("input")==i) {
    entry=J{{"input",i},{"decision","native_local_read_peer_copy"},{"reason","mirror_missing_peer"},
            {"source_node",sourceNode},{"side",text(owner,"hemisphere")},{"words",node.inputs[i].shape[0]}};
    break;
  }
}

void planLocalPlanarReads(I ni) {
  auto &node=planner.nodes[ni];
  if (node.parallel>=0 || node.in.size()!=2 || node.out.size()!=1 ||
      !node.function->hasAttr("ftlpu.vector_bf16_spill") ||
      !node.function->hasAttr("ftlpu.vector_independent_ports")) return;
  const I word=s.target.memory().bytes_per_word;
  const auto halves=(*node.module)->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_bf16_token_halves");
  // The fixed-port emitter uses token halves for these rows. A native
  // address view is only legal when both sides execute the same row domain.
  if (halves && halves.getValue() && node.inputs.front().shape[0]==32) return;
  for (I i=0;i<2;++i) {
    const auto &value=node.inputs[i];
    auto staging=node.in[i];
    if (node.stagedInputs[i] || !acceptsPlanarRead(node,i) || value.refs.empty() ||
        value.dtype!="bf16" || value.shape.size()!=2 || value.shape[1]!=word ||
        staging.get("planar_read") || text(staging,"kind")!="fp16_pair_planar" ||
        text(staging,"hemisphere")!="both") continue;
    const auto first=value.refs.front();
    if (first.node<0) continue;
    const auto home=cache.at({first.node,first.output});
    const auto side=text(home,"hemisphere");
    const auto planes=slices(home);
    if ((side!="east" && side!="west") || text(home,"kind")!="fp16_pair_planar" ||
        planes.size()!=2 || planes[1]!=planes[0]+1 ||
        field(home,"bank_tile_rows") || field(home,"address_stride")!=1) continue;
    std::string reason;
    if (auto plan=bindPlannedRead(ni,i,home,reason,true))
      bindLocalPointwiseRead(node,i,withPlanarRead(home,*plan),first.node);
  }
}

// IW loads a column per cycle. A view of an already transposed matrix
// can supply those words directly, including a K slice of a wider matrix.
bool planMxmWeightColumns(I ni,I operand) {
  auto &node=planner.nodes[ni];
  if(operand!=1 || node.inputSlots[operand].size()!=1)return false;
  auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(node.inputSlots[operand][0].op);
  if(!op || op.getKind()!="head_matmul")return false;
  const I k=op.getLhs().getType().getDimSize(1);
  const auto &rhs=node.inputs[operand];
  if(k<32 || k%32 || op.getLhs().getType().getDimSize(0)!=64 ||
     rhs.dtype!="bf16" || (rhs.shape!=V{2*k,32} && !(k==32 && rhs.shape==V{64,64})) ||
     I(rhs.refs.size())!=rhs.size())return false;
  const auto first=rhs.refs.front();
  const auto home=cache.at({first.node,first.output});
  const bool partitioned=text(home,"kind")=="token_partition_east_first_planar";
  if((!partitioned && text(home,"kind")!="fp16_pair_planar") || text(home,"hemisphere")!="both")return false;
  for(I slice:slices(home))
    if(!s.target.transport_latency(fc::target::StreamEndpoint::Mem,fc::target::StreamEndpoint::MxmWeight,
                                   fc::target::StreamDirection::East,slice))return false;
  for(I other=0;other<I(node.in.size());++other)
    if(other!=operand && overlap(home,node.in[other]))return false;
  for(auto p:node.out)if(overlap(home,p))return false;
  for(auto p:node.workspaces)if(overlap(home,p))return false;
  std::string reason;
  auto matrix=k==32?planner.columnWords32(rhs):planner.pairedMatrixTranspose(rhs);
  std::optional<fc::analysis::PlanarReadPlan> columns;
  if(partitioned) {
    const auto &producer=planner.nodes[first.node].outputs[first.output];
    if(producer.shape.size()!=2 || producer.shape[0]%2 || producer.shape[1]%32 ||
        slices(home).size()!=2 || field(home,"address_stride")!=1 || home.get("planar_read") ||
        home.get("storage_offset") || home.get("storage_shape") || field(home,"bank_tile_rows") ||
        home.get("partition_row_sides") || home.get("dense_attention_role"))return false;
    columns=partitionedMxmColumns(matrix,first,k,field(home,"instruction_count"));
  } else columns=analyzePlanarView(matrix,home,reason);
  if(!columns)return false;
  for(I side=0;side<2;++side)
    if(!fc::analysis::slicePlanarRows(*columns,side*32,32))return false;
  mlir::NamedAttrList attrs(withPlanarRead(home,*columns));
  attrs.set("mxm_iw_columns",s.b.getUnitAttr());
  node.in[operand]=attrs.getDictionary(&s.context);
  node.inputSlots[operand][0].set(node.in[operand]);
  node.stagedInputs[operand]=true;
  node.accessPlans.push_back(J{{"input",operand},{"decision","direct_mxm_weight_columns"},
                                {"source_node",first.node},{"k_tiles",k/32}});
  return true;
}

void publishMxmRhsSegments(Node &node,I operand,llvm::ArrayRef<mlir::Attribute> segments,I rows) {
  mlir::NamedAttrList attrs(llvm::cast<mlir::DictionaryAttr>(segments.front()));
  attrs.set("mxm_rhs_segments",s.b.getArrayAttr(segments));
  auto placement=attrs.getDictionary(&s.context);
  node.in[operand]=placement;
  for(auto &slot:node.inputSlots[operand])slot.set(placement);
  node.stagedInputs[operand]=true;
  node.accessPlans.push_back(J{{"input",operand},{"decision","segmented_native_mxm_read"},
      {"segments",I(segments.size())},{"logical_words",rows}});
}

void bindMxmRhsSegments(I ni,I port,const std::map<Key,V> &sources) {
  auto &node=planner.nodes[ni];
  const I lanes=s.target.memory().bytes_per_word, rows=node.inputs[port].shape[0], headRows=rows/2;
  std::map<I,mlir::Attribute> ordered;
  for (const auto &[src,runs]:sources) {
    auto home=cache.at(src);
    if (text(home,"kind")!="fp16_pair_planar" || text(home,"hemisphere")!="both" ||
        slices(home).size()!=2 || home.get("storage_shape") || home.get("storage_offset") ||
        home.get("planar_read") || home.get("dense_attention_role") || field(home,"bank_tile_rows") ||
        field(home,"address_stride")!=1)
      throw GraphSramAllocationFailure("Plan requires mirrored contiguous BF16 RHS words at "+node.name);
    for (auto p:node.workspaces) if (overlap(home,p))
      throw GraphSramAllocationFailure("planned segmented RHS shares an MXM workspace queue at "+node.name);
    for (auto p:node.out) if (overlap(home,p))
      throw GraphSramAllocationFailure("planned segmented RHS shares an MXM output queue at "+node.name);
    for (I i=0;i<I(node.in.size());++i) {
      if (i==port) continue;
      auto other=node.in[i];
      if (mxmPartialReads.count({ni,i})) {
        auto prior=node.inputs[i].refs.front();
        other=cache.at({prior.node,prior.output});
      }
      if (overlap(home,other))
        throw GraphSramAllocationFailure("planned segmented RHS from "+planner.nodes[src.first].name+
            " shares the MEM queue of MXM operand "+std::to_string(i)+" at "+node.name);
    }
    for (size_t at=0;at<runs.size();at+=4) {
      I row=runs[at]/lanes, offset=runs[at+1]/lanes, remaining=runs[at+2]/lanes;
      if (offset+remaining>field(home,"instruction_count"))
        throw GraphSramAllocationFailure("planned segmented RHS exceeds its producer at "+node.name);
      while (remaining) {
        const I count=std::min(remaining,headRows-row%headRows);
        ordered.emplace(row,s.change(home,J{{"base_row",field(home,"base_row")+offset},
            {"logical_begin",row},{"word_count",count},{"instruction_count",count}}));
        row+=count;offset+=count;remaining-=count;
      }
    }
  }
  llvm::SmallVector<mlir::Attribute> segments;
  for (const auto &[start,segment]:ordered) segments.push_back(segment);
  publishMxmRhsSegments(node,port,segments,rows);
}

bool planSegmentedMxmRhs(I ni,I operand) {
  auto &node=planner.nodes[ni];
  if(operand!=1 || node.inputSlots[operand].size()!=1)return false;
  auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(node.inputSlots[operand][0].op);
  if(!op || op.getKind()!="head_matmul" || op.getLhs().getType().getDimSize(1)<=32)return false;
  const auto precision=op->getAttrOfType<mlir::StringAttr>("mxm_precision");
  const I k=op.getLhs().getType().getDimSize(1);
  const auto &value=node.inputs[operand];
  if(!precision || precision.getValue()!="bf16" || value.dtype!="bf16" ||
      value.shape!=V{2*k,32} || I(value.refs.size())!=value.size())return false;
  llvm::SmallVector<mlir::Attribute> segments;
  for(I row=0;row<2*k;) {
    const auto first=value.refs[row*32];const Key source{first.node,first.output};
    auto home=cache.at(source);
    const auto &producer=planner.nodes[source.first].outputs[source.second];
    if(producer.dtype!="bf16" || producer.shape.size()!=2 || producer.shape[1]!=32 ||
        text(home,"kind")!="fp16_pair_planar" || text(home,"hemisphere")!="both" ||
        slices(home).size()!=2 || home.get("storage_shape") || home.get("storage_offset") ||
        home.get("planar_read") || home.get("dense_attention_role") || first.index%32 || first.index<0)return false;
    for(I other=0;other<I(node.in.size());++other)
      if(other!=operand && overlap(home,node.in[other]))return false;
    for(auto p:node.out)if(overlap(home,p))return false;
    for(auto p:node.workspaces)if(overlap(home,p))return false;
    // Do not cross a logical hemisphere boundary, even if it happens to
    // adjoin the same allocation. Each SXM consumes its own complete K32s.
    const I limit=(row/k+1)*k;
    I count=0;
    while(row+count<limit) {
      bool contiguous=true;
      for(I lane=0;lane<32;++lane) {
        const auto ref=value.refs[(row+count)*32+lane];
        if(ref.node!=source.first || ref.output!=source.second || ref.index!=first.index+count*32+lane) {
          contiguous=false;break;
        }
      }
      if(!contiguous)break;
      ++count;
    }
    if(!count || row%32 || count%32 || first.index+count*32>producer.size())return false;
    segments.push_back(s.change(home,J{{"base_row",field(home,"base_row")+first.index/32},
        {"logical_begin",row},{"word_count",count},{"instruction_count",count}}));
    row+=count;
  }
  publishMxmRhsSegments(node,operand,segments,2*k);
  return true;
}

// A handled operand either adopted a view or must keep its native input
// role for materialization. Only unhandled operands may try an identity alias.
bool handlePlanarInput(I ni,I operand,std::string *bindingFailure=nullptr) {
  auto &node=planner.nodes[ni];
  if(!acceptsPlanarRead(node,operand)){
    if(bindingFailure)*bindingFailure="consumer does not accept affine planar reads on this port";
    return false;
  }
  const auto &value=node.inputs[operand];
  const auto fail=[&](const std::string &reason) {
    if(bindingFailure)*bindingFailure=reason;
    node.accessPlans.push_back(J{{"input",operand},{"decision","materialize_or_legacy"},{"reason",reason}});
    return false;
  };
  if(value.refs.empty())return fail("no_matrix_view");
  const auto first=value.refs.front();const Key source{first.node,first.output};
  const auto home=cache.at(source),expected=node.in[operand];
  if(text(home,"kind")!=text(expected,"kind") || slices(home).size()!=slices(expected).size())
    return fail("consumer_storage_contract");
  std::string reason;
  auto access=bindPlannedRead(ni,operand,home,reason,false);
  if(!access)return fail(reason);
  // Two independent fixed-port reads cannot occupy the same MEM ICU, even
  // if their source addresses differ. Native matmul's LHS/RHS overlap too.
  const auto captured=node.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.vector_capture_arguments");
  for(I other=0;other<I(node.in.size());++other) {
    // A segmented weight port has no single staging queue. Its binder
    // checks every physical source against this LHS once the LHS is bound.
    if (operand==0 && other==1 && mxmRhsReads.count({ni,1}) && mxmWholeLhsReads.count({ni,0}))
      continue;
    if (operand==0 && other==1 && mxmWholeLhsReads.count({ni,0})) {
      const auto rhs=serialMatrixReads.find({ni,1});
      if (rhs!=serialMatrixReads.end() && rhs->second.contract=="read_mxm_weight_columns") {
        const auto ref=node.inputs[1].refs.front();
        if (!overlap(home,cache.at({ref.node,ref.output}))) continue;
        fail("MXM activation and resident weight columns use the same MEM ICU");
        return true;
      }
    }
    if (operand==0 && other==2 && mxmWholeLhsReads.count({ni,0}) && mxmPartialReads.count({ni,2})) {
      const auto prior=node.inputs[other].refs.front();
      if (!overlap(home,cache.at({prior.node,prior.output}))) continue;
      fail("MXM LHS conflicts with resident K-tile sum");
      return true;
    }
    // A second direct input has a bound producer but may not yet have
    // replaced its prototype on this consumer. Check the selected queues.
    auto peer=node.in[other];
    if(planner.columnQK && planner.splitMxmResults && other>operand &&
       node.function->hasAttr("ftlpu.column_compact_issue")) {
      auto planned=planarHandoffs.find({ni,other});
      if(planned!=planarHandoffs.end())
        peer=cache.at(planned->second.source);
    }
    // The paired-product emitter requires its two independent arms
    // to read opposite physical copies. Never waive same-side conflicts.
    if(oppositeProductArms(node,operand,other) && text(home,"hemisphere")=="both" &&
       text(peer,"hemisphere")=="both") continue;
    if(fc::plan::readsConcurrently(captured,operand,other) && overlap(home,peer)) {
      fail("simultaneous MEM read conflicts with operand "+std::to_string(other));
      return true;
    }
  }
  auto placement=withPlanarRead(home,*access);
  node.in[operand]=placement;
  for(auto &slot:node.inputSlots[operand])slot.set(placement);
  node.stagedInputs[operand]=true;
  node.accessPlans.push_back(J{{"input",operand},{"decision","address_view"},
      {"source_node",source.first},{"source_output",source.second},
      {"logical_words",access->rows*access->columns},{"row_chunk",access->rowChunk},
      {"row_stride",access->rowStride},{"group_stride",access->groupStride},
      {"column_stride",access->columnStride}});
  return true;
}

bool planarJoinConsumers(I ni) {
  auto lastUse=last.find({ni,0});
  if(lastUse==last.end())return false;
  for(I user=ni+1;user<=lastUse->second;++user) {
    if(user>=I(planner.nodes.size()))return false;
    const auto &consumer=planner.nodes[user];
    for(I i=0;i<I(consumer.inputs.size());++i) {
      const auto &input=consumer.inputs[i];
      if(llvm::none_of(input.refs,[&](const Ref &r){return r.node==ni;}))continue;
      if(!consumer.module || !acceptsPlanarRead(consumer,i))return false;
    }
  }
  return true;
}

bool planDirectPlanarJoin(I ni,const std::vector<mlir::DictionaryAttr>& otherQueues) {
  auto &node=planner.nodes[ni];const auto &value=node.inputs[0];
  if(value.refs.empty() || !planarJoinConsumers(ni))return false;
  const auto first=value.refs.front();const Key source{first.node,first.output},result{ni,0};
  const auto home=cache.at(source);
  if(text(home,"kind")!=(value.dtype=="bf16"?"fp16_pair_planar":"fp32_quad_planar")) {
    node.viewReason="join_requires_packed_words";return false;
  }
  auto access=analyzePlanarView(value,home,node.viewReason);
  if(!access)return false;
  if(llvm::any_of(otherQueues,[&](auto p){return overlap(p,home);})) {
    node.viewReason="mem_icu_queue_conflict";return false;
  }
  // Retaining the original footprint also retains all its aliases. Dynamic
  // allocations see live[result]; fixed native workspaces need this check.
  const I begin=field(home,"base_row"),end=begin+field(home,"instruction_count");
  for(auto side:{"east","west"})for(I slice:slices(home)) {
    const auto &ranges=field(home,"bank")==0?nativeBank0[{side,slice}]:nativeTimed[{side,slice}];
    for(const auto &range:ranges)
      if(range.node>ni && range.node<=last.at(result) && begin<range.end && range.begin<end) {
        node.viewReason="retained_view_lifetime_conflict";return false;
      }
  }
  cache[result]=live[result]=withPlanarRead(home,*access);
  node.addressOnlyView=true;node.viewReason="direct_planar_address_view";
  return true;
}

// A prepared activation can share storage capacity with the value rows
// yet cannot read the same MEM ICU when their matrix multiply issues.
// An as-yet unallocated RHS join may only be a column slice of a live
// matrix. Prefer other queues for this new LHS buffer so the RHS can
// subsequently use the ordinary checked affine-view path.
void allocateMatmulJoin(I ni,const std::vector<mlir::DictionaryAttr> &required) {
  const auto &node=planner.nodes[ni];
  if (auto layout=joinedRegions.find({ni,0});layout!=joinedRegions.end() &&
      layout->second.first=="token_partition_east_first_planar") {
    const auto &value=node.outputs.front();
    const I word=s.target.memory().bytes_per_word;
    if(!node.partitionQueryIngress || value.dtype!="bf16" || value.shape.size()!=2 ||
       value.shape[0]%2 || value.shape[1]%word)
      throw GraphSramAllocationFailure("invalid partitioned matrix join at "+node.name);
    auto prototype=s.placement(layout->second.first,range(2),"both",0,0,value.size()/(2*word));
    allocate({ni,0},value,"both",1,prototype,required);
    return;
  }
  auto preferred=required;
  const auto peers=independentPortPeers.find(ni);
  if(node.matmulLhsJoin && peers!=independentPortPeers.end()) {
    for(const auto &[source,output]:peers->second) {
      if(source<=ni || output!=0)continue;
      const auto &peer=planner.nodes[source];
      if(!peer.mirroredJoin || peer.inputs.size()!=1 || peer.inputs[0].refs.empty() ||
         !planarJoinConsumers(source))continue;
      const auto &view=peer.inputs[0];const auto ref=view.refs.front();
      const Key key{ref.node,ref.output};
      const auto resident=live.find(key);
      if(resident==live.end() || text(resident->second,"kind")!="fp16_pair_planar" ||
         llvm::is_contained(preferred,resident->second))continue;
      std::string reason;
      if(analyzePlanarView(view,resident->second,reason))preferred.push_back(resident->second);
    }
  }
  if(preferred.size()!=required.size()) {
    try {
      allocate({ni,0},node.outputs[0],"both",1,{},preferred);
      return;
    } catch(const GraphSramAllocationFailure &) {
      // The peer's original materialization remains legal if capacity
      // requires reusing its source queues at distinct addresses.
    }
  }
  allocate({ni,0},node.outputs[0],"both",1,{},required);
}

// A join is a request for an operand view, not an unconditional expanded
// buffer. For matrix consumers, repeated logical rows can share storage.
bool planCompactPlanarJoin(I ni,const std::vector<mlir::DictionaryAttr>& otherQueues) {
  auto &node=planner.nodes[ni];const auto &value=node.inputs[0];
  node.viewReason="consumer_requires_materialized_layout";
  if(!node.matmulLhsJoin || value.dtype!="bf16" || value.shape!=V{64,32} ||
     value.refs.size()!=2048)return false;
  // The compact view is exposed only to consumers with the access-plan
  // contract. Unsupported/export consumers must retain normal storage.
  if(!planarJoinConsumers(ni))return false;
  const auto access=fc::plan::compactMxmRows(value.refs);
  if (!access) {node.viewReason="no_affine_compact_rows";return false;}
  bindCompactMxmRows(ni,otherQueues,*access);
  return true;
}

void bindCompactMxmRows(I ni,const std::vector<mlir::DictionaryAttr>& otherQueues,const ReadPlan &access) {
  auto &node=planner.nodes[ni];
  const auto &value=node.inputs[0];
  V selected;
  for (I row=0;row<access.rows;++row) {
    const I next=I(selected.size())/32;
    const I address=access.address(row,0);
    if (address<0 || address>next) throw GraphSramAllocationFailure("invalid compact MXM row order at "+node.name);
    if (address==next) for (I lane=0;lane<32;++lane) selected.push_back(row*32+lane);
  }
  node.materializedView=view(value,selected,{I(selected.size())/32,32});
  auto home=allocate({ni,0},*node.materializedView,"both",1,{},otherQueues);
  cache[{ni,0}]=live[{ni,0}]=withPlanarRead(home,access);
  node.viewReason="compact_unique_rows_with_affine_read";
}
