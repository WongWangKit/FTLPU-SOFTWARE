// Move only closed, page-local activations. Keep their ordinary lowering,
// SRAM liveness and weight rendezvous; physical placement proves the overlap.
void orderProjectionActivations(Planner &planner,std::vector<Tensor> &finals,
                                bool consumersEnabled,bool pageSumsEnabled) {
  auto &nodes=planner.nodes;
  const I count=nodes.size();
  std::map<I,V> after,before;
  std::set<I> moved;
  for(I bias=0;consumersEnabled && bias<count;++bias) {
    const auto &b=nodes[bias];
    if(!b.projectionBias || b.inputs[0].refs.empty())continue;
    const auto &refs=b.inputs[0].refs;
    const I page=refs.front().node,next=page+1;
    if(next>=bias || nodes[page].projectionPageFamily<0 ||
       nodes[next].projectionPageFamily!=nodes[page].projectionPageFamily ||
       !llvm::all_of(refs,[&](const Ref &r){return r.node==page;}))continue;
    V joins,consumers;
    std::set<I> prepared{bias},computed;
    for(I i=bias+1;i<count;++i)if(nodes[i].activationBias==bias) {
      const auto &candidate=nodes[i];
      // A view can include a neighboring projection page, even when the
      // arithmetic tile was tagged with this bias. Keep the original order
      // whenever a producer is unavailable at the proposed insertion point.
      const auto ready=[&](const Tensor &value) {
        for(const auto &[id,output]:value.refs.producers())
          if(id>page && !prepared.count(id) && !(candidate.module && computed.count(id)))
            return false;
        return true;
      };
      if(!llvm::all_of(candidate.inputs,ready) ||
         (candidate.materializedView && !ready(*candidate.materializedView)))continue;
      if(candidate.module) {consumers.push_back(i);computed.insert(i);}
      else {joins.push_back(i);prepared.insert(i);}
    }
    if(consumers.empty())continue;
    const I table=b.inputs[1].refs.front().node;
    if(nodes[table].module || nodes[table].inputs.size()!=1 || !nodes[table].inputs[0].external())continue;
    if(table>page && moved.insert(table).second)before[page].push_back(table);
    after[page].push_back(bias);moved.insert(bias);
    for(I j:joins){after[page].push_back(j);moved.insert(j);}
    auto &work=after[next];
    work.insert(work.begin(),consumers.begin(),consumers.end());
    for(I j:consumers){moved.insert(j);nodes[j].activationWindow=next;}
    nodes[next].opensActivationWindow=true;
    auto task=*nodes[next].function.getOps<fc::tensor::ProjectionTaskOp>().begin();
    mlir::NamedAttrList config(task.getConfig());
    config.set("activation_page_overlap",mlir::BoolAttr::get(&planner.context,true));
    task->setAttr("config",config.getDictionary(&planner.context));
  }
  // The next W8 page can start as soon as its operands are resident. Move
  // the previous sum past that page only when it is not one of its inputs.
  // Liveness is then planned in the new order, before physical scheduling.
  for (I i=1;pageSumsEnabled && i+1<count;++i) {
    auto &sum=nodes[i];
    auto &page=nodes[i+1];
    if (!sum.pairedPageSum || !page.module || page.projectionPageFamily<0 ||
        page.parallel>=0 || page.projectionConvGroup>=0 || page.projectionSolvePeer>=0 ||
        page.opensActivationWindow || moved.count(i) || moved.count(i+1) ||
        page.inputs.size()!=2 || page.inputs[1].dtype!="i8" || page.inputs[0].shape.size()!=2 ||
        page.inputs[0].shape[0]!=planner.target.throughput().mxm_rows) continue;
    // Adjacent token stripes share one resident weight page. Inserting an
    // ALU node between them would issue a second DDR load for that page.
    I anchor=i+1;
    while (page.projectionWeightGroup>=0 && anchor+1<count &&
           nodes[anchor+1].projectionWeightGroup==page.projectionWeightGroup) ++anchor;
    I firstSum=i;
    while (firstSum>0 && nodes[firstSum-1].pairedPageSum && !moved.count(firstSum-1))
      --firstSum;
    bool independent=true;
    for (I n=i+1;n<=anchor && independent;++n) {
      const auto &stripe=nodes[n];
      independent=!moved.count(n) && !stripe.opensActivationWindow &&
          !llvm::any_of(stripe.inputs,[&](const Tensor &x){
            return llvm::any_of(x.refs.producers(),[&](Key key){
              return key.first>=firstSum && key.first<=i;
            });});
    }
    if (!independent) continue;
    auto &lastPage=nodes[anchor];
    auto projections=lastPage.function.getOps<fc::tensor::ProjectionTaskOp>();
    if (projections.empty()) continue;
    auto task=*projections.begin();
    if (!task.getConfig().get("rhs_block_scales")) continue;
    for (I j=firstSum;j<=i;++j) {
      if (anchor>i+1)
        planner.strategySelections.push_back(J{{"node",nodes[j].name},{"selected","page_sum_after_shared_weight_group"},
          {"weight_consumers",anchor-i},{"last_weight_consumer",lastPage.name}});
      moved.insert(j);
      after[anchor].push_back(j);
      nodes[j].activationWindow=anchor;
    }
    lastPage.opensActivationWindow=true;
    mlir::NamedAttrList config(task.getConfig());
    config.set("paired_sum_overlap",mlir::BoolAttr::get(&planner.context,true));
    task->setAttr("config",config.getDictionary(&planner.context));
  }
  if(moved.empty())return;
  V order,remap(count);
  for(I i=0;i<count;++i)if(!moved.count(i)){
    for(I j:before[i])order.push_back(j);
    order.push_back(i);
    for(I j:after[i])order.push_back(j);
  }
  for(I i=0;i<count;++i)remap.at(order.at(i))=i;
  const auto fix=[&](Tensor &t){t.refs.remapNodes([&](I i){return remap.at(i);});};
  std::vector<Node> sorted;sorted.reserve(count);
  for(I i:order){
    auto &n=nodes[i];
    for(auto &t:n.inputs){fix(t);for(const auto &r:t.refs)
      if(r.node>=remap[i])throw std::runtime_error("projection activation order violates SSA");}
    for(auto &t:n.outputs)fix(t);
    if(n.materializedView)fix(*n.materializedView);
    for(I *id:{&n.activationBias,&n.activationWindow,&n.parallel,&n.pointwiseGroup,
               &n.projectionPageFamily,&n.projectionSolvePeer,&n.projectionConvGroup})
      if(*id>=0)*id=remap.at(*id);
    sorted.push_back(std::move(n));
  }
  for(auto &t:finals)fix(t);
  nodes=std::move(sorted);
}

// Consume completed projection page i while page i+1 executes. A statistics
// node owns the complete page's preparation and reductions, so its K staging
// is shared and no partial consumer is launched before its producer finishes.
bool planProjectionPageConsumerOverlap(Planner &planner,std::vector<Tensor> &finals) {
  auto &nodes=planner.nodes;const I count=nodes.size();
  std::map<I,V> after,before;
  std::set<I> moved;
  for(I i=0;i<count;++i) {
    const auto &n=nodes[i];
    if(!n.module || !n.function->hasAttr("ftlpu.projection_page_statistics") ||
        n.inputs.size()!=4 || n.inputs[1].refs.empty() || n.parallel>=0 || n.projectionConvGroup>=0)continue;
    const I producer=n.inputs[1].refs.front().node;
    if(producer<0 || producer+1>=count ||
        !llvm::all_of(n.inputs[1].refs,[&](const Ref &r){return r.node==producer && r.output==0;}))continue;
    const I next=producer+1;
    const auto &p=nodes[producer],&q=nodes[next];
    if(p.projectionPageFamily<0 || q.projectionPageFamily!=p.projectionPageFamily ||
        q.parallel>=0 || q.projectionSolvePeer>=0 || q.projectionConvGroup>=0 ||
        q.inputs.size()!=2 || q.inputs[0].shape!=p.inputs[0].shape ||
        q.inputs[0].dtype!="bf16" || q.inputs[1].dtype!="f8E4M3FN")continue;
    V ingress;bool independent=true;
    for(I operand:{0,2,3})for(const auto &ref:n.inputs[operand].refs) {
      const auto &source=nodes[ref.node];
      if(source.module || source.inputs.size()!=1 || !source.inputs[0].external()) {independent=false;break;}
      if(ref.node>next && !llvm::is_contained(ingress,ref.node))ingress.push_back(ref.node);
    }
    if(!independent)continue;
    for(I source:ingress)if(moved.insert(source).second)before[next].push_back(source);
    after[next].push_back(i);moved.insert(i);
  }
  if(after.empty())return false;
  V order;
  for(I i=0;i<count;++i) {
    if(moved.count(i))continue;
    if(auto b=before.find(i);b!=before.end())order.insert(order.end(),b->second.begin(),b->second.end());
    order.push_back(i);
    if(auto a=after.find(i);a!=after.end())order.insert(order.end(),a->second.begin(),a->second.end());
  }
  V remap(count);for(I i=0;i<count;++i)remap[order[i]]=i;
  std::map<I,I> groups;
  for(const auto &[page,consumers]:after) {
    groups[page]=page;
    auto op=*nodes[page].function.getOps<fc::tensor::ProjectionTaskOp>().begin();
    mlir::NamedAttrList config(op.getConfig());
    config.set("projection_vector_overlap",mlir::BoolAttr::get(&planner.context,true));
    config.set("projection_consumer_overlap",mlir::BoolAttr::get(&planner.context,true));
    op->setAttr("config",config.getDictionary(&planner.context));
    nodes[page].function->removeAttr("ftlpu.imem_drain_after");
    for(I child:consumers) {
      groups[child]=page;
      nodes[child].function->removeAttr("ftlpu.imem_drain_after");
    }
    nodes[consumers.back()].function->setAttr("ftlpu.imem_drain_after",mlir::UnitAttr::get(&planner.context));
  }
  const auto remapTensor=[&](Tensor &t){t.refs.remapNodes([&](I node){return remap.at(node);});};
  std::vector<Node> reordered;reordered.reserve(count);
  for(I old:order) {
    auto &n=nodes[old];for(auto &a:n.inputs)remapTensor(a);for(auto &a:n.outputs)remapTensor(a);
    for(I *id:{&n.parallel,&n.pointwiseGroup,&n.projectionPageFamily,&n.projectionSolvePeer,&n.projectionConvGroup})
      if(*id>=0)*id=remap.at(*id);
    if(auto group=groups.find(old);group!=groups.end()) {
      n.projectionConvGroup=remap[group->second];n.projectionVectorMember=true;
    }
    reordered.push_back(std::move(n));
  }
  for(auto &a:finals)remapTensor(a);nodes=std::move(reordered);return true;
}

// Hoist pure external-input coefficient arithmetic beside a later FP8 page.
// This is a logical SSA reorder, before liveness, placement or instruction
// emission. Queue/SR/weight-bank proofs below still decide whether it runs
// concurrently. No dependent projection consumer is moved ahead of its data.
bool planExternalProjectionVectorOverlap(Planner &planner,std::vector<Tensor> &finals) {
  auto &nodes=planner.nodes;const I count=nodes.size();
  I projection=-1;
  for(I i=count-1;i>=0;--i) {
    auto &n=nodes[i];
    if(!n.module || n.parallel>=0 || n.projectionSolvePeer>=0 || n.projectionConvGroup>=0 ||
        n.inputs.size()!=2 || n.outputs.size()!=1 || n.inputs[0].shape.size()!=2 ||
        n.inputs[0].shape[0]!=32 || n.inputs[0].dtype!="bf16" || n.inputs[1].dtype!="f8E4M3FN" ||
        !n.inputs[1].external() || n.outputs[0].shape[1]%64)continue;
    auto ops=n.function.getOps<fc::tensor::ProjectionTaskOp>();
    if(std::distance(ops.begin(),ops.end())!=1 || (*ops.begin()).getKind()!="linear")continue;
    auto op=*ops.begin();
    if(auto replicated=op.getConfig().getAs<mlir::BoolAttr>("replicated_result");replicated && replicated.getValue())continue;
    auto policy=fc::target::mxm_execution_policy_from_operation(op.getOperation());
    if(mlir::failed(policy))continue;
    auto strategy=fc::target::plan_mxm_execution_strategy(
        {32,n.outputs[0].shape[1],n.inputs[0].shape[1],true,true,true,true},planner.target,*policy);
    if(mlir::succeeded(strategy) && strategy->uses_local_dequant()){projection=i;break;}
  }
  if(projection<0)return false;
  V moved;
  for(I i=projection+1;i<count;++i) {
    auto &n=nodes[i];
    if(!n.module || n.parallel>=0 || n.projectionSolvePeer>=0 || n.projectionConvGroup>=0 ||
        n.outputs.size()!=1 || n.outputs[0].dtype!="f32" || n.outputs[0].shape.size()!=2 ||
        n.outputs[0].shape[1]%32 || !n.function->hasAttr("ftlpu.vector_bf16_spill") ||
        n.function->hasAttr("ftlpu.imem_drain_after") || n.inputs.empty() ||
        !llvm::all_of(n.inputs,[](const Tensor &a){return a.external();}))continue;
    bool pure=true,arithmetic=false;
    for(auto &operation:n.function.front()) {
      if(llvm::isa<mlir::func::ReturnOp>(operation))continue;
      auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(operation);
      if(!alu || alu.getReduce() || (alu.getKind()!="multiply" && alu.getKind()!="add" && alu.getKind()!="subtract")) {pure=false;break;}
      arithmetic=true;
    }
    if(pure && arithmetic)moved.push_back(i);
  }
  if(moved.empty())return false;
  V order;for(I i=0;i<count;++i) {
    if(llvm::is_contained(moved,i))continue;
    order.push_back(i);if(i==projection)order.insert(order.end(),moved.begin(),moved.end());
  }
  V remap(count);for(I i=0;i<count;++i)remap[order[i]]=i;
  const I leader=remap[projection];
  auto op=*nodes[projection].function.getOps<fc::tensor::ProjectionTaskOp>().begin();
  mlir::NamedAttrList config(op.getConfig());
  config.set("projection_vector_overlap",mlir::BoolAttr::get(&planner.context,true));
  op->setAttr("config",config.getDictionary(&planner.context));
  // Keep the mandatory FP8 iMEM boundary, after the whole concurrent group.
  if(nodes[projection].function->hasAttr("ftlpu.imem_drain_after")) {
    nodes[projection].function->removeAttr("ftlpu.imem_drain_after");
    nodes[moved.back()].function->setAttr("ftlpu.imem_drain_after",mlir::UnitAttr::get(&planner.context));
  }
  const auto remapTensor=[&](Tensor &t){t.refs.remapNodes([&](I node){return remap.at(node);});};
  std::vector<Node> reordered;reordered.reserve(count);
  for(I old:order) {
    auto &n=nodes[old];for(auto &a:n.inputs)remapTensor(a);for(auto &a:n.outputs)remapTensor(a);
    for(I *id:{&n.parallel,&n.pointwiseGroup,&n.projectionPageFamily,&n.projectionSolvePeer,&n.projectionConvGroup})
      if(*id>=0)*id=remap.at(*id);
    if(old==projection || llvm::is_contained(moved,old)){n.projectionConvGroup=leader;n.projectionVectorMember=true;}
    reordered.push_back(std::move(n));
  }
  for(auto &a:finals)remapTensor(a);nodes=std::move(reordered);return true;
}

// Delay terminal FP32 pointwise work until an independent later projection.
// Plan the complete group before liveness and allocation; only exports may
// consume a delayed value, so the stable move preserves every SSA dependency.
void planProjectionVectorOverlap(Planner &planner, std::vector<Tensor> &finals) {
  auto enabled=planner.policies.getAs<mlir::BoolAttr>("ftlpu.projection_vector_overlap");
  auto consumer=planner.policies.getAs<mlir::BoolAttr>("ftlpu.projection_consumer_overlap");
  const bool vectors=enabled && enabled.getValue(),consumers=consumer && consumer.getValue();
  auto schedule=planner.policies.getAs<mlir::BoolAttr>("ftlpu.graph_schedule_overlap");
  const bool pageSums=planner.mxmBufferOverlap && (!consumer || consumers) &&
      (!schedule || schedule.getValue()) &&
      llvm::any_of(planner.nodes,[](const Node &n){return n.pairedPageSum;});
  if(!vectors && !consumers && !pageSums)return;
  const auto &target=planner.target;
  if((consumers || pageSums) && target.streams().streams_per_direction==32 && target.throughput().mxm_rows>32)
    orderProjectionActivations(planner,finals,consumers,pageSums);
  const auto &hw=target.throughput();
  if(target.memory().hemispheres!=2 || hw.mxms_per_hemisphere!=1 || hw.mxm_rows!=32 ||
     hw.mxm_prefill_weight_streams!=1 || hw.mxm_weight_buffers!=2 ||
     !target.supports_mxm_weight_activation_overlap() || target.streams().streams_per_direction!=32)
    return;
  if(consumers && planProjectionPageConsumerOverlap(planner,finals))return;
  if(!vectors)return;
  if(planExternalProjectionVectorOverlap(planner,finals))return;
  auto &nodes=planner.nodes;
  const I count=nodes.size();
  std::set<I> consumed, exported;
  for(const auto &node:nodes)for(const auto &input:node.inputs)
    for(const auto &ref:input.refs)consumed.insert(ref.node);
  for(const auto &output:finals)for(const auto &ref:output.refs)exported.insert(ref.node);
  V terminal;
  for(I i=0;i<count;++i) {
    auto &node=nodes[i];
    if(!node.module || node.parallel>=0 || node.projectionSolvePeer>=0 ||
       node.projectionConvGroup>=0 || consumed.count(i) || !exported.count(i) ||
       node.outputs.size()!=1 || node.outputs[0].dtype!="f32" ||
       node.outputs[0].shape.size()!=2 || node.outputs[0].shape[1]%32 ||
       !node.function->hasAttr("ftlpu.vector_bf16_spill"))continue;
    bool pointwise=true, arithmetic=false;
    for(auto &operation:node.function.front()) {
      if(llvm::isa<mlir::func::ReturnOp>(operation))continue;
      auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(operation);
      if(!op || op.getReduce() || (op.getKind()!="multiply" &&
          op.getKind()!="add" && op.getKind()!="subtract")) {pointwise=false;break;}
      arithmetic=true;
    }
    if(pointwise && arithmetic)terminal.push_back(i);
  }
  if(terminal.empty())return;
  I projection=-1;
  for(I i=count-1;i>terminal.front();--i) {
    auto &node=nodes[i];
    if(!node.module || node.parallel>=0 || node.projectionSolvePeer>=0 ||
       node.projectionConvGroup>=0)continue;
    auto ops=node.function.getOps<fc::tensor::ProjectionTaskOp>();
    if(std::distance(ops.begin(),ops.end())!=1)continue;
    auto op=*ops.begin();
    if(op.getKind()!="linear" || node.inputs.size()!=2 || node.outputs.size()!=1 ||
       node.inputs[0].shape.size()!=2 || node.inputs[1].shape.size()!=2 ||
       node.inputs[0].shape[0]!=32 || node.inputs[0].shape[1]%64 ||
       node.inputs[0].dtype!="bf16" || node.inputs[1].dtype!="i8" ||
       node.outputs[0].shape[1]%64 || !node.inputs[1].external())continue;
    if(auto replicated=op.getConfig().getAs<mlir::BoolAttr>("replicated_result");
       replicated && replicated.getValue())continue;
    auto policy=fc::target::mxm_execution_policy_from_operation(op.getOperation());
    if(mlir::failed(policy))continue;
    auto strategy=fc::target::plan_mxm_execution_strategy(
        {32,node.outputs[0].shape[1],node.inputs[0].shape[1],true,true,true,true},target,*policy);
    if(mlir::succeeded(strategy) && strategy->uses_local_dequant()) {projection=i;break;}
  }
  if(projection<0)return;
  V moved;
  for(I i:terminal)if(i<projection)moved.push_back(i);
  if(moved.empty())return;
  V order;
  for(I i=0;i<count;++i) {
    if(llvm::is_contained(moved,i))continue;
    order.push_back(i);
    if(i==projection)order.insert(order.end(),moved.begin(),moved.end());
  }
  V remap(count);
  for(I i=0;i<count;++i)remap[order[i]]=i;
  const I leader=remap[projection];
  auto op=*nodes[projection].function.getOps<fc::tensor::ProjectionTaskOp>().begin();
  mlir::NamedAttrList config(op.getConfig());
  config.set("projection_vector_overlap",mlir::BoolAttr::get(&planner.context,true));
  op->setAttr("config",config.getDictionary(&planner.context));
  auto remapTensor=[&](Tensor &tensor) {
    tensor.refs.remapNodes([&](I node){return remap.at(node);});
  };
  std::vector<Node> reordered;
  reordered.reserve(count);
  for(I old:order) {
    auto &node=nodes[old];
    for(auto &input:node.inputs)remapTensor(input);
    for(auto &output:node.outputs)remapTensor(output);
    if(node.projectionSolvePeer>=0)node.projectionSolvePeer=remap.at(node.projectionSolvePeer);
    if(node.projectionConvGroup>=0)node.projectionConvGroup=remap.at(node.projectionConvGroup);
    if(old==projection || llvm::is_contained(moved,old)) {
      node.projectionConvGroup=leader;
      node.projectionVectorMember=true;
    }
    reordered.push_back(std::move(node));
  }
  for(auto &output:finals)remapTensor(output);
  nodes=std::move(reordered);
}
