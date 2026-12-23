// Retain a complete word when a preceding stretch of independent native
// frames can hide its capture. Logical panels keep their individual SSA uses.
bool reserveCaptureWord(I ni) {
  const auto &a=planner.nodes[ni];
  const I word=s.target.memory().bytes_per_word;
  if(!weightPingPong || s.target.streams().streams_per_direction!=32 ||
     ni<2 || ni+1>=I(planner.nodes.size()) || !a.residentComputeRegion ||
     a.deviceTaskDrain || a.drainedFifoTile || a.activationWindow>=0 || a.parallel>=0 ||
     !a.gatheredFifo || a.mirroredJoin || a.outputs.size()!=5 ||
     a.fifoPanelRows*5!=word || a.inputs.size()!=1 || !a.in.empty())return false;
  auto &b=planner.nodes[ni+1];
  if(!b.gatheredFifo || !b.mirroredJoin || b.inputs.size()!=1 ||
     b.deviceTaskDrain || b.drainedFifoTile || b.parallel>=0 || b.activationWindow>=0 ||
     b.inputs[0].refs.empty())return false;
  const auto &source=a.inputs.front();
  if(source.external() || source.dtype!="bf16" || source.shape!=V{word,word} ||
     source.refs.empty() || source.refs.producers().size()!=1)return false;
  I first=ni;
  while(first>0) {
    const auto &v=planner.nodes[first-1];
    if(!v.module || !v.residentComputeRegion || v.deviceTaskDrain || v.parallel>=0 ||
       v.activationWindow>=0 || v.residentAttention || v.projectionConvGroup>=0)break;
    --first;
  }
  if(ni-first<3 || source.refs.front().node<0 || source.refs.front().node>=first ||
     first<1 || !planner.nodes[first-1].gatheredFifo)return false;
  I end=ni+1;
  for(I i=0;i<5;++i) {
    const Key k{ni,i};
    if(!last.count(k) || last.at(k)>=I(planner.nodes.size()) ||
       a.outputs[i].shape!=V{a.fifoPanelRows,word} ||
       a.outputs[i].dtype!="bf16" || consumersByValue[k].size()!=1 ||
       (i<4 && last.at(k)!=ni+1))return false;
    end=std::max(end,last.at(k));
  }
  // Filter out long captures whose source is already in use by every
  // independent two-head unary frame. The final test uses actual timed MEM.
  const auto original=source.refs.front();
  auto it=cache.find({original.node,original.output});
  if(it==cache.end())return false;
  const V inputIds=slices(it->second);
  const auto occupied=[&](mlir::DictionaryAttr port) {
    if(!port)return true;
    for(I id:slices(port))
      if(weightSlotSlices.count(id) || llvm::is_contained(inputIds,id))return true;
    return false;
  };
  bool possible=false;
  for(I j=first;j<ni-1 && !possible;++j) {
    auto &v=planner.nodes[j];
    if(v.inputs.size()!=1 || v.outputs.size()!=1 || v.in.size()!=1 || v.out.size()!=1 ||
       v.inputs.front().dtype!="f32" || v.outputs.front().dtype!="f32" ||
       occupied(v.in.front()) || occupied(v.out.front()))continue;
    auto q=v.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
    if(q && q.size()==2 && !occupied(llvm::cast<mlir::DictionaryAttr>(q[0])) &&
        !occupied(llvm::cast<mlir::DictionaryAttr>(q[1])))possible=true;
  }
  if(!possible)return false;
  // Older bound Tensors list separate panel allocations.
  const Key key{ni,-630};

  const auto prefix=b.inputs[0].refs.front();
  if(prefix.node<0 || prefix.node>=first || !cache.count({prefix.node,prefix.output}))return false;
  V avoid=slices(cache.at({prefix.node,prefix.output}));
  for(auto [k,home]:cache)
    if(k.first==ni-1 && home)
      for(I id:slices(home))avoid.push_back(id);
  for(I id:slices(cache.at({source.refs.front().node,source.refs.front().output})))avoid.push_back(id);
  for(I id:weightSlotSlices)avoid.push_back(id);
  last[key]=end;
  captureBirth[ni]=first;
  auto home=allocate(key,source,"east",1,{}, {}, {},avoid,false,false,true);
  if(!home) {
    captureBirth.erase(ni);
    last.erase(key);
    return false;
  }
  auto &out=planner.nodes[ni].out;
  for(I i=0;i<5;++i) {
    auto piece=s.change(home,J{{"base_row",field(home,"base_row")+i*a.fifoPanelRows},
                                 {"instruction_count",a.fifoPanelRows}});
    cache[{ni,i}]=piece;
    out.push_back(piece);
  }
  return true;
}

void planGatheredFifo(I ni) {
  auto &node=planner.nodes[ni];
  const auto &value=node.inputs.front();
  const I rows=value.shape[0],cols=value.shape[1],word=s.target.memory().bytes_per_word;
  I features=0;
  for (const auto &out:node.outputs) features+=out.shape[0];
  if (rows<1 || rows>word || cols<1 || cols>word || features!=cols ||
      node.outputs[0].shape[1]<rows || node.outputs[0].shape[1]>word)
    throw std::runtime_error("invalid planar FIFO rectangle");
  const auto selected=savedFifoReadSides.find(ni);
  bool direct=selected==savedFifoReadSides.end() || selected->second>=0;
  if (selected!=savedFifoReadSides.end()) node.fifoCaptureSide=selected->second;
  for (I row=0;direct && row<rows;++row) {
    auto capture=fifoCaptureWord(value,row);
    direct=capture && (capture->side<0 || node.fifoCaptureSide<0 || node.fifoCaptureSide==capture->side);
    if (direct && capture->side>=0) node.fifoCaptureSide=capture->side;
  }
  if (!direct) {
    if (selected!=savedFifoReadSides.end() && selected->second>=0)
      throw GraphSramAllocationFailure("cannot bind the selected FIFO capture side and source words at "+node.name);
    node.fifoCaptureSide=0;
    const Key scratch{ni,-1};last[scratch]=ni;
    node.in.push_back(allocate(scratch,value,"both",1));
  }
  if(direct && reserveCaptureWord(ni))return;
  std::vector<mlir::DictionaryAttr> concurrent;
  if (node.mirroredJoin) {
    if (auto found=consumersByValue.find({ni,0});found!=consumersByValue.end()) {
      for (I user:found->second) {
        const auto &consumer=planner.nodes[user];
        const auto planned=projectionWordReaders.find({ni,0});
        if(planned!=projectionWordReaders.end() && planned->second.count(user)) {
          excludeProjectionReadQueues(consumer,concurrent);
          continue;
        }
        if (!consumer.causalWindowProjection || consumer.projectionPageFamily<0) continue;
        concurrent.insert(concurrent.end(),consumer.out.begin(),consumer.out.end());
        concurrent.insert(concurrent.end(),consumer.workspaces.begin(),consumer.workspaces.end());
      }
    }
  }
  for (I i=0;i<I(node.outputs.size());++i) {
    // Preserve the previous tail read port even when placing the new tail.
    // Its write train lasts until the last beat of this capture.
    if(node.fifoPanelRows)concurrent.assign(node.out.begin(),node.out.end());
    if(node.fifoPanelRows && ni+1<I(planner.nodes.size())) {
      auto &next=planner.nodes[ni+1];
      if(next.gatheredFifo && next.inputs.size()==1 && next.mirroredJoin) {
        const auto prefix=next.inputs.front().refs.front();
        if(prefix.node>=0 && prefix.node<ni && cache.count({prefix.node,prefix.output}))
          concurrent.push_back(cache.at({prefix.node,prefix.output}));
      }
    }
    try {
      node.out.push_back(allocate({ni,i},node.outputs[i],node.mirroredJoin?"both":"east",1,{},concurrent));
    } catch (const GraphSramAllocationFailure &) {
      if (concurrent.empty()) throw;
      node.out.push_back(allocate({ni,i},node.outputs[i],node.mirroredJoin?"both":"east",1));
    }
  }
}
