static bool captureFrameCandidate(const Node &v) {
  return v.module && v.residentComputeRegion && !v.deviceTaskDrain && v.parallel<0 &&
         v.activationWindow<0 && !v.residentAttention && v.projectionConvGroup<0;
}

// Use the same structural limits for speculative route selection and
// binding. This is only a candidate until captureInFrame proves every beat.
I captureFrameStart(I ni) {
  const auto &a=planner.nodes[ni];
  const I word=s.target.memory().bytes_per_word;
  if(!weightPingPong || s.target.streams().streams_per_direction!=32 ||
     ni<2 || ni+1>=I(planner.nodes.size()) || !a.residentComputeRegion ||
     a.deviceTaskDrain || a.drainedFifoTile || a.activationWindow>=0 || a.parallel>=0 ||
     !a.gatheredFifo || a.mirroredJoin || a.outputs.size()!=5 ||
     a.fifoPanelRows*5!=word || a.inputs.size()!=1 || !a.in.empty())return -1;
  auto &b=planner.nodes[ni+1];
  if(!b.gatheredFifo || !b.mirroredJoin || b.inputs.size()!=1 ||
     b.deviceTaskDrain || b.drainedFifoTile || b.parallel>=0 || b.activationWindow>=0 ||
     b.inputs[0].refs.empty())return -1;
  const auto &source=a.inputs.front();
  if(source.external() || source.dtype!="bf16" || source.shape!=V{word,word} ||
     source.refs.empty() || source.refs.producers().size()!=1)return -1;
  I first=ni;
  while(first>0 && captureFrameCandidate(planner.nodes[first-1]))--first;
  if(ni-first<3 || source.refs.front().node<0 || source.refs.front().node>=first ||
     first<1 || !planner.nodes[first-1].gatheredFifo)return -1;
  return first;
}

// A split unary frame takes its second pair of inputs from the previous
// writer's auxiliary outputs. Keep its queues clear of the next FIFO read
// when the normal allocator can satisfy every existing lifetime and port.
std::set<I> preferredCaptureExclusions(I index,I output) {
  if(!weightPingPong || !planner.quarterFifoPanels ||
     index<=0 || index+2>=I(planner.nodes.size()) || output>-501)return {};
  const auto &node=planner.nodes[index];
  auto fn=node.function;
  if(!fn || !captureFrameCandidate(node) || node.inputs.size()!=1 || node.outputs.size()!=1 ||
     node.outputs[0].dtype!="f32")return {};
  const I slot=-500-output;
  auto planes=fn->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.row_chain_planes");
  if(!planes || slot>=I(planes.size()) || slot%2!=1 || planes.asArrayRef()[slot]!=4)return {};
  const I donor=fn->hasAttr("ftlpu.stream_quarter_pairs")?index:index+1;
  const auto &frame=planner.nodes[donor];
  auto reader=frame.function;
  if(!reader || !reader->hasAttr("ftlpu.stream_quarter_pairs") ||
     !reader->hasAttr("ftlpu.previous_row_chain_input") ||
     (donor!=index && !fn->hasAttr("ftlpu.keep_row_chain_output")))return {};
  I next=donor;
  while(next<I(planner.nodes.size()) && captureFrameCandidate(planner.nodes[next]))++next;
  if(next<=donor+1 || next+1>=I(planner.nodes.size()) || captureFrameStart(next)<0)return {};
  const auto ref=planner.nodes[next].inputs.front().refs.front();
  auto from=cache.find({ref.node,ref.output});
  if(from==cache.end() || !from->second)return {};
  const auto ids=slices(from->second);
  std::set<I> busy(weightSlotSlices.begin(),weightSlotSlices.end());
  busy.insert(ids.begin(),ids.end());
  return busy;
}

// Retain a complete word when a preceding stretch of independent native
// frames can hide its capture. Logical panels keep their individual SSA uses.
bool reserveCaptureWord(I ni) {
  const I first=captureFrameStart(ni);
  if(first<0)return false;
  const auto &a=planner.nodes[ni];
  auto &b=planner.nodes[ni+1];
  const auto &source=a.inputs.front();
  const I word=s.target.memory().bytes_per_word;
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
    // A mirrored capture may have a later affine reader even when no
    // column product is fused. Reserve its simultaneous operand queues
    // here, before the FIFO output address becomes part of the stream.
    if (node.mirroredJoin && competingReadPorts.count({ni,i}))
      concurrent=sharedReadExclusions({ni,i},std::move(concurrent));
    try {
      node.out.push_back(allocate({ni,i},node.outputs[i],node.mirroredJoin?"both":"east",1,{},concurrent));
    } catch (const GraphSramAllocationFailure &) {
      if (concurrent.empty()) throw;
      node.out.push_back(allocate({ni,i},node.outputs[i],node.mirroredJoin?"both":"east",1));
    }
  }
}
