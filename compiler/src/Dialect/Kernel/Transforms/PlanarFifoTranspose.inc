// A causal window often consists of rows from several resident stripes.
// Resolve each capture beat independently so there is no intermediate
// gather buffer. A non-planar upstream producer keeps the ordinary staging
// path and still uses the same physical FIFO.
struct FifoCaptureWord {
  mlir::DictionaryAttr home;
  I offset, side; // -1 denotes a mirrored source.
};

std::optional<FifoCaptureWord> fifoCaptureWord(const Tensor &value,I row) {
  const I cols=value.shape[1],word=s.target.memory().bytes_per_word;
  const auto first=value.refs[row*cols];
  const auto home=cache.at({first.node,first.output});
  const auto &src=planner.nodes[first.node].outputs[first.output];
  const bool pair=text(home,"kind")=="fp16_hemisphere_pair_planar";
  const auto hemisphere=text(home,"hemisphere");
  if (text(home,"kind")=="token_partition_planar" && packedResultSides.count(first.node)) {
    const auto owners=home.getAs<mlir::ArrayAttr>("partition_row_sides");
    const auto slots=home.getAs<mlir::ArrayAttr>("partition_row_indices");
    const I height=field(home,"partition_storage_rows");
    if (!owners || !slots || src.shape.size()!=2 || height<=0 || hemisphere!="both" ||
        slices(home).size()!=2 || field(home,"address_stride")!=1 || field(home,"bank_tile_rows") ||
        home.get("planar_read") || home.get("storage_shape") || home.get("storage_offset") ||
        !fc::plan::fifoWordView(value.refs,row*cols,cols,src.shape[0],src.shape[1],word,false,-1))
      return {};
    const I logical=first.index/src.shape[1];
    if (logical>=I(owners.size()) || logical>=I(slots.size()))return {};
    const I side=llvm::cast<mlir::IntegerAttr>(owners[logical]).getInt();
    const I slot=llvm::cast<mlir::IntegerAttr>(slots[logical]).getInt();
    const I offset=(first.index%src.shape[1]/word)*height+slot;
    if(side!=packedResultSides.at(first.node).at(logical) || slot<0 || slot>=height ||
       offset>=field(home,"instruction_count")) return {};
    return FifoCaptureWord{home,offset,side};
  }
  if (src.shape.size()!=2 || (!pair && text(home,"kind")!="fp16_pair_planar") ||
      slices(home).size()!=2 || field(home,"address_stride")!=1 || (!pair && field(home,"bank_tile_rows")) ||
      home.get("planar_read") || home.get("storage_shape") || home.get("storage_offset") ||
      (hemisphere!="both" && hemisphere!="east" && hemisphere!="west")) return {};
  auto capture=fc::plan::fifoWordView(value.refs,row*cols,cols,src.shape[0],src.shape[1],word,
      pair,hemisphere=="both"?-1:int(hemisphere=="west"));
  if (!capture || capture->offset>=field(home,"instruction_count")) return {};
  const I stripe=field(home,"bank_tile_rows");
  auto readHome=stripe?s.change(home,J{{"bank",field(home,"bank")^((capture->offset/stripe)%2)},
                                       {"bank_tile_rows",0}}):home;
  return FifoCaptureWord{readHome,capture->offset,capture->side};
}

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
  if(!weightPingPong || !planner.quarterFifoPanels || memoryPlan.replaying() ||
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
    const auto clearPair=[&](mlir::ArrayAttr ports) {
      if(!ports || ports.size()!=2)return false;
      for(auto attr:ports) {
        auto home=llvm::dyn_cast<mlir::DictionaryAttr>(attr);
        if(!home)return false;
        auto planes=home.getAs<mlir::ArrayAttr>("slices");
        if(!planes || planes.empty() || llvm::any_of(planes,[](mlir::Attribute id) {
          return !llvm::isa<mlir::IntegerAttr>(id);
        }) || occupied(home))return false;
      }
      return true;
    };
    if(!clearPair(v.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch")))continue;
    // The second half of a split input uses two additional physical
    // queues. This is a placement preference only: replay the recorded
    // backing word and run the same timed checks even if it stays serial.
    if(!memoryPlan.replaying()) {
      const auto attr=v.function->getAttr("ftlpu.row_chain_continuations");
      if(bool(attr)!=v.function->hasAttr("ftlpu.stream_quarter_pairs"))continue;
      if(attr && !clearPair(llvm::dyn_cast<mlir::ArrayAttr>(attr)))continue;
    }
    possible=true;
  }
  if(!possible)return false;
  // Older bound Tensors list separate panel allocations.
  const Key key{ni,-630};
  if(memoryPlan.replaying()) {
    auto record=memoryPlan.peek();
    if(!record || record.get("name")!=s.b.getStringAttr("graph."+std::to_string(ni)+":-630"))return false;
  }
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
    if(planner.fuseColumnProducts && node.mirroredJoin && competingReadPorts.count({ni,i}))
      concurrent=sharedReadExclusions({ni,i},std::move(concurrent));
    try {
      node.out.push_back(allocate({ni,i},node.outputs[i],node.mirroredJoin?"both":"east",1,{},concurrent));
    } catch (const GraphSramAllocationFailure &) {
      if (concurrent.empty()) throw;
      node.out.push_back(allocate({ni,i},node.outputs[i],node.mirroredJoin?"both":"east",1));
    }
  }
}

// Two dependent transposes form a single fenced scheduling region.
// Only shift the second capture. Both write trains and both source
// walks remain ordinary, complete ICU commands.
struct PanelCapture {
  I node=-1, launch=0, end=0;
  bool early=false;
  I alignedFloor=-1;
  std::map<I,I> lastWrite;
  mlir::Operation *last=nullptr;
} panels;

bool joinPanelCapture(I ni) {
  if(ni<=0 || panels.node!=ni-1 || !graphRegion || graphRegion->node!=ni-1 ||
     !graphRegion->barrier.empty() || panels.end!=s.cursor ||
     panels.last!=&s.function.front().back() || activeActivationPage>=0 ||
     !weightPingPong || ni>lastPrefetchConsumer || inResidentAttention) return false;
  const auto &prev=planner.nodes[ni-1], &next=planner.nodes[ni];
  if(!prev.fifoPanelRows || !prev.gatheredFifo || !next.gatheredFifo ||
     prev.deviceTaskDrain || next.deviceTaskDrain ||
     prev.mirroredJoin || !next.mirroredJoin || prev.drainedFifoTile || next.drainedFifoTile ||
     prev.parallel>=0 || next.parallel>=0 || prev.activationWindow>=0 || next.activationWindow>=0 ||
     prev.residentAttention || next.residentAttention || (prev.outputs.size()!=3 && prev.outputs.size()!=5) ||
     next.outputs.size()!=1 || next.inputs.size()!=1 || next.fifoCaptureSide!=0 ||
     !next.in.empty() || !prev.in.empty() || prev.inputs.size()!=1) return false;
  const I width=s.target.memory().bytes_per_word;
  const auto &v=next.inputs[0];
  if(v.shape!=V{width,width})return false;
  const I part=prev.fifoPanelRows, prefix=width-I(prev.outputs.size()-1)*part;
  if(part<=0 || prefix<=0 || prefix>part)return false;
  for(I i=0;i<width;++i) {
    const auto r=v.refs[i*width];
    if(i<prefix) {
      if(r.node<0 || r.node>=ni-1)return false;
    } else if(r.node!=ni-1 || r.output!=(i-prefix)/part ||
              r.index!=((i-prefix)%part)*width)return false;
  }
  // A panel pair must not issue into a dynamically leased weight queue.
  for(const auto *entry:{&prev,&next}) {
    for(auto home:entry->out)
      for(I slice:slices(home))if(dynamicPageSlices.count(slice))return false;
    const auto &source=entry->inputs.front();
    for(I row=0;row<source.shape[0];++row) {
      auto capture=fifoCaptureWord(source,row);
      if(!capture)return false;
      for(I slice:slices(capture->home))if(dynamicPageSlices.count(slice))return false;
    }
  }
  graphRegion->barrier="fifo_panel_capture";
  graphRegion->panelConsumer=ni;
  return true;
}

void emitGatheredFifo(I ni, mlir::Operation *conversionBegin=nullptr,
                      mlir::Operation *conversionEnd=nullptr) {
  auto &node=planner.nodes[ni];
  const auto &value=node.inputs.front();
  const I rows=value.shape[0],cols=value.shape[1],word=s.target.memory().bytes_per_word;
  const I sl=s.target.throughput().tile_rows,streams=s.target.streams().streams_per_direction;
  if (streams<18) throw std::runtime_error("planar FIFO requires capture stream 16/17");
  I begin=s.cursor;const I sourceSide=std::max<I>(0,node.fifoCaptureSide);
  if (!node.in.empty()) materialize(value,node.in.front());
  // Affine runs are complete MEM instructions. Identical source words
  // (spatial padding and the FIFO tail) use a zero address stride.
  struct Run {mlir::DictionaryAttr home;I beat,addr,count,stride;};
  std::vector<Run> runs;
  for (I i=0;i<word;++i) {
    const I row=std::min(i,rows-1);
    mlir::DictionaryAttr home;
    I offset=row;
    if (i>=rows && node.inputs.size()==2) {
      const auto zero=node.inputs[1].refs.front();
      home=cache.at({zero.node,zero.output});
      offset=0;
    } else if (!node.in.empty()) home=node.in.front();
    else {
      const auto capture=fifoCaptureWord(value,row).value();
      home=capture.home;
      offset=capture.offset;
    }
    if(node.in.empty() && i<rows) {
      const auto r=value.refs[row*cols];
      if(captureBirth.count(r.node)) {
        const auto &owner=planner.nodes[r.node];
        if(r.output<0 || r.output>=I(owner.out.size()) || home!=owner.out[r.output])
          throw std::runtime_error("invalid retained FIFO panel view");
        home=cache.at({r.node,-630});
        offset+=r.output*owner.fifoPanelRows;
        if(offset<0 || offset>=field(home,"instruction_count"))
          throw std::runtime_error("retained FIFO panel row outside backing word");
      }
    }
    const I addr=field(home,"base_row")+offset;
    if (!runs.empty() && runs.back().home==home) {
      auto &last=runs.back(); const I delta=addr-last.addr;
      if (last.count==1 && delta>=0) last.stride=delta;
      if (delta==last.count*last.stride) {++last.count;continue;}
    }
    runs.push_back({home,i,addr,1,0});
  }
  using E=fc::target::StreamEndpoint;using D=fc::target::StreamDirection;
  I capture=s.cursor+1;
  for (const auto &run:runs) for (I slice:slices(run.home))
    capture=std::max(capture,s.cursor+1+s.target.transport_latency(E::Mem,E::SxmInput,D::East,slice).value()-run.beat);
  // Only the input walk may overlap a serial conversion. Its two
  // outward lanes must be unused even on the opposite direction of
  // the VXM boundary. Reserve the entire source slice across banks.
  // No SXM result is released until after the original serial cut.
  I alignedFloor=-1;
  bool longFrame=false;
  bool concurrentInput=false;
  constexpr I capturePort=18;
  const I latency = ftlpu::sxm_fifo::first_output_cycle(word, sl);
  if(conversionBegin && conversionEnd && graphRegion && graphRegion->barrier.empty() &&
     node.fifoPanelRows && node.in.empty() && !node.mirroredJoin &&
     node.residentComputeRegion && node.activationWindow<0 && node.parallel<0 &&
     !node.deviceTaskDrain && !node.drainedFifoTile && !node.residentAttention &&
     activeActivationPage<0 && ni<=lastPrefetchConsumer && weightPingPong &&
     streams==32 && runs.size()==1 && rows==word && runs[0].stride==1 &&
     node.inputs.size()==1 && !value.external() && value.refs.producers().size()==1 &&
     value.refs.front().node>=0 && value.refs.front().node<ni-1) {
    const auto ids=slices(runs.front().home);
    I launch=-1;
    bool safe=ids.size()==2 && llvm::none_of(ids,[&](I id){return dynamicPageSlices.count(id);});
    for(auto home:node.out)for(I id:slices(home))if(dynamicPageSlices.count(id))safe=false;
    for(auto *op=conversionBegin->getNextNode();op;op=op->getNextNode()) {
      if(auto m=llvm::dyn_cast<fc::schedule::MemTransferOp>(op)) {
        const I lane=m.getPackedStream()%streams;
        if((lane>=capturePort && lane<capturePort+2) ||
           (I(m.getHemisphere())==sourceSide && llvm::is_contained(ids,m.getSlice())) ||
           dynamicPageSlices.count(m.getSlice()))safe=false;
      } else if(llvm::isa<fc::schedule::NativeVxmFramesOp>(op)) {
        if(launch>=0 || !op->hasAttr("output_each"))safe=false;
        launch=integer(op,"cycle");
      } else if(!llvm::isa<fc::schedule::BindingOp>(op))safe=false;
      if(op==conversionEnd)break;
    }
    // The only intervening operations may be untimed binding records.
    for(auto *op=conversionEnd->getNextNode();op;op=op->getNextNode())
      if(!llvm::isa<fc::schedule::BindingOp>(op) || op->hasAttr("cycle") ||
         op->hasAttr("start"))safe=false;
    if(safe && launch>=0 && launch<s.cursor) {
      const I flight=physicalStreamFlight();
      const I lead=capture-begin;
      const I earliest=std::max<I>({launch+flight+lead,producerReady.at(ni)+lead,
                                     s.cursor+flight-latency});
      if(earliest<capture) {
        capture=earliest;
        begin=capture-lead;
        concurrentInput=true;
        if(captureBirth.count(ni) && ni+1<I(planner.nodes.size()) &&
           planner.nodes[ni+1].inputs.size()==1 && !planner.nodes[ni+1].inputs[0].refs.empty()) {
          const auto prefix=planner.nodes[ni+1].inputs[0].refs.front();
          auto prior=cache.at({prefix.node,prefix.output});
          auto here=cache.at({ni,-630});
          bool clear=true;
          for(auto *op=conversionBegin->getNextNode();op;op=op->getNextNode()) {
            if(auto m=llvm::dyn_cast<fc::schedule::MemTransferOp>(op))
              if(!m.getHemisphere() && (llvm::is_contained(slices(prior),I(m.getSlice())) ||
                 llvm::is_contained(slices(here),I(m.getSlice()))))clear=false;
            if(op==conversionEnd)break;
          }
          if(auto previous=captureInFrame(ni,lead,sourceSide,runs.front().home)) {
            // Reuse the serial conversion's unused input pair for the join.
            // All its results must still wait for the old launch frontier.
            if(clear)alignedFloor=std::max<I>(launch+flight,s.cursor+flight-latency);
            capture=*previous;
            begin=capture-lead;
            longFrame=true;
          }
        }
      }
    }
  }
  if(graphRegion && graphRegion->panelConsumer==ni && panels.end==s.cursor &&
      !panels.early && panels.last==&s.function.front().back() && streams==32) {
    // The previous capture streams are retired before reusing them.
    // The SXM output and the second input use disjoint directional SRs.
    // On every touched slice wait for the entire previous store (all
    // superlanes, both banks) followed by the ICU refill interval.
    const I lead=capture-begin;
    I earliest=panels.launch+word+2*sl+physicalIcuRefill()+lead;
    for(const auto &run:runs)for(I slice:slices(run.home)) {
      auto pos=panels.lastWrite.find(slice);
      if(pos==panels.lastWrite.end())continue;
      const I travel=s.target.transport_latency(E::Mem,E::SxmInput,D::East,slice).value();
      earliest=std::max<I>(earliest,pos->second+sl+physicalIcuRefill()+travel-run.beat);
    }
    if(earliest<capture) {
      capture=earliest;
      begin=capture-lead;
    }
  }
  if(graphRegion && graphRegion->panelConsumer==ni && panels.alignedFloor>=0 &&
     panels.end==s.cursor && panels.last==&s.function.front().back() &&
     runs.size()==2 && runs[0].stride==1 && runs[1].stride==1 &&
     runs[0].count==planner.nodes[ni-1].fifoPanelRows &&
     runs[0].home==cache.at(captureBirth.count(value.refs.front().node)?
        Key{value.refs.front().node,-630}:Key{value.refs.front().node,value.refs.front().output}) &&
     runs[1].home==cache.at({ni-1,-630})) {
    I lead=1;
    for(const auto &run:runs)for(I id:slices(run.home))
      lead=std::max<I>(lead,1+s.target.transport_latency(E::Mem,E::SxmInput,D::East,id).value()-run.beat);
    I earliest=std::max<I>(panels.alignedFloor,producerReady.at(ni))+lead;
    earliest=std::max(earliest,panels.launch+word+2*sl+physicalIcuRefill()+lead);
    for(const auto &run:runs)for(I id:slices(run.home)) {
      auto store=panels.lastWrite.find(id);
      if(store!=panels.lastWrite.end()) {
        const I travel=s.target.transport_latency(E::Mem,E::SxmInput,D::East,id).value();
        earliest=std::max<I>(earliest,store->second+sl+physicalIcuRefill()+travel-run.beat);
      }
    }
    if(earliest<capture) {
      capture=earliest;
      begin=capture-lead;
      concurrentInput=true;
    }
  }
  panels=PanelCapture{};
  // In a multi-engine window, leave the two product heads on SR
  // 0..3 and 16..19, passive transfers on 20..21 and MXM on 24..31.
  const bool activation=node.activationWindow>=0 &&
      residentPageRoute(planner.nodes[node.activationWindow]);
  const bool duringGate=activation &&
      !planner.nodes[node.activationWindow+1].residentActivationTileCommands;
  const I port=longFrame?22:activation?(duringGate?20:6):node.activationWindow>=0?2:4;
  const I inputPort=activation?22:concurrentInput?capturePort:16;
  s.emit("sxm",J{{"cycle",capture},{"hemisphere",sourceSide},{"opcode","transpose"},
      {"source_streams",s.array({inputPort,inputPort+1})},{"destination_streams",s.array({streams+port,streams+port+1})},
      {"permute_map",s.array(V(word,0))},{"weight_layout","vector_columns"}});
  for (const auto &run:runs) {
    auto from=s.change(run.home,J{{"hemisphere",sourceSide?"west":"east"}});
    const auto ids=slices(from);
    for (I b=0;b<2;++b) {
      const I rd=capture+run.beat-s.target.transport_latency(E::Mem,E::SxmInput,D::East,ids[b]).value();
      s.mem(rd,from,b,"read",run.addr,inputPort+b,{run.count,1,1},{run.stride,0,0});
    }
  }
  // Intermediate features stay local. Tap the same inward result stream
  // at both physical memories only when the two MXMs require a copy.
  for (I side=0;side<(node.mirroredJoin?2:1);++side) {
    I first=0;
    const bool joined=captureBirth.count(ni);
    for (I i=0;i<(joined?1:I(node.out.size()));++i) {
      auto to=s.change(joined?cache.at({ni,-630}):node.out[i],J{{"hemisphere",side?"west":"east"}});
      const auto ids=slices(to);
      const I count=joined?word:node.outputs[i].shape[0];
      for (I b=0;b<2;++b) {
        const bool cross=side!=sourceSide;
        const I travel=cross?s.target.transport_latency(E::SxmResult,E::VxmInput,D::West,0).value()+1+ids[b]/s.group:
                            s.target.transport_latency(E::SxmResult,E::Mem,D::West,ids[b]).value();
        const I wr=capture+latency+travel;
        const char *op = !cross && node.mirroredJoin ? "write_tap" : "write";
        s.mem(wr+first,to,b,op,field(to,"base_row"),(cross?0:streams)+port+b,{count,1,1},{1,0,0});
        if(node.fifoPanelRows)
          panels.lastWrite[ids[b]]=std::max<I>(panels.lastWrite[ids[b]],wr+first+count);
        s.cursor=std::max(s.cursor,wr+word+sl);
      }
      first+=count;
    }
  }
  nodeRanges.push_back(J{{"node",ni},{"name",node.name},{"direct_fifo_capture",node.in.empty()},
                         {"fifo_zero_rows",node.inputs.size()==2?word-rows:0},{"source_runs",I(runs.size())},{"capture_hemisphere",sourceSide?"west":"east"}});
  I lastWrite=0;
  if(longFrame)for(auto [id,t]:panels.lastWrite)lastWrite=std::max(lastWrite,t);
  const I timelineEnd=longFrame?lastWrite+sl-1+physicalStreamFlight():s.cursor;
  s.emit("timeline",J{{"start",begin},{"end",timelineEnd},{"name",node.name}});
  if(node.fifoPanelRows && !activation && node.in.empty()) {
    panels.node=ni;
    panels.early=longFrame;
    panels.alignedFloor=alignedFloor;
    panels.launch=capture;
    panels.end=s.cursor;
    panels.last=&s.function.front().back();
  }
  if (node.drainedFifoTile)
    s.emit("timeline",J{{"name","imem.drain.fifo_tile"},{"start",s.cursor-1},{"end",s.cursor}});
}

// Move a logical transpose using the target's streaming FIFO. Edge tiles
// capture a full physical word and commit only the logical destination rows.
bool movePlanarFifoTranspose(mlir::DictionaryAttr src, mlir::DictionaryAttr dst,
                             const V &fromShape, const V &toShape,
                             const V &ix, const V &pos) {
  const I word = s.target.memory().bytes_per_word, sl = s.target.throughput().tile_rows;
  const auto kind = text(src, "kind");
  if ((kind != "fp16_pair_planar" && kind != "fp32_quad_planar") ||
      kind != text(dst, "kind") || fromShape.size() != 2 || toShape.size() != 2 ||
      ix.empty() || ix.size() != pos.size() || field(src,"address_stride") != 1 ||
      field(dst,"address_stride") != 1 || s.target.streams().streams_per_direction < 18)
    return false;
  bool changesLane = false;
  for (size_t i=0; i<ix.size() && !changesLane; ++i)
    changesLane = ix[i]%fromShape[1]%word != pos[i]%toShape[1]%word;
  if (!changesLane) return false;
  struct Tile { I row, col, srcRow, srcCol, rows, cols, elements; };
  std::map<Key,Tile> tiles;
  for (size_t j = 0; j < ix.size(); ++j) {
    const I row = pos[j] / toShape[1], col = pos[j] % toShape[1];
    const I r = row % word, c = col % word;
    const I sourceRow=ix[j]/fromShape[1], sc=ix[j]%fromShape[1]-r;
    if (sc<0 || sc%word) return false;
    const Key key{row / word, col / word};
    const auto [it, inserted] = tiles.try_emplace(key, Tile{
        row - r, col - c, sourceRow-c, sc, std::min(word, toShape[0] - row + r),
        std::min(word, toShape[1] - col + c), 0});
    auto &t = it->second;
    if (t.srcRow<0 || t.srcCol!=sc || sourceRow!=std::min(t.srcRow+c,fromShape[0]-1)) return false;
    ++t.elements;
  }
  for (auto &[key,t] : tiles)
    if (t.rows*t.cols != t.elements || t.srcRow >= fromShape[0] ||
        t.srcCol+t.rows > fromShape[1]) return false;
  using E = fc::target::StreamEndpoint;
  using D = fc::target::StreamDirection;
  const auto fromH = text(src,"hemisphere"), toH = text(dst,"hemisphere");
  const I streams = s.target.streams().streams_per_direction;
  const I offset = ftlpu::software::sxm_timing::wide_tile::first_output_cycle(word, sl);
  for (auto &[key,t] : tiles) {
    const I fromWord = t.srcCol / word * fromShape[0] + t.srcRow;
    const I validCols=std::min(t.cols,fromShape[0]-t.srcRow);
    const I toWord = t.col / word * toShape[0] + t.row;
    const I start = s.cursor;
    for (I side = 0; side < 2; ++side) {
      const std::string h = side ? "west" : "east";
      if ((fromH != "both" && h != fromH) || (fromH == "both" && toH != "both" && h != toH)) continue;
      auto from = s.change(src,J{{"hemisphere",h}});
      const bool cross = toH != "both" && h != toH;
      auto to = s.change(dst,J{{"hemisphere",cross ? toH : h}});
      const auto ids = slices(from), outputs = slices(to);
      I lead = 1;
      for (I id : ids) lead = std::max(lead, 1 + *s.target.transport_latency(E::Mem,E::SxmInput,D::East,id));
      const I port = 4+side*2;
      std::map<I,Key> writes;
      I capture=start+lead;
      for (I p = 0; p < I(ids.size()); p += 2) {
        // FP32 uses two FIFO transactions. A different byte plane can live
        // in the same physical MEM ICU as the preceding transaction's output.
        // Choose the earliest FIFO capture whose two reads fit together.
        if (!cross && field(from,"bank")==field(to,"bank")) {
          I previous;
          do {
            previous=capture;
            for (I b=0; b<2; ++b) {
              const auto pending=writes.find(ids[p+b]);
              if (pending==writes.end()) continue;
              const I delay=*s.target.transport_latency(E::Mem,E::SxmInput,D::East,ids[p+b]);
              const I rd=capture-delay;
              const auto [begin,end]=pending->second;
              if (rd<end && begin<rd+word) capture=std::max(capture,end+delay);
            }
          } while (capture!=previous);
        }
        s.emit("sxm",J{{"cycle",capture},{"hemisphere",side},{"opcode","transpose"},
            {"source_streams",s.array({16,17})},{"destination_streams",s.array({streams+port,streams+port+1})},
            {"permute_map",s.array(V(word,0))},{"weight_layout","vector_columns"}});
        for (I b = 0; b < 2; ++b) {
          const I rd = capture - *s.target.transport_latency(E::Mem,E::SxmInput,D::East,ids[p+b]);
          const I addr = field(from,"base_row")+fromWord;
          s.mem(rd,from,p+b,"read",addr,16+b,{validCols,1,1},{1,0,0});
          if (validCols < word)
            s.mem(rd+validCols,from,p+b,"read",addr+validCols-1,16+b,{word-validCols,1,1},{0,0,0});
          const I latency = cross ?
              *s.target.transport_latency(E::SxmResult,E::VxmInput,D::West,0)+1+outputs[p+b]/s.group :
              *s.target.transport_latency(E::SxmResult,E::Mem,D::West,outputs[p+b]);
          const I wr = capture + offset + latency;
          writes[outputs[p+b]]={wr,wr+t.rows};
          s.mem(wr,to,p+b,"write",field(to,"base_row")+toWord,(cross?0:streams)+port+b,
                {t.rows,1,1},{1,0,0});
          s.cursor = std::max(s.cursor,wr+word+sl);
        }
        capture+=word;
      }
    }
    if (fromH != "both" && toH == "both") {
      const auto words = range(t.rows,toWord);
      s.copy(s.change(dst,J{{"hemisphere",fromH}}),
             s.change(dst,J{{"hemisphere",fromH=="east"?"west":"east"}}),words,words);
    }
  }
  return true;
}
