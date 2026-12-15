llvm::json::Array privateStreamAllocations;

// A private MEM-to-FIFO input has two programmable endpoints. Recolor the
// pair only when every beat is accounted for and a ready peer benefits.
bool allocatePrivateSxmInputs(llvm::ArrayRef<mlir::Operation*> group,I index) {
  if(!graphScheduleEnabled || !graphScheduleBoundary.empty() || weightPingPong ||
     index<=lastPrefetchConsumer || activePrivateStreamFence(index))return false;
  I peer=index+1;
  while(peer<I(planner.nodes.size()) && !planner.nodes[peer].module)++peer;
  if(peer==I(planner.nodes.size()) || activePrivateStreamFence(peer))return false;
  auto &next=planner.nodes[peer];
  for(const auto &input:next.inputs)
    for(auto source:input.refs.producers())
      if(source.first>=index)return false;
  llvm::SmallVector<mlir::Operation*> peerVxm;
  for(auto op:next.function.getOps<fc::schedule::VxmOp>())peerVxm.push_back(op);
  if(peerVxm.empty())return false;
  const auto fixed=describePhysicalRegion(peerVxm);
  const auto sr=[](I stream){return "sr."+std::to_string(stream);};
  const auto penalty=[&](I base) {
    return I(fixed.windows.count(sr(base))+fixed.windows.count(sr(base+1)));
  };
  const I streams=s.target.streams().streams_per_direction;
  const I width=ftlpu::software::sxm_timing::wide_tile::width;
  // Return the duration of a completely dense stream of fixed-width
  // chunks. Splits across K or row groups do not change the proof.
  const auto denseBeats=[](mlir::Operation *op,I chunk) -> I {
    for(auto axis:{std::pair{"repeat_count","repeat_interval"},
                   std::pair{"wave_count","wave_interval"},std::pair{"group_count","group_interval"}}) {
      const I count=integer(op,axis.first,1);
      if(count<1 || (count>1 && integer(op,axis.second,1)!=chunk))return 0;
      if(count>std::numeric_limits<I>::max()/chunk)return 0;
      chunk*=count;
    }
    return chunk;
  };
  std::map<I,std::vector<fc::schedule::SxmOp>> bundles;
  for(auto *op:group)if(auto sxm=llvm::dyn_cast<fc::schedule::SxmOp>(op)) {
    auto src=sxm.getSourceStreams(),dst=sxm.getDestinationStreams();
    if(sxm.getOpcode()!="transpose" || sxm.getInputRow() || sxm.getOutputRow() || sxm.getOutputTile() ||
       src.size()!=2 || dst.size()!=2)continue;
    const I base=llvm::cast<mlir::IntegerAttr>(src[0]).getInt();
    if(base<0 || base+1>=streams || llvm::cast<mlir::IntegerAttr>(src[1]).getInt()!=base+1)continue;
    if(penalty(base))bundles[base].push_back(sxm);
  }
  bool changed=false;
  for(const auto &[old,consumers]:bundles) {
    llvm::SmallVector<fc::schedule::MemTransferOp> producers;
    std::set<mlir::Operation*> matched;
    std::set<I> destinations;
    bool complete=true;
    for(auto consumer:consumers) {
      matched.insert(consumer.getOperation());
      for(auto dst:consumer.getDestinationStreams())
        destinations.insert(llvm::cast<mlir::IntegerAttr>(dst).getInt()%streams);
      const I duration=denseBeats(consumer,width);
      if(!duration) {complete=false;break;}
      for(I byte=0;byte<2;++byte) {
        fc::schedule::MemTransferOp producer;
        for(auto *op:group) {
          auto read=llvm::dyn_cast<fc::schedule::MemTransferOp>(op);
          if(!read || read.getOpcode()!="read" || read.getPackedStream()!=old+byte ||
             read.getHemisphere()!=consumer.getHemisphere() || read.getWeightPage() ||
             read->hasAttr("runtime_prefetch") || denseBeats(read,1)!=duration)continue;
          auto delay=s.target.transport_latency(fc::target::StreamEndpoint::Mem,
              fc::target::StreamEndpoint::SxmInput,fc::target::StreamDirection::East,read.getSlice());
          if(!delay || I(read.getCycle())+*delay!=I(consumer.getCycle()))continue;
          if(producer) {complete=false;break;}
          producer=read;
        }
        if(!complete || !producer || !matched.insert(producer.getOperation()).second) {complete=false;break;}
        producers.push_back(producer);
      }
      if(!complete)break;
    }
    if(!complete)continue;
    llvm::SmallVector<mlir::Operation*> other;
    for(auto *op:group)if(!matched.count(op))other.push_back(op);
    const auto rest=describePhysicalRegion(other);
    if(!rest.fenceReason.empty())continue;
    // Check both directions and both fabrics. WriteTap, later SR users,
    // mismatched producers and implicit fixed FU ports all retain the
    // original placement. A proven FIFO capture consumes both byte planes
    // before passive forwarding; changing only the byte index keeps every
    // hop, direction, hemisphere, and capture/issue cycle identical.
    const auto used=[&](I id){return destinations.count(id) || rest.windows.count(sr(id));};
    if(used(old) || used(old+1))continue;
    const I ready=std::max(physicalFence,producerReady[index]);
    const auto available=[&](I id) {
      auto release=physicalRelease.find(sr(id));
      return release==physicalRelease.end() || release->second<=ready;
    };
    I best=old;
    for(I base=0;base+1<streams;++base)
      if(penalty(base)<penalty(best) && !used(base) && !used(base+1) &&
         available(base) && available(base+1))best=base;
    if(best==old)continue;
    for(auto read:producers)s.set(read,"packed_stream",best+I(read.getPackedStream())-old);
    for(auto sxm:consumers)sxm->setAttr("source_streams",s.b.getI64ArrayAttr({best,best+1}));
    privateStreamAllocations.push_back(J{{"node",index},{"old_stream",old},
        {"new_stream",best},{"ready_peer",peer},{"byte_planes",2}});
    changed=true;
  }
  return changed;
}

bool activePrivateStreamFence(I index) const {
  const auto &node=planner.nodes[index];
  return !node.function || node.recurrent || node.nativeChunkwiseState || node.parallel>=0 ||
      node.projectionSolvePeer>=0 || node.projectionConvGroup>=0 || node.pointwiseGroup>=0 ||
      node.residentProjectionInput || node.streamedTransposeJoin;
}
