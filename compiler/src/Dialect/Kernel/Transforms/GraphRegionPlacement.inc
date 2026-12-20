// Linker-owned regions contain already relocated ICU domains. Changing a
// region's anchor must move every FU, stream and timing annotation together.
struct GraphRegionMark {
  I node;
  I originalCursor;
  mlir::Operation *before;
  size_t firstRange;
  size_t firstTransfer;
  size_t firstTransferRegion;
  mlir::Operation *preparationEnd=nullptr;
  mlir::Operation *nativeEnd=nullptr;
  std::string barrier;
  // Half-open capture windows, one per logical column. MEM issue and
  // delayed writeback are reserved for the entire train as a single region.
  struct Column { I node,first,end; };
  std::vector<Column> fifoColumns;
  I panelConsumer=-1;
};
std::optional<GraphRegionMark> graphRegion;
bool graphScheduleEnabled=false;
bool inResidentAttention=false;
std::string graphScheduleBoundary;
I lastPrefetchConsumer=-1;
I lastStreamFence=-1;
std::set<I> dynamicPageSlices;
I activeActivationPage=-1;
mlir::Operation *residentWaveBegin=nullptr;
I graphScheduleFloor=0, latestPhysicalIssueEnd=0;
I advancedRegionCount=0, overlappingRegionCount=0;
llvm::json::Array physicalPlacements;
std::vector<I> producerReady;

void publishGraphReady(I node,I cycle) {
  for(I output=0;output<I(planner.nodes[node].outputs.size());++output) {
    auto uses=consumersByValue.find({node,output});
    if(uses==consumersByValue.end())continue;
    for(I consumer:uses->second)
      producerReady[consumer]=std::max(producerReady[consumer],cycle);
  }
}

void beginGraphRegion(I index) {
  if(!graphScheduleEnabled || !graphScheduleBoundary.empty())return;
  const auto &node=planner.nodes[index];
  graphRegion.emplace(GraphRegionMark{index,s.cursor,&s.function.front().back(),
                                      nodeRanges.size(),s.transportDomains.size(),s.transferRegions.size()});
  if(node.activationWindow!=activeActivationPage || node.activationWindow<0)
    activeActivationPage=-1;
  if(!inResidentAttention && index<=lastPrefetchConsumer && activeActivationPage<0 && !node.residentComputeRegion)
    graphRegion->barrier="dynamic_prefetch";
  else if(node.parallel>=0 || node.projectionSolvePeer>=0 || node.projectionConvReady ||
          (node.planarBf16Product && (wideProductLanes.at(index).slot ||
           (wideProductLanes.count(index+1) && wideProductLanes.at(index+1).first==index))))
    graphRegion->barrier="preplanned_parallel_group";
}

bool finishGraphRegion() {
  if(!graphRegion)return false;
  auto mark=std::move(*graphRegion);
  graphRegion.reset();
  llvm::SmallVector<mlir::Operation*> ops;
  for(auto *op=mark.before->getNextNode();op;op=op->getNextNode())ops.push_back(op);
  const auto all=llvm::ArrayRef<mlir::Operation*>(ops);
  const auto &stripe=planner.nodes[mark.node];
  auto whole=describePhysicalRegion(all,false,stripe.pairedPageSum,stripe.fifoTileTrain);
  if(stripe.residentStripeFirst>=0 &&
     planner.nodes[stripe.residentStripeFirst+stripe.residentStripeCount-1].opensActivationWindow) {
    // A resident WS wave has several planar input/output bindings but one
    // native clock. Publish all its reservations before admitting any sums.
    if(mark.node==stripe.residentStripeFirst)residentWaveBegin=mark.before;
    if(mark.node+1<stripe.residentStripeFirst+stripe.residentStripeCount) {
      publishGraphReady(mark.node,s.cursor);
      return false;
    }
    llvm::SmallVector<mlir::Operation*> issues;
    for(auto *op=residentWaveBegin->getNextNode();op;op=op->getNextNode())
      if(op->hasAttr("cycle"))issues.push_back(op);
    residentWaveBegin=nullptr;
    auto wave=describePhysicalRegion(issues,true,true);
    if(!wave.empty() && wave.fenceReason.empty()) {
      graphScheduleFloor=std::max(graphScheduleFloor,wave.first);
      fencePhysicalRegions(graphScheduleFloor);
      wave.closed=true;
      commitPhysicalRegion(wave,0);
      latestPhysicalIssueEnd=std::max(latestPhysicalIssueEnd,wave.end);
      publishGraphReady(mark.node,s.cursor);
      activeActivationPage=mark.node;
      physicalPlacements.push_back(J{{"node",mark.node},{"role","anchored_resident_weight_stripes"},
          {"first_node",stripe.residentStripeFirst},{"start",wave.first},{"end",wave.end}});
      return false;
    }
    mark.barrier="unmodeled_resident_weight_wave";
  }
  // The projection keeps its original anchor and paging rendezvous. Reserve
  // its entire native program, and let only consumers of the previous page
  // enter this epoch after native issue has begun.
  if(planner.nodes[mark.node].opensActivationWindow && stripe.residentStripeFirst<0 && mark.preparationEnd && mark.nativeEnd) {
    llvm::SmallVector<mlir::Operation*> native;
    for(auto *op=mark.preparationEnd->getNextNode();op;op=op->getNextNode()) {
      native.push_back(op);
      if(op==mark.nativeEnd)break;
    }
    auto page=describePhysicalRegion(native,true);
    const auto first=llvm::find(all,native.empty()?nullptr:native.front());
    const auto last=llvm::find(all,mark.nativeEnd);
    const bool suffixWork=last==all.end() || llvm::any_of(llvm::make_range(last+1,all.end()),[](auto *op){
      return op->hasAttr("cycle") || llvm::isa<fc::schedule::TimelineOp>(op);
    });
    if(!page.empty() && page.fenceReason.empty() && !suffixWork) {
      const auto preparation=describePhysicalRegion(all.take_front(first-all.begin()));
      graphScheduleFloor=std::max({graphScheduleFloor,mark.originalCursor,preparation.end,page.first});
      fencePhysicalRegions(graphScheduleFloor);
      page.closed=true;
      commitPhysicalRegion(page,0);
      latestPhysicalIssueEnd=std::max(latestPhysicalIssueEnd,page.end);
      publishGraphReady(mark.node,s.cursor);
      activeActivationPage=mark.node;
      physicalPlacements.push_back(J{{"node",mark.node},{"role","anchored_weight_page"},
          {"start",page.first},{"end",page.end}});
      return false;
    }
  }
  if(activeActivationPage>=0 || (mark.node<=lastPrefetchConsumer && planner.nodes[mark.node].residentComputeRegion)) {
    // C2C may fill either weight bank asynchronously during this epoch.
    for(const auto &[key,touch]:whole.rows)
      for(I slice:dynamicPageSlices)for(I side=0;side<2;++side)
        if(key.first.starts_with("mem."+std::to_string(side)+"."+std::to_string(slice)+".bank"))
          mark.barrier="dynamic_weight_queue";
    const I streams=s.target.streams().streams_per_direction;
    const I lanes=s.target.streams().c2c_streams_per_direction;
    if (activeActivationPage>=0 && residentPageRoute(planner.nodes[activeActivationPage])
        && whole.usesVxmState) {
      // CommonOverlapCalendar proves actual reverse SR leases from the
      // linked image. Require enough free full routes in this window too.
      V earlier,member;
      I free=0;
      for(I id=streams;id<2*streams;++id) {
        const auto key="sr."+std::to_string(id);
        if(physicalCalendar.count(key))earlier.push_back(id);
        if(whole.windows.count(key))member.push_back(id);
        if(!physicalCalendar.count(key) && !whole.windows.count(key))++free;
      }
      physicalPlacements.push_back(J{{"node",mark.node},{"role","reverse_sr_budget"},
          {"earlier",s.array(earlier)},{"member",s.array(member)},{"free",free},{"required",lanes}});
      if(free<lanes)mark.barrier="dynamic_weight_stream";
    } else {
      for(I id=streams-lanes;id<streams;++id)
        if(whole.windows.count("sr."+std::to_string(id)) || whole.windows.count("sr."+std::to_string(id+streams)))
          mark.barrier="dynamic_weight_stream";
    }
  }
  const std::string barrier=mark.barrier.empty()?whole.fenceReason:mark.barrier;
  if(!barrier.empty()) {
    if(barrier=="dynamic_weight_stream")lastStreamFence=mark.node;
    graphScheduleFloor=std::max({graphScheduleFloor,s.cursor,whole.end});
    fencePhysicalRegions(graphScheduleFloor);
    publishGraphReady(mark.node,graphScheduleFloor);
    if(mark.panelConsumer>=0)publishGraphReady(mark.panelConsumer,graphScheduleFloor);
    physicalPlacements.push_back(J{{"node",mark.node},{"barrier",barrier}});
    return false;
  }
  if(whole.empty()) {
    publishGraphReady(mark.node,producerReady[mark.node]); // address-only views
    return false;
  }
  // Cut only at durable SRAM handoffs. Each passive domain (read, flight and
  // write) and each native FU schedule stays indivisible. Overlapping native
  // schedules form a single rigid region.
  struct Part {
    size_t first,last;
    PhysicalRegion physical;
    I delta=0;
  };
  std::set<mlir::Operation*> beginCuts,endCuts;
  std::map<mlir::Operation*,mlir::Operation*> completeTransfers;
  if(mark.preparationEnd)endCuts.insert(mark.preparationEnd);
  if(mark.nativeEnd)endCuts.insert(mark.nativeEnd);
  for(size_t i=mark.firstTransferRegion;i<s.transferRegions.size();++i) {
    beginCuts.insert(s.transferRegions[i].first);
    endCuts.insert(s.transferRegions[i].last);
    completeTransfers.emplace(s.transferRegions[i].first,s.transferRegions[i].last);
  }
  std::vector<Part> parts;
  size_t begin=0;
  const auto append=[&](size_t end) {
    if(end==begin)return;
    auto region=describePhysicalRegion(all.slice(begin,end-begin),false,stripe.pairedPageSum,stripe.fifoTileTrain);
    if(!region.empty())parts.push_back({begin,end,std::move(region)});
    begin=end;
  };
  for(size_t i=0;i<all.size();++i) {
    if(beginCuts.count(all[i]))append(i);
    if(endCuts.count(all[i]))append(i+1);
  }
  append(all.size());
  for(size_t i=1;i<parts.size();++i)if(parts[i-1].physical.end>parts[i].physical.first) {
    parts.clear();
    parts.push_back({0,all.size(),std::move(whole)});
    break;
  }
  I latest=0;
  bool advanced=false;
  for(auto &part:parts) {
    auto &region=part.physical;
    std::string limiter;
    I floor=std::max(graphScheduleFloor,producerReady[mark.node]);
    auto group=all.slice(part.first,part.last-part.first);
    auto transfer=completeTransfers.find(group.front());
    bool passive=transfer!=completeTransfers.end() && transfer->second==group.back();
    const auto &node=planner.nodes[mark.node];
    // The graph linker materializes native inputs and results at their planned
    // SRAM addresses. Only a complete native invocation with that ABI can
    // be inserted into a hole in an earlier region. Live-through streams and
    // persistent-state kernels keep their established order.
    const bool native=mark.preparationEnd && mark.preparationEnd->getNextNode()==group.front()
        && mark.nativeEnd==group.back() && !node.recurrent && !node.nativeChunkwiseState
        && !node.residentProjectionInput && !node.streamedTransposeJoin
        && node.out.size()==node.outputs.size() && !node.out.empty();
    const bool reads=llvm::any_of(group,[](mlir::Operation *op) {
      if(auto m=llvm::dyn_cast<fc::schedule::MemTransferOp>(op))return m.getOpcode()=="read";
      return llvm::isa<fc::schedule::MemReadOp>(op);
    });
    const bool writes=llvm::any_of(group,[](mlir::Operation *op) {
      if(auto m=llvm::dyn_cast<fc::schedule::MemTransferOp>(op))return m.getOpcode()=="write";
      return llvm::isa<fc::schedule::MemWriteOp>(op);
    });
    // A direct gathered FIFO consumes SRAM rows and commits all its outputs
    // to SRAM. Its input and delayed output streams have separate lifetimes.
    const bool directFifo=(node.gatheredFifo || node.fifoTileTrain) && node.in.empty() && parts.size()==1;
    const bool planarPageSum=node.pairedPageSum && parts.size()==1;
    region.closed=passive || ((native || directFifo || planarPageSum) && reads && writes);
    if(native && region.closed && allocatePrivateSxmInputs(group,mark.node)) {
      region=describePhysicalRegion(group);
      region.closed=true;
    }
    for(auto *op:group)if(op->hasAttr("ready_cycle"))
      floor=std::max(floor,region.first-integer(op,"ready_cycle"));
    const I delta=part.delta=placePhysicalRegion(region,floor,limiter);
    if(limiter=="region_floor" && floor>graphScheduleFloor && floor==producerReady[mark.node])
      limiter="producer_ready";
    if(delta) {
      for(auto *op:group)
        for(auto field:{"cycle","result_cycle","ready_cycle"})
          if(op->hasAttr(field))s.set(op,field,integer(op,field)+delta);
      ++advancedRegionCount;
      advanced=true;
    }
    const I start=region.first+delta,end=region.end+delta;
    overlappingRegionCount+=delta<0 && start<latestPhysicalIssueEnd;
    latestPhysicalIssueEnd=std::max(latestPhysicalIssueEnd,end);
    latest=std::max(latest,end);
    commitPhysicalRegion(region,delta);
    if(mark.fifoColumns.size()>1) {
      for(const auto &column:mark.fifoColumns) {
        publishGraphReady(column.node,end);
        physicalPlacements.push_back(J{{"node",column.node},{"role","fifo_column"},
            {"sram_closed",region.closed},{"serial_start",column.first},
            {"start",column.first+delta},{"end",column.end+delta},
            {"train_first_issue",start},{"train_writeback_end",end},
            {"advanced_by",-delta},{"limiting_resource",limiter}});
      }
    } else physicalPlacements.push_back(J{{"node",mark.node},{"role",passive?"transfer":"kernel"},{"sram_closed",region.closed},
        {"serial_start",region.first},{"start",start},{"end",end},
        {"advanced_by",-delta},{"limiting_resource",limiter}});
  }
  publishGraphReady(mark.node,latest);
  if(!advanced)return false;
  // Preserve the span reported for joins/writes that cover several regions,
  // including their original launch/drain allowance at the two endpoints.
  const auto remap=[&](I a,I b) -> std::pair<I,I> {
    I first=std::numeric_limits<I>::max(),last=0;
    const Part *left=nullptr,*right=nullptr;
    for(const auto &part:parts) {
      const auto &r=part.physical;
      if(r.end<=a || r.first>=b)continue;
      if(!left)left=&part;
      right=&part;
      first=std::min(first,std::max(a,r.first)+part.delta);
      last=std::max(last,std::min(b,r.end)+part.delta);
    }
    if(!left) {
      auto next=std::lower_bound(parts.begin(),parts.end(),a,
          [](const Part &part,I time){return part.physical.end<=time;});
      const I delta=next==parts.end()?parts.back().delta:next->delta;
      return {std::max<I>(0,a+delta),std::max<I>(0,b+delta)};
    }
    return {std::max<I>(0,std::min(first,a+left->delta)),std::max(last,b+right->delta)};
  };
  for(auto *op:ops)if(op->hasAttr("start") && op->hasAttr("end")) {
    const auto times=remap(integer(op,"start"),integer(op,"end"));
    s.set(op,"start",times.first);
    s.set(op,"end",times.second);
  }
  const auto updateReports=[&](llvm::json::Array &records,size_t first,llvm::StringRef a,llvm::StringRef b) {
    for(size_t i=first;i<records.size();++i) {
      auto &object=*records[i].getAsObject();
      auto start=object.getInteger(a),end=object.getInteger(b);
      if(!start || !end)continue;
      const auto times=remap(*start,*end);
      object[a]=times.first;
      object[b]=times.second;
    }
  };
  updateReports(nodeRanges,mark.firstRange,"nominal_start","nominal_end");
  // A transfer report includes the tail of its route. That tail can extend
  // into the next region, but its timestamp belongs to its own MEM instructions.
  std::map<size_t,I> transferShifts;
  size_t transfer=mark.firstTransferRegion;
  for(const auto &part:parts) {
    for(auto *op:all.slice(part.first,part.last-part.first)) {
      if(transfer==s.transferRegions.size())break;
      if(op==s.transferRegions[transfer].first)
        transferShifts.emplace(s.transferRegions[transfer++].report,part.delta);
    }
  }
  for(size_t i=mark.firstTransfer;i<s.transportDomains.size();++i) {
    auto &record=*s.transportDomains[i].getAsObject();
    const auto a=record.getInteger("start"),b=record.getInteger("end");
    if(!a || !b)continue;
    auto it=transferShifts.find(i);
    const auto times=it==transferShifts.end()?remap(*a,*b):std::make_pair(*a+it->second,*b+it->second);
    record["start"]=times.first;
    record["end"]=times.second;
  }
  s.cursor=std::max(mark.originalCursor,latest+std::max<I>(0,s.cursor-parts.back().physical.end));
  return true;
}
