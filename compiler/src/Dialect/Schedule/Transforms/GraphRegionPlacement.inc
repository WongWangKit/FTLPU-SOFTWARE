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

// A two-column BF16 right operand travels in alternating column order.
// Both original writes stay in place. Intermediate MEM groups can observe
// the bytes for their own row quarters before the far endpoint consumes
// the stream. Match the complete transfer and the local copies first.
bool tapRowQuarters(I ni,I origin,I launch,std::set<mlir::Operation *> &omit) {
  const auto &mark=*graphRegion;
  const auto &top=s.target.streams();
  auto &n=planner.nodes[ni];
  const I word=s.target.memory().bytes_per_word;
  if(mark.tapEnd<0 || mark.originalCursor!=s.cursor || mark.peerSlices.size()!=2 ||
     mark.barrier!="dynamic_prefetch" || !weightPingPong || !omit.empty() ||
     top.streams_per_direction!=32 || top.c2c_streams_per_direction>16 ||
     s.group<=0 || word<8 || word%8 || n.in.size()!=2 || n.inputs.size()!=2 ||
     n.pairedColumnReader<0 || n.pairedColumnReader>1 || n.outputs.size()!=1 ||
     n.inputs[0].dtype!="bf16" || n.inputs[1].dtype!="bf16" ||
     n.inputs[1].shape!=V{word/2,2*word} || n.inputs[0].shape!=n.inputs[1].shape ||
     n.outputs[0].dtype!="f32" || n.outputs[0].shape!=n.inputs[1].shape ||
     !n.function->hasAttr("ftlpu.retained_row_lhs") ||
     n.function->hasAttr("ftlpu.previous_row_chain_input") ||
     s.transferRegions.size()!=mark.firstTransferRegion+1 ||
     s.pendingTransportDrain || s.deferTransportDrains ||
     !s.concurrentTransportStreams.empty() || producerReady.at(ni)>s.cursor)return false;
  const I rows=word/2, chunk=rows/4;
  const I sl=s.target.throughput().tile_rows;
  if(s.cursor-mark.tapEnd<physicalTapWait())return false;
  const auto &transfer=s.transferRegions.back();
  for(auto *op=transfer.last->getNextNode();op;op=op->getNextNode())
    if(op->hasAttr("cycle") || (op->hasAttr("start") &&
       (!llvm::isa<fc::schedule::TimelineOp>(op) || integer(op,"end")!=s.cursor)))return false;
  auto main=n.in[1];
  const auto ds=slices(main);
  if(ds.size()!=2 || text(main,"hemisphere")!="both" ||
     text(main,"kind")!="fp16_pair_planar" || field(main,"instruction_count")!=word ||
     field(main,"address_stride",1)!=1 || main.get("planar_read") ||
     main.get("native_read_home") || field(main,"bank_tile_rows"))return false;
  const auto aux=n.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
  if(!aux || aux.size()!=9)return false;
  std::array<mlir::DictionaryAttr,3> quarter;
  std::set<I> seen;
  for(I j=0;j<3;++j) {
    auto q=llvm::dyn_cast<mlir::DictionaryAttr>(aux[j*3+1]);
    if(!q || text(q,"hemisphere")!="both" || text(q,"kind")!="fp16_pair_planar" ||
       field(q,"instruction_count")!=chunk || field(q,"address_stride",1)!=1 ||
       q.get("planar_read") || q.get("native_read_home") || field(q,"bank_tile_rows") ||
       slices(q).size()!=2)return false;
    quarter[j]=q;
    for(I b=0;b<2;++b) {
      const I id=slices(q)[b];
      if(id/s.group>=ds[b]/s.group || !seen.insert(id).second ||
         llvm::is_contained(mark.peerSlices,id) ||
         weightSlotSlices.count(id) || dynamicPageSlices.count(id))return false;
    }
  }
  for(auto m:n.function.getOps<fc::schedule::MemTransferOp>())
    if(integer(m.getOperation(),"cycle")>=launch && seen.count(m.getSlice())) {
      // Do not create a second access to this slice on the other bank.
      bool privateRead=false;
      for(auto q:quarter)
        if(llvm::is_contained(slices(q),I(m.getSlice())) &&
           integer(m.getOperation(),"bank")==field(q,"bank") &&
           m.getOpcode()=="read" && I(m.getAddress())==field(q,"base_row") &&
           m.getRepeatCount()==chunk)privateRead=true;
      if(!privateRead)return false;
    }
  // The original domain is a single inward transfer per byte. Reconstruct
  // its alternating destination walk including group stride and interval.
  using Event=std::tuple<I,I,I,I,I,I,std::string>;
  std::set<Event> actual,expected;
  I side=-1,beat=-1,readPort=-1;
  V src(2,-1);
  for(auto *op=transfer.first;op;op=op->getNextNode()) {
    auto m=llvm::dyn_cast<fc::schedule::MemTransferOp>(op);
    if(!m || m->hasAttr("delay3") || m->hasAttr("address_binding") ||
       m->hasAttr("runtime_prefetch") || m->hasAttr("weight_page") ||
       m.getRepeatCount()!=2 || integer(op,"repeat_interval")!=1 ||
       integer(op,"address_stride")!=rows || integer(op,"group_count")!=rows ||
       integer(op,"group_interval")!=2 || integer(op,"group_address_stride")!=1 ||
       integer(op,"wave_count",1)!=1 || dynamicPageSlices.count(m.getSlice()))return false;
    const I t=integer(op,"cycle"),sr=m.getPackedStream(),h=m.getHemisphere();
    const I id=m.getSlice(), bank=integer(op,"bank"),addr=m.getAddress();
    if(m.getOpcode()=="read") {
      if(readPort<0)readPort=sr;
      if(readPort!=top.streams_per_direction+22 || sr<readPort || sr>readPort+1 ||
         src[sr-readPort]>=0 || (side>=0 && (beat!=t || h!=side)))return false;
      side=h;beat=t;src[sr-readPort]=id;
    } else if(!actual.emplace(t,h,id,bank,addr,sr,m.getOpcode().str()).second)return false;
    if(op==transfer.last)break;
  }
  if(side<0 || side>1 || beat<0 || src[0]<0 || src[1]<0)return false;
  const I writePort=readPort-top.streams_per_direction;
  I end=0;
  for(I b=0;b<2;++b) {
    const I a=src[b]/s.group,d=ds[b]/s.group;
    if(a<=d)return false;
    expected.emplace(beat+a-d,side,ds[b],field(main,"bank"),field(main,"base_row"),readPort+b,"write_tap");
    expected.emplace(beat+a+d+2,1-side,ds[b],field(main,"bank"),field(main,"base_row"),writePort+b,"write");
    end=std::max(end,beat+a+d+2+word+sl-1);
  }
  if(actual!=expected || end!=mark.tapEnd)return false;
  // Require all twelve same-side copies from this exact destination and
  // no other preparation. Preserve the controller command and every VXM
  // arithmetic delay; a new placement already has its own input timing.
  expected.clear();actual.clear();
  for(I h=0;h<2;++h)for(I j=0;j<3;++j)for(I b=0;b<2;++b) {
    auto q=quarter[j];
    const I col=h^n.pairedColumnReader,id=slices(q)[b];
    const I t=origin+j*chunk, hop=ds[b]/s.group-id/s.group;
    expected.emplace(t,h,ds[b],field(main,"bank"),field(main,"base_row")+col*rows+(j+1)*chunk,52+b,"read");
    expected.emplace(t+hop,h,id,field(q,"bank"),field(q,"base_row"),52+b,"write");
  }
  std::set<mlir::Operation *> matched;
  for(auto m:n.function.getOps<fc::schedule::MemTransferOp>()) {
    auto *op=m.getOperation();
    const I t=integer(op,"cycle");
    if(t>=launch)continue;
    if(m.getRepeatCount()!=chunk || integer(op,"repeat_interval")!=1 ||
       integer(op,"address_stride")!=1 || integer(op,"group_count",1)!=1 ||
       integer(op,"wave_count",1)!=1 || op->hasAttr("address_binding") ||
       !actual.emplace(t,m.getHemisphere(),m.getSlice(),integer(op,"bank"),
                       m.getAddress(),m.getPackedStream(),m.getOpcode().str()).second)return false;
    matched.insert(op);
  }
  if(actual!=expected || matched.size()!=24)return false;
  for(I h=0;h<2;++h)for(I j=0;j<3;++j)for(I b=0;b<2;++b) {
    auto q=s.change(quarter[j],J{{"hemisphere",h?"west":"east"}});
    const I a=src[b]/s.group,d=slices(q)[b]/s.group;
    const I at=beat+2*(j+1)*chunk+(h^n.pairedColumnReader)+(h==side?a-d:a+d+2);
    s.mem(at,q,b,"write_tap",field(q,"base_row"),(h==side?readPort:writePort)+b,
          {chunk,1,1},{1,0,0},{2,1,1});
  }
  omit.swap(matched);
  return true;
}

// The peer transfer uses 20/21 and its concurrent tap uses 22/23.
// Allow only the first local row copy to borrow the tail of the peer
// drain. Route both bytes outwards on an unused pair. Keep the rest of
// the native program intact, including the distance to its first sample.
I stageAfterTap(I node,I origin,I launch,std::set<mlir::Operation *> &local) {
  const auto &mark=*graphRegion;
  const auto &ports=s.target.streams();
  const auto rows=s.target.throughput().tile_rows;
  const I width=s.target.memory().bytes_per_word;
  if(mark.tapEnd<0 || mark.barrier!="dynamic_prefetch" ||
     mark.originalCursor!=s.cursor || mark.peerSlices.size()!=2 ||
     s.transferRegions.size()!=mark.firstTransferRegion+1 ||
     ports.streams_per_direction!=32 || ports.c2c_streams_per_direction>16 ||
     width%8 || width<8 || rows<1 || ports.system_register_columns<=0 || s.pendingTransportDrain || s.deferTransportDrains ||
     !s.concurrentTransportStreams.empty())return 0;
  const I count=width/8;
  const I flight=physicalStreamFlight();
  // Transport end already includes the final superlane skew. Account for
  // the remainder of the flight and the entire refill after that skew.
  const I wait=physicalTapWait();
  I lead=std::min<I>(s.cursor-mark.tapEnd-wait,count-wait);
  if(lead<=0 || launch-origin<count+flight || producerReady[node]>s.cursor-lead)return 0;
  for(auto *op=s.transferRegions.back().last->getNextNode();op;op=op->getNextNode())
    if(op->hasAttr("cycle") || (op->hasAttr("start") &&
       (!llvm::isa<fc::schedule::TimelineOp>(op) || integer(op,"end")!=s.cursor)))return 0;
  std::set<std::tuple<I,I,bool>> seen;
  I retired=0, next=launch-origin;
  for(auto m:planner.nodes[node].function.getOps<fc::schedule::MemTransferOp>()) {
    const I t=integer(m.getOperation(),"cycle")-origin, sr=m.getPackedStream();
    if(t>=count) {
      if(sr%32==16 || sr%32==17)next=std::min(next,t);
      continue;
    }
    const bool read=m.getOpcode()=="read";
    if((!read && m.getOpcode()!="write") || read!=(t==0) ||
       (sr!=20 && sr!=21) || m.getRepeatCount()!=count ||
       integer(m.getOperation(),"repeat_interval")!=1 || integer(m.getOperation(),"address_stride")!=1 ||
       integer(m.getOperation(),"group_count",1)!=1 || integer(m.getOperation(),"wave_count",1)!=1 ||
       m->hasAttr("address_binding") || dynamicPageSlices.count(m.getSlice()) ||
       weightSlotSlices.count(m.getSlice()) ||
       !seen.emplace(I(m.getHemisphere()),sr,read).second)return 0;
    if(llvm::is_contained(mark.peerSlices,I(m.getSlice())))lead=std::min(lead,t);
    retired=std::max(retired,t+count);
    local.insert(m.getOperation());
  }
  // Require a complete read/write pair per byte on each hemisphere.
  return seen.size()==8 && next>=retired+flight ? lead : 0;
}

// Two serial FIFO transposes followed by a full-word passive multicast.
// Preserve the three domains as a unit, including the carry dependency,
// until the following independent first K page proves a legal window.
std::optional<GraphRegionMark> columnPreparation;
void rememberColumnPreparation(const GraphRegionMark &mark) {
  auto prefix=std::move(columnPreparation);
  columnPreparation.reset();
  if(!planner.columnInputOverlap || mark.barrier!="dynamic_prefetch" ||
     activeActivationPage>=0 || mark.panelConsumer>=0)return;
  const auto &n=planner.nodes[mark.node];
  const I word=s.target.memory().bytes_per_word;
  if(n.function || n.deviceTaskDrain || n.drainedFifoTile || n.parallel>=0 ||
     n.activationWindow>=0 || n.residentAttention || n.recurrent || n.fifoPanelRows ||
     n.inputs.size()!=1 || n.inputs[0].external() || n.inputs[0].dtype!="bf16" ||
     n.inputs[0].shape!=V{word,word} || n.outputs.size()!=1 ||
     n.outputs[0].dtype!="bf16" || n.outputs[0].shape!=V{word,word})return;
  if(n.gatheredFifo && n.in.empty() && !n.mirroredJoin) {
    columnPreparation=mark;
    return;
  }
  if(!prefix || prefix->firstTransfer!=mark.firstTransfer ||
     prefix->firstTransferRegion!=mark.firstTransferRegion)return;
  if(n.gatheredFifo && n.in.empty() && n.mirroredJoin && n.fifoCaptureSide==0 &&
     prefix->node==mark.node-1 && prefix->panelConsumer<0) {
    prefix->panelConsumer=mark.node;
    columnPreparation=std::move(prefix);
  } else if(!n.gatheredFifo && n.viewReason=="planned_mirrored_word_assembly" &&
            prefix->node==mark.node-2 && prefix->panelConsumer==mark.node-1 &&
            s.transportDomains.size()==mark.firstTransfer+1 &&
            s.transferRegions.size()==mark.firstTransferRegion+1) {
    auto &region=s.transferRegions.back();
    auto *report=s.transportDomains.back().getAsObject();
    if(n.inputs[0].refs.producers().size()!=1 ||
       region.report!=mark.firstTransfer || region.first!=mark.before->getNextNode() ||
       !report || report->getString("route")!="passive_sr_multicast" ||
       report->getInteger("byte_planes")!=2 || report->getInteger("vectors")!=word ||
       !report->getInteger("start") || !report->getInteger("end"))return;
    prefix->panelConsumer=mark.node;
    prefix->columnInputs=true;
    previousPanels=std::move(prefix);
  }
}
I placePanelsInReduction(I ni,I ingress,I start,I end) {
  if(!previousPanels || !graphRegion || !weightPingPong ||
     graphRegion->node!=ni || graphRegion->originalCursor!=ingress ||
     graphRegion->barrier!="dynamic_prefetch" || inResidentAttention ||
     ni<3 || (previousPanels->panelConsumer<0 ? previousPanels->node!=ni-1 :
       (previousPanels->panelConsumer!=ni-1 ||
        (previousPanels->node!=ni-2 && previousPanels->node!=ni-3))) ||
     previousPanels->node<=0 || activeActivationPage>=0 ||
     ni>=lastPrefetchConsumer || start-ingress!=fc::target::GraphWeightPaging::pageIngress(s.target) ||
     previousPanels->firstTransfer+size_t(previousPanels->columnInputs)!=s.transportDomains.size() ||
     previousPanels->firstTransferRegion+size_t(previousPanels->columnInputs)!=s.transferRegions.size())return 0;
  const bool column=previousPanels->columnInputs;
  const bool single=previousPanels->panelConsumer<0;
  const auto &page=planner.nodes[ni];
  const bool opening=!column && previousPanels->node==ni-3;
  const auto &previous=planner.nodes[ni-((opening || column)?4:3)];
  const auto &ports=s.target.streams();
  const I streams=ports.streams_per_direction;
  const I flight=physicalStreamFlight();
  const I sl=s.target.throughput().tile_rows;
  const I guard=std::max<I>(flight,sl+physicalIcuRefill());
  if(streams!=32 || ports.c2c_streams_per_direction>16 ||
     page.parallel>=0 || page.projectionSolvePeer>=0 || page.projectionConvReady ||
     page.residentStripeFirst>=0 || page.deviceTaskDrain || page.opensActivationWindow ||
     page.takesResidentWeightHandoff || page.inputs.size()!=2 ||
     page.inputs[1].dtype!="i8" || page.inputs[0].dtype!="bf16" ||
     previous.deviceTaskDrain || page.recurrent || page.residentAttention ||
     s.pendingTransportDrain || s.deferTransportDrains)return 0;
  for(const auto &input:page.inputs)if(!input.external())
    for(auto source:input.refs.producers())if(source.first>=ni-((opening || column)?3:2))return 0;

  auto &pair=*previousPanels;
  I drained=pair.originalCursor;
  // A single capture restores a short final K word. Keep the producing
  // transpose and its complete drain before the ingress window.
  if(column) {
    // A page may not consume any of the three delayed inputs, or overwrite
    // them before the assigned vector reader. Its only MEM ops are reads.
    if(previous.parallel>=0 || previous.recurrent || previous.residentAttention)return 0;
    for(I j=ni-3;j<ni;++j)
      if(producerReady.at(j)>ingress)return 0;
  } else if(opening) {
    // Two full native words from a completed projection, followed by a
    // mirrored word assembled from a suffix and prefix of their transposes.
    // Only relocate the entire serial sequence, with all MEM timings intact.
    const I width=s.target.memory().bytes_per_word;
    if(previous.outputs.size()!=1 || previous.outputs[0].dtype!="bf16" ||
       previous.outputs[0].shape.size()!=2 || previous.outputs[0].shape[0]!=width ||
       previous.outputs[0].shape[1]<2*width || previous.opensActivationWindow ||
       previous.residentAttention || previous.parallel>=0)return 0;
    for(I i=0;i<3;++i) {
      const auto &capture=planner.nodes[ni-3+i];
      if(capture.fifoCaptureSide!=(i==1?1:0) || capture.mirroredJoin!=(i==2) ||
         capture.inputs.front().external() || capture.inputs.front().shape!=V{width,width} ||
         capture.outputs.front().shape!=V{width,width})return 0;
      const auto &refs=capture.inputs.front().refs;
      if(refs.size()!=size_t(width*width))return 0;
      const I offset=i==2?refs[0].index/width:0;
      if(i==2 && (offset<=0 || offset>=width))return 0;
      for(I row=0;row<width;++row) {
        const auto r=refs[row*width];
        if(i<2) {
          if(r.node!=ni-4 || r.output || r.index!=row*previous.outputs[0].shape[1]+i*width)return 0;
        } else if(r.node!=ni-3+(row+offset)/width || r.output ||
                  r.index!=(row+offset)%width*width)return 0;
      }
    }
  } else if(single) {
    const auto &open=planner.nodes[ni-2], &pad=planner.nodes[ni-1];
    for(const auto *n:{&open,&pad})
      if(!n->gatheredFifo || n->fifoPanelRows || n->deviceTaskDrain ||
         n->drainedFifoTile || n->parallel>=0 || n->activationWindow>=0 ||
         n->residentAttention || n->inputs.size()!=1 || !n->in.empty() ||
         n->outputs.size()!=1 || n->outputs[0].dtype!="bf16" ||
         n->fifoCaptureSide!=0)return 0;
    const I width=s.target.memory().bytes_per_word;
    const auto &source=pad.inputs[0];
    if(open.mirroredJoin || !pad.mirroredJoin || source.shape.size()!=2 ||
       source.external() || source.shape!=open.outputs[0].shape ||
       source.shape[0]<=0 || source.shape[0]>=width || source.shape[1]!=width ||
       pad.outputs[0].shape!=V{width,width})return 0;
    for(I row=0;row<source.shape[0];++row) {
      const auto ref=source.refs[row*width];
      if(ref.node!=ni-2 || ref.output!=0 || ref.index!=row*width)return 0;
    }
    auto closed=llvm::dyn_cast<fc::schedule::TimelineOp>(pair.before);
    if(!closed || closed.getName()!=open.name ||
       integer(pair.before,"end")!=drained)return 0;
  } else {
    if(previous.pairedColumnReader<0 || previous.outputs.size()!=1 ||
       previous.outputs.front().dtype!="bf16" || !previous.residentComputeRegion)return 0;
    // A panel capture may have started during the preceding conversion.
    // Recover the full frame tail before admitting the next page.
    bool conversion=false;
    for(auto *op=pair.before;op;op=op->getPrevNode()) {
      if(llvm::isa<fc::schedule::NativeVxmFramesOp>(op)) {
        if(integer(op,"frames")!=1 || integer(op,"frame_interval")<=0)return 0;
        drained=std::max<I>(drained,integer(op,"cycle")+integer(op,"frame_interval"));
        conversion=true;
        break;
      }
      if(llvm::isa<fc::schedule::BindingOp>(op))continue;
      if(!llvm::isa<fc::schedule::MemTransferOp>(op) || op->hasAttr("delay3") ||
         op->hasAttr("runtime_prefetch"))return 0;
    }
    if(!conversion)return 0;
  }
  if(ingress<=drained+guard)return 0;
  const I advance=ingress-(drained+guard);

  llvm::SmallVector<mlir::Operation*> fifo,projection;
  std::set<I> used;
  const I count=(opening || column)?3:single?1:2;
  I copies=0;
  I first=ingress,captures=0,markers=0,input=-1;
  // Leave forward 6/7 to the direct path and 16..31 to the page.
  // The two capture inputs are separate from the passive return on 4/5.
  constexpr I low=8;
  for(auto *op=pair.before->getNextNode();op;op=op->getNextNode()) {
    fifo.push_back(op);
    if(auto mem=llvm::dyn_cast<fc::schedule::MemTransferOp>(op)) {
      const I sr=mem.getPackedStream(),slice=mem.getSlice();
      if(dynamicPageSlices.count(slice) || weightSlotSlices.count(slice) ||
         op->hasAttr("address_binding") || op->hasAttr("runtime_prefetch") ||
         op->hasAttr("delay3") || integer(op,"group_count",1)!=1 ||
         integer(op,"wave_count",1)!=1 || integer(op,"repeat_interval",1)!=1 ||
         integer(op,"cycle")+mem.getRepeatCount()>ingress)return 0;
      if(column && integer(op,"cycle")<drained)return 0;
      if(column && markers==2) {
        // The passive copy has exactly two read/write/tap triples. Move
        // the whole crossing from 20/21 to unused 10/11 in both directions.
        const I lane=copies/3;
        if(lane>=2 || mem.getRepeatCount()!=s.target.memory().bytes_per_word ||
           integer(op,"address_stride")!=1 || sr!=20+lane+(copies%3==1?0:streams) ||
           mem.getOpcode()!=(copies%3==0?"read":copies%3==1?"write":"write_tap"))return 0;
        ++copies;
      } else if(mem.getOpcode()=="read") {
        if(input<0 || (sr!=input && sr!=input+1))return 0;
      } else if((mem.getOpcode()!="write" && mem.getOpcode()!="write_tap") ||
                (sr%streams!=4 && sr%streams!=5))return 0;
      used.insert(slice);
      first=std::min<I>(first,integer(op,"cycle"));
    } else if(auto sxm=llvm::dyn_cast<fc::schedule::SxmOp>(op)) {
      if(sxm.getOpcode()!="transpose" || ++captures>count)return 0;
      auto src=op->getAttrOfType<mlir::ArrayAttr>("source_streams");
      auto dst=op->getAttrOfType<mlir::ArrayAttr>("destination_streams");
      if(!src || src.size()!=2 || !dst || dst.size()!=2)return 0;
      auto inputBase=llvm::dyn_cast<mlir::IntegerAttr>(src[0]);
      if(!inputBase || (inputBase.getInt()!=16 && inputBase.getInt()!=18))return 0;
      input=inputBase.getInt();
      for(I b=0;b<2;++b) {
        auto in=llvm::dyn_cast<mlir::IntegerAttr>(src[b]);
        auto out=llvm::dyn_cast<mlir::IntegerAttr>(dst[b]);
        if(!in || !out || in.getInt()!=input+b || out.getInt()!=streams+4+b)return 0;
      }
      first=std::min<I>(first,integer(op,"cycle"));
    } else if(auto line=llvm::dyn_cast<fc::schedule::TimelineOp>(op)) {
      input=-1;
      ++markers;
      if(markers>count || integer(op,"end")>ingress)return 0;
      if(column && markers==3) {
        const auto source=planner.nodes[ni-1].inputs.front().refs.front().node;
        if(source<0 || source>=pair.node ||
           (line.getName()!="mem_materialize.native_column_view" &&
            line.getName()!="mem_materialize."+planner.nodes[source].name) ||
           integer(op,"end")!=*s.transportDomains.back().getAsObject()->getInteger("end"))
          return 0;
      } else if(line.getName()!=planner.nodes[pair.node+markers-1].name)return 0;
      first=std::min<I>(first,integer(op,"start"));
    } else return 0;
    if(op==graphRegion->before)break;
  }
  if(captures!=count-I(column) || markers!=count || copies!=(column?6:0) ||
     fifo.empty() || fifo.back()!=graphRegion->before ||
     first>=ingress || ingress-first+2*guard>end-start)return 0;

  if(column && (first<drained || fifo.size()<2 ||
       s.transferRegions.back().last!=fifo[fifo.size()-2]))return 0;
  I windows=0,tiles=0,reductions=0;
  const auto reserved=[](I sr){return sr>=16 && sr<32;};
  for(auto *op=graphRegion->before->getNextNode();op;op=op->getNextNode()) {
    if(llvm::isa<fc::schedule::BindingOp>(op)) {
      if(op->hasAttr("cycle") || op->hasAttr("start"))return 0;
      continue;
    }
    if(op->hasAttr("weight_ready_cycle"))return 0;
    if(auto m=llvm::dyn_cast<fc::schedule::MemTransferOp>(op)) {
      if(m.getOpcode()!="read" || !reserved(m.getPackedStream()) ||
         integer(op,"cycle")<start)return 0;
      // The mirrored final word can share a slice with a later read.
      // Cover both banks, the complete transfer and both guard intervals.
      if(used.count(m.getSlice()) &&
         (!single || op->hasAttr("address_binding") ||
          integer(op,"cycle")-start<ingress-first+2*guard+
              (op->hasAttr("delay3")?3*(sl-1):0)))return 0;
    } else if(llvm::isa<fc::schedule::NativeW8TileOp>(op)) {
      auto backend=op->getAttrOfType<mlir::StringAttr>("backend");
      auto params=op->getAttrOfType<mlir::DenseI32ArrayAttr>("parameter_streams");
      // Reserve every byte of the result route even for a store
      // that leaves the partial sum inside the accumulator.
      const I result=integer(op,"result_stream",-1);
      // The sibling's SR40..43 is idle during this first K page:
      // store/acc_store below retire into ACC and cannot drive the SR.
      const bool localAcc=(column || single) && planner.splitMxmResults &&
          integer(op,"unit_id")%2==1 && result==streams+low;
      for(I id=result;id<result+4;++id)
        if(id>=streams && ftlpu::software::runtime::c2cDefaultStream(
              id-streams,streams,ports.c2c_streams_per_direction))return 0;
      if((!localAcc && result<streams+low+4) || result+4>2*streams ||
         !backend || !params || !llvm::all_of(params.asArrayRef(),reserved) ||
         !reserved(integer(op,"weight_stream")) || !reserved(integer(op,"weight_stream")+1) ||
         !reserved(integer(op,"activation_stream")) || !reserved(integer(op,"activation_stream")+1) ||
         integer(op,"cycle")<start)return 0;
      if(backend.getValue()=="acc_store")++reductions;
      else if(backend.getValue()!="store")return 0;
      ++tiles;
    } else if(auto line=llvm::dyn_cast<fc::schedule::TimelineOp>(op)) {
      if(line.getName().starts_with("c2c.window.binding:")) {
        if(integer(op,"start")!=ingress || integer(op,"end")!=start)return 0;
        ++windows;
      } else if(!line.getName().ends_with(".linear_projection") ||
                integer(op,"start")<start || integer(op,"end")>end)return 0;
    } else return 0;
    projection.push_back(op);
  }
  if(windows!=1 || !reductions || tiles==reductions)return 0;

  const auto shift=[&](mlir::Operation *op,I delta) {
    for(auto key:{"cycle","start","end","ready_cycle","result_cycle"})
      if(op->hasAttr(key))s.set(op,key,integer(op,key)+delta);
  };
  const I delay=start-advance+guard-first;
  for(auto *op:fifo) {
    shift(op,delay);
    if(auto m=llvm::dyn_cast<fc::schedule::MemTransferOp>(op)) {
      if(column && m.getPackedStream()%streams>=20)
        s.set(op,"packed_stream",m.getPackedStream()-10);
      else if(m.getOpcode()=="read")s.set(op,"packed_stream",low+m.getPackedStream()-16);
    } else if(llvm::isa<fc::schedule::SxmOp>(op)) {
      const I id=low+llvm::cast<mlir::IntegerAttr>(op->getAttrOfType<mlir::ArrayAttr>("source_streams")[0]).getInt()-16;
      op->setAttr("source_streams",s.b.getI64ArrayAttr({id,id+1}));
    }
  }
  for(auto *op:projection)shift(op,-advance);
  for(I i=0;i<count;++i)publishGraphReady(pair.node+i,ingress+delay+guard);
  if(column) {
    auto &report=*s.transportDomains.back().getAsObject();
    for(auto key:{"start","end"})report[key]=*report.getInteger(key)+delay;
  }
  const auto role=column?"column_inputs_inside_accumulation":opening?"opening_inside_accumulation":
      single?"padding_inside_accumulation":"panels_inside_accumulation";
  physicalPlacements.push_back(J{{"node",ni},{"role",role},
      {"first_node",pair.node},{"start",first+delay},{"end",ingress+delay},
      {"advanced_by",advance}});
  return advance;
}
std::optional<I> captureInFrame(I ni,I lead,I sourceSide,mlir::DictionaryAttr source) {
  const I first=captureBirth.at(ni);
  const auto &top=s.target.streams();
  const I flight=physicalStreamFlight();
  const I sl=s.target.throughput().tile_rows, width=s.target.memory().bytes_per_word;
  const I latency=ftlpu::sxm_fifo::first_output_cycle(width,sl);
  auto src=slices(source), dst=slices(cache.at({ni,-630}));
  if(src.size()!=2 || dst.size()!=2 || first>=ni-1 ||
     !closedVectorFrames.count(ni-1) || !graphRegion ||
     s.transferRegions.size()!=graphRegion->firstTransferRegion)return {};
  for(I j=first;j<ni;++j) {
    if(!closedVectorFrames.count(j))return {};
    auto &mark=closedVectorFrames.at(j);
    if(mark.firstTransfer!=s.transportDomains.size() ||
       mark.firstTransferRegion!=s.transferRegions.size())return {};
    // A dynamic stream fence can mask another reason for synchronization.
    // Examine all operations, including the gap before the next native launch.
    if(j+1<ni && !closedVectorFrames.count(j+1))return {};
    auto *stop=(j+1<ni ? closedVectorFrames.at(j+1).before : graphRegion->before);
    I frames=0;
    bool reached=false;
    for(auto *op=mark.before->getNextNode();op;op=op->getNextNode()) {
      if(physicalPageFence(op))return {};
      if(auto timeline=llvm::dyn_cast<fc::schedule::TimelineOp>(op)) {
        if(physicalTimelineFence(timeline.getName()) || op->hasAttr("cycle"))return {};
      } else if(auto bind=llvm::dyn_cast<fc::schedule::BindingOp>(op)) {
        if(physicalBindingFence(bind) || op->hasAttr("cycle") || op->hasAttr("start"))return {};
      } else if(llvm::isa<fc::schedule::NativeVxmFramesOp>(op)) {
        if(++frames>1 || integer(op,"frames")!=1 || !op->hasAttr("output_each"))return {};
      } else if(!llvm::isa<fc::schedule::MemTransferOp>(op))return {};
      if(op==stop){reached=true;break;}
    }
    if(!reached || frames!=1)return {};
  }
  I travel=0;
  using E=fc::target::StreamEndpoint;using D=fc::target::StreamDirection;
  for(I id:dst) {
    if(dynamicPageSlices.count(id))return {};
    travel=std::max<I>(travel,sourceSide?
      s.target.transport_latency(E::SxmResult,E::VxmInput,D::West,0).value()+1+id/s.group:
      s.target.transport_latency(E::SxmResult,E::Mem,D::West,id).value());
  }
  for(I j=first;j<ni-1;++j) {
    auto &mark=closedVectorFrames.at(j);
    auto &next=closedVectorFrames.at(j+1);
    I at=-1,span=0;
    bool clear=true;
    for(auto *op=mark.before->getNextNode();op;op=op->getNextNode()) {
      if(auto m=llvm::dyn_cast<fc::schedule::MemTransferOp>(op)) {
        I sr=m.getPackedStream()%top.streams_per_direction;
        if(sr/2==9 || sr/2==11 || m->hasAttr("delay3") ||
           dynamicPageSlices.count(m.getSlice()) ||
           (I(m.getHemisphere())==sourceSide && llvm::is_contained(src,I(m.getSlice()))) ||
           (I(m.getHemisphere())==0 && llvm::is_contained(dst,I(m.getSlice()))))clear=false;
      } else if(llvm::isa<fc::schedule::NativeVxmFramesOp>(op)) {
        if(at>=0 || integer(op,"frames")!=1 || !op->hasAttr("output_each"))clear=false;
        at=integer(op,"cycle");
        span=integer(op,"frame_interval");
      } else if(!llvm::isa<fc::schedule::BindingOp,fc::schedule::TimelineOp>(op))clear=false;
      if(op==next.before)break;
    }
    if(!clear || at<0)continue;
    const I c=std::max({at,mark.originalCursor,producerReady.at(ni)})+flight+lead;
    const I drain=c+latency+width+travel+sl-1+flight;
    if(drain<=std::min(at+span,next.originalCursor))return c;
  }
  return {};
}
// Half-open Compute intervals for the current projection. Keep the
// command, reads and writes rigid; the resource calendar has the last word.
std::vector<std::pair<I,I>> rotaryCompute;
void rememberRotaryCompute(llvm::ArrayRef<mlir::Operation *> native) {
  rotaryCompute.clear();
  if(!planner.columnQK || !planner.splitMxmResults ||
     !llvm::any_of(planner.nodes,[](const auto &node){
       return node.gatheredFifo && node.activationWindow>=0;
     }))return;
  std::vector<std::pair<I,I>> spans;
  for(auto *op:native)if(llvm::isa<fc::schedule::NativeW8TileOp>(op)) {
    I start=integer(op,"cycle")+integer(op,"compute_offset");
    spans.emplace_back(start,start+integer(op,"tokens"));
  }
  // For an internal ACC boundary the preceding WS panel can issue
  // with this page's parameters. Include that potential Compute interval
  // in the preference only. Physical placement still checks the calendar.
  if(!spans.empty() && activeActivationPage>=0) {
    I start=std::numeric_limits<I>::max();
    bool continues=false;
    for(auto *op:native)if(llvm::isa<fc::schedule::NativeW8TileOp>(op) &&
                             integer(op,"cycle")<start) {
      start=integer(op,"cycle");
      auto mode=op->getAttrOfType<mlir::StringAttr>("backend");
      continues=mode && mode.getValue()=="acc_store";
    }
    if(continues) {
      spans.emplace_back(start,start+s.target.throughput().mxm_rows);
    }
  }
  llvm::sort(spans);
  for(auto [start,end]:spans) {
    if(rotaryCompute.empty() || start>rotaryCompute.back().second)
      rotaryCompute.emplace_back(start,end);
    else rotaryCompute.back().second=std::max(end,rotaryCompute.back().second);
  }
}

bool finishGraphRegion() {
  if(!graphRegion)return false;
  auto mark=std::move(*graphRegion);
  graphRegion.reset();
  previousPanels.reset();
  if(mark.panelConsumer==mark.node+1 && mark.barrier=="fifo_panel_capture")
    previousPanels=mark;
  llvm::SmallVector<mlir::Operation*> ops;
  for(auto *op=mark.before->getNextNode();op;op=op->getNextNode())ops.push_back(op);
  const auto all=llvm::ArrayRef<mlir::Operation*>(ops);
  const auto &stripe=planner.nodes[mark.node];
  if(mark.panelConsumer<0 && stripe.gatheredFifo && stripe.mirroredJoin &&
     mark.barrier=="dynamic_prefetch" && stripe.inputs.size()==1 &&
     !stripe.fifoPanelRows && stripe.in.empty())
    previousPanels=mark;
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
      resourceCalendar.commit(wave,0);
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
      // A vector admission between the stop and its last weight consumer
      // invalidates the mixed-page proof for the whole invocation. Derive
      // the lower bound from each binding's first physical weight read.
      if((planner.columnPipeline || planner.columnQK) && mark.node+1<I(planner.nodes.size()) &&
         planner.nodes[mark.node+1].activationWindow==mark.node &&
         planner.nodes[mark.node+1].function &&
         (planner.columnQK || planner.nodes[mark.node+1].function->hasAttr("ftlpu.column_swiglu"))) {
        std::map<std::pair<I,I>,I> firstRead;
        for(auto *op:native) {
          if(!op->hasAttr("weight_page") || !op->hasAttr("address_binding") ||
             !op->hasAttr("cycle"))continue;
          const auto key=std::make_pair(integer(op,"address_binding"),integer(op,"weight_page"));
          const I cycle=integer(op,"cycle");
          auto [it,added]=firstRead.emplace(key,cycle);
          if(!added)it->second=std::min(it->second,cycle);
        }
        for(auto &entry:firstRead)graphScheduleFloor=std::max(graphScheduleFloor,entry.second+1);
      }
      fencePhysicalRegions(graphScheduleFloor);
      page.closed=true;
      resourceCalendar.commit(page,0);
      latestPhysicalIssueEnd=std::max(latestPhysicalIssueEnd,page.end);
      publishGraphReady(mark.node,s.cursor);
      activeActivationPage=mark.node;
      rememberRotaryCompute(native);
      physicalPlacements.push_back(J{{"node",mark.node},{"role","anchored_weight_page"},
          {"start",page.first},{"end",page.end}});
      return false;
    }
  }
  if(activeActivationPage>=0 || (mark.node<=lastPrefetchConsumer && planner.nodes[mark.node].residentComputeRegion)) {
    // C2C may fill either weight bank asynchronously during this epoch.
    if(llvm::any_of(dynamicPageSlices,[&](I slice){return whole.usesSlice(slice);}))
      mark.barrier="dynamic_weight_queue";
    const I streams=s.target.streams().streams_per_direction;
    const I lanes=s.target.streams().c2c_streams_per_direction;
    if (activeActivationPage>=0 && hasResidentNativeRoute(planner.nodes[activeActivationPage])
        && (whole.usesVxmState || (planner.columnQK && stripe.gatheredFifo))) {
      // CommonOverlapCalendar proves actual reverse SR leases from the
      // linked image. Require enough free full routes in this window too.
      V earlier,member;
      I free=0;
      for(I id=streams;id<2*streams;++id) {
        const bool previous=resourceCalendar.usesStream(id),current=whole.usesStream(id);
        if(previous)earlier.push_back(id);
        if(current)member.push_back(id);
        if(!previous && !current && ftlpu::software::runtime::c2cCanUseDataStream(id-streams,lanes))++free;
      }
      physicalPlacements.push_back(J{{"node",mark.node},{"role","reverse_sr_budget"},
          {"earlier",s.array(earlier)},{"member",s.array(member)},{"free",free},{"required",lanes}});
      if(free<lanes)mark.barrier="dynamic_weight_stream";
    } else {
      for(I id=0;id<streams;++id)
        if(ftlpu::software::runtime::c2cDefaultStream(id,streams,lanes) &&
           (whole.usesStream(id) || whole.usesStream(id+streams)))
          mark.barrier="dynamic_weight_stream";
    }
  }
  rememberColumnPreparation(mark);
  // Track only consecutive, fully allocated FIFO captures in one epoch.
  // An extra operation or a dynamic handoff blocks the move below.
  auto prefix=std::move(openingCaptures);
  openingCaptures.reset();
  if(mark.panelConsumer<0 && mark.barrier=="dynamic_weight_stream" &&
     stripe.residentComputeRegion && activeActivationPage<0 &&
     stripe.gatheredFifo && !stripe.fifoPanelRows && !stripe.deviceTaskDrain &&
     !stripe.drainedFifoTile && !stripe.residentAttention && stripe.parallel<0 &&
     stripe.activationWindow<0 && stripe.in.empty() && stripe.inputs.size()==1 &&
     stripe.outputs.size()==1 && stripe.outputs.front().dtype=="bf16" &&
     stripe.inputs.front().dtype=="bf16" && !stripe.inputs.front().external()) {
    if(!stripe.mirroredJoin && stripe.fifoCaptureSide==0)openingCaptures=mark;
    else if(prefix && prefix->firstTransfer==mark.firstTransfer &&
            prefix->firstTransferRegion==mark.firstTransferRegion) {
      if(!stripe.mirroredJoin && stripe.fifoCaptureSide==1 && prefix->node==mark.node-1) {
        prefix->panelConsumer=mark.node;
        openingCaptures=std::move(prefix);
      } else if(stripe.mirroredJoin && stripe.fifoCaptureSide==0 &&
                prefix->node==mark.node-2 && prefix->panelConsumer==mark.node-1) {
        prefix->panelConsumer=mark.node;
        previousPanels=std::move(prefix);
      }
    }
  }
  const std::string barrier=mark.barrier.empty()?whole.fenceReason:mark.barrier;
  if(!barrier.empty()) {
    if(barrier=="dynamic_weight_stream" && stripe.module && stripe.residentComputeRegion &&
       stripe.activationWindow<0 && !stripe.deviceTaskDrain && !stripe.residentAttention &&
       mark.panelConsumer<0 && activeActivationPage<0 && mark.nativeEnd && mark.preparationEnd)
      closedVectorFrames.emplace(mark.node,mark);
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
    I delta=resourceCalendar.place(region,floor,limiter);
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
    if(native && activeActivationPage>=0 && !rotaryCompute.empty() &&
       region.usesVxmState && region.closed && delta<0) {
      I first=std::numeric_limits<I>::max(),last=0;
      for(auto *op:group) {
        auto data=op->getAttrOfType<mlir::DenseI32ArrayAttr>("ftlpu.column_program");
        if(!data)continue;
        auto words=data.asArrayRef();
        auto program=ftlpu::decode_vxm_program_image({words.begin(),words.end()});
        for(const auto &run:program.first.runs) {
          if(!run.command.columns)continue;
          for(const auto &c:run.command.columns->columns) {
            if(!c.active || c.op==ftlpu::rtl::VxmOperation::Bypass)continue;
            I at=integer(op,"cycle")+c.issue;
            first=std::min(first,at);
            last=std::max<I>(last,at+run.command.resident.count);
          }
        }
      }
      if(first<last)for(auto [a,b]:rotaryCompute) {
        if(first+delta>=a && last+delta<=b)break;
        if(first+delta>=a || last+a-first>b)continue;
        std::string reason;
        auto candidate=resourceCalendar.place(region,region.first+a-first,reason);
        if(first+candidate>=a && last+candidate<=b) {
          delta=candidate;
          limiter="rotary_compute";
        }
        break;
      }
    }
#endif
    part.delta=delta;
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
    resourceCalendar.commit(region,delta);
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
