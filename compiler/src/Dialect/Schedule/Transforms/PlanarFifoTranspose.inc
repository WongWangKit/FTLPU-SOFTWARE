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
      const auto &topology=s.target.streams();
      const I flight=2*topology.system_register_columns+topology.mem_boundary_register_columns;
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
      hasResidentNativeRoute(planner.nodes[node.activationWindow]);
  const bool duringGate=activation &&
      !planner.nodes[node.activationWindow+1].residentActivationTileCommands;
  // The inward FIFO result crosses to the opposite outward fabric in
  // mirrored captures. Keep both directions away from the WS and row SRs.
  const bool rotary=activation && planner.columnQK && streams==32;
  // Keep the opposite capture on a disjoint request and return pair.
  // The physical calendar still verifies both directions, the passive
  // bridge, all participating MEM queues and the reverse C2C budget.
  I rotaryPort=14;
  if(rotary && sourceSide && node.mirroredJoin && node.in.empty() &&
     node.inputs.size()==2 && !node.fifoPanelRows) {
    constexpr I other=22;
    I free=0;
    for(I sr=streams;sr<2*streams;++sr)
      if(sr!=streams+other && sr!=streams+other+1 &&
         !resourceCalendar.usesStream(sr))++free;
    if(free>=s.target.streams().c2c_streams_per_direction)
      rotaryPort=other;
  }
  // In a page-free normalization region the two FIFOs may run side by
  // side. Use distinct forward, return and bridged streams. The physical
  // calendar still accounts for both ends, including the bridged write.
  const bool normPair=streams==32 && !weightPingPong && !activation && !longFrame &&
     !concurrentInput && node.mirroredJoin && node.inputs.size()==1 && node.in.empty() &&
     node.outputs.size()==1 && !node.fifoPanelRows && planner.nodes.back().function &&
     planner.nodes.back().function->hasAttr("ftlpu.channel_affine");
  // A full column result feeds this FIFO while the following independent
  // column reads its FP32 operands. The default return pair 4/5 aliases
  // the second operand at the VXM bridge. Keep the 16/17 request, tap
  // and forward on a separate pair. No launch or reservation is removed:
  // the ordinary physical calendar still owns both SR directions, MEM
  // ports and row lifetimes, as well as the SXM and VXM issue windows.
  const bool panelReturn=[&] {
    if(!planner.panelFifoOverlap || !planner.panelSoftmaxColumns ||
       planner.columnQK || planner.splitMxmResults || weightPingPong ||
       !graphScheduleEnabled || !graphScheduleBoundary.empty() ||
       !graphRegion || graphRegion->node!=ni || !graphRegion->barrier.empty() ||
       activeActivationPage>=0 || inResidentAttention || ni<1 ||
       ni+1>=I(planner.nodes.size()) || streams!=32 || sourceSide ||
       !node.gatheredFifo || !node.mirroredJoin || node.fifoPanelRows ||
       node.activationWindow>=0 || node.deviceTaskDrain || node.drainedFifoTile ||
       node.parallel>=0 || !node.in.empty() || node.inputs.size()!=1 ||
       node.out.size()!=1 || rows!=word || cols!=word || value.dtype!="bf16" ||
       value.external() || value.refs.empty() || runs.size()!=1 ||
       runs.front().stride!=1 || runs.front().count!=word)return false;
    const auto ref=value.refs.front();
    if(ref.node!=ni-1 || ref.output || ref.index ||
       !value.refs.isWholeProducer(ref,word*word))return false;
    for(auto home:{runs.front().home,node.out.front()})
      if(!home || text(home,"kind")!="fp16_pair_planar" ||
         text(home,"hemisphere")!="both" || field(home,"bank_tile_rows") ||
         slices(home).size()!=2 || home.get("planar_read"))return false;
    for(I id:{ni-1,ni+1}) {
      auto &v=planner.nodes[id];
      if(!v.function || !v.function->hasAttr("ftlpu.column_rows") ||
         v.function->hasAttr("ftlpu.imem_drain_after") || v.deviceTaskDrain ||
         v.activationWindow>=0 || !independentRegion(v) || v.inputs.size()!=2 ||
         v.outputs.size()!=1 || v.outputs.front().dtype!="bf16")return false;
      for(const auto &operand:v.inputs) {
        if(operand.dtype!="f32")return false;
        for(auto producer:operand.refs.producers())if(producer.first>=ni-1)return false;
      }
    }
    return true;
  }();
  // Opposite raw input words use disjoint forward and return pairs.
  // Keep the SR at each tap and at the passive bridge on the common
  // calendar, including the receiving side's write and route flight.
  const bool otherIngress=planner.panelQueryPipeline && sourceSide &&
      streams==32 && !activation && !rotary && !panelReturn &&
      !longFrame && !concurrentInput && !weightPingPong &&
      node.inputs.size()==1 && node.in.empty() &&
      node.inputs.front().shape[1]<word && !node.fifoPanelRows && !node.deviceTaskDrain;
  const I port=normPair?streams-2*(1+sourceSide):otherIngress?12:panelReturn?20:rotary?rotaryPort:longFrame?22:activation?(duringGate?20:6):node.activationWindow>=0?2:4;
  const I inputPort=normPair?streams/2+sourceSide*2:otherIngress?18:rotary?rotaryPort:activation?22:concurrentInput?capturePort:16;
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
  const I timelineEnd=longFrame?lastWrite+sl-1+
     2*s.target.streams().system_register_columns+s.target.streams().mem_boundary_register_columns:s.cursor;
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
    // A producer can own only some rows of a result (for example,
    // one transposed head). Its destination origin need not be a
    // multiple of the FIFO width. Each row still owns a complete word.
    const I sourceRow=ix[j]/fromShape[1], sourceCol=ix[j]%fromShape[1];
    const I r=sourceCol%word, c=col%word;
    const I sc=sourceCol-r;
    if (row<r) return false;
    const Key key{row-r,col/word};
    auto &t=tiles.try_emplace(key,Tile{row-r,col-c,sourceRow-c,sc,0,
        std::min(word,toShape[1]-col+c),0}).first->second;
    if (t.srcRow<0 || t.srcCol!=sc || sourceRow!=std::min(t.srcRow+c,fromShape[0]-1)) return false;
    t.rows=std::max(t.rows,r+1);
    ++t.elements;
  }
  std::map<I,I> endRow;
  for (const auto &[key,t] : tiles) {
    if (t.rows*t.cols != t.elements || t.srcRow >= fromShape[0] ||
        t.srcCol+t.rows > fromShape[1] || t.row<endRow[t.col]) return false;
    endRow[t.col]=t.row+t.rows;
  }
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
    // A mirrored FP32 row consists of two independent byte pairs.
    // Feed one pair to each FIFO. A local tap and the other hemisphere's
    // terminating write reconstruct both copies without a second sweep.
    const bool dualRow=kind=="fp32_quad_planar" && fromH=="both" && toH=="both" &&
        fromShape==V{1,word} && toShape==V{word,word} && t.rows==word && t.cols==word &&
        t.srcRow==0 && t.srcCol==0 && !fromWord && !toWord &&
        streams==32 && !weightPingPong && !planner.nodes.empty() && planner.nodes.back().function &&
        planner.nodes.back().function->hasAttr("ftlpu.channel_affine") &&
        slices(src).size()==4 && slices(dst).size()==4;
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
      const I forward=dualRow ? streams/2+2*side : 16;
      for (I p = 0; p < I(ids.size()); p += 2) {
        if(dualRow && p!=side*2)continue;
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
            {"source_streams",s.array({forward,forward+1})},{"destination_streams",s.array({streams+port,streams+port+1})},
            {"permute_map",s.array(V(word,0))},{"weight_layout","vector_columns"}});
        for (I b = 0; b < 2; ++b) {
          const I rd = capture - *s.target.transport_latency(E::Mem,E::SxmInput,D::East,ids[p+b]);
          const I addr = field(from,"base_row")+fromWord;
          if(validCols==1) s.mem(rd,from,p+b,"read",addr,forward+b,{word,1,1},{0,0,0});
          else s.mem(rd,from,p+b,"read",addr,16+b,{validCols,1,1},{1,0,0});
          if (validCols > 1 && validCols < word)
            s.mem(rd+validCols,from,p+b,"read",addr+validCols-1,16+b,{word-validCols,1,1},{0,0,0});
          const I latency = cross ?
              *s.target.transport_latency(E::SxmResult,E::VxmInput,D::West,0)+1+outputs[p+b]/s.group :
              *s.target.transport_latency(E::SxmResult,E::Mem,D::West,outputs[p+b]);
          const I wr = capture + offset + latency;
          writes[outputs[p+b]]={wr,wr+t.rows};
          s.mem(wr,to,p+b,dualRow?"write_tap":"write",field(to,"base_row")+toWord,(cross?0:streams)+port+b,
                {t.rows,1,1},{1,0,0});
          s.cursor = std::max(s.cursor,wr+word+sl);
          if(dualRow) {
            auto peer=s.change(dst,J{{"hemisphere",side?"east":"west"}});
            const I distant=capture+offset+
                 *s.target.transport_latency(E::SxmResult,E::VxmInput,D::West,0)+1+outputs[p+b]/s.group;
            s.mem(distant,peer,p+b,"write",field(peer,"base_row"),port+b,{word,1,1},{1,0,0});
            s.cursor=std::max(s.cursor,distant+word+sl);
          }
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
