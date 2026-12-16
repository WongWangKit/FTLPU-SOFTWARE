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
    try {
      node.out.push_back(allocate({ni,i},node.outputs[i],node.mirroredJoin?"both":"east",1,{},concurrent));
    } catch (const GraphSramAllocationFailure &) {
      if (concurrent.empty()) throw;
      node.out.push_back(allocate({ni,i},node.outputs[i],"both",1));
    }
  }
}

void emitGatheredFifo(I ni) {
  auto &node=planner.nodes[ni];
  const auto &value=node.inputs.front();
  const I rows=value.shape[0],cols=value.shape[1],word=s.target.memory().bytes_per_word;
  const I sl=s.target.throughput().tile_rows,streams=s.target.streams().streams_per_direction;
  if (streams<18) throw std::runtime_error("planar FIFO requires capture stream 16/17");
  const I begin=s.cursor,sourceSide=std::max<I>(0,node.fifoCaptureSide);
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
  const I latency = ftlpu::sxm_fifo::first_output_cycle(word, sl);
  // In a multi-engine window, leave the two product heads on SR
  // 0..3 and 16..19, passive transfers on 20..21 and MXM on 24..31.
  const bool activation=node.activationWindow>=0 &&
      residentPageRoute(planner.nodes[node.activationWindow]);
  const bool duringGate=activation &&
      !planner.nodes[node.activationWindow+1].residentActivationTileCommands;
  const I port=activation?(duringGate?20:6):node.activationWindow>=0?2:4;
  const I inputPort=activation?22:16;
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
    for (I i=0;i<I(node.out.size());++i) {
      auto to=s.change(node.out[i],J{{"hemisphere",side?"west":"east"}});
      const auto ids=slices(to);
      const I count=node.outputs[i].shape[0];
      for (I b=0;b<2;++b) {
        const bool cross=side!=sourceSide;
        const I travel=cross?s.target.transport_latency(E::SxmResult,E::VxmInput,D::West,0).value()+1+ids[b]/s.group:
                            s.target.transport_latency(E::SxmResult,E::Mem,D::West,ids[b]).value();
        const I wr=capture+latency+travel;
        const char *op = !cross && node.mirroredJoin ? "write_tap" : "write";
        s.mem(wr+first,to,b,op,field(to,"base_row"),(cross?0:streams)+port+b,{count,1,1},{1,0,0});
        s.cursor=std::max(s.cursor,wr+word+sl);
      }
      first+=count;
    }
  }
  nodeRanges.push_back(J{{"node",ni},{"name",node.name},{"direct_fifo_capture",node.in.empty()},
                         {"fifo_zero_rows",node.inputs.size()==2?word-rows:0},{"source_runs",I(runs.size())},{"capture_hemisphere",sourceSide?"west":"east"}});
  s.emit("timeline",J{{"start",begin},{"end",s.cursor},{"name",node.name}});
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
