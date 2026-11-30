// A causal window often consists of rows from several resident stripes.
// Resolve each capture beat independently so there is no intermediate
// gather buffer. A non-planar upstream producer keeps the ordinary staging
// path and still uses the same physical FIFO.
void planGatheredFifo(I ni) {
  auto &node=planner.nodes[ni];
  const auto &value=node.inputs.front();
  const I rows=value.shape[0],cols=value.shape[1],word=s.target.memory().bytes_per_word;
  I features=0;
  for (const auto &out:node.outputs) features+=out.shape[0];
  if (rows<1 || rows>word || cols<1 || cols>word || features!=cols ||
      node.outputs[0].shape[1]<rows || node.outputs[0].shape[1]>word)
    throw std::runtime_error("invalid planar FIFO rectangle");
  bool direct=true;
  for (I row=0;direct && row<rows;++row) {
    const auto first=value.refs[row*cols];
    const auto home=cache.at({first.node,first.output});
    const auto &src=planner.nodes[first.node].outputs[first.output];
    direct=src.shape.size()==2 && (text(home,"hemisphere")=="both" || text(home,"hemisphere")=="east") &&
        text(home,"kind")=="fp16_pair_planar" && slices(home).size()==2 &&
        field(home,"address_stride")==1 && !field(home,"bank_tile_rows") &&
        !home.get("planar_read") && !home.get("storage_shape") && !home.get("storage_offset");
    if (!direct) break;
    const I column=first.index%src.shape[1];
    direct=column%word==0 && column+cols<=src.shape[1] &&
        first.index/src.shape[1]+(column/word)*src.shape[0]<field(home,"instruction_count");
    for (I c=1;direct && c<cols;++c) {
      auto r=value.refs[row*cols+c];
      direct=r.node==first.node && r.output==first.output && r.index==first.index+c;
    }
  }
  if (!direct) {
    const Key scratch{ni,-1};last[scratch]=ni;
    node.in.push_back(allocate(scratch,value,"both",1));
  }
  std::vector<mlir::DictionaryAttr> concurrent;
  if (node.mirroredJoin) {
    if (auto found=consumersByValue.find({ni,0});found!=consumersByValue.end()) {
      for (I user:found->second) {
        const auto &consumer=planner.nodes[user];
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
  const I begin=s.cursor;
  if (!node.in.empty()) materialize(value,node.in.front());
  // Affine runs are complete MEM instructions. Identical source words
  // (spatial padding and the FIFO tail) use a zero address stride.
  struct Run {mlir::DictionaryAttr home;I beat,addr,count,stride;};
  std::vector<Run> runs;
  for (I i=0;i<word;++i) {
    const I row=std::min(i,rows-1);
    mlir::DictionaryAttr home;
    I offset=row;
    if (!node.in.empty()) home=node.in.front();
    else {
      const auto r=value.refs[row*cols];home=cache.at({r.node,r.output});
      const auto &shape=planner.nodes[r.node].outputs[r.output].shape;
      offset=(r.index%shape[1]/word)*shape[0]+r.index/shape[1];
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
  const I port=4;
  s.emit("sxm",J{{"cycle",capture},{"hemisphere",0},{"opcode","transpose"},
      {"source_streams",s.array({16,17})},{"destination_streams",s.array({streams+port,streams+port+1})},
      {"permute_map",s.array(V(word,0))},{"weight_layout","vector_columns"}});
  for (const auto &run:runs) {
    auto from=s.change(run.home,J{{"hemisphere","east"}});
    const auto ids=slices(from);
    for (I b=0;b<2;++b) {
      const I rd=capture+run.beat-s.target.transport_latency(E::Mem,E::SxmInput,D::East,ids[b]).value();
      s.mem(rd,from,b,"read",run.addr,16+b,{run.count,1,1},{run.stride,0,0});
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
        const I travel=side?s.target.transport_latency(E::SxmResult,E::VxmInput,D::West,0).value()+1+ids[b]/s.group:
                            s.target.transport_latency(E::SxmResult,E::Mem,D::West,ids[b]).value();
        const I wr=capture+latency+travel;
        const char *op = !side && node.mirroredJoin ? "write_tap" : "write";
        s.mem(wr+first,to,b,op,field(to,"base_row"),(side?0:streams)+port+b,{count,1,1},{1,0,0});
        s.cursor=std::max(s.cursor,wr+word+sl);
      }
      first+=count;
    }
  }
  nodeRanges.push_back(J{{"node",ni},{"name",node.name},{"direct_fifo_capture",node.in.empty()},
                         {"source_runs",I(runs.size())}});
  s.emit("timeline",J{{"start",begin},{"end",s.cursor},{"name",node.name}});
}

// Move a logical transpose using the target's streaming FIFO. Edge tiles
// capture a full physical word and commit only the logical destination rows.
bool movePlanarFifoTranspose(mlir::DictionaryAttr src, mlir::DictionaryAttr dst,
                             const V &fromShape, const V &toShape,
                             const V &ix, const V &pos, mlir::DictionaryAttr zero={}) {
  const I word = s.target.memory().bytes_per_word, sl = s.target.throughput().tile_rows;
  const auto kind = text(src, "kind");
  if ((kind != "fp16_pair_planar" && kind != "fp32_quad_planar") ||
      kind != text(dst, "kind") || fromShape.size() != 2 || toShape.size() != 2 ||
      (!zero && ix.empty()) || ix.size() != pos.size() || field(src,"address_stride") != 1 ||
      field(dst,"address_stride") != 1 || s.target.streams().streams_per_direction < 18)
    return false;
  bool changesLane = false;
  for (size_t i=0; i<ix.size() && !changesLane; ++i)
    changesLane = ix[i]%fromShape[1]%word != pos[i]%toShape[1]%word;
  if (!changesLane && !zero) return false;
  struct Tile { I row, col, srcRow, srcCol, rows, cols, elements; };
  std::map<Key,Tile> tiles;
  if (zero) {
    if (kind!="fp16_pair_planar" || fromShape[0]>=word || fromShape[1]>word ||
        toShape!=V{fromShape[1],word} || text(zero,"hemisphere")!="both" ||
        text(zero,"kind")!=kind) return false;
    tiles.emplace(Key{0,0},Tile{0,0,0,0,fromShape[1],word,fromShape[1]*word});
  }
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
  const I offset = ftlpu::sxm_fifo::first_output_cycle(word, sl);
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
      if (zero) for (I id:slices(zero))
        lead=std::max(lead,1+*s.target.transport_latency(E::Mem,E::SxmInput,D::East,id));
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
          if (zero) {
            const auto pad=s.change(zero,J{{"hemisphere",h}});
            const I tail=capture+validCols-*s.target.transport_latency(E::Mem,E::SxmInput,D::East,slices(pad)[b]);
            s.mem(tail,pad,b,"read",field(pad,"base_row"),16+b,{word-validCols,1,1},{0,0,0});
          } else if (validCols < word)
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
