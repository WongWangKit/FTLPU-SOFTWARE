struct PlanarNormTileStorage {
  bool prepareGain = true;
  bool scaleTokenRows = false;
  std::vector<mlir::DictionaryAttr> inputs, transposed;
  V firstRows;
  mlir::DictionaryAttr phase, gain, broadcastGain, padding, partials, mean,
      estimate, factor, weighted, diagonal, cross, scaled, tokenFactors;
};
std::map<I, PlanarNormTileStorage> normTileStorage;
// Immutable gamma expanded by the FIFO, local to the hemisphere that
// consumed it. Its allocation remains live through the last gamma user.
std::map<std::tuple<I,I,I>,mlir::DictionaryAttr> expandedNormGains;

void planPlanarRmsNorm(I ni) {
  auto &node = planner.nodes[ni];
  auto &g = normTileStorage[ni];
  const auto &x = node.inputs[0];
  const I word = s.target.memory().bytes_per_word, cols = x.shape[1];
  g.scaleTokenRows = !node.normFeaturesInRows && !node.rotaryEpilogueHeadDim &&
                     node.outputs.front().dtype=="bf16" && node.outputs.size()>1;
  const auto gr = node.inputs.back().refs.front();
  g.gain = cache.at({gr.node, gr.output});
  if (node.rotaryEpilogueHeadDim) {
    const auto pr = node.inputs[1].refs.front();
    g.phase = cache.at({pr.node, pr.output});
  }
  const auto unusedPort = g.phase ? g.phase : g.gain;
  I scratch = -1;
  auto workspace = [&](I rows, llvm::StringRef dtype, std::string side,
                       std::vector<mlir::DictionaryAttr> busy, I through=-1) {
    Tensor t;
    t.shape = {rows, word};
    t.dtype = dtype.str();
    const Key key{ni, scratch--};
    last[key] = std::max(ni,through);
    auto p = allocate(key, t, side, 1, {}, busy);
    node.workspaces.push_back(p);
    return p;
  };
  for (I b = 0; b < I(node.outputs.size()); ++b) {
    const auto ref = x.refs.at(b * word);
    const auto &source = planner.nodes[ref.node].outputs.at(ref.output);
    auto home = cache.at({ref.node, ref.output});
    if (text(home, "kind") != "fp16_pair_planar" || source.shape.size() != 2 ||
        field(home, "address_stride") != 1)
      throw std::runtime_error(
          "planar RMSNorm requires token-major contiguous planar words");
    const I width=source.shape[1], sourceCol=ref.index%width;
    if ((width!=word || text(home,"hemisphere")=="both") &&
        (field(home,"bank_tile_rows") || home.get("planar_read") ||
         home.get("storage_offset") || home.get("storage_shape")))
      throw std::runtime_error("planar RMSNorm column view requires a plain planar home");
    const I count=std::min(word,cols-b*word);
    if (sourceCol%word || sourceCol+count>width)
      throw std::runtime_error("planar RMSNorm feature tile is not a planar word");
    // A mirrored planar producer has the same word on both sides. Bind
    // each channel block to one local read port. The physical layout is
    // [channel word][token row] even when the tensor's logical row is wider.
    if (text(home,"hemisphere")=="both")
      home=s.change(home,J{{"hemisphere",b%2?"west":"east"}});
    const I firstRow=(sourceCol/word)*source.shape[0]+ref.index/width;
    for (I row = 0; row < x.shape[0]; ++row)
      for (I c = 0; c < count; ++c) {
        const auto r = x.refs[row * cols + b * word + c];
        if (r.node != ref.node || r.output != ref.output ||
            r.index != ref.index + row * width + c)
          throw std::runtime_error(
              "planar RMSNorm input tile crosses noncontiguous producer words");
      }
    g.inputs.push_back(home);
    g.firstRows.push_back(firstRow);
    g.transposed.push_back(node.normFeaturesInRows
        ? s.change(home,J{{"base_row",field(home,"base_row")+firstRow}})
        : workspace(word, "bf16", text(home, "hemisphere"), {home}));
    if (!node.normFeaturesInRows && !g.scaleTokenRows)
      node.out.push_back(allocate({ni, b}, node.outputs[b],
                 text(home, "hemisphere") == "east" ? "west" : "east", 1));
  }
  // A ragged half drains its sum while the other side is still reading
  // channel words. The partial write must own a separate MEM ICU queue.
  g.partials = workspace(node.outputs.size(), "f32", "both", g.transposed);
  auto busy = g.transposed;
  busy.push_back(g.gain);
  if (node.normFeaturesInRows) {
    const I side=text(g.inputs.front(),"hemisphere")=="west";
    auto key=std::make_tuple(gr.node,gr.output,side);
    auto found=expandedNormGains.find(key);
    if (found!=expandedNormGains.end() && !overlap(found->second,g.transposed.front())) {
      g.broadcastGain=found->second;
      g.prepareGain=false;
    } else if (found==expandedNormGains.end()) {
      const I through=last.at({gr.node,gr.output});
      try {
        g.broadcastGain=workspace(x.shape[0],"f32",side?"west":"east",busy,through);
        expandedNormGains.emplace(key,g.broadcastGain);
      } catch (const GraphSramAllocationFailure &) {
        // Short-lived expansion also supports SRAM-constrained layouts.
      }
    }
  }
  if (!g.broadcastGain && !g.scaleTokenRows) g.broadcastGain = workspace(word, "f32", "both", busy);
  g.padding = workspace(1, "bf16", "both", {unusedPort});
  g.mean = workspace(1, "f32", "both", {});
  g.estimate = workspace(1, "f32", "both", {g.mean});
  g.factor = workspace(1, "f32", "both", {unusedPort});
  if (g.scaleTokenRows) {
    // Gamma already has the channel layout of the original activation.
    // Only the inverse RMS needs broadcasting, once for the whole token tile.
    busy = g.inputs;
    busy.push_back(g.factor);
    busy.push_back(g.padding);
    g.tokenFactors = workspace(x.shape[0], "f32", "both", busy);
    busy.push_back(g.tokenFactors);
    for (I b = 0; b < I(node.outputs.size()); ++b) {
      const auto dest = text(g.inputs[b], "hemisphere") == "east" ? "west" : "east";
      const Key key{ni,b};
      if (oppositeNormWordDrains.count(key)) constrainedHomes[key]={"fp16_pair_planar",dest};
      if (sharedPlanarResults.count(key)) {
        auto reserved=busy;
        for (I reader:projectionWordReaders[key]) {
          const auto &consumer=planner.nodes[reader];
          auto op=llvm::cast<fc::tensor::ProjectionTaskOp>(consumer.inputSlots[0][0].op);
          for (auto p:{consumer.in[1],op.getConfig().getAs<mlir::DictionaryAttr>("w8_scale_home")})
            if(p) for(I bank=0;bank<s.target.memory().banks_per_slice;++bank)
              reserved.push_back(s.change(p,J{{"bank",bank}}));
        }
        try {
          node.out.push_back(allocate(key,node.outputs[b],"both",1,{},reserved));
          continue;
        } catch(const GraphSramAllocationFailure &) {
          if(!selectPeerFallback(key)) throw;
        }
      }
      node.out.push_back(allocate({ni, b}, node.outputs[b], dest, 1, {}, busy));
    }
    return;
  }
  if (node.normFeaturesInRows) {
    // A write at II=1 reaches the opposite hemisphere while the unused
    // half of the same VXM instruction reads its padding/phase operands.
    const std::vector<mlir::DictionaryAttr> busyPorts{
        g.padding,unusedPort,g.transposed.front(),g.broadcastGain};
    mlir::DictionaryAttr outputHome;
    if (sharedPlanarResults.count({ni,0})) {
      try {
        outputHome=allocate({ni,0},node.outputs.front(),"both",1,{},sharedReadExclusions({ni,0},busyPorts));
      } catch (const GraphSramAllocationFailure &) {
        if (!selectPeerFallback({ni,0})) throw;
      }
    }
    if (!outputHome)
      outputHome=allocate({ni,0},node.outputs.front(),
          text(g.inputs.front(),"hemisphere")=="east" ? "west" : "east",1,{},busyPorts);
    node.out.push_back(outputHome);
    return;
  }
  busy = g.transposed;
  busy.push_back(g.padding);
  busy.push_back(unusedPort);
  busy.push_back(g.broadcastGain);
  if (!node.rotaryEpilogueHeadDim)
    busy.insert(busy.end(), node.out.begin(), node.out.end());
  g.weighted = workspace(word, node.outputs.front().dtype, "both", busy);
  if (!node.rotaryEpilogueHeadDim) return;
  g.diagonal = workspace(word, "f32", "both", {g.weighted, unusedPort});
  g.cross = workspace(word, "f32", "both", {g.weighted, unusedPort, g.diagonal});
  busy = node.out;
  busy.push_back(g.diagonal);
  busy.push_back(g.cross);
  g.scaled = workspace(word, "f32", "both", busy);
}

void emitPlanarRmsNorm(I ni) {
  auto &node = planner.nodes[ni];
  auto &g = normTileStorage.at(ni);
  const auto unusedPort = g.phase ? g.phase : g.gain;
  using E = fc::target::StreamEndpoint;
  using D = fc::target::StreamDirection;
  const I word = s.target.memory().bytes_per_word,
          sl = s.target.throughput().tile_rows;
  const I live = node.inputs[0].shape[node.normFeaturesInRows ? 1 : 0],
          cols = node.inputs[0].shape[node.normFeaturesInRows ? 0 : 1],
          blocks = node.outputs.size();
  const I begin = s.cursor, streams = s.target.streams().streams_per_direction;
  // MEM captures the stream driven by the physical VXM tail.
  constexpr auto tailStream = [](I stage) -> I {
    using Lane = ftlpu::VxmLane;
    return Lane::fixed_output_stream_for_block(Lane::block_for_stage(stage));
  };
  constexpr I c1Stream = tailStream(1), c3Stream = tailStream(3), c7Stream = tailStream(7);
  // A tile with many channel words can span a physical VXM image. All
  // partials and outputs at these boundaries are already resident in MEM.
  const auto markChannelDrain = [&](const char *phase) {
    if (blocks > word || node.rotaryEpilogueHeadDim > word)
      s.emit("timeline", J{{"name", "imem.drain." + node.name + phase},
                           {"start", s.cursor - 1}, {"end", s.cursor}});
  };
  const auto hemi = [&](mlir::DictionaryAttr p, I side) {
    return s.change(p, J{{"hemisphere", side ? "west" : "east"}});
  };
  auto latency = [&](E from, E to, D direction, I slice) {
    auto cycles = s.target.transport_latency(from, to, direction, slice);
    if (!cycles)
      throw std::runtime_error("missing planar RMSNorm transport route");
    return *cycles;
  };
  auto captureLead = [&](mlir::DictionaryAttr src) {
    I lead = 1;
    for (I slice : slices(src))
      lead = std::max(lead, 1 + latency(E::Mem, E::SxmInput, D::East, slice));
    return lead;
  };
  const I outputOffset = ftlpu::software::sxm_timing::wide_tile::first_output_cycle(word, sl);
  auto transpose = [&](I start, mlir::DictionaryAttr src, I srcRow, I rows,
                       mlir::DictionaryAttr dest, I count, I tapCapture = -1) {
    const I side = text(src, "hemisphere") == "west";
    const auto planes = slices(src);
    const I first = tapCapture >= 0 ? tapCapture : start + captureLead(src);
    const I port = streams + (tapCapture >= 0 ? 16 * side : 4);
    // The FIFO accepts the next byte pair after one matrix of input, even
    // while the previous pair is still travelling to the result port.
    for (I plane = 0; plane < I(planes.size()); plane += 2) {
      const I capture = first + plane / 2 * word;
      s.emit("sxm",
             J{{"cycle", capture},
               {"hemisphere", side},
               {"opcode", "transpose"},
               {"source_streams", s.array({16, 17})},
               {"destination_streams", s.array({port, port + 1})},
               {"permute_map", s.array(V(word, 0))},
               {"weight_layout", "vector_columns"}});
      for (I byte = 0; byte < 2; ++byte) {
        const I rd = capture - latency(E::Mem, E::SxmInput, D::East,
                                       planes[plane + byte]);
        s.mem(rd, src, plane + byte, "read", field(src, "base_row") + srcRow,
              16 + byte, {rows == 1 ? word : rows, 1, 1},
              {rows == 1 ? 0 : 1, 0, 0});
        if (rows > 1 && rows < word)
          s.mem(rd + rows, src, plane + byte, "read",
                field(src, "base_row") + srcRow + rows - 1, 16 + byte,
                {word - rows, 1, 1}, {0, 0, 0});
        const I wr =
            capture + outputOffset +
            latency(E::SxmResult, E::Mem, D::West, slices(dest)[plane + byte]);
        s.mem(wr, dest, plane + byte, tapCapture >= 0 ? "write_tap" : "write",
              field(dest, "base_row"), port + byte, {count, 1, 1}, {1, 0, 0});
        s.cursor = std::max(s.cursor, wr + word + sl);
      }
    }
  };
  // Issue times are relative to VXM ingress at mem.b0; a MEM plane can
  // arrive there only after traversing its own SR groups.
  const I lead = 1 + s.target.memory().slices_per_hemisphere / s.group;
  auto readWords = [&](mlir::DictionaryAttr p, I side, I cycle, I port, I row,
                       I count, I stride = 1) {
    p = hemi(p, side);
    for (I byte = 0; byte < I(slices(p).size()); ++byte)
      s.mem(cycle - slices(p)[byte] / s.group, p, byte, "read",
            field(p, "base_row") + row, streams + side * 16 + port + byte,
            {count, 1, 1}, {stride, 0, 0});
  };
  auto writeWords = [&](mlir::DictionaryAttr p, I sourceSide, I cycle, I port,
                        I row, I count, I interval = 1) {
    p = hemi(p, 1 - sourceSide);
    for (I byte = 0; byte < I(slices(p).size()); ++byte) {
      const I wr = cycle + slices(p)[byte] / s.group;
      s.mem(wr, p, byte, "write", field(p, "base_row") + row,
            sourceSide * 8 + port + byte, {count, 1, 1}, {1, 0, 0},
            {interval, 1, 1});
      s.cursor = std::max(s.cursor, wr + (count - 1) * interval + 1 + sl);
    }
  };
  auto alu = [&](I at, I depth, I col, std::string opcode, std::string lhs,
                 std::string rhs, I count, I port = -1, float imm = 0.f,
                 bool acc = false, bool reset = false, bool emit = true,
                 bool latch = false, bool narrow = false) {
    J a{{"cycle", at},
        {"queue", col},
        {"opcode", opcode},
        {"chain_depth", depth},
        {"lhs_kind", lhs},
        {"lhs_index", 0},
        {"lhs_immediate", 0.0},
        {"rhs_kind", rhs},
        {"rhs_index", rhs == "stream_f32" ? 4 : 0},
        {"rhs_immediate", double(imm)},
        {"cast_target", narrow ? "bf16" : "fp32"},
        {"output_stream", port},
        {"repeat_count", count},
        {"repeat_interval", 1},
        {"input_hemisphere", "east"},
        {"output_hemisphere", "west"},
        {"accumulator_write", acc},
        {"accumulator_reset", reset},
        {"accumulator_emit", emit},
        {"local_scalar_write", latch}};
    if (lhs.starts_with("stream"))
      a["lhs_stream_source"] = "local";
    if (rhs.starts_with("stream"))
      a["rhs_stream_source"] = "local";
    s.emit("vxm", std::move(a));
  };
  auto sum = [&](I at, I depth, I col, I count, I port) {
    alu(at, depth, col, "add", "previous", "accumulator", 1, port, 0, true,
        true);
    if (count > 1)
      alu(at + 1, depth, col, "add", "previous", "accumulator", count - 1, port,
          0, true);
  };
  // Each side has its own transpose FIFO and its own VXM data path. Pair
  // channel tiles from opposite sides under one VXM instruction. Scratch
  // holds a complete physical word on each side, including a ragged tail.
  // Each reduction drains on its own last live channel.
  struct TilePair {
    std::array<I, 2> block{-1, -1};
    I channels;
  };
  std::vector<TilePair> pairs;
  for (I b = 0; b < blocks; ++b) {
    const I n = std::min(word, cols - b * word);
    const I side = text(g.inputs[b], "hemisphere") == "west";
    auto it = std::find_if(pairs.begin(), pairs.end(), [&](const TilePair &p) {
      return p.block[side] < 0;
    });
    if (it == pairs.end()) {
      pairs.push_back({{-1, -1}, n});
      it = std::prev(pairs.end());
    }
    it->block[side] = b;
    it->channels = std::max(it->channels, n);
  }
  const bool needsPadding = llvm::any_of(pairs, [](const TilePair &p) {
    return p.block[0] < 0 || p.block[1] < 0;
  });
  for (I side = 0; needsPadding && side < 2; ++side) {
    const auto planes = slices(unusedPort);
    auto one = s.change(hemi(unusedPort, side),
                        J{{"slices", s.array({planes[2], planes[3]})},
                          {"kind", "fp16_pair_planar"}});
    s.copy(one, hemi(g.padding, 1 - side), {0}, {0});
  }
  const auto transportOverlap = planner.policies.getAs<mlir::BoolAttr>("ftlpu.common_transport_overlap");
  const bool tapReduction = !node.normFeaturesInRows && transportOverlap && transportOverlap.getValue();
  for (const auto &p : pairs) {
    const I n = p.channels, start = s.cursor;
    I capture = -1;
    if (tapReduction)
      for (I b : p.block)
        if (b >= 0) capture = std::max(capture, start + captureLead(g.inputs[b]));
    for (I b : p.block)
      if (b >= 0 && !node.normFeaturesInRows)
        transpose(start, g.inputs[b], g.firstRows[b], live, g.transposed[b], n, capture);
    // Preserve the transposed word for the scale pass and use the same
    // westbound beat for the square/sum chain. VXM issues at MEM boundary 0,
    // one clock before the ingress latch.
    const I at = tapReduction
        ? capture + outputOffset + latency(E::SxmResult, E::VxmInput, D::West, 0) - 1
        : s.cursor + lead;
    for (I side = 0; side < 2; ++side) {
      const I b = p.block[side];
      if (b < 0 || !tapReduction)
        readWords(b < 0 ? g.padding : g.transposed[b], side, at, 0, 0, n, b >= 0);
    }
    alu(at, 4, 0, "bypass", "stream_bf16", "immediate", n);
    alu(at, 4, 1, "multiply", "previous", "original", n);
    alu(at, 4, 2, "bypass", "previous", "immediate", n);
    sum(at, 4, 3, n, c3Stream);
    for (I side = 0; side < 2; ++side)
      if (I b = p.block[side]; b >= 0) {
        const I valid = std::min(word, cols - b * word);
        writeWords(g.partials, side, at + valid - 1 + 6, c3Stream, b, 1);
      }
    for (I side = 0; side < 2; ++side)
      if (I b = p.block[side]; b >= 0)
        s.copy(hemi(g.partials, 1 - side), hemi(g.partials, side), {b}, {b});
    markChannelDrain(".partials");
  }
  I at = s.cursor + lead;
  for (I side = 0; side < 2; ++side)
    readWords(g.partials, side, at, 0, 0, blocks);
  alu(at, 4, 0, "bypass", "stream_f32", "immediate", blocks);
  sum(at, 4, 1, blocks, -1);
  alu(at, 4, 2, "multiply", "previous", "immediate", blocks, -1,
      1.f / float(cols));
  alu(at, 4, 3, "add", "previous", "immediate", blocks, c3Stream,
      node.planarNormEpsilon);
  for (I side = 0; side < 2; ++side)
    writeWords(g.mean, side, at + blocks - 1 + 6, c3Stream, 0, 1);
  // The special ALU has FP16 lookup ingress with FTZ. Cover the finite
  // FP32 mean+epsilon range using the same overlapping power-of-four
  // bands as planar RMSNorm. A low-clamped band produces a lower bound;
  // an overflowed band contributes zero. Keep the largest estimate.
  const I firstBand=s.cursor+lead;
  const auto bands=ftlpu::compiler::rsqrtBands(node.planarNormEpsilon);
  for (size_t i=0;i<bands.size();++i) {
    const auto &band=bands[i];
    const bool finalBand=i+1==bands.size();
    // Each band has a distinct configuration. Even the last column must
    // fit all pending configs while its first token traverses the chain.
    constexpr I bandLatency=16, configFifoEntries=3;
    constexpr I configSpacing=(bandLatency+configFifoEntries-1)/configFifoEntries;
    at = firstBand + I(i)*configSpacing;
    for (I side = 0; side < 2; ++side)
      readWords(g.mean, side, at, 0, 0, 1);
    alu(at, 8, 0, "max", "stream_f32", "immediate", 1, -1, band.minimum());
    alu(at, 8, 1, "multiply", "previous", "immediate", 1, -1,
        band.scale());
    alu(at, 8, 2, "multiply", "previous", "immediate", 1, -1,
        band.extraScale());
    alu(at, 8, 3, "rsqrt", "previous", "immediate", 1);
    alu(at, 8, 4, "multiply", "previous", "immediate", 1, -1,
        band.correction());
    alu(at, 8, 5, "bypass", "previous", "immediate", 1);
    alu(at, 8, 6, "bypass", "previous", "immediate", 1);
    alu(at, 8, 7, "max", "previous", "accumulator", 1, finalBand ? c7Stream : -1, 0,
        true, i == 0);
    // Eight basic stages, three extra multiplier cycles, four LUT cycles,
    // plus the SR output register.
    s.cursor = at + bandLatency + sl;
    if (finalBand) {
      for (I side = 0; side < 2; ++side)
        writeWords(g.estimate, side, at + bandLatency, c7Stream, 0, 1);
      break;
    }
  }
  // Refine the hardware FP16 lookup seed with FP32 y*(1.5-0.5*m*y*y).
  at = s.cursor + lead;
  for (I side = 0; side < 2; ++side) {
    readWords(g.estimate, side, at, 0, 0, 1);
    readWords(g.mean, side, at, 4, 0, 1);
  }
  alu(at, 8, 0, "multiply", "stream_f32", "stream_f32", 1);
  alu(at, 8, 1, "multiply", "previous", "original", 1);
  alu(at, 8, 2, "multiply", "previous", "immediate", 1, -1, -.5f);
  alu(at, 8, 3, "add", "previous", "immediate", 1, -1, 1.5f);
  alu(at, 8, 4, "multiply", "previous", "original", 1);
  for (I col = 5; col < 8; ++col)
    alu(at, 8, col, "bypass", "previous", "immediate", 1, col == 7 ? c7Stream : -1);
  for (I side = 0; side < 2; ++side)
    writeWords(g.factor, side, at + 13, c7Stream, 0, 1);
  if (g.scaleTokenRows) {
    const I start = s.cursor;
    for (I side = 0; side < 2; ++side)
      transpose(start, hemi(g.factor, side), 0, 1, hemi(g.tokenFactors, side), live);
    for (const auto &p : pairs) {
      // Gamma is constant across token rows. Latch one FP32 gain in each
      // C1 lane. The chain then carries x and inv_rms on its two fixed ports.
      at = s.cursor + lead;
      for (I side = 0; side < 2; ++side)
        readWords(g.gain, side, at, 0, std::max<I>(0, p.block[side]), 1);
      alu(at, 2, 0, "bypass", "stream_f32", "immediate", 1);
      alu(at, 2, 1, "bypass", "previous", "immediate", 1, -1, 0, false, false, true, true);
      at += 3 + sl + lead;
      for (I side = 0; side < 2; ++side) {
        const I b = p.block[side];
        readWords(b < 0 ? g.padding : g.inputs[b], side, at, 0, b < 0 ? 0 : g.firstRows[b], live, b >= 0);
        readWords(g.tokenFactors, side, at, 4, 0, live);
      }
      alu(at, 4, 0, "bypass", "stream_bf16", "stream_f32", live);
      alu(at, 4, 1, "multiply", "previous", "accumulator", live);
      alu(at, 4, 2, "multiply", "previous", "auxiliary", live);
      alu(at, 4, 3, "bypass", "previous", "immediate", live, c3Stream, 0.f, false, false, true, false, true);
      for (I side = 0; side < 2; ++side)
        if (I b = p.block[side]; b >= 0)
          writeWords(node.out[b], side, at + 7, c3Stream, 0, live);
      for(I side=0;side<2;++side) {
        const I b=p.block[side];
        if(b<0 || text(node.out[b],"hemisphere")!="both") continue;
        s.cursor=std::max(s.cursor,at+7+live+sl+s.target.streams().system_register_columns);
        const auto reason=s.transportReason;
        s.transportReason="shared_peer_copy";
        const auto words=range(live);
        s.copy(hemi(node.out[b],1-side),hemi(node.out[b],side),words,words);
        s.transportReason=reason;
      }
      markChannelDrain(".output");
    }
  } else {
  at = s.cursor + lead;
  for (I side = 0; side < 2; ++side)
    readWords(g.factor, side, at, 0, 0, 1);
  alu(at, 2, 0, "bypass", "stream_f32", "immediate", 1);
  alu(at, 2, 1, "bypass", "previous", "immediate", 1, -1, 0, false, false, true,
      true);
  s.cursor = at + 3 + sl;

  for (const auto &p : pairs) {
    const I n = p.channels, start = s.cursor;
    // Upload each gamma once in feature lanes. Replaying one compact word
    // into the FIFO broadcasts each channel to all token lanes on-chip.
    for (I side = 0; side < 2; ++side)
      if (I b = p.block[side]; b >= 0 && g.prepareGain)
        transpose(start, hemi(g.gain, side), b, 1, hemi(g.broadcastGain, side), n);
    at = s.cursor + lead;
    for (I side = 0; side < 2; ++side) {
      const I b = p.block[side];
      readWords(b < 0 ? g.padding : g.transposed[b], side, at, 0, 0, n, b >= 0);
      readWords(b < 0 ? unusedPort : g.broadcastGain, side, at, 4, 0, n, b >= 0);
    }
    alu(at, 2, 0, "multiply", "stream_bf16", "stream_f32", n);
    alu(at, 2, 1, "multiply", "previous", "accumulator", n, c1Stream, 0.f,
        false, false, true, false, node.outputs.front().dtype=="bf16");
    if (node.normFeaturesInRows) {
      for (I side=0;side<2;++side)
        if (I b=p.block[side]; b>=0)
          writeWords(node.out[b],side,at+5,c1Stream,0,n);
      // An iMEM cut freezes every compute ICU. The paired VXM also drives
      // the unused hemisphere, whose last tile's beat traverses the SR
      // fabric even after the useful result has been captured in MEM.
      const I resultEnd = at+5+n;
      s.cursor=std::max(s.cursor,resultEnd+sl+s.target.streams().system_register_columns);
      for (I side=0;side<2;++side) {
        const I b=p.block[side];
        if (b<0 || text(node.out[b],"hemisphere")!="both") continue;
        const auto reason=s.transportReason;
        s.transportReason="shared_peer_copy";
        const auto words=range(n);
        s.copy(hemi(node.out[b],1-side),hemi(node.out[b],side),words,words);
        s.transportReason=reason;
      }
      continue;
    }
    for (I h = 0; h < 2; ++h)
      writeWords(g.weighted, h, at + 5, c1Stream, 0, n);
    if (!node.rotaryEpilogueHeadDim) {
      const I drain = s.cursor;
      for (I side = 0; side < 2; ++side)
        if (I b = p.block[side]; b >= 0)
          transpose(drain, hemi(g.weighted, 1 - side), 0, n, node.out[b], live);
      markChannelDrain(".output");
      continue;
    }
    // Two long multiply domains supply the even-input and odd-input terms.
    // Each reads a feature twice, once for each output of its adjacent pair.
    // Separate planar destinations allow the final add to read both at II=1.
    for (I f = 0; f < n;) {
      I count = n - f;
      std::array<I, 2> headFeature{};
      for (I h = 0; h < 2; ++h) {
        // The multiply above delivered this operand to the opposite side.
        const I b = p.block[1 - h];
        if (b < 0) continue;
        headFeature[h] = (b * word + f) % node.rotaryEpilogueHeadDim;
        count = std::min(count, node.rotaryEpilogueHeadDim - headFeature[h]);
      }
      for (I parity = 0; parity < 2; ++parity) {
        at = s.cursor + lead;
        for (I h = 0; h < 2; ++h) {
          const auto t = hemi(g.weighted, h);
          for (I byte = 0; byte < 4; ++byte)
            s.mem(at - slices(t)[byte] / s.group, t, byte, "read",
                  field(t, "base_row") + f + parity, streams + h * 16 + byte,
                  {2, count / 2, 1}, {0, 2, 0}, {1, 2, 1});
          readWords(g.phase, h, at, 4, 2 * headFeature[h] + parity, count, 2);
        }
        alu(at, 2, 0, "multiply", "stream_f32", "stream_f32", count);
        alu(at, 2, 1, "bypass", "previous", "immediate", count, c1Stream);
        for (I h = 0; h < 2; ++h)
          writeWords(parity ? g.cross : g.diagonal, h, at + 4, c1Stream, f, count);
      }
      f += count;
    }
    at = s.cursor + lead;
    for (I h = 0; h < 2; ++h) {
      readWords(g.diagonal, h, at, 0, 0, n);
      readWords(g.cross, h, at, 4, 0, n);
    }
    alu(at, 2, 0, "add", "stream_f32", "stream_f32", n);
    alu(at, 2, 1, "bypass", "previous", "immediate", n, c1Stream);
    for (I side = 0; side < 2; ++side)
      if (p.block[side] >= 0)
        writeWords(g.scaled, side, at + 3, c1Stream, 0, 0, n);
    const I drain = s.cursor;
    for (I side = 0; side < 2; ++side)
      if (I b = p.block[side]; b >= 0)
        transpose(drain, hemi(g.scaled, 1 - side), 0, n, node.out[b], live);
    markChannelDrain(".output");
  }
  }
  // All token rows of this tile have drained to MEM. The image planner can
  // coalesce adjacent tiles until a physical ICU queue reaches its depth.
  s.emit("timeline", J{{"name", "imem.drain." + node.name + ".rows"},
                       {"start", s.cursor - 1}, {"end", s.cursor}});
  s.emit("timeline",
         J{{"name", node.name}, {"start", begin}, {"end", s.cursor}});
  nodeRanges.push_back(J{{"node", ni},
                         {"name", node.name},
                         {"start", begin},
                         {"end", s.cursor},
                         {"rms_channels", cols},
                         {"live_tokens", live},
                         {"fifo_width", word}, {"sxm_to_vxm_reduction", tapReduction},
                         {"scale_token_rows",g.scaleTokenRows},
                         {"head_dim", node.rotaryEpilogueHeadDim}});
}
