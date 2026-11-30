struct GridTileStorage {
  std::vector<mlir::DictionaryAttr> inputs, transposed;
  V firstRows;
  mlir::DictionaryAttr phase, gain, broadcastGain, padding, partials, mean,
      estimate, factor, weighted, diagonal, cross, scaled;
};
std::map<I, GridTileStorage> gridStorage;

void planGridRotaryNorm(I ni) {
  auto &node = planner.nodes[ni];
  auto &g = gridStorage[ni];
  const auto &x = node.inputs[0];
  const I word = s.target.memory().bytes_per_word, cols = x.shape[1];
  const auto pr = node.inputs[1].refs.front();
  g.phase = cache.at({pr.node, pr.output});
  const auto gr = node.inputs.back().refs.front();
  g.gain = cache.at({gr.node, gr.output});
  I scratch = -1;
  auto workspace = [&](I rows, llvm::StringRef dtype, std::string side,
                       std::vector<mlir::DictionaryAttr> busy) {
    Tensor t;
    t.shape = {rows, word};
    t.dtype = dtype.str();
    const Key key{ni, scratch--};
    last[key] = ni;
    auto p = allocate(key, t, side, 1, {}, busy);
    node.workspaces.push_back(p);
    return p;
  };
  for (I b = 0; b < I(node.outputs.size()); ++b) {
    const auto ref = x.refs.at(b * word);
    const auto &source = planner.nodes[ref.node].outputs.at(ref.output);
    const auto home = cache.at({ref.node, ref.output});
    if (text(home, "kind") != "fp16_pair_planar" ||
        text(home, "hemisphere") == "both" || source.shape.size() != 2 ||
        source.shape[1] != word || ref.index % word ||
        field(home, "address_stride") != 1)
      throw std::runtime_error(
          "grid RMSNorm requires token-major contiguous planar words");
    for (I row = 0; row < x.shape[0]; ++row)
      for (I c = 0; c < std::min(word, cols - b * word); ++c) {
        const auto r = x.refs[row * cols + b * word + c];
        if (r.node != ref.node || r.output != ref.output ||
            r.index != ref.index + row * word + c)
          throw std::runtime_error(
              "grid RMSNorm input tile crosses noncontiguous producer words");
      }
    g.inputs.push_back(home);
    g.firstRows.push_back(ref.index / word);
    g.transposed.push_back(
        workspace(word, "bf16", text(home, "hemisphere"), {home}));
    node.out.push_back(
        allocate({ni, b}, node.outputs[b],
                 text(home, "hemisphere") == "east" ? "west" : "east", 1));
  }
  // A ragged half drains its sum while the other side is still reading
  // channel words. The partial write must own a separate MEM ICU queue.
  g.partials = workspace(node.outputs.size(), "f32", "both", g.transposed);
  auto busy = g.transposed;
  busy.push_back(g.gain);
  g.broadcastGain = workspace(word, "f32", "both", busy);
  g.padding = workspace(1, "bf16", "both", {g.phase});
  g.mean = workspace(1, "f32", "both", {});
  g.estimate = workspace(1, "f32", "both", {g.mean});
  g.factor = workspace(1, "f32", "both", {g.phase});
  busy = g.transposed;
  busy.push_back(g.padding);
  busy.push_back(g.phase);
  busy.push_back(g.broadcastGain);
  if (!node.gridHeadDim)
    busy.insert(busy.end(), node.out.begin(), node.out.end());
  g.weighted = workspace(word, "f32", "both", busy);
  if (!node.gridHeadDim) return;
  g.diagonal = workspace(word, "f32", "both", {g.weighted, g.phase});
  g.cross = workspace(word, "f32", "both", {g.weighted, g.phase, g.diagonal});
  busy = node.out;
  busy.push_back(g.diagonal);
  busy.push_back(g.cross);
  g.scaled = workspace(word, "f32", "both", busy);
}

void emitGridRotaryNorm(I ni) {
  auto &node = planner.nodes[ni];
  auto &g = gridStorage.at(ni);
  using E = fc::target::StreamEndpoint;
  using D = fc::target::StreamDirection;
  const I word = s.target.memory().bytes_per_word,
          sl = s.target.throughput().tile_rows;
  const I live = node.inputs[0].shape[0], cols = node.inputs[0].shape[1],
          blocks = node.outputs.size();
  const I begin = s.cursor, streams = s.target.streams().streams_per_direction;
  // A tile with many channel words can span a physical VXM image. All
  // partials and outputs at these boundaries are already resident in MEM.
  const auto markChannelDrain = [&](const char *phase) {
    if (blocks > word || node.gridHeadDim > word)
      s.emit("timeline", J{{"name", "imem.drain." + node.name + phase},
                           {"start", s.cursor - 1}, {"end", s.cursor}});
  };
  const auto hemi = [&](mlir::DictionaryAttr p, I side) {
    return s.change(p, J{{"hemisphere", side ? "west" : "east"}});
  };
  auto latency = [&](E from, E to, D direction, I slice) {
    auto cycles = s.target.transport_latency(from, to, direction, slice);
    if (!cycles)
      throw std::runtime_error("missing grid RMSNorm transport route");
    return *cycles;
  };
  auto captureLead = [&](mlir::DictionaryAttr src) {
    I lead = 1;
    for (I slice : slices(src))
      lead = std::max(lead, 1 + latency(E::Mem, E::SxmInput, D::East, slice));
    return lead;
  };
  const I outputOffset = ftlpu::sxm_fifo::first_output_cycle(word, sl);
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
                 bool latch = false) {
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
        {"cast_target", "fp32"},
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
    const auto planes = slices(g.phase);
    auto one = s.change(hemi(g.phase, side),
                        J{{"slices", s.array({planes[2], planes[3]})},
                          {"kind", "fp16_pair_planar"}});
    s.copy(one, hemi(g.padding, 1 - side), {0}, {0});
  }
  const auto transportOverlap = planner.policies.getAs<mlir::BoolAttr>("ftlpu.common_transport_overlap");
  const bool tapReduction = transportOverlap && transportOverlap.getValue();
  for (const auto &p : pairs) {
    const I n = p.channels, start = s.cursor;
    I capture = -1;
    if (tapReduction)
      for (I b : p.block)
        if (b >= 0) capture = std::max(capture, start + captureLead(g.inputs[b]));
    for (I b : p.block)
      if (b >= 0)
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
    sum(at, 4, 3, n, 2);
    for (I side = 0; side < 2; ++side)
      if (I b = p.block[side]; b >= 0) {
        const I valid = std::min(word, cols - b * word);
        writeWords(g.partials, side, at + valid - 1 + 6, 2, b, 1);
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
  alu(at, 4, 3, "add", "previous", "immediate", blocks, 2,
      node.gridNormEpsilon);
  for (I side = 0; side < 2; ++side)
    writeWords(g.mean, side, at + blocks - 1 + 6, 2, 0, 1);
  // The special ALU has FP16 lookup ingress with FTZ. Cover the finite
  // FP32 mean+epsilon range using the same overlapping power-of-four
  // bands as planar RMSNorm. A low-clamped band produces a lower bound;
  // an overflowed band contributes zero. Keep the largest estimate.
  for (int exponent = -114;; exponent = std::min(136, exponent + 28)) {
    const bool finalBand =
        std::ldexp(1., exponent) >= 0x1p-14 / double(node.gridNormEpsilon);
    const int firstExponent = std::min(126, exponent);
    const float minimum = std::max(std::ldexp(1.f, -14 - exponent),
                                   std::numeric_limits<float>::denorm_min());
    at = s.cursor + lead;
    for (I side = 0; side < 2; ++side)
      readWords(g.mean, side, at, 0, 0, 1);
    alu(at, 8, 0, "max", "stream_f32", "immediate", 1, -1, minimum);
    alu(at, 8, 1, "multiply", "previous", "immediate", 1, -1,
        std::ldexp(1.f, firstExponent));
    alu(at, 8, 2, "multiply", "previous", "immediate", 1, -1,
        std::ldexp(1.f, exponent - firstExponent));
    alu(at, 8, 3, "rsqrt", "previous", "immediate", 1);
    alu(at, 8, 4, "multiply", "previous", "immediate", 1, -1,
        std::ldexp(1.f, exponent / 2));
    alu(at, 8, 5, "bypass", "previous", "immediate", 1);
    alu(at, 8, 6, "bypass", "previous", "immediate", 1);
    alu(at, 8, 7, "max", "previous", "accumulator", 1, finalBand ? 6 : -1, 0,
        true, exponent == -114);
    // Eight basic stages, three extra multiplier cycles, four LUT cycles,
    // plus the SR output register.
    s.cursor = at + 16 + sl;
    if (finalBand) {
      for (I side = 0; side < 2; ++side)
        writeWords(g.estimate, side, at + 16, 6, 0, 1);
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
    alu(at, 8, col, "bypass", "previous", "immediate", 1, col == 7 ? 6 : -1);
  for (I side = 0; side < 2; ++side)
    writeWords(g.factor, side, at + 13, 6, 0, 1);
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
      if (I b = p.block[side]; b >= 0)
        transpose(start, hemi(g.gain, side), b, 1, hemi(g.broadcastGain, side), n);
    at = s.cursor + lead;
    for (I side = 0; side < 2; ++side) {
      const I b = p.block[side];
      readWords(b < 0 ? g.padding : g.transposed[b], side, at, 0, 0, n, b >= 0);
      readWords(b < 0 ? g.phase : g.broadcastGain, side, at, 4, 0, n, b >= 0);
    }
    alu(at, 2, 0, "multiply", "stream_bf16", "stream_f32", n);
    alu(at, 2, 1, "multiply", "previous", "accumulator", n, 0);
    for (I h = 0; h < 2; ++h)
      writeWords(g.weighted, h, at + 5, 0, 0, n);
    if (!node.gridHeadDim) {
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
        headFeature[h] = (b * word + f) % node.gridHeadDim;
        count = std::min(count, node.gridHeadDim - headFeature[h]);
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
        alu(at, 2, 1, "bypass", "previous", "immediate", count, 0);
        for (I h = 0; h < 2; ++h)
          writeWords(parity ? g.cross : g.diagonal, h, at + 4, 0, f, count);
      }
      f += count;
    }
    at = s.cursor + lead;
    for (I h = 0; h < 2; ++h) {
      readWords(g.diagonal, h, at, 0, 0, n);
      readWords(g.cross, h, at, 4, 0, n);
    }
    alu(at, 2, 0, "add", "stream_f32", "stream_f32", n);
    alu(at, 2, 1, "bypass", "previous", "immediate", n, 0);
    for (I side = 0; side < 2; ++side)
      if (p.block[side] >= 0)
        writeWords(g.scaled, side, at + 3, 0, 0, n);
    const I drain = s.cursor;
    for (I side = 0; side < 2; ++side)
      if (I b = p.block[side]; b >= 0)
        transpose(drain, hemi(g.scaled, 1 - side), 0, n, node.out[b], live);
    markChannelDrain(".output");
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
                         {"head_dim", node.gridHeadDim}});
}
