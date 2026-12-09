// Native accumulator words are striped by output feature across hemispheres.
// Read their four byte planes at the VXM fixed FP32 ports. Each input bias
// word is reused for every token; only the sum is rounded to BF16.
struct ProjectionWordRun {
  I row, count, side, address;
  mlir::DictionaryAttr home;
};
std::map<I, std::vector<std::vector<ProjectionWordRun>>> projectionBiasSources;

bool canWriteStripedProjection(Node &node, I oi) {
  if (tightFitMemory || node.projectionSolvePeer>=0 || node.projectionConvGroup>=0 ||
      node.projectionVectorMember || !node.module ||
      s.target.memory().banks_per_slice!=2 || s.target.memory().hemispheres!=2 ||
      s.target.throughput().mxms_per_hemisphere!=2 || s.target.streams().streams_per_direction<8 ||
      text(node.out[oi],"kind")!="fp32_hemisphere_pair_planar")
    return false;
  auto op=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(node.outputSlots[oi].op);
  if (!op || op.getKind()!="linear" || !op.getConfig().get("rhs_block_scales") ||
      !llvm::cast<mlir::RankedTensorType>(op.getWeight().getType()).getElementType().isInteger(8))
    return false;
  const I tile=s.target.throughput().mxm_rows;
  const auto config=op.getConfig();
  if (node.opensActivationWindow) {
    auto sum=config.getAs<mlir::BoolAttr>("paired_sum_overlap");
    if (!sum || !sum.getValue() || s.target.streams().streams_per_direction<24) return false;
  }
  return field(config,"m")>1 && field(config,"m")<=tile &&
         field(config,"graph_live_output_columns",field(config,"n"))>2*tile;
}

bool canStripeProjectionResult(Node &node, I oi, llvm::ArrayRef<I> consumers) {
  if (!canWriteStripedProjection(node,oi) || consumers.empty() ||
      !llvm::all_of(consumers,[&](I user){return planner.nodes[user].projectionBias;})) return false;
  auto op=llvm::cast<fc::tensor::ProjectionTaskOp>(node.outputSlots[oi].op);
  return field(op.getConfig(),"k")==s.target.throughput().mxm_rows;
}

void planProjectionBias(I ni) {
  auto &node = planner.nodes[ni];
  const auto &x = node.inputs[0];
  const I rows = x.shape[0], cols = x.shape[1],
          word = s.target.memory().bytes_per_word;
  const auto br = node.inputs[1].refs.front();
  auto bias = cache.at({br.node, br.output});
  if (text(bias, "hemisphere") != "both" || slices(bias).size() != 4)
    throw std::runtime_error(
        "projection bias requires a mirrored four-plane coefficient");
  node.in = {bias};
  auto &blocks = projectionBiasSources[ni];
  blocks.resize(node.outputs.size());
  std::vector<mlir::DictionaryAttr> occupied{bias};
  for (I block = 0; block < I(blocks.size()); ++block) {
    auto &runs = blocks[block];
    for (I row = 0; row < rows; ++row) {
      const I index = row * cols + block * word;
      const auto ref = x.refs.at(index);
      const auto home = cache.at({ref.node, ref.output});
      const auto &shape = planner.nodes[ref.node].outputs.at(ref.output).shape;
      if (shape.size() != 2 || shape[1] % (2 * word) || ref.index % word ||
          text(home, "kind") != "fp32_hemisphere_pair_planar" ||
          slices(home).size() != 4)
        throw std::runtime_error(
            "projection bias requires native FP32 accumulator words");
      const I column = ref.index % shape[1], side = column / word % 2;
      const I address =
          field(home, "base_row") +
          (column / (2 * word) * shape[0] + ref.index / shape[1]) *
              field(home, "address_stride");
      for (I lane = 0; lane < std::min(word, cols - block * word); ++lane) {
        const auto r = x.refs[index + lane];
        if (r.node != ref.node || r.output != ref.output ||
            r.index != ref.index + lane)
          throw std::runtime_error(
              "noncontiguous projection bias source lanes");
      }
      const I stripe=field(home,"bank_tile_rows");
      const I bank=field(home,"bank")^(stripe ? ((address-field(home,"base_row"))/stripe)%2 : 0);
      auto local = s.change(home, J{{"hemisphere", side ? "west" : "east"},
                                    {"bank",bank}});
      // The shared VXM control consumes both physical halves together.
      // Its result on the opposite side cannot use the other input ICU.
      if (!llvm::is_contained(occupied, home))
        occupied.push_back(home);
      if (!runs.empty() && runs.back().home == local &&
          address == runs.back().address + runs.back().count)
        ++runs.back().count;
      else
        runs.push_back({row, 1, side, address, local});
      if (side != runs.front().side)
        throw std::runtime_error(
            "projection output word changes hemisphere between token rows");
    }
  }
  for (I block = 0; block < I(blocks.size()); ++block)
    node.out.push_back(allocate({ni, block}, node.outputs[block],
                                blocks[block].front().side ? "east" : "west", 1,
                                {}, occupied));
}

void emitProjectionBias(I ni) {
  auto &node = planner.nodes[ni];
  const auto &blocks = projectionBiasSources.at(ni);
  const I begin = s.cursor, streams = s.target.streams().streams_per_direction;
  for (I block = 0; block < I(blocks.size()); ++block) {
    const bool paired =
        block + 1 < I(blocks.size()) &&
        blocks[block].size() == blocks[block + 1].size() &&
        std::equal(blocks[block].begin(), blocks[block].end(),
                   blocks[block + 1].begin(), [](const auto &a, const auto &b) {
                     return a.side != b.side && a.row == b.row &&
                            a.count == b.count;
                   });
    for (size_t segment = 0; segment < blocks[block].size(); ++segment) {
      const auto &run = blocks[block][segment];
      I lead = 0;
      for (auto p : {run.home, node.in[0],
                     paired ? blocks[block + 1][segment].home : run.home})
        for (I slice : slices(p))
          lead = std::max(lead, slice / s.group);
      const I issue = s.cursor + lead + 1;
      for (I side = 0; side < 2; ++side) {
        const I other = paired && side != run.side;
        const auto &part = blocks[block + other][segment];
        const auto home =
            s.change(part.home, J{{"hemisphere", side ? "west" : "east"}});
        const auto bias =
            s.change(node.in[0], J{{"hemisphere", side ? "west" : "east"}});
        const I srcBase = streams + side * 16;
        for (I byte = 0; byte < 4; ++byte) {
          s.mem(issue - slices(home)[byte] / s.group, home, byte, "read",
                part.address, srcBase + byte, {run.count, 1, 1}, {1, 0, 0});
          s.mem(issue - slices(bias)[byte] / s.group, bias, byte, "read",
                field(bias, "base_row") + node.biasWordOffset + block + other, srcBase + 4 + byte,
                {run.count, 1, 1}, {0, 0, 0});
        }
        if (!paired && side != run.side)
          continue;
        auto dest = node.out[block + other];
        for (I byte = 0; byte < 2; ++byte) {
          const I write = issue + 9 + slices(dest)[byte] / s.group;
          s.mem(write, dest, byte, "write", field(dest, "base_row") + run.row,
                side * 8 + 6 + byte, {run.count, 1, 1}, {1, 0, 0});
          s.cursor = std::max(s.cursor, write + run.count +
                                            s.target.throughput().tile_rows);
        }
      }
      for (I col = 0; col < 8; ++col)
        s.vxm(issue, col, col ? "bypass" : "add",
              col ? "previous" : "stream_f32", 0,
              col ? "immediate" : "stream_f32", col ? 0 : 4, "local", "local",
              "west", col == 7 ? "bf16" : "fp32", col == 7 ? 6 : -1, run.count);
    }
    if (paired)
      ++block;
  }
  s.emit("timeline",
         J{{"name", node.name}, {"start", begin}, {"end", s.cursor}});
  nodeRanges.push_back(J{{"node", ni},
                         {"name", node.name},
                         {"start", begin},
                         {"end", s.cursor},
                         {"accumulator", "fp32"},
                         {"bias_add_output", "bf16_rne"},
                         {"source", "native_projection_words"}});
}
