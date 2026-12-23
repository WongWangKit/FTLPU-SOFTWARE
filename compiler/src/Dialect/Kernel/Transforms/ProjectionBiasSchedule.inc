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
  {
    Tensor temp;
    temp.shape={std::min<I>({rows,1023,s.target.memory().words_per_bank}),word};
    temp.dtype="f32";
    const Key scratch{ni,-1};
    last[scratch]=ni;
    auto home=allocate(scratch,temp,"both",1,{},occupied);
    node.workspaces.push_back(home);
    occupied.push_back(home);
  }
  for (I block = 0; block < I(blocks.size()); ++block) {
    const I source = blocks[block].front().side;
    const I destination = source;
    // Each output word can have different simultaneous readers. Honor
    // their recorded queue constraints without reserving sibling words.
    const Key key{ni, block};
    node.out.push_back(allocate(key, node.outputs[block],
                                destination ? "west" : "east", 1, {},
                                sharedReadExclusions(key, occupied)));
  }
}
