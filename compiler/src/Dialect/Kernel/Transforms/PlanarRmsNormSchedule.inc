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
    const bool paired=text(home,"kind")=="fp16_hemisphere_pair_planar";
    if ((paired ? text(home,"hemisphere")!="both" : text(home,"kind")!="fp16_pair_planar") ||
        source.shape.size()!=2 ||
        field(home, "address_stride") != 1)
      throw std::runtime_error(
          "planar RMSNorm requires token-major contiguous planar words at "+node.name);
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
    // Projection N words alternate between east and west. A sliced
    // view must select the side from its source column, not the view.
    if (paired)
      home=s.change(home,J{{"kind","fp16_pair_planar"},
                           {"hemisphere",(sourceCol/word)%2?"west":"east"}});
    else if (text(home,"hemisphere")=="both")
      home=s.change(home,J{{"hemisphere",b%2?"west":"east"}});
    const I firstRow=(sourceCol/word/(paired?2:1))*source.shape[0]+ref.index/width;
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
