// bank (-1 for all banks), sorted slices
static UnpackQueues unpackQueues(I bank, V ids) {
  llvm::sort(ids);
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  return {bank, std::move(ids)};
}
static std::string unpackClass(const UnpackQueues &source) {
  std::string key = source.first < 0 ? "_all_banks" : "_src_bank" + std::to_string(source.first);
  for (I slice : source.second)
    key += "_s" + std::to_string(slice);
  return key;
}
fc::analysis::MemoryResourcePlanner
transportConstraints(I nodeIndex, const std::string &side,
                     llvm::ArrayRef<mlir::DictionaryAttr> protectedBuffers, size_t &excludedQueues,
                     std::set<UnpackQueues> *unpackSources = nullptr) {
  // Each request lives for one fully drained copy operation. Keep address
  // occupancy distinct from queue exclusion: a prefetched page owns its
  // MEM ICU even when the requested rows do not intersect that page.
  fc::analysis::MemoryResourcePlanner resources(fc::analysis::memoryResourceLimits(s.target));
  const auto reserve = [&](mlir::DictionaryAttr p, bool queue = false) {
    if (!p || (text(p, "hemisphere") != side && text(p, "hemisphere") != "both" && side != "both"))
      return;
    const auto firstRegion = resources.regions().size();
    if (!fc::analysis::addMemoryPlacementConstraint(
            resources, s.target, p, queue ? "transport.busy_queue" : "transport.live", 0, 1, queue))
      throw GraphSramAllocationFailure("invalid transport resource constraint at node " +
                                       std::to_string(nodeIndex) + " layout=" + text(p, "kind") +
                                       " rows=" + std::to_string(field(p, "instruction_count")));
    if (!unpackSources || queue)
      return;
    for (auto index = firstRegion; index < resources.regions().size(); ++index) {
      const auto &region = resources.regions()[index];
      const I bank = region.banks.size() > 1 ? -1 : region.banks.front();
      // Preserve the plane order of an ordinary placement. Segmented
      // operands publish a separate physical footprint per segment.
      const auto ids = (p.get("mxm_rhs_segments") || p.get("projection_source_segments"))
                           ? region.slices
                           : slices(p);
      if (!ids.empty())
        unpackSources->insert(unpackQueues(bank, ids));
      // Planar stripes and distributed producers can be viewed one byte
      // pair or FP32 word at a time by the SXM.
      for (I planes : {2, 4})
        for (I first = 0; first + planes <= I(ids.size()); first += 2)
          unpackSources->insert(
              unpackQueues(bank, V(ids.begin() + first, ids.begin() + first + planes)));
    }
  };
  std::set<I> pageQueues = weightSlotSlices;
  for (const auto &node : planner.nodes)
    for (auto p : node.in) {
      if (!field(p, "page_rows") && !p.get("paged_weight"))
        continue;
      for (I slice : slices(p))
        pageQueues.insert(slice);
      if (auto ids = p.getAs<mlir::ArrayAttr>("page_storage_slices"))
        for (auto id : ids)
          pageQueues.insert(llvm::cast<mlir::IntegerAttr>(id).getInt());
    }
  for (I bank = 0; bank < s.target.memory().banks_per_slice; ++bank)
    for (I slice : pageQueues)
      if (!resources.addConstraint(
              {"transport.weight_queue", {slice}, {bank}, 3, 0, 0, 0, 1, false, true}))
        throw GraphSramAllocationFailure("invalid transport weight queue");
  for (const auto &entry : statics) {
    const Key key{-2, entry.second.index};
    if (!last.count(key) || last.at(key) >= nodeIndex)
      reserve(entry.second.p);
  }
  for (const auto &entry : cache) {
    const I born =
        entry.first.first == -3 ? I(planner.nodes.size()) : std::max<I>(0, entry.first.first);
    const I dead = last.count(entry.first) ? last.at(entry.first) : I(planner.nodes.size());
    if (born <= nodeIndex && dead >= nodeIndex)
      reserve(entry.second);
  }
  for (const auto &entry : exclusiveReadQueues)
    if (entry.begin <= nodeIndex && nodeIndex <= entry.end)
      reserve(entry.p, true);
  if (nodeIndex >= 0 && nodeIndex < I(planner.nodes.size())) {
    const auto &node = planner.nodes[nodeIndex];
    // Earlier operand materializations remain live until this consumer.
    for (auto p : node.in)
      reserve(p);
    for (auto p : node.out)
      reserve(p);
    // An explicitly overlapped group can still be executing during another
    // member's preparation. Preserve all of its native queues, not just rows.
    for (I i = 0; i < I(planner.nodes.size()); ++i) {
      const auto &peer = planner.nodes[i];
      const bool concurrent =
          (node.parallel >= 0 && peer.parallel == node.parallel) ||
          (node.projectionConvGroup >= 0 && peer.projectionConvGroup == node.projectionConvGroup) ||
          node.projectionSolvePeer == i || peer.projectionSolvePeer == nodeIndex;
      if (!concurrent)
        continue;
      for (auto p : peer.in)
        reserve(p, true);
      for (auto p : peer.out)
        reserve(p, true);
      for (auto p : peer.workspaces)
        reserve(p, true);
    }
  }
  for (auto p : protectedBuffers)
    reserve(p, true);
  excludedQueues = pageQueues.size();
  return resources;
}
static std::string relayClass(const std::string &side, I planes, I bank) {
  return side + "_planes" + std::to_string(planes) + "_bank" + std::to_string(bank);
}
mlir::DictionaryAttr
allocateTransportBuffer(mlir::DictionaryAttr preferred,
                        llvm::ArrayRef<mlir::DictionaryAttr> protectedBuffers) {
  const I planes = slices(preferred).size(), rows = field(preferred, "instruction_count");
  const I depth = s.target.memory().sram_depth_rows;
  const auto side = text(preferred, "hemisphere");
  if (planes <= 0 || planes > 4 || rows <= 0 || rows > depth)
    throw GraphSramAllocationFailure("planar transport request exceeds a bank or four byte planes");
  size_t excludedQueues = 0;
  auto resources = transportConstraints(transportNode, side, protectedBuffers, excludedQueues);
  const I bank = field(preferred, "bank");
  if (transportNode < 0 || transportNode > I(planner.nodes.size()) || !peerRelayPlanes ||
      !llvm::is_contained(peerRelayPlanes.asArrayRef(), planes) || protectedBuffers.size() != 2)
    throw GraphSramAllocationFailure("transport has no planned tile or plane width at " +
                                     s.transportPhase);
  const auto other = side == "east" ? "west" : "east";
  const auto src = protectedBuffers[0];
  const bool unpack = text(src, "hemisphere") == side;
  if (text(protectedBuffers[1], "hemisphere") != other ||
      (!unpack && text(src, "hemisphere") != other))
    throw GraphSramAllocationFailure("transport endpoints disagree with the planned relay at " +
                                     s.transportPhase);
  auto tile = llvm::dyn_cast<mlir::DictionaryAttr>(peerRelayBindings[transportNode]);
  const auto key = relayClass(side, planes, bank);
  auto ranges = tile ? tile.getAs<mlir::ArrayAttr>(key) : mlir::ArrayAttr{};
  if (!ranges)
    throw GraphSramAllocationFailure("missing bound peer relay for " + s.transportPhase);
  if (unpack) {
    const bool allBanks = field(src, "bank_tile_rows") && s.target.memory().banks_per_slice > 1;
    const auto queues = unpackQueues(allBanks ? -1 : field(src, "bank"), slices(src));
    if (auto alternative = tile.getAs<mlir::ArrayAttr>(key + unpackClass(queues)))
      ranges = alternative;
  }
  I previous = 0;
  for (auto entry : ranges) {
    auto band = llvm::dyn_cast<mlir::DictionaryAttr>(entry);
    auto integer = [&](llvm::StringRef key) -> I {
      auto v = band ? band.getAs<mlir::IntegerAttr>(key) : mlir::IntegerAttr{};
      if (!v)
        throw GraphSramAllocationFailure("invalid bound peer relay field for " + s.transportPhase);
      return v.getInt();
    };
    I through = integer("rows_through"), first = integer("first_slice"), selected = integer("bank"),
      row = integer("base_row");
    if (through <= previous || through > depth || first < 0 ||
        first > s.target.memory().slices_per_hemisphere - planes || selected < 0 ||
        selected >= s.target.memory().banks_per_slice || row < 0 || row > depth - through)
      throw GraphSramAllocationFailure("invalid bound peer relay geometry for " + s.transportPhase);
    previous = through;
    if (rows > through)
      continue;
    fc::analysis::MemoryResourceRegion home{"transport.relay",
                                            range(planes, first),
                                            {selected},
                                            fc::analysis::memoryHemisphereMask(side),
                                            row,
                                            rows,
                                            0,
                                            1,
                                            true,
                                            true};
    if (!resources.reserve(home))
      throw GraphSramAllocationFailure("bound peer relay conflicts with live MEM or ICU queue at " +
                                       s.transportPhase);
    transportBufferPlan.push_back(
        J{{"consumer_node", transportNode},
          {"phase", s.transportPhase},
          {"side", side},
          {"bank", selected},
          {"slices", s.array(home.slices)},
          {"base_row", row},
          {"rows", rows},
          {"binding", "physical_tensor"},
          {"relay_role",
           unpack ? (s.selectedScalarPack.empty() ? "source_sxm_unpack" : "source_sxm_pack")
                  : "peer_copy"},
          {"release", "after_copy_drain"},
          {"excluded_weight_queues", I(excludedQueues)}});
    return s.change(preferred,
                    J{{"slices", s.array(home.slices)}, {"base_row", row}, {"bank", selected}});
  }
  throw GraphSramAllocationFailure("no bound relay capacity for " + s.transportPhase +
                                   "; replan its transfer");
}
DensePhysicalElement densePhysical(mlir::DictionaryAttr home, const V &shape, I index) {
  const auto native = [](mlir::DictionaryAttr p) {
    return static_cast<bool>(p.getAs<mlir::StringAttr>("dense_attention_role"));
  };
  const I word = s.target.memory().bytes_per_word, tile = s.target.throughput().mxm_rows;
  const I lanes = s.target.throughput().lanes_per_tile, tileRows = s.target.throughput().tile_rows;
  if (!native(home))
    return DensePhysicalElement{home, shape, index};
  const auto role = text(home, "dense_attention_role");
  if (llvm::StringRef(role).starts_with("flash_")) {
    const I heads = field(home, "heads"), dim = field(home, "head_dim"),
            group = field(home, "query_heads_per_kv");
    const I qr = field(home, "flash_query_rows"), count = field(home, "instruction_count");
    if (shape.size() != 2 || shape[1] != heads * dim || shape[0] != 32 || dim % 32 || group <= 0 ||
        qr % 32 || index < 0 || index >= product(shape))
      throw std::runtime_error("Flash tile logical geometry mismatch");
    const I token = index / shape[1], head = index % shape[1] / dim, d = index % dim;
    I row = 0, lane = 0, side = 0;
    if (role == "flash_query" || role == "flash_context") {
      const auto headMajor = home.getAs<mlir::BoolAttr>("query_head_major");
      const I kv = head / group, query = headMajor && headMajor.getValue()
                                             ? (head % group) * 32 + token
                                             : token * group + head % group;
      side = kv % 2;
      if (role == "flash_query") {
        row = (kv / 2) * qr * (dim / 32) + (d / 32) * qr + query;
        lane = d % 32;
      } else {
        row = ((kv / 2) * (qr / 32) + query / 32) * dim + (d / 32) * 32 + query % 32;
        lane = d % 32;
      }
    } else if (role == "flash_key") {
      side = head % 2;
      row = (head / 2) * dim + (d / 32) * 32 + token;
      lane = d % 32;
    } else if (role == "flash_value") {
      side = 1 - head % 2;
      row = (head / 2) * dim + d;
      lane = token;
    } else
      throw std::runtime_error("unknown Flash tile physical role");
    auto ids = slices(home);
    if (ids.size() != 2 || row < 0 || row >= count)
      throw std::runtime_error("Flash tile address exceeds planar allocation");
    auto planar = s.placement("fp16_pair_planar", ids, side ? "west" : "east", field(home, "bank"),
                              field(home, "base_row"), count);
    return {planar, {count, word}, row * word + lane};
  }
  const auto kind = text(home, "kind");
  const I heads = field(home, "heads"), dim = field(home, "head_dim");
  const I tokenStride = field(home, "token_stride");
  if (shape.size() != 2 || heads <= 0 || dim <= 0 || dim % word || shape[1] != heads * dim ||
      index < 0 || index >= product(shape) || tokenStride < shape[0] ||
      (role != "context" && tokenStride % tile))
    throw std::runtime_error("dense attention transport has incompatible logical geometry");
  const I token = index / shape[1], feature = index % shape[1];
  const I head = feature / dim, block = feature % dim / word;
  const I headBlocks = dim / word;
  const I blocksPerHalf = std::max<I>(1, headBlocks / 2);
  I row = 0, pair = 0, segmentReduction = block;
  std::string hemisphere;
  if (role == "context") {
    const auto packed = home.getAs<mlir::BoolAttr>("head_block_packed");
    const bool planar = packed && packed.getValue();
    const auto pairedAttr = home.getAs<mlir::BoolAttr>("hemisphere_paired");
    const bool paired = planar && pairedAttr && pairedAttr.getValue();
    const I headsPerKv = field(home, "query_heads_per_kv");
    const bool singleKv = paired && headsPerKv == heads;
    if (planar ? (kind != "fp16_pair_planar" || (slices(home).size() != (paired ? 4u : 2u) &&
                                                 !(singleKv && slices(home).size() == 2)))
               : (kind != "fp16_head_planar" || slices(home).size() != size_t(2 * headBlocks)))
      throw std::runtime_error(
          "dense attention context requires one planar byte pair per head block");
    row = (head * (planar ? headBlocks : 1) + (planar ? block : 0)) * tokenStride + token;
    pair = planar ? 0 : block;
    if (paired) {
      const I headsPerKv = field(home, "query_heads_per_kv");
      if (headsPerKv <= 0 || heads % headsPerKv)
        throw std::runtime_error("paired attention context lacks GQA ownership");
      pair = (head / headsPerKv) % 2;
    }
    const auto mirrored = home.getAs<mlir::BoolAttr>("mirrored");
    if (!mirrored || !mirrored.getValue())
      throw std::runtime_error("dense attention context ownership must be explicitly mirrored");
    hemisphere = "both";
  } else if (role == "query") {
    if (kind != "fp16_query_iw")
      throw std::runtime_error("dense attention query requires native IW layout");
    const I headsPerKv = field(home, "query_heads_per_kv");
    if (headsPerKv <= 0 || heads % headsPerKv)
      throw std::runtime_error("dense attention query is missing GQA ownership");
    hemisphere = (head / headsPerKv) % 2 ? "west" : "east";
    row = ((head * blocksPerHalf + block % blocksPerHalf) * (tokenStride / tile) + token / tile) *
              tileRows +
          token % tile / lanes;
    pair = token % lanes;
  } else if (role == "key") {
    if (kind != "fp16_head_planar")
      throw std::runtime_error("dense attention key requires head-planar layout");
    hemisphere = head % 2 ? "west" : "east";
    row = (head * blocksPerHalf + block % blocksPerHalf) * tokenStride + token;
    pair = block / blocksPerHalf;
  } else if (role == "value") {
    if (kind != "fp16_value_x16" || slices(home).size() % (2 * lanes))
      throw std::runtime_error("dense attention value requires native distributed layout");
    hemisphere = head % 2 ? "west" : "east";
    const I groups = slices(home).size() / (2 * lanes);
    if (groups <= 0)
      throw std::runtime_error("dense attention value has no physical slice group");
    segmentReduction = block % groups;
    row = ((head * headBlocks + block) * (tokenStride / tile) + token / tile) * tileRows +
          token % tile / lanes;
    pair = segmentReduction * lanes + token % lanes;
  } else {
    throw std::runtime_error("unknown dense attention transport role");
  }
  auto ids = slices(home);
  I bank = field(home, "bank"), base = field(home, "base_row");
  if (auto segments = home.getAs<mlir::ArrayAttr>("segments")) {
    bool found = false;
    for (auto attribute : segments) {
      auto segment = llvm::cast<mlir::DictionaryAttr>(attribute);
      if (segmentReduction < field(segment, "reduction_begin") ||
          segmentReduction >= field(segment, "reduction_end"))
        continue;
      if (found)
        throw std::runtime_error("dense attention layout segments overlap");
      found = true;
      ids = slices(segment);
      bank = field(segment, "bank");
      base = field(segment, "base_row");
      if (role == "key")
        pair = 0;
      if (role == "value")
        pair = token % lanes;
    }
    if (!found)
      throw std::runtime_error("dense attention layout has no segment for a head block");
  } else if (role == "query" && block >= blocksPerHalf) {
    throw std::runtime_error("dense attention query requires explicit rotary-half segments");
  }
  const I count = field(home, "instruction_count");
  if (pair < 0 || 2 * pair + 1 >= I(ids.size()) || row < 0 || row >= count)
    throw std::runtime_error("dense attention transport exceeds its native allocation");
  auto planar = s.placement("fp16_pair_planar", {ids[2 * pair], ids[2 * pair + 1]}, hemisphere,
                            bank, base, count);
  return DensePhysicalElement{planar, {1, count * word}, row * word + feature % word};
}

std::optional<FifoCaptureWord> fifoCaptureWord(const Tensor &value, I row) {
  const I cols = value.shape[1], word = s.target.memory().bytes_per_word;
  const auto first = value.refs[row * cols];
  const auto home = cache.at({first.node, first.output});
  const auto &src = planner.nodes[first.node].outputs[first.output];
  const bool pair = text(home, "kind") == "fp16_hemisphere_pair_planar";
  const auto hemisphere = text(home, "hemisphere");
  if (text(home, "kind") == "token_partition_planar" && packedResultSides.count(first.node)) {
    const auto owners = home.getAs<mlir::ArrayAttr>("partition_row_sides");
    const auto slots = home.getAs<mlir::ArrayAttr>("partition_row_indices");
    const I height = field(home, "partition_storage_rows");
    if (!owners || !slots || src.shape.size() != 2 || height <= 0 || hemisphere != "both" ||
        slices(home).size() != 2 || field(home, "address_stride") != 1 ||
        field(home, "bank_tile_rows") || home.get("planar_read") || home.get("storage_shape") ||
        home.get("storage_offset") ||
        !fc::plan::fifoWordView(value.refs, row * cols, cols, src.shape[0], src.shape[1], word,
                                false, -1))
      return {};
    const I logical = first.index / src.shape[1];
    if (logical >= I(owners.size()) || logical >= I(slots.size()))
      return {};
    const I side = llvm::cast<mlir::IntegerAttr>(owners[logical]).getInt();
    const I slot = llvm::cast<mlir::IntegerAttr>(slots[logical]).getInt();
    const I offset = (first.index % src.shape[1] / word) * height + slot;
    if (side != packedResultSides.at(first.node).at(logical) || slot < 0 || slot >= height ||
        offset >= field(home, "instruction_count"))
      return {};
    return FifoCaptureWord{home, offset, side};
  }
  if (src.shape.size() != 2 || (!pair && text(home, "kind") != "fp16_pair_planar") ||
      slices(home).size() != 2 || field(home, "address_stride") != 1 ||
      (!pair && field(home, "bank_tile_rows")) || home.get("planar_read") ||
      home.get("storage_shape") || home.get("storage_offset") ||
      (hemisphere != "both" && hemisphere != "east" && hemisphere != "west"))
    return {};
  auto capture =
      fc::plan::fifoWordView(value.refs, row * cols, cols, src.shape[0], src.shape[1], word, pair,
                             hemisphere == "both" ? -1 : int(hemisphere == "west"));
  if (!capture || capture->offset >= field(home, "instruction_count"))
    return {};
  const I stripe = field(home, "bank_tile_rows");
  auto readHome =
      stripe ? s.change(home, J{{"bank", field(home, "bank") ^ ((capture->offset / stripe) % 2)},
                                {"bank_tile_rows", 0}})
             : home;
  return FifoCaptureWord{readHome, capture->offset, capture->side};
}
// A concat of native N pages may already be one physical matrix. Prove
// every element's lane, hemisphere and address before replacing its view.
mlir::DictionaryAttr contiguousPairView(const Tensor &value) {
  const I width = s.target.memory().bytes_per_word, pair = 2 * width;
  if (value.refs.empty() || value.shape.size() != 2 ||
      (value.dtype != "bf16" && value.dtype != "f32"))
    return {};
  const auto first = value.refs.front();
  if (first.node < 0 || first.index != 0 || !cache.count({first.node, first.output}))
    return {};
  auto native = cache.at({first.node, first.output});
  const auto kind = text(native, "kind");
  const I rows = value.shape[0], columns = value.shape[1];
  if (kind !=
          (value.dtype == "bf16" ? "fp16_hemisphere_pair_planar" : "fp32_hemisphere_pair_planar") ||
      text(native, "hemisphere") != "both" || slices(native).size() != size_t(value.bytes()) ||
      field(native, "address_stride") != 1 || field(native, "bank_tile_rows") ||
      native.get("storage_shape"))
    return {};
  for (I j = 0; j < value.size(); ++j) {
    const auto ref = value.refs[j];
    auto found = cache.find({ref.node, ref.output});
    if (ref.node < 0 || found == cache.end())
      return {};
    const auto &producer = planner.nodes[ref.node].outputs[ref.output];
    const auto &shape = producer.shape;
    auto source = found->second;
    if (producer.dtype != value.dtype || shape.size() != 2 || shape[0] != rows || shape[1] % pair ||
        text(source, "kind") != kind || text(source, "hemisphere") != "both" ||
        slices(source) != slices(native) || field(source, "bank") != field(native, "bank") ||
        field(source, "address_stride") != 1 || field(source, "bank_tile_rows") ||
        source.get("storage_shape") || ref.index < 0 || ref.index >= producer.size())
      return {};
    const I column = j % columns, sourceColumn = ref.index % shape[1];
    if (ref.index / shape[1] != j / columns || sourceColumn % pair != column % pair ||
        field(source, "base_row") + sourceColumn / pair * rows + ref.index / shape[1] !=
            field(native, "base_row") + column / pair * rows + j / columns)
      return {};
  }
  const I words = ((columns + pair - 1) / pair) * rows;
  if (field(native, "base_row") + words > s.target.memory().words_per_bank)
    return {};
  return s.change(native, J{{"instruction_count", words}});
}

bool preferMirroredTap(I ni) const {
  if (ni < 0 || ni >= I(planner.nodes.size()) || s.target.streams().streams_per_direction < 22)
    return false;
  const auto enabled = planner.policies.getAs<mlir::BoolAttr>("ftlpu.passive_sr_multicast");
  if (enabled && !enabled.getValue())
    return false;
  const auto &node = planner.nodes[ni];
  if (!node.mirroredJoin || node.gatheredFifo || node.inputs.size() != 1 ||
      node.inputs[0].external() || node.inputs[0].refs.empty() || !joinedRegions.count({ni, 0}))
    return false;
  const auto users = consumersByValue.find({ni, 0});
  return users != consumersByValue.end() && llvm::any_of(users->second, [&](I id) {
           return id >= 0 && id < I(planner.nodes.size()) &&
                  (planner.nodes[id].residentActivationTileCommands ||
                   (planner.nodes[id].residentComputeRegion && planner.nodes[id].pairedColumnReader>=0));
         });
}
bool rotaryTileOverlap() const {
  const auto policy = planner.policies.getAs<mlir::BoolAttr>("ftlpu.rope_tile_overlap");
  return policy && policy.getValue();
}

// A projected column program binds the W8 result streams for the whole
// image. Both flags survive Stream replay. Its BF16 products use those
// same ports, with a passive return to East for West computations.
bool projectedColumnProducts() const {
  return planner.columnQK && planner.splitMxmResults &&
         fc::target::NativeProjectionTiming::fits(s.target);
}

I wideWaveCapacity() const {
  if (projectedColumnProducts()) {
    using E=fc::target::StreamEndpoint;
    using D=fc::target::StreamDirection;
    return planner.mxmBufferOverlap && s.target.memory().hemispheres==2 &&
           s.target.throughput().mxms_per_hemisphere==2 &&
           s.target.streams().streams_per_direction==32 &&
           s.target.supports_route(E::VxmBridgeResult,E::Mem,D::East) ? 4 : 1;
  }
  // Native panels use one fixed BF16 ingress pair per side. Local
  // compute can overlap the next panel after its ingress lease ends.
  if (fc::target::NativeProjectionTiming::fits(s.target))
    return planner.mxmBufferOverlap && s.target.streams().streams_per_direction==32
        ? std::min<I>(2,s.target.memory().hemispheres) *
          std::min<I>(2,s.target.throughput().mxms_per_hemisphere) : 1;
  const auto &ports = s.target.streams();
  const I sides = s.target.memory().hemispheres, units = s.target.throughput().mxms_per_hemisphere;
  if (!planner.mxmBufferOverlap || sides != 2 ||
      !s.target.supports_route(fc::target::StreamEndpoint::VxmBridgeResult,
                               fc::target::StreamEndpoint::Mem, fc::target::StreamDirection::East))
    return 1;
  I count = sides * units;
  // Four input bytes per local MXM. Remote results cross the bridge, so
  // give every participating MXM four globally disjoint result streams.
  I usable = 0;
  while (usable < ports.streams_per_direction && !ftlpu::software::runtime::c2cDefaultStream(
      usable, ports.streams_per_direction, ports.c2c_streams_per_direction))
    ++usable;
  while (count > 1 && 4 * ((count + sides - 1) / sides + count) > usable)
    --count;
  return count;
}

// Return the actual planar home and relative row of a retained output.
// Each auxiliary band holds one word per side at the same row address.
std::pair<mlir::DictionaryAttr, I> terminalBand(I ni, I row) {
  const I height = planner.nodes.at(ni).outputs.front().shape[0] / 4;
  const I head = row / height;
  const Key key{ni, head ? -500 - (2 * head - 1) : 0};
  auto main = cache.at({ni, 0});
  auto home = cache.at(key);
  if (head < 0 || head >= 4 || last.at(key) != I(planner.nodes.size()) ||
      text(home, "hemisphere") != "both" || text(home, "kind") != "fp16_pair_planar" ||
      field(home, "bank") != field(main, "bank") || slices(home).size() != 2 ||
      field(home, "address_stride") != 1 || field(home, "bank_tile_rows") ||
      field(home, "instruction_count") != (head ? height : 8 * height) ||
      home.get("partition_row_sides") || home.get("storage_shape") || home.get("storage_offset") ||
      home.get("planar_read") || home.get("native_read_home"))
    throw GraphSramAllocationFailure("incompatible terminal row band");
  return {home, row % height};
} // Untimed physical contract. MLIR SSA edges carry operand provenance. These
// attributes carry unit assignments, alias sets, queue constraints and input
// images that cannot be recovered from the shapes of those edges.
struct PhysicalFields {
  mlir::Builder b;
  mlir::NamedAttrList fields;
  explicit PhysicalFields(mlir::MLIRContext &ctx) : b(&ctx) {}
  static void require(bool ok, llvm::StringRef why) {
    if (!ok)
      throw std::runtime_error("invalid physical Stream: " + why.str());
  }
  template <class T> static T as(mlir::Attribute a) {
    auto v = llvm::dyn_cast_if_present<T>(a);
    require(bool(v), "missing or ill-typed field");
    return v;
  }
  template <class T> T get(llvm::StringRef key) {
    auto a = fields.get(key);
    require(bool(a), key);
    return as<T>(a);
  }
  mlir::DictionaryAttr dict() { return fields.getDictionary(b.getContext()); }
  mlir::Attribute pack(I i) { return b.getI64IntegerAttr(i); }
  mlir::Attribute pack(bool flag) { return b.getBoolAttr(flag); }
  mlir::Attribute pack(float f) { return b.getF32FloatAttr(f); }
  mlir::Attribute pack(const std::string &s) { return b.getStringAttr(s); }
  mlir::Attribute pack(mlir::DictionaryAttr p) { return p ? mlir::Attribute(p) : b.getUnitAttr(); }
  mlir::Attribute pack(const V &ids) { return b.getDenseI64ArrayAttr(ids); }
  mlir::Attribute pack(Key k) { return pack(V{k.first, k.second}); }
  mlir::Attribute pack(BroadcastKey k) {
    auto [a, b, c] = k;
    return pack(V{a, b, c});
  }
  mlir::Attribute pack(const VideoSlab &v) {
    return b.getArrayAttr({pack(v.home), pack(V{v.firstY, v.rows, v.rowWords})});
  }
  mlir::Attribute pack(const fc::plan::PairedWindow &w) {
    return b.getArrayAttr({pack(w.scores), pack(V{w.scale, w.maximum, w.peak, w.shifted, w.sum,
                                                  w.cast, w.transpose})});
  }
  template <class A, class B> mlir::Attribute pack(const std::map<A, B> &m) {
    llvm::SmallVector<mlir::Attribute> entries;
    for (auto &[k, v] : m)
      entries.push_back(b.getArrayAttr({pack(k), pack(v)}));
    return b.getArrayAttr(entries);
  }
  template <class Seq> mlir::Attribute pack(const Seq &values) {
    llvm::SmallVector<mlir::Attribute> entries;
    for (const auto &v : values)
      entries.push_back(pack(v));
    return b.getArrayAttr(entries);
  }
  void unpack(mlir::Attribute a, I &i) { i = as<mlir::IntegerAttr>(a).getInt(); }
  void unpack(mlir::Attribute a, bool &v) { v = as<mlir::BoolAttr>(a).getValue(); }
  void unpack(mlir::Attribute a, float &v) { v = float(as<mlir::FloatAttr>(a).getValueAsDouble()); }
  void unpack(mlir::Attribute a, std::string &v) { v = as<mlir::StringAttr>(a).getValue().str(); }
  void unpack(mlir::Attribute a, mlir::DictionaryAttr &p) {
    if (!llvm::isa<mlir::UnitAttr>(a))
      p = as<mlir::DictionaryAttr>(a);
  }
  void unpack(mlir::Attribute a, V &v) {
    auto r = as<mlir::DenseI64ArrayAttr>(a).asArrayRef();
    v.assign(r.begin(), r.end());
  }
  V ids(mlir::Attribute a, size_t count) {
    V v;
    unpack(a, v);
    require(v.size() == count, "wrong index count");
    return v;
  }
  mlir::ArrayAttr pair(mlir::Attribute a) {
    auto p = as<mlir::ArrayAttr>(a);
    require(p.size() == 2, "expected pair");
    return p;
  }
  void unpack(mlir::Attribute a, Key &k) {
    auto v = ids(a, 2);
    k = {v[0], v[1]};
  }
  void unpack(mlir::Attribute a, BroadcastKey &k) {
    auto v = ids(a, 3);
    k = {v[0], v[1], v[2]};
  }
  void unpack(mlir::Attribute a, VideoSlab &v) {
    auto p = pair(a);
    unpack(p[0], v.home);
    auto r = ids(p[1], 3);
    v.firstY = r[0];
    v.rows = r[1];
    v.rowWords = r[2];
  }
  void unpack(mlir::Attribute a, fc::plan::PairedWindow &w) {
    auto p = pair(a);
    auto r = ids(p[1], 7);
    unpack(p[0], w.scores);
    std::tie(w.scale, w.maximum, w.peak, w.shifted, w.sum, w.cast, w.transpose) =
        std::tie(r[0], r[1], r[2], r[3], r[4], r[5], r[6]);
  }
  void unpack(mlir::Attribute a, PairedSumInputs &v) {
    auto p = pair(a);
    unpack(p[0], v[0]);
    unpack(p[1], v[1]);
  }
  template <class A, class B> void unpack(mlir::Attribute a, std::map<A, B> &m) {
    for (auto item : as<mlir::ArrayAttr>(a)) {
      auto p = pair(item);
      A key{};
      B value{};
      unpack(p[0], key);
      unpack(p[1], value);
      require(m.emplace(std::move(key), std::move(value)).second, "duplicate physical assignment");
    }
  }
  template <class Seq> void unpack(mlir::Attribute a, Seq &values) {
    for (auto item : as<mlir::ArrayAttr>(a)) {
      typename Seq::value_type v{};
      unpack(item, v);
      values.insert(values.end(), std::move(v));
    }
  }
  mlir::Attribute pack(int value) { return pack(I(value)); }
  void unpack(mlir::Attribute a, int &i) {
    I value;
    unpack(a, value);
    i = int(value);
  }
  template <class A, class B> mlir::Attribute pack(const std::pair<A, B> &v) {
    return b.getArrayAttr({pack(v.first), pack(v.second)});
  }
  template <class A, class B> void unpack(mlir::Attribute a, std::pair<A, B> &v) {
    auto p = pair(a);
    unpack(p[0], v.first);
    unpack(p[1], v.second);
  }
  mlir::Attribute pack(const PlanarNormTileStorage &r) {
    return b.getArrayAttr({pack(r.prepareGain), pack(r.scaleTokenRows), pack(r.inputs),
                           pack(r.transposed), pack(r.firstRows), pack(r.phase), pack(r.gain),
                           pack(r.broadcastGain), pack(r.padding), pack(r.partials), pack(r.mean),
                           pack(r.estimate), pack(r.factor), pack(r.weighted), pack(r.diagonal),
                           pack(r.cross), pack(r.scaled), pack(r.tokenFactors)});
  }
  void unpack(mlir::Attribute a, PlanarNormTileStorage &r) {
    auto row = as<mlir::ArrayAttr>(a);
    require(row.size() == 18, "invalid PlanarNormTileStorage");
    unpack(row[0], r.prepareGain);
    unpack(row[1], r.scaleTokenRows);
    unpack(row[2], r.inputs);
    unpack(row[3], r.transposed);
    unpack(row[4], r.firstRows);
    unpack(row[5], r.phase);
    unpack(row[6], r.gain);
    unpack(row[7], r.broadcastGain);
    unpack(row[8], r.padding);
    unpack(row[9], r.partials);
    unpack(row[10], r.mean);
    unpack(row[11], r.estimate);
    unpack(row[12], r.factor);
    unpack(row[13], r.weighted);
    unpack(row[14], r.diagonal);
    unpack(row[15], r.cross);
    unpack(row[16], r.scaled);
    unpack(row[17], r.tokenFactors);
  }
  mlir::Attribute pack(const ProjectionWordRun &r) {
    return b.getArrayAttr(
        {pack(r.row), pack(r.count), pack(r.side), pack(r.address), pack(r.home)});
  }
  void unpack(mlir::Attribute a, ProjectionWordRun &r) {
    auto row = as<mlir::ArrayAttr>(a);
    require(row.size() == 5, "invalid ProjectionWordRun");
    unpack(row[0], r.row);
    unpack(row[1], r.count);
    unpack(row[2], r.side);
    unpack(row[3], r.address);
    unpack(row[4], r.home);
  }
  mlir::Attribute pack(const ProjectionReplica &r) {
    return b.getArrayAttr({pack(r.source), pack(r.destination), pack(r.sourceRow),
                           pack(r.destinationRow), pack(r.count), pack(r.blocks),
                           pack(r.sourceStep), pack(r.destinationStep)});
  }
  void unpack(mlir::Attribute a, ProjectionReplica &r) {
    auto row = as<mlir::ArrayAttr>(a);
    require(row.size() == 8, "invalid ProjectionReplica");
    unpack(row[0], r.source);
    unpack(row[1], r.destination);
    unpack(row[2], r.sourceRow);
    unpack(row[3], r.destinationRow);
    unpack(row[4], r.count);
    unpack(row[5], r.blocks);
    unpack(row[6], r.sourceStep);
    unpack(row[7], r.destinationStep);
  }
  mlir::Attribute pack(const RotaryWord &r) {
    return b.getArrayAttr({pack(r.p), pack(r.address), pack(r.side)});
  }
  void unpack(mlir::Attribute a, RotaryWord &r) {
    auto row = as<mlir::ArrayAttr>(a);
    require(row.size() == 3, "invalid RotaryWord");
    unpack(row[0], r.p);
    unpack(row[1], r.address);
    unpack(row[2], r.side);
  }
  mlir::Attribute pack(const WideProductLane &r) {
    return b.getArrayAttr({pack(r.first), pack(r.slot), pack(r.direct)});
  }
  void unpack(mlir::Attribute a, WideProductLane &r) {
    auto row = as<mlir::ArrayAttr>(a);
    require(row.size() == 3, "invalid WideProductLane");
    unpack(row[0], r.first);
    unpack(row[1], r.slot);
    unpack(row[2], r.direct);
  }
  mlir::Attribute pack(const WideWordRun &r) {
    return b.getArrayAttr(
        {pack(r.home), pack(r.beat), pack(r.address), pack(r.count), pack(r.stride)});
  }
  void unpack(mlir::Attribute a, WideWordRun &r) {
    auto row = as<mlir::ArrayAttr>(a);
    require(row.size() == 5, "invalid WideWordRun");
    unpack(row[0], r.home);
    unpack(row[1], r.beat);
    unpack(row[2], r.address);
    unpack(row[3], r.count);
    unpack(row[4], r.stride);
  }
  template <class T> void fieldIO(bool load, llvm::StringRef key, T &value) {
    if (!load)
      fields.set(key, pack(value));
    else {
      auto a = fields.get(key);
      require(bool(a), key);
      unpack(a, value);
    }
  }
  // Reports are optional diagnostics. They are never used as tile recipes.
  void report(bool load, llvm::StringRef key, llvm::json::Array &data) {
    if (!load) {
      if (data.empty())
        return;
      std::string str;
      llvm::raw_string_ostream(str) << llvm::json::Value(std::move(data));
      fields.set(key, b.getStringAttr(str));
    } else if (auto a = fields.get(key)) {
      auto value = llvm::json::parse(as<mlir::StringAttr>(a).getValue());
      if (!value)
        throw std::runtime_error(llvm::toString(value.takeError()));
      require(value->getAsArray() != nullptr, key);
      data = std::move(*value->getAsArray());
    }
  }
};
using PF = PhysicalFields;
void regionFields(PF &f, bool load, Node &n) {
  f.fieldIO(load, "kernel_tile_index", n.kernelTileIndex);
  f.fieldIO(load, "independent_activation_sides", n.independentActivationSides);
  f.fieldIO(load, "address_only_view", n.addressOnlyView);
  f.fieldIO(load, "planar_rotary_dim", n.planarRotaryDim);
  f.fieldIO(load, "projection_bias", n.projectionBias);
  f.fieldIO(load, "projection_page_sum", n.projectionPageSum);
  f.fieldIO(load, "paired_bias_sum", n.pairedBiasSum);
  f.fieldIO(load, "paired_page_sum", n.pairedPageSum);
  f.fieldIO(load, "inactive_sum_side", n.inactiveSumSide);
  f.fieldIO(load, "bias_word_offset", n.biasWordOffset);
  f.fieldIO(load, "activation_bias", n.activationBias);
  f.fieldIO(load, "activation_window", n.activationWindow);
  f.fieldIO(load, "opens_activation_window", n.opensActivationWindow);
  f.fieldIO(load, "planar_bf16_product", n.planarBf16Product);
  f.fieldIO(load, "resident_compute_region", n.residentComputeRegion);
  f.fieldIO(load, "resident_attention", n.residentAttention);
  f.fieldIO(load, "resident_activation_tile_commands", n.residentActivationTileCommands);
  f.fieldIO(load, "device_task_drain", n.deviceTaskDrain);
  f.fieldIO(load, "gathered_fifo", n.gatheredFifo);
  f.fieldIO(load, "fifo_capture_side", n.fifoCaptureSide);
  f.fieldIO(load, "fifo_panel_rows", n.fifoPanelRows);
  f.fieldIO(load, "drained_fifo_tile", n.drainedFifoTile);
  f.fieldIO(load, "fifo_output_local_mxm", n.fifoOutputLocalMxm);
  f.fieldIO(load, "causal_window_projection", n.causalWindowProjection);
  f.fieldIO(load, "video_weight_phase", n.videoWeightPhase);
  f.fieldIO(load, "rotary_epilogue_head_dim", n.rotaryEpilogueHeadDim);
  f.fieldIO(load, "local_normalization_rows", n.localNormalizationRows);
  f.fieldIO(load, "norm_features_in_rows", n.normFeaturesInRows);
  f.fieldIO(load, "planar_norm_epsilon", n.planarNormEpsilon);
  f.fieldIO(load, "parallel", n.parallel);
  f.fieldIO(load, "projection_solve_peer", n.projectionSolvePeer);
  f.fieldIO(load, "projection_page_family", n.projectionPageFamily);
  f.fieldIO(load, "bandwidth_planned_page", n.bandwidthPlannedPage);
  f.fieldIO(load, "projection_weight_group", n.projectionWeightGroup);
  f.fieldIO(load, "resident_stripe_first", n.residentStripeFirst);
  f.fieldIO(load, "resident_stripe_count", n.residentStripeCount);
  f.fieldIO(load, "takes_resident_weight_handoff", n.takesResidentWeightHandoff);
  f.fieldIO(load, "resident_wave_head", n.residentWaveHead);
  f.fieldIO(load, "projection_conv_group", n.projectionConvGroup);
  f.fieldIO(load, "projection_conv_ready", n.projectionConvReady);
  f.fieldIO(load, "projection_vector_member", n.projectionVectorMember);
  f.fieldIO(load, "resident_projection_input", n.residentProjectionInput);
  f.fieldIO(load, "pointwise_group", n.pointwiseGroup);
  f.fieldIO(load, "pointwise_row", n.pointwiseRow);
  f.fieldIO(load, "pointwise_shape", n.pointwiseShape);
  f.fieldIO(load, "recurrent", n.recurrent);
  f.fieldIO(load, "native_chunkwise_state", n.nativeChunkwiseState);
  f.fieldIO(load, "state_head_index", n.stateHeadIndex);
  f.fieldIO(load, "ffn", n.ffn);
  f.fieldIO(load, "mirrored_join", n.mirroredJoin);
  if (load ? bool(f.fields.get("replicated_bf16_words")) : n.replicatedBf16Words)
    f.fieldIO(load, "replicated_bf16_words", n.replicatedBf16Words);
  f.fieldIO(load, "fifo_tile_train", n.fifoTileTrain);
  f.fieldIO(load, "fifo_local_rows", n.fifoLocalRows);
  f.fieldIO(load, "partition_query_ingress", n.partitionQueryIngress);
  f.fieldIO(load, "attention_cache_ingress", n.attentionCacheIngress);
  f.fieldIO(load, "attention_key_prefix", n.attentionKeyPrefix);
  f.fieldIO(load, "head_ingress_argument", n.headIngressArgument);
  f.fieldIO(load, "head_ingress_offset", n.headIngressOffset);
  f.fieldIO(load, "head_ingress_west", n.headIngressWest);
  f.fieldIO(load, "matmul_lhs_join", n.matmulLhsJoin);
  f.fieldIO(load, "paired_matrix_rows", n.pairedMatrixRows);
  f.fieldIO(load, "paired_column_reader", n.pairedColumnReader);
  f.fieldIO(load, "replicate_columns", n.replicateColumns);
  f.fieldIO(load, "prefer_split_peer_rhs", n.preferSplitPeerRhs);
  f.fieldIO(load, "prefer_split_seed_assembly", n.preferSplitSeedAssembly);
  f.fieldIO(load, "prefer_paired_seed_window", n.preferPairedSeedWindow);
  f.fieldIO(load, "streamed_transpose_join", n.streamedTransposeJoin);
  f.fieldIO(load, "view_reason", n.viewReason);
  f.fieldIO(load, "out", n.out);
  f.report(load, "access", n.accessPlans);
  f.report(load, "projections", n.nativeProjectionReport);
  if (load && f.fields.get("gather"))
    n.videoGather.emplace();
  if (auto &g = n.videoGather) {
    V data{g->chain, g->time, g->h, g->w, g->c, g->bandRows, g->band};
    f.fieldIO(load, "gather", data);
    PF::require(data.size() == 7, "invalid gather");
    std::tie(g->chain, g->time, g->h, g->w, g->c, g->bandRows, g->band) =
        std::tie(data[0], data[1], data[2], data[3], data[4], data[5], data[6]);
    f.fieldIO(load, "pixels", g->pixels);
  }
}
void graphFields(PF &f, bool load, mlir::DictionaryAttr &zero, std::set<I> &deferred,
                 llvm::json::Array &report) {
  f.fieldIO(load, "zero", zero);
  f.fieldIO(load, "deferred", deferred);
  f.fieldIO(load, "internal", s.internal);
  f.fieldIO(load, "mask_placement", s.maskPlacement);
  f.fieldIO(load, "policies", planner.policies);
  f.fieldIO(load, "argument_count", planner.argumentCount);
  f.fieldIO(load, "mxm_buffer_overlap", planner.mxmBufferOverlap);
  // Older Stream files predate column fusion and use the original scheduler.
  auto columnFlag = [&](llvm::StringRef name, bool &value) {
    if (load && !f.fields.get(name))
      value = false;
    else if (load || value)
      f.fieldIO(load, name, value);
  };
  columnFlag("column_input_overlap", planner.columnInputOverlap);
  columnFlag("column_pipeline", planner.columnPipeline);
  columnFlag("column_qk", planner.columnQK);
  columnFlag("panel_softmax_columns", planner.panelSoftmaxColumns);
  columnFlag("fold_panel_reductions", planner.foldPanelReductions);
  columnFlag("panel_fifo_overlap", planner.panelFifoOverlap);
  columnFlag("panel_direct_fifo", planner.panelDirectFifo);
  columnFlag("padded_panel_key_words", planner.paddedPanelKeyWords);
  columnFlag("panel_query_pipeline", planner.panelQueryPipeline);
  columnFlag("panel_banked_columns", planner.panelBankedColumns);
  columnFlag("panel_fifo_queues", planner.panelFifoQueues);
  columnFlag("panel_hold_inputs", planner.panelHoldInputs);
  columnFlag("panel_operand_rows", planner.panelOperandRows);
  columnFlag("panel_paired_fifo", planner.panelPairedFifo);
  PF::require(!planner.panelPairedFifo || (planner.panelOperandRows && planner.foldPanelReductions),
              "paired FIFO capture requires panel operand geometry and folded reductions");
  PF::require(!planner.panelOperandRows || planner.panelFifoQueues,
              "panel operand geometry without FIFO queues");
  PF::require(!planner.panelHoldInputs || planner.panelFifoQueues,
              "immutable panel lifetime without FIFO queries");
  PF::require(!planner.panelFifoQueues || (planner.panelBankedColumns &&
              planner.panelDirectFifo && planner.panelFifoOverlap),
              "invalid independent FIFO queues in panel stream");
  PF::require(!planner.panelBankedColumns || (planner.panelQueryPipeline &&
              s.target.memory().banks_per_slice==2 && ftlpu::hw::kMemBanksPerSlice==2),
              "invalid independent bank binding in panel stream");
  PF::require(!planner.panelQueryPipeline || (planner.panelDirectFifo &&
              planner.panelSoftmaxColumns && planner.foldPanelReductions &&
              planner.panelFifoOverlap && planner.paddedPanelKeyWords && !planner.columnQK),
              "incomplete panel query pipeline in bound stream");
  columnFlag("pipelined_columns", planner.pipelinedColumns);
  columnFlag("split_mxm_results", planner.splitMxmResults);
  columnFlag("independent_half_scales", planner.independentHalfScales);
  if (load && !f.fields.get("direct_column_rows"))
    planner.directColumnRows = 0;
  else if (load || planner.directColumnRows) {
    if (load)
      PF::require(f.get<mlir::IntegerAttr>("direct_column_rows").getType().isSignlessInteger(64),
                  "invalid direct column extent type");
    f.fieldIO(load, "direct_column_rows", planner.directColumnRows);
    PF::require(planner.columnPipeline && planner.independentHalfScales &&
                    planner.splitMxmResults && planner.pipelinedColumns && !planner.columnQK &&
                    fc::target::NativeProjectionTiming::supportsLongSweep(
                        planner.target, planner.directColumnRows),
                "unsupported direct column extent");
  }
  f.fieldIO(load, "distributed_conv_output", planner.distributedConvOutput);
  f.fieldIO(load, "used_alternate_sum_pages", planner.usedAlternateSumPages);
  f.fieldIO(load, "tight_fit_memory", tightFitMemory);
  f.fieldIO(load, "physical_row_quantum", physicalRowQuantum);
  f.fieldIO(load, "separate_planar_stream_directions", separatePlanarStreamDirections);
  f.fieldIO(load, "last", last);
  f.fieldIO(load, "live", live);
  f.fieldIO(load, "joined_regions", joinedRegions);
  f.fieldIO(load, "packed_result_sides", packedResultSides);
  f.fieldIO(load, "saved_fifo_read_sides", savedFifoReadSides);
  f.fieldIO(load, "capture_birth", captureBirth);
  f.fieldIO(load, "pointwise_homes", pointwiseHomes);
  f.fieldIO(load, "flash_kv_preparation", flashKvPreparation);
  f.fieldIO(load, "scalar_column_gathers", scalarColumnGathers);
  f.fieldIO(load, "selected_pack_routes", selectedPackRoutes);
  f.fieldIO(load, "wide_product_reads", wideProductReads);
  f.fieldIO(load, "wide_product_lanes", wideProductLanes);
  f.fieldIO(load, "norm_tile_storage", normTileStorage);
  f.fieldIO(load, "expanded_norm_gains", expandedNormGains);
  f.fieldIO(load, "rotary_words", rotaryWords);
  f.fieldIO(load, "projection_bias_sources", projectionBiasSources);
  f.fieldIO(load, "projection_replicas", projectionReplicas);
  f.fieldIO(load, "projection_native_inputs", projectionNativeInputs);

  f.fieldIO(load, "lifetimes", cache);
  V planes;
  if (!load && peerRelayPlanes)
    planes.assign(peerRelayPlanes.asArrayRef().begin(), peerRelayPlanes.asArrayRef().end());
  f.fieldIO(load, "relay_widths", planes);
  if (load && !planes.empty())
    peerRelayPlanes = s.b.getDenseI64ArrayAttr(planes);
  std::map<BroadcastKey, mlir::DictionaryAttr> leases;
  if (!load)
    for (auto &q : exclusiveReadQueues)
      leases[{q.owner.second, q.begin, q.end}] = q.p;
  f.fieldIO(load, "read_leases", leases);
  if (load)
    for (auto &[key, p] : leases) {
      auto [slot, begin, end] = key;
      exclusiveReadQueues.push_back({{-2, slot}, begin, end, p});
    }
  f.fieldIO(load, "consumers", consumersByValue);
  f.fieldIO(load, "paired_sum_rounds", pairedSumRounds);
  f.fieldIO(load, "direct_peer_ports", directPeerPorts);
  f.fieldIO(load, "terminal_bands", terminalBands);
  f.fieldIO(load, "weight_slot_slices", weightSlotSlices);
  f.fieldIO(load, "recurrent_states", recurrentStates);
  f.fieldIO(load, "partition_output_homes", partitionOutputHomes);
  f.fieldIO(load, "retained_output_homes", retainedOutputHomes);
  f.fieldIO(load, "external_vector_homes", externalVectorHomes);
  f.fieldIO(load, "weight_ingress_windows", weightIngressWindows);
  f.fieldIO(load, "planned_scalar_tables", plannedScalarTables);
  f.fieldIO(load, "wide_broadcast_homes", wideBroadcastHomes);
  f.fieldIO(load, "wide_broadcast_operands", wideBroadcastOperands);
  f.fieldIO(load, "local_page_exports", localPageExports);
  f.fieldIO(load, "paired_sum_inputs", pairedSumInputs);
  f.fieldIO(load, "projected_left", projectedLeft);
  f.fieldIO(load, "projected_right", projectedRight);
  f.fieldIO(load, "paired_windows", pairedWindows);
  f.fieldIO(load, "window_owner", windowOwner);
  f.fieldIO(load, "video_slabs", videoSlabs);
  f.fieldIO(load, "video_maps", videoMaps);
  f.report(load, "allocations", memoryResourceAllocations);
  f.report(load, "selections", planner.strategySelections);
  f.report(load, "handoffs", report);
  I strategy = I(planner.ffnStrategy);
  f.fieldIO(load, "ffn_strategy", strategy);
  planner.ffnStrategy = fc::FfnScheduleStrategy(strategy);
}
Static nodeInput(I ni, I idx) const {
  auto it = overlapExternalBindings.find({ni, idx});
  if (it == overlapExternalBindings.end())
    throw std::runtime_error("unbound external Stream operand at " + planner.nodes.at(ni).name);
  return it->second;
}
