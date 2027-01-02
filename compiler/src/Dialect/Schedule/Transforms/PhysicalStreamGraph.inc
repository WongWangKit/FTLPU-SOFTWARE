static Tensor tensorType(mlir::Type type) {
  auto r = llvm::dyn_cast<mlir::RankedTensorType>(type);
  PF::require(r && r.hasStaticShape() && r.getNumElements() > 0, "invalid tensor type");
  Tensor t;
  t.shape.assign(r.getShape().begin(), r.getShape().end());
  auto e = r.getElementType();
  t.dtype = e.isF32()                               ? "f32"
            : e.isBF16()                            ? "bf16"
            : e.isInteger(8)                        ? "i8"
            : llvm::isa<mlir::Float8E4M3FNType>(e)  ? "f8E4M3FN"
            : llvm::isa<mlir::Float8E8M0FNUType>(e) ? "f8E8M0FNU"
                                                    : "";
  PF::require(!t.dtype.empty(), "unsupported physical element type");
  return t;
}
void restoreImages(PF &f, std::map<I, Static> &returned) {
  std::vector<Static> slots;
  for (auto attr : f.get<mlir::ArrayAttr>("images")) {
    PF image(s.context);
    image.fields = mlir::NamedAttrList(PF::as<mlir::DictionaryAttr>(attr));
    Tensor t = tensorType(image.get<mlir::TypeAttr>("type").getValue());
    auto bytes = image.get<mlir::StringAttr>("payload").getValue();
    PF::require(bytes.size() == t.size() * t.bytes(), "truncated input image");
    t.data.assign(bytes.begin(), bytes.end());
    image.fieldIO(true, "argument", t.constant);
    image.fieldIO(true, "offset", t.sourceOffset);
    image.fieldIO(true, "contiguous", t.sourceContiguous);
    if(image.fields.get("column_view")) {
      auto view=image.get<mlir::StringAttr>("column_view").getValue();
      PF::require(!t.sourceContiguous && view.size()<=128 && view.starts_with("/columns@"),
                  "invalid physical column view");
      t.sourceView=view.str();
    }
    auto home = image.get<mlir::DictionaryAttr>("placement");
    auto name = image.get<mlir::StringAttr>("name").getValue().str();
    I i = inputs.size();
    s.function.insertArgument(s.function.getNumArguments(), type(&s.context, t),
                              mlir::DictionaryAttr{}, s.loc);
    auto value = s.binding(t, home, "input", i, name,
                           s.function.getArgument(s.function.getNumArguments() - 1));
    slots.push_back({home, i, value});
    statics.emplace(std::to_string(i), slots.back());
    inputs.push_back(std::move(t));
  }
  std::map<I, I> results, states;
  std::map<Key, I> ports;
  f.fieldIO(true, "result_inputs", results);
  f.fieldIO(true, "state_inputs", states);
  f.fieldIO(true, "port_inputs", ports);
  for (auto &[index, slot] : results)
    returned[index] = slots.at(slot);
  for (auto &[key, slot] : ports)
    overlapExternalBindings[key] = slots.at(slot);
  for (auto &[index, slot] : states)
    initialStateBindings[index] = slots.at(slot).binding;
}

// Decode logical element runs against the actual SSA producer. Non-unit
// strides and repeated elements are legal. Holes and duplicate writes are not.
Tensor decodeView(mlir::Type ty, mlir::DictionaryAttr route, mlir::Operation *op,
                  const std::map<mlir::Operation *, I> &order) {
  Tensor t = tensorType(ty);
  if (auto external = route.getAs<mlir::IntegerAttr>("external_index")) {
    t.constant = external.getInt();
    t.sourceOffset = field(route, "source_offset_elements");
    if (route.get("source_view"))
      t.sourceView = text(route, "source_view");
    t.sourceContiguous = t.sourceView.empty();
    PF::require(t.external() && t.sourceOffset >= 0, "invalid input subview");
    return t;
  }
  auto ranges = route.getAs<mlir::ArrayAttr>("sources");
  if (!ranges)
    ranges = PF::as<mlir::ArrayAttr>(route.get("regions"));
  std::map<I, std::tuple<Ref, I, I>> pieces;
  for (auto a : ranges) {
    auto src = PF::as<mlir::DictionaryAttr>(a);
    I operand = field(src, "operand", -1);
    PF::require(operand >= 0 && operand < op->getNumOperands(), "source out of range");
    auto v = llvm::dyn_cast<mlir::OpResult>(op->getOperand(operand));
    PF::require(v && order.count(v.getOwner()), "expected earlier Stream producer");
    I owner = order.at(v.getOwner()), output = v.getResultNumber();
    const auto &producer = planner.nodes.at(owner).outputs.at(output);
    auto runs = PF::as<mlir::DenseI64ArrayAttr>(src.get("element_runs")).asArrayRef();
    PF::require(!runs.empty() && runs.size() % 4 == 0, "malformed element run");
    for (size_t i = 0; i < runs.size(); i += 4) {
      I dst = runs[i], base = runs[i + 1], count = runs[i + 2], stride = runs[i + 3];
      PF::require(dst >= 0 && count > 0 && count <= t.size() - dst && base >= 0 &&
                      base < producer.size() &&
                      (count == 1 || (stride >= -base / (count - 1) &&
                                      stride <= (producer.size() - 1 - base) / (count - 1))),
                  "invalid Stream element range");
      PF::require(
          pieces.emplace(dst, std::make_tuple(Ref{owner, output, base}, count, stride)).second,
          "duplicate element run");
    }
  }
  I cursor = 0;
  for (auto &[start, piece] : pieces) {
    auto [ref, n, step] = piece;
    PF::require(cursor == start, "overlap or hole in Stream route");
    if (n == t.size() && step == 1)
      t.refs = TensorRefs::contiguous(ref, n);
    else
      for (I j = 0; j < n; ++j)
        t.refs.push_back({ref.node, ref.output, ref.index + j * step});
    cursor += n;
  }
  PF::require(cursor == t.size(), "incomplete Stream route");
  return t;
}

void schedulePhysical(mlir::func::FuncOp fn) {
  PF f(s.context);
  f.fields = mlir::NamedAttrList(PF::as<mlir::DictionaryAttr>(fn->getAttr("ftlpu.physical_graph")));
  PF::require(field(f.dict(), "version") == 1 &&
                  f.fields.get("target") == s.target.to_attribute(&s.context),
              "incompatible physical graph version or target");
  mlir::DictionaryAttr zero;
  std::map<I, Static> returned;
  std::set<I> deferred;
  llvm::json::Array report;
  graphFields(f, true, zero, deferred, report);
  weightPolicy = fc::target::GraphWeightPaging::resolve(s.target, planner.policies);
  weightPingPong = weightPolicy.overlap;
  for (auto a : planner.policies)
    (*s.module)->setAttr(a.getName(), a.getValue());
  if (s.planarTransport())
    s.requestTransportBuffer = [this](auto preferred, auto protectedBuffers) {
      return allocateTransportBuffer(preferred, protectedBuffers);
    };
  auto records = PF::as<mlir::ArrayAttr>(fn->getAttr("ftlpu.bound_output_allocations"));
  for (auto attr : records) {
    auto record = PF::as<mlir::DictionaryAttr>(attr);
    if (!record.contains("base_row"))
      continue;
    auto row = field(record, "base_row", -1);
    if (row < 0 || row >= s.target.memory().sram_depth_rows)
      throw std::runtime_error("invalid bound Tensor output allocation");
  }
  restoreImages(f, returned);
  std::map<mlir::Operation *, I> order;
  for (auto region : fn.getOps<fc::stream::RegionOp>()) {
    Node n;
    I id = planner.nodes.size();
    n.name = region.getTileName().str();
    PF tile(s.context);
    tile.fields = mlir::NamedAttrList(PF::as<mlir::DictionaryAttr>(region->getAttr("physical")));
    regionFields(tile, true, n);
    auto sizes = tile.ids(tile.fields.get("port_sizes"), 2);
    PF::require(sizes[0] >= 0 && sizes[0] <= region.getInputPorts().size() && sizes[1] >= 0 &&
                    sizes[1] <= region.getInputPorts().size(),
                "port size");
    n.in.resize(sizes[0]);
    n.stagedInputs.resize(sizes[1]);
    for (auto [i, a] : llvm::enumerate(region.getInputPorts())) {
      auto port = PF::as<mlir::DictionaryAttr>(a);
      auto route = PF::as<mlir::DictionaryAttr>(region.getRoutes()[i]);
      auto value =
          decodeView(PF::as<mlir::TypeAttr>(port.get("type")).getValue(), route, region, order);
      if (i < n.in.size())
        n.in[i] = port.getAs<mlir::DictionaryAttr>("placement");
      if (i < n.stagedInputs.size())
        n.stagedInputs[i] = text(route, "delivery") == "resident";
      if (auto it = overlapExternalBindings.find({id, i}); it != overlapExternalBindings.end()) {
        const auto &image = inputs.at(it->second.index);
        // Literal identity is the packed dtype/shape/payload. Two SSA
        // literals may intentionally share one image. Arguments retain their
        // identity even when their example bytes happen to be equal.
        PF::require(value.external() &&
                        (value.constant == image.constant ||
                         (!planner.isArgument(value) && !planner.isArgument(image) &&
                          value.shape == image.shape && value.dtype == image.dtype)),
                    "ingress source mismatch");
        value.data = image.data;
      }
      for (Key src : value.refs.producers())
        tileReaders[src].emplace_back(id, i);
      n.inputs.push_back(std::move(value));
    }
    if (auto a = region->getAttrOfType<mlir::DictionaryAttr>("materialization"))
      n.materializedView =
          decodeView(PF::as<mlir::TypeAttr>(a.get("type")).getValue(), a, region, order);
    for (auto [i, a] : llvm::enumerate(region.getOutputPorts())) {
      auto home = PF::as<mlir::DictionaryAttr>(a);
      if (text(home, "kind") != "mxm_accumulator" && cache.at({id, i}) != home)
        throw std::runtime_error("physical Tensor port or dependency mismatch: " + n.name);
      Tensor t = tensorType(region->getResult(i).getType());
      t.refs = TensorRefs::contiguous({id, I(i), 0}, t.size());
      n.outputs.push_back(std::move(t));
    }
    for (auto temp : region.getScratch())
      n.workspaces.push_back(PF::as<mlir::DictionaryAttr>(temp));
    auto native = region.getBody().front().getOps<mlir::ModuleOp>();
    if (region.getImplementation() == "native_region") {
      PF::require(llvm::hasSingleElement(native), "expected one native region");
      n.module = (*native.begin()).clone();
      for (auto impl : n.module->getOps<mlir::func::FuncOp>())
        if (!impl.isDeclaration()) {
          PF::require(!n.function, "duplicate native implementation");
          n.function = impl;
        }
      PF::require(bool(n.function), "missing native implementation");
    } else
      PF::require(region.getBody().front().empty(), "unexpected native implementation");
    order.emplace(region, id);
    planner.nodes.push_back(std::move(n));
  }
  peerRelayBindings = fn->getAttrOfType<mlir::ArrayAttr>("ftlpu.bound_peer_relays");
  PF::require(peerRelayBindings && peerRelayBindings.size() == order.size() + 1,
              "peer relay count");
  auto ret = llvm::dyn_cast<mlir::func::ReturnOp>(fn.front().getTerminator());
  for (auto result : fn.getOps<fc::stream::WriteOp>()) {
    I index = finals.size();
    PF::require(index == result.getIndex(), "unordered result");
    finals.push_back(decodeView(result.getValue().getType(), result.getView(), result, order));
    outputHomes.emplace_back();
    if (result->hasAttr("resident_only"))
      continue;
    PF::require(ret && ret.getNumOperands() > externalOutputs.size() &&
                    ret.getOperand(externalOutputs.size()) == result.getValue(),
                "invalid exported output");
    externalOutputs.insert(index);
    auto &home = outputHomes.back();
    home.placement = PF::as<mlir::DictionaryAttr>(result->getAttr("export_placement"));
    home.gather = PF::as<mlir::BoolAttr>(result->getAttr("requires_gather")).getValue();
    f.unpack(result->getAttr("export_shape"), home.shape);
    auto gathered = cache.find({-3, index});
    if (home.gather != (gathered != cache.end()) ||
        (home.gather && home.placement != gathered->second))
      throw std::runtime_error("physical Tensor output disagrees with its bound tiles");
  }
  PF::require(ret && ret.getNumOperands() == externalOutputs.size(), "missing exported output");
  fs::create_directories(directory);
  scheduleStreamRegions(zero, returned, deferred, std::move(report));
  (*s.module)->setAttr("ftlpu.decoder_graph_matcher", s.b.getStringAttr("shared"));
  if (auto trace = fn->getAttrOfType<mlir::StringAttr>("ftlpu.origin_report"))
    std::ofstream(directory / "lowering_path.json") << trace.getValue().str();
}
