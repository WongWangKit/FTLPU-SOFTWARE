// Tile indices here are relative to the semantic decomposition, before any
// locality/overlap reordering. A replay must never run the ordering heuristics.
static const llvm::StringRef projectionOverlapFlags[]={
    "projection_solve_overlap","projection_conv_overlap","activation_page_overlap",
    "paired_sum_overlap","projection_vector_overlap","projection_consumer_overlap"};

static void saveTileOrder(Planner &p, mlir::ModuleOp plan) {
  mlir::Builder b(&p.context);
  llvm::SmallVector<mlir::Attribute> ordered;
  for (auto &n:p.nodes) {
    mlir::NamedAttrList info;
    info.set("tile",b.getStringAttr(n.name));
    info.set("source_index",b.getI64IntegerAttr(n.kernelTileIndex));
    info.set("groups",b.getDenseI64ArrayAttr({n.parallel,n.pointwiseGroup,n.projectionPageFamily,
        n.projectionSolvePeer,n.projectionConvGroup,n.activationBias,n.activationWindow}));
    info.set("vector_member",b.getBoolAttr(n.projectionVectorMember));
    info.set("opens_window",b.getBoolAttr(n.opensActivationWindow));
    if (n.module) {
      info.set("drain",b.getBoolAttr(n.function->hasAttr("ftlpu.imem_drain_after")));
      llvm::SmallVector<mlir::Attribute> policies;
      n.function.walk([&](fc::tensor::ProjectionTaskOp task) {
        mlir::NamedAttrList flags;
        for (auto key:projectionOverlapFlags) if (auto a=task.getConfig().get(key)) flags.set(key,a);
        policies.push_back(flags.getDictionary(&p.context));
      });
      info.set("projections",b.getArrayAttr(policies));
      llvm::SmallVector<int64_t> solve;
      n.function.walk([&](fc::kernel::VectorAluOp op) {
        solve.push_back(op->hasAttr("solve.projection_overlap"));
      });
      info.set("solve_ports",b.getDenseI64ArrayAttr(solve));
    }
    ordered.push_back(info.getDictionary(&p.context));
  }
  plan->setAttr("ftlpu.plan.tile_order",b.getArrayAttr(ordered));
}

static void restoreTileOrder(Planner &p,std::vector<Tensor> &outputs,mlir::ModuleOp plan) {
  auto order=plan->getAttrOfType<mlir::ArrayAttr>("ftlpu.plan.tile_order");
  const I count=p.nodes.size();
  if (!order || I(order.size())!=count) throw std::runtime_error("incomplete saved tile order");
  std::set<I> seen; V permutation;
  for (auto item:order) {
    auto cfg=llvm::dyn_cast<mlir::DictionaryAttr>(item);
    auto index=cfg ? cfg.getAs<mlir::IntegerAttr>("source_index") : mlir::IntegerAttr{};
    const I id=index ? index.getInt() : -1;
    auto name=cfg ? cfg.getAs<mlir::StringAttr>("tile") : mlir::StringAttr{};
    if (id<0 || id>=count || !seen.insert(id).second || !name || name.getValue()!=p.nodes[id].name)
      throw std::runtime_error("invalid tile identity in saved Plan");
    permutation.push_back(id);
  }
  applyGraphOrder(p,outputs,permutation);
  mlir::Builder b(&p.context);
  for (auto [i,n]:llvm::enumerate(p.nodes)) {
    auto cfg=llvm::cast<mlir::DictionaryAttr>(order[i]);
    auto fail=[&] { throw std::runtime_error("invalid saved overlap constraints at "+n.name); };
    auto flag=[&](llvm::StringRef key) {
      auto value=cfg.getAs<mlir::BoolAttr>(key); if (!value) fail(); return value.getValue();
    };
    auto groups=cfg.getAs<mlir::DenseI64ArrayAttr>("groups");
    if (!groups || groups.size()!=7) fail();
    unsigned field=0;
    for (auto *slot:{&n.parallel,&n.pointwiseGroup,&n.projectionPageFamily,&n.projectionSolvePeer,
                     &n.projectionConvGroup,&n.activationBias,&n.activationWindow}) {
      auto id=groups[field++]; if (id < -1 || id>=count) fail(); *slot=id;
    }
    n.projectionVectorMember=flag("vector_member");
    n.opensActivationWindow=flag("opens_window");
    for (const auto &input:n.inputs) for (auto key:input.refs.producers())
      if (key.first>=I(i)) fail();
    if (!n.module) continue;
    if (flag("drain")) n.function->setAttr("ftlpu.imem_drain_after",b.getUnitAttr());
    else n.function->removeAttr("ftlpu.imem_drain_after");
    auto projections=cfg.getAs<mlir::ArrayAttr>("projections");
    auto solve=cfg.getAs<mlir::DenseI64ArrayAttr>("solve_ports");
    if (!projections || !solve) fail();
    size_t index=0;
    n.function.walk([&](fc::tensor::ProjectionTaskOp task){
      if (index>=projections.size()) fail();
      auto saved=llvm::dyn_cast<mlir::DictionaryAttr>(projections[index++]); if (!saved) fail();
      mlir::NamedAttrList attrs(task.getConfig());
      for (auto key:projectionOverlapFlags) attrs.erase(key);
      for (auto a:saved) {
        if (!llvm::is_contained(projectionOverlapFlags,a.getName().getValue()) || !llvm::isa<mlir::BoolAttr>(a.getValue())) fail();
        attrs.set(a.getName(),a.getValue());
      }
      task->setAttr("config",attrs.getDictionary(&p.context));
    });
    if (index!=projections.size()) fail();
    index=0;
    n.function.walk([&](fc::kernel::VectorAluOp op){
      if (index>=size_t(solve.size())) fail();
      auto active=solve[index++]; if (active!=0 && active!=1) fail();
      if (active) op->setAttr("solve.projection_overlap",b.getBoolAttr(true));
      else op->removeAttr("solve.projection_overlap");
    });
    if (index!=size_t(solve.size())) fail();
  }
}
