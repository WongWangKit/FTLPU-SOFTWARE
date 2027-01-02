// Public gated projections carry numerical semantics only. A direct sigmoid
// cannot fall back to the split exponential/Newton implementation. Reject
// unsupported graphs before either creating or replaying a physical plan.
static bool directColumnCandidate(mlir::func::FuncOp fn, Planner &p,
                                  bool gated, bool paging,
                                  mlir::NamedAttrList &policies) {
  fc::kernel::VectorAluOp gate;
  for (auto &op : fn.front()) {
    if (!op.hasAttr("ftlpu.silu_algorithm")) continue;
    auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(op);
    auto algorithm=op.getAttrOfType<mlir::StringAttr>("ftlpu.silu_algorithm");
    if (gate || !alu || alu.getKind()!="silu" || !algorithm ||
        algorithm.getValue()!="direct_sigmoid")
      throw std::runtime_error("invalid or unsupported SiLU algorithm");
    gate=alu;
  }
  if (!gate) return false;
  for (auto attr : fn->getAttrs())
    if (attr.getName().getValue().starts_with("ftlpu.experimental_vxm_"))
      throw std::runtime_error("direct sigmoid semantics conflict with explicit VXM switches");

  // The packed branch has to be [up, gate] in the original N dimension.
  // Equal shapes and equal scale counts do not prove that ordering.
  auto part=[](mlir::Value value, I index) -> mlir::Operation * {
    auto view=value.getDefiningOp<fc::kernel::ReshapeOp>();
    if (!view) return nullptr;
    auto row=view->getOperand(0).getDefiningOp<fc::kernel::SliceRowsOp>();
    if (!row || row.getOffset()!=index) return nullptr;
    return row->getOperand(0).getDefiningOp();
  };
  I rows=0;
  auto verify=[&]() {
    if (!gated || gate.getRhs()!=gate.getLhs() ||
        !gate.getResult().hasOneUse() || fn.getNumResults()!=1) return false;
    auto product=llvm::dyn_cast<fc::kernel::VectorAluOp>(*gate.getResult().getUsers().begin());
    if (!product || product.getKind()!="multiply" || product.getLhs()!=gate.getResult() ||
        !product->hasAttrOfType<mlir::UnitAttr>("ftlpu.vector_require_fp32") ||
        !product.getResult().hasOneUse()) return false;
    auto down=llvm::dyn_cast<fc::kernel::MatmulOp>(*product.getResult().getUsers().begin());
    auto *flat=part(gate.getLhs(),1);
    if (!down || down.getLhs()!=product.getResult() || !flat ||
        !llvm::isa<fc::kernel::ReshapeOp>(flat) || flat!=part(product.getRhs(),0)) return false;
    auto perm=flat->getOperand(0).getDefiningOp<fc::kernel::TransposeOp>();
    if (!perm) return false;
    auto order=perm.getPermutation();
    if (order.size()!=3 || order[0]!=1 || order[1]!=0 || order[2]!=2) return false;
    auto split=perm->getOperand(0).getDefiningOp<fc::kernel::ReshapeOp>();
    if (!split) return false;
    auto dims=split.getResult().getType().getShape();
    auto cast=split->getOperand(0).getDefiningOp<fc::kernel::VectorAluOp>();
    if (!cast || cast.getKind()!="cast" || cast.getLhs()!=cast.getRhs() ||
        dims.size()!=3 || dims[1]!=2 ||
        dims[0]!=down.getM() || dims[2]!=down.getK()) return false;
    auto packed=cast.getLhs().getDefiningOp<fc::kernel::MatmulOp>();
    if (!packed || !packed->hasAttrOfType<mlir::UnitAttr>("ftlpu.rhs_independent_halves") ||
        !feedsPackedActivation(packed) || packed.getM()!=down.getM())
      return false;
    rows=packed.getM();
    if (rows!=p.target.throughput().mxm_rows &&
        !fc::target::NativeProjectionTiming::supportsLongSweep(p.target,rows)) return false;
    for (auto alu:fn.getOps<fc::kernel::VectorAluOp>())
      if (alu.getKind()=="silu" && alu!=gate) return false;
    for (auto mm:fn.getOps<fc::kernel::MatmulOp>())
      if (mm!=packed && mm!=down) return false;
    return true;
  };
  if (!verify())
    throw std::runtime_error("direct sigmoid needs a packed independent W8 [up, gate] projection, BF16 gate and FP32 product");
#if defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS) && defined(FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL) && defined(FTLPU_EXPERIMENTAL_VXM_FP32_IO) && defined(FTLPU_EXPERIMENTAL_PAGE_HOLD)
  auto overlap=policies.get("ftlpu.projection_consumer_overlap");
  if (overlap && (!llvm::isa<mlir::BoolAttr>(overlap) || !llvm::cast<mlir::BoolAttr>(overlap).getValue()))
    throw std::runtime_error("direct sigmoid requires projection consumer overlap");
  if (!paging || !p.nativeW8SiblingPorts() || p.target.throughput().vxm_alus!=16)
    throw std::runtime_error("direct sigmoid requires paged W8 with paired native projection ports");
  if (rows!=p.target.throughput().mxm_rows) p.directColumnRows=rows;
  policies.set("ftlpu.projection_consumer_overlap",mlir::BoolAttr::get(fn.getContext(),true));
  return true;
#else
  throw std::runtime_error("direct sigmoid requires a column target with special units, FP32 I/O and page hold");
#endif
}

// Read old explicit choices only for compatibility with saved Kernels.
// New decisions and replay go through the same target and port checks.
static void selectProjectionColumns(mlir::func::FuncOp function, Planner &planner, bool direct) {
  auto enabled=[&](llvm::StringRef key) {
    if (direct) return true;
    auto attr=function->getAttr(key);
    if (attr && !llvm::isa<mlir::UnitAttr>(attr))
      throw std::runtime_error("expected unit attribute for "+key.str());
    return bool(attr);
  };
  const bool columns=enabled("ftlpu.experimental_vxm_columns");
  const bool independent=enabled("ftlpu.experimental_vxm_independent_scales");
  const bool simple=enabled("ftlpu.experimental_vxm_simple_swiglu");
  const bool gateReturn=enabled("ftlpu.experimental_vxm_gate_return");
  const bool local=enabled("ftlpu.experimental_vxm_local_inputs");
  const bool pipelined=enabled("ftlpu.experimental_vxm_ii1");
  const bool aligned=enabled("ftlpu.experimental_vxm_aligned_weights");
  const bool split=enabled("ftlpu.experimental_vxm_split_results");
  const bool overlap=enabled("ftlpu.experimental_vxm_pair_overlap");
  const bool pair=enabled("ftlpu.experimental_vxm_pair_w1");
  const bool pipeline=enabled("ftlpu.experimental_vxm_pipeline");
  const auto &target=planner.target;
  const auto &h=target.throughput();
  if (gateReturn && !simple)
    throw std::runtime_error("Gate return requires direct sigmoid and a unit attribute");
  if (simple && (!pipelined || columnGateFrames!=2))
    throw std::runtime_error("direct sigmoid requires single-hop II=1 columns and a unit attribute");
  if (independent && !aligned)
    throw std::runtime_error("independent scales require aligned W8 streams");
  if (local && (!aligned || !pipelined))
    throw std::runtime_error("local column reads require aligned pipelined inputs");
  if (pipelined && !columns)
    throw std::runtime_error("pipelined columns require NVX3");
  if (aligned && (!split || h.mxm_weight_buffers!=2))
    throw std::runtime_error("aligned W8 streams require split returns and two parameter banks");
  if (split && ((!pair && !planner.columnQK) || h.mxms_per_hemisphere!=2 ||
                target.memory().banks_per_slice!=2 || h.mxm_result_streams!=4))
    throw std::runtime_error("independent MXM returns require paired W1 or NVX3 Q/K, two banks and four-byte result ports");
  if (overlap && !pair)
    throw std::runtime_error("column input overlap requires paired W1 and unit attribute");
  if (pair && !pipeline)
    throw std::runtime_error("paired W1 requires an explicit VXM pipeline and unit attribute");
  if (pipeline && !columns)
    throw std::runtime_error("VXM pipeline requires an explicit column target and unit attribute");
  if (planner.columnQK) planner.splitMxmResults=split;
  if (!columns) return;
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
  if (target.streams().streams_per_direction!=32 || target.memory().hemispheres!=2 ||
      h.tile_rows!=ftlpu::hw::kTileRows)
    throw std::runtime_error("incompatible VXM column target");
  planner.columnStreams=true;
  planner.independentHalfScales=independent;
  planner.simpleSwiGlu=simple;
  planner.gateReturn=gateReturn;
  planner.localColumnInputs=local;
  planner.pipelinedColumns=pipelined;
  planner.alignPackedWeights=aligned;
  planner.splitMxmResults=split;
  planner.columnInputOverlap=overlap;
  planner.columnPairW1=pair;
  planner.columnPipeline=pipeline;
#else
  throw std::runtime_error("experimental VXM column target not enabled");
#endif
}
