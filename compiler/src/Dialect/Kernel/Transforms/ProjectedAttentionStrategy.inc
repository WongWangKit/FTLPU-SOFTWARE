// canUseResidentHeadRotary already proved the closed W8 -> BF16 cast ->
// RMSNorm -> multi-axis RoPE paths. A projected head can also terminate
// here: the caller may have partitioned the query axis while K/V remain
// global. Do not infer a Flash, V or O window from a unary projection.
static bool canPipelineProjectedAttention(mlir::func::FuncOp function, Planner &planner,
                                          const fc::target::GraphWeightPaging &paging,
                                          const mlir::NamedAttrList &policies) {
#if defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS) && defined(FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL) && defined(FTLPU_EXPERIMENTAL_VXM_FP32_IO)
  if(!planner.residentHeadRotary || planner.residentProjectionWidth<=0 ||
     !paging.overlap || !planner.nativeW8SiblingPorts())return false;
  if(function.getOps<fc::kernel::FlashAttentionOp>().empty()) {
    auto rotations=function.getOps<fc::kernel::MultiAxisRopeOp>();
    if(!llvm::hasSingleElement(rotations) ||
       !llvm::hasSingleElement(function.getOps<fc::kernel::RmsNormOp>()) ||
       !llvm::hasSingleElement(function.getOps<fc::kernel::MatmulOp>()) ||
       function.getNumResults()!=1 || planner.target.streams().streams_per_direction!=32)
      return false;
    auto rotary=*rotations.begin();
    auto *ret=function.front().getTerminator();
    if(ret->getNumOperands()!=1 || ret->getOperand(0)!=rotary->getResult(0) ||
       !rotary->getResult(0).hasOneUse() ||
       rotary.getInput().getType().getDimSize(0)!=planner.target.memory().bytes_per_word)
      return false;
  }
  const auto &target=planner.target;
  const auto &hw=target.throughput();
  const auto &mem=target.memory();
  const I word=mem.bytes_per_word;
  const I depth=std::min(mem.sram_depth_rows,mem.words_per_bank);
  if(word<=0 || paging.rows<word || depth<word || hw.vxm_alus!=16 ||
     hw.mxm_result_streams!=4 || mem.banks_per_slice!=2 ||
     hw.mxm_accumulator_blocks<2 || ftlpu::kVxmColumnMaxDelay!=0 ||
     target.icu_memory().common_barrier_encoding_version!=1 ||
     !target.icu_memory().common_barrier_capacity ||
     mem.slices_per_hemisphere*mem.banks_per_slice*depth<8*word)return false;
  for(auto name:{"ftlpu.common_barrier_protocol","ftlpu.common_transport_overlap",
                 "ftlpu.graph_schedule_overlap","ftlpu.projection_consumer_overlap",
                 "ftlpu.projection_vector_overlap"}) {
    auto attr=policies.get(name);
    if(attr && (!llvm::isa<mlir::BoolAttr>(attr) || !llvm::cast<mlir::BoolAttr>(attr).getValue()))
      return false;
  }
  // The projection streams must cover exactly the target's scale grid.
  // In particular, a split quantization grid is a different operation.
  for(auto mm:function.getOps<fc::kernel::MatmulOp>()) {
    auto scales=mm->getAttrOfType<mlir::DenseF32ArrayAttr>("rhs_block_scales");
    if(!scales || mm.getM()!=word || I(mm.getK())<=0 || I(mm.getN())<=0 ||
       mm->hasAttr("ftlpu.rhs_independent_halves"))return false;
    namespace matmul = ftlpu::compiler::matmul;
    const matmul::Shape shape{word,I(mm.getK()),I(mm.getN()),word};
    if(scales.size()!=shape.tile_count())return false;
    // Only external Q/K/V feed the rotary window. A single K panel
    // has no ACC chain, so the window cannot bind split result ports.
    // O consumes internal context words and may use a single page.
    if(!llvm::isa<mlir::BlockArgument>(mm.getLhs()))continue;
    const I stripes=target.attention_output_weight_slices().size();
    if(!stripes || word%stripes || shape.n<mem.hemispheres*hw.mxms_per_hemisphere*word)
      return false;
    const matmul::WeightLayout weights(shape,stripes);
    if(!weights.panel_capacity(paging.rows))return false;
    const matmul::Resources resources{paging.rows,mem.words_per_bank,
        hw.mxm_accumulator_blocks*word,mem.hemispheres,hw.mxms_per_hemisphere};
    matmul::Constraints limits;
    limits.packing=matmul::Packing::Striped;
    limits.weight_streams=hw.mxms_per_hemisphere;
    limits.parallel_columns=limits.allow_bands=limits.can_retain_acc=true;
    limits.staged_input=true;
    limits.max_rows=word;
    // Even the narrowest legal panel must need a retained reduction.
    limits.max_panels=1;
    const auto candidate=matmul::plan(weights,resources,limits);
    if(!candidate.paired || !candidate.keep_acc || !candidate.split_k)return false;
  }
  return true;
#else
  return false;
#endif
}

// Previously serialized Kernels can specify individual features. A new
// semantic graph has just one decision for the entire projected path.
// A replay cannot enable only part of the chain or bypass eligibility.
static void selectGraphColumns(mlir::func::FuncOp function, Planner &planner,
                               const fc::target::GraphWeightPaging &paging,
                               const mlir::NamedAttrList &policies,
                               const SavedGraphChoices &saved,bool directColumns) {
  const auto suppliedPlan=saved.plan;
  const bool legacy=llvm::any_of(function->getAttrs(),[](mlir::NamedAttribute attr) {
    return attr.getName().getValue().starts_with("ftlpu.experimental_vxm_");
  });
  if(!legacy && !directColumns) {
    const bool columns=saved.select("ftlpu.plan.column_qk",
        canPipelineProjectedAttention(function,planner,paging,policies),
        "projected attention Plan requires a compatible graph, target and weight reservation");
    planner.columnQK=planner.splitMxmResults=planner.fuseColumnProducts=columns;
    planner.columnFlash=planner.streamValueProjection=
        columns && !function.getOps<fc::kernel::FlashAttentionOp>().empty();
  } else {
    if(function->hasAttr("ftlpu.experimental_vxm_qk")) {
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
      if(!function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_qk") ||
         !planner.residentHeadRotary || !planner.residentProjectionWidth ||
         planner.target.streams().streams_per_direction!=32 ||
         (!function.getOps<fc::kernel::FlashAttentionOp>().empty() &&
          (!function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_flash") ||
           !function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_qkv_overlap") ||
           function.getNumResults()!=1 ||
           std::distance(function.getOps<fc::kernel::FlashAttentionOp>().begin(),
                         function.getOps<fc::kernel::FlashAttentionOp>().end())!=1)))
        throw std::runtime_error("NVX2 Q/K requires standalone projected rotary heads");
      for(auto op:function.getOps<fc::kernel::MultiAxisRopeOp>())
        if(op.getInput().getType().getDimSize(0)!=planner.target.memory().bytes_per_word)
          throw std::runtime_error("NVX2 Q/K requires complete token words");
      planner.columnQK=true;
#else
      throw std::runtime_error("NVX2 Q/K requires the experimental column target");
#endif
    }
    if(function->hasAttr("ftlpu.experimental_vxm_flash")) {
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
      if(!function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_flash") ||
         !planner.residentHeadRotary || planner.target.streams().streams_per_direction!=32)
        throw std::runtime_error("NVX2 FlashAttention requires resident rotary attention");
      planner.columnFlash=true;
#else
      throw std::runtime_error("NVX2 FlashAttention requires the experimental column target");
#endif
    }
    selectProjectionColumns(function,planner,directColumns);
    if (function->hasAttr("ftlpu.experimental_vxm_qk_products")) {
      if(!planner.columnQK || !planner.splitMxmResults ||
         !function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_qk_products"))
        throw std::runtime_error("column product fusion requires split NVX2 Q/K");
      planner.fuseColumnProducts=true;
      planner.exposeValueProjection=function.getNumResults()==3;
    }
    if(function->hasAttr("ftlpu.experimental_vxm_qkv_overlap")) {
      if((!planner.exposeValueProjection &&
          !(planner.columnFlash && planner.fuseColumnProducts &&
            !function.getOps<fc::kernel::FlashAttentionOp>().empty())) ||
         !function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_qkv_overlap"))
        throw std::runtime_error("QKV overlap requires a projected V result");
      planner.streamValueProjection=true;
    }
  }
  saved.verify("ftlpu.plan.column_qk",planner.columnQK,"NVX2 Q/K plan mismatch");
  saved.verify("ftlpu.plan.column_flash",planner.columnFlash,"NVX2 FlashAttention plan mismatch");
  planner.pairSoftmaxRows=saved.select("ftlpu.plan.paired_softmax_rows",
      planner.residentHeadRotary && planner.residentProjectionWidth>0 && !planner.columnFlash &&
      planner.target.memory().bytes_per_word%2==0,
      "invalid paired softmax rows");
  // A single key-major score word has independent queries in its lanes.
  // Query lanes are independent. Each KV reduction and the max/sum trees
  // between panels must retain their existing FP32 association.
  bool panelColumns=false,paddedKeys=false;
#if defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS) && defined(FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL) && defined(FTLPU_EXPERIMENTAL_VXM_FP32_IO)
  auto attention=function.getOps<fc::kernel::FlashAttentionOp>();
  if(!legacy && !directColumns && !planner.columnFlash && !planner.pairSoftmaxRows &&
     llvm::hasSingleElement(attention) && function.getNumArguments()==3 &&
     function.getNumResults()==1) {
    auto op=*attention.begin();
    const auto q=op.getQuery().getType(),k=op.getKey().getType();
    const auto precision=op->getAttrOfType<mlir::StringAttr>("operand_precision");
    const auto &target=planner.target;
    const auto &m=target.memory();
    const I word=m.bytes_per_word,bank=std::min(m.words_per_bank,m.sram_depth_rows);
    if(precision && precision.getValue()=="bf16_qkp" && !op.getCausal() &&
       !op.getQueryPosition() && op.getScale().convertToFloat()!=1.f &&
       ftlpu::kVxmColumnMaxDelay==0 && word<=ftlpu::kVxmResidentMaxCount && q.getRank()==4 && k.getRank()==4 &&
       q.getElementType().isBF16() && k.getElementType().isBF16() &&
       op.getValue().getType()==k && op->getResult(0).getType()==q &&
       llvm::isa<mlir::BlockArgument>(op.getQuery()) &&
       llvm::isa<mlir::BlockArgument>(op.getKey()) &&
       llvm::isa<mlir::BlockArgument>(op.getValue()) &&
       llvm::hasSingleElement(function.front().without_terminator()) &&
       word>0 && bank>=word && target.throughput().vxm_alus==16 &&
       target.streams().streams_per_direction==32 &&
       target.throughput().mxm_rows==word && target.icu_memory().common_barrier_capacity>0 &&
       target.icu_memory().common_barrier_encoding_version==1 &&
       q.getDimSize(0)==1 && q.getDimSize(1)>0 && q.getDimSize(2)==1 &&
       q.getDimSize(1)<=word*fc::plan::panelQueryWords(target,k.getDimSize(1),q.getDimSize(3),true) &&
       (q.getDimSize(1)==word || fc::target::NativeProjectionTiming::fits(target)) &&
       q.getDimSize(3)>0 && q.getDimSize(3)<=word && k.getDimSize(0)==1 &&
       k.getDimSize(2)==1 && k.getDimSize(3)==q.getDimSize(3) &&
       k.getDimSize(1)>word && k.getDimSize(1)<=m.slices_per_hemisphere*m.banks_per_slice*bank/8)
    {
      panelColumns=true;
      // A separate external K can be packed into complete reduction words
      // by the binding stage. Keep the FIFO form for all resident producers.
      paddedKeys=k.getDimSize(3)<word && op.getKey()!=op.getQuery() &&
                 op.getKey()!=op.getValue();
    }
  }
#endif
  planner.panelSoftmaxColumns=saved.select("ftlpu.plan.panel_softmax_columns",panelColumns,
      "invalid multi-panel softmax columns");
  planner.paddedPanelKeyWords=saved.select("ftlpu.plan.padded_panel_key_words",
      planner.panelSoftmaxColumns && paddedKeys,
      "zero-padded key words require distinct external single-head BF16 panel keys");
  planner.foldPanelReductions=saved.select("ftlpu.plan.fold_panel_reductions",
      planner.panelSoftmaxColumns,"panel reduction requires NVX2 panel softmax");
  planner.panelFifoOverlap=saved.select("ftlpu.plan.panel_fifo_overlap",
      planner.panelSoftmaxColumns && planner.target.streams().streams_per_direction==32,
      "panel FIFO overlap requires a resident NVX2 softmax panel graph");
  planner.panelDirectFifo=saved.select("ftlpu.plan.panel_direct_fifo",
      planner.panelFifoOverlap && planner.paddedPanelKeyWords && planner.foldPanelReductions,
      "panel FIFO forwarding requires the native panel route and reduction plan");
  const auto overlapPolicy=llvm::dyn_cast_if_present<mlir::BoolAttr>(policies.get("ftlpu.graph_schedule_overlap"));
  planner.panelQueryPipeline=saved.select("ftlpu.plan.panel_query_pipeline",
      planner.panelDirectFifo && (!overlapPolicy || overlapPolicy.getValue()) &&
      planner.target.memory().hemispheres==2 &&
      planner.target.throughput().mxms_per_hemisphere==2 &&
      planner.target.throughput().mxm_weight_buffers==2 &&
      fc::target::NativeProjectionTiming::fits(planner.target),
      "panel query pipeline requires the physical FIFO route and paired native MXMs");
  planner.panelBankedColumns=saved.select("ftlpu.plan.panel_banked_columns",
      planner.panelQueryPipeline && planner.target.memory().banks_per_slice==2 &&
      ftlpu::hw::kMemBanksPerSlice==2,
      "panel banked columns require two independent bank queues and the query pipeline");
  planner.panelFifoQueues=saved.select("ftlpu.plan.panel_fifo_queues",
      planner.panelBankedColumns && planner.panelDirectFifo && planner.panelFifoOverlap,
      "independent FIFO queues require banked columns and direct panel forwarding");
  planner.panelOperandRows=saved.select("ftlpu.plan.panel_operand_rows",
      planner.panelFifoQueues,"panel operand geometry requires independent FIFO queues");
  planner.panelPairedFifo=saved.select("ftlpu.plan.panel_paired_fifo",
      planner.panelOperandRows && planner.foldPanelReductions,
      "paired FIFO captures require panel operand geometry and folded reductions");
  // Only a closed, independently replayable Q,K,V image can request an
  // immutable K/V lifetime. It is a physical candidate, not a semantic
  // flag. A supplied Plan retains its original decision.
  bool hold=false;
  if (planner.panelFifoQueues && function.getNumArguments()==3 &&
      (suppliedPlan || function->getParentOfType<mlir::ModuleOp>()->hasAttrOfType<mlir::UnitAttr>(
          "ftlpu.row_probe_residency"))) {
    auto op=*function.getOps<fc::kernel::FlashAttentionOp>().begin();
    hold=op.getQuery()==function.getArgument(0) && op.getKey()==function.getArgument(1) &&
         op.getValue()==function.getArgument(2) &&
         op.getQuery().getType().getDimSize(1)<=planner.target.memory().bytes_per_word;
  }
  planner.panelHoldInputs=saved.select("ftlpu.plan.panel_hold_inputs",hold,
      "immutable panels require a closed, single-word Q,K,V FIFO query");
  planner.panelFeedbackFold=saved.select("ftlpu.plan.panel_feedback_fold",
      planner.panelQueryPipeline && planner.foldPanelReductions,
      "panel feedback requires ordered FP32 panel reductions");
  // Keep the physical list scheduler for shallow banks. Splitting a
  // score wave in SSA keeps a second generation of probability and
  // score words live. If two full waves do not fit, it can also prevent
  // independent probability/score columns from sharing an NVX2 issue.
  // A supplied plan records its topology and still goes through physical
  // allocation and port checks, regardless of this creation preference.
  const auto &limits=planner.target.throughput();
  const auto &memSpec=planner.target.memory();
  const auto activeWidth=limits.mxms_per_hemisphere*memSpec.hemispheres;
  const bool twoWaves=activeWidth>0 && memSpec.bytes_per_word>0 &&
      std::min(memSpec.sram_depth_rows,memSpec.words_per_bank)/
          memSpec.bytes_per_word>=2*activeWidth;
  planner.groupedHeadPipeline=saved.select("ftlpu.plan.grouped_head_pipeline",
      planner.columnFlash && planner.columnQK && planner.streamValueProjection &&
      planner.splitMxmResults && planner.fuseColumnProducts &&
      (suppliedPlan || twoWaves),
      "invalid grouped attention pipeline");
  // K-major output stripes require private MXM accumulators, not a
  // second in-SRAM score wave. Keep the two capacity tests independent.
  planner.groupedOutputPipeline=saved.select("ftlpu.plan.grouped_output_pipeline",
      !planner.groupedHeadPipeline && planner.columnFlash && planner.columnQK &&
      planner.streamValueProjection && planner.splitMxmResults &&
      planner.fuseColumnProducts && limits.mxm_accumulator_blocks>1 &&
      limits.mxm_rows==memSpec.bytes_per_word && activeWidth>1,
      "invalid grouped output pipeline");
  planner.scoreLookahead=saved.select("ftlpu.plan.score_lookahead",
      planner.groupedOutputPipeline && activeWidth>1 &&
      std::min(memSpec.sram_depth_rows,memSpec.words_per_bank)>=activeWidth*memSpec.bytes_per_word,
      "invalid score lookahead pipeline");
}
