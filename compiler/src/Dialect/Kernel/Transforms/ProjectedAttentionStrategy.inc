// canUseResidentHeadRotary already proved the closed W8 -> BF16 cast ->
// RMSNorm -> multi-axis RoPE paths, common activation, unmasked BF16 QKP,
// and the FP32 output projection. Keep target eligibility independent of
// model names, logical operation labels and the order of function arguments.
static bool canPipelineProjectedAttention(mlir::func::FuncOp function, Planner &planner,
                                          const fc::target::GraphWeightPaging &paging,
                                          const mlir::NamedAttrList &policies) {
#if defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS) && defined(FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL) && defined(FTLPU_EXPERIMENTAL_VXM_FP32_IO)
  if(!planner.residentHeadRotary || planner.residentProjectionWidth<=0 ||
     function.getOps<fc::kernel::FlashAttentionOp>().empty() ||
     !paging.overlap || !planner.nativeW8SiblingPorts())return false;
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
    planner.columnQK=planner.columnFlash=columns;
    planner.splitMxmResults=planner.fuseColumnProducts=planner.streamValueProjection=columns;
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
