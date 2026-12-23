#include "GraphPatternMatcher.inc"

struct SavedGraphChoices {
  mlir::ModuleOp plan;

  bool requested(llvm::StringRef name) const {
    return !plan || plan->hasAttr(name);
  }
  bool select(llvm::StringRef name,bool eligible,const char *error) const {
    if(!plan)return eligible;
    auto attr=plan->getAttr(name);
    if(!attr)return false;
    if(!eligible || !llvm::isa<mlir::UnitAttr>(attr))throw std::runtime_error(error);
    return true;
  }
  void verify(llvm::StringRef name,bool expected,const char *error) const {
    if(select(name,expected,error)!=expected)throw std::runtime_error(error);
  }
};

// Resolve the image-wide policies from Kernel operations and target
// before decomposing any individual region. Replay checks the same graph.
struct GraphFeatures {
  I attentionCount, ffnCount, deltaCount, pageRows;
  mlir::BoolAttr streamVxm, boundaryRne, wideConv;
};
static GraphFeatures selectGraphFeatures(Planner &planner, mlir::ModuleOp module,
    mlir::ModuleOp suppliedPlan, fc::kernel::DecoderGraph &graph,
    const GraphPolicy &policy, PlacementFeedback &feedback) {
  auto &context=planner.context;
  auto function=*module.getOps<mlir::func::FuncOp>().begin();
  const auto *target=&planner.target;
  for (auto win : function.getOps<fc::kernel::CausalVideoWindowsOp>())
    if (win->hasAttr("ftlpu.gather_windows"))
      planner.gatherFrameBudget += win.getFrames().getType().getShape()[0];
  planner.argumentCount = function.getNumArguments();
  planner.allowPageFirst = policy.allowPageFirst;
  planner.pageSumPlacement = policy.pageSumPlacement;
  planner.retainNativeRhs = policy.retainNativeRhs;
  planner.scaledMatvecHeadLimit = policy.scaledMatvecHeadLimit;
  I attentionCount=graph.attentions.size(), ffnCount=graph.ffns.size(), deltaCount=graph.delta_nets.size();
  if (suppliedPlan) {
    auto traits=suppliedPlan->getAttrOfType<mlir::DictionaryAttr>("ftlpu.plan.decoder_traits");
    if (!traits || !traits.getAs<mlir::BoolAttr>("retain_across_ffn") ||
        (attentionCount=planCount(traits,"attention_groups"))<0 || (ffnCount=planCount(traits,"ffn_groups"))<0 ||
        (deltaCount=planCount(traits,"recurrent_groups"))<0)
      throw std::runtime_error("incomplete Plan: missing decoder region traits");
    planner.persistentState=deltaCount!=0;
    planner.hasAttention=attentionCount!=0;
    planner.retainedAcrossFfn=traits.getAs<mlir::BoolAttr>("retain_across_ffn").getValue();
  } else {
    planner.persistentState = !graph.delta_nets.empty();
    planner.hasAttention = !graph.attentions.empty();
    for (auto &ffn : graph.ffns)
      for (auto *user : ffn.output.getResult().getUsers()) {
        if (auto pointwise=llvm::dyn_cast<fc::kernel::VectorAluOp>(user))
          planner.retainedAcrossFfn |= !pointwise.getUseImmediate() && !pointwise.getReduce();
        planner.retainedAcrossFfn |= llvm::isa<fc::kernel::ElementwiseOp>(user);
      }
  }
  // A head normalization that views the Conv result can consume distributed16
  // directly. Other Conv graphs keep their established planar result layout.
  const auto fromConvolution = [&](const auto &self, mlir::Value value) -> bool {
    auto *producer = value.getDefiningOp();
    if (!producer) return false;
    if (auto conv=llvm::dyn_cast<fc::kernel::DepthwiseConv1DOp>(producer))
      return conv.getInput().getType().getDimSize(0)%32==0;
    if (!llvm::isa<fc::kernel::IndexedViewOp>(producer)) return false;
    return llvm::any_of(producer->getOperands(), [&](mlir::Value operand) {
      return self(self, operand);
    });
  };
  for (auto &op : function.front()) {
    if (auto norm = llvm::dyn_cast<fc::kernel::L2NormOp>(op))
      planner.distributedConvOutput |= fromConvolution(fromConvolution, norm.getInput());
    if (auto norm = llvm::dyn_cast<fc::kernel::RmsNormOp>(op))
      planner.distributedConvOutput |= fromConvolution(fromConvolution,
                                                        norm.getInput());
  }
  // A planar Conv and its projecting producer must agree on the unit
  // assigned to each hemisphere when head_scale consumes V natively.
  for (auto scale : function.getOps<fc::kernel::VectorAluOp>()) {
    if (scale.getKind() != "head_scale") continue;
    const I headWidth = scale.getResult().getType().getDimSize(1);
    if (headWidth <= 0 || headWidth % 32) continue;
    mlir::Value value = scale.getLhs();
    while (auto view = value.getDefiningOp<fc::kernel::IndexedViewOp>()) {
      if (view.getInputs().size() != 1) break;
      value = view.getInputs().front();
    }
    if (auto conv = value.getDefiningOp<fc::kernel::DepthwiseConv1DOp>())
      planner.convHeadWidths.emplace(conv.getInput().getType().getDimSize(1),headWidth);
  }
  // Decode head geometry comes from the semantic reduction and Conv graph,
  // not from checkpoint names or test-side physical permutations.
  for(auto &op:function.front()) {
    if(auto norm=llvm::dyn_cast<fc::kernel::L2NormOp>(op)) {
      const auto ty=norm.getInput().getType();
      if(ty.getRank()==2 && ty.getDimSize(0)>1 && ty.getDimSize(0)<32)
        planner.decodeHeadWidth=ty.getDimSize(1);
    }
    if(auto conv=llvm::dyn_cast<fc::kernel::DepthwiseConv1DOp>(op)) {
      const auto ty=conv.getInput().getType();
      if(ty.getDimSize(0)<=4) planner.decodeConvWidth=ty.getDimSize(1);
    }
  }
  const GraphPatternMatcher patterns{planner,planner.target};
  mlir::NamedAttrList policies;
  if(auto attr=module->getAttr("ftlpu.graph_schedule_overlap"))
    policies.set("ftlpu.graph_schedule_overlap",attr);
  auto streamVxm = module->getAttrOfType<mlir::BoolAttr>("ftlpu.vxm_output_each");
  auto boundaryRne=module->getAttrOfType<mlir::BoolAttr>("ftlpu.vxm_rne_boundaries");
  // VXM policy is currently image-wide. Infer it only when every compute
  // op belongs to the supported family. Keep explicit policies authoritative.
  if (!streamVxm && !boundaryRne && ftlpu::hw::config::kSxmUseFifo &&
      patterns.canUseResidentHc(function)) {
    streamVxm=boundaryRne=mlir::BoolAttr::get(&context,true);
  }
  const auto widePolicy=module->getAttrOfType<mlir::BoolAttr>("ftlpu.sxm_wide");
  const auto spillRne=module->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_bf16_rne_spill");
  const auto fp32Ingress=module->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_fp32_ingress");
  const bool allowNativeVxm=ftlpu::hw::config::kSxmUseFifo && (!widePolicy || widePolicy.getValue()) &&
      (!spillRne || !spillRne.getValue()) && (!fp32Ingress || fp32Ingress.getValue()) &&
      ((!streamVxm && !boundaryRne) || (streamVxm && streamVxm.getValue() &&
       boundaryRne && boundaryRne.getValue()));
  planner.residentHeadRotary=allowNativeVxm && patterns.canUseResidentHeadRotary(function,planner.residentProjectionWidth);
  const bool gatedProjection=allowNativeVxm && patterns.matchesGatedProjection(function);
  const bool allowNativeVideo=allowNativeVxm && !module->hasAttr("ftlpu.norm_distributed16") &&
      !module->hasAttr("ftlpu.vector_bf16_spill") && !function->hasAttr("ftlpu.vector_bf16_spill");
  planner.shortVideoIngress=allowNativeVideo && patterns.canPackShortVideo(function);
  planner.videoEgress=allowNativeVideo && patterns.canUnpackNormalizedVideo(function);
  const SavedGraphChoices saved{suppliedPlan};
  const bool striped=allowNativeVideo && saved.requested("ftlpu.plan.striped_biased_attention") &&
      patterns.matchesBiasedAttention(function,true);
  planner.stripedBiasedAttention=saved.select("ftlpu.plan.striped_biased_attention",
      striped && (!suppliedPlan || !suppliedPlan->hasAttr("ftlpu.plan.short_biased_attention")),
      "invalid striped biased attention plan");
  planner.shareStripeGains=saved.select("ftlpu.plan.shared_stripe_gains",
      planner.stripedBiasedAttention ||
      (planner.residentHeadRotary && planner.residentProjectionWidth>0),
      "invalid shared stripe gains");
  if(function->hasAttr("ftlpu.experimental_vxm_qk")) {
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
    if(!function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_qk") ||
       !planner.residentHeadRotary || !planner.residentProjectionWidth ||
       planner.target.streams().streams_per_direction!=32 ||
       !function.getOps<fc::kernel::FlashAttentionOp>().empty())
      throw std::runtime_error("NVX2 Q/K requires standalone projected rotary heads");
    for(auto op:function.getOps<fc::kernel::MultiAxisRopeOp>())
      if(op.getInput().getType().getDimSize(0)!=planner.target.memory().bytes_per_word)
        throw std::runtime_error("NVX2 Q/K requires complete token words");
    planner.columnQK=true;
#else
    throw std::runtime_error("NVX2 Q/K requires the experimental column target");
#endif
  }
  saved.verify("ftlpu.plan.column_qk",planner.columnQK,"NVX2 Q/K plan mismatch");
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
  saved.verify("ftlpu.plan.column_flash",planner.columnFlash,"NVX2 FlashAttention plan mismatch");
  planner.pairSoftmaxRows=saved.select("ftlpu.plan.paired_softmax_rows",
      planner.residentHeadRotary && planner.residentProjectionWidth>0 && !planner.columnFlash &&
      planner.target.memory().bytes_per_word%2==0,
      "invalid paired softmax rows");
  planner.tileWideBias=saved.select("ftlpu.plan.tiled_projection_bias",
      planner.stripedBiasedAttention,"invalid tiled projection bias");
  planner.shortBiasedAttention=planner.stripedBiasedAttention ||
      saved.select("ftlpu.plan.short_biased_attention",allowNativeVideo &&
          saved.requested("ftlpu.plan.short_biased_attention") && patterns.matchesBiasedAttention(function),
          "invalid short biased attention plan");
  const bool nativePieces=gatedProjection || planner.shortVideoIngress ||
      planner.videoEgress || planner.shortBiasedAttention;
  if(planner.residentHeadRotary || nativePieces) {
    streamVxm=boundaryRne=mlir::BoolAttr::get(&context,true);
    if(nativePieces)policies.set("ftlpu.native_output_pieces",streamVxm);
    policies.set("ftlpu.sxm_wide",streamVxm);
    policies.set("ftlpu.vector_fp32_ingress",streamVxm);
    policies.set("ftlpu.vector_bf16_rne_spill",mlir::BoolAttr::get(&context,false));
    if(target->icu_memory().common_barrier_encoding_version==1 &&
       target->icu_memory().common_barrier_capacity>0)
      policies.set("ftlpu.common_barrier_protocol",streamVxm);
  }
  if (boundaryRne && boundaryRne.getValue()) {
    if (!streamVxm || !streamVxm.getValue())
      throw std::runtime_error("resident RNE boundaries require VXM output_each");
    policies.set("ftlpu.vxm_rne_boundaries",boundaryRne);
  }
  if (streamVxm && streamVxm.getValue())
    policies.set("ftlpu.vxm_output_each",streamVxm);
  // Explicit Kernel policies take precedence over inferred defaults.
  for(auto name : {
      "ftlpu.weight_page_ping_pong", "ftlpu.common_transport_overlap",
      "ftlpu.vector_fp32_ingress", "ftlpu.mxm_execution_policy",
      "ftlpu.projection_rope_overlap", "ftlpu.rope_tile_overlap",
      "ftlpu.vector_bf16_spill", "ftlpu.vector_bf16_rne_spill",
      "ftlpu.gdn_decode_retrieval_mxm", "ftlpu.gdn_prefill_strategy",
      "ftlpu.common_barrier_protocol", "ftlpu.icu_compression",
      "ftlpu.ffn_schedule", "ftlpu.sxm_wide",
      "ftlpu.norm_distributed16", "ftlpu.depthwise_conv_distributed_output",
      "ftlpu.l2_head_partition", "ftlpu.vector_log_softplus",
      "ftlpu.vector_bf16_token_halves", "ftlpu.weight_paging_policy",
      "ftlpu.weight_page_rows", "ftlpu.projection_solve_overlap",
      "ftlpu.projection_conv_overlap", "ftlpu.elide_overwritten_packed_copies",
      "ftlpu.native_output_pieces", "ftlpu.resident_projection_chain",
      "ftlpu.passive_sr_multicast", "ftlpu.projection_vector_overlap",
      "ftlpu.projection_page_statistics", "ftlpu.projection_consumer_overlap",
      "ftlpu.external_output_indices"})
    if(auto attr=module->getAttr(name))policies.set(name,attr);
  if(!policy.allowConvOverlap)policies.set("ftlpu.projection_conv_overlap",mlir::BoolAttr::get(&context,false));
  if(!policy.allowVectorOverlap)policies.set("ftlpu.projection_vector_overlap",mlir::BoolAttr::get(&context,false));
  if(!policy.allowVectorOverlap)policies.set("ftlpu.projection_consumer_overlap",mlir::BoolAttr::get(&context,false));
  if(policy.weightPageRowLimit>0)
    policies.set("ftlpu.weight_page_rows",mlir::IntegerAttr::get(mlir::IntegerType::get(&context,64),policy.weightPageRowLimit));
  auto weightPolicy=fc::target::GraphWeightPaging::resolve(*target,policies.getDictionary(&context));
  planner.mxmBufferOverlap=weightPolicy.overlap && target->throughput().mxm_weight_buffers>=2;
  bool hasWeightDemand=false;
  function.walk([&](fc::kernel::BlockFp8ProjectionOp) { hasWeightDemand = true; });
  function.walk([&](fc::kernel::MatmulOp op) {
    const auto weightType = op.getRhs().getType().getElementType();
    hasWeightDemand |= weightType.isInteger(8) || llvm::isa<mlir::Float8E4M3FNType>(weightType);
  });
  // Resolve the effective reservation before native scratch/layout planning.
  // An automatic policy must not move scratch or change allocation choices
  // in a recurrence/normalization-only graph that has no weight page demand.
  weightPolicy.overlap &= hasWeightDemand;
  feedback.effectiveWeightPageRows=weightPolicy.overlap?weightPolicy.rows:0;
  planner.policies = weightPolicy.attributes(&context,policies.getDictionary(&context));
  const auto wideConv=planner.policies.getAs<mlir::BoolAttr>("ftlpu.sxm_wide");
  const auto legacyConv=planner.policies.getAs<mlir::BoolAttr>("ftlpu.depthwise_conv_distributed_output");
  if(legacyConv)planner.distributedConvOutput=legacyConv.getValue();
  else if(wideConv && wideConv.getValue())planner.distributedConvOutput=false;
  if (auto strategy = module->getAttrOfType<mlir::StringAttr>("ftlpu.ffn_schedule"))
    planner.ffnStrategy = strategy.getValue() == "fused" ? fc::FfnScheduleStrategy::Fused : fc::FfnScheduleStrategy::Tail;
  return {attentionCount,ffnCount,deltaCount,weightPolicy.rows,streamVxm,boundaryRne,wideConv};
}

// Absent attributes retain the original schedule for older Plans.
static void selectGraphLayout(Planner &planner,mlir::ModuleOp plan,
                              const GraphPolicy &policy) {
  const SavedGraphChoices saved{plan};
  planner.allowIndependentTails=saved.select("ftlpu.plan.independent_activation_sides",
      policy.tryIndependentTails,"invalid split activation selection");
  planner.pairRemainderRows=saved.select("ftlpu.plan.paired_remainder_rows",
      planner.allowIndependentTails,"invalid paired row selection");
  planner.alternateSumPages=saved.select("ftlpu.plan.alternate_sum_pages",
      planner.pairRemainderRows,"invalid alternate sum page selection");
  planner.useFifoPanels=saved.select("ftlpu.plan.fifo_panels",true,"invalid FIFO panel selection");
  planner.quarterFifoPanels=saved.select("ftlpu.plan.fifo_quarters",
      planner.useFifoPanels,"invalid FIFO panel partition");
}
