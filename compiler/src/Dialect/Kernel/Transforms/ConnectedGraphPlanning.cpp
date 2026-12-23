#include "ConnectedGraphPlanner.hpp"

namespace ftlpu::connected {
using fc::plan::NormalizationHandoff;
using fc::plan::KernelPlanIds;
using fc::plan::chooseNormalizationHandoff;
using fc::plan::emitNormalizationPlan;
using fc::plan::readNormalizationPlan;
Tensor reorderChannelAxis(const Tensor &value, const V &order, bool firstAxis) {
  V indices;
  indices.reserve(value.size());
  for (I r=0;r<value.shape[0];++r)
    for (I c=0;c<value.shape[1];++c)
      indices.push_back(firstAxis ? order[r]*value.shape[1]+c : r*value.shape[1]+order[c]);
  return view(value,indices,value.shape);
}

#include "GraphFeatureSelection.inc"

mlir::OwningOpRef<mlir::ModuleOp> lowerConnectedGraph(
    const GraphStage &stage, const GraphPolicy &policy,
    const PlacementChoices &placement, PlacementFeedback &feedback) {
  auto [module,directory,planOnlyOutput,suppliedPlan,tensorOnly,boundTensor,prepared]=stage;
  auto &context = *module.getContext();
  auto function = graphEntry(module);
  auto target = fc::target::LPUTargetModel::from_operation(function);
  if (mlir::failed(target)) throw std::runtime_error("invalid target");
  fc::kernel::DecoderGraph graph;
  if (!suppliedPlan) graph=fc::kernel::match_decoder_graph(function);
  // Pattern recognition is shared with KernelToTensor. The stateful mixer
  // keeps its own pattern, while FFN is one native dense subgraph.
  auto owner=std::make_unique<Planner>(context,*target);
  auto &planner=*owner;
  auto [attentionCount,ffnCount,deltaCount,pageRows,streamVxm,boundaryRne,wideConv]=
      selectGraphFeatures(planner,module,suppliedPlan,graph,policy,feedback);
  llvm::DenseMap<mlir::Value, Tensor> values;
  auto describe = [&](mlir::Value value) {
    auto ty = llvm::cast<mlir::RankedTensorType>(value.getType()); Tensor t;
    t.shape.assign(ty.getShape().begin(), ty.getShape().end());
    t.dtype = ty.getElementType().isBF16() ? "bf16" : ty.getElementType().isF32() ? "f32"
        : llvm::isa<mlir::Float8E4M3FNType>(ty.getElementType()) ? "f8E4M3FN"
        : llvm::isa<mlir::Float8E8M0FNUType>(ty.getElementType()) ? "f8E8M0FNU" : "i8";
    return t;
  };
  auto files = function->getAttrOfType<mlir::ArrayAttr>("ftlpu.logical_inputs");
  const bool symbolicParameters=!suppliedPlan && fc::plan::canPlanUnboundProjection(function);
  if (!symbolicParameters && (!files || files.size()!=function.getNumArguments()))
    throw std::runtime_error("binding external tensors requires one logical input file per Kernel argument");
  for (auto [i,arg] : llvm::enumerate(function.getArguments())) {
    auto t = describe(arg); t.constant = i;
    if (!symbolicParameters) {
      auto payload=read(llvm::cast<mlir::StringAttr>(files[i]).getValue().str());
      t.data.assign(payload.begin(),payload.end());
      if (I(t.data.size())!=t.size()*t.bytes()) throw std::runtime_error("logical input byte count mismatch");
    }
    if (function.getArgAttr(i,"ftlpu.attention_cache_prefix")) {
      const I tile = target->throughput().mxm_rows;
      if (tile != 32 || t.dtype != "bf16" || t.shape.size() != 3 ||
          t.shape[0] % 2 || t.shape[1] != tile || t.shape[2] % tile ||
          2*t.shape[2] > target->memory().sram_depth_rows)
        throw std::runtime_error("invalid packed attention cache input geometry");
      // The prior program exported contiguous [2 requests, tile tokens, D]
      // pieces. Upload their physical images directly into mirrored MEM.
      const V shape=t.shape;
      t.shape={shape[0]*tile,shape[2]};
      std::vector<Tensor> pairs;
      for (I row=0; row<t.shape[0]; row+=2*tile) {
        pairs.push_back(planner.join(sliceRows(t,row,2*tile),
            "cache_prefix.arg"+std::to_string(i)+".pair"+std::to_string(row/(2*tile)),true));
        planner.nodes.back().attentionCacheIngress=true;
      }
      t=concat(pairs);
      t.shape=shape;
    }
    values[arg] = std::move(t);
  }
  const bool independent=function->hasAttr("ftlpu.experimental_vxm_independent_scales");
  if(independent && (!function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_independent_scales") ||
                     !function->hasAttr("ftlpu.experimental_vxm_aligned_weights")))
    throw std::runtime_error("independent scales require aligned W8 streams");
  if (function->hasAttr("ftlpu.experimental_vxm_local_inputs") &&
      (!function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_local_inputs") ||
       !function->hasAttr("ftlpu.experimental_vxm_aligned_weights") ||
       !function->hasAttr("ftlpu.experimental_vxm_ii1")))
    throw std::runtime_error("local column reads require aligned pipelined inputs");
  if (function->hasAttr("ftlpu.experimental_vxm_ii1") &&
      (!function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_ii1") ||
       !function->hasAttr("ftlpu.experimental_vxm_columns")))
    throw std::runtime_error("pipelined columns require NVX2");
  if (function->hasAttr("ftlpu.experimental_vxm_aligned_weights") &&
      (!function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_aligned_weights") ||
       !function->hasAttr("ftlpu.experimental_vxm_split_results") ||
       target->throughput().mxm_weight_buffers!=2))
    throw std::runtime_error("aligned W8 streams require split returns and two parameter banks");
  if (function->hasAttr("ftlpu.experimental_vxm_split_results") &&
      (!function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_split_results") ||
       (!function->hasAttr("ftlpu.experimental_vxm_pair_w1") && !planner.columnQK) ||
       target->throughput().mxms_per_hemisphere!=2 || target->memory().banks_per_slice!=2 ||
       target->throughput().mxm_result_streams!=4))
    throw std::runtime_error("independent MXM returns require paired W1 or NVX2 Q/K, two banks and four-byte result ports");
  if(planner.columnQK)
    planner.splitMxmResults=function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_split_results");
  if (function->hasAttr("ftlpu.experimental_vxm_qk_products")) {
    if(!planner.columnQK || !planner.splitMxmResults ||
       !function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_qk_products"))
      throw std::runtime_error("column product fusion requires split NVX2 Q/K");
    planner.fuseColumnProducts=true;
    planner.exposeValueProjection=function.getNumResults()==3;
  }
  if(function->hasAttr("ftlpu.experimental_vxm_qkv_overlap")) {
    if(!planner.exposeValueProjection ||
       !function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_qkv_overlap"))
      throw std::runtime_error("QKV overlap requires a projected V result");
    planner.streamValueProjection=true;
  }
  if (function->hasAttr("ftlpu.experimental_vxm_pair_overlap") &&
      (!function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_pair_overlap") ||
       !function->hasAttr("ftlpu.experimental_vxm_pair_w1")))
    throw std::runtime_error("column input overlap requires paired W1 and unit attribute");
  if (function->hasAttr("ftlpu.experimental_vxm_pair_w1") &&
      (!function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_pair_w1") ||
       !function->hasAttr("ftlpu.experimental_vxm_pipeline")))
    throw std::runtime_error("paired W1 requires an explicit VXM pipeline and unit attribute");
  if (function->hasAttr("ftlpu.experimental_vxm_pipeline") &&
      (!function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_pipeline") ||
       !function->hasAttr("ftlpu.experimental_vxm_columns")))
    throw std::runtime_error("VXM pipeline requires an explicit column target and unit attribute");
  if (function->hasAttr("ftlpu.experimental_vxm_columns")) {
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
    if (!function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_columns") ||
        target->streams().streams_per_direction!=32 || target->memory().hemispheres!=2 ||
        target->throughput().tile_rows!=ftlpu::hw::kTileRows)
      throw std::runtime_error("incompatible VXM column target");
    planner.columnStreams=true;
    planner.independentHalfScales=independent;
    planner.localColumnInputs=function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_local_inputs");
    planner.pipelinedColumns=function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_ii1");
    planner.alignPackedWeights=function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_aligned_weights");
    planner.splitMxmResults=function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_split_results");
    planner.columnInputOverlap=function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_pair_overlap");
    planner.columnPairW1=function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_pair_w1");
    planner.columnPipeline=function->hasAttrOfType<mlir::UnitAttr>("ftlpu.experimental_vxm_pipeline");
#else
    throw std::runtime_error("experimental VXM column target not enabled");
#endif
  }
  std::map<I, llvm::SmallVector<mlir::Operation*>> groups;
  llvm::DenseMap<mlir::Operation*, I> groupOf;
  if (suppliedPlan) groups=fc::plan::readConnectedRegions(suppliedPlan,function);
  else groups=fc::plan::chooseConnectedRegions(function,graph,*target,
      [&](auto &attention){return planner.planarAttentionEligible(attention);});
  for (const auto &[id,members] : groups)
    for (auto *member : members) groupOf[member]=id;
  std::map<mlir::Operation*,NormalizationHandoff> normHandoffs;
  std::map<mlir::Operation*,mlir::Operation*> handoffProducers;
  std::set<mlir::Operation*> handoffNorms;
  KernelPlanIds kernelPlanIds(function);
  context.getOrLoadDialect<fc::plan::PlanDialect>();
  planner.kernelHandoffPlan=mlir::ModuleOp::create(function.getLoc());
  if(planner.independentHalfScales)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.vxm_independent_scales",mlir::UnitAttr::get(&context));
  if(planner.localColumnInputs)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.vxm_local_inputs",mlir::UnitAttr::get(&context));
  if(planner.pipelinedColumns)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.vxm_ii1",mlir::UnitAttr::get(&context));
  if(planner.alignPackedWeights)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.vxm_aligned_weights",mlir::UnitAttr::get(&context));
  if(planner.streamValueProjection)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.vxm_qkv_overlap",mlir::UnitAttr::get(&context));
  if(planner.fuseColumnProducts)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.vxm_qk_products",mlir::UnitAttr::get(&context));
  if(planner.splitMxmResults)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.vxm_split_results",mlir::UnitAttr::get(&context));
  if(planner.columnInputOverlap)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.vxm_pair_overlap",mlir::UnitAttr::get(&context));
  if(planner.columnPairW1)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.vxm_pair_w1",mlir::UnitAttr::get(&context));
  if(planner.columnPipeline)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.vxm_pipeline",mlir::UnitAttr::get(&context));
  if(planner.columnStreams)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.vxm_columns",mlir::UnitAttr::get(&context));
  if(planner.tileWideBias)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.tiled_projection_bias",mlir::UnitAttr::get(&context));
  if(planner.columnQK)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.column_qk",mlir::UnitAttr::get(&context));
  if(planner.columnFlash)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.column_flash",mlir::UnitAttr::get(&context));
  if(planner.pairSoftmaxRows)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.paired_softmax_rows",mlir::UnitAttr::get(&context));
  if(planner.shareStripeGains)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.shared_stripe_gains",mlir::UnitAttr::get(&context));
  if(planner.shortBiasedAttention)
    (*planner.kernelHandoffPlan)->setAttr(planner.stripedBiasedAttention?
        "ftlpu.plan.striped_biased_attention":"ftlpu.plan.short_biased_attention",mlir::UnitAttr::get(&context));
  planner.symbolicTilesOnly=!suppliedPlan;
  selectGraphLayout(planner,suppliedPlan,policy);
  planner.replayNativeRegions=bool(suppliedPlan);
  if (suppliedPlan)
    for (auto region:suppliedPlan.getOps<mlir::ModuleOp>()) planner.savedNativeRegions.push_back(region);
  if (!suppliedPlan) {
    fc::plan::saveConnectedRegions(*planner.kernelHandoffPlan,function,groups,*target,pageRows);
    mlir::Builder b(&context);
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.decoder_traits",b.getDictionaryAttr({
        b.getNamedAttr("attention_groups",b.getI64IntegerAttr(attentionCount)),
        b.getNamedAttr("ffn_groups",b.getI64IntegerAttr(ffnCount)),
        b.getNamedAttr("recurrent_groups",b.getI64IntegerAttr(deltaCount)),
        b.getNamedAttr("retain_across_ffn",b.getBoolAttr(planner.retainedAcrossFfn))}));
  }
  if(target->throughput().native_vxm_activations)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.native_vxm_activations",mlir::UnitAttr::get(&context));
  if(streamVxm && streamVxm.getValue())
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.vxm_output_each",mlir::UnitAttr::get(&context));
  if(boundaryRne && boundaryRne.getValue())
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.vxm_rne_boundaries",mlir::UnitAttr::get(&context));
  (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.word_lanes",mlir::IntegerAttr::get(
      mlir::IntegerType::get(&context,64),target->memory().bytes_per_word));
  if(!suppliedPlan)policy.save(*planner.kernelHandoffPlan);
  if(!policy.normFallbackReason.empty())
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.normalization_fallback",mlir::StringAttr::get(&context,policy.normFallbackReason));
  const auto normLegacy=planner.policies.getAs<mlir::BoolAttr>("ftlpu.norm_distributed16");
  auto normHandoffPolicy=function->getAttrOfType<mlir::BoolAttr>("ftlpu.planar_norm_handoff");
  if(!normHandoffPolicy)normHandoffPolicy=module->getAttrOfType<mlir::BoolAttr>("ftlpu.planar_norm_handoff");
  if(!policy.normFallbackReason.empty())
    planner.strategySelections.push_back(J{{"decision","retain_native_channel_order"},
        {"rejected","partition_complete_reduction_rows"},{"reason",policy.normFallbackReason}});
  const bool supportsLocalNorm=wideConv && wideConv.getValue() && !planner.distributedConvOutput &&
      !(normLegacy && normLegacy.getValue()) && target->throughput().mxm_rows==32 &&
      target->memory().bytes_per_word==32 && target->throughput().tile_rows==4 &&
      target->throughput().lanes_per_tile==8;
  if(!suppliedPlan && supportsLocalNorm) {
    for(auto conv:function.getOps<fc::kernel::DepthwiseConv1DOp>()) {
      auto projection=conv.getInput().getDefiningOp<fc::kernel::MatmulOp>();
      if(!projection || planner.pairedHeadWidth(conv.getResult().getType().getDimSize(1)) ||
         groups.at(groupOf.lookup(projection.getOperation())).size()!=1 ||
         groups.at(groupOf.lookup(conv.getOperation())).size()!=1)continue;
      const std::string nativeReason=!policy.normFallbackReason.empty()?policy.normFallbackReason:
          normHandoffPolicy && !normHandoffPolicy.getValue()?"preserve native channel order by policy":"";
      auto plan=chooseNormalizationHandoff(conv,target->memory().words_per_bank,nativeReason,planner.strategySelections);
      if(!plan)continue;
      emitNormalizationPlan(*planner.kernelHandoffPlan,kernelPlanIds,conv,*plan);
    }
  }
  auto selectedPlan = suppliedPlan ? suppliedPlan : *planner.kernelHandoffPlan;
  std::map<I,mlir::DictionaryAttr> fp8Pages;
  std::map<I,fc::plan::PlanRegionOp> residualRegions;
  std::set<I> finalSumNarrowing;
  std::map<I,fc::plan::PlanRegionOp> packedActivations;
  for (auto region:selectedPlan.getOps<fc::plan::PlanRegionOp>()) {
    if (region->hasAttr("final_sum_bf16_reader")) {
      const I id=region.getIdAttr().getInt();
      finalSumNarrowing.insert(id);
      if(groups.at(id).size()==1 && packedActivationConsumer(
          llvm::dyn_cast<fc::kernel::MatmulOp>(groups.at(id).front())))
        packedActivations.emplace(id,region);
    }
    if (region->hasAttr("residual_channel_tile")) residualRegions.emplace(region.getIdAttr().getInt(),region);
    if (auto pages=region->getAttrOfType<mlir::DictionaryAttr>("fp8_weight_pages")) {
      const auto id=region.getIdAttr().getInt();
      fp8Pages.emplace(id,pages);
      if (auto events=pages.getAs<mlir::ArrayAttr>("estimated_pages")) {
        llvm::json::Array estimates;
        for (auto event:events) {
          J values;
          for (auto field:mlir::cast<mlir::DictionaryAttr>(event))
            values[field.getName().strref()]=mlir::cast<mlir::IntegerAttr>(field.getValue()).getInt();
          estimates.push_back(std::move(values));
        }
        auto name=groups.at(id).front()->getAttrOfType<mlir::StringAttr>("ftlpu.logical_name");
        planner.strategySelections.push_back(J{{"region",id},{"node",name?name.str():std::to_string(id)},
          {"selected","bandwidth_fp8_weight_pages"},{"columns_per_page",field(pages,"columns_per_page")},
          {"estimated_pages",std::move(estimates)}});
      }
    }
  }
  const SavedGraphChoices savedChoices{selectedPlan};
  savedChoices.verify("ftlpu.plan.vxm_output_each",streamVxm && streamVxm.getValue(),
      "Plan -> Tensor requires replanning: VXM repeat output policy changed");
  savedChoices.verify("ftlpu.plan.vxm_rne_boundaries",boundaryRne && boundaryRne.getValue(),
      "Plan -> Tensor requires replanning: resident BF16 rounding changed");
  savedChoices.verify("ftlpu.plan.vxm_independent_scales",planner.independentHalfScales,
                      "incompatible independent W8 scales");
  savedChoices.verify("ftlpu.plan.vxm_local_inputs",planner.localColumnInputs,
                      "incompatible column input ownership");
  savedChoices.verify("ftlpu.plan.vxm_ii1",planner.pipelinedColumns,
                      "incompatible VXM column throughput");
  savedChoices.verify("ftlpu.plan.vxm_aligned_weights",planner.alignPackedWeights,
                      "incompatible saved W8 scale boundary");
  savedChoices.verify("ftlpu.plan.vxm_qkv_overlap",planner.streamValueProjection,
                      "incompatible saved QKV overlap policy");
  savedChoices.verify("ftlpu.plan.vxm_qk_products",planner.fuseColumnProducts,
                      "incompatible saved Q/K product policy");
  savedChoices.verify("ftlpu.plan.vxm_split_results",planner.splitMxmResults,
                      "incompatible saved MXM result policy");
  savedChoices.verify("ftlpu.plan.vxm_pair_overlap",planner.columnInputOverlap,
                      "incompatible saved column input overlap policy");
  savedChoices.verify("ftlpu.plan.vxm_pair_w1",planner.columnPairW1,
                      "incompatible saved W1 pairing policy");
  savedChoices.verify("ftlpu.plan.vxm_pipeline",planner.columnPipeline,
                      "incompatible saved VXM pipeline policy");
  savedChoices.verify("ftlpu.plan.vxm_columns",planner.columnStreams,
                      "incompatible saved VXM column target");
  savedChoices.verify("ftlpu.plan.native_vxm_activations",target->throughput().native_vxm_activations,
      "Plan -> Tensor requires replanning: native activation ISA selection differs");
  if(planCount(selectedPlan->getAttrDictionary(),"ftlpu.plan.word_lanes")!=target->memory().bytes_per_word)
    throw std::runtime_error("Plan -> Tensor requires replanning: symbolic word width disagrees with the target");
  if(mlir::failed(fc::plan::verifySymbolicPlan(selectedPlan)))
    throw std::runtime_error("invalid pre-allocation normalization graph plan");
  readNormalizationPlan(selectedPlan,kernelPlanIds,normHandoffs,handoffProducers,handoffNorms);
  if(suppliedPlan && !normHandoffs.empty()) {
    if(!supportsLocalNorm)
      throw std::runtime_error("Plan -> Tensor requires replanning: local normalization requires planar FIFO SXM and two native 32-channel word fabrics");
    for(const auto &[op,decision]:normHandoffs) {
      auto conv=llvm::cast<fc::kernel::DepthwiseConv1DOp>(op);
      auto projection=conv.getInput().getDefiningOp<fc::kernel::MatmulOp>();
      if(!projection || !projection.getRhs().getType().getElementType().isInteger(8) ||
         !llvm::isa<mlir::BlockArgument>(projection.getRhs()) || projection->hasAttr("rhs_block_scales") ||
         planner.pairedHeadWidth(conv.getResult().getType().getDimSize(1)) ||
         groups.at(groupOf.lookup(projection.getOperation())).size()!=1 ||
         groups.at(groupOf.lookup(op)).size()!=1)
        throw std::runtime_error("Plan -> Tensor requires replanning: the projection/Conv producer cannot expose the selected planar word order");
    }
  }
  std::set<I> done;
  std::function<void(mlir::Value)> materialize;
  std::function<void(I)> lowerGroup;
  materialize = [&](mlir::Value value) {
    if (values.count(value)) return;
    // Two adjacent row updates can define the entire matrix. Retain the
    // device homes of both ranges and avoid loading the overwritten base.
    if (auto last = value.getDefiningOp<fc::kernel::UpdateRowsOp>()) {
      // A chain of disjoint input patches defines a single logical view.
      // Form its live regions before ingress planning, so later writes
      // neither punch holes in a striped allocation nor require a gather
      // of the entire result into one bank for export.
      using Write=fc::kernel::UpdateRowsOp;
      std::map<I,Write> patches;
      auto base=value;
      while(auto write=base.getDefiningOp<Write>()) {
        if((base!=value && !base.hasOneUse()) ||
           groups.at(groupOf.lookup(write.getOperation())).size()!=1 ||
           !llvm::isa<mlir::BlockArgument>(write.getUpdate()) ||
           write.getUpdate().getType().getDimSize(0)<=0 ||
           !patches.emplace(write.getOffset(),write).second)break;
        base=write.getInput();
      }
      if(patches.size()>1 && llvm::isa<mlir::BlockArgument>(base) && values.count(base)) {
        const auto &original=values.find(base)->second;
        const I lanes=target->memory().bytes_per_word;
        const I capacity=target->memory().words_per_bank;
        bool eligible=original.external() && original.shape.size()==2 && original.dtype=="bf16" &&
            original.shape[1]%lanes==0 && original.size()/lanes>capacity;
        I end=0;
        for(auto [at,write]:patches) {
          const auto update=values.find(write.getUpdate());
          eligible &= at>=end && update!=values.end() && update->second.external() &&
                      update->second.size()/lanes<=capacity;
          end=at+write.getUpdate().getType().getDimSize(0);
        }
        if(eligible && end<=original.shape[0] && original.shape[1]/lanes<=capacity) {
          const I chunk=capacity/(original.shape[1]/lanes);
          std::vector<Tensor> parts;
          auto label=last->getAttrOfType<mlir::StringAttr>("ftlpu.logical_name");
          const std::string prefix=label?label.str():"update_rows";
          I cursor=0;
          const auto retain=[&](I stop) {
            while(cursor<stop) {
              const I count=std::min(chunk,stop-cursor);
              parts.push_back(planner.join(sliceRows(original,cursor,count),prefix+".prior"+std::to_string(cursor)));
              cursor+=count;
            }
          };
          for(auto [at,write]:patches) {
            retain(at);
            const auto &update=values.find(write.getUpdate())->second;
            parts.push_back(planner.join(update,prefix+".patch"+std::to_string(at)));
            cursor+=update.shape[0];
          }
          retain(original.shape[0]);
          values[value]=concat(parts);
          return;
        }
      }
      auto first = last.getInput().getDefiningOp<fc::kernel::UpdateRowsOp>();
      if (first && first.getResult().hasOneUse() &&
          groups.at(groupOf.lookup(first.getOperation())).size() == 1 &&
          groups.at(groupOf.lookup(last.getOperation())).size() == 1) {
        auto low = first, high = last;
        if (low.getOffset() > high.getOffset()) std::swap(low, high);
        const I split = high.getOffset();
        if (low.getOffset() == 0 && split > 0 &&
            low.getUpdate().getType().getDimSize(0) == split &&
            high.getUpdate().getType().getDimSize(0) > 0 &&
            high.getUpdate().getType().getDimSize(0) == last.getResult().getType().getDimSize(0) - split) {
          std::vector<Tensor> ranges;
          for (auto write : {low, high}) {
            auto source = write.getUpdate();
            materialize(source);
            auto slice = values.find(source)->second;
            if (slice.external()) {
              auto label = write->getAttrOfType<mlir::StringAttr>("ftlpu.logical_name");
              slice = planner.join(slice, (label ? label.str() : "update_rows") + ".new");
            }
            ranges.push_back(std::move(slice));
          }
          values[value] = concat(ranges);
          return;
        }
      }
    }
    auto viewOp = value.getDefiningOp<fc::kernel::IndexedViewOp>();
    if (!viewOp) { lowerGroup(groupOf.find(value.getDefiningOp())->second); return; }
    auto t = describe(value);
    for (auto input : viewOp.getInputs()) materialize(input);
    for (I i=0; i<t.size(); ++i) {
      auto &src = values.find(viewOp.getInputs()[viewOp.getSources()[i]])->second;
      if (src.external()) {
        auto incoming=viewOp.getInputs()[viewOp.getSources()[i]];
        auto origin=incoming;
        while(auto reshape=origin.getDefiningOp<fc::kernel::ReshapeOp>())
          origin=reshape->getOperand(0);
        const auto argument=llvm::dyn_cast<mlir::BlockArgument>(origin);
        const auto split=planner.policies.getAs<mlir::BoolAttr>("ftlpu.l2_head_partition");
        const auto wide=planner.policies.getAs<mlir::BoolAttr>("ftlpu.sxm_wide");
        bool eligible=argument && split && split.getValue() && wide && wide.getValue() &&
            src.dtype=="bf16" && src.shape.size()==2 && src.shape[0]==1 &&
            src.size()%32==0 && src.sourceContiguous;
        V owners(eligible?src.size()/32:0,-1);
        // Infer which fabric owns each complete reduction row from uses of
        // this external view. Never use tensor names or example bytes to
        // choose layout; unclaimed words remain a single ordinary ingress.
        if(eligible)for(auto* user:incoming.getUsers()) {
          auto v=llvm::dyn_cast<fc::kernel::IndexedViewOp>(user);
          if(!v)continue;
          for(auto* use:v.getResult().getUsers()) {
            auto norm=llvm::dyn_cast<fc::kernel::L2NormOp>(use);
            if(!norm)continue;
            const auto ty=norm.getInput().getType();
            if(ty.getRank()!=2 || ty.getDimSize(0)<2 || ty.getDimSize(0)>=32 ||
               ty.getDimSize(0)%2 || ty.getDimSize(1)%32)continue;
            for(I j=0;j<ty.getNumElements();++j) {
              if(v.getInputs()[v.getSources()[j]]!=incoming)continue;
              const I index=v.getIndices()[j];
              if(index<0 || index>=src.size() || index%32!=j%32) {eligible=false;break;}
              const I west=j/ty.getDimSize(1)<ty.getDimSize(0)/2;
              if(owners[index/32]>=0 && owners[index/32]!=west) {eligible=false;break;}
              owners[index/32]=west;
            }
          }
        }
        if(eligible && llvm::is_contained(owners,I(0)) && llvm::is_contained(owners,I(1))) {
          for(auto& owner:owners)if(owner<0)owner=1;
          std::vector<Tensor> pieces;
          for(I begin=0;begin<I(owners.size());) {
            I end=begin+1;
            while(end<I(owners.size()) && owners[end]==owners[begin])++end;
            const I first=begin*32,n=(end-begin)*32;
            auto part=view(src,range(n,first),{1,n});
            auto piece=planner.join(std::move(part),"head_ingress."+
                std::to_string(argument.getArgNumber())+"."+std::to_string(src.sourceOffset+first));
            auto& node=planner.nodes.back();
            node.headIngressArgument=argument.getArgNumber();
            node.headIngressOffset=(src.sourceOffset+first)*src.bytes();
            node.headIngressWest=owners[begin];
            pieces.push_back(std::move(piece));
            begin=end;
          }
          src=concat(pieces,1);
        } else src=planner.join(src,"external_indexed_view");
      }
      t.refs.push_back(src.refs.at(viewOp.getIndices()[i]));
    }
    values[value] = std::move(t);
  };
  lowerGroup = [&](I group) {
    if (done.count(group)) return;
    auto &ops = groups.at(group);
    llvm::SmallVector<mlir::Value> inputs, outputs;
    for (auto *op : ops) {
      for (auto value : op->getOperands())
        if (!llvm::is_contained(ops,value.getDefiningOp()) && !llvm::is_contained(inputs,value)) inputs.push_back(value);
      for (auto value : op->getResults())
        if (llvm::isa<fc::kernel::GatedDeltaRuleOp, fc::kernel::ScaledMatvecOp,
                      fc::kernel::CsaCompressorOp>(op) ||
            llvm::any_of(value.getUsers(),[&](auto *user){return !llvm::is_contained(ops,user);})) outputs.push_back(value);
    }
    // The recurrent/state lowerers tile positional operand and result roles.
    // Retain even unused diagnostic results of scaled_matvec: its output
    // indices still denote scaled state, KS, delta, updated state and readout.
    // Preserve operand roles
    // even when SSA aliases (for example Q == K) use the same input value.
    const bool recurrentRoles = ops.size() == 1 &&
        llvm::isa<fc::kernel::GatedDeltaRuleOp, fc::kernel::ScaledMatvecOp,
                  fc::kernel::CsaCompressorOp>(ops.front());
    if (recurrentRoles)
      inputs.assign(ops.front()->operand_begin(), ops.front()->operand_end());
    for (auto input : inputs) materialize(input);
    mlir::OpBuilder b(&context); auto loc = function.getLoc();
    mlir::OwningOpRef<mlir::ModuleOp> part = mlir::ModuleOp::create(loc);
    llvm::SmallVector<mlir::Type> argTypes,resultTypes;
    std::vector<Tensor> args,results;
    for (auto value : inputs) {argTypes.push_back(value.getType()); args.push_back(values.find(value)->second);}
    for (auto value : outputs) {resultTypes.push_back(value.getType()); results.push_back(describe(value));}
    auto f = mlir::func::FuncOp::create(loc,"region",b.getFunctionType(argTypes,resultTypes)); part->push_back(f);
    if (auto policy = function->getAttr("ftlpu.vector_bf16_spill"))
      f->setAttr("ftlpu.vector_bf16_spill", policy);
    else if (auto policy = module->getAttr("ftlpu.vector_bf16_spill"))
      f->setAttr("ftlpu.vector_bf16_spill", policy);
    // Region extraction must preserve the decoder's GDN lowering policy.
    // Otherwise a whole-function chunkwise request silently becomes a scan
    // when Planner::lower matches the extracted recurrence subgraph.
    if (auto policy = function->getAttr("ftlpu.gdn_prefill_strategy"))
      f->setAttr("ftlpu.gdn_prefill_strategy", policy);
    else if (auto policy = module->getAttr("ftlpu.gdn_prefill_strategy"))
      f->setAttr("ftlpu.gdn_prefill_strategy", policy);
    if (auto policy = function->getAttr("ftlpu.gdn_chunk_size"))
      f->setAttr("ftlpu.gdn_chunk_size", policy);
    else if (auto policy = module->getAttr("ftlpu.gdn_chunk_size"))
      f->setAttr("ftlpu.gdn_chunk_size", policy);
    b.setInsertionPointToStart(f.addEntryBlock()); mlir::IRMapping mapping;
    for (auto [old,value] : llvm::zip(inputs,f.getArguments())) mapping.map(old,value);
    if (recurrentRoles) {
      auto *op = ops.front();
      mlir::OperationState state(op->getLoc(), op->getName());
      state.addOperands(f.getArguments());
      state.addTypes(op->getResultTypes());
      state.addAttributes(op->getAttrs());
      auto *copy = b.create(state);
      for (auto [old,value] : llvm::zip(op->getResults(),copy->getResults()))
        mapping.map(old,value);
    } else {
      for (auto *op : ops) {
        auto *clone=b.clone(*op,mapping);
        if (auto entry=residualRegions.find(group); entry!=residualRegions.end()) {
          clone->setAttr("planned_residual_channel_tile",entry->second->getAttr("residual_channel_tile"));
          clone->setAttr("planned_residual_lane_axis",entry->second->getAttr("residual_lane_axis"));
        }
        if (auto layout=fp8Pages.find(group); layout!=fp8Pages.end()) {
          clone->setAttr("planned_page_columns",layout->second.get("columns_per_page"));
          // Preserve the Plan decision on replay, including uniform-width
          // bandwidth plans. Capacity plans keep their original drain.
          if (layout->second.get("estimated_pages")) clone->setAttr("planned_bandwidth_pages",b.getUnitAttr());
          if (auto widths=layout->second.get("page_widths")) clone->setAttr("planned_page_widths",widths);
        }
      }
    }
    llvm::SmallVector<mlir::Value> returns;
    for (auto value : outputs) returns.push_back(mapping.lookup(value));
    b.create<mlir::func::ReturnOp>(loc,returns);
    std::string source; llvm::raw_string_ostream stream(source); part->print(stream);
    auto name = ops.back()->getAttrOfType<mlir::StringAttr>("ftlpu.logical_name");
    const bool privateProjection=ops.size()==1 && !inputs.empty() &&
        inputs.front().getDefiningOp<fc::kernel::MatmulOp>() &&
        llvm::all_of(inputs.front().getUsers(),[&](auto *user){return user==ops.front();});
    auto selected=ops.size()==1?handoffProducers.find(ops.front()):handoffProducers.end();
    if(selected!=handoffProducers.end()) {
      const auto &order=normHandoffs.at(selected->second).physicalToLogical;
      if(ops.front()==selected->second) {
        args[0]=reorderChannelAxis(args[0],order,false);
        args[1]=reorderChannelAxis(args[1],order,true);
      } else args[1]=reorderChannelAxis(args[1],order,false);
    }
    const I begin=planner.nodes.size();
    planner.packedActivationRegion=packedActivations.count(group)?packedActivations.at(group):fc::plan::PlanRegionOp{};
    // Identically sized scale arrays can mean different quantization domains.
    // Require the source declaration on the precise paired W8 projection.
    for(auto *item:ops) {
      const bool marked=item->hasAttr("ftlpu.rhs_independent_halves");
      const bool wants=planner.independentHalfScales && planner.packedActivationRegion &&
                       llvm::isa<fc::kernel::MatmulOp>(item) && item->hasAttr("rhs_block_scales");
      if(marked!=wants || (marked && !item->hasAttrOfType<mlir::UnitAttr>("ftlpu.rhs_independent_halves")))
        throw std::runtime_error("independent W8 domain mismatch");
    }
    planner.replayActivationPages=bool(suppliedPlan);
    auto lowered = planner.lower(J{{"name",name ? name.getValue().str() : "region"+std::to_string(group)},
                                  {"kernel",source}},std::move(args),std::move(results),privateProjection,
                                  finalSumNarrowing.count(group)!=0);
    if(selected!=handoffProducers.end())
      lowered[0]=reorderChannelAxis(lowered[0],normHandoffs.at(selected->second).logicalToPhysical,false);
    if(ops.size()==1 && handoffNorms.count(ops.front()))
      for(I i=begin;i<I(planner.nodes.size());++i)planner.nodes[i].localNormalizationRows=true;
    for (auto [value,t] : llvm::zip(outputs,lowered)) values[value] = std::move(t);
    done.insert(group);
  };
  std::vector<Tensor> finals;
  for (auto value : function.front().getTerminator()->getOperands()) {materialize(value); finals.push_back(values.find(value)->second);}
  if(independent && !planner.usedIndependentScales)
    throw std::runtime_error("unsupported independent W8 projection geometry");
  for (auto [i, result] : llvm::enumerate(finals)) {
    if (!function.getResultAttr(i,"ftlpu.attention_cache_prefix")) continue;
    planner.persistentAttentionOutputs.insert(i);
    const I tile=target->throughput().mxm_rows;
    if (result.external() || result.dtype!="bf16" || result.shape.size()!=3 ||
        result.shape[0]%2 || result.shape[1]!=tile || result.shape[2]%tile)
      throw std::runtime_error("invalid packed attention cache output geometry");
    // Export the first KQ/PV tile that already contains these exact rows.
    // Prove identity for every element, including request and token order.
    const V shape=result.shape;
    const V pairShape{2*tile,shape[2]};
    std::vector<Tensor> parts;
    for (I start=0; start<result.size(); start+=product(pairShape)) {
      auto found=llvm::find_if(planner.nodes,[&](const Node& n){
        if (!(n.attentionKeyPrefix || n.attentionCacheIngress) || n.outputs[0].shape!=pairShape)
          return false;
        const auto &rows=n.attentionCacheIngress?n.outputs[0]:n.inputs[0];
        for (I j=0;j<rows.size();++j) {
          auto a=rows.refs[j], b=result.refs[start+j];
          if (a.node!=b.node || a.output!=b.output || a.index!=b.index) return false;
        }
        return true;
      });
      if(found==planner.nodes.end())
        throw std::runtime_error("packed attention cache result has no matching complete native KV tile");
      parts.push_back(found->outputs[0]);
    }
    result=concat(parts);
    result.shape=shape;
  }
  fs::create_directories(directory);
  feedback.nativeRhsReuses = planner.nativeRhsReuses;
  feedback.maxScaledMatvecHeadsUsed = planner.maxScaledMatvecHeadsUsed;
  for (auto [index,node]:llvm::enumerate(planner.nodes)) node.kernelTileIndex=index;
  return linkConnectedGraph(std::move(owner),std::move(finals),stage,policy,placement,feedback,
                            !normHandoffs.empty(),ffnCount,deltaCount);
}
} // namespace ftlpu::connected
