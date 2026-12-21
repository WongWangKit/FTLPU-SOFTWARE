#pragma once

#include "ConnectedGraphTypes.hpp"

namespace ftlpu::connected {
class Planner {
public:
  mlir::MLIRContext &context;
  fc::target::LPUTargetModel target;
  fc::FfnScheduleStrategy ffnStrategy = fc::FfnScheduleStrategy::Tail;
  mlir::DictionaryAttr policies;
  I argumentCount = 0;
  bool isArgument(const Tensor &value) const {
    return value.constant >= 0 && value.constant < argumentCount;
  }
  bool mxmBufferOverlap=false;
  bool persistentState = false;
  bool hasAttention = false;
  llvm::json::Array strategySelections;
  mlir::OwningOpRef<mlir::ModuleOp> kernelHandoffPlan;
  bool symbolicTilesOnly=false;
  bool useFifoPanels=false;
  bool allowIndependentTails=false;
  bool pairRemainderRows=false;
  bool usedRemainderRows=false;
  bool alternateSumPages=false,usedAlternateSumPages=false;
  bool quarterFifoPanels=false;
  bool replayNativeRegions=false;
  std::vector<mlir::ModuleOp> savedNativeRegions;
  size_t nextNativeRegion=0;
  I scaledMatvecHeadLimit = 32;
  I maxScaledMatvecHeadsUsed = 0;
  bool retainedAcrossFfn = false;
  bool distributedConvOutput = false;
  // Channel ownership for a Conv feeding a per-head scale is independent
  // of the byte-plane layout chosen for its output.
  std::map<I,I> convHeadWidths;
  I pairedHeadWidth(I channels) const {
    auto it=convHeadWidths.find(channels);
    return it!=convHeadWidths.end()?it->second:(distributedConvOutput?128:0);
  }
  I decodeHeadWidth = 0, decodeConvWidth = 0;
  std::vector<Node> nodes;
  std::set<I> persistentAttentionOutputs;
  bool allowPageFirst = true;
  PageSumPlacement pageSumPlacement = PageSumPlacement::Band;
  bool usedLongProjectionBands = false;
  fc::plan::PlanRegionOp packedActivationRegion;
  bool replayActivationPages=false;
  // Enabled only by the Plan's explicit long/short K-page partition.
  bool packActivationScales=false; // Paired projection and activation windows.
  bool canRetryRowFirst() const {
    return usedLongProjectionBands ||
        llvm::any_of(nodes, [](const Node &n) { return n.projectionWeightGroup >= 0; });
  }
  Planner(mlir::MLIRContext &c, fc::target::LPUTargetModel t)
      : context(c), target(t) {
    const auto paging=fc::target::GraphWeightPaging::resolve(target,{});
    mxmBufferOverlap=paging.overlap && target.throughput().mxm_weight_buffers>=2;
    policies=paging.attributes(&context,{});
  }
  Tensor output(I node, I index, V shape, std::string dtype) {
    Tensor t;
    t.shape = std::move(shape);
    t.dtype = std::move(dtype);
    t.refs=TensorRefs::contiguous({node,index,0},t.size());
    return t;
  }
  bool hasPairedVectorPorts() const {
    const auto wide=policies.getAs<mlir::BoolAttr>("ftlpu.sxm_wide");
    return target.throughput().vxm_alus==16 &&
        ((wide && wide.getValue()) || target.streams().streams_per_direction==32);
  }
  std::vector<Tensor> add(std::string name, const std::string &source,
                          std::vector<Tensor> inputs,
                          std::vector<Tensor> outputs, I rows = -1,
                          I columns = -1, bool mirror = false,
                          I parallel = -1) {
    Node n;
    n.name = std::move(name);
    if (std::getenv("FTLPU_GRAPH_PROGRESS")) llvm::errs()<<"graph: planning "<<n.name<<"\n";
    n.inputs = std::move(inputs);
    n.parallel = parallel;
    n.module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
    if (!n.module)
      throw std::runtime_error("invalid logical kernel");
    (*n.module)->setAttr("ftlpu.target", target.to_attribute(&context));
    if (policies) for (auto attr : policies) (*n.module)->setAttr(attr.getName(),attr.getValue());
    const bool attention = source.find("ftlpu.kernel.batch_matmul") != std::string::npos;
    if (attention)
      (*n.module)->setAttr("ftlpu.runtime_weight_pages", mlir::BoolAttr::get(&context, true));
    n.function = *n.module->getOps<mlir::func::FuncOp>().begin();
    mlir::IRRewriter fp8Rewriter(&context);
    for (auto op : llvm::make_early_inc_range(n.function.getOps<fc::kernel::BlockFp8QdqOp>()))
      fc::kernel::expandBlockFp8Arithmetic(op.getOperation(), op.getInput(), true, fp8Rewriter);
    // A scalar-broadcast/reduction region can explicitly retain the native
    // FP32 stream path rather than inheriting the packed BF16 chain policy.
    if(auto policy=n.function->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_bf16_spill");
       policy && !policy.getValue()) n.function->removeAttr("ftlpu.vector_bf16_spill");
    // Packed chains cannot represent a row reduction or its scalar broadcast.
    // Select the native FP32 scalar layout for the entire reduction region.
    bool hasRowReduction = false;
    n.function.walk([&](fc::kernel::VectorAluOp op) {
      const auto axis=op->getAttrOfType<mlir::IntegerAttr>("reduction_axis");
      hasRowReduction |= op.getReduce() && (!axis || axis.getInt()!=0);
    });
    if (hasRowReduction) n.function->removeAttr("ftlpu.vector_bf16_spill");
    if (fc::plan::usesFixedPointwisePorts(n.function,hasPairedVectorPorts())) {
      // Ordinary graph vector algebra uses the actual paired fixed-port
      // eight-queue VXM ABI. The legacy sixteen independently routed ALUs
      // are not available on this hardware. Preserve each tensor's dtype;
      // this policy selects ports, not a BF16 intermediate conversion.
      n.function->setAttr("ftlpu.vector_fixed_ports",mlir::UnitAttr::get(&context));
      (*n.module)->setAttr("ftlpu.vector_fp32_ingress",mlir::BoolAttr::get(&context,true));
      // A distinct coefficient per row fits in one lane-broadcast word.
      // Use the existing fixed-port update kernel to keep the matrix packed.
      if (fc::plan::isPackedRowProduct(n.function,target.memory().bytes_per_word))
        n.function->setAttr("ftlpu.vector_packed_update",mlir::BoolAttr::get(&context,true));
    }
    if(source.find("ftlpu.kernel.rms_norm")!=std::string::npos && !n.inputs.empty()
        && !n.inputs[0].refs.empty()
        && llvm::all_of(n.inputs[0].refs,[&](const Ref& ref) {
            if(ref.node<0 || ref.node>=I(nodes.size()))return false;
            const auto &producer=nodes[ref.node];
            if(ref.output<0 || ref.output>=I(producer.outputs.size()))return false;
            return producer.outputs[ref.output].dtype=="f32" ||
                (producer.outputs[ref.output].dtype=="bf16" && n.inputs[0].shape.size()>1 && n.inputs[0].shape[1]>32 &&
                 ref.output<I(producer.out.size()) && producer.out[ref.output] &&
                 text(producer.out[ref.output],"kind")=="fp16_pair_planar" &&
                 text(producer.out[ref.output],"hemisphere")=="both" &&
                 wordPlaneCount(producer.out[ref.output])==2);
        }))
      n.function->setAttr("ftlpu.norm_retained_matrix_input",mlir::UnitAttr::get(&context));
    // RoPE tables are initialized eagerly in bank1, before the first RMSNorm
    // executes. Its gamma must be on the other bank even though attention's
    // ordinary scratch does not become live until later.
    if (persistentState || (hasAttention && nodes.empty()))
      n.function->setAttr("ftlpu.feedback_gamma_bank",mlir::IntegerAttr::get(mlir::IntegerType::get(&context,64),0));
    auto patterns = fc::kernel::match_decoder_graph(n.function);
    n.ffn = !patterns.ffns.empty();
    n.recurrent = !patterns.delta_nets.empty();
    // Native chunkwise keeps its state as an ordinary graph value; the
    // legacy scan's persistent FP32 scratch reservation does not apply.
    n.nativeChunkwiseState = source.find("native_chunkwise_bf16") != std::string::npos;
    if (n.nativeChunkwiseState)
      n.recurrent = false;
    if (n.ffn) {
      (*n.module)->setAttr("ftlpu.runtime_weight_pages", mlir::BoolAttr::get(&context, true));
      n.function->setAttr("ftlpu.prior_weight_pages", mlir::BoolAttr::get(&context,!nodes.empty()));
    }
    auto original =
        llvm::cast<mlir::RankedTensorType>(n.function.getArgument(0).getType());
    I originalRows = original.getShape()[0];
    for (size_t i = 0; i < n.inputs.size(); ++i)
      n.function.getArgument(i).setType(type(&context, n.inputs[i]));
    n.function.walk([&](mlir::Operation *op) {
      if (auto m = llvm::dyn_cast<fc::kernel::MatmulOp>(op); m && columns >= 0) {
        m->setAttr("n", mlir::IntegerAttr::get(
                            mlir::IntegerType::get(&context, 64), columns));
        m.getResult().setType(type(&context, outputs[0]));
      } else if (llvm::isa<fc::kernel::RmsNormOp, fc::kernel::L2NormOp>(op)) {
        auto input = llvm::cast<mlir::RankedTensorType>(op->getOperand(0).getType());
        auto result = llvm::cast<mlir::RankedTensorType>(op->getResult(0).getType());
        op->getResult(0).setType(mlir::RankedTensorType::get(
            input.getShape(), result.getElementType(), result.getEncoding()));
      } else if (auto conv = llvm::dyn_cast<fc::kernel::DepthwiseConv1DOp>(op))
        conv.getResult().setType(type(&context, outputs[0]));
      else if (auto delta = llvm::dyn_cast<fc::kernel::GatedDeltaRuleOp>(op)) {
        if (op->hasAttr("native_chunkwise_bf16"))
          op->setAttr("heads",mlir::IntegerAttr::get(mlir::IntegerType::get(&context,64),1));
        for (size_t i = 0; i < outputs.size(); ++i)
          delta.getResult(i).setType(type(&context, outputs[i]));
      }
      else if (llvm::isa<fc::kernel::ScaledMatvecOp>(op)) {
        for (size_t i=0;i<outputs.size();++i) op->getResult(i).setType(type(&context,outputs[i]));
      }
      else if (llvm::isa<fc::kernel::VectorAluOp>(op) && rows >= 0)
        for (auto result : op->getResults()) {
          auto t = llvm::cast<mlir::RankedTensorType>(result.getType());
          V shape(t.getShape().begin(), t.getShape().end());
          if (shape[0] == originalRows)
            shape[0] = rows;
          result.setType(
              mlir::RankedTensorType::get(shape, t.getElementType()));
        }
    });
    // The graph may expose several logical slices of one native result.
    // The private function signature follows its specialized SSA operands.
    auto returned = llvm::cast<mlir::func::ReturnOp>(n.function.front().getTerminator());
    n.function.setType(mlir::FunctionType::get(&context, n.function.front().getArgumentTypes(),
                                               returned.getOperandTypes()));
    if (mirror)
      n.function->setAttr(source.find("ftlpu.kernel.vector_alu") != std::string::npos
                              ? "ftlpu.vector_mirror" : "ftlpu.depthwise_conv_mirror",
                          mlir::BoolAttr::get(&context, true));
    if (auto policy = policies.getAs<mlir::BoolAttr>("ftlpu.l2_head_partition");
        policy && policy.getValue() && distributedConvOutput)
      n.function->setAttr("ftlpu.l2_head_partition", policy);
    if (auto policy = policies.getAs<mlir::BoolAttr>("ftlpu.vector_bf16_token_halves");
        policy && policy.getValue() && source.find("ftlpu.kernel.vector_alu")!=std::string::npos)
      n.function->setAttr("ftlpu.vector_bf16_token_halves",policy);
    if (distributedConvOutput &&
        source.find("ftlpu.kernel.depthwise_conv1d") != std::string::npos)
      n.function->setAttr("ftlpu.depthwise_conv_distributed_output",
                          mlir::BoolAttr::get(&context, true));
    if ((source.find("ftlpu.kernel.vector_alu") != std::string::npos ||
         source.find("ftlpu.kernel.gated_delta_rule") != std::string::npos) &&
        nodes.size() % 2)
      n.function->setAttr(
          "ftlpu.vxm_queue_base",
          mlir::IntegerAttr::get(mlir::IntegerType::get(&context, 64), 8));
    if (parallel >= 0 && source.find("ftlpu.kernel.vector_alu") != std::string::npos) {
      n.function->setAttr("ftlpu.vector_token_partition", mlir::BoolAttr::get(&context, true));
      n.function->setAttr("ftlpu.vxm_queue_base",
          mlir::IntegerAttr::get(mlir::IntegerType::get(&context, 64), 0));
    }
    if (mlir::failed(fc::expand_kernel_vector_semantics(n.function)))
      throw std::runtime_error("could not normalize native vector operations at "+n.name);
    mlir::OwningOpRef<mlir::ModuleOp> selectedRegion;
    mlir::ModuleOp regionPlan;
    if (replayNativeRegions) {
      if (nextNativeRegion>=savedNativeRegions.size())
        throw std::runtime_error("missing native Plan for tile "+n.name);
      regionPlan=savedNativeRegions[nextNativeRegion++];
      auto tile=regionPlan->getAttrOfType<mlir::StringAttr>("ftlpu.plan.tile");
      if (!tile || tile.getValue()!=n.name)
        throw std::runtime_error("saved native Plan is out of order at "+n.name);
    } else {
      selectedRegion=fc::plan::planNativeFunction(n.function);
      regionPlan=*selectedRegion;
      if (kernelHandoffPlan) {
        regionPlan->setAttr("ftlpu.plan.tile",mlir::StringAttr::get(&context,n.name));
        kernelHandoffPlan->push_back(selectedRegion.release());
      }
    }
    auto kTiles=regionPlan->getAttrOfType<mlir::ArrayAttr>("ftlpu.plan.mxm_k_tile_ports");
    // A standalone BF16 contraction has no previous producer to own
    // column words. Choose the same upload layout as the batched path
    // before planning the handoff. The inverse view preserves logical
    // [head,K,N] indexing and lets Plan select read_mxm_weight_columns.
    if (kTiles && kTiles.size()==1 && n.inputs.size()==2 &&
        n.inputs[0].external() && n.inputs[1].external() &&
        supportsResidentColumns(target.memory().bytes_per_word)) {
      const bool single = n.inputs[0].shape[1]==target.throughput().mxm_rows;
      n.inputs[0]=prepareBf16(std::move(n.inputs[0]),n.name+".lhs",true);
      auto columns=prepareBf16(single ? columnWords32(n.inputs[1]) : pairedMatrixTranspose(n.inputs[1]),
                               n.name+".rhs_columns");
      n.inputs[1]=single ? columnWords32(columns) : pairedMatrixTranspose(columns);
    }
    if (symbolicTilesOnly) {
      mlir::Operation *owner=nullptr;
      mlir::DictionaryAttr resources;
      llvm::SmallVector<llvm::StringRef> readers,writers;
      bool nested=false;
      resources=regionPlan->getAttrOfType<mlir::DictionaryAttr>("ftlpu.plan.flash_resources");
      if (!resources) resources=regionPlan->getAttrOfType<mlir::DictionaryAttr>("ftlpu.plan.dense_attention_resources");
      if (resources) {
        owner=(*n.function.getOps<fc::kernel::AttentionCoreOp>().begin()).getOperation();
        readers={"query","key","value","sink"}; writers={"context"}; nested=true;
        owner->setAttr("memory_plan",resources);
      } else if (auto ports=regionPlan->getAttrOfType<mlir::DictionaryAttr>("ftlpu.plan.projection_ports")) {
        // Overlap analysis shares the native projection interface. This transient
        // view has only symbolic port geometry. It is never materialized as a
        // placed Tensor operation or serialized in the Plan.
        auto matmul=*n.function.getOps<fc::kernel::MatmulOp>().begin();
        mlir::OpBuilder view(matmul);
        mlir::OperationState state(matmul.getLoc(),fc::tensor::ProjectionTaskOp::getOperationName());
        state.addOperands(matmul->getOperands()); state.addTypes(matmul->getResultTypes());
        state.addAttribute("kind",view.getStringAttr("linear"));
        state.addAttribute("config",fc::plan::linearProjectionConfig(matmul,target.throughput().mxm_rows,false));
        state.addAttribute("memory_plan",ports);
        owner=view.create(state);
        matmul.getResult().replaceAllUsesWith(owner->getResult(0)); matmul.erase();
        resources=ports; readers={"input","weight"}; writers={"result"}; nested=true;
      } else if (auto tables=regionPlan->getAttrOfType<mlir::ArrayAttr>("ftlpu.plan.depthwise_resources");
                 tables && tables.size()==1 && n.function.front().getOperations().size()==2) {
        resources=llvm::cast<mlir::DictionaryAttr>(tables[0]);
        owner=(*n.function.getOps<fc::kernel::DepthwiseConv1DOp>().begin()).getOperation();
        readers={"input_allocations","weight_allocations"}; writers={"result_allocations"};
        for (auto role:resources) owner->setAttr(role.getName(),role.getValue());
      } else if (auto tables=regionPlan->getAttrOfType<mlir::ArrayAttr>("ftlpu.plan.rms_resources");
                 tables && tables.size()==1 && n.function.front().getOperations().size()==2 &&
                 llvm::cast<mlir::DictionaryAttr>(tables[0]).get("ports")) {
        resources=llvm::cast<mlir::DictionaryAttr>(tables[0]).getAs<mlir::DictionaryAttr>("ports");
        owner=(*n.function.getOps<fc::kernel::RmsNormOp>().begin()).getOperation();
        readers={"input_allocations","weight_allocations"}; writers={"result_allocations"};
        for (auto role:resources) owner->setAttr(role.getName(),role.getValue());
        mlir::Builder b(&context);
        owner->setAttr("config",b.getDictionaryAttr({b.getNamedAttr("planar_streaming",b.getBoolAttr(true))}));
      } else if (auto tables=regionPlan->getAttrOfType<mlir::ArrayAttr>("ftlpu.plan.l2_resources");
                 tables && tables.size()==1 && n.function.front().getOperations().size()==2) {
        resources=llvm::cast<mlir::DictionaryAttr>(tables[0]);
        owner=(*n.function.getOps<fc::kernel::L2NormOp>().begin()).getOperation();
        readers={"input_allocations"}; writers={"result_allocations"};
        for (auto role:resources) owner->setAttr(role.getName(),role.getValue());
      } else if (auto ports=regionPlan->getAttrOfType<mlir::DictionaryAttr>("ftlpu.plan.vector_ports")) {
        resources=ports; owner=(*n.function.getOps<fc::kernel::VectorAluOp>().begin()).getOperation();
        readers={"ftlpu.vector_lhs_placement","ftlpu.vector_rhs_placement"}; writers={"ftlpu.vector_result_placement"};
        const auto packed=regionPlan->getAttrOfType<mlir::StringAttr>("ftlpu.plan.vector_operand_layout");
        owner->setAttr("ftlpu.vector_packed",mlir::BoolAttr::get(&context,packed && packed.getValue()=="channel_words"));
        for (auto role:resources) owner->setAttr(role.getName(),role.getValue());
      } else if (auto choices=regionPlan->getAttrOfType<mlir::ArrayAttr>("ftlpu.plan.delta_rule_resources");
                 choices && choices.size()==1 && n.function.front().getOperations().size()==2) {
        auto choice=llvm::cast<mlir::DictionaryAttr>(choices[0]);
        resources=choice.getAs<mlir::DictionaryAttr>("ports");
        owner=(*n.function.getOps<fc::kernel::GatedDeltaRuleOp>().begin()).getOperation();
        readers={"query","key","value","decay","beta","initial_state"};
        writers={"output","final_state"};
        for (auto role:readers) owner->setAttr(role,resources.get(role));
        for (auto role:writers) owner->setAttr(role,resources.get(role));
      } else if (auto tables=regionPlan->getAttrOfType<mlir::ArrayAttr>("ftlpu.plan.scaled_matvec_resources");
                 tables && tables.size()==1 && n.function.front().getOperations().size()==2) {
        resources=llvm::cast<mlir::DictionaryAttr>(tables[0]);
        owner=(*n.function.getOps<fc::kernel::ScaledMatvecOp>().begin()).getOperation();
        readers={"matrix_placement","scale_placement","vector_placement","value_placement",
                 "coefficient_placement","query_placement"};
        writers={"scaled_placement","product_placement","correction_placement","updated_placement","readout_placement"};
        for (auto role:resources) owner->setAttr(role.getName(),role.getValue());
      }
      auto chain=regionPlan->getAttrOfType<mlir::ArrayAttr>("ftlpu.plan.vector_chains");
      if (chain || kTiles) {
        const bool packed=regionPlan->getAttrOfType<mlir::StringAttr>("ftlpu.plan.vector_operand_layout").getValue()=="channel_words";
        n.in.resize(n.inputs.size()); n.inputSlots.resize(n.inputs.size());
        for (auto [stage,entry]:llvm::zip(n.function.getOps<fc::kernel::VectorAluOp>(),chain?chain:kTiles)) {
          auto descriptor=llvm::cast<mlir::DictionaryAttr>(entry);
          auto ports=chain?descriptor.getAs<mlir::DictionaryAttr>("ports"):descriptor;
          for (auto port:ports) stage->setAttr(port.getName(),port.getValue());
          stage->setAttr("ftlpu.vector_packed",mlir::BoolAttr::get(&context,packed));
          for (auto [i,operand]:llvm::enumerate(stage->getOperands())) {
            if (auto arg=llvm::dyn_cast<mlir::BlockArgument>(operand)) {
              PlacementSlot slot{stage,i?"ftlpu.vector_rhs_placement":"ftlpu.vector_lhs_placement","",mirror};
              const auto index=arg.getArgNumber();
              n.inputSlots.at(index).push_back(slot);
              if (!n.in.at(index)) n.in[index]=slot.get();
            }
          }
        }
        for (auto [i,value]:llvm::enumerate(returned.getOperands())) {
          PlacementSlot slot{value.getDefiningOp(),"ftlpu.vector_result_placement","",mirror};
          n.outputSlots.push_back(slot); n.out.push_back(slot.get());
          n.outputs.push_back(output(nodes.size(),i,outputs[i].shape,outputs[i].dtype));
        }
        if (llvm::any_of(n.in,[](auto port){return !port;})) throw std::runtime_error("unbound VXM chain argument at "+n.name);
        auto result=n.outputs; nodes.push_back(std::move(n)); return result;
      }
      if (n.ffn && patterns.ffns.size()==1 && outputs.size()==1 && n.inputs.size()==4) {
        auto &ffn=patterns.ffns.front();
        auto regions=regionPlan.getOps<fc::plan::PlanRegionOp>();
        auto abi=llvm::hasSingleElement(regions)
            ? (*regions.begin())->getAttrOfType<mlir::DictionaryAttr>("ffn_interface"):mlir::DictionaryAttr{};
        const mlir::Value operands[]={ffn.gate.getLhs(),ffn.gate.getRhs(),ffn.up.getRhs(),ffn.output.getRhs()};
        llvm::SmallDenseSet<unsigned,4> parameters;
        for (auto value:operands)
          if (auto arg=llvm::dyn_cast<mlir::BlockArgument>(value)) parameters.insert(arg.getArgNumber());
        if (abi && abi.get("down_weight") && parameters.size()==4 &&
            ffn.up.getLhs()==ffn.gate.getLhs() && returned.getOperand(0)==ffn.output.getResult()) {
          n.in.resize(n.inputs.size()); n.inputSlots.resize(n.inputs.size());
          auto input=[&](fc::kernel::MatmulOp op,unsigned operand,llvm::StringRef role) {
            auto value=llvm::cast<mlir::BlockArgument>(op->getOperand(operand));
            op->setAttr(role,abi.get(role));
            PlacementSlot slot{op,role.str(),"",mirror};
            n.in.at(value.getArgNumber())=slot.get();
            n.inputSlots.at(value.getArgNumber()).push_back(slot);
          };
          input(ffn.gate,0,"activation"); input(ffn.up,0,"activation");
          input(ffn.gate,1,"gate_weight"); input(ffn.up,1,"up_weight"); input(ffn.output,1,"down_weight");
          ffn.output->setAttr("result_allocations",abi.get("result"));
          PlacementSlot drain{ffn.output,"result_allocations","",mirror};
          n.outputSlots.push_back(drain); n.out.push_back(drain.get());
          n.outputs.push_back(output(nodes.size(),0,outputs[0].shape,outputs[0].dtype));
          auto result=n.outputs; nodes.push_back(std::move(n)); return result;
        }
      }
      if (owner) {
        if (owner->getNumOperands()>readers.size() || outputs.size()>writers.size())
          throw std::runtime_error("invalid native Plan port count at "+n.name);
        auto slot=[&](llvm::StringRef role) {
          return PlacementSlot{owner,nested?"memory_plan":role.str(),nested?role.str():"",mirror};
        };
        n.in.resize(n.inputs.size()); n.inputSlots.resize(n.inputs.size());
        for (auto [i,operand]:llvm::enumerate(owner->getOperands())) {
          auto arg=llvm::dyn_cast<mlir::BlockArgument>(operand);
          if (!arg || arg.getArgNumber()>=n.in.size())
            throw std::runtime_error("invalid native Plan input at "+n.name);
          auto desc=slot(readers[i]);
          n.in[arg.getArgNumber()]=desc.get();
          n.inputSlots[arg.getArgNumber()].push_back(std::move(desc));
        }
        if (llvm::any_of(n.in,[](auto port){return !port;}))
          throw std::runtime_error("missing native Plan input geometry at "+n.name);
        for (auto [i,value]:llvm::enumerate(returned.getOperands())) {
          auto result=llvm::dyn_cast<mlir::OpResult>(value);
          if (!result || result.getOwner()!=owner || result.getResultNumber()>=writers.size() || i>=outputs.size())
            throw std::runtime_error("invalid native Plan result port at "+n.name);
          n.outputSlots.push_back(slot(writers[result.getResultNumber()]));
          n.out.push_back(n.outputSlots.back().get());
          n.outputs.push_back(output(nodes.size(),i,outputs[i].shape,outputs[i].dtype));
        }
        auto result=n.outputs;
        nodes.push_back(std::move(n));
        return result;
      }
    }
    // Port geometry must be known before the allocator is entered.
    if (symbolicTilesOnly)
      throw std::runtime_error("Kernel -> Plan has no symbolic port interface for tile "+n.name);
    if (mlir::failed(fc::plan::allocateNativeFunction(n.function,regionPlan,attention || n.ffn ? 1 : -1)))
      throw std::runtime_error("native tensor lowering failed: " + n.name);
    if (std::getenv("FTLPU_GRAPH_PROGRESS")) llvm::errs()<<"graph: tensor planned "<<n.name<<"\n";
    if(n.function->hasAttr("ftlpu.projection_page_statistics")) {
      const auto paging=fc::target::GraphWeightPaging::resolve(target,policies);
      if(paging.overlap) {
        llvm::SmallVector<mlir::Attribute> excluded;
        mlir::Builder b(&context);
        for(I slice=paging.slice_base;slice<paging.slice_base+paging.slice_count;++slice)
          excluded.push_back(b.getI64IntegerAttr(slice));
        n.function->setAttr("ftlpu.vector_excluded_mem_slices",b.getArrayAttr(excluded));
      }
    }
    if (mlir::failed(fc::schedule::planVectorAluMemory(n.function, target, true)))
      throw std::runtime_error("native vector storage planning failed: " +
                               n.name);
    n.inputSlots.resize(n.inputs.size());
    n.outputSlots.resize(outputs.size());
    auto ret =
        llvm::cast<mlir::func::ReturnOp>(n.function.front().getTerminator());
    const auto slot = [&](mlir::Operation *op, std::string attr,
                          std::string member = {}) {
      return PlacementSlot{op, std::move(attr), std::move(member), mirror};
    };
    const auto inputSlot = [&](mlir::Value value, PlacementSlot p) {
      if (auto arg = llvm::dyn_cast<mlir::BlockArgument>(value))
        n.inputSlots.at(arg.getArgNumber()).push_back(std::move(p));
    };
    n.function.walk([&](mlir::Operation *op) {
      if (auto p = llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(op)) {
        if (p.getKind() == "linear") {
          inputSlot(p.getInput(), slot(op, "memory_plan", "input"));
          inputSlot(p.getWeight(), slot(op, "memory_plan", "weight"));
        } else {
          if (p.getKind() == "query")
            inputSlot(p.getInput(), slot(op, "memory_plan", "input"));
          inputSlot(p.getWeight(), slot(op, "memory_plan", p.getKind().str()+"_weight"));
          if (p.getBias())
            inputSlot(p.getBias(), slot(op, "memory_plan", p.getKind().str()+"_bias"));
        }
      } else if (auto p = llvm::dyn_cast<fc::tensor::RopeTaskOp>(op)) {
        if (p.getNormWeight())
          inputSlot(p.getNormWeight(), slot(op, "memory_plan", p.getKind().str()+"_norm_weight"));
      } else if (auto p = llvm::dyn_cast<fc::tensor::SigmoidMultiplyTaskOp>(op)) {
        inputSlot(p.getGate(), slot(op, "memory_plan", "output_gate"));
      } else if (auto p = llvm::dyn_cast<fc::tensor::L2NormTaskOp>(op)) {
        inputSlot(p.getInput(), slot(op, "input_allocations"));
      } else if (auto p = llvm::dyn_cast<fc::tensor::RmsNormTaskOp>(op)) {
        inputSlot(p.getInput(), slot(op, "input_allocations"));
        inputSlot(p.getWeight(), slot(op, "weight_allocations"));
      } else if (auto p = llvm::dyn_cast<fc::tensor::MatmulTaskOp>(op)) {
        inputSlot(p.getLhs(), slot(op, "lhs_allocations"));
        inputSlot(p.getRhs(), slot(op, "rhs_allocations"));
      } else if (auto p =
                     llvm::dyn_cast<fc::tensor::DepthwiseConv1DTaskOp>(op)) {
        inputSlot(p.getInput(), slot(op, "input_allocations"));
        inputSlot(p.getWeight(), slot(op, "weight_allocations"));
      } else if (auto p =
                     llvm::dyn_cast<fc::tensor::GatedDeltaRuleTaskOp>(op)) {
        const char *names[] = {"query_allocations", "key_allocations",
                               "value_allocations", "decay_allocations",
                               "beta_allocations",  "state_allocations"};
        for (I i = 0; i < 6; ++i)
          inputSlot(op->getOperand(i), slot(op, names[i]));
      } else if (auto p = llvm::dyn_cast<fc::kernel::ScaledMatvecOp>(op)) {
        inputSlot(p.getMatrix(),slot(op,"matrix_placement"));
        inputSlot(p.getScale(),slot(op,"scale_placement"));
        inputSlot(p.getVector(),slot(op,"vector_placement"));
        if(!p.getEpilogue().empty()) {
          inputSlot(p.getEpilogue()[0],slot(op,"value_placement"));
          inputSlot(p.getEpilogue()[1],slot(op,"coefficient_placement"));
          if(p.getEpilogue().size()==3)inputSlot(p.getEpilogue()[2],slot(op,"query_placement"));
        }
      } else if (auto p = llvm::dyn_cast<fc::kernel::AttentionCoreOp>(op)) {
        inputSlot(p.getQuery(), slot(op, "memory_plan", "query"));
        inputSlot(p.getKey(), slot(op, "memory_plan", "key"));
        inputSlot(p.getValue(), slot(op, "memory_plan", "value"));
        if(p.getSinkValues())inputSlot(p.getSinkValues(),slot(op,"memory_plan","sink"));
      } else if (auto p = llvm::dyn_cast<fc::kernel::VectorAluOp>(op)) {
        inputSlot(p.getLhs(), slot(op, "ftlpu.vector_lhs_placement"));
        inputSlot(p.getRhs(), slot(op, "ftlpu.vector_rhs_placement"));
      }
    });
    for (I i = 0; i < I(outputs.size()); ++i) {
      auto value = ret.getOperand(i);
      auto *op = value.getDefiningOp();
      if (llvm::isa<fc::tensor::ProjectionTaskOp>(op))
        n.outputSlots[i] = slot(op, "memory_plan", "result");
      else if (llvm::isa<fc::tensor::GatedDeltaRuleTaskOp>(op))
        n.outputSlots[i] =
            slot(op, i ? "final_state_allocations" : "output_allocations");
      else if (llvm::isa<fc::kernel::ScaledMatvecOp>(op))
        n.outputSlots[i] = slot(op,i==4 ? "readout_placement" : i==3 ? "updated_placement" : i==2 ? "correction_placement" : i ? "product_placement" : "scaled_placement");
      else if (llvm::isa<fc::kernel::AttentionCoreOp>(op))
        n.outputSlots[i] = slot(op, "memory_plan", "context");
      else if (llvm::isa<fc::kernel::VectorAluOp>(op))
        n.outputSlots[i] = slot(op, "ftlpu.vector_result_placement");
      else
        n.outputSlots[i] = slot(op, "result_allocations");
      n.out.push_back(n.outputSlots[i].get());
    }
    for (auto &slots : n.inputSlots) {
      if (slots.empty())
        throw std::runtime_error("unplanned native input: " + n.name);
      auto placement=slots.front().get();
      if(!placement)throw std::runtime_error("missing native input placement: "+n.name);
      n.in.push_back(placement);
    }
    // Only fixed native workspaces are reserved. Returned values will be
    // assigned graph lifetimes below; their standalone output areas disappear.
    const auto visit = [&](const auto &self, mlir::Attribute a) -> void {
      if (auto p = llvm::dyn_cast<mlir::DictionaryAttr>(a)) {
        if (p.get("slices") && p.get("kind") && p.get("hemisphere") &&
            p.get("instruction_count"))
          {
            if (p.get("dense_attention_role"))
              if (auto segments=p.getAs<mlir::ArrayAttr>("segments")) {
                for (auto segment : segments) {
                  mlir::NamedAttrList physical(p);
                  physical.erase("segments");
                  for (auto field : llvm::cast<mlir::DictionaryAttr>(segment))
                    physical.set(field.getName(),field.getValue());
                  n.workspaces.push_back(slot(n.function,"unused").reflect(physical.getDictionary(&context)));
                }
                return;
              }
            if (auto paged = p.getAs<mlir::BoolAttr>("paged_weight"); paged && paged.getValue()) {
              auto storage = p.getAs<mlir::ArrayAttr>("page_storage_slices");
              if (auto banks = p.getAs<mlir::ArrayAttr>("page_banks")) {
                auto bases = p.getAs<mlir::ArrayAttr>("page_slice_group_bases");
                auto counts = p.getAs<mlir::ArrayAttr>("page_slice_group_counts");
                auto rows = p.getAs<mlir::ArrayAttr>("page_base_rows");
                auto lengths = p.getAs<mlir::ArrayAttr>("page_row_counts");
                const auto pageField = [&](mlir::ArrayAttr array,size_t page,I fallback) {
                  if (!array) return fallback;
                  if (array.size()!=banks.size()) throw std::runtime_error("inconsistent weight-page geometry");
                  return llvm::cast<mlir::IntegerAttr>(array[page]).getInt();
                };
                for (size_t page=0; page<banks.size(); ++page) {
                  const I width = slices(p).size();
                  const I first = pageField(bases,page,field(p,"page_role_group_base"))*width;
                  const I count = pageField(counts,page,field(p,"page_role_group_count"))*width;
                  if (!storage || first<0 || count<=0 || first+count>I(storage.size()))
                    throw std::runtime_error("weight-page slices exceed physical storage");
                  mlir::NamedAttrList physical(p);
                  physical.set("slices",mlir::ArrayAttr::get(&context,storage.getValue().slice(first,count)));
                  mlir::Builder b(&context);
                  physical.set("bank",banks[page]);
                  physical.set("base_row",b.getI64IntegerAttr(pageField(rows,page,field(p,"base_row"))));
                  physical.set("instruction_count",b.getI64IntegerAttr(pageField(lengths,page,field(p,"instruction_count"))));
                  n.workspaces.push_back(slot(n.function,"unused").reflect(physical.getDictionary(&context)));
                }
                return;
              }
              I size = slices(p).size(), first = field(p,"page_role_group_base")*size;
              I count = field(p,"page_role_group_count")*size;
              mlir::NamedAttrList physical(p);
              physical.set("slices", mlir::ArrayAttr::get(&context,
                  storage.getValue().slice(first,count)));
              p = physical.getDictionary(&context);
            }
            n.workspaces.push_back(slot(n.function, "unused").reflect(p));
          }
        else
          for (auto f : p)
            self(self, f.getValue());
      } else if (auto array = llvm::dyn_cast<mlir::ArrayAttr>(a))
        for (auto item : array)
          self(self, item);
    };
    n.function.walk([&](mlir::Operation *op) {
      for (auto attr : op->getAttrs()) {
        if(auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(op)) {
          // Register-only chain descriptors are not native SRAM workspaces.
          // Reserve the real ingress and chain tail, not bookkeeping homes
          // attached to Previous/ALU values that never issue MEM traffic.
          const auto name=attr.getName().strref();
          if(name=="ftlpu.vector_result_placement" && op->hasAttr("ftlpu.vector_register_result"))continue;
          auto value=name=="ftlpu.vector_lhs_placement"?alu.getLhs():
                     name=="ftlpu.vector_rhs_placement"?alu.getRhs():mlir::Value{};
          if(value)if(auto *producer=value.getDefiningOp();
              producer && producer->hasAttr("ftlpu.vector_register_result"))continue;
        }
        bool returned = false;
        std::set<std::string> graphRoles;
        for (I idx = 0; idx < I(n.inputs.size()); ++idx) {
          auto p = n.in[idx];
          // Paged inputs keep their native SRAM destinations. They are not
          // relocated immutable inputs: every page/bank must reserve space
          // against values retained across this composite operator.
          if (auto paged = p.getAs<mlir::BoolAttr>("paged_weight"); paged && paged.getValue())
            continue;
          // Every native input is a graph-owned role, whether it aliases a
          // producer or needs a layout copy. Its prototype is not private
          // scratch. Keep private tables/replay buffers distinct by attribute
          // and member, not by an operator-name list or equal physical IDs.
          for (auto &input : n.inputSlots[idx])
            if (input.op == op && input.attr == attr.getName().strref()) {
              if (input.member.empty()) returned = true;
              else graphRoles.insert(input.member);
            }
        }
        for (auto &out : n.outputSlots)
          if (out.op == op && out.attr == attr.getName().strref()) {
            if (out.member.empty())
              returned = true;
            else graphRoles.insert(out.member);
          }
        if (returned) continue;
        if (graphRoles.empty())
          visit(visit, attr.getValue());
        else
          for (auto field : llvm::cast<mlir::DictionaryAttr>(attr.getValue()))
            if (!graphRoles.count(field.getName().str()))
              visit(visit, field.getValue());
      }
    });
    for (size_t i = 0; i < outputs.size(); ++i)
      n.outputs.push_back(
          output(nodes.size(), i, outputs[i].shape, outputs[i].dtype));
    auto result = n.outputs;
    nodes.push_back(std::move(n));
    return result;
  }
  Tensor join(Tensor value, std::string name, bool mirrored=false) {
    Node n;
    n.name = std::move(name);
    n.mirroredJoin = mirrored;
    n.inputs = {std::move(value)};
    n.outputs = {output(nodes.size(), 0, n.inputs[0].shape, n.inputs[0].dtype)};
    auto out = n.outputs[0];
    nodes.push_back(std::move(n));
    return out;
  }
  // A feature slice can start inside a physical word (e.g. the second
  // half of a packed gated projection). Open aligned source words in the
  // FIFO, select whole feature rows, then pack them into destination lanes.
  using OpenActivationWords=std::map<V,Tensor>;
  Tensor alignActivationColumns(const Tensor &value,const std::string &name,
                                OpenActivationWords &previous,bool completeFifoWord=false,bool completeTokenWord=false,bool panels=false) {
    const I word=target.memory().bytes_per_word, rows=value.shape[0], cols=value.shape[1];
    if (value.external() || value.dtype!="bf16" || rows<1 || cols<1 || cols>word ||
        word<=32 || target.streams().streams_per_direction<18)
      return join(value,name,true);
    const auto first=value.refs.front();
    if (first.node<0) return join(value,name,true);
    const auto &shape=nodes.at(first.node).outputs.at(first.output).shape;
    if (shape.size()!=2 || first.index%shape[1]%word==0)
      return join(value,name,true);

    struct Span { I column, prefix, length; };
    std::vector<Span> spans;
    for (I c=0;c<cols;) {
      const Ref start=value.refs[c];
      if (start.node<0) return join(value,name,true);
      const auto &producer=nodes.at(start.node).outputs.at(start.output);
      if (producer.shape.size()!=2) return join(value,name,true);
      const I srcWidth=producer.shape[1], srcCol=start.index%srcWidth, prefix=srcCol%word;
      I n=std::min({cols-c,word-prefix,srcWidth-srcCol});
      for (I r=0;r<rows;++r) {
        const auto base=value.refs[r*cols+c];
        if (base.node<0) return join(value,name,true);
        const auto &src=nodes.at(base.node).outputs.at(base.output);
        if (src.shape.size()!=2 || base.index%src.shape[1]%word!=prefix ||
            base.index%src.shape[1]+n>src.shape[1])
          return join(value,name,true);
        for (I i=1;i<n;++i) {
          const auto v=value.refs[r*cols+c+i];
          if (v.node!=base.node || v.output!=base.output || v.index!=base.index+i) {
            n=i;
            break;
          }
        }
      }
      spans.push_back({c,prefix,n});
      c+=n;
    }
    OpenActivationWords current;
    std::vector<Tensor> bands;
    for (I r=0;r<rows;r+=word) {
      const I live=std::min(rows-r,word);
      const auto band=name+".r"+std::to_string(r);
      std::vector<Tensor> features;
      for (const auto span:spans) {
        Tensor aligned;
        aligned.dtype=value.dtype;
        V key;
        I valid=word;
        for (I i=0;i<live;++i) {
          const auto base=value.refs[(r+i)*cols+span.column];
          const auto &src=nodes.at(base.node).outputs.at(base.output);
          const I start=base.index-span.prefix;
          key.insert(key.end(),{base.node,base.output,start});
          valid=std::min(valid,src.shape[1]-start%src.shape[1]);
        }
        auto found=previous.find(key);
        Tensor opened;
        if (found!=previous.end()) {
          opened=found->second;
        } else {
          aligned.shape={live,valid};
          for (I i=0;i<live;++i) {
            const auto &src=nodes.at(key[3*i]).outputs.at(key[3*i+1]);
            aligned.refs.append(src.refs,key[3*i+2],valid);
          }
          // Independently readable panels and a trailing part for
          // the next word. Keep incomplete rectangles on the serial path.
          I panel=panels && !previous.empty() && live==word && valid==word && cols==word &&
              spans.size()==2 && span.column>0 && span.prefix==0 &&
              span.length%2==0 && span.column<span.length/2 ? span.length/2 : 0;
          // One slice pair per part allows each complete store to retire
          // before that part is read, while later parts are in flight.
          if(quarterFifoPanels && panel && panel%2==0 && span.column<=panel/2)
            panel/=2;
          opened=planarGatherTranspose(band+".open"+std::to_string(span.column),
                                       std::move(aligned),completeTokenWord?word:live,false,
                                       0,0,false,panel);
          nodes.back().fifoPanelRows=panel;
        }
        // Adjacent channel tiles can share the trailing source word. Limit
        // its lifetime to one neighbor and key it by every contributing row.
        if (span.column+span.length==cols && span.prefix+span.length<valid)
          current.emplace(std::move(key),opened);
        features.push_back(sliceRows(opened,span.prefix,span.length));
      }
      // The FIFO captures a full word, repeating the last live feature
      // for padding. A lane-wise consumer may use both row halves, then
      // discard those extra lanes before exposing the result.
      bands.push_back(planarGatherTranspose(band+".aligned",concat(features),
                                           completeFifoWord?word:cols,true));
    }
    previous=std::move(current);
    return bands.size()==1?bands.front():join(concat(bands),name,true);
  }
// Chunkwise mathematical decomposition before any physical
// layout or ICU schedule exists. This FP32 baseline uses generic vector
// multiply/reduce domains for matrix products; it is not an MXM fast path.
I deltaConstantId = 1000000;
Tensor deltaConstant(V shape, const std::vector<float> &values) {
  Tensor t;
  t.shape = std::move(shape); t.dtype = "f32"; t.constant = deltaConstantId++;
  t.data.resize(values.size() * sizeof(float));
  std::memcpy(t.data.data(), values.data(), t.data.size());
  return t;
}
Tensor deltaBroadcast(const Tensor &t, V shape) {
  if (t.shape == shape) return t;
  if ((t.shape[0] != 1 && t.shape[0] != shape[0]) ||
      (t.shape[1] != 1 && t.shape[1] != shape[1]))
    throw std::runtime_error("invalid chunkwise broadcast");
  V indices;
  for (I r=0; r<shape[0]; ++r)
    for (I c=0; c<shape[1]; ++c)
      indices.push_back((t.shape[0] == 1 ? 0 : r)*t.shape[1] +
                        (t.shape[1] == 1 ? 0 : c));
  return view(t, indices, shape);
}
Tensor deltaAlu(const std::string &name, Tensor a, Tensor b,
                const std::string &kind, bool reduce=false,
                const std::string &dtype="f32", bool fixed=false, bool requireFp32=false) {
  float scalar=0.f;
  if(b.external() && b.dtype=="f32" && b.size()==1 && b.data.size()==4)
    std::memcpy(&scalar,b.data.data(),4);
  const bool immediateOne=kind=="multiply" && scalar==1.f && b.external() && b.size()==1;
  b = deltaBroadcast(b, a.shape);
  Tensor output; output.shape = reduce ? V{a.shape[0],1} : a.shape;
  output.dtype = dtype;
  const auto strType = [&](const Tensor &t) {
    std::string s; llvm::raw_string_ostream os(s); type(&context,t).print(os); return s;
  };
  const auto at=strType(a), bt=strType(b), ot=strType(output);
  const std::string precision = requireFp32 ? ", ftlpu.vector_require_fp32" : "";
  if(immediateOne) {
    // Copies/casts do not need a full matrix of FP32 ones in SRAM. In large
    // batched GEMMs those otherwise become hundreds of isolated constants.
    const auto source="module { func.func @chunk(%a: "+at+") -> "+ot+
        (fixed?" attributes {ftlpu.vector_bf16_spill = true}":"")+
        " { %r = ftlpu.kernel.vector_alu %a, %a {kind = \"multiply\", use_immediate = true, "
        "immediate = 1.0 : f32, reduce = "+(reduce?"true":"false")+precision+"} : ("+at+", "+at+") -> "+ot+
        " return %r : "+ot+" } }";
    return add(name,source,{a},{output})[0];
  }
  auto source = "module { func.func @chunk(%a: " + at + ", %b: " + bt +
      ") -> " + ot + (fixed ? " attributes {ftlpu.vector_bf16_spill = true}" : "") +
      " { %r = ftlpu.kernel.vector_alu %a, %b {kind = \"" + kind +
      "\", use_immediate = false, immediate = 0.0 : f32, reduce = " +
      (reduce ? "true" : "false") + precision + "} : (" + at + ", " + bt + ") -> " + ot +
      " return %r : " + ot + " } }";
  return add(name, source, {a,b}, {output})[0];
}
Tensor deltaTranspose(const Tensor &a) {
  V indices;
  for (I c=0; c<a.shape[1]; ++c)
    for (I r=0; r<a.shape[0]; ++r) indices.push_back(r*a.shape[1]+c);
  return view(a,indices,{a.shape[1],a.shape[0]});
}
Tensor deltaProduct(const std::string &name, const Tensor &a, const Tensor &b) {
  const I m=a.shape[0], k=a.shape[1], n=b.shape[1];
  if (k != b.shape[0]) throw std::runtime_error("chunkwise matmul shape mismatch");
  // One scalar reduction row needs k physical words. Tile output columns
  // before rows when even a single complete N row exceeds SRAM; clamping
  // the row tile to one cannot make that oversized domain legal. Each output
  // keeps its full ordered K reduction, with no partial-sum precision change.
  const I columnsPerTile=target.memory().sram_depth_rows/k;
  if(columnsPerTile<=0)
    throw std::runtime_error("chunkwise reduction width exceeds scalar SRAM capacity");
  if(n>columnsPerTile) {
    std::vector<Tensor> columns;
    for(I first=0;first<n;first+=columnsPerTile)
      columns.push_back(deltaProduct(name+".columns"+std::to_string(first),a,
          sliceColumns(b,first,std::min(columnsPerTile,n-first))));
    return concat(columns,1);
  }
  std::vector<Tensor> parts;
  // Bound both the packed operands and the scalar reduction result homes.
  const I rows = std::max<I>(1,std::min<I>(8,
      target.memory().sram_depth_rows / (n*k)));
  for (I first=0; first<m; first+=rows) {
    const I count=std::min(rows,m-first);
    V lhs,rhs;
    for (I i=first; i<first+count; ++i)
      for (I j=0; j<n; ++j)
        for (I l=0; l<k; ++l) {
          lhs.push_back(i*k+l); rhs.push_back(l*n+j);
        }
    auto result = deltaAlu(name+".rows"+std::to_string(first),
        view(a,lhs,{count*n,k}),view(b,rhs,{count*n,k}),"multiply",true);
    // All K terms and the result stores finish inside this tile. The next
    // tile starts a fresh accumulator, so it can use a different iMEM image.
    nodes.back().function->setAttr("ftlpu.reduction_tile_drain",mlir::UnitAttr::get(&context));
    result.shape={count,n}; parts.push_back(std::move(result));
  }
  return concat(parts);
}
std::vector<Tensor> lowerTokenwiseDelta(const std::string &name,
    const std::vector<Tensor> &input, const std::vector<Tensor> &outputs,
    I heads, I kd, I vd) {
  if(input[0].dtype!="bf16" || kd%32 || vd%32)
    throw std::runtime_error("tokenwise streamed GDN requires BF16 and 32-aligned heads");
  const auto strType=[&](const Tensor &t) {
    std::string text;llvm::raw_string_ostream os(text);type(&context,t).print(os);return text;
  };
  // The semantic State ABI is [head*key,value]. Internally retain
  // [head*value,key] throughout the scan, matching the shared decode kernel.
  V order;
  for(I h=0;h<heads;++h)for(I v=0;v<vd;++v)for(I k=0;k<kd;++k)
    order.push_back((h*kd+k)*vd+v);
  Tensor state=view(input[5],order,{heads*vd,kd});
  // The recurrent state's semantic dtype determines its physical ingress.
  // FP32 state may not silently inherit a BF16 stream policy when this public
  // recurrence is selected as a resource fallback. Scope the fixed FP32 ports
  // to these nodes; unrelated graph operators keep their original policies.
  const auto previousPolicies=policies;
  const bool full=state.dtype=="f32";
  if(full) {
    mlir::NamedAttrList recurrencePolicies(policies);
    recurrencePolicies.set("ftlpu.vector_fp32_ingress",mlir::BoolAttr::get(&context,true));
    policies=recurrencePolicies.getDictionary(&context);
  }
  std::vector<Tensor> tokens;
  for(I t=0;t<input[0].shape[0];++t) {
    auto q=sliceRows(input[0],t,1),k=sliceRows(input[1],t,1),v=sliceRows(input[2],t,1);
    q.shape=k.shape={heads,kd};v.shape={heads,vd};
    // C4's FP32 LHS occupies bytes 8..11, aliasing its narrow RHS.
    // Widen only the small V vector so it can use the independent 12..15
    // port. State itself keeps its native producer home across all tokens.
    if(full) v=deltaAlu(name+".value_f32"+std::to_string(t),v,
        deltaConstant({1,1},{1.f}),"multiply",false,"f32",true);
    auto d=sliceRows(input[3],t,1),b=sliceRows(input[4],t,1);
    Tensor y; y.shape={heads,vd};y.dtype=state.dtype;
    const auto mt=strType(state),dt=strType(d),kt=strType(k),vt=strType(v),pt=strType(y);
    const auto results="("+mt+", "+pt+", "+pt+", "+mt+", "+pt+")";
    const auto source="module { func.func @step(%s: "+mt+", %d: "+dt+", %k: "+kt+
        ", %v: "+vt+", %b: "+dt+", %q: "+kt+") -> "+results+" { "
        "%scaled, %p, %delta, %updated, %y = ftlpu.kernel.scaled_matvec %s, %d, %k epilogue(%v, %b, %q) : ("+
        mt+", "+dt+", "+kt+", "+vt+", "+dt+", "+kt+") -> "+results+
        " return %scaled, %p, %delta, %updated, %y : "+mt+", "+pt+", "+pt+", "+mt+", "+pt+" } }";
    // Re-enter the generic grouped contraction planner to retain its capacity
    // tiling and the same emitter as batch-1 decode. No FU trace compression.
    auto r=lower(J{{"name",name+".token"+std::to_string(t)},{"kernel",source}},
        {state,d,k,v,b,q},{state,y,y,state,y});
    state=r[3];
    auto token=state.dtype=="bf16" ? r[4] :
        deltaAlu(name+".readout"+std::to_string(t),r[4],deltaConstant({1,1},{1.f}),
                 "multiply",false,"bf16",true);
    nodes.back().function->setAttr("ftlpu.imem_drain_after",mlir::UnitAttr::get(&context));
    token.shape={1,heads*vd};tokens.push_back(std::move(token));
  }
  order.clear();
  for(I h=0;h<heads;++h)for(I k=0;k<kd;++k)for(I v=0;v<vd;++v)
    order.push_back((h*vd+v)*kd+k);
  policies=previousPolicies;
  return {concat(tokens),view(state,order,outputs[1].shape)};
}
std::vector<Tensor> lowerChunkwiseDelta(const std::string &name,
    const std::vector<Tensor> &originalInput, const std::vector<Tensor> &outputs,
    I heads, I chunk) {
  auto input = originalInput;
  if (chunk != 32 || heads <= 0)
    throw std::runtime_error("chunkwise baseline currently requires chunk32");
  const I tokens=input[0].shape[0], kd=input[0].shape[1]/heads,
          vd=input[2].shape[1]/heads;
  if (tokens%chunk || kd%32 || vd%32)
    throw std::runtime_error("chunkwise baseline requires complete chunks and 32-aligned heads");
  const auto one=deltaConstant({1,1},{1.0f});
  // Bind each external tensor once. Subsequent matrix views are SRAM
  // operands, not duplicated immutable uploads of expanded broadcasts.
  for (size_t i=0; i<input.size(); ++i)
    input[i]=deltaAlu(name+".ingress"+std::to_string(i),input[i],one,
                      "multiply",false,input[i].dtype);
  std::vector<Tensor> headOutputs,headStates;
  for (I h=0; h<heads; ++h) {
    Tensor state=sliceRows(input[5],h*kd,kd);
    std::vector<Tensor> chunks;
    for (I start=0; start<tokens; start+=chunk) {
      const auto prefix=name+".head"+std::to_string(h)+".chunk"+std::to_string(start);
      const auto q=sliceColumns(sliceRows(input[0],start,chunk),h*kd,kd);
      const auto k=sliceColumns(sliceRows(input[1],start,chunk),h*kd,kd);
      const auto v=sliceColumns(sliceRows(input[2],start,chunk),h*vd,vd);
      const auto decay=sliceColumns(sliceRows(input[3],start,chunk),h,1);
      const auto beta=sliceColumns(sliceRows(input[4],start,chunk),h,1);
      // The first word is an entire R row for both matrix consumers.
      // Gamma shares the recurrence but occupies its own word, so reading
      // R never shifts channels across a packed-word boundary.
      const I gammaColumn=chunk;
      const I width=2*chunk;
      std::vector<float> seed(width,0); seed[gammaColumn]=1;
      Tensor row=deltaConstant({1,width},seed);
      std::vector<Tensor> decayRows;
      for (I i=0; i<chunk; ++i) {
        row=deltaAlu(prefix+".decay.mul"+std::to_string(i),row,sliceRows(decay,i,1),"multiply");
        std::vector<float> unit(width,0); unit[i]=1;
        row=deltaAlu(prefix+".decay.diag"+std::to_string(i),row,deltaConstant({1,width},unit),"add");
        decayRows.push_back(row);
      }
      const auto allDecay=concat(decayRows);
      const auto gamma=sliceColumns(allDecay,gammaColumn,1);
      const auto r=sliceColumns(allDecay,0,chunk);
      auto gram=deltaProduct(prefix+".KKt",k,deltaTranspose(k));
      auto l=deltaAlu(prefix+".gram_decay",gram,r,"multiply");
      l=deltaAlu(prefix+".gram_beta",l,beta,"multiply");
      // Forward substitution reads only strictly lower entries of L.
      auto history=deltaProduct(prefix+".KS",k,state);
      history=deltaAlu(prefix+".history_decay",history,gamma,"multiply");
      auto rhs=deltaAlu(prefix+".rhs_subtract",v,history,"subtract");
      rhs=deltaAlu(prefix+".rhs_beta",rhs,beta,"multiply");
      std::vector<Tensor> solved;
      for (I i=0; i<chunk; ++i) {
        auto di=sliceRows(rhs,0,1); solved.push_back(di);
        const I remaining=chunk-i-1;
        if (!remaining) break;
        auto column=sliceColumns(sliceRows(l,i+1,remaining),i,1);
        auto correction=deltaAlu(prefix+".solve.mul"+std::to_string(i),
            deltaBroadcast(di,{remaining,vd}),column,"multiply");
        rhs=deltaAlu(prefix+".solve.sub"+std::to_string(i),
            sliceRows(rhs,1,remaining),correction,"subtract");
      }
      const auto d=concat(solved);
      auto attention=deltaProduct(prefix+".QKt",q,deltaTranspose(k));
      attention=deltaAlu(prefix+".causal_decay",attention,r,"multiply");
      auto output=deltaProduct(prefix+".local_output",attention,d);
      auto prior=deltaProduct(prefix+".QS",q,state);
      prior=deltaAlu(prefix+".output_decay",prior,gamma,"multiply");
      output=deltaAlu(prefix+".output_add",output,prior,"add");
      chunks.push_back(deltaAlu(prefix+".output_cast",output,one,"multiply",false,outputs[0].dtype));
      auto lastR=deltaTranspose(sliceRows(r,chunk-1,1));
      auto scaledD=deltaAlu(prefix+".state_delta_decay",d,lastR,"multiply");
      auto update=deltaProduct(prefix+".state_product",deltaTranspose(k),scaledD);
      state=deltaAlu(prefix+".state_decay",state,sliceRows(gamma,chunk-1,1),"multiply");
      state=deltaAlu(prefix+".state_add",state,update,"add");
    }
    headOutputs.push_back(concat(chunks)); headStates.push_back(state);
  }
  return {concat(headOutputs,1),concat(headStates)};
}


  // Standalone batched activation GEMM, distinct from the closed dense
  // attention matcher. Batch entries are independent matrices (decode
  // requests or KV groups). Tile selection and padding live here, not in
  // the model adapter. Reuse the raw-macro BF16 MXM / FP32 accumulation path.
  using ActivationLhsTiles=std::map<std::array<I,4>,Tensor>;
  // The prepared RHS is independent of the LHS row tile. Keep this cache
  // local to a fixed logical RHS (for example Q across Flash KV blocks),
  // rather than retaining an MXM context across unrelated ICU programs.
  // Normal tensor references keep every cached tile live in the SRAM plan.
  struct ActivationRhsTiles {
    bool initialized=false, transpose=false, nativeBf16=false;
    Tensor source;
    std::map<I,Tensor> joinedRows;
    std::map<std::array<I,2>,Tensor> prepared;
    std::map<I,ActivationRhsTiles> columns;
    bool matches(const Tensor &rhs, bool transposeRhs, bool native) const {
      if (!initialized || transpose != transposeRhs || nativeBf16 != native ||
          source.shape != rhs.shape || source.dtype != rhs.dtype ||
          source.constant != rhs.constant || source.sourceOffset != rhs.sourceOffset ||
          source.sourceContiguous != rhs.sourceContiguous || source.sourceView != rhs.sourceView
          || source.refs.size() != rhs.refs.size())
        return false;
      return std::equal(source.refs.begin(), source.refs.end(), rhs.refs.begin(),
          [](const Ref &left, const Ref &right) {
            return left.node == right.node && left.output == right.output && left.index == right.index;
          }) && (!rhs.external() || source.data == rhs.data);
    }
  };
  bool retainNativeRhs = false;
  I nativeRhsReuses = 0;
  ActivationRhsTiles recentNativeRhs;

  bool canRetainNativeRhs(const Tensor &lhs, const Tensor &rhs, bool transpose) const {
    if (!retainNativeRhs || transpose || lhs.shape.size() != 3 || lhs.shape[1] > 32 ||
        rhs.shape.size() != 3 || rhs.dtype != "bf16" || rhs.external() || rhs.refs.empty())
      return false;
    // Limit the live mirrored tiles to one BF16 slice-pair/bank worth of
    // rows per hemisphere. Include the duplicated last head of an odd batch.
    const I headPairs = (rhs.shape[0] + 1) / 2;
    const I elements = 2 * headPairs * rhs.shape[1] * rhs.shape[2];
    if (elements > target.memory().sram_depth_rows * target.memory().bytes_per_word)
      return false;
    const auto producer = rhs.refs.front();
    return nodes[producer.node].outputs[producer.output].dtype == "f32" &&
        llvm::all_of(rhs.refs, [&](const Ref &ref) {
          return ref.node == producer.node && ref.output == producer.output;
        });
  }
  // Transpose each independent K32 x N32 tile, keeping both the head
  // and the output block in place. The permutation is its own inverse.
  Tensor columnWords32(const Tensor &matrix) {
    const I n=matrix.shape[1];
    V order;
    order.reserve(matrix.size());
    for(I row=0;row<matrix.shape[0];++row)for(I col=0;col<n;++col)
      order.push_back((row/32*32+col%32)*n+col/32*32+row%32);
    return view(matrix,order,matrix.shape);
  }
  // Transpose each matrix in a pair without exchanging the two owners.
  // Applying the inverse view after placement preserves the logical RHS
  // while exposing contiguous K words for the native MXM shift register.
  Tensor pairedMatrixTranspose(const Tensor &matrix) {
    const I rows=matrix.shape[0]/2, cols=matrix.shape[1];
    V order;order.reserve(matrix.size());
    for(I side=0;side<2;++side)for(I col=0;col<cols;++col)
      for(I row=0;row<rows;++row)order.push_back((side*rows+row)*cols+col);
    return view(matrix,order,{2*cols,rows});
  }
  Tensor prepareBf16(Tensor value,const std::string &label,bool matrixLhs=false) {
    // Reuse an exact producer matrix. More complex views are assembled
    // with MEM/SXM only, without expanding BF16 into four FP32 planes and
    // then immediately reading only its original upper two planes.
    bool identity=!value.external() && !value.refs.empty();
    if(identity) {
      const auto first=value.refs.front();
      identity=nodes[first.node].outputs[first.output].shape==value.shape;
      for(I i=0;identity && i<value.size();++i)
        identity=value.refs[i].node==first.node && value.refs[i].output==first.output && value.refs[i].index==i;
    }
    if(identity)return value;
    auto result=join(std::move(value),label,true);
    nodes.back().matmulLhsJoin=matrixLhs;
    nodes.back().pairedMatrixRows=true;
    return result;
  }
  bool supportsResidentColumns(I columns) const {
    const auto &fu=target.throughput();
    return columns==fu.mxm_rows && columns==target.memory().bytes_per_word &&
           fu.mxms_per_hemisphere==1 && fu.mxm_weight_buffers>=2 &&
           target.supports_mxm_weight_activation_overlap();
  }
  Tensor lowerActivationBatchMatmul(const std::string &name,
      const Tensor &a, Tensor b, const Tensor &output, bool transpose,
      ActivationLhsTiles *sharedLhs=nullptr, ActivationRhsTiles *sharedRhs=nullptr,
      bool nativeBf16=false, bool drainReduction=false, bool retainKAccumulator=false,
      bool roundFinalTile=false) {
    const I batches=a.shape[0], m=a.shape[1], k=a.shape[2];
    const I n=transpose?b.shape[1]:b.shape[2];
    const auto wide=policies.getAs<mlir::BoolAttr>("ftlpu.sxm_wide");
    if(!wide || !wide.getValue() || k%32 || n%32 ||
       a.dtype!="bf16" || b.dtype!="bf16")
      throw std::runtime_error("activation batch matmul needs wide SXM, BF16 operands and 32-aligned K/N");
    if(sharedRhs) {
      if(!sharedRhs->initialized) {
        sharedRhs->initialized=true;sharedRhs->transpose=transpose;
        sharedRhs->nativeBf16=nativeBf16;sharedRhs->source=b;
      } else if (!sharedRhs->matches(b, transpose, nativeBf16))
        throw std::runtime_error("activation RHS cache requires an unchanged logical tensor and orientation");
    }
    // Producer homes can share a MEM ICU at disjoint rows. Bound each
    // uninterrupted read domain below the SXM-to-activation pipeline lead;
    // otherwise RHS prefetch and repeated LHS reads would interleave macros.
    const bool streamTransposed = nativeBf16 && transpose && k>32 &&
        target.throughput().mxm_weight_buffers>=2 && target.supports_mxm_weight_activation_overlap();
    // A complete weight column word feeds IW for one K32. Keep N32
    // per contraction to stream all K waves through one accumulator block.
    const I columnTile=streamTransposed?32:64;
    if(n>columnTile) {
      std::vector<Tensor> columns;
      // Shared mirrored RHS columns already stay live for later contractions.
      // Expose independent joins before the first LHS preparation so that
      // the region scheduler may overlap them with earlier compute. Only
      // dependency edges change here, not addresses or cycle assignments.
      const auto resident=policies.getAs<mlir::BoolAttr>("ftlpu.vxm_output_each");
      const bool prepareShared=resident && resident.getValue() && sharedRhs &&
          streamTransposed && batches==2 && !b.external() && b.refs.producers().size()>1 &&
          llvm::all_of(b.refs.producers(),[&](auto key) {
            return key.first>=0 && nodes[key.first].mirroredJoin && nodes[key.first].pairedMatrixRows;
          });
      const auto columnView=[&](I first) {
        const I count=std::min(columnTile,n-first);V indices;
        for(I batch=0;batch<batches;++batch)
          if(transpose)for(I c=0;c<count;++c)for(I r=0;r<k;++r)
            indices.push_back((batch*n+first+c)*k+r);
          else for(I r=0;r<k;++r)for(I c=0;c<count;++c)
            indices.push_back((batch*k+r)*n+first+c);
        return view(b,indices,transpose?V{batches,count,k}:V{batches,k,count});
      };
      if(prepareShared && sharedRhs->columns.empty()) {
        for(I first=0;first<n;first+=columnTile) {
          auto &tile=sharedRhs->columns[first];
          tile.source=columnView(first);
          auto rows=tile.source;
          rows.shape={batches*columnTile,k};
          auto prepared=join(std::move(rows),name+".col"+std::to_string(first)+".rhs_rows0",true);
          nodes.back().pairedMatrixRows=true;
          prepared.shape=tile.source.shape;
          tile.joinedRows.emplace(0,std::move(prepared));
          tile.transpose=transpose;
          tile.nativeBf16=nativeBf16;
          tile.initialized=true;
        }
      }
      for(I first=0;first<n;first+=columnTile) {
        const I count=std::min(columnTile,n-first);
        auto out=output;out.shape={batches,m,count};
        auto part=lowerActivationBatchMatmul(name+".col"+std::to_string(first),a,
            prepareShared?sharedRhs->columns.at(first).source:columnView(first),out,transpose,sharedLhs,
            sharedRhs?&sharedRhs->columns[first]:nullptr,nativeBf16,drainReduction,retainKAccumulator,roundFinalTile);
        part.shape={batches*m,count};columns.push_back(std::move(part));
      }
      auto result=concat(columns,1);result.shape=output.shape;return result;
    }
    const auto strType=[&](const Tensor &t) {
      std::string s;llvm::raw_string_ostream os(s);type(&context,t).print(os);return s;
    };
    std::vector<Tensor> batchResults;
    for(I first=0;first<batches;first+=2) {
      Tensor rhsSource=b;
      // Establish matrix rows before transposing an indexed producer view
      // (e.g. heads cut out of one flat projection row). The prepared RHS
      // cache retains this geometry across KV tiles as well as its BF16 tiles.
      // The two row halves of an ingress pair already live next to their
      // consuming MXMs. Keep the view intact for the IW column planner.
      const bool partitionRows=streamTransposed && !b.external() && !b.refs.empty() && b.refs.front().node>=0 &&
          nodes[b.refs.front().node].partitionQueryIngress && llvm::all_of(b.refs,[&](Ref ref) {
            return ref.node==b.refs.front().node;
          });
      // Keep an external transposed RHS in its original [N,K] rows too.
      // This lets Plan select the same column-word handoff as for a producer
      // inside the graph, without first staging a [K,N] transpose.
      const bool joinedRhs=transpose && (!b.external() || streamTransposed) && !partitionRows;
      if(joinedRhs) {
        // Assemble complete KV rows for just this mirrored matrix pair.
        // Larger batches must not demand one monolithic SRAM allocation.
        if(sharedRhs && sharedRhs->joinedRows.count(first)) rhsSource=sharedRhs->joinedRows.at(first);
        else {
          V indices;
          for(I side=0;side<2;++side)for(I j=0;j<n*k;++j)
            indices.push_back(std::min(first+side,batches-1)*n*k+j);
          rhsSource=join(view(b,indices,{2*n,k}),name+".rhs_rows"+std::to_string(first),streamTransposed);
          nodes.back().pairedMatrixRows=streamTransposed;
          rhsSource.shape={2,n,k};
          if(sharedRhs)sharedRhs->joinedRows.emplace(first,rhsSource);
        }
      }
      std::vector<std::vector<Tensor>> rows(2);
      for(I row=0;row<m;row+=32) {
        const I live=std::min<I>(32,m-row);
        Tensor sum;
        // Bound a native K contraction by the two mirrored operand homes.
        // This is a logical tile choice before layout/schedule emission.
        const bool streamContraction = nativeBf16 && n == 32 &&
            (streamTransposed || (retainKAccumulator && !transpose && !sharedLhs && !sharedRhs));
        const bool residentColumns=streamContraction && !transpose && batches==2 &&
            policies.get("ftlpu.vxm_rne_boundaries") && output.dtype=="f32" &&
            supportsResidentColumns(n);
        const I reductionTile=streamContraction?
            std::max<I>(32,target.memory().words_per_bank/4/32*32):32;
        for(I reduction=0;reduction<k;reduction+=reductionTile) {
          const I reductionCount=std::min(reductionTile,k-reduction);
          V ai,bi;
          for(I side=0;side<2;++side) {
            const I batch=std::min(first+side,batches-1);
            for(I r=0;r<32;++r)for(I c=0;c<reductionCount;++c)
              ai.push_back((batch*m+row+std::min(r,live-1))*k+reduction+c);
            if(residentColumns) {
              for(I c=0;c<n;++c)for(I r=0;r<reductionCount;++r)
                bi.push_back((batch*k+reduction+r)*n+c);
            } else for(I r=0;r<reductionCount;++r)for(I c=0;c<n;++c)
              bi.push_back(transpose?((joinedRhs?side:batch)*n+c)*k+reduction+r:
                  (batch*k+reduction+r)*n+c);
          }
          const auto prefix=name+".batch"+std::to_string(first)+".row"+
              std::to_string(row)+".k"+std::to_string(reduction);
          // Every output-column tile consumes exactly the same activation.
          // A caller may retain its prepared LHS across these GEMMs. The
          // cache belongs to one contraction (a and its orientation fixed).
          const std::array<I,4> lhsKey{first,row,reduction,reductionCount};
          Tensor lhs;
          if(sharedLhs && sharedLhs->count(lhsKey)) lhs=sharedLhs->at(lhsKey);
          else {
            lhs=nativeBf16?prepareBf16(view(a,ai,{64,reductionCount}),prefix+".lhs",true):
                deltaAlu(prefix+".lhs",view(a,ai,{64,32}),
                    deltaConstant({1,1},{1.f}),"multiply",false,"f32",true);
            if(sharedLhs)sharedLhs->emplace(lhsKey,lhs);
          }
          if(lhs.dtype!=(nativeBf16?"bf16":"f32"))
            throw std::runtime_error("activation LHS cache uses a different storage format");
          const std::array<I,2> rhsKey{first,reduction};
          Tensor rhs;
          if(sharedRhs && sharedRhs->prepared.count(rhsKey)) rhs=sharedRhs->prepared.at(rhsKey);
          else {
              const auto nativeRhs=view(rhsSource,bi,residentColumns?V{2*n,reductionCount}:V{2*reductionCount,n});
              // Let the memory planner read K32-aligned runs from their live
              // producer homes. It falls back to materialization if the
              // queue, precision or word-contiguity contract cannot be met.
              // SXM outputs have one-cycle skew. Native MXM ingress needs
              // three. Keep column words in a shared producer home, then
              // let the existing Plan contract bind a delay3 read.
              if(residentColumns) {
                auto columns=prepareBf16(nativeRhs,prefix+".rhs_columns");
                rhs=pairedMatrixTranspose(columns);
              } else if(nativeBf16 && !transpose && k==32 && batches==2 && m==32 &&
                 output.dtype=="f32" && target.throughput().mxms_per_hemisphere==1 &&
                 target.memory().bytes_per_word==32 && (nativeRhs.external() || nativeRhs.refs.producers().size()==1)) {
                auto columns=prepareBf16(columnWords32(nativeRhs),prefix+".rhs_columns");
                rhs=columnWords32(columns);
              } else rhs=streamContraction && reductionCount>32 && !rhsSource.external()?nativeRhs:
                  nativeBf16?prepareBf16(nativeRhs,prefix+".rhs"):
                deltaAlu(prefix+".rhs",view(rhsSource,bi,{64,n}),
                    deltaConstant({1,1},{1.f}),"multiply",false,"f32",true);
            if(sharedRhs)sharedRhs->prepared.emplace(rhsKey,rhs);
          }
          Tensor tile;tile.shape={64,n};tile.dtype="f32";
          // The backend rounds only the final FP32 accumulator read. No
          // rounding of partial sums and no extra vector conversion.
          if(roundFinalTile && streamTransposed && streamContraction && k>32 &&
             reductionCount==k && output.dtype=="bf16") tile.dtype="bf16";
          const auto at=strType(lhs),bt=strType(rhs),ot=strType(tile);
          if(nativeBf16 && reduction && !residentColumns) {
            // Keep the same 32-element FP32 partial sums and add order. The
            // new product goes directly from MXM to VXM, while the earlier
            // sum arrives on the other fixed FP32 input. The memory plan
            // may keep its native hemisphere ownership and select matching
            // logical halves from mirrored matrix operands.
            auto prior=sum;
            const bool cast=output.dtype=="bf16" && reduction+reductionCount==k;
            auto result=tile;if(cast)result.dtype="bf16";
            const auto resultType=strType(result);
            const std::string epilogue=cast?
                " %result = ftlpu.kernel.vector_alu %sum, %sum {kind = \"multiply\", "
                "use_immediate = true, immediate = 1.0 : f32, reduce = false} : ("+ot+", "+ot+") -> "+resultType:
                "";
            const auto source="module { func.func @stage(%a: "+at+", %b: "+bt+", %prior: "+ot+
                ") -> "+resultType+" attributes {ftlpu.vector_independent_ports = true} { "
                "%product = ftlpu.kernel.vector_alu %a, %b {kind = \"head_matmul\", "
                "mxm_precision = \"bf16\", use_immediate = false, immediate = 0.0 : f32, "
                "reduce = false} : ("+at+", "+bt+") -> "+ot+
                " %sum = ftlpu.kernel.vector_alu %product, %prior {kind = \"add\", "
                "use_immediate = false, immediate = 0.0 : f32, reduce = false} : ("+ot+", "+ot+") -> "+ot+
                epilogue+" return "+(cast?"%result":"%sum")+" : "+resultType+" } }";
            sum=add(prefix,source,{lhs,rhs,prior},{result})[0];
            // Long contractions can refill finite iMEM at materialized FP32
            // partial-sum boundaries. No active MXM accumulator spans a refill.
            if(drainReduction) {
              nodes.back().function->setAttr("ftlpu.imem_drain_after",mlir::UnitAttr::get(&context));
              nodes.back().function->setAttr("ftlpu.tight_serial_schedule",mlir::UnitAttr::get(&context));
            }
            continue;
          }
          const auto source="module { func.func @stage(%a: "+at+", %b: "+bt+
              ") -> "+ot+(nativeBf16?" attributes {ftlpu.vector_independent_ports = true}":"")+
              " { %r = ftlpu.kernel.vector_alu %a, %b {kind = \"head_matmul\", "
              "mxm_precision = \"bf16\", use_immediate = false, immediate = 0.0 : f32, "
              "reduce = false} : ("+at+", "+bt+") -> "+ot+" return %r : "+ot+" } }";
          auto product=add(prefix,source,{lhs,rhs},{tile})[0];
          // Keep the MXM program closed at the page boundary. The native
          // VXM consumes the two FP32 drains in the original K order.
          if (!reduction) sum=product;
          else if (residentColumns) sum=planarAlu(prefix+".accumulate",sum,product,"add");
          else sum=deltaAlu(prefix+".accumulate",sum,product,"add",false,"f32",true);
          if(drainReduction) {
            nodes.back().function->setAttr("ftlpu.imem_drain_after",mlir::UnitAttr::get(&context));
            nodes.back().function->setAttr("ftlpu.tight_serial_schedule",mlir::UnitAttr::get(&context));
          }
        }
        if(sum.dtype!=output.dtype)sum=deltaAlu(name+".cast",sum,
            deltaConstant({1,1},{1.f}),"multiply",false,output.dtype,true);
        // All tile results are in SRAM at this boundary. Large independent
        // batches can reload finite VXM/SXM iMEM without retaining an active
        // FU context across the reload.
        if(batches>8)
          nodes.back().function->setAttr("ftlpu.imem_drain_after",mlir::UnitAttr::get(&context));
        for(I side=0;side<2 && first+side<batches;++side)
          rows[side].push_back(sliceRows(sum,side*32,live));
      }
      for(I side=0;side<2 && first+side<batches;++side)
        batchResults.push_back(concat(rows[side]));
    }
    auto result=concat(batchResults);result.shape=output.shape;return result;
  }

  // A word of BF16 probabilities contains one key's 32 independent query
  // rows. Wide SXM transposes one full tile per group for MXM activation;
  // all V column tiles then reuse the same converted LHS. Padding query
  // rows are simply discarded after PV; the reduction still visits key
  // positions in their original order with the original BF16 operands.
  Tensor lowerTimeMajorProbabilityValue(const std::string &name, Tensor pT,
      const Tensor &value, I live, const Tensor &out, ActivationRhsTiles *sharedValue=nullptr,
      bool reverseGroupPlacement=false) {
    const I tile=target.throughput().mxm_rows;
    if(tile!=32 || live<=0 || live>tile || pT.dtype!="bf16" || value.dtype!="bf16" ||
       out.dtype!="f32" || (pT.shape!=V{2,tile,tile} && pT.shape!=V{2*tile,tile}) ||
       value.shape.size()!=3 || value.shape[0]!=2 || value.shape[1]!=tile ||
       value.shape[2]<=0 || value.shape[2]%tile || out.shape!=V{2,live,value.shape[2]})
      throw std::runtime_error("PV requires two key-major BF16 probability tiles and aligned V");
    const I width=value.shape[2];
    pT.shape={2*tile,tile};
    if(!pT.external() && I(pT.refs.size())!=pT.size())
      throw std::runtime_error("PV expects initialized probability words, including masked zero rows");
    // Full live tiles from [keys, 2*32] can transpose directly, including
    // when the two groups occupy different column words of one producer.
    // A partial KV tile may instead consist of short source runs mixed
    // with shared zero words. First assemble those whole words into a real
    // 32x32 tile so the wide-SXM transpose never reads uninitialized rows.
    bool direct=I(pT.refs.size())==pT.size();
    for(I side=0;direct && side<2;++side) {
      const auto ref=pT.refs[side*tile*tile];
      const auto &shape=nodes[ref.node].outputs[ref.output].shape;
      direct=shape.size()==2 && shape[1]>=tile && shape[1]%tile==0 && ref.index%shape[1]%tile==0 &&
          ref.index/shape[1]+tile<=shape[0];
      for(I k=0;direct && k<tile;++k)for(I q=0;direct && q<tile;++q) {
        const auto r=pT.refs[(side*tile+k)*tile+q];
        direct=r.node==ref.node && r.output==ref.output && r.index==ref.index+k*shape[1]+q;
      }
    }
    if(!direct)pT=join(pT,name+".padded_key_rows");
    V order;
    for(I side=0;side<2;++side)for(I q=0;q<tile;++q)for(I k=0;k<tile;++k)
      order.push_back(((reverseGroupPlacement?1-side:side)*tile+k)*tile+q);
    auto transposed=view(pT,order,{2,tile,tile});
    auto values=value;
    if(reverseGroupPlacement) {
      auto valueOrder=range(tile*width,tile*width);
      auto first=range(tile*width);
      valueOrder.insert(valueOrder.end(),first.begin(),first.end());
      values=view(value,valueOrder,value.shape);
    }
    auto padded=out;padded.shape={2,tile,width};
    ActivationLhsTiles sharedLhs;
    auto result=lowerActivationBatchMatmul(name,transposed,values,padded,false,&sharedLhs,sharedValue,true);
    order.clear();
    for(I side=0;side<2;++side)for(I q=0;q<live;++q)for(I d=0;d<width;++d)
      order.push_back(((reverseGroupPlacement?1-side:side)*tile+q)*width+d);
    return view(result,order,out.shape);
  }
  #include "FlashTileLowering.inc"
  #include "FlashAttentionLowering.inc"
  #include "DenseAttentionLowering.inc"
  #include "ProjectionGraphLowering.inc"
  #include "PlanarFeatureRows.inc"
  #include "PlanarRmsNormLowering.inc"
  #include "RotaryGraphLowering.inc"
  #include "GridRotaryNormLowering.inc"
  #include "PlanarAttentionGraphLowering.inc"
  #include "PointwiseGraphLowering.inc"
void pairResidentColumns(Node &node,I reader,bool mirror) {
  node.pairedColumnReader=reader;
  node.replicateColumns=mirror;
  node.function->setAttr("ftlpu.paired_column_reader",mlir::IntegerAttr::get(
      mlir::IntegerType::get(&context,64),reader));
}

bool matchesWordPrefix(const Tensor &part,const Tensor &whole,I word) const {
  if(part.external() || whole.external() || part.shape.size()!=2 ||
     part.shape[0]!=word || part.shape[1]<=0 || part.shape[1]>word ||
     whole.shape!=V{word,word} || I(part.refs.size())!=part.size() ||
     I(whole.refs.size())!=whole.size())return false;
  for(I row=0;row<word;++row)for(I col=0;col<part.shape[1];++col) {
    const auto u=part.refs.at(row*part.shape[1]+col);
    const auto v=whole.refs.at(row*word+col);
    if(u.node!=v.node || u.output!=v.output || u.index!=v.index)return false;
  }
  return true;
}

// Recover complete internal words only when the two logical inputs are
// exact column prefixes. The unused product lanes never enter a reduction:
// crop before exposing the result so the normal K-tail FIFO still fills it.
bool pairedProductTail(Tensor &a,Tensor &b,I word) {
  if(a.external() || b.external() || a.shape!=b.shape ||
     a.shape.size()!=2 || a.shape[0]!=word || a.shape[1]<=0 || a.shape[1]>=word ||
     a.refs.empty() || b.refs.empty() || word%2)return false;
  const auto l=a.refs.front(),r=b.refs.front();
  if(l.node<0 || r.node<0 || l.index || r.index<0 || r.index%word)return false;
  auto &gate=nodes.at(l.node),&up=nodes.at(r.node);
  const auto &x=gate.outputs.at(l.output),&y=up.outputs.at(r.output);
  if(!gate.replicateColumns || gate.pairedColumnReader<0 ||
     x.shape!=V{word/2,2*word} || x.dtype!="bf16" ||
     !up.function || !llvm::hasSingleElement(up.function.getOps<fc::tensor::ProjectionTaskOp>()) ||
     y.shape.size()!=2 || y.shape[0]!=word || y.dtype!="bf16" ||
     r.index+word>y.shape[1] || y.shape[1]%word)return false;
  auto gateRows=concat({sliceColumns(x,0,word),sliceColumns(x,word,word)});
  auto upRows=sliceColumns(y,r.index,word);
  if(!matchesWordPrefix(a,gateRows,word) || !matchesWordPrefix(b,upRows,word))return false;
  a=std::move(gateRows);
  b=std::move(upRows);
  return true;
}

// Keep the last partial N word private to pointwise page sums. A pair
// represents the first and second halves of M, not two different K groups.
// All live elements must still name their original row, column and writer.
std::optional<Tensor> pageSumRows(const Tensor &value,I word) {
  if(value.external() || value.dtype!="f32" || value.refs.empty())return std::nullopt;
  const auto ref=value.refs.front();
  if(ref.node<0 || ref.output || ref.index<0 || ref.index%word)return std::nullopt;
  auto &writer=nodes.at(ref.node);
  if(writer.outputs.size()!=1)return std::nullopt;
  const auto &y=writer.outputs.front();
  if(y.dtype!="f32")return std::nullopt;
  if(writer.projectionPageSum && writer.pairedColumnReader>=0 &&
      writer.replicateColumns && !ref.index && y.shape==V{word/2,2*word}) {
    auto rows=concat({sliceColumns(y,0,word),sliceColumns(y,word,word)});
    if(matchesWordPrefix(value,rows,word))return y;
  } else if(writer.function && y.shape==V{word,2*word} && ref.index<=word &&
            llvm::hasSingleElement(writer.function.getOps<fc::tensor::ProjectionTaskOp>())) {
    auto rows=sliceColumns(y,ref.index,word);
    if(matchesWordPrefix(value,rows,word))return pairedRowView(rows);
  }
  return std::nullopt;
}

Tensor pairedRowView(const Tensor &value) {
  const I n=value.shape[0]/2;
  return concat({sliceRows(value,0,n),sliceRows(value,n,n)},1);
}


#include "MhcGraphLowering.inc"
  #include "LayerNormGraphLowering.inc"
  #include "WideAttentionLowering.inc"
  I gatherFrameBudget=2;
  #include "VideoBoundaryLowering.inc"
  #include "EngramGraphLowering.inc"
  #include "CsaCompressorGraphLowering.inc"
  #include "IndexerGraphLowering.inc"

  std::vector<Tensor> lower(const J &j, std::vector<Tensor> input,
                            std::vector<Tensor> outputs, bool privateProjectionInput=false,
                            bool narrowFinalPageSum=false) {
    auto source = j.getString("kernel")->str(),
         name = j.getString("name")->str();
    auto parsed = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
    if (!parsed) throw std::runtime_error("invalid kernel subgraph: " + name);
    auto parsedFunction = *parsed->getOps<mlir::func::FuncOp>().begin();
    if (privateProjectionInput && !input.empty() && input[0].dtype=="bf16" &&
        outputs.size()==1 && outputs[0].dtype=="bf16" && input[0].shape==outputs[0].shape &&
        parsedFunction.front().getOperations().size()==2) {
      auto cast=llvm::dyn_cast<fc::kernel::VectorAluOp>(parsedFunction.front().front());
      if (cast && cast.getKind()=="cast" && cast.getUseImmediate() && !cast.getReduce() &&
          cast.getLhs()==parsedFunction.getArgument(0))
        return {std::move(input[0])};
    }
    // A private W8 projection's last FP32 sum already crosses the VXM
    // output packer. Select BF16 there, after the last add on each band.
    // Earlier K-page sums and externally visible FP32 results stay FP32.
    if (privateProjectionInput && parsedFunction.front().getOperations().size()==2 &&
        outputs.size()==1 && outputs[0].dtype=="bf16" && !input.empty() &&
        input[0].dtype=="f32" && input[0].shape==outputs[0].shape) {
      auto cast=llvm::dyn_cast<fc::kernel::VectorAluOp>(parsedFunction.front().front());
      const auto producers=input[0].refs.producers();
      if (cast && cast.getKind()=="cast" && cast.getUseImmediate() && !cast.getReduce() &&
          cast.getLhs()==parsedFunction.getArgument(0) && !producers.empty() &&
          llvm::all_of(producers,[&](Key key){return key.first>=0 && nodes[key.first].pairedPageSum;})) {
        std::set<I> bands;
        for (auto key:producers) bands.insert(key.first);
        // A region can return a view that is also read by another operation
        // inside it. That internal consumer still needs the FP32 words.
        bool internalRead=false;
        for (I i=*bands.begin()+1;!internalRead && i<I(nodes.size());++i)
          for (const auto &arg:nodes[i].inputs)
            if (llvm::any_of(arg.refs.producers(),[&](Key k){return bands.count(k.first)!=0;})) {
              internalRead=true;
              break;
            }
        if (!internalRead) {
          for (I i:bands) for (auto &out:nodes[i].outputs) out.dtype="bf16";
          input[0].dtype="bf16";
          return {std::move(input[0])};
        }
      }
    }
    if (auto video=causalVideoProjection(name,parsedFunction,input)) return std::move(*video);
    if (parsedFunction.front().getOperations().size()==2 && input.size()==2 && outputs.size()==2)
      if (auto op=llvm::dyn_cast<fc::kernel::CausalVideoWindowsOp>(parsedFunction.front().front()))
        return causalVideoWindows(name,input[0],input[1],outputs,op.getKernel());
    if (parsedFunction.front().getOperations().size()==2 && input.size()==1 && outputs.size()==1) {
      auto &operation=parsedFunction.front().front();
      if(auto rows=llvm::dyn_cast<fc::kernel::SliceRowsOp>(operation)) {
        const auto &x=input[0], &y=outputs[0];
        const I offset=rows.getOffset();
        if(x.shape.size()!=2 || y.shape.size()!=2 || x.shape[1]!=y.shape[1] ||
           x.dtype!=y.dtype || offset<0 || y.shape[0]<=0 || offset>x.shape[0]-y.shape[0])
          throw std::runtime_error("invalid matrix row slice");
        return {sliceRows(x,offset,y.shape[0])};
      }
      if(auto patches=llvm::dyn_cast<fc::kernel::VideoPatchesOp>(operation))
        return {videoPatches(name,input[0],outputs[0],patches.getGrid(),patches.getPatch(),patches.getUnpack(),
                             patches->hasAttr("ftlpu.channel_first_patch"))};
      if(llvm::isa<fc::kernel::TimeFourierOp>(operation))
        return {timeFourier(name,input[0],outputs[0])};
    }
    if(parsedFunction.front().getOperations().size()==2 && input.size()==1 && outputs.size()==1)
      if(auto op=llvm::dyn_cast<fc::kernel::TransposeOp>(parsedFunction.front().front())) {
        if(mlir::failed(op.verify()))throw std::runtime_error("invalid logical transpose");
        const auto permutation=op.getPermutation();const auto &shape=outputs[0].shape;
        V sourceStride(input[0].shape.size(),1),order;
        for(I i=I(sourceStride.size())-2;i>=0;--i)sourceStride[i]=sourceStride[i+1]*input[0].shape[i+1];
        for(I index=0;index<outputs[0].size();++index) {
          I remaining=index,sourceIndex=0;
          for(I dim=I(shape.size())-1;dim>=0;--dim) {
            sourceIndex+=(remaining%shape[dim])*sourceStride[permutation[dim]];remaining/=shape[dim];
          }
          order.push_back(sourceIndex);
        }
        return {view(input[0],order,shape)};
      }
    if ((columnStreams || target.throughput().native_vxm_activations) && parsedFunction.front().getOperations().size()==3 &&
        input.size()==2 && outputs.size()==1) {
      auto silu=llvm::dyn_cast<fc::kernel::VectorAluOp>(parsedFunction.front().front());
      auto mul=llvm::dyn_cast<fc::kernel::VectorAluOp>(*std::next(parsedFunction.front().begin()));
      if (silu && mul && silu.getKind()=="silu" && mul.getKind()=="multiply" &&
          !mul.getUseImmediate() && !mul.getReduce() && silu.getResult().getType().getElementType().isBF16()) {
        auto up=mul.getLhs()==silu.getResult()?mul.getRhs():mul.getRhs()==silu.getResult()?mul.getLhs():mlir::Value{};
        auto upArg=llvm::dyn_cast_if_present<mlir::BlockArgument>(up);
        auto gateArg=llvm::dyn_cast<mlir::BlockArgument>(silu.getLhs());
        if(upArg && gateArg && upArg!=gateArg && upArg.getType()==silu.getResult().getType() &&
           gateArg.getType()==upArg.getType() && mul.getResult().getType()==upArg.getType())
        {
          if(columnStreams && (!silu.getUseImmediate() || silu.getReduce() ||
             silu.getRhs()!=silu.getLhs() || !silu.getResult().hasOneUse() ||
             !mul->hasAttr("ftlpu.vector_require_fp32")))
            throw std::runtime_error("unproven column activation precision");
          return {residentSwiGlu(name,input[gateArg.getArgNumber()],input[upArg.getArgNumber()])};
        }
      }
    }
    if(parsedFunction.front().getOperations().size()==2) {
      auto *operation=&parsedFunction.front().front();
      if (auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(operation);
          op && (op.getKind()=="gelu_tanh" || op.getKind()=="silu")) {
        if (mlir::failed(op.verify())) throw std::runtime_error("invalid activation");
        const auto &source=input.at(llvm::cast<mlir::BlockArgument>(op.getLhs()).getArgNumber());
        const I word=target.memory().bytes_per_word, depth=target.memory().sram_depth_rows/2;
        std::vector<Tensor> rows;
        // An unaligned feature slice is captured by FIFO a word of rows
        // at a time. Consume each such band where it is produced. Assembling
        // independent FIFO results into a wider mirrored source loses both
        // their physical layout and the native row split on the full band.
        const bool nativeGate=policies.get("ftlpu.vxm_output_each") &&
            policies.get("ftlpu.vxm_rne_boundaries") && target.memory().hemispheres==2 &&
            target.streams().streams_per_direction>=32 && word>32 && op.getKind()=="silu" &&
            outputs[0].dtype=="bf16" && source.dtype=="bf16";
        const I bandRows=nativeGate && !source.external() ? std::min(depth,word) : depth;
        for (I r=0;r<source.shape[0];r+=bandRows) {
          std::vector<Tensor> cols;
          auto band=sliceRows(source,r,std::min(bandRows,source.shape[0]-r));
          OpenActivationWords previous;
          for (I c=0;c<source.shape[1];c+=word) {
            const auto tile=name+".r"+std::to_string(r)+".c"+std::to_string(c);
            auto part=sliceColumns(band,c,std::min(word,source.shape[1]-c));
            const I firstNode=nodes.size();
            const I producer=part.external()?-1:part.refs.front().node;
            // A FIFO capture repeats its last valid row until the word is
            // full. For a single missing row, exposing that last lane lets
            // both resident readers take equal halves, without reading an
            // extra input token. A non-FIFO join keeps its logical size.
            const bool extendRows=nativeGate && !part.external() && part.shape[0]+1==word &&
                word%2==0 && !target.throughput().native_vxm_activations;
            const bool completeWord=nativeGate && (part.shape[0]==word || extendRows) &&
                word%2==0 && part.shape[1]<word && !target.throughput().native_vxm_activations;
            auto x=alignActivationColumns(part,tile+".x",previous,completeWord,extendRows,nativeGate && useFifoPanels);
            const bool pairedSiLU=nativeGate && x.shape[0]>=4 && x.shape[0]%2==0;
            // x*sigmoid(2*u), u=sqrt(2/pi)*(x+0.044715*x^3).
            // Use exp(-abs(u)) squared to keep the LUT argument nonpositive.
            if (target.throughput().native_vxm_activations && op.getKind()=="silu" && x.dtype=="bf16" &&
                (outputs[0].dtype=="bf16" || outputs[0].dtype=="f32")) {
              auto active=planarImmediate(tile+".silu",x,"silu",0.f,"f32");
              cols.push_back(outputs[0].dtype=="f32" ? active :
                  planarImmediate(tile+".narrow",active,"cast",0.f,outputs[0].dtype));
              continue;
            }
            // A unary elementwise tile owns the same two row ranges throughout.
            // Let the two readers consume independent halves of the input.
            const bool dual=pairedSiLU && x.shape.size()==2 && x.shape[1]==word;
            const I dualStart=nodes.size();
            if(dual)x=pairedRowView(x);
            Tensor half;
            if (op.getKind()=="silu") {
              half=pointwiseChain(tile+".exp",x,x,"negate",true,0.f,"f32",false,
                  {{"max",0.f,ChainRhs::Original},{"negate"},{"multiply",.5f},{"exp"}});
            } else {
              auto u=pointwiseChain(tile+".u",x,x,"multiply",false,0.f,"f32",false,
                {{"multiply",.044715f},{"add",1.f},{"multiply",0.f,ChainRhs::Original},
                 {"multiply",.7978845608f}});
              half=pointwiseChain(tile+".exp",u,u,"negate",true,0.f,"f32",false,
                {{"max",0.f,ChainRhs::Original},{"negate"},{"exp"}});
            }
            // The internal RHS mux cannot select Previous. Start a new chain
            // with the LUT output so the multiplier can select Original.
            auto t=planarAlu(tile+".tail",half,half,"multiply");
            auto denom=planarImmediate(tile+".denom",t,"add",1.f);
            auto seed=planarImmediate(tile+".reciprocal",denom,"reciprocal");
            auto inverse=pointwiseChain(tile+".inverse",seed,denom,"multiply",false,0.f,"f32",false,
                {{"negate"},{"add",2.f},{"multiply",0.f,ChainRhs::Original}});
            // For 0 <= t <= 1 this selects x on the positive branch and
            // x*t on the negative branch, with the same product rounding.
            // For a BF16 gate, multiplying by the positive inverse
            // preserves the sign of zero and cannot turn a nonzero
            // numerator into negative zero. A single +0 after the FP32
            // multiply thus canonicalizes zero exactly as before. Do
            // not drop it: a negative saturated input can yield -0.
            Tensor result;
            if(dual && target.streams().streams_per_direction==32) {
              auto numerator=pointwiseChain(tile+".numerator",x,t,"multiply",false,0.f,"f32",false,
                  {{"max",0.f,ChainRhs::Original}});
              auto product=pointwiseChain(tile+".result.fp32",numerator,inverse,"multiply",
                  false,0.f,"f32",false,{{"add",0.f}});
              result=planarImmediate(tile+".result",product,"multiply",1.f,"bf16");
            } else {
              auto numerator=pointwiseChain(tile+".numerator",x,t,"multiply",false,0.f,"f32",false,
                  {{"max",0.f,ChainRhs::Original},{"add",0.f}});
              result=planarBinaryResult(tile+".result",numerator,inverse,"multiply",outputs[0].dtype);
            }
            if(dual) {
              // A VXM output is resident opposite its reader. Only a join
              // with conflicting input parities needs a peer copy.
              for (I j=dualStart;j<I(nodes.size());++j) {
                auto &node=nodes[j];
                I reader=-1;
                for(const auto &input:node.inputs) {
                  if(input.external() || input.refs.empty())continue;
                  const auto ref=input.refs.front();
                  if(ref.node<dualStart)continue;
                  auto &from=nodes.at(ref.node);
                  if(from.replicateColumns)continue;
                  if(reader<0)reader=from.pairedColumnReader^1;
                  else if(reader==from.pairedColumnReader)from.replicateColumns=true;
                }
                pairResidentColumns(node,std::max<I>(0,reader),false);
              }
              nodes.back().replicateColumns=true;
              result=concat({sliceColumns(result,0,word),sliceColumns(result,word,word)});
              if(extendRows)result=sliceRows(result,0,part.shape[0]);
              if(completeWord)result=sliceColumns(result,0,part.shape[1]);
            }
            cols.push_back(result);
            // A resident activation may advance around independent FIFO/VXM
            // work. The physical scheduler separately fences dynamic C2C
            // queues and streams, aliased SRAM rows, and producer readiness.
            auto overlap=policies.getAs<mlir::BoolAttr>("ftlpu.projection_consumer_overlap");
            if (mxmBufferOverlap && overlap && overlap.getValue() && !part.external() &&
                part.dtype=="bf16" && word>32 && part.shape[0]<=word && op.getKind()=="silu")
              for (I i=firstNode;i<I(nodes.size());++i) nodes[i].residentComputeRegion=true;
            if(producer>=0 && nodes[producer].projectionBias &&
               llvm::all_of(part.refs,[&](const Ref &ref){return ref.node==producer;}))
              for(I i=firstNode;i<I(nodes.size());++i)nodes[i].activationBias=producer;
          }
          rows.push_back(concat(cols,1));
        }
        return {concat(rows)};
      }
      if (auto op=llvm::dyn_cast<fc::kernel::SoftmaxOp>(operation);
          op && input.size()==1 && input[0].shape.size()==2 && input[0].dtype=="f32" &&
          !op.getCausal() && (op.getAxis()==1 || op.getAxis()==-1) &&
          (target.memory().bytes_per_word>32 ||
           (target.memory().bytes_per_word==32 && input[0].shape[1]>32))) {
        if (mlir::failed(op.verify())) throw std::runtime_error("invalid row softmax");
        return {lowerPlanarRowSoftmax(name,input[0],op.getScale().convertToFloat())};
      }
      // A complete token tile can consume a scalar from each token in one
      // VXM word. Keep that layout between equal-shape pointwise operations
      // and the hyper-connection consumer. External inputs are packed once
      // by the compiler; an internal input must already own whole token words.
      if (auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(operation);
          op && op->hasAttr("ftlpu.vector_require_fp32") && !op.getUseImmediate() &&
          !op.getReduce() && (op.getKind()=="add" || op.getKind()=="multiply") &&
          input.size()==2 && input[0].shape==input[1].shape && input[0].shape.size()==2 &&
          target.memory().bytes_per_word==32 && input[0].shape[0]%32==0 &&
          input[0].shape[1]>32 && hasTokenWords(input[0]) && hasTokenWords(input[1])) {
        if (mlir::failed(op.verify())) throw std::runtime_error("invalid token-lane pointwise operands");
        const I rows=input[0].shape[0], columns=input[0].shape[1];
        const I width=std::max<I>(1,target.memory().words_per_bank/2);
        std::vector<Tensor> rowTiles;
        for (I row=0; row<rows; row+=32) {
          std::vector<Tensor> columnTiles;
          for (I col=0; col<columns; col+=width) {
            const auto tile=name+".t"+std::to_string(row)+".c"+std::to_string(col);
            const I count=std::min(width,columns-col);
            auto lhs=mhcTokenBlock(tile+".lhs",input[0],row,col,count);
            auto rhs=mhcTokenBlock(tile+".rhs",input[1],row,col,count);
            auto product=planarAlu(tile,lhs,rhs,op.getKind().str(),false,0.f,outputs[0].dtype);
            columnTiles.push_back(deltaTranspose(product));
          }
          rowTiles.push_back(concat(columnTiles,1));
        }
        return {concat(rowTiles)};
      }
      // FP32 pointwise consumers of wide projection pages run one packed
      // channel word at a time. A channel coefficient row uses MEM read stride 0.
      if (auto op = llvm::dyn_cast<fc::kernel::VectorAluOp>(operation);
          op && op->hasAttr("ftlpu.vector_require_fp32") && !op.getReduce() &&
          !op.getUseImmediate() && (op.getKind()=="add" || op.getKind()=="multiply") &&
          (op.getResult().getType().getElementType().isF32() ||
           op.getResult().getType().getElementType().isBF16()) &&
          input.size()==2 && op.getLhs().getType().getRank()==2 && op.getRhs().getType().getRank()==2 &&
          (op.getLhs().getType().getDimSize(1)>target.memory().bytes_per_word ||
           (target.memory().bytes_per_word>32 && outputs[0].dtype=="bf16" &&
            policies.get("ftlpu.vxm_output_each") && policies.get("ftlpu.vxm_rne_boundaries"))) &&
          op.getRhs().getType().getDimSize(1)==op.getLhs().getType().getDimSize(1) &&
          (op.getRhs().getType().getDimSize(0)==1 || op.getRhs().getType().getShape()==op.getLhs().getType().getShape())) {
        if (mlir::failed(op.verify())) throw std::runtime_error("invalid packed pointwise operands");
        const auto arg = [&](mlir::Value v) -> const Tensor& {
          return input.at(llvm::cast<mlir::BlockArgument>(v).getArgNumber());
        };
        const auto operand=[&](mlir::Value v,const char *suffix) {
          const auto &x=arg(v);
          return outputs[0].dtype=="bf16"?residentPointwiseInput(x,name+suffix):x;
        };
        const auto left=operand(op.getLhs(),".lhs"),right=operand(op.getRhs(),".rhs");
        const I word=target.memory().bytes_per_word, depth=target.memory().words_per_bank;
        std::vector<Tensor> rows;
        if(left.shape==right.shape && left.shape[0]==1 && left.shape[1]%word==0 &&
           left.shape[1]/word<=depth) {
          auto a=left,b=right;
          a.shape=b.shape={left.shape[1]/word,word};
          auto sum=planarBinaryResult(name,a,b,op.getKind().str(),outputs[0].dtype);
          sum.shape=left.shape;
          return {sum};
        }
        // Keep a paired producer's token bands intact through the product.
        // A short final band follows the ordinary single-column lowering.
        const bool pairedBands=word>32 && left.shape[0]>word && op.getKind()=="multiply" &&
            left.dtype=="bf16" && right.dtype=="bf16" && outputs[0].dtype=="bf16" &&
            !left.external() && !left.refs.empty() && left.refs.front().node>=0 &&
            nodes.at(left.refs.front().node).pairedColumnReader>=0;
        const I bandRows=(pairedBands || stripedBiasedAttention) ? std::min(depth,word) : depth;
        for (I r=0; r<left.shape[0]; r+=bandRows) {
          const I count=std::min(bandRows,left.shape[0]-r);
          std::vector<Tensor> cols;
          for (I c=0; c<left.shape[1]; c+=word) {
            const I n=std::min(word,left.shape[1]-c);
            auto a=sliceColumns(sliceRows(left,r,count),c,n);
            auto b=sliceColumns(sliceRows(right,r,count),c,n);
            const auto tile=name+".r"+std::to_string(r)+".c"+std::to_string(c);
            // The product has only two frames. Replicating the output can
            // cost more than the saved work for a short row tile. Reserve
            // this fast path for at least a half tile of independent rows.
            if(policies.get("ftlpu.vxm_output_each") && policies.get("ftlpu.vxm_rne_boundaries") &&
               target.memory().hemispheres==2 && target.streams().streams_per_direction>=32 && word>32 && count*2>=word && a.dtype=="bf16" && b.dtype=="bf16" &&
               a.shape==b.shape && outputs[0].dtype=="bf16" && count>=4 &&
               count%2==0 && !a.external() && !a.refs.empty() && a.refs.front().node>=0 &&
               nodes.at(a.refs.front().node).replicateColumns &&
               (n==word || (op.getKind()=="multiply" && pairedProductTail(a,b,word)))) {
              auto lhs=pairedRowView(a);
              auto ref=lhs.refs.front();
              auto &producer=nodes.at(ref.node);
              if(ref.index==0 && lhs.refs.isWholeProducer(ref,lhs.size()) &&
                 producer.pairedColumnReader>=0 && producer.outputs.at(ref.output).shape==lhs.shape) {
                const auto reader=producer.pairedColumnReader^1;
                auto rhs=pairedRowView(b.external()?join(b,tile+".rhs",true):b);
                auto product=planarAlu(tile+".fp32",lhs,rhs,op.getKind().str());
                pairResidentColumns(nodes.back(),reader,false);
                auto result=planarImmediate(tile,product,"multiply",1.f,"bf16");
                pairResidentColumns(nodes.back(),reader^1,true);
                auto logical=concat({sliceColumns(result,0,word),sliceColumns(result,word,word)});
                cols.push_back(n==word?std::move(logical):sliceColumns(logical,0,n));
                continue;
              }
            }
            // The ordinary path consumes only the requested prefix even
            // if the optional paired view could not be bound.
            if(a.shape[1]!=n) {
              a=sliceColumns(a,0,n);
              b=sliceColumns(b,0,n);
            }
            cols.push_back(planarBinaryResult(tile,a,b,op.getKind().str(),outputs[0].dtype));
          }
          // A fully materialized row stripe is a legal iMEM reload boundary.
          if (left.shape[1]>word*word) mhcDrain();
          rows.push_back(concat(cols,1));
        }
        return {concat(rows)};
      }
      if (auto op = llvm::dyn_cast<fc::kernel::MultiAxisRopeOp>(operation)) {
        if (mlir::failed(op.verify())) throw std::runtime_error("invalid multi-axis RoPE");
        const auto arg = [](mlir::Value v){return llvm::cast<mlir::BlockArgument>(v).getArgNumber();};
        return {lowerMultiAxisRotary(name, input.at(arg(op.getInput())), input.at(arg(op.getPositions())),
            op.getFrequenciesPerAxis(), op.getTheta().convertToFloat())};
      }
      if(auto op=llvm::dyn_cast<fc::kernel::LayerNormOp>(operation)) {
        if(mlir::failed(op.verify()))throw std::runtime_error("invalid layer_norm signature");
        const auto operand=[&](mlir::Value v)->const Tensor& {
          return input.at(llvm::cast<mlir::BlockArgument>(v).getArgNumber());
        };
        return {lowerLayerNorm(name,operand(op.getInput()),operand(op.getGain()),
                               operand(op.getShift()),op.getEpsilon().convertToFloat(),outputs[0].dtype)};
      }
      if(auto op=llvm::dyn_cast<fc::kernel::GridRotaryRmsNormOp>(operation)) {
        if(mlir::failed(op.verify()))throw std::runtime_error("invalid grid rotary RMSNorm");
        const auto arg=[](mlir::Value v){return llvm::cast<mlir::BlockArgument>(v).getArgNumber();};
        return {lowerGridRotaryNorm(name,input.at(arg(op.getInput())),input.at(arg(op.getGamma())),
            op.getEpsilon().convertToFloat(), op.getHeadDim(), op.getGrid(), op.getTheta().convertToFloat())};
      }
      if (auto op=llvm::dyn_cast<fc::kernel::RmsNormOp>(operation)) {
        if (mlir::failed(op.verify())) throw std::runtime_error("invalid RMSNorm signature");
        const auto arg=[](mlir::Value v) {return llvm::cast<mlir::BlockArgument>(v).getArgNumber();};
        const auto &x=input.at(arg(op.getInput())), &gain=input.at(arg(op.getWeight()));
        const I tile=target.throughput().mxm_rows;
        const bool aligned=(x.shape[0]==1 || x.shape[0]%tile==0) && x.shape[1]%tile==0;
        if(shortBiasedAttention && x.dtype=="bf16" && gain.dtype=="f32" &&
           gain.external() && outputs[0].dtype=="bf16") {
          const float epsilon=op.getEpsilon().convertToFloat();
          if(x.shape[1]>=tile) {
            if(stripedBiasedAttention)return {stripedRowNorm(name,x,gain,epsilon)};
            return {residentRowNorm(name,x,gain,epsilon)};
          }
          bool complete=false;
          auto packed=packedHeadRowWidth(x,tile);
          if(!packed)throw std::runtime_error("unproven biased head input "+name);
          auto rows=unpackNormRows(name,x,true,gain,epsilon,"bf16",complete,*packed);
          if(!complete)throw std::runtime_error("unresolved biased head output "+name);
          return {std::move(rows)};
        }
        if (residentHeadRotary && x.external() && gain.external() &&
            x.dtype=="bf16" && gain.dtype=="f32" && outputs[0].dtype=="f32")
          return {lowerResidentHeadNorm(name,x,gain,op.getEpsilon().convertToFloat())};
        if (residentHeadRotary && residentProjectionWidth && !x.external() && gain.external() &&
            x.dtype=="bf16" && gain.dtype=="f32" && outputs[0].dtype=="f32") {
          bool completed=false;
          auto rows=unpackNormRows(name,x,true,gain,op.getEpsilon().convertToFloat(),
                                   "f32",completed,residentProjectionWidth);
          if (!completed)throw std::runtime_error("cannot prove resident projection head rows for "+name);
          return {std::move(rows)};
        }
        auto each=policies.getAs<mlir::BoolAttr>("ftlpu.vxm_output_each");
        auto rne=policies.getAs<mlir::BoolAttr>("ftlpu.vxm_rne_boundaries");
        auto wide=policies.getAs<mlir::BoolAttr>("ftlpu.sxm_wide");
        if (each && each.getValue() && rne && rne.getValue() && wide && wide.getValue() &&
            supportsPlanarRmsNorm() && target.memory().bytes_per_word==tile &&
            x.dtype=="bf16" && gain.dtype=="bf16" && gain.external() &&
            tile==32 && x.shape[0]%tile==0 && x.shape[1]%tile==0 && outputs[0].dtype=="bf16")
          return {lowerResidentRmsNorm(name,x,gain,op.getEpsilon().convertToFloat())};
        if (x.dtype=="bf16" && (gain.dtype=="f32" || !aligned) && supportsPlanarRmsNorm())
          return {lowerPlanarRmsNorm(name,x,gain,op.getEpsilon().convertToFloat(),outputs[0].dtype)};
      }
      if(auto bias=llvm::dyn_cast<fc::kernel::BiasAddOp>(operation);
         bias && bias.getInput().getType().getElementType().isF32() &&
         bias.getResult().getType().getElementType().isBF16()) {
        if(mlir::failed(bias.verify()))throw std::runtime_error("invalid projection bias signature");
        const auto argument=[&](mlir::Value v) -> const Tensor& {
          return input.at(llvm::cast<mlir::BlockArgument>(v).getArgNumber());
        };
        const auto &x=argument(bias.getInput()),&b=argument(bias.getBias());
        if(x.external() || !b.external())throw std::runtime_error("FP32 projection bias requires a produced accumulator and immutable bias");
        const I word=target.memory().bytes_per_word,rows=x.shape[0],cols=x.shape[1];
        const I blocks=(cols+word-1)/word;
        std::vector<float> expanded(blocks*word,0.f);
        for(I c=0;c<cols;++c) {
          uint16_t shortBits;std::memcpy(&shortBits,b.data.data()+2*c,2);
          const uint32_t bits=uint32_t(shortBits)<<16;
          std::memcpy(&expanded[c],&bits,4);
        }
        auto table=join(deltaConstant({1,blocks*word},expanded),name+".bias_words",true);
        // A projection reduced across weight pages ends in ordinary planar
        // VXM words. The native MXM bias path expects alternating E/W words.
        bool paired=true;
        for (I row=0;paired && row<rows;++row)
          for (I col=0;col<cols;col+=word)
            if (nodes[x.refs.at(row*cols+col).node].projectionPageFamily<0) {
              paired=false;
              break;
            }
        if (!paired && stripedBiasedAttention) {
          std::vector<Tensor> bands;
          for(I first=0;first<rows;first+=word) {
            const I live=std::min(word,rows-first);
            auto inputRows=sliceRows(x,first,live);
            std::vector<Tensor> pieces;
            for(I col=0;col<cols;col+=word) {
              const I width=std::min(word,cols-col);
              const auto part=name+".t"+std::to_string(first)+".c"+std::to_string(col);
              pieces.push_back(planarBinaryResult(part,sliceColumns(inputRows,col,width),
                  sliceColumns(table,col,width),"add","bf16"));
            }
            bands.push_back(concat(pieces,1));
          }
          return {concat(bands,0)};
        }
        if (!paired) {
          std::vector<Tensor> pieces;
          for (I col=0;col<cols;col+=word) {
            const I width=std::min(word,cols-col);
            const auto part=name+".c"+std::to_string(col);
            auto lhs=sliceColumns(x,col,width);
            auto rhs=sliceColumns(table,col,width);
            pieces.push_back(shortBiasedAttention
                ? planarBinaryResult(part,lhs,rhs,"add","bf16")
                : planarAlu(part,lhs,rhs,"add",false,0.f,"bf16"));
          }
          return {concat(pieces,1)};
        }
        std::vector<Tensor> pieces;
        const auto overlap=policies.getAs<mlir::BoolAttr>("ftlpu.projection_consumer_overlap");
        for(I first=0;first<blocks;) {
          I end=blocks;
          if(overlap && overlap.getValue()) {
            const I page=x.refs[first*word].node;
            end=first+1;
            while(end<blocks && x.refs[end*word].node==page)++end;
          }
          // Preserve a full channel word per physical result, but let
          // consumed token bands expire independently. Two full-height
          // words would not fit together in one bank for a tall projection.
          const auto &mem=target.memory();
          const bool split=tileWideBias && rows>word && 2*rows>mem.words_per_bank &&
              4*rows*cols>mem.hemispheres*mem.slices_per_hemisphere*
                          mem.words_per_bank*mem.bytes_per_word;
          const I height=split ? word : rows;
          auto page=sliceColumns(x,first*word,std::min(cols,end*word)-first*word);
          std::vector<Tensor> bands;
          for(I row=0;row<rows;row+=height) {
            const I live=std::min(height,rows-row);
            Node n;n.name=first==0 && end==blocks?name:name+".block"+std::to_string(first);
            if(split)n.name+=".t"+std::to_string(row);
            n.projectionBias=true;n.biasWordOffset=first;
            n.inputs={split?sliceRows(page,row,live):page,table};
            std::vector<Tensor> words;
            for(I block=first;block<end;++block) {
              n.outputs.push_back(output(nodes.size(),block-first,{live,word},"bf16"));
              auto piece=sliceColumns(n.outputs.back(),0,std::min(word,cols-block*word));
              if(split)words.push_back(std::move(piece));
              else pieces.push_back(std::move(piece));
            }
            if(split)bands.push_back(concat(words,1));
            nodes.push_back(std::move(n));
          }
          if(split)pieces.push_back(concat(bands,0));
          first=end;
        }
        return {concat(pieces,1)};
      }
      if(auto op=llvm::dyn_cast<fc::kernel::UpdateRowsOp>(operation)) {
        if(mlir::failed(op.verify()))throw std::runtime_error("invalid row update");
        const auto argument=[&](mlir::Value v) {return input.at(llvm::cast<mlir::BlockArgument>(v).getArgNumber());};
        auto original=argument(op.getInput()),update=argument(op.getUpdate());
        const I first=op.getOffset(),count=update.shape[0],rows=original.shape[0];
        if(shortVideoIngress) {
          if(!original.external() || update.external() || first || count<=0 || count>=rows)
            throw std::runtime_error("short video update lost its external suffix");
          // Bind only the unchanged rows. C2C needs whole words per row;
          // the public result must retain exactly the logical feature count.
          const I width=original.shape[1],word=target.memory().bytes_per_word;
          const I stride=(1+(width-1)/word)*word;
          auto suffix=sliceRows(original,count,rows-count);
          auto home=join(sliceColumns(suffix,0,stride,true),name+".prior");
          return {concat({update,sliceColumns(home,0,width)})};
        }
        if(first==0 && count==rows)
          return {update.external()?join(update,name+".new"):update};
        if(original.external() && original.shape.size()==2) {
          const I lanes=target.memory().bytes_per_word;
          const I words=(original.shape[1]+lanes-1)/lanes;
          const I capacity=fc::analysis::memoryResourceLimits(target).rows/std::max<I>(1,words);
          if(capacity>0 && rows>capacity) {
            // Only unchanged cache rows need an ingress allocation. Keep each
            // contiguous region within a physical MEM bank; concatenation is a view.
            std::vector<Tensor> parts;
            const auto priorRows=[&](I begin,I end) {
              for(I at=begin;at<end;at+=capacity)
                parts.push_back(join(sliceRows(original,at,std::min(capacity,end-at)),
                                     name+".prior"+std::to_string(at)));
            };
            priorRows(0,first);
            if(count)parts.push_back(update.external()?join(update,name+".new"):update);
            priorRows(first+count,rows);
            return {concat(parts)};
          }
        }
        if(original.external())original=join(original,name+".prior");
        if(!count)return {original};
        if(update.external())update=join(update,name+".new");
        std::vector<Tensor> parts;
        if(first)parts.push_back(sliceRows(original,0,first));
        parts.push_back(update);
        if(first+count<rows)parts.push_back(sliceRows(original,first+count,rows-first-count));
        return {concat(parts)};
      }
      if(llvm::isa<fc::kernel::IndexerScoresOp,fc::kernel::PositionTopKOp,fc::kernel::CandidateBlockMaskOp>(operation)) {
        if(mlir::failed(mlir::verify(operation)))throw std::runtime_error("invalid indexer signature");
        std::vector<Tensor> arguments;
        for(auto operand:operation->getOperands())
          arguments.push_back(input.at(llvm::cast<mlir::BlockArgument>(operand).getArgNumber()));
        if(auto op=llvm::dyn_cast<fc::kernel::CandidateBlockMaskOp>(operation))
          return {lowerCandidateBlockMask(name,arguments[0],op.getBlockSize(),op.getKeepBlocks(),op.getQueryPosition())};
        if(auto op=llvm::dyn_cast<fc::kernel::PositionTopKOp>(operation))
          return {lowerPositionTopK(name,arguments[0],op.getK(),op.getQueryPosition(),op.getCompressRatio(),op.getOffset(),op->hasAttr("ftlpu.dma_index_bytes"))};
        return {lowerIndexerScores(name,arguments[0],arguments[1],arguments[2])};
      }
      if(auto op=llvm::dyn_cast<fc::kernel::CsaCompressorOp>(operation)) {
        if(mlir::failed(mlir::verify(operation)))throw std::runtime_error("invalid CSA compressor signature");
        std::vector<Tensor> arguments;
        for(auto operand:operation->getOperands())
          arguments.push_back(input.at(llvm::cast<mlir::BlockArgument>(operand).getArgNumber()));
        return lowerCsaCompressor(name,arguments,op.getStartPos(),op.getEpsilon().convertToFloat());
      }
      if(auto op=llvm::dyn_cast<fc::kernel::EngramGateOp>(operation)) {
        if(mlir::failed(mlir::verify(operation)))throw std::runtime_error("invalid Engram gate signature");
        std::vector<Tensor> arguments;
        for(auto operand:operation->getOperands())
          arguments.push_back(input.at(llvm::cast<mlir::BlockArgument>(operand).getArgNumber()));
        return lowerEngramGate(name,arguments,op.getEpsilon().convertToFloat(),op.getClampMin().convertToFloat());
      }
      if(llvm::isa<fc::kernel::HcMixesOp,fc::kernel::HcPreOp,fc::kernel::HcPostOp>(operation)) {
        if(mlir::failed(mlir::verify(operation)))throw std::runtime_error("invalid hyper-connection signature");
        std::vector<Tensor> arguments;
        for(auto operand:operation->getOperands())
          arguments.push_back(input.at(llvm::cast<mlir::BlockArgument>(operand).getArgNumber()));
        const I live=arguments[0].shape[0], padded=(live+31)/32*32;
        if (auto axis=operation->getAttrOfType<mlir::StringAttr>("planned_residual_lane_axis");
            axis && axis.getValue()=="channel")
          return {lowerSingleTokenHc(name,arguments,true)};
        if(live==1 && llvm::isa<fc::kernel::HcPreOp>(operation)) {
          const auto hidden=arguments[0].shape.back();
          const auto word=target.memory().bytes_per_word;
          if(hidden%word==0 && hidden/word<=target.memory().words_per_bank)
            return {lowerSingleTokenHc(name,arguments,false)};
        }
        if(live!=padded) {
          // Each token is independent; unused lanes repeat the last live row.
          // Mixes parameters are constant across tokens and must not be padded.
          const I count=llvm::isa<fc::kernel::HcMixesOp>(operation)?1:arguments.size();
          for(I i=0;i<count;++i) {
            auto &arg=arguments[i];const I width=arg.size()/live;V order;
            for(I row=0;row<padded;++row)for(I col=0;col<width;++col)
              order.push_back(std::min(row,live-1)*width+col);
            auto shape=arg.shape;shape[0]=padded;arg=view(arg,order,shape);
          }
        }
        std::vector<Tensor> result;
        if(auto op=llvm::dyn_cast<fc::kernel::HcMixesOp>(operation))
          result=lowerHcMixes(name,arguments,op.getIterations(),op.getEpsilon().convertToFloat(),op.getNormEpsilon().convertToFloat());
        else if(llvm::isa<fc::kernel::HcPreOp>(operation))result={lowerHcPre(name,arguments[0],arguments[1])};
        else {
          auto tile=operation->getAttrOfType<mlir::IntegerAttr>("planned_residual_channel_tile");
          if (!tile) throw std::runtime_error("mHC Post requires the saved residual channel tile");
          result={lowerHcPost(name,arguments,tile.getInt())};
        }
        if(live!=padded)for(auto &value:result) {
          auto shape=value.shape;shape[0]=live;
          value=view(value,range(value.size()/padded*live),shape);
        }
        return result;
      }
    }
    if(parsedFunction.front().getOperations().size()==2 && input.size()==1 && outputs.size()==1)
      if(auto op=llvm::dyn_cast<fc::kernel::BlockFp8QdqOp>(parsedFunction.front().front())) {
        if(mlir::failed(op.verify()))throw std::runtime_error("invalid block FP8 QDQ signature");
        return {lowerBlockQuantizedActivation(name,input[0],true)};
      }
    if(parsedFunction.front().getOperations().size()==2 && input.size()==1 && outputs.size()==1)
      if(auto op=llvm::dyn_cast<fc::kernel::RopeOp>(parsedFunction.front().front())) {
        const auto interleaved=op->getAttrOfType<mlir::BoolAttr>("interleaved");
        if(interleaved && interleaved.getValue()) {
          if(mlir::failed(op.verify())) throw std::runtime_error("invalid standalone RoPE");
          const auto inverse=op->getAttrOfType<mlir::BoolAttr>("inverse");
          const auto parameter=[&](llvm::StringRef key,float fallback) {
            auto value=op->getAttrOfType<mlir::FloatAttr>(key);return value?value.getValueAsDouble():fallback;
          };
          return {lowerInterleavedRotary(name,input[0],integer(op,"rotary_dim",op.getHeadDim()),
              integer(op,"rotary_offset",0),op.getTheta().convertToFloat(),inverse && inverse.getValue(),integer(op,"position_offset",0),integer(op,"position_stride",1),
              integer(op,"yarn_original_length",0),parameter("yarn_factor",1.f),parameter("yarn_beta_fast",32.f),parameter("yarn_beta_slow",1.f))};
        }
        const auto factor=op->getAttrOfType<mlir::FloatAttr>("attention_factor");
        const I rotaryDim=integer(op,"rotary_dim",op.getHeadDim());
        const auto wide=policies.getAs<mlir::BoolAttr>("ftlpu.sxm_wide");
        if(wide && wide.getValue() && input[0].dtype=="bf16" &&
           input[0].shape.size()==3 && input[0].shape[0]%32==0 &&
           input[0].shape[2]%32==0 && rotaryDim>0 && rotaryDim<=256 &&
           rotaryDim%64==0 && integer(op,"rotary_offset",0)%32==0 &&
           (!factor || factor.getValueAsDouble()==1.0)) {
          if(mlir::failed(op.verify()))throw std::runtime_error("invalid standalone RoPE");
          const auto inverse=op->getAttrOfType<mlir::BoolAttr>("inverse");
          return {lowerHalfSplitRotary(name,input[0],integer(op,"rotary_dim",op.getHeadDim()),
              integer(op,"rotary_offset",0),op.getTheta().convertToFloat(),inverse && inverse.getValue(),integer(op,"position_offset",0))};
        }
      }
    if (parsedFunction.front().getOperations().size() == 2 && input.size() == 3 && outputs.size() == 1)
      if (auto op = llvm::dyn_cast<fc::kernel::BlockFp8ProjectionOp>(parsedFunction.front().front())) {
        if (mlir::failed(op.verify())) throw std::runtime_error("invalid FP8 projection signature");
        const bool quantizeActivation=op.getQuantizeActivation().value_or(true);
        const auto arg = [](mlir::Value v) { return llvm::cast<mlir::BlockArgument>(v).getArgNumber(); };
        const auto &scales = input[arg(op.getWeightScales())];
        if (!scales.external()) throw std::runtime_error("FP8 weight scales must be constant");
        llvm::SmallVector<float> decoded;
        for (auto code : scales.data) {
          if (code == 255) throw std::runtime_error("UE8M0 NaN scale is invalid");
          decoded.push_back(std::ldexp(1.f, int(code) - 127));
        }
        mlir::Builder b(&context);
        const I groups=integer(op,"groups",1);
        auto planned=op->getAttrOfType<mlir::IntegerAttr>("planned_page_columns");
        if (!planned) throw std::runtime_error("FP8 projection requires planned page geometry");
        if(groups>1) {
          const auto &x=input[arg(op.getInput())],&w=input[arg(op.getWeights())];
          const I inWidth=x.shape[1]/groups,outWidth=w.shape[0]/groups;
          std::vector<Tensor> results;
          for(I group=0;group<groups;++group) {
            auto output=outputs[0];output.shape[1]=outWidth;
            const auto groupScales=llvm::ArrayRef<float>(decoded).slice(group*(outWidth/32)*(inWidth/32),(outWidth/32)*(inWidth/32));
            const auto cfg=b.getDictionaryAttr({b.getNamedAttr("unit",b.getStringAttr("MXM")),
                b.getNamedAttr("rhs_scale",b.getF32FloatAttr(1.f)),
                b.getNamedAttr("planned_page_columns",planned),
                b.getNamedAttr("rhs_block_scales",b.getDenseF32ArrayAttr(groupScales))});
            results.push_back(lowerProjection(name+".group"+std::to_string(group),sliceColumns(x,group*inWidth,inWidth),
                deltaTranspose(sliceRows(w,group*outWidth,outWidth)),output,cfg,quantizeActivation));
          }
          return {concat(results,1)};
        }
        mlir::NamedAttrList config;
        config.set("unit",b.getStringAttr("MXM"));
        config.set("rhs_scale",b.getF32FloatAttr(1.f));
        config.set("planned_page_columns",planned);
        if (op->hasAttr("planned_bandwidth_pages")) config.set("planned_bandwidth_pages",b.getUnitAttr());
        if (auto widths=op->getAttr("planned_page_widths")) config.set("planned_page_widths",widths);
        config.set("ftlpu.fp8_scale_parameter",b.getI64IntegerAttr(scales.constant));
        if (!scales.hasUnboundPayload()) config.set("rhs_block_scales",b.getDenseF32ArrayAttr(decoded));
        return {lowerProjection(name, input[arg(op.getInput())],
            deltaTranspose(input[arg(op.getWeights())]), outputs[0], config.getDictionary(&context), quantizeActivation)};
      }
    if(parsedFunction.front().getOperations().size()==2 && outputs.size()==1)
      if(auto op=llvm::dyn_cast<fc::kernel::DenseAttentionOp>(parsedFunction.front().front())) {
        if(mlir::failed(op.verify())) throw std::runtime_error("invalid dense attention signature");
        const auto arg=[](mlir::Value v){return llvm::cast<mlir::BlockArgument>(v).getArgNumber();};
        return {lowerDenseAttention(name,input[arg(op.getQuery())],input[arg(op.getKey())],
            input[arg(op.getValue())],outputs[0],op.getScale().convertToFloat(),op.getCausal(),op.getQueryPosition(),
            op->getAttrOfType<mlir::DenseF32ArrayAttr>("attention_sinks"),
            integer(op,"sliding_window",0),0,integer(op,"global_prefix_stride",0))};
      }
    // Region arguments are unique SSA values. Q, K and V can refer to the
    // same argument while retaining three distinct hardware port roles.
    if(parsedFunction.front().getOperations().size()==2 && outputs.size()==1)
      if(auto op=llvm::dyn_cast<fc::kernel::FlashAttentionOp>(parsedFunction.front().front())) {
        if(mlir::failed(op.verify())) throw std::runtime_error("invalid flash attention signature");
        const auto arg=[](mlir::Value v){return llvm::cast<mlir::BlockArgument>(v).getArgNumber();};
        if (auto precision=op->getAttrOfType<mlir::StringAttr>("operand_precision");
            precision && precision.getValue()=="bf16_qkp")
          return {lowerWideBf16Attention(name,input[arg(op.getQuery())],input[arg(op.getKey())],
              input[arg(op.getValue())],outputs[0],op.getScale().convertToFloat(),
              op.getCausal(),op.getQueryPosition())};
        return {lowerFlashAttention(name,input[arg(op.getQuery())],input[arg(op.getKey())],
            input[arg(op.getValue())],outputs[0],op.getScale().convertToFloat(),op.getCausal(),op.getQueryPosition())};
      }
    if(parsedFunction.front().getOperations().size()==2 && input.size()==2 && outputs.size()==1)
      if(auto op=llvm::dyn_cast<fc::kernel::BatchMatmulOp>(parsedFunction.front().front())) {
        const auto lhs=llvm::dyn_cast<mlir::BlockArgument>(op.getLhs());
        const auto rhs=llvm::dyn_cast<mlir::BlockArgument>(op.getRhs());
        if(lhs && rhs) {
          // Batched activation products already have BF16 operands, including
          // explicit high-plane views of FP32 State. Preserve those bytes and
          // reuse each prepared activation across output-column tiles. The
          // existing 32-K FP32 partial-product/add order stays unchanged.
          ActivationLhsTiles sharedLhs;
          const auto &a = input[lhs.getArgNumber()];
          const auto &b = input[rhs.getArgNumber()];
          const bool transpose = op.getTransposeRhs();
          const bool eligible = canRetainNativeRhs(a, b, transpose);
          const bool reuse = eligible && recentNativeRhs.matches(b, transpose, true);
          if (!reuse) recentNativeRhs = {};
          auto result = lowerActivationBatchMatmul(name, a, b, outputs[0], transpose,
              &sharedLhs, eligible ? &recentNativeRhs : nullptr, true);
          if (reuse) {
            ++nativeRhsReuses;
            recentNativeRhs = {};
          }
          return {std::move(result)};
        }
      }
    llvm::SmallVector<fc::kernel::MatmulOp> narrowPair;
    for(auto op:parsedFunction.getOps<fc::kernel::MatmulOp>()) narrowPair.push_back(op);
    if(narrowPair.size()==2 && outputs.size()==2 &&
        parsedFunction.front().getOperations().size()==3 &&
        llvm::all_of(narrowPair,[&](auto op) {
          return op.getM()==target.throughput().mxm_rows &&
              op.getN()>0 && op.getN()<=target.throughput().mxm_rows &&
              llvm::isa<mlir::BlockArgument>(op.getLhs()) &&
              llvm::isa<mlir::BlockArgument>(op.getRhs());
        })) {
      auto a=narrowPair[0],b=narrowPair[1];
      const I tile=target.throughput().mxm_rows;
      const auto argument=[](mlir::Value v) {return llvm::cast<mlir::BlockArgument>(v).getArgNumber();};
      const auto x=input[argument(a.getLhs())];
      const auto wa=input[argument(a.getRhs())],wb=input[argument(b.getRhs())];
      if(a.getLhs()!=b.getLhs() || a.getM()!=tile || b.getM()!=tile ||
          a.getK()!=b.getK() || a.getN()>tile || b.getN()>tile ||
          !wa.external() || !wb.external() || wa.dtype!="i8" || wb.dtype!="i8")
        throw std::runtime_error("invalid paired narrow projections");
      Tensor weight;weight.shape={x.shape[1],2*tile};weight.dtype="i8";
      weight.constant=deltaConstantId++;weight.data.resize(weight.size(),0);
      for(I row=0;row<x.shape[1];++row) {
        std::copy_n(wa.data.begin()+row*a.getN(),a.getN(),weight.data.begin()+row*2*tile);
        std::copy_n(wb.data.begin()+row*b.getN(),b.getN(),weight.data.begin()+row*2*tile+tile);
      }
      Tensor result=outputs[0];result.shape={tile,2*tile};
      mlir::OpBuilder build(&context);auto loc=a.getLoc();
      mlir::OwningOpRef<mlir::ModuleOp> part=mlir::ModuleOp::create(loc);
      auto fn=mlir::func::FuncOp::create(loc,"paired_projection",
          build.getFunctionType({type(&context,x),type(&context,weight)},{type(&context,result)}));
      part->push_back(fn);build.setInsertionPointToStart(fn.addEntryBlock());
      mlir::OperationState state(loc,fc::kernel::MatmulOp::getOperationName());
      state.addOperands(fn.getArguments());state.addTypes(type(&context,result));
      mlir::NamedAttrList attributes(a->getAttrs());
      attributes.set("n",build.getI64IntegerAttr(2*tile));
      attributes.set("rhs_scale_west",b.getRhsScaleAttr());
      attributes.set("ftlpu.replicated_narrow_pair",build.getUnitAttr());
      state.addAttributes(attributes);auto *joint=build.create(state);
      build.create<mlir::func::ReturnOp>(loc,joint->getResults());
      std::string pairedSource;llvm::raw_string_ostream pairedStream(pairedSource);part->print(pairedStream);
      auto value=add(name+".paired",pairedSource,{x,weight},{result})[0];
      return {sliceColumns(value,0,a.getN()),sliceColumns(value,tile,b.getN())};
    }
    if (!parsedFunction.getOps<fc::kernel::ScaledMatvecOp>().empty()) {
      const I groupOffset=(*parsedFunction.getOps<fc::kernel::ScaledMatvecOp>().begin()).getGroupOffset();
      const I heads=input[2].shape[0], columns=input[0].shape[0]/heads;
      // Input state and retained output occupy different slice groups.
      // They do not need to split one bank's depth between ping/pong halves.
      // The lifetime-aware allocator below still checks full-depth residency.
      // A staged mixer also retains external gate tables throughout ingress.
      // Leave half-depth headroom for those immutable bindings and the second
      // state image instead of requiring another completely empty slice group.
      const I stateRows = input[1].external() && input.size() >= 5 && input[4].external()
          ? target.memory().sram_depth_rows/2 : target.memory().sram_depth_rows;
      const I perTile=std::min<I>(scaledMatvecHeadLimit,std::max<I>(1,stateRows/
          (columns*((input[0].shape[1]+31)/32))));
      maxScaledMatvecHeadsUsed=std::max(maxScaledMatvecHeadsUsed,std::min(heads,perTile));
      if(scaledMatvecHeadLimit<32 && perTile<heads)
        strategySelections.push_back(J{{"node",name},{"selected","scaled_matvec_head_tiling"},
            {"heads_per_tile",perTile},{"heads",heads},{"state_dtype",input[0].dtype},
            {"reason","whole_graph_sram_pressure"},{"state_storage_precision_preserved",true}});
      std::vector<Tensor> matrices,products,corrections,updates,readouts;
      for(I h=0;h<heads;h+=perTile) {
        const I count=std::min(perTile,heads-h);
        auto a=sliceRows(input[0],h*columns,count*columns);
        // Keep the packed scale vector intact: a sub-word head slice is not
        // a base-address adjustment. The emitter selects rows after SXM.
        auto d=input[1];
        auto k=sliceRows(input[2],h,count);
        auto outs=outputs;outs[0].shape=a.shape;outs[1].shape={count,columns};
        std::vector<Tensor> args={a,d,k};
        if(input.size()>=5) {
          args.push_back(sliceRows(input[3],h,count));args.push_back(input[4]);
          outs[2].shape={count,columns};
          if(outs.size()>=4)outs[3].shape=a.shape;
          if(input.size()==6) {
            args.push_back(sliceRows(input[5],h,count));outs[4].shape={count,columns};
          }
        }
        auto result=add(name+".heads"+std::to_string(h),source,args,outs);
        nodes.back().function.walk([&](fc::kernel::ScaledMatvecOp op) {
          mlir::Builder b(&context);
          op->setAttr("group_offset",b.getI64IntegerAttr(groupOffset+h));
        });
        matrices.push_back(result[0]);products.push_back(result[1]);
        if(result.size()>=3)corrections.push_back(result[2]);
        if(result.size()>=4)updates.push_back(result[3]);
        if(result.size()==5)readouts.push_back(result[4]);
      }
      if(!readouts.empty())return {concat(matrices),concat(products),concat(corrections),concat(updates),concat(readouts)};
      if(!updates.empty())return {concat(matrices),concat(products),concat(corrections),concat(updates)};
      if(!corrections.empty())return {concat(matrices),concat(products),concat(corrections)};
      return {concat(matrices),concat(products)};
    }
    if (input.size()==1 && outputs.size()==1 && llvm::all_of(parsedFunction.front(),[](mlir::Operation& op) {
          return llvm::isa<fc::kernel::ReshapeOp,mlir::func::ReturnOp>(op);
        })) return {view(input[0],range(input[0].size()),outputs[0].shape)};
    if(parsedFunction.front().getOperations().size()==2 && input.size()==2 && outputs.size()==1)
      if(auto op=llvm::dyn_cast<fc::kernel::ElementwiseOp>(parsedFunction.front().front())) {
        const auto arg=[](mlir::Value v){return llvm::cast<mlir::BlockArgument>(v).getArgNumber();};
        auto result=deltaAlu(name,input[arg(op.getLhs())],input[arg(op.getRhs())],
            op.getKind().str(),false,outputs[0].dtype,true,true);
        nodes.back().function->setAttr("ftlpu.vector_independent_ports",mlir::BoolAttr::get(&context,true));
        return {result};
      }
    auto patterns = fc::kernel::match_decoder_graph(*parsed->getOps<mlir::func::FuncOp>().begin());
    if (!patterns.ffns.empty()) {
      auto &ffn = patterns.ffns.front();
      const I m = ffn.gate.getM(), hidden = ffn.gate.getN();
      const auto &hw = target.throughput();
      const I tile = hw.mxm_rows;
      // Keep room for Gate/Up temporaries next to the live activation.
      // Token tiling is a compiler decision; the caller still supplies one
      // independent batched FFN and receives its original row order.
      const I tokenCapacity=std::max<I>(tile,
          (target.memory().sram_depth_rows/2*target.memory().bytes_per_word/
           ffn.gate.getK()/tile)*tile);
      if(hw.vxm_alus==16 && m>tokenCapacity && patterns.ffns.size()==1 && outputs.size()==1) {
        const auto arg=llvm::dyn_cast<mlir::BlockArgument>(ffn.gate.getLhs());
        if(!arg)throw std::runtime_error("FFN token tiling requires a region input activation");
        std::vector<Tensor> pieces;
        for(I first=0;first<m;first+=tokenCapacity) {
          const I count=std::min(tokenCapacity,m-first);
          auto args=input,outs=outputs;
          args[arg.getArgNumber()]=sliceRows(args[arg.getArgNumber()],first,count);
          outs[0].shape[0]=count;
          auto part=mlir::parseSourceString<mlir::ModuleOp>(source,&context);
          auto fn=*part->getOps<mlir::func::FuncOp>().begin();
          mlir::Builder builder(&context);
          llvm::SmallVector<mlir::Type> argTypes;
          for(size_t i=0;i<args.size();++i) {
            auto t=type(&context,args[i]);fn.getArgument(i).setType(t);argTypes.push_back(t);
          }
          fn.walk([&](mlir::Operation *op) {
            if(auto matmul=llvm::dyn_cast<fc::kernel::MatmulOp>(op))
              matmul->setAttr("m",builder.getI64IntegerAttr(count));
            for(auto result:op->getResults())if(auto t=llvm::dyn_cast<mlir::RankedTensorType>(result.getType());
                t && t.getRank()==2 && t.getDimSize(0)==m)
              result.setType(mlir::RankedTensorType::get({count,t.getDimSize(1)},t.getElementType()));
          });
          fn.setType(builder.getFunctionType(argTypes,{type(&context,outs[0])}));
          std::string tiled;llvm::raw_string_ostream os(tiled);part->print(os);
          pieces.push_back(lower(J{{"name",name+".tokens"+std::to_string(first)},
              {"kernel",tiled}},std::move(args),std::move(outs))[0]);
        }
        return {concat(pieces)};
      }
      const I tokenRows = ((m + tile - 1) / tile) * tile;
      const I alignment = target.memory().hemispheres * tile;
      // The SR SwiGLU retains two Gate copies and Up over this output batch.
      // Derive the batch from physical residency, before emitting any ICU/FU
      // instructions. Decode retains its independent native strategy.
      const I workspaceRows = target.memory().sram_depth_rows /
          (retainedAcrossFfn ? 2 : 1);
      // The FFN hidden activation stores every logical column in each
      // mirrored planar home. Hemisphere output parallelism does not halve
      // its row footprint. Bound N by that actual representation so the
      // native subgraph never falls back to distributed16 for an oversized
      // hidden matrix.
      const I batch = hw.vxm_alus == 16 && m >= tile
          ? ((workspaceRows / tokenRows) * tile / alignment) * alignment
          : hidden;
      if (batch <= 0)
        throw std::runtime_error("FFN token tile exceeds on-chip temporary capacity");
      if (hidden <= batch)
        return add(name, source, std::move(input), std::move(outputs));
      if (patterns.ffns.size() != 1 || outputs.size() != 1
          || hidden % alignment || input.size() != 4)
        throw std::runtime_error("on-chip FFN batching requires an aligned closed dense FFN");
      auto argument = [](mlir::Value value) -> size_t {
        auto arg = llvm::dyn_cast<mlir::BlockArgument>(value);
        if (!arg) throw std::runtime_error("FFN batch operand must be a region input");
        return arg.getArgNumber();
      };
      const size_t gateArg = argument(ffn.gate.getRhs());
      const size_t upArg = argument(ffn.up.getRhs());
      const size_t downArg = argument(ffn.output.getRhs());
      for (auto index : {gateArg, upArg, downArg})
        if (!input[index].external())
          throw std::runtime_error("FFN weight batching requires immutable weight tensors");
      Tensor sum;
      for (I first = 0; first < hidden; first += batch) {
        const I count = std::min(batch, hidden - first);
        auto args = input;
        args[gateArg] = sliceColumns(input[gateArg], first, count);
        args[upArg] = sliceColumns(input[upArg], first, count);
        args[downArg] = sliceRows(input[downArg], first, count);
        auto part = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
        auto fn = *part->getOps<mlir::func::FuncOp>().begin();
        auto subgraphs = fc::kernel::match_decoder_graph(fn);
        auto &sub = subgraphs.ffns.front();
        mlir::Builder b(&context);
        for (size_t i = 0; i < args.size(); ++i)
          fn.getArgument(i).setType(type(&context, args[i]));
        const auto hiddenType = mlir::RankedTensorType::get({m, count},
            llvm::cast<mlir::RankedTensorType>(sub.gate.getResult().getType()).getElementType());
        for (auto op : {sub.gate, sub.up}) {
          op->setAttr("n", b.getI64IntegerAttr(count));
          op.getResult().setType(hiddenType);
        }
        sub.swish.getResult().setType(hiddenType);
        sub.multiply.getResult().setType(hiddenType);
        sub.output->setAttr("k", b.getI64IntegerAttr(count));
        llvm::SmallVector<mlir::Type> argTypes;
        for (auto &arg : args) argTypes.push_back(type(&context, arg));
        fn.setType(b.getFunctionType(argTypes, fn.getResultTypes()));
        std::string batchSource;
        llvm::raw_string_ostream batchStream(batchSource);
        part->print(batchStream);
        auto partial = add(name + ".hidden" + std::to_string(first),
                           batchSource, std::move(args), outputs)[0];
        if (first == 0) {
          sum = std::move(partial);
          continue;
        }
        // The ordinary graph lifetime allocator retains only the running
        // result and normalized input across batches. All sums execute in
        // VXM with SRAM operands; no host operation or activation DDR spill.
        std::string ty;
        llvm::raw_string_ostream typeStream(ty);
        type(&context, outputs[0]).print(typeStream);
        const auto fixedSum=policies.getAs<mlir::BoolAttr>("ftlpu.vector_bf16_spill");
        std::string addSource = "module { func.func @sum(%a: " + ty
            + ", %b: " + ty + ") -> " + ty
            + (fixedSum && fixedSum.getValue()?" attributes {ftlpu.vector_bf16_spill = true}":"")
            + " { %r = ftlpu.kernel.vector_alu %a, %b {kind = \"add\","
              " use_immediate = false, immediate = 0.0 : f32, reduce = false} : ("
            + ty + ", " + ty + ") -> " + ty + " return %r : " + ty + " } }";
        const I rowsPerSum = std::max<I>(1,
            (target.memory().sram_depth_rows / 2)
                * target.memory().bytes_per_word / outputs[0].shape[1]);
        std::vector<Tensor> sums;
        for (I row = 0; row < m; row += rowsPerSum) {
          const I rows = std::min(rowsPerSum, m - row);
          auto result = outputs[0];
          result.shape[0] = rows;
          sums.push_back(add(name + ".sum" + std::to_string(first)
                + ".rows" + std::to_string(row), addSource,
              {sliceRows(sum, row, rows), sliceRows(partial, row, rows)},
              {result}, rows)[0]);
        }
        sum = concat(sums);
      }
      return {sum};
    }
    if (!patterns.attentions.empty()) {
      auto &attention = patterns.attentions.front();
      if(patterns.attentions.size()==1 && planarAttentionEligible(attention))
        return lowerPlanarAttention(name,attention,parsedFunction,input);
      const I m = attention.query.getM(), width = attention.query.getK();
      const I heads = attention.query_rope.getHeads();
      const I kvHeads = attention.key_rope.getHeads();
      const I dim = attention.query_rope.getHeadDim();
      const auto &hw = target.throughput();
      const I tile = hw.mxm_rows, depth = target.memory().words_per_bank;
      if (m >= tile && m % tile == 0 && dim >= tile && dim % tile == 0
          && width % tile == 0 && kvHeads > 0 && heads % kvHeads == 0
          && hw.mxms_per_hemisphere == 1
          && target.uses_dedicated_slice_roles()) {
        const I blocks = (m + tile - 1) / tile, headBlocks = dim / tile;
        const I inputRows = blocks * (width / tile) * hw.tile_rows;
        const I tableRows = m * dim / (2 * tile);
        // One KV head accompanies each query batch. Bound both the explicit
        // RoPE products and the complete raw-Q staging before emission.
        const I productLimit = (depth - tableRows) / (headBlocks * m) - 1;
        const I stagingLimit = (depth - inputRows)
            / (headBlocks * m + ((headBlocks + 1) / 2) * blocks * hw.tile_rows);
        const I perKv = heads / kvHeads;
        I batch = std::min({heads, productLimit, stagingLimit,
                            depth / (headBlocks * m)});
        if (heads > batch) {
          batch = std::min(batch, perKv);
          while (batch > 0 && perKv % batch) --batch;
          if (batch <= 0)
            throw std::runtime_error("one attention head exceeds on-chip prefill capacity");
          if (patterns.attentions.size() != 1 || outputs.size() != 1
              || attention.query_norm || attention.key_norm || attention.output_gate)
            throw std::runtime_error("on-chip head batching requires a closed dense attention without head norm or output gate");
          auto argument = [](mlir::Value v) -> size_t {
            auto arg = llvm::dyn_cast<mlir::BlockArgument>(v);
            if (!arg) throw std::runtime_error("attention batch weights must be region inputs");
            return arg.getArgNumber();
          };
          const size_t qa = argument(attention.query.getRhs());
          const size_t ka = argument(attention.key.getRhs());
          const size_t va = argument(attention.value.getRhs());
          const size_t oa = argument(attention.output.getRhs());
          for (auto index : {qa, ka, va, oa})
            if (!input[index].external())
              throw std::runtime_error("attention head batching requires immutable weights");
          Tensor sum;
          for (I first = 0; first < heads; first += batch) {
            const I kv = first / perKv;
            auto args = input;
            args[qa] = sliceColumns(input[qa], first * dim, batch * dim);
            args[ka] = sliceColumns(input[ka], kv * dim, dim);
            args[va] = sliceColumns(input[va], kv * dim, dim);
            args[oa] = sliceRows(input[oa], first * dim, batch * dim);
            auto part = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
            auto fn = *part->getOps<mlir::func::FuncOp>().begin();
            auto matches = fc::kernel::match_decoder_graph(fn);
            auto &sub = matches.attentions.front();
            mlir::Builder b(&context);
            const auto element = llvm::cast<mlir::RankedTensorType>(sub.query.getResult().getType()).getElementType();
            const auto shaped = [&](llvm::ArrayRef<I> shape) { return mlir::RankedTensorType::get(shape, element); };
            const auto setResult = [&](mlir::Operation *op, llvm::ArrayRef<I> shape) { op->getResult(0).setType(shaped(shape)); };
            const auto bias = [&](fc::kernel::BiasAddOp op, I begin, I count) {
              if (!op) return;
              const auto index = argument(op->getOperand(1));
              if (!input[index].external()) throw std::runtime_error("attention bias must be immutable");
              args[index] = view(input[index], range(count,begin), {count});
              if (input[index].shape.size() == 2) args[index].shape = {1,count};
              setResult(op,{m,count});
            };
            bias(sub.query_bias, first*dim, batch*dim);
            bias(sub.key_bias, kv*dim, dim);
            bias(sub.value_bias, kv*dim, dim);
            for (auto projection : {sub.query, sub.key, sub.value}) {
              const I n = projection == sub.query ? batch*dim : dim;
              projection->setAttr("n", b.getI64IntegerAttr(n));
              setResult(projection,{m,n});
            }
            setResult(sub.query_reshape,{m,batch,dim});
            setResult(sub.key_reshape,{m,1,dim});
            setResult(sub.value_reshape,{m,1,dim});
            sub.query_rope->setAttr("heads",b.getI64IntegerAttr(batch));
            sub.key_rope->setAttr("heads",b.getI64IntegerAttr(1));
            setResult(sub.query_rope,{m,batch,dim});
            setResult(sub.key_rope,{m,1,dim});
            for (auto broadcast : {sub.key_broadcast, sub.value_broadcast}) {
              broadcast->setAttr("query_heads",b.getI64IntegerAttr(batch));
              broadcast->setAttr("kv_heads",b.getI64IntegerAttr(1));
              setResult(broadcast,{m,batch,dim});
            }
            for (auto transpose : {sub.query_transpose, sub.key_transpose, sub.value_transpose})
              setResult(transpose,{batch,m,dim});
            setResult(sub.qk,{batch,m,m});
            setResult(sub.softmax,{batch,m,m});
            setResult(sub.pv,{batch,m,dim});
            setResult(sub.context_transpose,{m,batch,dim});
            setResult(sub.context_reshape,{m,batch*dim});
            sub.output->setAttr("k",b.getI64IntegerAttr(batch*dim));
            llvm::SmallVector<mlir::Type> argTypes;
            for (size_t i=0;i<args.size();++i) {
              auto ty=type(&context,args[i]);fn.getArgument(i).setType(ty);argTypes.push_back(ty);
            }
            fn.setType(b.getFunctionType(argTypes,fn.getResultTypes()));
            std::string batchSource;llvm::raw_string_ostream stream(batchSource);part->print(stream);
            auto partial = add(name+".heads"+std::to_string(first),batchSource,std::move(args),outputs)[0];
            if (first == 0) { sum=std::move(partial);continue; }
            std::string ty;llvm::raw_string_ostream typeStream(ty);type(&context,outputs[0]).print(typeStream);
            const std::string addSource = "module { func.func @sum(%a: "+ty+", %b: "+ty+") -> "+ty
                +" { %r = ftlpu.kernel.vector_alu %a, %b {kind = \"add\", use_immediate = false, immediate = 0.0 : f32, reduce = false} : ("
                +ty+", "+ty+") -> "+ty+" return %r : "+ty+" } }";
            const I rowsPerSum=std::max<I>(1,(depth/2)*target.memory().bytes_per_word/width);
            std::vector<Tensor> sums;
            for (I row=0;row<m;row+=rowsPerSum) {
              const I rows=std::min(rowsPerSum,m-row);auto result=outputs[0];result.shape[0]=rows;
              sums.push_back(add(name+".head_sum"+std::to_string(first)+".rows"+std::to_string(row),addSource,
                  {sliceRows(sum,row,rows),sliceRows(partial,row,rows)},{result},rows)[0]);
            }
            sum=concat(sums);
          }
          return {sum};
        }
      }
    }
    const auto wideNormPolicy=policies.getAs<mlir::BoolAttr>("ftlpu.sxm_wide");
    const auto legacyNormPolicy=policies.getAs<mlir::BoolAttr>("ftlpu.norm_distributed16");
    if(wideNormPolicy && wideNormPolicy.getValue()
        && !(legacyNormPolicy && legacyNormPolicy.getValue())
        && target.throughput().mxm_rows==32 && target.throughput().tile_rows==4
        && target.throughput().lanes_per_tile==8 && target.memory().bytes_per_word==32
        && (source.find("ftlpu.kernel.rms_norm")!=std::string::npos
            || source.find("ftlpu.kernel.l2_norm")!=std::string::npos)
        && input[0].shape[0]>32) {
      std::vector<Tensor> pieces;
      for(I first=0;first<input[0].shape[0];first+=32) {
        const I count=std::min<I>(32,input[0].shape[0]-first);
        auto args=input,outs=outputs;args[0]=sliceRows(input[0],first,count);outs[0].shape[0]=count;
        pieces.push_back(lower(J{{"name",name+".rows"+std::to_string(first)},{"kernel",source}},args,outs)[0]);
      }
      return {concat(pieces)};
    }
    // Retained FP32 matrices and BF16 planar readouts feed independent
    // RMSNorm rows directly, without joining producer tiles in MEM.
    // Tile the logical reduction domain here, not in model/test scripts.
    if(source.find("ftlpu.kernel.rms_norm")!=std::string::npos && input[0].shape[0]>32 &&
       !input[0].refs.empty() && llvm::all_of(input[0].refs,[&](const Ref &ref) {
         const auto &producer=nodes[ref.node];
            return producer.outputs[ref.output].dtype=="f32" ||
                (producer.outputs[ref.output].dtype=="bf16" && input[0].shape[1]>32 &&
                 text(producer.out[ref.output],"kind")=="fp16_pair_planar" &&
                 text(producer.out[ref.output],"hemisphere")=="both" &&
                 wordPlaneCount(producer.out[ref.output])==2);
       })) {
      std::vector<Tensor> pieces;
      for(I first=0;first<input[0].shape[0];first+=32) {
        const I count=std::min<I>(32,input[0].shape[0]-first);
        auto args=input,outs=outputs;args[0]=sliceRows(input[0],first,count);outs[0].shape[0]=count;
        pieces.push_back(lower(J{{"name",name+".rows"+std::to_string(first)},{"kernel",source}},args,outs)[0]);
      }
      return {concat(pieces)};
    }
    if ((source.find("ftlpu.kernel.rms_norm") != std::string::npos
         || source.find("ftlpu.kernel.l2_norm") != std::string::npos)
        && input[0].shape[0] >= 1 && input[0].shape[0] < 32) {
      // Independent normalization rows may occupy a partial hardware tile.
      // Duplicate a logical row in unused lanes; retain only live results.
      const I live = input[0].shape[0];
      if (input[0].external()) {
        // concat joins producer references, which external inputs do not
        // have. Preserve the actual ingress bytes when padding a partial
        // normalization tile instead of silently creating an empty view.
        const I width = input[0].size() / live;
        V indices = range(input[0].size());
        for (I row=live;row<32;++row) {
          const auto lastRow = range(width,(live-1)*width);
          indices.insert(indices.end(),lastRow.begin(),lastRow.end());
        }
        V shape = input[0].shape; shape[0] = 32;
        input[0]=view(input[0],indices,std::move(shape));
      } else {
        std::vector<Tensor> padded{input[0]};
        for (I row=live;row<32;++row) padded.push_back(sliceRows(input[0],live-1,1));
        input[0]=concat(padded);
      }
      auto out=outputs; out[0].shape[0]=32;
      auto values=add(name,source,input,out,32);
      return {sliceRows(values[0],0,live)};
    }
    if (source.find("ftlpu.kernel.batch_matmul") != std::string::npos)
      return add(name, source, std::move(input), std::move(outputs));
    if (source.find("ftlpu.kernel.matmul") != std::string::npos) {
      // Preserve composite decoder recognition and layout policies above.
      // A standalone ordinary dense projection enters the same planner as
      // the quantized projection's semantic adapter.
      if (parsedFunction.front().getOperations().size() == 2 && outputs.size() == 1)
        if (auto op = llvm::dyn_cast<fc::kernel::MatmulOp>(parsedFunction.front().front());
            op && llvm::isa<mlir::BlockArgument>(op.getLhs()) && llvm::isa<mlir::BlockArgument>(op.getRhs())) {
          if (mlir::failed(op.verify())) throw std::runtime_error("invalid projection signature");
          const auto arg = [](mlir::Value v) { return llvm::cast<mlir::BlockArgument>(v).getArgNumber(); };
          return {lowerProjection(name, input[arg(op.getLhs())], input[arg(op.getRhs())],
              outputs[0], op->getAttrDictionary(), false, narrowFinalPageSum)};
        }
      const auto paging=fc::target::GraphWeightPaging::resolve(target,policies);
      const I k=input[0].shape[1], width=input[1].shape[1];
      const I tile=target.throughput().mxm_rows;
      // Composite kernels retain their body and fixed full-K binding.
      namespace mm = ftlpu::compiler::matmul;
      const I lanes=target.throughput().lanes_per_tile;
      if(k<=0 || k%tile || target.memory().banks_per_slice<=0)
        throw std::runtime_error("one projection reduction item exceeds weight page capacity");
      mm::Constraints limits;
      limits.packing=mm::Packing::Striped;
      const auto binding=mm::plan(mm::WeightLayout({input[0].shape[0],k,width,tile},lanes),
          {paging.rows,target.memory().words_per_bank,
           target.throughput().mxm_accumulator_blocks*tile,target.memory().hemispheres,1},limits);
      const I columnsPerItem=binding.columns_per_item, page=binding.columns_per_page;
      if(!page)
        throw std::runtime_error("one projection reduction item exceeds weight page capacity");
      std::vector<Tensor> pieces;
      const I pageFamily=nodes.size();
      for (I first = 0; first < width; first += page) {
        I count = std::min(page, ((width-first+columnsPerItem-1)/columnsPerItem)*columnsPerItem);
        const auto policy=policies.getAs<mlir::BoolAttr>("ftlpu.l2_head_partition");
        const bool heads=policy && policy.getValue();
        const auto order=mm::ColumnOrder::select(tile,width,count,input[0].shape[0],
            heads ? pairedHeadWidth(width) : 0,heads ? decodeHeadWidth : 0);
        auto w=projectionColumns(sliceColumns(input[1],first,count,true),order,false);
        auto o = outputs[0];
        o.shape[1] = count;
        auto values = add(name + ".page" + std::to_string(first / page), source,
                          {input[0], w}, {o}, -1, count);
        nodes.back().projectionPageFamily=pageFamily;
        auto value=projectionColumns(std::move(values[0]),order,true);
        pieces.push_back(sliceColumns(value, 0, std::min(count, width - first)));
      }
      return {concat(pieces, 1)};
    }
    if (source.find("ftlpu.kernel.depthwise_conv1d") != std::string::npos) {
      I width = input[0].shape[1];
      // The native Conv lowering reserves both input and causal scratch in
      // the Activation arena before assigning their physical slice homes.
      // Bound the channel tile by that arena as the token count grows.
      I tile=depthwiseChannelTile(width,input[0].shape[0],input[1].shape[1],target.memory().words_per_bank);
      I overlapPrefix=tile;
      const auto convOverlap=policies.getAs<mlir::BoolAttr>("ftlpu.projection_conv_overlap");
      if(convOverlap && convOverlap.getValue() && input[0].dtype=="bf16" &&
         input[0].shape[0]>=32 && !input[0].external()) {
        const auto pages=input[0].refs.producers();
        // A Conv wave inside a continuous MXM page must fit without a VXM
        // reload. The physical queue checks select how many waves can issue.
        if(pages.size()>1 && llvm::all_of(pages,[&](Key key) {
              return key.first>=0 && key.second==0 && nodes[key.first].projectionPageFamily>=0;
            })) {
          const I maxChannels=32*fc::depthwiseConvBlocksPerEpoch(input[0].shape[0]);
          while(overlapPrefix>maxChannels && overlapPrefix%64==0)overlapPrefix/=2;
        }
      }
      // Short decode windows fit all channel heads in one bilateral domain.
      // The 1024-channel prefill split otherwise restages activation and
      // coefficients between heads even though SRAM capacity is available.
      if (input[0].shape[0] <= 4 && width % 64 == 0) {
        const I words = target.memory().sram_depth_rows / 2;
        const I capacity = 32 * std::min(words / (input[0].shape[0]+3), words / 4);
        if (width/2 <= capacity) tile=width/2;
      }
      const auto headPolicy = policies.getAs<mlir::BoolAttr>("ftlpu.l2_head_partition");
      // A decode window contains history from an ingress binding and one
      // fresh row from a batched projection. Partition by the actual MXM
      // page/hemisphere, not by contiguous halves of the entire output.
      // Keep identical tiles with overlap off for a fair scheduling A/B.
      if (input[0].shape[0] == 4 && !input[0].external() && width % 64 == 0) {
        std::map<I,std::array<V,2>> pages;
        bool eligible=true;
        for(I c=0;c<width;c+=32) {
          auto ref=input[0].refs[3*width+c];
          const auto& producer=nodes[ref.node];
          if(producer.projectionPageFamily<0 || ref.output!=0 ||
             producer.outputs[0].shape[0]<32 || ref.index%32) {eligible=false;break;}
          for(I lane=0;lane<32;++lane) {
            const auto r=input[0].refs[3*width+c+lane];
            if(r.node!=ref.node || r.output!=0 || r.index!=ref.index+lane)eligible=false;
            pages[ref.node][(ref.index%producer.outputs[0].shape[1]/32)%2].push_back(c+lane);
          }
        }
        for(const auto& page:pages)
          eligible &= !page.second[0].empty() && page.second[0].size()==page.second[1].size() &&
                      I(page.second[0].size())<=tile;
        if(eligible && pages.size()>=2) {
          std::vector<Tensor> pieces;V inverse(width);I offset=0;
          for(const auto& page:pages) {
            const I group=nodes.size();
            for(I part=0;part<2;++part) {
              const V& channels=page.second[1-part];
              const I n=channels.size();V ai,wi;
              for(I row=0;row<4;++row)for(I c:channels)ai.push_back(row*width+c);
              for(I c:channels)for(I t=0;t<input[1].shape[1];++t)wi.push_back(c*input[1].shape[1]+t);
              auto o=outputs[0];o.shape[1]=n;
              pieces.push_back(add(name+".block"+std::to_string(offset),source,
                  {view(input[0],ai,{4,n}),view(input[1],wi,{n,input[1].shape[1]})},
                  {o},-1,n,part!=0,group)[0]);
              nodes.back().function->setAttr("ftlpu.depthwise_conv_paired",mlir::BoolAttr::get(&context,true));
              for(I c:channels)inverse[c]=offset++;
            }
          }
          auto joined=concat(pieces,1);V order;
          for(I r=0;r<4;++r)for(I c:inverse)order.push_back(r*width+c);
          return {view(joined,order,joined.shape)};
        }
      }
      if (headPolicy && headPolicy.getValue() && decodeHeadWidth>0
          && width==decodeConvWidth && input[0].shape[0]<=4 && !input[0].external()) {
        // The current token's projection references determine channel ownership;
        // apply the identical permutation to Conv history and coefficients.
        V channels[2];
        bool eligible=true;
        for(I c=0;c<width;++c) {
          const auto ref=input[0].refs[(input[0].shape[0]-1)*width+c];
          // An external QKV input is a view/join node, not an MXM producer.
          // Such nodes have no native output slots to inspect.
          if (ref.output >= I(nodes[ref.node].outputSlots.size())) { eligible=false;break; }
          auto projection=llvm::dyn_cast_or_null<fc::tensor::ProjectionTaskOp>(nodes[ref.node].outputSlots[ref.output].op);
          if(!projection || projection.getKind()!="linear") { eligible=false;break; }
          channels[(ref.index/32)%2].push_back(c);
        }
        if(eligible && I(channels[0].size())==tile && I(channels[1].size())==tile) {
          const I group=nodes.size();std::vector<Tensor> halves;V inverse(width);
          for(I part=0;part<2;++part) {
            const I side=1-part;V ai,wi;
            for(I r=0;r<input[0].shape[0];++r) for(I c:channels[side]) ai.push_back(r*width+c);
            for(I c:channels[side]) for(I tap=0;tap<input[1].shape[1];++tap) wi.push_back(c*input[1].shape[1]+tap);
            auto o=outputs[0];o.shape[1]=tile;
            halves.push_back(add(name+".block"+std::to_string(part*tile),source,
                {view(input[0],ai,{input[0].shape[0],tile}),view(input[1],wi,{tile,input[1].shape[1]})},
                {o},-1,tile,part!=0,group)[0]);
            nodes.back().function->setAttr("ftlpu.depthwise_conv_paired",mlir::BoolAttr::get(&context,true));
            for(I c=0;c<tile;++c) inverse[channels[side][c]]=part*tile+c;
          }
          auto joined=concat(halves,1);V order;
          for(I r=0;r<joined.shape[0];++r) for(I c:inverse) order.push_back(r*width+c);
          return {view(joined,order,joined.shape)};
        }
      }
      const bool externalDecodeHeads = headPolicy && headPolicy.getValue()
          && decodeHeadWidth > 0 && width == decodeConvWidth
          && input[0].shape[0] <= 4 && width % (2*decodeHeadWidth) == 0;
      const I prefillHead = pairedHeadWidth(width);
      const I channelBlock = externalDecodeHeads ? decodeHeadWidth
          : prefillHead && headPolicy && headPolicy.getValue() && tile % prefillHead == 0
          && width % (2*prefillHead) == 0 ? prefillHead : 32;
      std::vector<Tensor> groups;
      // Keep each hemisphere's native projection words together. These are
      // logical views only: neither splitting nor restoring channel order
      // emits a MEM copy.
      if ((externalDecodeHeads || (distributedConvOutput || input[0].shape[0] >= 32)
          && !input[0].external() && width % (2 * tile) == 0
          && llvm::all_of(input[0].refs, [&](const auto &ref) {
            if (ref.output >= I(nodes[ref.node].outputSlots.size())) return false;
            auto *owner = nodes[ref.node].outputSlots[ref.output].op;
            auto projection = llvm::dyn_cast_or_null<fc::tensor::ProjectionTaskOp>(owner);
            return projection && projection.getKind() == "linear";
          })) && width % (2 * tile) == 0) {
        for (I first = 0; first < width;) {
          I channels=tile-(first/2)%tile;
          // Lease only the prefix of a page to the next projection. Preserve
          // the full serial tail and the last page as native Conv groups.
          if(channels==tile && overlapPrefix<tile && overlapPrefix%channelBlock==0 &&
             first+2*tile<width) {
            const auto owner=input[0].refs[first].node;
            const auto next=input[0].refs[first+2*tile].node;
            const bool beginsPage=first==0 || input[0].refs[first-1].node!=owner;
            if(beginsPage && input[0].refs[first+2*tile-1].node==owner &&
               next!=owner && nodes[owner].projectionPageFamily>=0 &&
               nodes[next].projectionPageFamily==nodes[owner].projectionPageFamily)
              channels=overlapPrefix;
          }
          std::vector<Tensor> halves;
          const I group = nodes.size();
          for (I side = 0; side < 2; ++side) {
            V ai, wi;
            const I parity = 1 - side; // primary chain reads West, mirror East
            for (I r = 0; r < input[0].shape[0]; ++r)
              for (I c = 0; c < channels; ++c)
                ai.push_back(r * width + first + (2 * (c / channelBlock) + parity) * channelBlock + c % channelBlock);
            for (I c = 0; c < channels; ++c)
              for (I tap = 0; tap < input[1].shape[1]; ++tap)
                wi.push_back((first + (2 * (c / channelBlock) + parity) * channelBlock + c % channelBlock) * input[1].shape[1] + tap);
            auto o = outputs[0]; o.shape[1] = channels;
            halves.push_back(add(name + ".block" + std::to_string(first + side * channels), source,
                {view(input[0], ai, {input[0].shape[0], channels}),
                 view(input[1], wi, {channels, input[1].shape[1]})}, {o}, -1, channels, side != 0, group)[0]);
            nodes.back().function->setAttr("ftlpu.depthwise_conv_paired", mlir::BoolAttr::get(&context,true));
          }
          auto joined = concat(halves, 1);
          V order;
          for (I r = 0; r < joined.shape[0]; ++r)
            for (I c = 0; c < 2 * channels; ++c)
              order.push_back(r * 2 * channels + (1 - (c / channelBlock) % 2) * channels + (c / (2 * channelBlock)) * channelBlock + c % channelBlock);
          groups.push_back(view(joined, order, joined.shape));
          first+=2*channels;
        }
        return {concat(groups, 1)};
      }
      for (I first = 0; first < width; first += tile * 2) {
        std::vector<Tensor> pieces;
        I group = nodes.size();
        for (I col = first; col < std::min(width, first + 2 * tile);
             col += tile) {
          I count = std::min(tile, width - col);
          auto a = sliceColumns(input[0], col, count),
               w = sliceRows(input[1], col, count), o = outputs[0];
          o.shape[1] = count;
          pieces.push_back(add(name + ".block" + std::to_string(col), source,
                               {a, w}, {o}, -1, count, col != first, group)[0]);
          nodes.back().function->setAttr("ftlpu.depthwise_conv_paired",
              mlir::BoolAttr::get(&context,width-first>=2*tile));
        }
        auto groupedResult = concat(pieces, 1);
        // Keep short decode outputs as producer views. Eagerly joining each
        // channel group copies a completed head before the next can execute.
        // Consumers and final export materialize only the words they need.
        groups.push_back((distributedConvOutput || input[0].shape[0] <= 4)
                             ? std::move(groupedResult)
                             : join(std::move(groupedResult),
                                    "conv_layout_group" + std::to_string(first)));
      }
      return {concat(groups, 1)};
    }
    if (!patterns.delta_nets.empty()) {
      auto function = *parsed->getOps<mlir::func::FuncOp>().begin();
      auto delta=patterns.delta_nets.front().recurrence;
      const I heads=delta.getHeads();
      auto strategy=function->getAttrOfType<mlir::StringAttr>("ftlpu.gdn_prefill_strategy");
      if(!strategy)strategy=policies.getAs<mlir::StringAttr>("ftlpu.gdn_prefill_strategy");
      if(strategy && strategy.getValue()!="tokenwise" && strategy.getValue()!="chunkwise")
        throw std::runtime_error("gdn_prefill_strategy must be tokenwise or chunkwise");
      if(strategy && strategy.getValue()=="tokenwise")
        return lowerTokenwiseDelta(name,input,outputs,heads,delta.getKeyDim(),delta.getValueDim());
      // Compact FP32 scans can keep every reduction on the fixed VXM
      // ports. ScaledMatvec's MXM contraction reads a BF16 pair, so use
      // the direct scan where its public ports and persistent state fit.
      const I depth=target.memory().sram_depth_rows;
      const bool directFits=target.memory().slices_per_hemisphere>=40 &&
          heads*(delta.getValueDim()/32)*delta.getKeyDim()<=depth &&
          heads*delta.getKeyDim()<=depth && heads*(delta.getValueDim()/32)<=depth;
      if(!strategy && input[0].shape[0]<32 && input[0].dtype=="bf16" &&
          delta.getKeyDim()%32==0 && delta.getValueDim()%32==0 &&
          (input[5].dtype!="f32" || !directFits))
        return lowerTokenwiseDelta(name,input,outputs,heads,delta.getKeyDim(),delta.getValueDim());
      if(input[5].dtype=="bf16")
        throw std::runtime_error("BF16 recurrent State storage currently requires explicit tokenwise strategy");
      const I requestedChunk=integer(delta,"chunk_size",integer(function,"ftlpu.gdn_chunk_size"));
      if (input[0].dtype=="bf16" && delta.getKeyDim()==128 && delta.getValueDim()==128 &&
          (!requestedChunk || requestedChunk==32) &&
          input[0].shape[0]>=32 && input[0].shape[0]%32==0) {
        std::string unavailable;
        if(!fc::analysis::native_gdn_workspace_fits(target,unavailable)) {
          // An explicitly requested public chunk algorithm remains available.
          // Otherwise prefer the existing bounded-state recurrence when the
          // native chunk arena does not fit: its grouped ScaledMatvec planner
          // tiles against real bank depth without expanding chunk products to
          // thousands of scalar-reduction nodes.
          const bool explicitChunk=strategy && strategy.getValue()=="chunkwise";
          strategySelections.push_back(J{{"node",name},{"selected",explicitChunk
                  ? "chunkwise_public_operators" : "tokenwise_fp32_scaled_matvec"},
              {"rejected","native_chunkwise_bf16"},{"reason",unavailable},
              {"state_dtype",input[5].dtype},{"state_storage_precision_preserved",true},
              {"reduction_order",explicitChunk ? "chunkwise" : "tokenwise"},
              {"workspace_lifetime","ingress_until_output_and_state_drain"}});
          if(explicitChunk)return lowerChunkwiseDelta(name,input,outputs,heads,32);
          return lowerTokenwiseDelta(name,input,outputs,heads,delta.getKeyDim(),delta.getValueDim());
        }
        delta->setAttr("native_chunkwise_bf16",mlir::BoolAttr::get(&context,true));
        std::string nativeSource;llvm::raw_string_ostream nativeStream(nativeSource);parsed->print(nativeStream);
        std::vector<Tensor> headOutputs,headStates;
        for(I h=0;h<heads;++h){
          std::vector<Tensor> args={sliceColumns(input[0],h*128,128),sliceColumns(input[1],h*128,128),
              sliceColumns(input[2],h*128,128),sliceColumns(input[3],h,1),sliceColumns(input[4],h,1),sliceRows(input[5],h*128,128)};
          auto out=outputs;out[0].shape={input[0].shape[0],128};out[1].shape={128,128};
          auto values=add(name+".chunkwise.head"+std::to_string(h),nativeSource,args,out);
          nodes.back().stateHeadIndex=h;
          headOutputs.push_back(values[0]);headStates.push_back(values[1]);
        }
        return {concat(headOutputs,1),concat(headStates)};
      }
      if (const I chunk = integer(patterns.delta_nets.front().recurrence,
              "chunk_size", integer(function, "ftlpu.gdn_chunk_size",strategy?32:0)))
        return lowerChunkwiseDelta(name, input, outputs,
            patterns.delta_nets.front().recurrence.getHeads(), chunk);
      std::vector<Tensor> pieces;
      Tensor state = input[5];
      // Convert a bounded token block once, then retain its native operands
      // throughout the serial state scan. Per-token graph nodes duplicate
      // packed-to-broadcast SXM programs even though their views are affine.
      // Q/K scalar homes have one row per feature and token.
      I blockRows = std::max<I>(1, std::min<I>(4,
          target.memory().words_per_bank / input[0].shape[1]));
      // Packed gate producers partition tokens between hemispheres. A
      // block must not span that boundary (FP32 unpack remains local).
      const I halfRows = (input[0].shape[0] + 1) / 2;
      while (blockRows > 1 && halfRows % blockRows) --blockRows;
      for (I row = 0; row < input[0].shape[0]; row += blockRows) {
        const I rows = std::min(blockRows, input[0].shape[0] - row);
        std::vector<Tensor> args;
        for (size_t i = 0; i < 5; ++i)
          args.push_back(sliceRows(input[i], row, rows));
        args.push_back(state);
        auto o = outputs[0];
        o.shape[0] = rows;
        auto values = add(name + ".token" + std::to_string(row), source, args,
                          {o, outputs[1]}, rows);
        pieces.push_back(values[0]);
        state = values[1];
      }
      return {join(concat(pieces), "recurrent_output_layout"), state};
    }
    // Independent packed token rows use mirrored VXM groups. Broadcast
    // constants remain whole; no model-specific operation is introduced.
    const I tokenRows = input.empty() || input[0].shape.size() != 2 ? 0 : input[0].shape[0];
    auto vectorFunction = *parsed->getOps<mlir::func::FuncOp>().begin();
    const bool pointwiseGraph = llvm::all_of(vectorFunction.front(), [](mlir::Operation &op) {
      if (auto vector = llvm::dyn_cast<fc::kernel::VectorAluOp>(op))
        return !vector.getReduce() && vector.getKind()!="cumsum_rows"
            && vector.getKind()!="causal_exp_difference" && vector.getKind()!="weighted_gram" && vector.getKind()!="cross_gram" && vector.getKind()!="unit_lower_solve" && vector.getKind()!="unit_lower_solve_blocked" && vector.getKind()!="head_scale" && vector.getKind()!="unit_lower_inverse" && vector.getKind()!="head_matmul" && vector.getKind()!="head_last_row_scale_transpose" && vector.getKind()!="head_cross_product";
      return llvm::isa<mlir::func::ReturnOp>(op);
    });
    if (pointwiseGraph && tokenRows > 1 &&
        llvm::all_of(input,[&](const Tensor &v) {return v.shape.size()==2 &&
            (v.shape[0]==1 || v.shape[0]==tokenRows);})) {
      I words=(input[0].shape[1]+target.memory().bytes_per_word-1)/target.memory().bytes_per_word;
      // Only the scalar-layout kernel expands the matrix to one word per
      // element. The paired-port multiply broadcasts just the coefficient.
      const bool packedRows=fc::plan::usesFixedPointwisePorts(vectorFunction,hasPairedVectorPorts()) &&
          fc::plan::isPackedRowProduct(vectorFunction,target.memory().bytes_per_word);
      for(auto op:vectorFunction.getOps<fc::kernel::VectorAluOp>()) {
        const I width=op.getLhs().getType().getDimSize(1);
        if(!packedRows &&
           !op.getUseImmediate() && op.getRhs().getType().getDimSize(1)==1 && width>1)
          words=std::max(words,width);
      }
      const I capacity=std::max<I>(1,target.memory().sram_depth_rows/(2*words));
      if (tokenRows>capacity) {
        std::vector<std::vector<Tensor>> pieces(outputs.size());
        const I group=nodes.size();
        for (I first=0;first<tokenRows;first+=capacity) {
          const I count=std::min(capacity,tokenRows-first);
          auto args=input, outs=outputs;
          for (auto &a : args) if (a.shape[0] != 1) a=sliceRows(a,first,count);
          for (auto &o : outs) o.shape[0]=count;
          auto values=add(name+".rows"+std::to_string(first),source,args,outs,count);
          nodes.back().pointwiseGroup=group;
          nodes.back().pointwiseRow=first;
          nodes.back().pointwiseShape=outputs[0].shape;
          for (size_t i=0;i<values.size();++i) pieces[i].push_back(values[i]);
        }
        std::vector<Tensor> result;
        for (auto &p : pieces) result.push_back(concat(p));
        return result;
      }
    }
    const auto pointwiseWide=policies.getAs<mlir::BoolAttr>("ftlpu.sxm_wide");
    if (pointwiseGraph && !(pointwiseWide && pointwiseWide.getValue())
        && source.find("ftlpu.vector_bf16_spill") == std::string::npos
        && target.throughput().vxm_alus == 16
        && target.memory().hemispheres == 2
        && source.find("ftlpu.kernel.vector_alu") != std::string::npos
        && source.find("reduce = true") == std::string::npos && tokenRows >= 2
        && input[0].shape[1] <= target.memory().bytes_per_word
        && llvm::all_of(input, [&](const Tensor &v) {
             return v.shape.size() == 2 && (v.shape[0] == 1 || v.shape[0] == tokenRows);
           })
        && llvm::all_of(outputs, [&](const Tensor &v) {
             return v.shape.size() == 2 && v.shape[0] == tokenRows;
           })) {
      std::vector<std::vector<Tensor>> pieces(outputs.size());
      // Each mirrored pair must fit the physical bank, including the
      // retained outputs and conversion scratch reserved in its lower half.
      const I perSide = std::min<I>((tokenRows+1)/2,
                                   target.memory().sram_depth_rows/2);
      for (I base=0; base<tokenRows; base+=2*perSide) {
        const I pairRows=std::min<I>(2*perSide,tokenRows-base);
        const I half=(pairRows+1)/2, group=nodes.size();
        for (I side=0; side<2; ++side) {
          const I first=base+side*half;
          const I count=std::min<I>(half,base+pairRows-first);
          if (!count) continue;
          auto args = input, outs = outputs;
          for (auto &a : args) if (a.shape[0] != 1) a = sliceRows(a, first, count);
          for (auto &o : outs) o.shape[0] = count;
          auto values = add(name + ".tokens" + std::to_string(first), source,
                            args, outs, count, -1, side != 0, group);
          for (size_t i = 0; i < values.size(); ++i) pieces[i].push_back(values[i]);
        }
      }
      std::vector<Tensor> result;
      for (auto &p : pieces) result.push_back(concat(p));
      return result;
    }
    // Scalar broadcast is needed for row reductions. Decide tile geometry
    // from SRAM capacity here, rather than in the graph importer.
    if (source.find("reduce = true") != std::string::npos &&
        input[0].size() > target.memory().sram_depth_rows / 2) {
      I tile = std::max<I>(1, (target.memory().sram_depth_rows / 2) /
                                  input[0].shape[1]);
      std::vector<std::vector<Tensor>> pieces(outputs.size());
      for (I first = 0; first < input[0].shape[0]; first += tile) {
        I count = std::min(tile, input[0].shape[0] - first);
        std::vector<Tensor> args, outs = outputs;
        for (auto &a : input)
          args.push_back(sliceRows(a, first, count));
        for (auto &o : outs)
          if (o.shape[0] > 1)
            o.shape[0] = count;
        auto values = add(name + ".rows" + std::to_string(first), source, args,
                          outs, count);
        nodes.back().function->setAttr("ftlpu.imem_drain_after",mlir::UnitAttr::get(&context));
        for (size_t i = 0; i < values.size(); ++i)
          pieces[i].push_back(values[i]);
      }
      std::vector<Tensor> result;
      for (auto &p : pieces)
        result.push_back(concat(p));
      return result;
    }
    return add(name, source, std::move(input), std::move(outputs));
  }
};

bool packedActivationConsumer(fc::kernel::MatmulOp projection);
mlir::OwningOpRef<mlir::ModuleOp> linkConnectedGraph(
    std::unique_ptr<Planner> graph, std::vector<Tensor> finals, const GraphStage &stage,
    const GraphPolicy &policy, const PlacementChoices &placement,
    PlacementFeedback &feedback, bool hasNormHandoffs, I ffnCount, I deltaCount);
} // namespace ftlpu::connected
