#include "ftlpu/compiler/Dialect/Plan/Analysis/panel_query_plan.hpp"
#include "BlockFp8ActivationLowering.hpp"
#include "ftlpu/software/runtime/resident_column_map.hpp"
#include "ftlpu/compiler/Dialect/Kernel/Analysis/matmul_epilogue.hpp"
#include "ftlpu/compiler/Transforms/logical_kernel_graph.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/kernel_regions.hpp"
#include "ftlpu/compiler/Dialect/Kernel/IR/kernel_dialect.hpp"
#include "ftlpu/compiler/Dialect/Plan/IR/plan_dialect.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/normalization_handoff.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/recurrent_scan.hpp"
#include "ftlpu/compiler/Dialect/Kernel/Analysis/decoder_graph.hpp"
#include "ftlpu/compiler/Dialect/Tensor/IR/tensor_dialect.hpp"
#include "../../Schedule/Transforms/PhysicalStreamContext.hpp"
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
#include "ftlpu/vxm/column_program.hpp"
#endif

bool ftlpu::compiler::plan::supportsPanelQueryWords() {
#if defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS) && defined(FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL) && defined(FTLPU_EXPERIMENTAL_VXM_FP32_IO)
  return ftlpu::kVxmColumnMaxDelay==0;
#else
  return false;
#endif
}

namespace {
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
constexpr int columnGateFrames=ftlpu::kVxmColumnMaxDelay==0 ? 2 : 1;
#else
constexpr int columnGateFrames=1;
#endif
using fc::plan::depthwiseChannelTile;
void PlacementSlot::set(mlir::DictionaryAttr physical) const {
    auto p = reflect(physical);
    auto a = op->getAttr(attr);
    if (!member.empty()) {
      mlir::NamedAttrList fields(llvm::cast<mlir::DictionaryAttr>(a));
      fields.set(member, p);
      op->setAttr(attr, fields.getDictionary(op->getContext()));
    } else if (auto array = llvm::dyn_cast<mlir::ArrayAttr>(a)) {
      auto entries =
          llvm::SmallVector<mlir::Attribute>(array.begin(), array.end());
      mlir::NamedAttrList fields(llvm::cast<mlir::DictionaryAttr>(entries[0]));
      fields.set("placement", p);
      if (auto address = fields.get("address")) {
        mlir::NamedAttrList a(llvm::cast<mlir::DictionaryAttr>(address));
        mlir::Builder b(op->getContext());
        // A mirrored placement has two physical homes. The allocation's
        // scalar address names its original side; the placement carries both.
        if (text(p, "hemisphere") != "both")
          a.set("hemisphere", p.get("hemisphere"));
        a.set("slice", b.getI64IntegerAttr(slices(p).front()));
        a.set("bank", p.get("bank"));
        a.set("word", p.get("base_row"));
        fields.set("address", a.getDictionary(op->getContext()));
      }
      entries[0] = fields.getDictionary(op->getContext());
      op->setAttr(attr, mlir::ArrayAttr::get(op->getContext(), entries));
    } else {
      auto vector = llvm::dyn_cast<fc::kernel::VectorAluOp>(op);
      if (vector && attr == "ftlpu.vector_result_placement")
        for (auto &use : vector.getResult().getUses())
          if (auto user =
                  llvm::dyn_cast<fc::kernel::VectorAluOp>(use.getOwner()))
            user->setAttr(use.getOperandNumber() == 0
                              ? "ftlpu.vector_lhs_placement"
                              : "ftlpu.vector_rhs_placement",
                          p);
      op->setAttr(attr, p);
    }
  }

class Planner : public PhysicalGraph {
public:
  mlir::OwningOpRef<mlir::ModuleOp> kernelHandoffPlan;
  bool symbolicTilesOnly=false;
  bool useFifoPanels=false;
  bool allowIndependentTails=false;
  bool allowUnequalTails=false;
  bool usedUnequalTails=false;
  bool pairRemainderRows=false;
  bool usedRemainderRows=false;
  bool replayNativeRegions=false;
  std::vector<mlir::ModuleOp> savedNativeRegions;
  size_t nextNativeRegion=0;
  I scaledMatvecHeadLimit = 32;
  I maxScaledMatvecHeadsUsed = 0;
  bool retainedAcrossFfn = false;
  // Channel ownership for a Conv feeding a per-head scale is independent
  // of the byte-plane layout chosen for its output.
  std::map<I,I> convHeadWidths;
  I pairedHeadWidth(I channels) const {
    auto it=convHeadWidths.find(channels);
    return it!=convHeadWidths.end()?it->second:(distributedConvOutput?128:0);
  }
  I decodeHeadWidth = 0, decodeConvWidth = 0;
  bool allowPageFirst = true;
  bool usedLongProjectionBands = false;
  fc::plan::PlanRegionOp packedActivationRegion;
  bool replayActivationPages=false;
  // Enabled only by the Plan's explicit long/short K-page partition.
  bool canRetryRowFirst() const {
    return usedLongProjectionBands ||
        llvm::any_of(nodes, [](const Node &n) { return n.projectionWeightGroup >= 0; });
  }
  using PhysicalGraph::PhysicalGraph;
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
    if (parallel >= 0 && source.find("ftlpu.kernel.vector_alu") != std::string::npos)
      n.function->setAttr("ftlpu.vector_token_partition", mlir::BoolAttr::get(&context, true));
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
    if (symbolicTilesOnly) {
      std::string operations;
      for (auto &op:n.function.front().without_terminator()) {
        if (!operations.empty()) operations+=", ";
        operations+=op.getName().getStringRef().str();
        if (auto kind=op.getAttrOfType<mlir::StringAttr>("kind"))
          operations+="("+kind.getValue().str()+")";
      }
      throw std::runtime_error("Kernel -> Plan has no symbolic port interface for tile "+n.name+
                               " ["+operations+"]");
    }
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
  // Without a FIFO transpose there is no packed-to-scalar SXM macro.
  // A depthwise filter has no inter-channel dependencies. Replicating its
  // input and taps per channel lets the ordinary BF16 filter produce the
  // scalar words required by a tokenwise recurrence, including its rounding.
  std::optional<Tensor> lowerScalarFilter(fc::kernel::DepthwiseConv1DOp conv,
      const std::string &name,const std::string &source,const Tensor &x,const Tensor &weight) {
    const I word=target.memory().bytes_per_word, depth=target.memory().words_per_bank;
    if(ftlpu::hw::config::kSxmUseFifo || word!=32 || distributedConvOutput ||
       x.external() || x.dtype!="bf16" || x.shape.size()!=2 || x.refs.empty() ||
       !weight.external() || weight.dtype!="bf16" || !weight.sourceContiguous ||
       weight.shape!=V{x.shape[1],4} || x.shape[1]%word || conv.getActivation()!="none")
      return {};
    const I rows=x.shape[0], channels=x.shape[1], taps=weight.shape[1];
    if(rows<=0 || channels<=0 || rows>depth-(taps-1)) return {};
    auto isView=[](mlir::Operation *op) {
      return llvm::isa<fc::kernel::SliceRowsOp,fc::kernel::ReshapeOp,
                       fc::kernel::TransposeOp,fc::kernel::IndexedViewOp>(op);
    };
    mlir::Value edge=conv.getResult();
    while(edge.hasOneUse()) {
      auto *user=*edge.getUsers().begin();
      if(!isView(user) || user->getNumOperands()!=1) return {};
      edge=user->getResult(0);
    }
    if(edge.use_empty()) return {};
    auto scan=llvm::dyn_cast<fc::kernel::GatedDeltaRuleOp>(*edge.getUsers().begin());
    if(!scan || scan->getOperand(0)!=edge || scan->getOperand(1)!=edge ||
       !llvm::all_of(edge.getUses(),[&](mlir::OpOperand &u) {
         return u.getOwner()==scan.getOperation() && u.getOperandNumber()<2;
       }) || scan->hasAttr("chunk_size") ||
       !llvm::cast<mlir::RankedTensorType>(scan->getOperand(5).getType()).getElementType().isF32())
      return {};
    auto function=conv->getParentOfType<mlir::func::FuncOp>();
    for(auto *op:{function.getOperation(),function->getParentOp()}) {
      if(op->hasAttr("ftlpu.gdn_chunk_size"))return {};
      if(auto policy=op->getAttrOfType<mlir::StringAttr>("ftlpu.gdn_prefill_strategy");
         policy && policy.getValue()!="tokenwise")return {};
    }
    // Preserve logical external bindings, in particular the history state.
    // Do not change the ingress of an activation shared with another operator.
    const auto sources=x.refs.producers();
    llvm::SmallDenseSet<mlir::Value,16> visited;
    for(auto key:sources) {
      const auto &join=nodes.at(key.first);
      if(key.second || join.module || join.inputs.size()!=1 || join.mirroredJoin) return {};
      const auto &v=join.inputs[0];
      if(!v.external() || !v.sourceContiguous || v.dtype!="bf16" || v.shape.size()!=2 ||
         v.shape[1]!=channels || v.size()>depth || v.constant>=I(function.getNumArguments()))
        return {};
      llvm::SmallVector<mlir::Value> work{function.getArgument(v.constant)};
      while(!work.empty()) {
        auto value=work.pop_back_val();
        if(!visited.insert(value).second)continue;
        for(auto *user:value.getUsers()) {
          if(user==conv.getOperation() || llvm::isa<mlir::func::ReturnOp>(user))continue;
          if(!isView(user))return {};
          work.push_back(user->getResult(0));
        }
      }
    }
    const I tile=std::min<I>(fc::depthwiseConvBlocksPerEpoch(rows),depth/(rows+(taps-1)));
    if(tile<=0 || sources.empty())return {};
    for(auto key:sources)nodes[key.first].replicatedBf16Words=true;
    std::vector<Tensor> pieces;
    for(I first=0;first<channels;first+=tile) {
      const I count=std::min(tile,channels-first), width=count*word;
      V activations,weights,representatives;
      for(I t=0;t<rows;++t)
        for(I c=0;c<count;++c) {
          activations.insert(activations.end(),word,t*channels+first+c);
          representatives.push_back(t*width+c*word);
        }
      for(I c=first;c<first+count;++c)
        for(I lane=0;lane<word;++lane)
          for(I j=0;j<taps;++j)weights.push_back(c*taps+j);
      Tensor out;out.dtype="bf16";out.shape={rows,width};
      auto result=add(name+".scalar_words"+std::to_string(first),source,
                      {view(x,activations,out.shape),view(weight,weights,{width,taps})},{out});
      nodes.back().replicatedBf16Words=true;
      pieces.push_back(view(result.front(),representatives,{rows,count}));
    }
    strategySelections.push_back(J{{"node",name},{"selected","depthwise_scalar_words"},
        {"lanes",word},{"channels_per_tile",tile}});
    return concat(pieces,1);
  }
  // A feature slice can start inside a physical word (e.g. the second
  // half of a packed gated projection). Open aligned source words in the
  // FIFO, select whole feature rows, then pack them into destination lanes.
  bool needsPlanarReblock(const Tensor &value) const {
    const I word=target.memory().bytes_per_word;
    if (value.external() || word<=32 || value.dtype!="bf16" || value.shape.size()!=2 ||
        value.shape[1]>word || value.shape[0]>word || value.refs.empty()) return false;
    const I width=value.shape[1];
    for (I r=0;r<value.size();r+=width) {
      const auto a=value.refs[r];
      const auto &src=nodes.at(a.node).outputs.at(a.output);
      if (src.shape.size()!=2 || src.dtype!=value.dtype) return false;
      const auto col=a.index%src.shape[1];
      if (col%word || col+width>src.shape[1]) return true;
      for (I i=1;i<width;++i) {
        auto b=value.refs[r+i];
        if (b.node!=a.node || b.output!=a.output || b.index!=a.index+i) return true;
      }
    }
    return false;
  }
  // Reblock a logical rectangle whose rows consist of one or more
  // contiguous spans of planar words. A FIFO opens the source columns,
  // another packs the selected features. Grouping by span geometry keeps
  // different offsets (including straddled rows) out of the same capture.
  Tensor reblockPlanarRows(const std::string &name,const Tensor &value,bool zeroTail) {
    const I word=target.memory().bytes_per_word, width=value.shape[1], rows=value.shape[0];
    if (value.external() || value.dtype!="bf16" || width>word || rows>word ||
        !width || !rows || I(value.refs.size())!=value.size())
      throw std::runtime_error("invalid planar reblock rectangle at "+name);
    std::map<V,V> groups;
    for (I row=0;row<rows;++row) {
      V spans;
      for (I c=0;c<width;) {
        const Ref a=value.refs[row*width+c];
        const auto &src=nodes.at(a.node).outputs.at(a.output);
        if (src.shape.size()!=2 || src.dtype!=value.dtype || a.index<0 || a.index>=src.size())
          throw std::runtime_error("invalid planar span source at "+name);
        const I prefix=(a.index%src.shape[1])%word;
        I end=std::min({word-prefix,width-c,src.shape[1]-a.index%src.shape[1]});
        for (I j=1;j<end;++j) {
          auto b=value.refs[row*width+c+j];
          if (b.node!=a.node || b.output!=a.output || b.index!=a.index+j) {end=j;break;}
        }
        spans.insert(spans.end(),{c,prefix,end});
        c+=end;
      }
      groups[spans].push_back(row);
    }
    std::vector<Tensor> result(rows);
    for (const auto &[spans,order]:groups) {
      const auto tag=name+".r"+std::to_string(order.front());
      std::vector<Tensor> parts;
      for (I j=0;j<I(spans.size());j+=3) {
        const I c=spans[j],prefix=spans[j+1],length=spans[j+2];
        Tensor page;page.shape={I(order.size()),prefix+length};page.dtype=value.dtype;
        for (I row:order) {
          const Ref a=value.refs[row*width+c];
          page.refs.append(nodes.at(a.node).outputs.at(a.output).refs,a.index-prefix,prefix+length);
        }
        auto feature=planarGatherTranspose(tag+".open"+std::to_string(c),std::move(page),
                                           I(order.size()),false);
        parts.push_back(sliceRows(feature,prefix,length));
      }
      auto packed=zeroTail?paddedWordTranspose(tag+".pack",concat(parts),true):
          planarGatherTranspose(tag+".pack",concat(parts),width,true);
      for (I i=0;i<I(order.size());++i) result[order[i]]=sliceRows(packed,i,1);
    }
    return concat(result);
  }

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
    if (nodes.at(first.node).planarBf16Product && needsPlanarReblock(value)) {
      auto packed=reblockPlanarRows(name,value,false);
      return packed.refs.producers().size()==1 ? packed : join(packed,name,true);
    }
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
  // Use native row feedback in K order. Tile only independent columns,
  // so a partial sum never crosses an image or precision boundary.
  const I word=target.memory().bytes_per_word;
  std::vector<Tensor> rows;
  for(I i=0;i<m;++i) {
    std::vector<Tensor> tiles;
    auto lhs=deltaTranspose(sliceRows(a,i,1));
    for(I j=0;j<n;j+=word) {
      const auto tile=name+".r"+std::to_string(i)+".c"+std::to_string(j);
      tiles.push_back(nativeDotRows(tile,sliceColumns(b,j,std::min(word,n-j)),lhs));
    }
    rows.push_back(concat(tiles,1));
  }
  return concat(rows);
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
        row=planarAlu(prefix+".decay.mul"+std::to_string(i),row,sliceRows(decay,i,1),"multiply");
        std::vector<float> unit(width,0); unit[i]=1;
        row=planarAlu(prefix+".decay.diag"+std::to_string(i),row,deltaConstant({1,width},unit),"add");
        decayRows.push_back(row);
      }
      const auto allDecay=concat(decayRows);
      const auto gamma=sliceColumns(allDecay,gammaColumn,1);
      const auto r=sliceColumns(allDecay,0,chunk);
      auto gram=deltaProduct(prefix+".KKt",k,deltaTranspose(k));
      auto l=planarAlu(prefix+".gram_decay",gram,r,"multiply");
      l=planarAlu(prefix+".gram_beta",l,beta,"multiply");
      // Forward substitution reads only strictly lower entries of L.
      auto history=deltaProduct(prefix+".KS",k,state);
      history=planarAlu(prefix+".history_decay",history,gamma,"multiply");
      auto rhs=planarAlu(prefix+".rhs_subtract",v,history,"subtract");
      rhs=planarAlu(prefix+".rhs_beta",rhs,beta,"multiply");
      std::vector<Tensor> solved;
      for (I i=0; i<chunk; ++i) {
        auto di=sliceRows(rhs,0,1); solved.push_back(di);
        const I remaining=chunk-i-1;
        if (!remaining) break;
        auto column=sliceColumns(sliceRows(l,i+1,remaining),i,1);
        auto correction=planarAlu(prefix+".solve.mul"+std::to_string(i),
            deltaBroadcast(di,{remaining,vd}),column,"multiply");
        rhs=planarAlu(prefix+".solve.sub"+std::to_string(i),
            sliceRows(rhs,1,remaining),correction,"subtract");
      }
      const auto d=concat(solved);
      auto attention=deltaProduct(prefix+".QKt",q,deltaTranspose(k));
      attention=planarAlu(prefix+".causal_decay",attention,r,"multiply");
      auto output=deltaProduct(prefix+".local_output",attention,d);
      auto prior=deltaProduct(prefix+".QS",q,state);
      prior=planarAlu(prefix+".output_decay",prior,gamma,"multiply");
      output=planarAlu(prefix+".output_add",output,prior,"add");
      chunks.push_back(planarImmediate(prefix+".output_cast",output,"multiply",1.f,outputs[0].dtype));
      auto lastR=deltaTranspose(sliceRows(r,chunk-1,1));
      auto scaledD=planarAlu(prefix+".state_delta_decay",d,lastR,"multiply");
      auto update=deltaProduct(prefix+".state_product",deltaTranspose(k),scaledD);
      state=planarAlu(prefix+".state_decay",state,sliceRows(gamma,chunk-1,1),"multiply");
      state=planarAlu(prefix+".state_add",state,update,"add");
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
    const bool streamTransposed = nativeBf16 && transpose && k>=32 &&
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
              } else if(nativeBf16 && k==32 && batches==2 && m==32 &&
                 (output.dtype=="f32" || output.dtype=="bf16") && target.throughput().mxms_per_hemisphere==1 &&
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
  #include "ColumnAffineLowering.inc"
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
  const I m=columnRows();
  if(part.external() || whole.external() || part.shape.size()!=2 ||
     part.shape[0]!=m || part.shape[1]<=0 || part.shape[1]>word ||
     whole.shape!=V{m,word} || I(part.refs.size())!=part.size() ||
     I(whole.refs.size())!=whole.size())return false;
  for(I row=0;row<m;++row)for(I col=0;col<part.shape[1];++col) {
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
      writer.replicateColumns && !ref.index && y.shape==V{columnRows()/2,2*word}) {
    auto rows=concat({sliceColumns(y,0,word),sliceColumns(y,word,word)});
    if(matchesWordPrefix(value,rows,word))return y;
  } else if(writer.function && y.shape==V{columnRows(),2*word} && ref.index<=word &&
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
  #include "VideoBoundaryLowering.inc"
  #include "EngramGraphLowering.inc"
  #include "CsaCompressorGraphLowering.inc"
  #include "IndexerGraphLowering.inc"
  #include "NativeVectorGraph.inc"

  std::vector<Tensor> lower(const J &j, std::vector<Tensor> input,
                            std::vector<Tensor> outputs, bool privateProjectionInput=false,
                            bool narrowFinalPageSum=false) {
    auto source = j.getString("kernel")->str(),
         name = j.getString("name")->str();
    auto parsed = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
    if (!parsed) throw std::runtime_error("invalid kernel subgraph: " + name);
    auto parsedFunction = *parsed->getOps<mlir::func::FuncOp>().begin();
    if(columnAffine)return {lowerAffineColumns(name,parsedFunction,input)};
    // Expand composite gates before partitioning into resident VXM
    // regions. An arbitrary semantic DAG is not a single native frame.
    if (target.memory().bytes_per_word>32 &&
        llvm::all_of(parsedFunction.front(),[](mlir::Operation &op) {
          return llvm::isa<fc::kernel::VectorAluOp,mlir::func::ReturnOp>(op);
        }) && llvm::any_of(parsedFunction.getOps<fc::kernel::VectorAluOp>(),[](auto op) {
          return op.getKind()=="softplus" || op.getKind()=="sigmoid";
        })) {
      if (mlir::failed(fc::expand_kernel_vector_semantics(parsedFunction)))
        throw std::runtime_error("cannot expand composite vector region "+name);
      return nativeVectorRegion(name,parsedFunction,input);
    }
    if(llvm::all_of(parsedFunction.front(),[](mlir::Operation &op) {
         return llvm::isa<fc::kernel::VectorAluOp,mlir::func::ReturnOp>(op);
       }) && llvm::any_of(parsedFunction.getOps<fc::kernel::VectorAluOp>(),[&](auto op) {
         const auto k=op.getKind();
         // Keep the native two-head BF16 WS contraction when its port
         // contract is satisfied. Other scans/products decompose before allocation.
         if(k=="head_matmul" && parsedFunction.front().getOperations().size()==2 &&
            op.getLhs().getType().getElementType().isBF16() &&
            op.getRhs().getType().getElementType().isBF16() &&
            target.memory().bytes_per_word==32) return false;
         return fc::native::scan(k) || fc::native::headProduct(k);
       })) return nativeVectorRegion(name,parsedFunction,input);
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
          op && !op.getReduce() && op.getUseImmediate() && op.getKind()=="log") {
        const auto &x=input.at(llvm::cast<mlir::BlockArgument>(op.getLhs()).getArgNumber());
        auto value=planarImmediate(name+".log",x,"log");
        return {outputs[0].dtype=="f32"?value:planarImmediate(name,value,"cast",0.f,outputs[0].dtype)};
      }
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
            const bool packedRows=nativeGate && !part.external() && part.shape[1]==word &&
                part.shape[0]>=4 && part.shape[0]%2==0 && part.shape[0]<word/4;
            auto x=packedRows?join(pairedRowView(part),tile+".x",true):
                alignActivationColumns(part,tile+".x",previous,completeWord,extendRows,nativeGate && useFifoPanels);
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
            // Establish the paired layout once, before both readers of x.
            const bool dual=packedRows || (pairedSiLU && x.shape.size()==2 && x.shape[1]==word);
            const I dualStart=nodes.size();
            if(dual && !packedRows)x=pairedRowView(x);
            if (nativeGate) strategySelections.push_back(J{{"node",tile},
                {"selected",packedRows?"paired_gate_ingress":dual?"paired_gate_rows":"planar_gate"},
                {"rows",part.shape[0]},{"columns",part.shape[1]}});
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
            // Short paired tiles can compute the same FP32 denominator
            // in both frames. This keeps seed and denominator on the
            // same reader without moving a complete planar FP32 tile.
            auto denom=packedRows ?
                pointwiseChain(tile+".denom",half,half,"multiply",false,0.f,"f32",false,{{"add",1.f}}) :
                planarImmediate(tile+".denom",t,"add",1.f);
            auto seed=packedRows ?
                pointwiseChain(tile+".reciprocal",half,half,"multiply",false,0.f,"f32",false,
                               {{"add",1.f},{"reciprocal"}}) :
                planarImmediate(tile+".reciprocal",denom,"reciprocal");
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
            if (mxmBufferOverlap && (overlap ? overlap.getValue() : packedRows) && !part.external() &&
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
          target.memory().bytes_per_word>=32) {
        if (mlir::failed(op.verify())) throw std::runtime_error("invalid row softmax");
        return {lowerPlanarRowSoftmax(name,&input[0],op.getScale().convertToFloat())};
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
      // An external projection accumulator may span many channel words.
      // Preserve its FP32 row stride and round once per live lane. Fragmenting
      // only the rows would leave the consumer with an unbound wide layout.
      if (auto cast=llvm::dyn_cast<fc::kernel::VectorAluOp>(operation);
          cast && cast->hasAttr("ftlpu.vector_require_fp32") &&
          cast.getKind()=="cast" && cast.getUseImmediate() && !cast.getReduce() &&
          cast.getLhs()==cast.getRhs() && input.size()==1 && input[0].external() &&
          input[0].dtype=="f32" && input[0].shape.size()==2 && outputs.size()==1 &&
          outputs[0].dtype=="bf16" && outputs[0].shape==input[0].shape &&
          input[0].shape[1]>target.memory().bytes_per_word &&
          policies.get("ftlpu.vxm_output_each") && policies.get("ftlpu.vxm_rne_boundaries")) {
        if (mlir::failed(cast.verify())) throw std::runtime_error("invalid planar cast");
        const auto &x=input[0];
        const I word=target.memory().bytes_per_word;
        const I span=std::min<I>(1023,target.memory().words_per_bank);
        std::vector<Tensor> bands;
        for (I r=0;r<x.shape[0];r+=span) {
          auto band=sliceRows(x,r,std::min(span,x.shape[0]-r));
          std::vector<Tensor> cols;
          for (I c=0;c<x.shape[1];c+=word) {
            const auto tile=name+".r"+std::to_string(r)+".c"+std::to_string(c);
            auto part=sliceColumns(band,c,std::min(word,x.shape[1]-c));
            cols.push_back(planarImmediate(tile,part,"cast",0.f,"bf16"));
          }
          bands.push_back(concat(cols,1));
        }
        return {concat(bands)};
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
        // The resident repeat field is narrower than a MAX bank. Keep
        // complete producer words together when splitting long row domains.
        const I bandRows=(pairedBands || stripedBiasedAttention ||
                          left.shape[0]>fc::native::maxResidentRows) ?
            std::min({depth,word,I(fc::native::maxResidentRows)}) : depth;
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
               target.memory().hemispheres==2 && target.streams().streams_per_direction>=32 && word>32 && (count*2>=word || (n==word && count<word/4 && op.getKind()=="multiply")) && a.dtype=="bf16" && b.dtype=="bf16" &&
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
      if(auto norm=llvm::dyn_cast<fc::kernel::L2NormOp>(operation);
         norm && input[0].dtype=="bf16")
        return {nativeNormRows(name,input[0],nullptr,norm.getEpsilon().convertToFloat(),
                               norm.getScale().convertToFloat())};
      if(auto gate=llvm::dyn_cast<fc::kernel::SigmoidMultiplyOp>(operation)) {
        auto arg=[&](mlir::Value v){return input.at(llvm::cast<mlir::BlockArgument>(v).getArgNumber());};
        auto factor=planarImmediate(name+".factor",arg(gate.getGate()),"sigmoid");
        return {planarBinaryResult(name,arg(gate.getInput()),factor,"multiply",outputs[0].dtype)};
      }
      if(llvm::isa<fc::kernel::SwishOp>(operation)) {
        auto factor=planarImmediate(name+".factor",input[0],"sigmoid");
        return {planarBinaryResult(name,input[0],factor,"multiply",outputs[0].dtype)};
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
          if(stripedBiasedAttention)return {stripedRowNorm(name,x,gain,epsilon)};
          if(x.shape[1]>=tile)return {residentRowNorm(name,x,gain,epsilon)};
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
            tile==32 && x.shape[1]%tile==0 && outputs[0].dtype=="bf16") {
          auto rows=x.shape[0]<tile ? publicTokenRows(name+".token_rows",x) : x;
          return {lowerResidentRmsNorm(name,rows,gain,op.getEpsilon().convertToFloat())};
        }
        if (x.dtype=="bf16" && gain.dtype=="f32" && gain.external() &&
            outputs[0].dtype=="bf16" && supportsPlanarRmsNorm())
          return {nativeNormRows(name,x,&gain,op.getEpsilon().convertToFloat(),1.f)};
        if (x.dtype=="bf16" && (gain.dtype=="f32" || !aligned) && supportsPlanarRmsNorm())
          return {lowerPlanarRmsNorm(name,x,gain,op.getEpsilon().convertToFloat(),outputs[0].dtype)};
      }
      if (auto bias=llvm::dyn_cast<fc::kernel::BiasAddOp>(operation);
          bias && bias.getResult().getType().getElementType().isF32()) {
        if (mlir::failed(bias.verify())) throw std::runtime_error("invalid FP32 bias signature");
        auto arg=[&](mlir::Value v) {return input.at(llvm::cast<mlir::BlockArgument>(v).getArgNumber());};
        auto row=arg(bias.getBias());
        row.shape={1,row.size()};
        return {planarAlu(name,arg(bias.getInput()),row,"add")};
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
        if (!paired && blocks==1 && word>32 && rows%2==0 &&
            rows>=target.throughput().tile_rows && rows/2<=1023 && !x.refs.empty()) {
          // Run both serial frames on independent halves of M. The
          // second reader is opposite the first writer. Only the final
          // BF16 words need replication. Prove every live lane before
          // using the unused suffix of a physical MXM result word.
          const auto ref=x.refs.front();
          if (ref.node>=0 && nodes.at(ref.node).planarBf16Product && ref.index==0) {
            const auto &physical=nodes.at(ref.node).outputs.at(ref.output);
            if (physical.shape==V{rows,word} && physical.dtype=="f32" &&
                [&] {
                  for(I row=0;row<rows;++row)for(I c=0;c<cols;++c) {
                    const auto r=x.refs.at(row*cols+c);
                    if(r.node!=ref.node || r.output!=ref.output || r.index!=row*word+c)return false;
                  }
                  return true;
                }()) {
              auto left=pairedRowView(physical);
              auto sum=planarAlu(name+".add",left,concat({table,table},1),"add");
              pairResidentColumns(nodes.back(),0,false);
              nodes.back().pairedBiasSum=true;
              auto rounded=planarImmediate(name+".rne",sum,"multiply",1.f,"bf16");
              pairResidentColumns(nodes.back(),1,true);
              return {concat({sliceColumns(rounded,0,cols),sliceColumns(rounded,word,cols)})};
            }
          }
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
            pieces.push_back(planarBinaryResult(part,lhs,rhs,"add","bf16"));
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
          Node n;n.name=first==0 && end==blocks?name:name+".block"+std::to_string(first);
          n.projectionBias=true;n.biasWordOffset=first;
          n.inputs={sliceColumns(x,first*word,std::min(cols,end*word)-first*word),table};
          for(I block=first;block<end;++block) {
            n.outputs.push_back(output(nodes.size(),block-first,{rows,word},"bf16"));
            pieces.push_back(sliceColumns(n.outputs.back(),0,std::min(word,cols-block*word)));
          }
          nodes.push_back(std::move(n));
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
        // For short sequences on wide words, keep the channels on lanes
        // when the coefficients are constants and each head has whole words.
        // Every token is independent, including the final short tile.
        const bool expansion=llvm::isa<fc::kernel::HcPostOp>(operation);
        const auto &residual=arguments[expansion?1:0];
        const I word=target.memory().bytes_per_word, hidden=residual.shape.back();
        if((expansion || llvm::isa<fc::kernel::HcPreOp>(operation)) &&
           word>32 && live<32 && hidden%word==0 && hidden/word<=target.memory().words_per_bank &&
           arguments.back().external() && (!expansion || arguments[2].external())) {
          std::vector<Tensor> rows;
          for(I token=0;token<live;++token) {
            std::vector<Tensor> parts;
            for(const auto &arg:arguments) {
              auto shape=arg.shape;shape.front()=1;
              const I width=arg.size()/live;
              parts.push_back(view(arg,range(width,token*width),shape));
            }
            auto result=lowerSingleTokenHc(name+".t"+std::to_string(token),parts,expansion);
            result.shape={1,result.size()};
            rows.push_back(result);
          }
          auto result=concat(rows);
          result.shape=outputs.front().shape;
          return {result};
        }
        if(live==1 && llvm::isa<fc::kernel::HcPreOp>(operation)) {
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
          result=lowerHcMixes(name,arguments,op.getIterations(),op.getEpsilon().convertToFloat(),op.getNormEpsilon().convertToFloat(),live);
        else if(llvm::isa<fc::kernel::HcPreOp>(operation))result={lowerHcPre(name,arguments[0],arguments[1],live)};
        else {
          auto tile=operation->getAttrOfType<mlir::IntegerAttr>("planned_residual_channel_tile");
          if (!tile) throw std::runtime_error("mHC Post requires the saved residual channel tile");
          result={lowerHcPost(name,arguments,tile.getInt(),live)};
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
        const auto &x=input[arg(op.getInput())],&w=input[arg(op.getWeights())];
        const I inWidth=x.shape[1]/groups,outWidth=w.shape[0]/groups;
        std::vector<Tensor> results;
        const auto perGroup=(outWidth/32)*(inWidth/32);
        if (!scales.hasUnboundPayload() && I(decoded.size())!=groups*perGroup)
          throw std::runtime_error("FP8 scale payload disagrees with the group grid");
        for(I group=0;group<groups;++group) {
          auto output=outputs[0];output.shape[1]=outWidth;
          mlir::NamedAttrList config;
          config.set("unit",b.getStringAttr("MXM"));
          config.set("rhs_scale",b.getF32FloatAttr(1.f));
          config.set("planned_page_columns",planned);
          for (auto key:{"planned_bandwidth_pages","planned_page_widths","planned_page_k"})
            if (auto attr=op->getAttr(key)) config.set(key,attr);
          config.set("ftlpu.fp8_scale_parameter",b.getI64IntegerAttr(scales.constant));
          config.set("ftlpu.fp8_scale_first_row",b.getI64IntegerAttr(group*(outWidth/32)));
          if (!scales.hasUnboundPayload()) config.set("rhs_block_scales",b.getDenseF32ArrayAttr(
              llvm::ArrayRef<float>(decoded).slice(group*perGroup,perGroup)));
          const auto label=groups==1?name:name+".group"+std::to_string(group);
          results.push_back(lowerProjection(label,groups==1?x:sliceColumns(x,group*inWidth,inWidth),
              deltaTranspose(groups==1?w:sliceRows(w,group*outWidth,outWidth)),output,
              config.getDictionary(&context),quantizeActivation));
        }
        return {groups==1?results.front():concat(results,1)};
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
      if(auto core=llvm::dyn_cast<fc::kernel::AttentionCoreOp>(parsedFunction.front().front())) {
        if(mlir::failed(core.verify()))throw std::runtime_error("invalid attention core signature");
        const auto cfg=core.getConfig();
        auto size=[&](llvm::StringRef key) {return cfg.getAs<mlir::IntegerAttr>(key).getInt();};
        auto operand=[&](mlir::Value v) {
          return input.at(llvm::cast<mlir::BlockArgument>(v).getArgNumber());
        };
        const auto scale=cfg.getAs<mlir::FloatAttr>("scale");
        const auto causal=cfg.getAs<mlir::BoolAttr>("causal");
        if(core.getSinkValues() || cfg.get("attention_strategy") || !scale || !causal)
          throw std::runtime_error("attention core needs logical QKV rows with explicit scale and causal mode");
        const I heads=size("query_heads"),kv=size("kv_heads"),dim=size("head_dim");
        const I valid=size("actual_kv_len"),tokens=size("seq_len");
        Tensor q=operand(core.getQuery()),k=sliceRows(operand(core.getKey()),0,valid),
            v=sliceRows(operand(core.getValue()),0,valid),out=outputs.at(0);
        q.shape=out.shape={1,tokens,heads,dim};
        k.shape=v.shape={1,valid,kv,dim};
        auto result=lowerFlashAttention(name,q,k,v,out,scale.getValueAsDouble(),causal.getValue(),
            size("position_offset"),cfg.getAs<mlir::DenseF32ArrayAttr>("attention_sinks"));
        result.shape=outputs[0].shape;
        return {result};
      }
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
      return nativeScaledMatvec(name,input,outputs,groupOffset);
    }
    if (input.size()==1 && outputs.size()==1 && llvm::all_of(parsedFunction.front(),[](mlir::Operation& op) {
          return llvm::isa<fc::kernel::ReshapeOp,mlir::func::ReturnOp>(op);
        })) return {view(input[0],range(input[0].size()),outputs[0].shape)};
    if(parsedFunction.front().getOperations().size()==2 && input.size()==2 && outputs.size()==1)
      if(auto op=llvm::dyn_cast<fc::kernel::ElementwiseOp>(parsedFunction.front().front())) {
        const auto arg=[](mlir::Value v){return llvm::cast<mlir::BlockArgument>(v).getArgNumber();};
        return {planarBinaryResult(name,input[arg(op.getLhs())],input[arg(op.getRhs())],
                                   op.getKind().str(),outputs[0].dtype)};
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
      if (hidden <= batch && patterns.ffns.size()==1 && outputs.size()==1 &&
          input.size()==4 && ffn.gate.getLhs()==ffn.up.getLhs() &&
          ffn.gate.getLhs().getType().getElementType().isBF16() &&
          ffn.gate.getRhs().getType().getElementType().isInteger(8) &&
          ffn.gate.getResult().getType().getElementType().isBF16() &&
          ffn.multiply.getResult().getType().getElementType().isBF16()) {
        auto arg=[&](mlir::Value v)->const Tensor& {
          return input.at(llvm::cast<mlir::BlockArgument>(v).getArgNumber());
        };
        auto project=[&](const char *label,fc::kernel::MatmulOp op,const Tensor &x) {
          Tensor out;out.shape={I(op.getM()),I(op.getN())};out.dtype="bf16";
          return lowerProjection(name+label,x,arg(op.getRhs()),out,op->getAttrDictionary());
        };
        const auto &x=arg(ffn.gate.getLhs());
        auto gate=project(".gate",ffn.gate,x);
        auto up=project(".up",ffn.up,x);
        auto factor=planarImmediate(name+".sigmoid",gate,"sigmoid");
        auto narrowed=planarBinaryResult(name+".silu",gate,factor,"multiply","bf16");
        auto product=planarBinaryResult(name+".product",narrowed,up,"multiply","bf16");
        return {project(".down",ffn.output,product)};
      }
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
      const I lanes=target.memory().bytes_per_word;
      // Preserve the aligned channel boundaries of a multi-page
      // projection and its causal history. A ragged final page must
      // own a distinct word; a flat rows*width allocation cannot do so.
      if (lanes>32 && width>lanes && input[0].dtype=="bf16" && !input[0].external() &&
          input[1].external() && input[1].shape[0]==width && input[0].shape==outputs[0].shape &&
          input[0].refs.producers().size()>1) {
        std::vector<Tensor> filtered;
        for (I c=0;c<width;c+=lanes) {
          const I count=std::min(lanes,width-c);
          auto dst=outputs[0];dst.shape[1]=count;
          filtered.push_back(add(name+".channel"+std::to_string(c),source,
              {sliceColumns(input[0],c,count),sliceRows(input[1],c,count)},{dst}).front());
        }
        return {concat(filtered,1)};
      }
      if(input[0].dtype=="bf16" &&
         input[0].shape[0]*((width+lanes-1)/lanes)<=target.memory().words_per_bank &&
         4*((width+lanes-1)/lanes)<=target.memory().words_per_bank)
        return add(name,source,input,outputs);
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
      if(input[5].dtype=="f32" && input[0].dtype=="bf16" &&
         (!strategy || strategy.getValue()=="tokenwise") && !delta->hasAttr("chunk_size") &&
         !function->hasAttr("ftlpu.gdn_chunk_size")) {
        const I word=target.memory().bytes_per_word;
        const I depth=target.memory().words_per_bank;
        const I k=delta.getKeyDim(),v=delta.getValueDim();
        if (word>32) {
          mlir::NamedAttrList wide(policies);
          wide.set("ftlpu.sxm_wide",mlir::BoolAttr::get(&context,true));
          policies=wide.getDictionary(&context);
        }
        const I columns=(v+word-1)/word, tokens=input[0].shape[0];
        const auto spill=policies.getAs<mlir::BoolAttr>("ftlpu.vector_bf16_spill");
        const fc::plan::RecurrentScanReduction reduction(k,v,tokens==1 && spill && spill.getValue());
        const I scanFrames=reduction.frames()*columns;
        // Let Plan bind the recurrence's scalar and packed ports together.
        // The explicit decode reload contract must survive region selection.
        if((heads==1 || v%word==0) && heads*k*columns<=depth &&
           tokens*heads*k<=depth && k<=fc::native::maxResidentRows &&
           scanFrames*heads*tokens<=target.icu_memory().vxm_imem_depth)
          return add(name,source,input,outputs);
        // A partial V word must never alias the next head. Partition
        // independent heads into ordinary one-head fixed-port regions.
        if(k*columns<=depth && k<=fc::native::maxResidentRows) {
          // Keep a complete K reduction. Partition independent heads first,
          // then bound the time axis by the Q/K broadcast and image budgets.
          // Two scalar broadcasts share the working set with the
          // value-column stripes of a multi-word state. Limit each
          // window so those stripes do not exhaust the reader homes.
          const I stagingRows=heads>1 && tokens>1 ? depth/std::max<I>(2,columns) : depth;
          I window=std::min<I>({tokens,stagingRows/k,target.icu_memory().vxm_imem_depth/scanFrames});
          while (window>1 && tokens%window) --window;
          if(window>0 && (heads>1 || window<tokens) && (window>1 || tokens==1))
            return splitDeltaHeads(name,input,heads,k,v,window);
        }
        if(tokens==1 && spill && spill.getValue())
          throw std::runtime_error("GDN BF16 reload requires a resident fixed-port scan");
        return nativeDeltaScan(name,input,heads,k,v);
      }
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
        return !vector.getReduce() && !fc::native::scan(vector.getKind()) &&
            !fc::native::headProduct(vector.getKind());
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
#include "ProjectionSolveOverlap.inc"
#include "ProjectionConvOverlap.inc"
using fc::plan::NormalizationHandoff;
using fc::plan::KernelPlanIds;
using fc::plan::chooseNormalizationHandoff;
using fc::plan::emitNormalizationPlan;
using fc::plan::readNormalizationPlan;

struct NormalizationHandoffRetry : std::runtime_error {
  using std::runtime_error::runtime_error;
};

Tensor reorderChannelAxis(const Tensor &value, const V &order, bool firstAxis) {
  V indices;
  indices.reserve(value.size());
  for (I r=0;r<value.shape[0];++r)
    for (I c=0;c<value.shape[1];++c)
      indices.push_back(firstAxis ? order[r]*value.shape[1]+c : r*value.shape[1]+order[c]);
  return view(value,indices,value.shape);
}
#include "ProjectionVectorOverlap.inc"

static void applyGraphOrder(Planner &planner,std::vector<Tensor> &finals,const V &order) {
  const I count=planner.nodes.size();
  V remap(count);for(I i=0;i<count;++i)remap[order[i]]=i;
  const auto tensor=[&](Tensor &t){t.refs.remapNodes([&](I n){return n<0?n:remap[n];});};
  std::vector<Node> reordered;reordered.reserve(count);
  for(I old:order) {
    auto &n=planner.nodes[old];
    for(auto &t:n.inputs)tensor(t);for(auto &t:n.outputs)tensor(t);
    if(n.materializedView)tensor(*n.materializedView);
    for(I *id:{&n.parallel,&n.pointwiseGroup,&n.projectionPageFamily,&n.projectionConvGroup,&n.projectionSolvePeer})
      if(*id>=0)*id=remap.at(*id);
    reordered.push_back(std::move(n));
  }
  planner.nodes=std::move(reordered);for(auto &t:finals)tensor(t);
}
#include "SymbolicTileOrder.inc"
#include "ColumnPipeline.inc"
#include "RotaryColumnPipeline.inc"
#include "GatedProjectionStrategy.inc"
#include "GraphFeatureSelection.inc"
#include "ProjectedAttentionStrategy.inc"

class Linker final : public PhysicalContext {
  Planner &planner;
public:

  mlir::OwningOpRef<mlir::ModuleOp> exportedPlan;
  #include "GraphResidentColumns.inc"
  #include "GraphOutputBinding.inc"
  Linker(Planner &p, std::vector<Tensor> out, fs::path dir,bool tightFit,
         const fs::path &planOnly,mlir::ModuleOp suppliedPlan)
      : PhysicalContext(p,std::move(dir)), planner(p) {
    finals=std::move(out);tightFitMemory=tightFit;
    if(auto policy=p.policies.get("ftlpu.external_output_indices")) {
      auto indices=llvm::dyn_cast<mlir::ArrayAttr>(policy);
      if(!indices) throw std::runtime_error("external_output_indices must be an integer array");
      for(auto item:indices) {
        auto index=llvm::dyn_cast<mlir::IntegerAttr>(item);
        if(!index || index.getInt()<0 || index.getInt()>=I(finals.size()) ||
           !externalOutputs.insert(index.getInt()).second)
          throw std::runtime_error("external_output_indices contains a duplicate or invalid result index");
      }
    } else for(I i=0;i<I(finals.size());++i)externalOutputs.insert(i);
    if (!suppliedPlan) {
      for (I i:externalOutputs)
        p.exportFeatureRowNorm(finals[i],"export"+std::to_string(i));
      planProjectionSolveOverlap(p,finals);
      planProjectionConvOverlap(p,finals);
      planProjectionVectorOverlap(p,finals);
      orderStripedBiasPages(p,finals);
      orderResidentProducts(p,finals);
      orderSplitRowPrefix(p,finals);
      orderTerminalPageSums(p,finals);
      orderColumnPipeline(p,finals);
      orderRotaryColumns(p,finals);
      verifyColumnWindows(p); verifyRotaryColumns(p);
      if (p.kernelHandoffPlan) saveTileOrder(p,*p.kernelHandoffPlan,finals);
      indexTileReaders();
      planPlanarHandoffs();
      exportedPlan=makeSymbolicHandoffs(p);
      if (llvm::any_of(p.nodes,[](const auto &n){return n.fifoPanelRows>0 && n.outputs.size()==5;}))
        (*exportedPlan)->setAttr("ftlpu.plan.fifo_quarters",mlir::UnitAttr::get((*exportedPlan).getContext()));
      if (llvm::any_of(p.nodes,[](const auto &n){return n.fifoPanelRows>0;}))
        (*exportedPlan)->setAttr("ftlpu.plan.fifo_panels",mlir::UnitAttr::get((*exportedPlan).getContext()));
      if (mlir::failed(fc::plan::verifyResolvedHandoffs(*exportedPlan)))
        throw std::runtime_error("Kernel -> Plan requires resolved symbolic handoffs");
      if (!planOnly.empty()) writeSymbolicHandoffs(*exportedPlan,planOnly);
      return;
    }
    if (!planOnly.empty())
      throw std::runtime_error("cannot export a new Plan while binding a supplied Plan");
    if(p.alternateSumPages!=p.usedAlternateSumPages)
      throw std::runtime_error("saved alternate sum pages do not match the graph");
    if(p.pairRemainderRows!=p.usedRemainderRows)
      throw std::runtime_error("saved remainder rows do not match the graph");
    if(p.allowIndependentTails!=llvm::any_of(p.nodes,[](const auto &n){return n.independentActivationSides;}))
      throw std::runtime_error("saved independent activation selection does not match the graph");
    if(p.allowUnequalTails!=p.usedUnequalTails)
      throw std::runtime_error("saved unequal projection tails do not match the graph");
    if(p.quarterFifoPanels!=llvm::any_of(p.nodes,[](const auto &n){
        return n.fifoPanelRows>0 && n.outputs.size()==5;}))
      throw std::runtime_error("saved FIFO panel partition does not match the graph");
    if(p.useFifoPanels!=llvm::any_of(p.nodes,[](const auto &n){return n.fifoPanelRows>0;}))
      throw std::runtime_error("saved FIFO panel selection does not match the graph");
    for (const auto &n:p.nodes) if(n.fifoPanelRows>0)
      for (const auto &out:n.outputs)
        physicalRowQuantum=std::gcd(physicalRowQuantum,I(out.shape[0]));
    restoreTileOrder(p,finals,suppliedPlan);
    verifyColumnWindows(p); verifyRotaryColumns(p);
    // Check the private conversion while it still contains the Kernel
    // operation. The scheduled function no longer owns that operation.
    for (I i=1;i<I(p.nodes.size());++i)
      if (p.nodes[i].replicateColumns &&
          convertsPairedPageSum(p.nodes[i-1],p.nodes[i],i-1,true))
        pairedSumRounds.insert(i);
    indexTileReaders();
    consumingSavedPlan=true;
    bindSymbolicHandoffs(suppliedPlan);
    for(auto edge:suppliedPlan.getOps<fc::plan::PlanHandoffOp>()) {
      auto index=edge->getAttrOfType<mlir::IntegerAttr>("consumer_index");
      if(index && edge.getKind()=="direct_read")
        directPeerPorts.emplace(index.getInt(),edge.getInputAttr().getInt());
    }
    weightPolicy=fc::target::GraphWeightPaging::resolve(p.target,p.policies);
    weightPingPong=weightPolicy.overlap;
    for(auto attr:p.policies) (*s.module)->setAttr(attr.getName(),attr.getValue());
    if(s.planarTransport())
      s.requestTransportBuffer=[this](auto preferred,auto protectedBuffers) {
        return allocateTransportBuffer(preferred,protectedBuffers);
      };
    if (weightPingPong) {
      // Reserve both slots before allocating graph values. A bank's MEM ICU
      // cannot read an activation while a page WRITE_SYNC owns that queue,
      // even when their row ranges are disjoint. The executable's MEM/SR
      // lease proof therefore also checks queue lifetimes before a refill.
      // Use one contiguous weight group, leaving contiguous 16-slice
      // activation groups available to the wide transpose/norm kernels.
      // Change the tensor placements before native lowering so MEM issue
      // times are recomputed for the new physical SR distances.
      const I residentGroups=residentPlaneGroups(weightPolicy);
      const I bankCount=s.target.memory().banks_per_slice;
      fc::target::weight_pages::SlotPlanner slots({s.target.memory().sram_depth_rows,
          bankCount,residentGroups});
      I nextSlot=0;
      std::vector<KPageSlot> residentSlots(p.nodes.size(),KPageSlot{-1,0});
      // Bind one saved wave at a time, using actual page sizes. Earlier
      // waves can reuse the same rows only after their last consumer.
      for(I start=0;start<I(p.nodes.size());) {
        auto flagsAt=[&](I idx)->mlir::DictionaryAttr {
          if(!p.nodes[idx].function)return {};
          auto tasks=p.nodes[idx].function.getOps<fc::tensor::ProjectionTaskOp>();
          if(!llvm::hasSingleElement(tasks))return {};
          return (*tasks.begin()).getConfig();
        };
        auto flags=flagsAt(start);
        if(!flags || !flags.contains("resident_k_chain")) { ++start;continue; }
        // The original single-chain Plan did not encode an explicit
        // first wave. Its first and only reduction starts at node zero.
        const bool implicitFirst=!flags.contains("resident_wave_start");
        if(implicitFirst && start!=0)
          throw GraphSramAllocationFailure("replan resident projection: missing wave head");
        V sizes;
        I end=start;
        bool joined=false;
        for(;end<I(p.nodes.size());++end) {
          auto cfg=flagsAt(end);
          if(!cfg || !cfg.contains("resident_k_chain") ||
             (end>start && cfg.contains("resident_wave_start")))break;
          auto &n=p.nodes[end];
          if(n.in.size()<2 || text(n.in[1],"kind")!="w8a16_mxm_weight_striped" ||
             I(slices(n.in[1]).size())!=weightPolicy.slice_count ||
             !cfg.contains("acc_reduction") ||
             (cfg.contains("paired_w8_stripes") && !cfg.contains("paired_planar_drain")))
            throw GraphSramAllocationFailure("replan resident projection: incompatible WS binding");
          if(implicitFirst && (cfg.contains("resident_join_next") ||
             cfg.getAs<mlir::DictionaryAttr>("acc_reduction").get("chain")!=
             flags.getAs<mlir::DictionaryAttr>("acc_reduction").get("chain")))
            throw GraphSramAllocationFailure("replan resident projection: ambiguous legacy wave");
          joined |= cfg.contains("resident_join_next");
          sizes.push_back(field(n.in[1],"instruction_count"));
          n.residentWaveHead=start;
        }
        auto packed=packKPages(sizes,bankCount*(joined?residentGroups:1),weightPolicy.rows);
        if(packed.empty())
          throw GraphSramAllocationFailure("replan resident projection: wave exceeds physical page capacity");
        std::copy(packed.begin(),packed.end(),residentSlots.begin()+start);
        start=end;
      }
      // A spatial tile consumes the same immutable convolution page as the
      // next tile. Window assembly and bias do not evict it. Identify equal
      // consecutive page uses after graph ordering, including across frames.
      std::map<I,I> pageOwner,pageEnd;
      I owner=-1;
      for (I i=0;i<I(p.nodes.size());++i) {
        const auto &n=p.nodes[i];
        if (!n.causalWindowProjection) {owner=-1;continue;}
        if (n.projectionPageFamily<0) continue;
        if (n.inputs.size()!=2 || n.in.size()!=2 || !n.inputs[1].external() ||
            text(n.in[1],"kind")!="w8a16_mxm_weight_striped" || field(n.in[1],"page_rows")) {
          owner=-1;continue;
        }
        if (owner>=0) {
          const auto &a=p.nodes[owner].inputs[1],&b=n.inputs[1];
          if (p.nodes[owner].in[1]==n.in[1] && a.constant==b.constant &&
              a.sourceOffset==b.sourceOffset && a.sourceView==b.sourceView &&
              a.shape==b.shape && a.data==b.data) {
            pageOwner[i]=owner;pageEnd[owner]=i;continue;
          }
        }
        owner=i;
      }
      for (I ni=0;ni<I(p.nodes.size());++ni) {
        auto& node=p.nodes[ni];
        for (I operand=0;operand<I(node.in.size());++operand) {
        auto placement=node.in[operand];
        // Dense/native composite adapters have already planned their complete
        // residency using the common planner. Do not rewrite one role without
        // also rewriting its internal page traversals and workspace ABI.
        if(auto native=placement.getAs<mlir::BoolAttr>("paged_weight");
            native && native.getValue()) continue;
        if (text(placement,"kind")=="w8a16_mxm_weight_striped") {
          if (auto it=pageOwner.find(ni);it!=pageOwner.end()) {
            auto resident=p.nodes[it->second].in[operand];
            if (field(resident,"page_last_consumer_node",-1)>=ni) {
              node.in[operand]=resident;
              for (auto &slot:node.inputSlots[operand]) slot.set(resident);
              continue;
            }
          }
          const I weightGroup=node.projectionWeightGroup;
          if(weightGroup>=0 && ni>0 && p.nodes[ni-1].projectionWeightGroup==weightGroup) {
            placement=p.nodes[ni-1].in.at(operand);
            node.in[operand]=placement;
            for(auto& slot:node.inputSlots[operand]) slot.set(placement);
            continue;
          }
          I lastConsumer=ni;
          while(weightGroup>=0 && lastConsumer+1<I(p.nodes.size()) &&
                p.nodes[lastConsumer+1].projectionWeightGroup==weightGroup) ++lastConsumer;
          const I rows=field(placement,"instruction_count");
          if (rows>weightPolicy.rows)
            throw std::runtime_error("projection page exceeds planned slot capacity");
          const I count=slices(placement).size();
          if(count>weightPolicy.slice_count)
            throw std::runtime_error("projection weight planes exceed reserved slice group");
          const bool resident=node.residentWaveHead>=0;
          const auto slot=residentSlots[ni];
          if(resident && operand!=1)
            throw GraphSramAllocationFailure("replan resident projection: unexpected weight operand");
          const I groupId=resident?slot.index/bankCount:0;
          const auto group=range(count,weightPolicy.slice_base-groupId*weightPolicy.slice_count);
          std::optional<fc::target::weight_pages::Slot> selected;
          I release=0;
          auto reserveThrough=[&](I until) {
            for(I attempt=0;attempt<s.target.memory().banks_per_slice;++attempt) {
              fc::target::weight_pages::Slot candidate{(nextSlot+attempt)%s.target.memory().banks_per_slice,
                  0,1,weightPolicy.base_row,rows};
              if(resident) {
                if(attempt)break;
                candidate.bank=slot.index%bankCount;
                candidate.slice_group_begin=groupId;
                candidate.base_row+=slot.offset;
              }
              bool conflict=false;
              for(I consumer=resident?node.residentWaveHead:ni;consumer<=until;++consumer)
                for(auto workspace:p.nodes[consumer].workspaces)
                if(field(workspace,"bank")==candidate.bank
                    && field(workspace,"base_row")<candidate.base_row+rows
                    && candidate.base_row<field(workspace,"base_row")+field(workspace,"instruction_count")
                    && llvm::any_of(slices(workspace),[&](I slice){return contains(group,slice);}))
                  conflict=true;
              if(conflict) continue;
              release=slots.earliestReuse(candidate,0).value_or(ni+1);
              const I begin=resident?node.residentWaveHead:ni;
              if(release>begin || !slots.reserve(candidate,{begin,until+1})) continue;
              selected=candidate;lastConsumer=until;break;
            }
          };
          if (auto end=pageEnd.find(ni);end!=pageEnd.end()) reserveThrough(end->second);
#include "ProjectionTailSlot.inc"
          if (!selected) reserveThrough(lastConsumer);
          if(!selected) throw GraphSramAllocationFailure("weight page conflicts with native consumer workspace");
          nextSlot=(selected->bank+1)%s.target.memory().banks_per_slice;
          placement=s.change(placement,J{{"slices",s.array(group)},
              {"bank",selected->bank},{"base_row",selected->base_row},
              {"page_consumer_node",ni},{"page_release_before_node",release}});
          for (auto task:node.function.getOps<fc::tensor::ProjectionTaskOp>())
            if (task.getConfig().contains("paired_w8_stripes")) {
              if (lastConsumer!=ni || count!=8 || operand!=1)
                throw std::runtime_error("paired W8 page requires eight private weight planes");
              placement=s.change(placement,J{{"paired_w8_stripes",true}});
            }
          if(weightGroup>=0 || lastConsumer>ni)
            placement=s.change(placement,J{{"page_last_consumer_node",lastConsumer}});
          node.in[operand]=placement;
          for(auto& slot:node.inputSlots[operand]) slot.set(placement);
          for(I slice:slices(placement)) weightSlotSlices.insert(slice);
        }
        }
      }
    }
    for (I i = 0; i < I(p.nodes.size()); ++i) {
      for (auto &a : p.nodes[i].inputs)
        for (auto source : a.refs.producers()) {
          last[source] = i;
          auto &users=consumersByValue[source];
          if (users.empty() || users.back()!=i) users.push_back(i);
        }
      if (!p.nodes[i].module)
        continue;
      // Unused recurrent outputs and scaled/KS/delta results are physical scratch in
      // the graph. Give them real homes until the composite step retires.
      if(p.nodes[i].recurrent || !p.nodes[i].function.getOps<fc::kernel::ScaledMatvecOp>().empty())
        for(I oi=0;oi<I(p.nodes[i].outputs.size());++oi)
          last.try_emplace({i,oi},i);
      for (auto workspace : p.nodes[i].workspaces) {
        if (field(workspace,"bank")==0) {
          for(auto h:{"east","west"})
            if(text(workspace,"hemisphere")==h || text(workspace,"hemisphere")=="both")
              for(I slice:slices(workspace)) nativeBank0[{h,slice}].push_back(
                {i,field(workspace,"base_row"),field(workspace,"base_row")+field(workspace,"instruction_count")});
          continue;
        }
        if (field(workspace, "bank") != 1) continue;
        for (auto h : {"east", "west"})
          if (text(workspace, "hemisphere") == h ||
              text(workspace, "hemisphere") == "both")
            for (I slice : slices(workspace))
              nativeTimed[{h, slice}].push_back(
                  {i, field(workspace, "base_row"),
                   field(workspace, "base_row") +
                       field(workspace, "instruction_count")});
      }
    }
    // Generic layout-conversion workspaces are graph resources too. They
    // cannot alias a long-lived producer result, including a paired result on
    // both hemispheres. Reserve them before selecting retained output slices.
    const I half = s.target.memory().sram_depth_rows / 2;
    if(!s.planarTransport())for (I slice = 0; slice < 8; ++slice)
      native[{"east", slice}].push_back({0, half});
    if(!s.planarTransport())for (I slice = 32; slice < s.target.memory().slices_per_hemisphere; ++slice)
      native[{"east", slice}].push_back({0, half});
    if(!s.planarTransport())for (I slice = s.linkerScratchSlice(); slice < s.target.memory().slices_per_hemisphere; ++slice)
      native[{"west", slice}].push_back({0, half});
    for (auto &f : finals)
      for (auto source : f.refs.producers())
        last[source] = p.nodes.size();
  }
  #include "GraphMemoryAllocation.inc"
  #include "GraphInputBinding.inc"
  #include "GraphResidentPlacement.inc"
  #include "GraphMemoryPlanning.inc"
  #include "GraphPublicOutputs.inc"
  bool bindSplitPeerRhs(I i) {
    auto &n=planner.nodes[i], &seed=planner.nodes[i-1], &d=planner.nodes[i-2];
    const Key source{i-2,0}, left{i-1,0};
    if(!d.replicateColumns || retainedOutputHomes.count(source) ||
       publicTileSources.count(source) || last.at(source)!=i ||
       tileReaders.at(source).size()!=2 || !directPeerPorts.count({i-1,0}) ||
       !directPeerPorts.count({i,0}) || !directPeerPorts.count({i,1}) ||
       !seed.stagedInputs.at(0) || !seed.function->hasAttr("ftlpu.keep_row_chain_output") ||
       seed.function->hasAttr("ftlpu.previous_row_chain_input"))return false;
    auto a=seed.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
    auto z=n.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
    if(!a || a.size()!=2 || !z || z.size()!=3 || a[0]!=z[1] || a[1]!=z[0])return false;
    auto rhs=cache.at(source), lhs=cache.at(left);
    const I rows=n.outputs.front().shape[0];
    auto full=[&](mlir::DictionaryAttr p,I size) {
      if(!p || text(p,"kind")!="fp32_quad_planar" || text(p,"hemisphere")!="both" ||
         field(p,"instruction_count")!=size || field(p,"bank_tile_rows") ||
         field(p,"address_stride",1)!=1 ||
         p.get("storage_shape") || p.get("storage_offset") || p.get("planar_read") ||
         p.get("native_read_home") || field(p,"base_row")<0 ||
         field(p,"base_row")>s.target.memory().sram_depth_rows-size ||
         field(p,"bank")<0 || field(p,"bank")>=s.target.memory().banks_per_slice)return false;
      auto ids=slices(p);
      return ids.size()==4 && ids.front()>=0 &&
             ids.back()<s.target.memory().slices_per_hemisphere && ids==range(4,ids.front());
    };
    auto slots=[](Node &reader,I port) {
      auto &bindings=reader.inputSlots.at(port);
      return !bindings.empty() && llvm::all_of(bindings,[&](const auto &slot) {
        return slot.op && slot.get()==reader.in.at(port);
      });
    };
    if(rhs!=d.out.at(0) || lhs!=seed.out.at(0) || n.in.at(1)!=rhs || n.in.at(0)!=lhs ||
       !slots(seed,0) || !slots(n,0) || !slots(n,1))return false;
    auto input=seed.in.at(0);
    if(input!=rhs) {
      auto view=fc::analysis::decodePlanarRead(input);
      if(!view || view->offset || view->columns!=2 || view->rows!=rows ||
         view->rowChunk!=rows || view->columnStride!=rows || view->groupStride ||
         view->rowStride!=1)return false;
      mlir::NamedAttrList base(input);
      base.erase("planar_read");
      if(base.getDictionary(&s.context)!=rhs)return false;
    }
    // Three full homes and their three half-row queues are simultaneous
    // inverse ports. Different row numbers do not make a queue independent.
    std::vector<mlir::DictionaryAttr> ports{lhs,rhs,n.out.at(0)};
    for(auto home:z)ports.push_back(llvm::cast<mlir::DictionaryAttr>(home));
    for(unsigned j=0;j<ports.size();++j) {
      if(!full(ports[j],j<3?2*rows:rows/2))return false;
      for(unsigned k=0;k<j;++k)if(overlap(ports[j],ports[k]))return false;
    }
    // Keep the logical Plan and both allocator entries intact. Capture
    // the proven continuation in the independently checked Tensor body.
    // The two high quarters may survive in the same 1/2-word queue.
    // Retain the normal seed staging unless all three reservations meet.
    auto useSeedAssembly=[&]() {
      if(!n.preferSplitSeedAssembly || rows%4 || d.inputs.size()!=1 ||
         d.function->hasAttr("ftlpu.keep_row_chain_output") ||
         d.function->hasAttr("ftlpu.share_row_chain_output") ||
         d.function->hasAttr("ftlpu.subdivide_row_chains") ||
         d.function->hasAttr("ftlpu.stream_quarter_pairs") ||
         d.in.size()!=1 || !slots(d,0) || d.in[0].get("native_read_home"))return false;
      auto q=d.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
      if(!q || q.size()!=6 || q[1]!=a[0])return false;
      const auto staged=llvm::cast<mlir::DictionaryAttr>(q[1]);
      for(Key key:{Key{i-2,-501},Key{i-1,-500},Key{i,-501}}) {
        auto it=cache.find(key);
        if(it==cache.end() || it->second!=staged || !last.count(key) || last.at(key)!=key.first)
          return false;
      }
      std::vector<mlir::DictionaryAttr> queues{rhs,d.in[0]};
      for(unsigned j=0;j<q.size();++j) {
        auto entry=llvm::cast<mlir::DictionaryAttr>(q[j]);
        if(!full(entry,j==1?rows/2:rows/4))return false;
        queues.push_back(entry);
      }
      for(unsigned j=0;j<queues.size();++j)
        for(unsigned k=0;k<j;++k)if(overlap(queues[j],queues[k]))return false;
      const I group=s.target.streams().mem_slices_per_register_group;
      if(group<=0)return false;
      for(I b=0;b<4;++b) {
        if(slices(queues[5])[b]/group==slices(rhs)[b]/group ||
           slices(queues[7])[b]/group==slices(staged)[b]/group)return false;
      }
      return true;
    };
    // When a four-head tail has kept every quarter, two consecutive
    // quarters can feed each of two independent add chains. The existing
    // seed and refinement must share the same high half. Keep all the
    // original scratch reservations so choosing this route never moves
    // another live value or invalidates a saved fallback.
    auto pairInsideWindow=[&]() {
      if(!n.preferPairedSeedWindow || i<6 || !d.residentComputeRegion ||
         d.activationWindow>=0 || d.opensActivationWindow ||
         d.function->hasAttr("ftlpu.reuse_row_chain_ports") ||
         !closesSplitWindow(planner,i-3))return false;
      auto &tail=planner.nodes[i-3];
      auto &page=planner.nodes[i-6];
      auto prev=d.function->getAttrOfType<mlir::IntegerAttr>("ftlpu.previous_row_chain_input");
      auto q=d.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
      auto t=tail.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
      if(!prev || prev.getInt()!=0 || !t || t.size()!=6 || !q || q.size()!=6 ||
         q[0]!=t[1] || q[2]!=t[3] || q[4]!=t[5] || q[1]!=a[0] ||
         tail.out.size()!=1 || !tail.function->hasAttr("ftlpu.keep_row_chain_output") ||
         !full(tail.out[0],2*rows) || page.out.size()!=1 || !page.out[0] ||
         d.pairedColumnReader!=(tail.pairedColumnReader^1))return false;
      auto input=d.in[0];
      if(input!=tail.out[0] &&
         input!=withPlanarRead(tail.out[0],ReadPlan{rows,2,0,rows,1,0,rows}))return false;
      const auto drain=slices(page.out[0]);
      if(drain.empty())return false;
      auto free=[&](mlir::DictionaryAttr home) {
        for(I id:slices(home))
          if(weightSlotSlices.count(id) || llvm::is_contained(drain,id))return false;
        return true;
      };
      if(!free(rhs) || !free(tail.out[0]))return false;
      for(unsigned k:{0u,1u,2u,4u})
        if(!free(llvm::cast<mlir::DictionaryAttr>(q[k])))return false;
      d.function->setAttr("ftlpu.row_chain_planes",s.b.getDenseI64ArrayAttr({4,4}));
      d.function->setAttr("ftlpu.row_chain_scratch",s.b.getArrayAttr({q[2],q[1]}));
      d.function->setAttr("ftlpu.row_chain_continuations",s.b.getArrayAttr({q[0],q[4]}));
      d.function->setAttr("ftlpu.stream_quarter_pairs",s.b.getUnitAttr());
      d.function->setAttr("ftlpu.keep_row_chain_output",s.b.getUnitAttr());
      d.activationWindow=i-6;
      return true;
    };
    if(useSeedAssembly()) {
      if(!pairInsideWindow())d.function->setAttr("ftlpu.split_seed_write",a[0]);
      seed.function->setAttr("ftlpu.split_seed_read",a[0]);
    }
    n.function->setAttr("ftlpu.split_peer_rhs",a[0]);
    if(auto it=cache.find({i,-520});it!=cache.end()) {
      auto low=it->second, high=cache.at({i,-521});
      std::set<I> used;
      for(auto p:ports)for(I id:slices(p))used.insert(id);
      for(auto p:{low,high}) {
        if(!full(p,rows/2) || !llvm::is_contained(n.workspaces,p))
          throw GraphSramAllocationFailure("invalid peer receive storage at "+n.name);
        for(I id:slices(p))
          if(!used.insert(id).second || weightSlotSlices.count(id) || dynamicPageSlices.count(id))
            throw GraphSramAllocationFailure("conflicting peer receive queue at "+n.name);
      }
      n.function->setAttr("ftlpu.peer_receive_halves",s.b.getArrayAttr({low,high}));
    }
    return true;
  }

  #include "GraphBindingPreparation.inc"
  #include "GraphOverlapOutputPlacement.inc"
  #include "DenseAttentionTransport.inc"
  #include "PlanarFifoTranspose.inc"
  #include "VideoGatherSchedule.inc"
  #include "PackedRowScalePlan.inc"
  #include "PlanarAccessPlanning.inc"
  #include "PlanarHandoffs.inc"
  #include "NormalizationTilePlan.inc"
  #include "SymbolicGraphHandoffs.inc"
  #include "FlashNativeAddresses.inc"
  #include "ProjectionNativeAddresses.inc"
  #include "RotaryPlanarSchedule.inc"
  #include "ProjectionBiasSchedule.inc"
  #include "PairedProjectionSum.inc"
  #include "PlanarRmsNormSchedule.inc"
  #include "WideBf16ProductSchedule.inc"
  #include "../../Tensor/Transforms/ConnectedTensorGraph.inc"
  #include "../../Tensor/Transforms/BindPhysicalInputs.inc"

};
} // namespace


static mlir::OwningOpRef<mlir::ModuleOp> importLogicalKernelModule(const fs::path &input,
    const fs::path &directory,mlir::MLIRContext &context) {
  auto parsed = llvm::json::parse(read(input));
  if (!parsed || !parsed->getAsObject()) throw std::runtime_error("invalid graph JSON");
  auto &graph = *parsed->getAsObject();
  if (graph.getString("format") != "ftlpu.logical-kernel-graph.v1")
    throw std::runtime_error("unsupported logical graph format");
  mlir::OpBuilder b(&context);
  auto loc = b.getUnknownLoc();
  mlir::OwningOpRef<mlir::ModuleOp> module = mlir::ModuleOp::create(loc);
  llvm::SmallVector<mlir::Type> argTypes;
  llvm::SmallVector<mlir::Attribute> files;
  if(auto overlap=graph.getBoolean("projection_consumer_overlap"))
    (*module)->setAttr("ftlpu.projection_consumer_overlap",b.getBoolAttr(*overlap));
  auto tensorType = [&](const J &j) {
    Tensor t;
    t.shape = ints(*j.getArray("shape"));
    t.dtype = j.getString("dtype")->str();
    return type(&context, t);
  };
  for (auto &item : *graph.getArray("constants")) {
    auto &j = *item.getAsObject();
    argTypes.push_back(tensorType(j));
    files.push_back(b.getStringAttr(j.getString("file")->str()));
  }
  auto function = mlir::func::FuncOp::create(loc, "decoder_layer", b.getFunctionType(argTypes, {}));
  module->push_back(function);
  function->setAttr("ftlpu.logical_inputs", b.getArrayAttr(files));
  function->setAttr("ftlpu.artifact_directory", b.getStringAttr(fs::absolute(directory).string()));
  auto *block = function.addEntryBlock();
  b.setInsertionPointToStart(block);
  std::vector<llvm::SmallVector<mlir::Value>> nodeOutputs;
  auto edge = [&](const J &j) -> mlir::Value {
    auto resultType = tensorType(j);
    if (auto c = j.getInteger("constant")) {
      auto value = function.getArgument(*c);
      if (value.getType() != resultType) throw std::runtime_error("constant type mismatch");
      return value;
    }
    if (auto n = j.getInteger("node")) {
      const auto &ports = nodeOutputs.at(*n);
      const auto port = j.getInteger("output").value_or(0);
      if (port < 0 || size_t(port) >= ports.size() || ports[port].getType() != resultType)
        throw std::runtime_error("direct graph edge type mismatch");
      return ports[port];
    }
    llvm::SmallVector<mlir::Value> inputs;
    V sources(resultType.getNumElements(), -1), indices(sources.size(), -1);
    for (auto &item : *j.getArray("segments")) {
      auto &segment = *item.getAsObject();
      auto value = nodeOutputs.at(*segment.getInteger("node"))[*segment.getInteger("output")];
      auto positions = ints(*segment.getArray("positions"));
      auto elements = ints(*segment.getArray("indices"));
      if (positions.size() != elements.size()) throw std::runtime_error("invalid view segment");
      for (size_t i = 0; i < positions.size(); ++i) {
        if (sources.at(positions[i]) != -1) throw std::runtime_error("duplicate view position");
        sources[positions[i]] = inputs.size(); indices[positions[i]] = elements[i];
      }
      inputs.push_back(value);
    }
    if (inputs.size() == 1 && inputs.front().getType() == resultType && indices == range(indices.size()))
      return inputs.front();
    mlir::OperationState state(loc, fc::kernel::IndexedViewOp::getOperationName());
    state.addOperands(inputs); state.addTypes(resultType);
    state.addAttribute("sources", b.getDenseI64ArrayAttr(sources));
    state.addAttribute("indices", b.getDenseI64ArrayAttr(indices));
    return b.create(state)->getResult(0);
  };
  I ordinal = 0;
  for (auto &item : *graph.getArray("nodes")) {
    auto &j = *item.getAsObject();
    auto region = mlir::parseSourceString<mlir::ModuleOp>(j.getString("kernel")->str(), &context);
    if (!region) throw std::runtime_error("invalid logical region");
    auto source = *region->getOps<mlir::func::FuncOp>().begin();
    mlir::IRMapping mapping;
    I ai = 0;
    for (auto &input : *j.getArray("inputs")) mapping.map(source.getArgument(ai++), edge(*input.getAsObject()));
    for (auto &op : source.front()) {
      if (llvm::isa<mlir::func::ReturnOp>(op)) continue;
      auto *copy = b.clone(op, mapping);
      copy->setAttr("ftlpu.logical_region", b.getI64IntegerAttr(ordinal));
      copy->setAttr("ftlpu.logical_name", b.getStringAttr(j.getString("name")->str()));
    }
    llvm::SmallVector<mlir::Value> results;
    for (auto value : source.front().getTerminator()->getOperands()) results.push_back(mapping.lookup(value));
    nodeOutputs.push_back(std::move(results)); ++ordinal;
  }
  llvm::SmallVector<mlir::Value> outputs;
  llvm::SmallVector<mlir::Type> outputTypes;
  for (auto &item : *graph.getArray("outputs")) {
    auto value = edge(*item.getAsObject()); outputs.push_back(value); outputTypes.push_back(value.getType());
  }
  b.create<mlir::func::ReturnOp>(loc, outputs);
  function.setType(b.getFunctionType(argTypes, outputTypes));
  if (mlir::failed(mlir::verify(*module))) throw std::runtime_error("invalid imported whole Kernel function");
  return module;
}

void ftlpu::compiler::import_logical_kernel_graph(const fs::path &input,const fs::path &output) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect,fc::kernel::KernelDialect>();
  mlir::MLIRContext context(registry);
  context.loadAllAvailableDialects();
  auto module=importLogicalKernelModule(input,fs::absolute(output).parent_path(),context);
  std::error_code ec; llvm::raw_fd_ostream stream(output.string(), ec);
  if (ec) throw std::runtime_error(ec.message());
  module->print(stream); stream << '\n';
}



// A frame node is an immutable ingress binding. Once all such inputs are
// bound, distinct spatial phases across frames are independent. Keep equal
// rotated weights resident until every frame has consumed that phase.
static void scheduleVideoGatherPhases(Planner &planner,std::vector<Tensor> &finals) {
  if (planner.nodes.empty() || llvm::any_of(planner.nodes,[](const Node &n) {
        return n.videoWeightPhase<0 && !(n.videoGather && n.videoGather->band<0);
      })) return;
  V order(planner.nodes.size());std::iota(order.begin(),order.end(),0);
  std::stable_sort(order.begin(),order.end(),[&](I a,I b) {
    return planner.nodes[a].videoWeightPhase<planner.nodes[b].videoWeightPhase;
  });
  applyGraphOrder(planner,finals,order);
}

// A capacity fallback schedules complete producer/consumer groups depth-first.
// Tensor views remain aliases; no transfers or FU instructions are synthesized.
static void scheduleAttentionConsumers(Planner &planner,std::vector<Tensor> &finals) {
  const I count=planner.nodes.size();
  const bool attention=llvm::any_of(planner.nodes,[](const Node &n){
    auto function=n.function;
    return function && !function.getOps<fc::kernel::AttentionCoreOp>().empty();
  });
  if(!attention || llvm::any_of(planner.nodes,[](const Node &n){return n.recurrent || n.ffn;}))return;
  V parent(count);std::iota(parent.begin(),parent.end(),0);
  std::function<I(I)> root=[&](I n)->I {return parent[n]==n?n:parent[n]=root(parent[n]);};
  const auto unite=[&](I a,I b){a=root(a);b=root(b);parent[std::max(a,b)]=std::min(a,b);};
  std::map<std::pair<I,I>,I> groups;
  std::map<std::tuple<I,I,V,I,I>,I> projectionRows;
  for(I i=0;i<count;++i) {
    const auto &n=planner.nodes[i];
    // Finish every M tile of an immutable projection page together. Otherwise
    // a row-major consumer requests only M0 of every head group and pins all
    // full-sequence context producers until it eventually requests M32.
    if(n.projectionPageFamily>=0 && n.inputs.size()==2 && n.inputs[1].external()) {
      const auto &w=n.inputs[1];
      // Only tie M tiles that actually retain a common producer output.
      // Independent producer tiles can flow into projection immediately;
      // grouping them by weight alone would pin the whole attention tensor.
      std::set<std::pair<I,I>> sources;
      for(const auto& ref:n.inputs[0].refs)if(ref.node>=0)sources.emplace(ref.node,ref.output);
      for(auto [producer,output]:sources) {
        auto [it,added]=projectionRows.emplace(std::make_tuple(w.constant,w.sourceOffset,w.shape,producer,output),i);
        if(!added)unite(i,it->second);
      }
    }
    for(auto [kind,id]:{std::pair<I,I>{0,n.parallel},{1,n.pointwiseGroup},{2,n.projectionConvGroup}})
      if(id>=0){auto [it,added]=groups.emplace(std::make_pair(kind,id),i);if(!added)unite(i,it->second);}
    if(n.projectionSolvePeer>=0)unite(i,n.projectionSolvePeer);
  }
  std::map<I,V> members;for(I i=0;i<count;++i)members[root(i)].push_back(i);
  std::map<I,std::set<I>> dependencies;
  for(I i=0;i<count;++i) {
    const auto add=[&](const Tensor &t){for(const auto &r:t.refs)if(r.node>=0 && root(r.node)!=root(i))dependencies[root(i)].insert(root(r.node));};
    for(const auto &t:planner.nodes[i].inputs)add(t);
    if(planner.nodes[i].materializedView)add(*planner.nodes[i].materializedView);
  }
  V order,state(count,0);
  std::function<void(I)> visit=[&](I group){
    if(state[group]==2)return;
    if(state[group]==1)throw std::runtime_error("cyclic attention scheduling group");
    state[group]=1;for(I dep:dependencies[group])visit(dep);
    for(I n:members[group])order.push_back(n);state[group]=2;
  };
  for(const auto &t:finals)for(const auto &r:t.refs)if(r.node>=0)visit(root(r.node));
  for(I i=0;i<count;++i)visit(root(i));
  applyGraphOrder(planner,finals,order);
  if(std::getenv("FTLPU_GRAPH_PROGRESS"))llvm::errs()<<"graph: consumer-first attention order applied to "<<count<<" nodes\n";
}

static mlir::OwningOpRef<mlir::ModuleOp> lowerConnectedDecoderGraph(
    mlir::ModuleOp module, const fs::path &directory, bool retainNativeRhs,
    bool useIndependentOutputRows, DelayedRowMode rowMode, bool tryTerminalBands, bool tryProjectionBands, bool tryFirstAddBands, bool tryIndependentTails,
    bool allowConvOverlap, bool allowVectorOverlap,
    I &nativeRhsReuses, bool &plannedConvOverlap, bool &plannedVectorOverlap,
    const std::string &vectorFallbackReason, const std::string &normFallbackReason, I scaledMatvecHeadLimit,
    I &maxScaledMatvecHeadsUsed, bool tightFitMemory,
    I weightPageRowLimit, I &effectiveWeightPageRows, bool allowPageFirst, bool &usedPageFirst,
    PageSumPlacement pageSumPlacement, const fs::path &planOnlyOutput, mlir::ModuleOp suppliedPlan) {
  auto &context = *module.getContext();
  auto function = *module.getOps<mlir::func::FuncOp>().begin();
  if (!function.getBody().hasOneBlock() ||
      std::distance(module.getOps<mlir::func::FuncOp>().begin(),module.getOps<mlir::func::FuncOp>().end()) != 1)
    throw std::runtime_error("connected decoder requires one single-block function");
  auto target = fc::target::LPUTargetModel::from_operation(function);
  if (mlir::failed(target)) throw std::runtime_error("invalid target");
  fc::kernel::DecoderGraph graph;
  if (!suppliedPlan) graph=fc::kernel::match_decoder_graph(function);
  // Pattern recognition is shared with KernelToTensor. The stateful mixer
  // keeps its own pattern, while FFN is one native dense subgraph.
  Planner planner(context, *target);
  for (auto win : function.getOps<fc::kernel::CausalVideoWindowsOp>())
    if (win->hasAttr("ftlpu.gather_windows"))
      planner.gatherFrameBudget += win.getFrames().getType().getShape()[0];
  planner.argumentCount = function.getNumArguments();
  planner.allowPageFirst = allowPageFirst;
  planner.pageSumPlacement = pageSumPlacement;
  planner.retainNativeRhs = retainNativeRhs;
  planner.scaledMatvecHeadLimit = scaledMatvecHeadLimit;
  I attentionCount=graph.attentions.size(), ffnCount=graph.ffns.size(), deltaCount=graph.delta_nets.size();
  if (suppliedPlan) {
    auto traits=suppliedPlan->getAttrOfType<mlir::DictionaryAttr>("ftlpu.plan.decoder_traits");
    if (!traits || !traits.getAs<mlir::BoolAttr>("retain_across_ffn") ||
        (attentionCount=field(traits,"attention_groups",-1))<0 || (ffnCount=field(traits,"ffn_groups",-1))<0 ||
        (deltaCount=field(traits,"recurrent_groups",-1))<0)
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
  // Select the numerical boundaries before vector placement and graph
  // partitioning: conversion frames change ownership and live ranges.
  const bool hasVectorWork=llvm::any_of(function.front(),[](mlir::Operation &op) {
    return llvm::isa<fc::kernel::BiasAddOp,fc::kernel::VectorAluOp,
        fc::kernel::SoftmaxOp,fc::kernel::FlashAttentionOp,fc::kernel::RmsNormOp,
        fc::kernel::ElementwiseOp,fc::kernel::L2NormOp,fc::kernel::LayerNormOp,
        fc::kernel::GridRotaryRmsNormOp,fc::kernel::RopeOp,fc::kernel::MultiAxisRopeOp,
        fc::kernel::DenseAttentionOp,fc::kernel::AttentionCoreOp,fc::kernel::SwishOp,
        fc::kernel::SigmoidMultiplyOp,fc::kernel::SwigluOp,fc::kernel::ScaledMatvecOp,
        fc::kernel::DepthwiseConv1DOp,fc::kernel::GatedDeltaRuleOp>(op);
  }) || patterns.canUseResidentHc(function);
  const auto widePolicy=module->getAttrOfType<mlir::BoolAttr>("ftlpu.sxm_wide");
  const auto spillRne=module->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_bf16_rne_spill");
  const auto fp32Ingress=module->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_fp32_ingress");
  if (hasVectorWork) {
    if ((streamVxm && !streamVxm.getValue()) || (boundaryRne && !boundaryRne.getValue()) ||
        (spillRne && spillRne.getValue()))
      throw std::runtime_error("NVX1 requires output_each and explicit BF16 RNE boundaries, not RNE spills");
    streamVxm=boundaryRne=mlir::BoolAttr::get(&context,true);
    policies.set("ftlpu.vector_bf16_rne_spill",mlir::BoolAttr::get(&context,false));
    if (!fp32Ingress) policies.set("ftlpu.vector_fp32_ingress",streamVxm);
  }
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
  planner.columnAffine=saved.select("ftlpu.plan.vxm_affine",allowNativeVideo &&
      planner.matchAffineColumns(function).has_value(),"incompatible VXM affine region");
  const auto affine=planner.columnAffine ? planner.matchAffineColumns(function) : std::nullopt;
  planner.channelAffine=saved.select("ftlpu.plan.channel_affine",
      affine && affine->norm && target->memory().bytes_per_word<=target->memory().words_per_bank,
      "invalid channel affine strategy");
  planner.pairedNormInputs=saved.select("ftlpu.plan.paired_norm_inputs",
      planner.channelAffine && target->streams().streams_per_direction==32 &&
      target->memory().words_per_bank>=2*target->memory().bytes_per_word,
      "invalid paired normalization strategy");
  planner.orderedColumnAdds=saved.select("ftlpu.plan.ordered_column_adds",
      planner.pairedNormInputs && target->memory().banks_per_slice>1 &&
      target->throughput().vxm_alus>=5,
      "invalid ordered FP32 column additions");
  const bool splitRows=(suppliedPlan ? suppliedPlan->hasAttr("ftlpu.plan.split_affine_rows") :
                        module->hasAttr("ftlpu.split_affine_rows"));
  planner.splitAffineRows=saved.select("ftlpu.plan.split_affine_rows",splitRows &&
      affine && !affine->norm && !affine->cast && target->memory().bytes_per_word%4==0,
      "invalid split row affine strategy");
  if(splitRows && !planner.splitAffineRows)throw std::runtime_error("unsupported split affine rows");
  const bool striped=allowNativeVideo && saved.requested("ftlpu.plan.striped_biased_attention") &&
      patterns.matchesBiasedAttention(function,true);
  planner.stripedBiasedAttention=saved.select("ftlpu.plan.striped_biased_attention",
      striped && (!suppliedPlan || !suppliedPlan->hasAttr("ftlpu.plan.short_biased_attention")),
      "invalid striped biased attention plan");
  planner.shareStripeGains=saved.select("ftlpu.plan.shared_stripe_gains",
      planner.stripedBiasedAttention ||
      (planner.residentHeadRotary && planner.residentProjectionWidth>0),
      "invalid shared stripe gains");
  planner.tileWideBias=saved.select("ftlpu.plan.tiled_projection_bias",
      planner.stripedBiasedAttention,"invalid tiled projection bias");
  planner.shortBiasedAttention=planner.stripedBiasedAttention ||
      saved.select("ftlpu.plan.short_biased_attention",allowNativeVideo &&
          saved.requested("ftlpu.plan.short_biased_attention") && patterns.matchesBiasedAttention(function),
          "invalid short biased attention plan");
  if (planner.residentHeadRotary || gatedProjection || planner.shortVideoIngress || planner.videoEgress || planner.shortBiasedAttention) {
    streamVxm=boundaryRne=mlir::BoolAttr::get(&context,true);
    if(gatedProjection || planner.shortVideoIngress || planner.videoEgress || planner.shortBiasedAttention ||
       !function.getOps<fc::kernel::HcPostOp>().empty() || !function.getOps<fc::kernel::HcPreOp>().empty())
      policies.set("ftlpu.native_output_pieces",streamVxm);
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
  for (auto name : {"ftlpu.weight_page_ping_pong", "ftlpu.common_transport_overlap", "ftlpu.vector_fp32_ingress", "ftlpu.mxm_execution_policy", "ftlpu.projection_rope_overlap", "ftlpu.rope_tile_overlap", "ftlpu.vector_bf16_spill", "ftlpu.vector_bf16_rne_spill", "ftlpu.gdn_decode_retrieval_mxm", "ftlpu.gdn_prefill_strategy", "ftlpu.common_barrier_protocol", "ftlpu.icu_compression", "ftlpu.ffn_schedule", "ftlpu.sxm_wide", "ftlpu.norm_distributed16", "ftlpu.depthwise_conv_distributed_output", "ftlpu.l2_head_partition", "ftlpu.vector_log_softplus", "ftlpu.vector_bf16_token_halves"})
    if (auto attr = module->getAttr(name)) policies.set(name,attr);
  for(auto name:{"ftlpu.weight_paging_policy","ftlpu.weight_page_rows","ftlpu.projection_solve_overlap","ftlpu.projection_conv_overlap","ftlpu.elide_overwritten_packed_copies","ftlpu.native_output_pieces","ftlpu.resident_projection_chain","ftlpu.passive_sr_multicast","ftlpu.projection_vector_overlap","ftlpu.projection_page_statistics","ftlpu.projection_consumer_overlap","ftlpu.external_output_indices"})
    if(auto attr=module->getAttr(name)) policies.set(name,attr);
  if(!allowConvOverlap)policies.set("ftlpu.projection_conv_overlap",mlir::BoolAttr::get(&context,false));
  if(!allowVectorOverlap)policies.set("ftlpu.projection_vector_overlap",mlir::BoolAttr::get(&context,false));
  if(!allowVectorOverlap)policies.set("ftlpu.projection_consumer_overlap",mlir::BoolAttr::get(&context,false));
  if(weightPageRowLimit>0)
    policies.set("ftlpu.weight_page_rows",mlir::IntegerAttr::get(mlir::IntegerType::get(&context,64),weightPageRowLimit));
  auto weightPolicy=fc::target::GraphWeightPaging::resolve(*target,policies.getDictionary(&context));
  const bool directColumns=directColumnCandidate(function,planner,gatedProjection,weightPolicy.overlap,policies);
  selectGraphColumns(function,planner,weightPolicy,policies,saved,directColumns);
  // Save only the permitted search scope. A Plan does not know whether
  // the bound weight rows, queues and MXM train can share a rendezvous.
  // Other projections retain their own (e.g. FP8 tiling) paging policy.
  const auto ingressPolicy=[&]() -> mlir::StringAttr {
    constexpr auto option="ftlpu.projection_paging";
    constexpr auto key="ftlpu.plan.projection_paging";
    const auto requested=module->getAttrOfType<mlir::StringAttr>(option);
    auto adaptive=[](mlir::StringAttr value) {
      return value && (value.getValue()=="bandwidth-local" || value.getValue()=="bandwidth");
    };
    if(module->hasAttr(option) && (!requested || (!adaptive(requested) &&
        requested.getValue()!="capacity" && requested.getValue()!="bandwidth-uniform")))
      throw std::runtime_error("invalid projection paging policy");
    const bool recorded=suppliedPlan && suppliedPlan->hasAttr(key);
    if(!recorded && !adaptive(requested))return {};
    bool eligible=false;
#if defined(FTLPU_EXPERIMENTAL_PAGE_HOLD) && defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS)
    eligible=weightPolicy.overlap && planner.columnQK && planner.splitMxmResults &&
        planner.groupedOutputPipeline && target->streams().streams_per_direction==32 &&
        target->throughput().mxms_per_hemisphere==2 && target->throughput().mxm_weight_buffers==2 &&
        canPipelineProjectedAttention(function,planner,weightPolicy,policies);
#endif
    if(!suppliedPlan)return eligible?requested:mlir::StringAttr{};
    const auto selected=suppliedPlan->getAttrOfType<mlir::StringAttr>(key);
    if(recorded && (!eligible || !adaptive(selected)))
      throw std::runtime_error("invalid Plan projection paging policy or incompatible target");
    // Absence in a saved Plan is the original capacity policy, even when
    // an otherwise identical graph now has a profitable split candidate.
    if(eligible && requested && requested!=selected)
      throw std::runtime_error("Plan -> Tensor requires replanning: projection paging policy mismatch");
    return selected;
  }();
  if(ingressPolicy)policies.set("ftlpu.projection_paging",ingressPolicy);
  // Earlier Plans explicitly retain their original all-of rendezvous.
  const bool staggerReceivers=saved.select("ftlpu.plan.stagger_page_receivers",
      ingressPolicy && ingressPolicy.getValue()=="bandwidth",
      "invalid independent weight receiver policy");
  if(staggerReceivers)policies.set("ftlpu.stagger_page_receivers",mlir::UnitAttr::get(&context));
  const bool headSlotPriority=saved.select("ftlpu.plan.head_slot_priority",
      staggerReceivers && planner.scoreLookahead, "invalid projection head slot priority");
  if(headSlotPriority)policies.set("ftlpu.head_slot_priority",mlir::UnitAttr::get(&context));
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
  effectiveWeightPageRows=weightPolicy.overlap?weightPolicy.rows:0;
  planner.policies = weightPolicy.attributes(&context,policies.getDictionary(&context));
  const auto wideConv=planner.policies.getAs<mlir::BoolAttr>("ftlpu.sxm_wide");
  const auto legacyConv=planner.policies.getAs<mlir::BoolAttr>("ftlpu.depthwise_conv_distributed_output");
  if(legacyConv)planner.distributedConvOutput=legacyConv.getValue();
  else if(wideConv && wideConv.getValue())planner.distributedConvOutput=false;
  if (auto strategy = module->getAttrOfType<mlir::StringAttr>("ftlpu.ffn_schedule"))
    planner.ffnStrategy = strategy.getValue() == "fused" ? fc::FfnScheduleStrategy::Fused : fc::FfnScheduleStrategy::Tail;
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
  std::map<I, llvm::SmallVector<mlir::Operation*>> groups;
  llvm::DenseMap<mlir::Operation*, I> groupOf;
  if (suppliedPlan) groups=fc::plan::readConnectedRegions(suppliedPlan,function);
  else if(planner.columnAffine) {
    for(auto &op:function.front().without_terminator())groups[0].push_back(&op);
  } else groups=fc::plan::chooseConnectedRegions(function,graph,*target,planner.columnStreams,
      [&](auto &attention){return planner.planarAttentionEligible(attention);});
  if(planner.columnAffine && (groups.size()!=1 || groups.begin()->second.size()+1!=function.front().getOperations().size()))
    throw std::runtime_error("affine column plan must preserve the complete SSA chain");
  for (const auto &[id,members] : groups)
    for (auto *member : members) groupOf[member]=id;
  if (directColumns) {
    for (auto gate:function.getOps<fc::kernel::VectorAluOp>()) {
      if (!gate->hasAttr("ftlpu.silu_algorithm")) continue;
      auto *product=*gate.getResult().getUsers().begin();
      auto member=groupOf.find(gate.getOperation());
      if (member==groupOf.end() || !groupOf.count(product) ||
          groupOf.lookup(product)!=member->second || groups.at(member->second).size()!=2)
        throw std::runtime_error("direct sigmoid requires a shared SiLU and product Plan region");
    }
  }
  std::map<mlir::Operation*,NormalizationHandoff> normHandoffs;
  std::map<mlir::Operation*,mlir::Operation*> handoffProducers;
  std::set<mlir::Operation*> handoffNorms;
  KernelPlanIds kernelPlanIds(function);
  context.getOrLoadDialect<fc::plan::PlanDialect>();
  planner.kernelHandoffPlan=mlir::ModuleOp::create(function.getLoc());
  if(ingressPolicy)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.projection_paging",ingressPolicy);
  if(staggerReceivers)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.stagger_page_receivers",mlir::UnitAttr::get(&context));
  if(headSlotPriority)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.head_slot_priority",mlir::UnitAttr::get(&context));
  if(planner.gateReturn)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.vxm_gate_return",mlir::UnitAttr::get(&context));
  if(planner.simpleSwiGlu)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.vxm_simple_swiglu",mlir::UnitAttr::get(&context));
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
  if(planner.columnAffine)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.vxm_affine",mlir::UnitAttr::get(&context));
  if(planner.splitAffineRows)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.split_affine_rows",mlir::UnitAttr::get(&context));
  if(planner.orderedColumnAdds)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.ordered_column_adds",mlir::UnitAttr::get(&context));
  if(planner.pairedNormInputs)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.paired_norm_inputs",mlir::UnitAttr::get(&context));
  if(planner.channelAffine)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.channel_affine",mlir::UnitAttr::get(&context));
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
  if(planner.scoreLookahead)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.score_lookahead",mlir::UnitAttr::get(&context));
  if(planner.groupedOutputPipeline)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.grouped_output_pipeline",mlir::UnitAttr::get(&context));
  if(planner.groupedHeadPipeline)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.grouped_head_pipeline",mlir::UnitAttr::get(&context));
  if(planner.paddedPanelKeyWords)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.padded_panel_key_words",mlir::UnitAttr::get(&context));
  if(planner.foldPanelReductions)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.fold_panel_reductions",mlir::UnitAttr::get(&context));
  if(planner.panelFeedbackFold)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.panel_feedback_fold",mlir::UnitAttr::get(&context));
  if(planner.panelOperandRows)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.panel_operand_rows",mlir::UnitAttr::get(&context));
  if(planner.panelPairedFifo)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.panel_paired_fifo",mlir::UnitAttr::get(&context));
  if(planner.panelHoldInputs)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.panel_hold_inputs",mlir::UnitAttr::get(&context));
  if(planner.panelFifoQueues)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.panel_fifo_queues",mlir::UnitAttr::get(&context));
  if(planner.panelBankedColumns)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.panel_banked_columns",mlir::UnitAttr::get(&context));
  if(planner.panelQueryPipeline)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.panel_query_pipeline",mlir::UnitAttr::get(&context));
  if(planner.panelDirectFifo)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.panel_direct_fifo",mlir::UnitAttr::get(&context));
  if(planner.panelFifoOverlap)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.panel_fifo_overlap",mlir::UnitAttr::get(&context));
  if(planner.panelSoftmaxColumns)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.panel_softmax_columns",mlir::UnitAttr::get(&context));
  if(planner.pairSoftmaxRows)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.paired_softmax_rows",mlir::UnitAttr::get(&context));
  if(planner.shareStripeGains)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.shared_stripe_gains",mlir::UnitAttr::get(&context));
  if(planner.shortBiasedAttention)
    (*planner.kernelHandoffPlan)->setAttr(planner.stripedBiasedAttention?
        "ftlpu.plan.striped_biased_attention":"ftlpu.plan.short_biased_attention",mlir::UnitAttr::get(&context));
  planner.symbolicTilesOnly=!suppliedPlan;
  planner.useFifoPanels=!suppliedPlan;
  planner.allowIndependentTails=tryIndependentTails && !suppliedPlan;
  if(suppliedPlan && suppliedPlan->hasAttr("ftlpu.plan.independent_activation_sides")) {
    if(!suppliedPlan->getAttrOfType<mlir::UnitAttr>("ftlpu.plan.independent_activation_sides"))
      throw std::runtime_error("invalid split activation selection");
    planner.allowIndependentTails=true;
  }
  planner.pairRemainderRows=!suppliedPlan && planner.allowIndependentTails;
  if(suppliedPlan && suppliedPlan->hasAttr("ftlpu.plan.paired_remainder_rows")) {
    if(!planner.allowIndependentTails ||
       !suppliedPlan->getAttrOfType<mlir::UnitAttr>("ftlpu.plan.paired_remainder_rows"))
      throw std::runtime_error("invalid paired row selection");
    planner.pairRemainderRows=true;
  }
  planner.alternateSumPages=!suppliedPlan && planner.pairRemainderRows;
  if(suppliedPlan && suppliedPlan->hasAttr("ftlpu.plan.alternate_sum_pages")) {
    if(!planner.pairRemainderRows ||
       !suppliedPlan->getAttrOfType<mlir::UnitAttr>("ftlpu.plan.alternate_sum_pages"))
      throw std::runtime_error("invalid alternate sum page selection");
    planner.alternateSumPages=true;
  }
  const bool unevenEligible=planner.alternateSumPages && planner.columnPipeline &&
      planner.columnStreams && planner.splitMxmResults && planner.independentHalfScales;
  planner.allowUnequalTails=!suppliedPlan && unevenEligible;
  if(suppliedPlan && suppliedPlan->hasAttr("ftlpu.plan.unequal_projection_tails")) {
    if(!unevenEligible ||
       !suppliedPlan->getAttrOfType<mlir::UnitAttr>("ftlpu.plan.unequal_projection_tails"))
      throw std::runtime_error("invalid unequal projection tail selection");
    planner.allowUnequalTails=true;
  }
  planner.quarterFifoPanels=!suppliedPlan;
  if(suppliedPlan && suppliedPlan->hasAttr("ftlpu.plan.fifo_quarters")) {
    if(!suppliedPlan->getAttrOfType<mlir::UnitAttr>("ftlpu.plan.fifo_quarters") ||
       !suppliedPlan->hasAttr("ftlpu.plan.fifo_panels"))
      throw std::runtime_error("invalid FIFO panel partition");
    planner.quarterFifoPanels=true;
  }
  if(suppliedPlan && suppliedPlan->hasAttr("ftlpu.plan.fifo_panels")) {
    if(!suppliedPlan->getAttrOfType<mlir::UnitAttr>("ftlpu.plan.fifo_panels"))
      throw std::runtime_error("invalid FIFO panel selection");
    planner.useFifoPanels=true;
  }
  planner.replayNativeRegions=bool(suppliedPlan);
  if (suppliedPlan)
    for (auto region:suppliedPlan.getOps<mlir::ModuleOp>()) planner.savedNativeRegions.push_back(region);
  if (!suppliedPlan) {
    fc::plan::saveConnectedRegions(*planner.kernelHandoffPlan,function,groups,*target,weightPolicy.rows);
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
  if (!suppliedPlan) {
    mlir::Builder b(&context);
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.tiling",b.getDictionaryAttr({
        b.getNamedAttr("retain_native_rhs",b.getBoolAttr(retainNativeRhs)),
        b.getNamedAttr("independent_output_rows",b.getBoolAttr(useIndependentOutputRows)),
        b.getNamedAttr("conv_overlap",b.getBoolAttr(allowConvOverlap)),
        b.getNamedAttr("vector_overlap",b.getBoolAttr(allowVectorOverlap)),
        b.getNamedAttr("heads_per_tile",b.getI64IntegerAttr(scaledMatvecHeadLimit)),
        b.getNamedAttr("tight_fit",b.getBoolAttr(tightFitMemory)),
        b.getNamedAttr("page_row_limit",b.getI64IntegerAttr(weightPageRowLimit)),
        b.getNamedAttr("page_first",b.getBoolAttr(allowPageFirst)),
        b.getNamedAttr("partial_sums",b.getStringAttr(pageSumPlacementName(pageSumPlacement)))}));
  }
  if(!normFallbackReason.empty())
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.normalization_fallback",mlir::StringAttr::get(&context,normFallbackReason));
  const auto normLegacy=planner.policies.getAs<mlir::BoolAttr>("ftlpu.norm_distributed16");
  auto normHandoffPolicy=function->getAttrOfType<mlir::BoolAttr>("ftlpu.planar_norm_handoff");
  if(!normHandoffPolicy)normHandoffPolicy=module->getAttrOfType<mlir::BoolAttr>("ftlpu.planar_norm_handoff");
  if(!normFallbackReason.empty())
    planner.strategySelections.push_back(J{{"decision","retain_native_channel_order"},
        {"rejected","partition_complete_reduction_rows"},{"reason",normFallbackReason}});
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
      const std::string nativeReason=!normFallbackReason.empty()?normFallbackReason:
          normHandoffPolicy && !normHandoffPolicy.getValue()?"preserve native channel order by policy":"";
      auto plan=chooseNormalizationHandoff(conv,target->memory().words_per_bank,nativeReason,planner.strategySelections);
      if(!plan)continue;
      emitNormalizationPlan(*planner.kernelHandoffPlan,kernelPlanIds,conv,*plan);
    }
  }
  auto selectedPlan = suppliedPlan ? suppliedPlan : *planner.kernelHandoffPlan;
  const SavedGraphChoices savedChoices{selectedPlan};
  savedChoices.verify("ftlpu.plan.stagger_page_receivers",staggerReceivers,
                      "invalid independent weight receiver policy");
  savedChoices.verify("ftlpu.plan.head_slot_priority",headSlotPriority,
                      "invalid projection head slot priority");
  savedChoices.verify("ftlpu.plan.vxm_gate_return",planner.gateReturn,
                      "incompatible Gate return routing");
  savedChoices.verify("ftlpu.plan.vxm_simple_swiglu",planner.simpleSwiGlu,
                      "incompatible SwiGLU arithmetic");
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
  savedChoices.verify("ftlpu.plan.vxm_affine",planner.columnAffine,"invalid VXM affine selection");
  savedChoices.verify("ftlpu.plan.split_affine_rows",planner.splitAffineRows,"invalid affine row split");
  savedChoices.verify("ftlpu.plan.channel_affine",planner.channelAffine,"invalid channel affine strategy");
  savedChoices.verify("ftlpu.plan.ordered_column_adds",planner.orderedColumnAdds,
                      "invalid ordered FP32 column additions");
  savedChoices.verify("ftlpu.plan.paired_norm_inputs",planner.pairedNormInputs,"invalid paired normalization strategy");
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

  std::map<I,mlir::DictionaryAttr> fp8Pages;
  std::map<I,fc::plan::PlanRegionOp> residualRegions;
  std::set<I> finalSumNarrowing;
  std::map<I,fc::plan::PlanRegionOp> packedActivations;
  for (auto region:selectedPlan.getOps<fc::plan::PlanRegionOp>()) {
    if (region->hasAttr("final_sum_bf16_reader")) {
      const I id=region.getIdAttr().getInt();
      finalSumNarrowing.insert(id);
      if(groups.at(id).size()==1 && feedsPackedActivation(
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
  if(selectedPlan->hasAttr("ftlpu.plan.vxm_output_each") != bool(streamVxm && streamVxm.getValue()))
    throw std::runtime_error("Plan -> Tensor requires replanning: VXM repeat output policy changed");
  if(selectedPlan->hasAttr("ftlpu.plan.vxm_rne_boundaries") != bool(boundaryRne && boundaryRne.getValue()))
    throw std::runtime_error("Plan -> Tensor requires replanning: resident BF16 rounding changed");
  if(selectedPlan->hasAttr("ftlpu.plan.native_vxm_activations")!=bool(target->throughput().native_vxm_activations))
    throw std::runtime_error("Plan -> Tensor requires replanning: native activation ISA selection differs");
  if(field(selectedPlan->getAttrDictionary(),"ftlpu.plan.word_lanes")!=target->memory().bytes_per_word)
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
        } else {
          const I word=target->memory().bytes_per_word;
          // Keep a single logical state binding even for a ragged
          // channel tail. The planar ingress pads each physical row.
          const bool partial=src.shape.size()==2 && (src.shape[1]<word ||
              (src.dtype=="bf16" && src.shape[1]%word));
          src=planner.join(src,"external_indexed_view",partial);
        }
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
          if (auto size=layout->second.get("k_per_page")) clone->setAttr("planned_page_k",size);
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
    const auto label=name ? name.getValue().str() : "region"+std::to_string(group);
    std::vector<Tensor> lowered;
    if(ops.size()==1 && args.size()==2 && selected==handoffProducers.end())
      if(auto conv=llvm::dyn_cast<fc::kernel::DepthwiseConv1DOp>(ops.front()))
        if(auto filter=planner.lowerScalarFilter(conv,label,source,args[0],args[1]))
          lowered.push_back(std::move(*filter));
    if(lowered.empty())
      lowered = planner.lower(J{{"name",label},{"kernel",source}},std::move(args),std::move(results),
                              privateProjection,finalSumNarrowing.count(group)!=0);
    if(selected!=handoffProducers.end())
      lowered[0]=reorderChannelAxis(lowered[0],normHandoffs.at(selected->second).logicalToPhysical,false);
    if(ops.size()==1 && handoffNorms.count(ops.front()))
      for(I i=begin;i<I(planner.nodes.size());++i)planner.nodes[i].localNormalizationRows=true;
    for (auto [value,t] : llvm::zip(outputs,lowered)) values[value] = std::move(t);
    done.insert(group);
  };
  std::vector<Tensor> finals;
  for(auto value:function.front().getTerminator()->getOperands())materialize(value);
  for (auto value : function.front().getTerminator()->getOperands()) {
    const auto &tensor=values.find(value)->second;
    auto *owner=value.getDefiningOp();
    if(owner && llvm::isa<fc::kernel::HcPreOp,fc::kernel::HcPostOp,fc::kernel::HcMixesOp>(owner))
      finals.push_back(planner.publicTokenRows("export"+std::to_string(finals.size()),tensor));
    else finals.push_back(tensor);
  }
  if(planner.independentHalfScales && !planner.usedIndependentScales)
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
  nativeRhsReuses = planner.nativeRhsReuses;
  maxScaledMatvecHeadsUsed = planner.maxScaledMatvecHeadsUsed;
  for (auto [index,node]:llvm::enumerate(planner.nodes)) node.kernelTileIndex=index;
  if (!suppliedPlan) {
    scheduleVideoGatherPhases(planner,finals);
    if(!tightFitMemory)schedulePairedWindowLookahead(planner,finals);
    if(tightFitMemory)scheduleAttentionConsumers(planner,finals);
  }
  usedPageFirst = planner.canRetryRowFirst();
  if (suppliedPlan && planner.nextNativeRegion!=planner.savedNativeRegions.size())
    throw std::runtime_error("saved Plan contains unused native tile decisions");
  Linker linker(planner,std::move(finals),directory,tightFitMemory,planOnlyOutput,suppliedPlan);
  if (!suppliedPlan) return std::move(linker.exportedPlan);
  if(auto file=module->getAttrOfType<mlir::StringAttr>("ftlpu.resident_interface"))
    linker.bindResidentInterface(file.getValue().str());
  plannedConvOverlap=llvm::any_of(planner.nodes,[](const Node& node){
    return node.projectionConvGroup>=0 && !node.projectionVectorMember;
  });
  plannedVectorOverlap=llvm::any_of(planner.nodes,[](const Node& node){return node.projectionVectorMember || splitPrefixSlot(node);});
  linker.tryIndependentOutputRows=useIndependentOutputRows;
  linker.rowMode=rowMode;
  linker.tryFirstAddBands=tryFirstAddBands;
  linker.tryProjectionBands=tryProjectionBands;
  linker.tryTerminalBands=tryTerminalBands;
  mlir::OwningOpRef<mlir::ModuleOp> tensor;
  try {
    tensor=linker.build();
    if(linker.consumedResidentInputs.size()!=linker.residentInputs.size())
      throw std::runtime_error("incomplete resident input binding");
    if(linker.consumedRepeats.size()!=linker.repeatedInputs.size())
      throw std::runtime_error("unused resident broadcast argument");
  } catch(const GraphSramAllocationFailure &error) {
    if(linker.usedProjectionBands) {

      throw ProjectionBandRetry(error.what(),linker.usedFirstAddBands);
    }
    if(!linker.terminalBands.empty()) {

      throw TerminalBandRetry(error.what());
    }
    if(planner.allowIndependentTails &&
       llvm::any_of(planner.nodes,[](const Node &n){return n.independentActivationSides;}))
      throw IndependentTailRetry(error.what());
    if(linker.reservedDelayedRows) {
      // Retry only reservations this attempt actually made. A physical
      // Tensor which records halves must never be rebound without them.
      if(!linker.boundHalfReaders.empty()) {

        throw DelayedRowPlacementRetry(error.what(),DelayedRowMode::Whole);
      }
      throw DelayedRowPlacementRetry(error.what(),DelayedRowMode::None);
    }
    if(!normHandoffs.empty())throw NormalizationHandoffRetry(error.what());
    if(llvm::any_of(planner.nodes,[](const Node &n){return n.pairedPageSum;}))
      throw GraphPairedSumRetry(error.what());
    // A paired native read can require two producer ICUs and all the
    // scratch queues at once. Retry from SSA with ordinary gathers;
    // a strict Plan replay instead reports the unsatisfied constraint.
    if (pageSumPlacement!=PageSumPlacement::Independent &&
        (!linker.pageSumReads.empty() || !linker.localSumRhs.empty()))
      throw GraphLocalRowSumRetry(error.what());
    if(linker.placedIndependentOutputRows)throw GraphOutputPlacementRetry(error.what());
    throw;
  }
  std::ostringstream trace;
  trace << "{\"entry\":\"kernel\",\"stream_ir\":true,\"graph_matcher\":\"match_decoder_graph\",\"ffn_subgraphs\":"
      << ffnCount << ",\"deltanet_subgraphs\":" << deltaCount
      << ",\"shared_native_rhs_reuses\":" << nativeRhsReuses
      << ",\"projection_conv_sram_fallback\":" << (allowConvOverlap?"false":"true")
      << ",\"projection_vector_fallback\":" << (allowVectorOverlap?"false":"true")
      << ",\"projection_vector_fallback_reason\":" << std::quoted(vectorFallbackReason)
      << ",\"scaled_matvec_head_limit\":" << scaledMatvecHeadLimit
      << ",\"tight_fit_memory\":" << (tightFitMemory?"true":"false")
      << ",\"weight_page_rows\":" << effectiveWeightPageRows
      << ",\"weight_page_capacity_fallback\":" << (weightPageRowLimit>0?"true":"false")
      << ",\"memory_planning\":\"whole_graph_tensor_before_schedule\"}\n";
  (*tensor->getOps<mlir::func::FuncOp>().begin())->setAttr("ftlpu.origin_report",mlir::StringAttr::get(&context,trace.str()));
  return tensor;
}

#include "WindowCachePrefixAbi.inc"

static mlir::OwningOpRef<mlir::ModuleOp> runConnectedGraphStage(
    mlir::ModuleOp module, const fs::path &directory, const fs::path &planOnlyOutput,
    mlir::ModuleOp suppliedPlan, bool allowReplanning) {
  const bool planRequested=!suppliedPlan;
  if (suppliedPlan && mlir::failed(fc::plan::verifyResolvedHandoffs(suppliedPlan)))
    throw std::runtime_error("connected lowering requires resolved symbolic handoffs");
  bool allowConvOverlap=true,allowVectorOverlap=true,retainNativeRhs=true;
  bool useIndependentOutputRows=true;
  I scaledMatvecHeadLimit=32;
  I weightPageRowLimit=0;
  auto function=*module.getOps<mlir::func::FuncOp>().begin();
  auto target=fc::target::LPUTargetModel::from_operation(function);
  if(mlir::failed(target))throw std::runtime_error("invalid target");
  fc::prepare_window_cache_abi(module,function,target->throughput().mxm_rows,
                           planRequested ? fs::path{} : directory);
  // Keep at least one full-K projection item in each page. Explicit user
  // page sizes remain fixed; automatic sizing is a bounded graph restart.
  I minimumWeightPageRows=target->throughput().tile_rows;
  bool canResizeWeightPages=!module->hasAttr("ftlpu.weight_page_rows");
  function.walk([&](fc::kernel::BlockFp8ProjectionOp){canResizeWeightPages=false;});
  function.walk([&](fc::kernel::MatmulOp op) {
    if(!op.getRhs().getType().getElementType().isInteger(8))return;
    const I tile=target->throughput().mxm_rows;
    const I stripes=target->attention_output_weight_slices().size();
    if(!stripes || tile%stripes)
      throw std::runtime_error("projection weight stripe count must divide the MXM width");
    minimumWeightPageRows=std::max(minimumWeightPageRows,
        ((I(op.getK())+tile-1)/tile)*(tile/stripes));
  });
  bool tightFitMemory=false;
  if (planRequested) function.walk([&](fc::kernel::DenseAttentionOp core) {
    tightFitMemory |= fc::plan::denseAttentionPrefersTightFit(core.getQuery().getType(),*target);
  });
  bool allowPageFirst=true;
  auto pageSumPlacement=PageSumPlacement::Band;
  std::string vectorFallbackReason,normFallbackReason;
  // Restore the accepted tile decomposition following an allocation-driven retry.
  if (suppliedPlan) {
    if (!suppliedPlan->getAttrOfType<mlir::DictionaryAttr>("ftlpu.plan.tiling"))
      throw std::runtime_error("incomplete Plan: missing tiling policy");
    if (auto choice=suppliedPlan->getAttrOfType<mlir::DictionaryAttr>("ftlpu.plan.tiling")) {
      const auto flag=[&](llvm::StringRef key) {
        auto a=choice.getAs<mlir::BoolAttr>(key);
        if (!a) throw std::runtime_error("missing Plan tiling policy "+key.str());
        return a.getValue();
      };
      retainNativeRhs=flag("retain_native_rhs"); useIndependentOutputRows=flag("independent_output_rows");
      allowConvOverlap=flag("conv_overlap"); allowVectorOverlap=flag("vector_overlap");
      tightFitMemory=flag("tight_fit"); allowPageFirst=flag("page_first");
      scaledMatvecHeadLimit=field(choice,"heads_per_tile",-1);
      weightPageRowLimit=field(choice,"page_row_limit",-1);
      auto mode=choice.getAs<mlir::StringAttr>("partial_sums");
      if (scaledMatvecHeadLimit<1 || scaledMatvecHeadLimit>32 || weightPageRowLimit<0 || !mode)
        throw std::runtime_error("invalid Plan tile dimensions or partial-sum policy");
      if (mode.getValue()=="wave_column_pairs") pageSumPlacement=PageSumPlacement::WaveColumnPairs;
      else if (mode.getValue()=="column_pairs") pageSumPlacement=PageSumPlacement::ColumnPairs;
      else if (mode.getValue()=="independent") pageSumPlacement=PageSumPlacement::Independent;
      else if (mode.getValue()!="band") throw std::runtime_error("unknown partial-sum tiling policy");
    }
    if (auto reason=suppliedPlan->getAttrOfType<mlir::StringAttr>("ftlpu.plan.normalization_fallback"))
      normFallbackReason=reason.getValue().str();
  }
  bool tryIndependentTails=!suppliedPlan ||
      suppliedPlan->hasAttr("ftlpu.plan.independent_activation_sides");
  const auto returnToPlanning=[&](const std::exception &error) {
    if (suppliedPlan && !allowReplanning)
      throw std::runtime_error(std::string("Plan -> Tensor requires replanning: ")+error.what());
    suppliedPlan={};
  };
  for(;;) {
    bool plannedConvOverlap=false;
    bool plannedVectorOverlap=false;
    I nativeRhsReuses=0;
    I maxScaledMatvecHeadsUsed=0;
    I effectiveWeightPageRows=0;
    bool usedPageFirst=false;
    try {
      auto runStage=[&](const fs::path &outputPlan,mlir::ModuleOp selected) {
        // Rebuild from the same Plan on each attempt so a split-half
        // capacity miss does not discard independent whole-row reuse.
        bool bands=true,projectionBands=true,firstAddBands=true;
        auto mode=DelayedRowMode::WholeAndSplit;
        for(;;) {
          try {
            return lowerConnectedDecoderGraph(module,directory,retainNativeRhs,
                                        useIndependentOutputRows,mode,bands,projectionBands,firstAddBands,tryIndependentTails,
                                        allowConvOverlap,allowVectorOverlap,nativeRhsReuses,
                                        plannedConvOverlap,plannedVectorOverlap,vectorFallbackReason,normFallbackReason,
                                        scaledMatvecHeadLimit,maxScaledMatvecHeadsUsed,tightFitMemory,
                                        weightPageRowLimit,effectiveWeightPageRows,allowPageFirst,usedPageFirst,pageSumPlacement,outputPlan,selected);
          } catch(const ProjectionBandRetry &error) {
            if(std::getenv("FTLPU_GRAPH_PROGRESS"))llvm::errs()<<"projection bands: "<<error.what()<<"\n";
            if(!projectionBands)throw;
            if(firstAddBands && error.firstAdd)firstAddBands=false;
            else projectionBands=false;
          } catch(const TerminalBandRetry &) {
            if(!bands)throw;
            bands=false;
          } catch(const DelayedRowPlacementRetry &retry) {
            if(retry.next>=mode)throw;
            mode=retry.next;
          }
        }
      };
      if (planRequested) return runStage(planOnlyOutput,{});
      // Placement may return to planning after a resource conflict. Freeze and
      // verify the replacement Plan before starting another allocation attempt.
      mlir::OwningOpRef<mlir::ModuleOp> replacement;
      if (!suppliedPlan) {
        replacement=runStage(directory/"plan.mlir",{});
        if (!replacement || mlir::failed(fc::plan::verifySymbolicPlan(*replacement)))
          throw std::runtime_error("invalid replacement Plan after allocation feedback");
      }
      auto accepted=suppliedPlan ? suppliedPlan : *replacement;
      auto result=runStage({},accepted);
      return result;
    } catch(const IndependentTailRetry &error) {
      // A pinned Tensor or a strict external Plan cannot change its K
      // groups. Otherwise rebuild once with independent tail pages.
      if(!tryIndependentTails)throw;
      returnToPlanning(error);
      tryIndependentTails=false;
      llvm::errs()<<"graph: retrying separate N tails: "<<error.what()<<"\n";
    } catch(const NormalizationHandoffRetry &error) {
      returnToPlanning(error);
      if(!normFallbackReason.empty())throw;
      normFallbackReason=error.what();
      llvm::errs()<<"graph: retrying native channel order: "<<normFallbackReason<<"\n";
    } catch(const GraphLocalRowSumRetry &error) {
      returnToPlanning(error);
      pageSumPlacement=PageSumPlacement::Independent;
      llvm::errs()<<"graph: retrying resident sums with staged inputs: "<<error.what()<<"\n";
    } catch(const GraphPairedSumRetry &error) {
      returnToPlanning(error);
      pageSumPlacement=retryPageSums(pageSumPlacement,error);
    } catch(const GraphOutputPlacementRetry &error) {
      returnToPlanning(error);
      useIndependentOutputRows=false;
      llvm::errs()<<"graph: retrying with the original SRAM output rows: "<<error.what()<<"\n";
    } catch(const GraphSramAllocationFailure &error) {
      returnToPlanning(error);
      if(usedPageFirst) {
        allowPageFirst=false;
        llvm::errs()<<"graph: retrying token-row-first placement: "<<error.what()<<"\n";
        continue;
      }
      // Keep all established first-fit/tiling successes. Try exactly one
      // whole-graph placement restart only after those strategies are spent.
      if(tightFitMemory) {
        if(!canResizeWeightPages || effectiveWeightPageRows<=minimumWeightPageRows)throw;
        const I alignment=target->throughput().tile_rows;
        weightPageRowLimit=std::max(minimumWeightPageRows,
            (effectiveWeightPageRows/2/alignment)*alignment);
        tightFitMemory=false;
        llvm::errs()<<"graph: SRAM pressure; retry complete lowering with "
            <<weightPageRowLimit<<" rows per weight page: "<<error.what()<<"\n";
        continue;
      }
      // Retry from SSA with shorter live ranges. Keep the existing State tile
      // reuse when serializing projection/conv suffices to fit the program.
      if(allowVectorOverlap && plannedVectorOverlap) {
        allowVectorOverlap=false;
        vectorFallbackReason=error.what();
      } else if(allowConvOverlap && plannedConvOverlap)allowConvOverlap=false;
      else if(retainNativeRhs && nativeRhsReuses)retainNativeRhs=false;
      else if(maxScaledMatvecHeadsUsed>1) {
        // Independent heads have no cross-head reduction. Retry the original
        // SSA graph with smaller state groups, so immutable ingress and the
        // retained state images can use several partially free bank ranges.
        // Preserve every FP32 state byte and all physical queue constraints.
        // This is a capacity-driven high-level lowering choice, never a split
        // of an already emitted FU instruction stream.
        scaledMatvecHeadLimit=(maxScaledMatvecHeadsUsed+1)/2;
        if(std::getenv("FTLPU_GRAPH_PROGRESS"))llvm::errs()
            <<"graph: SRAM pressure; retry scaled_matvec with at most "
            <<scaledMatvecHeadLimit<<" heads per tile: "<<error.what()<<"\n";
      }
      else {
        tightFitMemory=true;
        llvm::errs()<<"graph: SRAM pressure; retry complete placement with tight-fit rows: "<<error.what()<<"\n";
      }
    }
  }
}

mlir::OwningOpRef<mlir::ModuleOp> ftlpu::compiler::plan_connected_kernel(
    mlir::ModuleOp kernel, const fs::path &planOutput) {
  return runConnectedGraphStage(kernel,planOutput.parent_path(),planOutput,{},false);
}

mlir::OwningOpRef<mlir::ModuleOp> ftlpu::compiler::allocate_connected_plan(
    mlir::ModuleOp kernel, mlir::ModuleOp plan, const fs::path &directory,
    bool returnToPlannerOnConflict) {
  if (!plan) throw std::runtime_error("Tensor allocation requires a selected Plan");
  return runConnectedGraphStage(kernel,directory,{},plan,returnToPlannerOnConflict);
}

static void runImportedGraph(const fs::path &input,const fs::path &output,const fs::path &config,
                             const fs::path &directory,bool planOnly,const fs::path &savedPlan) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect,fc::kernel::KernelDialect,fc::plan::PlanDialect,
                  fc::tensor::TensorDialect,fc::stream::StreamDialect,fc::schedule::ScheduleDialect>();
  mlir::MLIRContext context(registry);
  context.disableMultithreading();
  context.loadAllAvailableDialects();
  auto module=importLogicalKernelModule(input,directory,context);
  fc::target::LPUTargetModel target;
  if (!config.empty()) {
    std::string error;
    auto loaded=fc::target::LPUTargetModel::from_json(read(config),error);
    if (mlir::failed(loaded)) throw std::runtime_error(error);
    target=*loaded;
  }
  (*module)->setAttr("ftlpu.target",target.to_attribute(&context));
  mlir::PassManager pm(&context);
  if (savedPlan.empty())
    pm.addNestedPass<mlir::func::FuncOp>(fc::create_kernel_to_plan_pass(planOnly ? output.string() : ""));
  if (!planOnly) {
    pm.addNestedPass<mlir::func::FuncOp>(fc::create_plan_to_tensor_pass(savedPlan.string(),-1));
    pm.addNestedPass<mlir::func::FuncOp>(fc::create_lower_tensor_to_stream_pass());
    pm.addNestedPass<mlir::func::FuncOp>(fc::create_lower_stream_to_schedule_pass());
    pm.addNestedPass<mlir::func::FuncOp>(fc::create_verify_schedule_pass());
  }
  if (mlir::failed(pm.run(*module))) throw std::runtime_error("imported Kernel graph failed Plan lowering");
  if (planOnly) return;
  std::error_code ec; llvm::raw_fd_ostream stream(output.string(),ec);
  if (ec) throw std::runtime_error(ec.message());
  module->print(stream); stream.close();
  if (stream.has_error()) throw std::runtime_error("failed to write Schedule");
}

void ftlpu::compiler::plan_logical_kernel_graph(const fs::path &input,const fs::path &output,const fs::path &config) {
  runImportedGraph(input,output,config,fs::absolute(output).parent_path(),true,{});
}
void ftlpu::compiler::compile_logical_kernel_graph(const fs::path &input,const fs::path &output,
    const fs::path &config,const fs::path &directory,const fs::path &savedPlan) {
  runImportedGraph(input,output,config,directory,false,savedPlan);
}
