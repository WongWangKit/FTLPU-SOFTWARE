#include "BlockFp8ActivationLowering.hpp"
#include "ftlpu/compiler/Dialect/Kernel/Analysis/matmul_epilogue.hpp"
#include "ftlpu/compiler/Transforms/logical_kernel_graph.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/kernel_regions.hpp"
#include "ftlpu/compiler/Dialect/Kernel/IR/kernel_dialect.hpp"
#include "ftlpu/compiler/Dialect/Plan/IR/plan_dialect.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/normalization_handoff.hpp"
#include "ftlpu/compiler/Dialect/Kernel/Analysis/decoder_graph.hpp"
#include "ftlpu/compiler/Dialect/Tensor/IR/tensor_dialect.hpp"
#include "../../Schedule/Transforms/PhysicalStreamContext.hpp"

namespace {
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
    if (target.throughput().native_vxm_activations && parsedFunction.front().getOperations().size()==3 &&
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
          return {residentSwiGlu(name,input[gateArg.getArgNumber()],input[upArg.getArgNumber()])};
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
          target.memory().bytes_per_word>=32) {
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
        const I bandRows=pairedBands ? std::min(depth,word) : depth;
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
            tile==32 && x.shape[0]%tile==0 && x.shape[1]%tile==0 && outputs[0].dtype=="bf16")
          return {lowerResidentRmsNorm(name,x,gain,op.getEpsilon().convertToFloat())};
        if (x.dtype=="bf16" && gain.dtype=="f32" && gain.external() &&
            outputs[0].dtype=="bf16" && supportsPlanarRmsNorm())
          return {nativeNormRows(name,x,&gain,op.getEpsilon().convertToFloat(),1.f)};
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
      if(target.memory().bytes_per_word==32 && input[0].dtype=="bf16" &&
         input[0].shape[0]*((width+31)/32)<=target.memory().words_per_bank)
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
        // Fixed ports keep full FP32 state. Never silently choose the
        // old BF16 reload or a chunk algorithm with a different order.
        if(word==32 && v%word==0 && k%word==0 && heads*k*(v/word)<=depth &&
           input[0].shape[0]*heads*k<=depth && k<=fc::native::maxResidentRows &&
           8*heads*(v/word)*input[0].shape[0]<=target.icu_memory().vxm_imem_depth &&
           !policies.get("ftlpu.vector_bf16_spill"))
          return add(name,source,input,outputs);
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

class Linker final : public PhysicalContext {
public:

  mlir::OwningOpRef<mlir::ModuleOp> exportedPlan;
  std::optional<fc::analysis::MemoryResourceRegion> selectOutputBinding(
      fc::analysis::MemoryResourcePlanner &resources,const fc::analysis::MemoryResourceRequest &request,
      Key key,mlir::DictionaryAttr prototype,fc::analysis::MemoryResourceSearchStats &stats) {
    {
      auto home=allocateGraphOutputRows(resources,request,key,prototype);
      stats=resources.lastSearch();
      {
        mlir::NamedAttrList record;
        record.set("name",s.b.getStringAttr(request.name));
        if (home) {
          record.set("slices",s.b.getDenseI64ArrayAttr(home->slices));
          record.set("banks",s.b.getDenseI64ArrayAttr(home->banks));
          record.set("hemispheres",s.b.getI64IntegerAttr(home->hemispheres));
          record.set("base_row",s.b.getI64IntegerAttr(home->base_row));
          record.set("search_counts",s.b.getDenseI64ArrayAttr({stats.candidates,stats.storage_rejections,stats.queue_rejections}));
          record.set("independent_rows",s.b.getBoolAttr(placedIndependentOutputRows));
        }
        outputBindings.push_back(record.getDictionary(&s.context));
      }
      return home;
    }
  }
  fc::analysis::MemoryAccessInterval accessStage(I index) {
    if(auto found=accessStageCache.find(index);found!=accessStageCache.end())return found->second;
    I begin=index,end=index+1;
    // Enclose the whole concurrent group. No queue may be borrowed between
    // beats of a coarse instruction, including paired/overlapped producers.
    bool changed=true;
    while(changed) {
      changed=false;
      for(I member=begin;member<end && member<I(planner.nodes.size());++member) {
        const auto& node=planner.nodes[member];
        for(I peer=0;peer<I(planner.nodes.size());++peer) {
          const auto& other=planner.nodes[peer];
          if((node.parallel>=0 && node.parallel==other.parallel) ||
              (node.projectionConvGroup>=0 && node.projectionConvGroup==other.projectionConvGroup) ||
              node.projectionSolvePeer==peer || other.projectionSolvePeer==member) {
            if(peer<begin) { begin=peer;changed=true; }
            if(peer>=end) { end=peer+1;changed=true; }
          }
        }
      }
    }
    return accessStageCache[index]={begin,end};
  }
  std::vector<fc::analysis::MemoryResourceCandidate> transportRoutes(I planes, I preferredBank,
                                                                      const std::string &side) {
    V banks{preferredBank};
    for (I bank=0;bank<s.target.memory().banks_per_slice;++bank)
      if (bank!=preferredBank) banks.push_back(bank);
    std::vector<fc::analysis::MemoryResourceCandidate> routes;
    for (I bank:banks) for (I first=0;first+planes<=s.target.memory().slices_per_hemisphere;++first)
      routes.push_back({range(planes,first),{bank},fc::analysis::memoryHemisphereMask(side),0});
    return routes;
  }
  mlir::ArrayAttr encodeRelayBands(const std::vector<fc::analysis::MemoryResourceRegion> &bands) {
    llvm::SmallVector<mlir::Attribute> entries;
    for (const auto &slot:bands) entries.push_back(s.b.getDictionaryAttr({
        s.b.getNamedAttr("bank",s.b.getI64IntegerAttr(slot.banks.front())),
        s.b.getNamedAttr("base_row",s.b.getI64IntegerAttr(slot.base_row)),
        s.b.getNamedAttr("first_slice",s.b.getI64IntegerAttr(slot.slices.front())),
        s.b.getNamedAttr("rows_through",s.b.getI64IntegerAttr(slot.rows))}));
    return s.b.getArrayAttr(entries);
  }
  mlir::ArrayAttr bindPeerRelays() {
    llvm::SmallVector<mlir::Attribute> tiles;
    // The last entry covers gathers of public outputs after all tiles drain.
    for (I n=0;n<=I(planner.nodes.size());++n) {
      mlir::NamedAttrList classes;
      if (peerRelayPlanes) for (std::string side:{"east","west"}) {
        size_t excluded=0;
        std::set<UnpackQueues> sources;
        auto resources=transportConstraints(n,side,{},excluded,&sources);
        for (I planes:peerRelayPlanes.asArrayRef()) for (I bank=0;bank<s.target.memory().banks_per_slice;++bank) {
          const auto key=relayClass(side,planes,bank);
          const auto depth=s.target.memory().sram_depth_rows;
          const auto routes=transportRoutes(planes,bank,side);
          auto bands=resources.drainedScratchBindings(routes,depth);
          classes.set(key,encodeRelayBands(bands));
          if (bank!=0 || (planes!=2 && planes!=4)) continue;
          for (const auto &source:sources) {
            auto blocked=[&](const auto &slot) {
              return (source.first<0 || source.first==slot.banks.front()) &&
                  llvm::any_of(slot.slices,[&](I id){return llvm::is_contained(source.second,id);});
            };
            if (!llvm::any_of(bands,blocked)) continue;
            auto available=routes;
            llvm::erase_if(available,blocked);
            classes.set(key+unpackClass(source),encodeRelayBands(resources.drainedScratchBindings(available,depth)));
          }
        }
      }
      tiles.push_back(classes.getDictionary(&s.context));
    }
    return s.b.getArrayAttr(tiles);
  }
  Linker(Planner &p, std::vector<Tensor> out, fs::path dir,bool tightFit,
         const fs::path &planOnly,mlir::ModuleOp suppliedPlan)
      : PhysicalContext(p,std::move(dir)) {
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
      orderResidentProducts(p,finals);
      orderSplitRowPrefix(p,finals);
      orderTerminalPageSums(p,finals);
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
    if(p.quarterFifoPanels!=llvm::any_of(p.nodes,[](const auto &n){
        return n.fifoPanelRows>0 && n.outputs.size()==5;}))
      throw std::runtime_error("saved FIFO panel partition does not match the graph");
    if(p.useFifoPanels!=llvm::any_of(p.nodes,[](const auto &n){return n.fifoPanelRows>0;}))
      throw std::runtime_error("saved FIFO panel selection does not match the graph");
    for (const auto &n:p.nodes) if(n.fifoPanelRows>0)
      for (const auto &out:n.outputs)
        physicalRowQuantum=std::gcd(physicalRowQuantum,I(out.shape[0]));
    restoreTileOrder(p,finals,suppliedPlan);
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
  mlir::DictionaryAttr
  allocate(Key key, const Tensor &t, std::string hemisphere = "west",
           I packed = -1, mlir::DictionaryAttr prototype = {},
           const std::vector<mlir::DictionaryAttr> &forbiddenQueues = {},
           const std::vector<mlir::DictionaryAttr> &exportSources = {},
           llvm::ArrayRef<I> concurrentReadSlices = {},
           bool sharePrePvQueues = false, bool preferInwardTap = false,
           bool tryPeerReceive = false) {
    if (prototype)
      hemisphere = text(prototype, "hemisphere");
    if (packed < 0)
      packed = t.shape.back() % s.target.memory().bytes_per_word == 0;
    I rows = prototype ? field(prototype, "instruction_count")
                       : packed ? (t.size() / t.shape.back()) * ((t.shape.back() + s.target.memory().bytes_per_word - 1)
                                                  / s.target.memory().bytes_per_word) : t.size(),
      planes = prototype          ? I(slices(prototype).size())
               : t.dtype == "f32" ? 4
                                  : 2,
      depth = s.target.memory().sram_depth_rows;
    // Value-x16 may repeat the same physical slice group for different head
    // blocks. Those blocks occupy different rows, already covered by rows;
    // repeated routing entries are not additional physical byte planes.
    V valueSliceMap;
    if(prototype && text(prototype,"kind")=="fp16_value_x16") {
      V unique;
      for(I slice:slices(prototype)) {
        auto it=std::find(unique.begin(),unique.end(),slice);
        if(it==unique.end()) {valueSliceMap.push_back(unique.size());unique.push_back(slice);}
        else valueSliceMap.push_back(it-unique.begin());
      }
      planes=unique.size();
    }
    // Final view materialization starts after all native kernels. Earlier
    // kernel scratch reservations must not prevent reusing their SRAM here.
    // Nonzero external state is uploaded before the first node, even when
    // its recurrence consumer appears much later. Earlier native scratch
    // must not overwrite that ingress image while projections/norms run.
    const bool initialState = key.first == -4
        && planner.nodes[key.second].recurrent
        && planner.nodes[key.second].inputs.size()>5
        && planner.nodes[key.second].inputs[5].external()
        && llvm::any_of(planner.nodes[key.second].inputs[5].data,
                        [](uint8_t byte) { return byte != 0; });
    I born = key.first >= 0 ? key.first
                   : key.first == -4 ? (initialState ? 0 : key.second)
                   : key.first == -3 ? I(planner.nodes.size()) : 0;
    const bool captureStorage=key.second==-630 && captureBirth.count(key.first);
    if(captureStorage)born=captureBirth.at(key.first);
    I dead = last.count(key) ? last.at(key) : planner.nodes.size();
    // A directly consumed producer is read concurrently with that consumer's
    // weight domain. Disjoint SRAM rows do not permit two MEM reads on one ICU.
    // Prove this at producer placement, before the consumer adopts its home.
    struct ConsumerQueue { mlir::DictionaryAttr home; fc::analysis::MemoryAccessInterval access; };
    std::vector<ConsumerQueue> consumerConcurrentQueues;
    std::vector<fc::analysis::MemoryAccessInterval> accesses;
    bool knownAccesses=key.first>=0 && key.first<I(planner.nodes.size())
        && bool(planner.nodes[key.first].module);
    if(key.first>=0)accesses.push_back(accessStage(key.first));
    const auto users=consumersByValue.find(key);
    if (key.first>=0 && users!=consumersByValue.end())
      for (I user:users->second) {
        if (user<=key.first) continue;
        if (user>dead) break;
        auto& consumer=planner.nodes[user];
        // Virtual views/joins can forward a storage alias to later users.
        // Until those alias accesses are traced transitively, keep the old
        // whole-residency reservation rather than treating the view as a drain.
        knownAccesses &= bool(consumer.module);
        const auto access=accessStage(user);
        accesses.push_back(access);
        if (consumer.function)
          for (I i=0;i<I(consumer.inputs.size());++i) {
            const auto reader=stateFeedbackReads.find({user,i});
            if (reader==stateFeedbackReads.end() || reader->second.source!=key) continue;
            if (consumer.function->hasAttr("ftlpu.vector_register_temporaries"))
              for (auto scratch:consumer.workspaces) consumerConcurrentQueues.push_back({scratch,access});
            if (!tightFitMemory) continue;
            for (const auto &slot:consumer.inputSlots[i]) {
              auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
              if (!alu || alu.getUseImmediate() || alu.getLhs()==alu.getRhs()) continue;
              const bool lhs=slot.attr=="ftlpu.vector_lhs_placement";
              if (llvm::isa<mlir::BlockArgument>(lhs?alu.getRhs():alu.getLhs())) continue;
              if (auto scratch=alu->getAttrOfType<mlir::DictionaryAttr>(
                      lhs?"ftlpu.vector_rhs_placement":"ftlpu.vector_lhs_placement"))
                consumerConcurrentQueues.push_back({slot.reflect(scratch),access});
            }
          }
        auto query=flashQueryReaders.find(key);
        if (query!=flashQueryReaders.end() && query->second.count(user)) {
          for (auto workspace:consumer.workspaces)
            consumerConcurrentQueues.push_back({workspace,access});
          for (size_t port=1;port<consumer.in.size();++port)
            consumerConcurrentQueues.push_back({consumer.in[port],access});
        }
        for (auto input:consumer.in)
          if (text(input,"kind")=="w8a16_mxm_weight_striped")
            consumerConcurrentQueues.push_back({input,access});
        // Conv streams its causal input while writing the partial MAC image.
        // Both members of a paired Conv group contribute their reflected
        // private queues; row-disjoint direct ingress is still a conflict.
        if (consumer.function && !consumer.function.getOps<fc::tensor::DepthwiseConv1DTaskOp>().empty())
          for(auto workspace:consumer.workspaces)
            consumerConcurrentQueues.push_back({workspace,access});
        if(consumer.localNormalizationRows)
          for(auto workspace:consumer.workspaces)
            consumerConcurrentQueues.push_back({workspace,access});
      }
    if(key.first>=0 && dead==I(planner.nodes.size()))accesses.push_back({dead,dead+1});
    if(!knownAccesses)accesses.clear();
    // A concurrent projection and its consumer groups can touch native
    // scratch throughout the same physical interval. Enclose that interval
    // when testing fixed (non-allocator) workspace row reservations.
    if(born>=0 && born<I(planner.nodes.size()) && planner.nodes[born].projectionConvGroup>=0)
      born=planner.nodes[born].projectionConvGroup;
    if(dead>=0 && dead<I(planner.nodes.size()) && planner.nodes[dead].projectionConvGroup>=0) {
      const I group=planner.nodes[dead].projectionConvGroup;
      while(dead+1<I(planner.nodes.size()) && planner.nodes[dead+1].projectionConvGroup==group)++dead;
    }
    for(auto access:accesses) {
      born=std::min(born,access.begin);
      dead=std::max(dead,access.end-1);
    }
    V pairs;
    // Keep immutable constants in activation storage where possible. Filling
    // the small free tails of all weight slice groups fragments the 16-slice
    // layouts required by the following RMSNorm/projection consumers.
    if (key.first == -2)
      for (I first=0; first+planes<=s.target.memory().w8a16_weight_slice_base; first+=2)
        pairs.push_back(first);
    if (prototype)
      pairs.push_back(slices(prototype).front());
    for (I first = fc::target::NativeProjectionTiming::graphResultBase;
         first <= s.target.memory().slices_per_hemisphere - planes; first += 2)
      pairs.push_back(first);
    for (I first = 8; first <= fc::target::NativeProjectionTiming::graphResultBase - planes; first += 2)
      pairs.push_back(first);
    if (hemisphere == "west" || prototype)
      for (I first = 0; first <= 8 - planes; first += 2)
        pairs.push_back(first);
    if (weightPingPong)
      for (I first=0;first+planes<=s.target.memory().slices_per_hemisphere;first+=2)
        pairs.push_back(first);
    if (weightPingPong && planes<=4)
      std::stable_sort(pairs.begin(),pairs.end(),[&](I a,I b) {
        const auto touches=[&](I first) { return llvm::any_of(range(planes,first),
            [&](I slice){return weightSlotSlices.count(slice)!=0;}); };
        return touches(a)<touches(b);
      });
    // Place one-sided sources outside the mirrored consumers when possible.
    // They can then tap the inward stream before it crosses the centre.
    // This only ranks candidates, preserving all SRAM and queue exclusions.
    if (preferInwardTap)
      std::stable_sort(pairs.begin(),pairs.end(),[&](I x,I y){return x/s.group>y/s.group;});
    // A mirrored operand can take one inward read and two writes when
    // each destination byte is strictly nearer the centre than its source.
    // Rank legal homes only; the allocator still checks queues and liveness.
    if (key.second==0 && !prototype && hemisphere=="both" && planes==2 &&
        preferMirroredTap(key.first)) {
      const auto first=planner.nodes[key.first].inputs[0].refs.front();
      auto home=cache.find({first.node,first.output});
      if(home!=cache.end() && text(home->second,"kind")=="fp16_hemisphere_pair_planar") {
        const auto ss=slices(home->second);
        if(ss.size()==2)std::stable_partition(pairs.begin(),pairs.end(),[&](I dst){
          return dst/s.group<ss[0]/s.group && (dst+1)/s.group<ss[1]/s.group &&
              !weightSlotSlices.count(dst) && !weightSlotSlices.count(dst+1);
        });
      }
    }
    // Retained values and planar C2C inputs normally use bank 1. A full-bank
    // initial state must also be allowed to use bank 0 when it is free for
    // the entire input lifetime. C2C and native input bindings carry the bank;
    // no upload or consumer assumes bank 1. Keep bank 1 as the first choice
    // and apply exactly the same workspace/queue checks to the fallback.
    const bool txExport=key.first==-3 && !exportSources.empty();
    const bool bankFallback = (key.first >= 0 || txExport ||
        (key.first == -2 && s.planarTransport())) &&
        !(prototype && field(prototype,"bank_tile_rows"));
    std::vector<std::pair<I,I>> homes;
    for(I bank:{I(1),I(0)})if(bank==1 || bankFallback)
      for(I first:pairs)homes.emplace_back(bank,first);
    // In a shared window, a whole KV ring is live at ingress. Exhaust
    // both banks on the outer groups before occupying an inward tap port.
    if(preferInwardTap && !pairedWindows.empty() && bankFallback)
      std::stable_sort(homes.begin(),homes.end(),[&](Key a,Key b) {
        return a.second/s.group>b.second/s.group;
      });
    // Preserve space in the preferred output bank for all stripes. FP32
    // temporaries are private to the multiply/cast pair and can use either.
    if(scaleTemporaries.count(key)) {
      // Short round trips to VXM also leave the far-side MXM drain free.
      std::stable_sort(homes.begin(),homes.end(),[](Key a,Key b){return a.second<b.second;});
      std::stable_partition(homes.begin(),homes.end(),[](Key h){return h.first==0;});
    }
    if(key.first>=0 && key.second>=0 && key.first<I(planner.nodes.size())) {
      const auto &locals=planner.nodes[key.first].fifoOutputLocalMxm;
      if(key.second<I(locals.size()))
        std::stable_partition(homes.begin(),homes.end(),[&](const auto &home) {
          return (home.second/planes)%s.target.throughput().mxms_per_hemisphere==locals[key.second];
        });
    }
    if (auto peers=prefetchPeers.find(key); peers!=prefetchPeers.end()) {
      std::set<Key> busy;
      for (const auto &peer:peers->second) {
        auto source=cache.find(peer);
        if (source==cache.end()) continue;
        const auto home=source->second;
        for (I slice:slices(home)) busy.emplace(field(home,"bank"),slice);
      }
      // A different bank still shares the MEM slice port. Keep successive
      // assemblies and drains near their peers but on separate ports.
      if(matrixAlternates.count(key)) {
        const auto rank=[&](Key h) {
          I distance=s.target.memory().slices_per_hemisphere;
          for(auto peer:busy) {
            const I slice=peer.second;
            if(slice>=h.second && slice<h.second+planes)return std::make_pair(true,I(0));
            distance=std::min<I>(distance,std::abs(h.second-slice));
          }
          return std::make_pair(false,distance);
        };
        std::stable_sort(homes.begin(),homes.end(),[&](Key a,Key b){return rank(a)<rank(b);});
      }
      std::stable_partition(homes.begin(),homes.end(),[&](const Key &candidate) {
        for (I p=0; p<planes; ++p)
          if (busy.count({candidate.first,candidate.second+p}) ||
              (scaleOverlapHomes.count(key) && busy.count({1-candidate.first,candidate.second+p}))) return false;
        return true;
      });
    }
    if(scoreStripe.count(key) || windowAuxiliary.count(key.first) || (windowOwner.count(key.first) &&
         key.first!=pairedWindows.at(windowOwner.at(key.first)).transpose)) {
      // A FIFO can read the keys again as values while the scores are
      // normalized. Preserve those slice ports on both banks. Spill away
      // from the read band, leaving adjacent pairs for FIFO writeback.
      const bool score=scoreStripe.count(key)!=0;
      const I owner=score?tileReaders.at(key).front().first:
          windowOwner.count(key.first)?windowOwner.at(key.first):windowAuxiliary.at(key.first);
      std::set<I> reads,operands;
      for(auto src:pairedWindows.at(owner).scores)
        for(auto ref:planner.nodes[src.first].inputs.front().refs.producers())
          if(auto it=cache.find(ref);it!=cache.end())
            for(I id:slices(it->second))reads.insert(id);
      for(auto port:forbiddenQueues)
        for(I id:slices(port))operands.insert(id);
      // Contiguous KQ stripes reuse K. Their first two results may
      // arrive while the preceding context multiply still has live
      // scratch and RNE writes. Prefer free ports without pinning rows.
      const auto &window=pairedWindows.at(owner);
      I anchor=-1;
      std::set<I> draining;
      if(spreadQueries && score && !reads.empty()) {
        const I count=window.scores.size(),first=window.scores.front().first;
        const bool reused=first+count==owner;
        const bool early=window.scores.back().first+1<owner;
        if(reused || early)anchor=*reads.begin()-(count+I(early))*planes;
        if(reused && key.first<first+2) {
          if(auto prev=packedChains.find(first-1);prev!=packedChains.end()) {
            const auto collect=[&](I slot) {
              if(auto it=cache.find({prev->first,slot});it!=cache.end())
                for(I id:slices(it->second))draining.insert(id);
            };
            collect(0);
            for(I c=0;c<prev->second.count;++c) {
              collect(-17-c);
              if(c)collect(-200-c);
            }
          }
        }
      }
      if(spreadQueries && !score && key.first==window.shifted) {
        const auto &query=planner.nodes[window.scores.front().first].inputs[1];
        for(Key source:query.refs.producers())
          if(auto it=cache.find(source);it!=cache.end())
            for(I id:slices(it->second))draining.insert(id);
      }
      const auto rank=[&](Key h) {
        bool clashes=false,shared=false;
        for(I j=0;j<planes;++j) {
          clashes|=reads.count(h.second+j)!=0 || draining.count(h.second+j)!=0;
          shared|=operands.count(h.second+j)!=0;
        }
        const I limit=s.target.memory().slices_per_hemisphere;
        const bool inner=reads.empty() || h.second+planes<=*reads.begin();
        const I scoreRank=anchor<0?limit-h.second:std::abs(h.second-anchor);
        const I order=inner?(score?scoreRank:h.second):2*limit-h.second;
        return std::make_tuple(clashes,shared,h.first!=1,order);
      };
      std::stable_sort(homes.begin(),homes.end(),[&](Key a,Key b){return rank(a)<rank(b);});
    }
    if(scaleStripePeers.count(key) && prototype)
      std::stable_partition(homes.begin(),homes.end(),[&](Key h){return h.first==field(prototype,"bank");});
    // Prefer different physical ports even when the logical live ranges
    // do not overlap. Reusing a just-retired Softmax row introduces a WAR
    // from the final probability cast to an otherwise independent V gather.
    if(key.first>=0 && key.first<I(planner.nodes.size()) && key.second==0 &&
       planner.nodes[key.first].mirroredJoin && !pairedWindows.empty()) {
      const auto window=pairedWindows.lower_bound(key.first);
      if(window!=pairedWindows.begin()) {
        const auto &w=std::prev(window)->second;
        if(w.cast<key.first && key.first<w.transpose) {
          std::set<I> active;
          for(I i:{w.scale,w.peak,w.shifted,w.cast})
            if(auto found=windowHomes.find(i);found!=windowHomes.end())
              for(auto h:found->second)for(I id:slices(h))active.insert(id);
          std::stable_partition(homes.begin(),homes.end(),[&](Key h) {
            for(I i=0;i<planes;++i)if(active.count(h.second+i))return false;
            return true;
          });
        }
      }
    }
    if (auto peers=widePortPeers.find(key); peers!=widePortPeers.end()) {
      std::set<I> busy;
      for (const auto &peer:peers->second)
        if (auto home=cache.find(peer); home!=cache.end())
          for (I slice:slices(home->second)) busy.insert(slice);
      std::stable_partition(homes.begin(),homes.end(),[&](const Key &candidate) {
        for (I p=0;p<planes;++p) if (busy.count(candidate.second+p)) return false;
        return true;
      });
    }
    if(scaleStripePeers.count(key) && prefetchPeers.count(key)) {
      std::set<I> busy;
      for(auto peer:prefetchPeers.at(key))
        if(auto h=cache.find(peer);h!=cache.end())
          for(I id:slices(h->second))busy.insert(id);
      std::stable_partition(homes.begin(),homes.end(),[&](Key h) {
        for(I j=0;j<planes;++j)if(busy.count(h.second+j))return false;
        return true;
      });
    }
    // Keep query ingress clear of the low-numbered Softmax queues.
    // Prefer the first pair past the mirrored K stripe band, in the
    // alternate bank. Capacity and simultaneous read checks still apply.
    if(key.first==-2 && prototype && text(prototype,"kind")=="token_partition_east_first_planar" &&
       !pairedWindows.empty() && planes==2) {
      const I preferred=s.target.throughput().mxm_rows+planes*I(pairedWindows.begin()->second.scores.size());
      const auto rank=[&](Key h){return std::make_tuple(spreadQueries && h.second<preferred,h.first,std::abs(h.second-preferred));};
      std::stable_sort(homes.begin(),homes.end(),[&](Key a,Key b){return rank(a)<rank(b);});
    }
    // The reciprocal can be expanded while PV is still running. Avoid
    // competing for either a live PV operand or a result drain.
    if(auto it=scaleTapSources.find(key);it!=scaleTapSources.end()) {
      std::set<I> ports;
      for(Key peer:it->second)if(auto h=cache.find(peer);h!=cache.end())
        for(I id:slices(h->second))ports.insert(id);
      std::stable_partition(homes.begin(),homes.end(),[&](Key h){
        for(I i=0;i<planes;++i)if(ports.count(h.second+i))return false;
        return true;
      });
    }
    // An adjacent inward tap and the preceding peer drain can share
    // an epoch only on disjoint slices. Prefer such a result placement
    // while keeping all original candidates for allocation and replay.
    if(weightPingPong && key.first>=0 && key.second==0 &&
       key.first+1<I(planner.nodes.size()) && t.dtype=="bf16" && planes==2 &&
       hemisphere=="both" && t.shape.size()==2 && 2*t.shape[0]==s.target.memory().bytes_per_word &&
       t.shape[1]==2*s.target.memory().bytes_per_word) {
      const auto &writer=planner.nodes[key.first];
      const auto &next=planner.nodes[key.first+1];
      auto enabled=planner.policies.getAs<mlir::BoolAttr>("ftlpu.passive_sr_multicast");
      if((!enabled || enabled.getValue()) && writer.replicateColumns &&
         writer.pairedColumnReader>=0 && writer.parallel<0 && !writer.deviceTaskDrain &&
         writer.outputs.size()==1 && !writer.projectionPageSum &&
         next.pairedColumnReader>=0 && next.inputs.size()==2 && next.in.size()==2 &&
         next.function && next.function->hasAttr("ftlpu.row_chain_planes") &&
         next.inputs[1].dtype=="bf16" && next.inputs[1].shape==t.shape &&
         !next.inputs[1].external() && next.in[1] &&
         text(next.in[1],"kind")=="fp16_pair_planar" && text(next.in[1],"hemisphere")=="both") {
        const auto sources=next.inputs[1].refs.producers();
        if(sources.size()==1) {
          const auto h=cache.find(*sources.begin());
          if(h!=cache.end() && text(h->second,"kind")=="fp16_hemisphere_pair_planar") {
            const auto from=slices(h->second), to=slices(next.in[1]);
            if(from.size()==2 && to.size()==2 && from[0]/s.group>to[0]/s.group &&
               from[1]/s.group>to[1]/s.group)
              std::stable_partition(homes.begin(),homes.end(),[&](Key slot) {
                for(I id:{slot.second,slot.second+1})
                  if(llvm::is_contained(from,id) || llvm::is_contained(to,id))return false;
                return true;
              });
          }
        }
      }
    }
    // A paired row-chain RHS can tap both sides from one inward read.
    // Try both banks before settling for a relay. Keep the original order
    // within each class and leave all queue and lifetime checks in place.
    if (key.first>=0 && key.second>=0 && prototype &&
        t.dtype=="bf16" && planes==2 && hemisphere=="both" &&
        text(prototype,"kind")=="fp16_hemisphere_pair_planar") {
      const auto policy=planner.policies.getAs<mlir::BoolAttr>("ftlpu.passive_sr_multicast");
      const auto users=tileReaders.find(key);
      if ((!policy || policy.getValue()) && users!=tileReaders.end()) {
        I groups[2]={-1,-1};
        for (Key port:users->second) {
          const auto &reader=planner.nodes[port.first];
          if (port.second!=1 || reader.pairedColumnReader<0 || !reader.function ||
              !reader.function->hasAttr("ftlpu.row_chain_planes") ||
              reader.inputs.size()!=2 || reader.in.size()!=2) continue;
          const auto &rhs=reader.inputs[1];
          const auto dst=reader.in[1];
          if (rhs.dtype!="bf16" || rhs.shape.size()!=2 ||
              rhs.shape[1]!=2*s.target.memory().bytes_per_word || !dst ||
              text(dst,"kind")!="fp16_pair_planar" || text(dst,"hemisphere")!="both" ||
              dst.get("native_read_home") || dst.get("planar_read") ||
              dst.get("storage_offset") || dst.get("storage_shape")) continue;
          const auto ids=slices(dst);
          if (ids.size()==2)
            for (I p=0;p<2;++p) groups[p]=std::max(groups[p],ids[p]/s.group);
        }
        if (groups[0]>=0 && groups[1]>=0)
          std::stable_partition(homes.begin(),homes.end(),[&](Key h) {
            return h.second/s.group>groups[0] && (h.second+1)/s.group>groups[1] &&
                   !weightSlotSlices.count(h.second) && !weightSlotSlices.count(h.second+1);
          });
      }
    }
    // Transpose panels live across two successive captures. Prefer
    // secondary storage away from the long-lived projection results.
    // Even across banks, the previous tail and the two incoming panels
    // need separate slice ports to overlap. Preserve every legal fallback.
    if (bankFallback && planes==2 && packed && !prototype && !txExport &&
        hemisphere=="east" && key.first>=0 && key.first<I(planner.nodes.size()) &&
        key.second>=0 && planner.nodes[key.first].fifoPanelRows>0) {
      std::stable_partition(homes.begin(),homes.end(),[&](Key h) {
        if (h.first!=0 || weightSlotSlices.count(h.second) ||
            weightSlotSlices.count(h.second+1)) return false;
        for (const auto port:forbiddenQueues) if (port)
          for (I id:slices(port))
            if (id==h.second || id==h.second+1) return false;
        return true;
      });
    }
    if (!concurrentReadSlices.empty())
      std::stable_partition(homes.begin(),homes.end(),[&](const Key &candidate) {
        return llvm::none_of(concurrentReadSlices,[&](I slice) {
          return candidate.second<=slice && slice<candidate.second+planes;
        });
      });
    if(txExport) {
      const I group=s.target.streams().mem_slices_per_register_group;
      const I tx=s.target.streams().mem_boundary_register_columns-1;
      // TX taps the last MEM boundary; each plane starts at its group's
      // forward output boundary. Minimize the longest route, then their sum.
      const auto cost=[&](I first) {
        I worst=0,total=0;
        for(I plane=0;plane<planes;++plane) {
          const I hops=tx-((first+plane)/group+1);
          worst=std::max(worst,hops);total+=hops;
        }
        return std::make_pair(worst,total);
      };
      std::stable_sort(homes.begin(),homes.end(),[&](auto a,auto b) {
        return cost(a.second)<cost(b.second);
      });
    }
    // Keep long-lived local BF16 fragments out of the primary bank used
    // for short vector temporaries and active projection windows. Only
    // reorder legal candidates for a single proven local reader.
    if(bankFallback && planes==2 && packed && !prototype && !txExport &&
       hemisphere=="both" && key.first>=0 &&
       (key.second==-501 || key.second==-503 || key.second==-505) &&
       users!=consumersByValue.end() && users->second.size()==1) {
      const I user=users->second.front();
      auto local=localColumnInputs.find({user,0});
      if(user>key.first+1 && local!=localColumnInputs.end() &&
         local->second==Key{key.first,0}) {
        const auto &dst=planner.nodes.at(user);
        const auto rhs=dst.in.size()==2?dst.in[1]:mlir::DictionaryAttr{};
        std::stable_partition(homes.begin(),homes.end(),[&](Key h) {
          if(h.first!=0 || weightSlotSlices.count(h.second) ||
             weightSlotSlices.count(h.second+1))return false;
          if(rhs && field(rhs,"bank")==h.first)
            for(I sl:slices(rhs))
              if(sl==h.second || sl==h.second+1)return false;
          return true;
        });
      }
    }
    // Prefer a pair of output queues that do not obstruct the earlier
    // projection's writeback. This only ranks candidates. The physical
    // window still requires both halves, the two consumers and their full
    // stream and memory reservations to be checked after allocation.
    if(weightPingPong && key.first>=4 &&
       key.first+2<I(planner.nodes.size()) && !txExport && planes==4 &&
       hemisphere=="both" && planner.nodes[key.first+2].preferPairedSeedWindow &&
       ((key.second==0 && rows==s.target.memory().bytes_per_word) ||
        (key.second==-501 && packed && !prototype && rows>0 &&
         rows*8==s.target.memory().bytes_per_word))) {
      const auto &anchor=planner.nodes[key.first-4];
      if(anchor.out.size()==1 && anchor.out[0]) {
        const auto drain=slices(anchor.out[0]);
        std::stable_partition(homes.begin(),homes.end(),[&](Key h) {
          for(I p=h.second;p<h.second+planes;++p)
            if(weightSlotSlices.count(p) || dynamicPageSlices.count(p) ||
               llvm::is_contained(drain,p))return false;
          return true;
        });
      }
    }
    // A full result can occupy the same ports as the pending high half
    // even if their rows do not overlap. Prefer a different bank or slice
    // group for the seed and the following refinement. Leave the original
    // choices available if the alternatives cannot hold this result.
    if(key.first>0 && key.second==0 && !txExport &&
       planes==4 && rows==s.target.memory().bytes_per_word && hemisphere=="both") {
      for(I inv:{key.first,key.first+1}) {
        if(inv<2 || inv>=I(planner.nodes.size()) ||
           !planner.nodes[inv].preferSplitSeedAssembly)continue;
        auto half=cache.find(Key{inv-2,-501});
        if(half==cache.end() || 4*field(half->second,"instruction_count")!=rows ||
           text(half->second,"kind")!="fp32_quad_planar" ||
           text(half->second,"hemisphere")!="both")continue;
        if(inv==key.first) {
          auto stage=cache.find(Key{inv-1,-500});
          if(stage==cache.end() || stage->second!=half->second)continue;
        }
        const auto ids=slices(half->second);
        const I bank=field(half->second,"bank");
        std::stable_partition(homes.begin(),homes.end(),[&](Key choice) {
          return choice.first!=bank || llvm::none_of(ids,[&](I slice) {
            return choice.second<=slice && slice<choice.second+planes;
          });
        });
      }
    }
    // Prefer the queue already holding the high half. This only permutes
    // existing choices. All simultaneous ports and lifetimes still apply,
    // and bindSplitPeerRhs checks the final row address before forwarding.
    if(planes==4 && packed && !prototype && !txExport && hemisphere=="both" &&
       rows>0 && rows*4==s.target.memory().bytes_per_word && key.first>=1 &&
       (key.second==-500 || key.second==-501)) {
      const I inverse=key.first+(key.second==-500);
      if(inverse>=2 && inverse<I(planner.nodes.size()) &&
         planner.nodes[inverse].preferSplitSeedAssembly) {
        auto prev=cache.find(Key{inverse-2,-501});
        auto staged=cache.find(Key{inverse-1,-500});
        if(prev!=cache.end() && field(prev->second,"instruction_count")==rows &&
           (inverse!=key.first || (staged!=cache.end() && staged->second==prev->second))) {
          auto ids=slices(prev->second);
          if(ids.size()==4 && ids==range(4,ids.front())) {
            const Key wanted{field(prev->second,"bank"),ids.front()};
            std::stable_partition(homes.begin(),homes.end(),
                [&](const Key &choice){return choice==wanted;});
          }
        }
      }
    }
    // Operator adapters declare residency, concurrent accesses and admissible
    // routes. The same planner used by Tensor lowering chooses every home.
    fc::analysis::MemoryResourcePlanner resources(fc::analysis::memoryResourceLimits(s.target));
    const auto protect=[&](mlir::DictionaryAttr p,llvm::StringRef name,I begin,I end,bool queue=false) {
      if(!fc::analysis::addMemoryPlacementConstraint(resources,s.target,p,name,begin,end,queue)) {
        llvm::errs()<<"invalid "<<name<<" ["<<begin<<","<<end<<"): "<<p<<"\n";
        throw GraphSramAllocationFailure("invalid resource constraint: "+name.str());
      }
    };
    // Three upper quarters of a mirrored BF16 input may sample an
    // existing transfer before its final write. Leave the normal set of
    // candidates intact when these inward queues are unavailable.
    if(weightPingPong && key.first>0 &&
       key.first<I(planner.nodes.size()) && !prototype && packed && planes==2 &&
       hemisphere=="both" && (key.second==-501 || key.second==-504 || key.second==-507) &&
       rows*8==s.target.memory().bytes_per_word && s.group>0 &&
       s.target.streams().streams_per_direction==32) {
      auto &n=planner.nodes[key.first];
      if(n.function && n.function->hasAttr("ftlpu.retained_row_lhs") &&
         n.inputs.size()==2 && n.in.size()==2 && n.in[1] &&
         n.inputs[1].dtype=="bf16" && n.inputs[0].dtype=="bf16" &&
         n.pairedColumnReader>=0 && n.parallel<0 && n.activationWindow<0 &&
         planner.nodes[key.first-1].replicateColumns &&
         text(n.in[1],"kind")=="fp16_pair_planar" && slices(n.in[1]).size()==2) {
        const auto ids=slices(n.in[1]);
        std::set<I> avoid=weightSlotSlices;
        for(auto q:forbiddenQueues)if(q)for(I id:slices(q))avoid.insert(id);
        for(auto q:planner.nodes[key.first-1].out)if(q)for(I id:slices(q))avoid.insert(id);
        const auto rank=[&](Key h) {
          for(I b=0;b<2;++b)
            if((h.second+b)/s.group>=ids[b]/s.group || avoid.count(h.second+b))return 2;
          return h.first==0?0:1;
        };
        std::stable_sort(homes.begin(),homes.end(),[&](Key a,Key b){return rank(a)<rank(b);});
      }
    }
    if(captureStorage) {
      for(auto [until,home]:retiredCaptureHomes)
        if(until>=born)protect(home,"capture.overlap",born,until+1);
      // Rank the less congested bank first, with a preference for
      // inward queues that are not in use by this chain's row ports.
      std::map<I,I> pressure;
      for(const auto &[k,p]:cache)
        if(p && k.first>=born && k.first<key.first)
          for(I id:slices(p))++pressure[id];
      for(auto [bank,id]:homes)pressure.try_emplace(id,0);
      std::stable_sort(homes.begin(),homes.end(),[&](Key a,Key b){
        return std::make_tuple(a.first,pressure.at(a.second),a.second)<
               std::make_tuple(b.first,pressure.at(b.second),b.second);
      });
    }
    for(const auto& entry:live)protect(entry.second,"graph.live",born,dead+1);
    // Operator-private queues are concurrent at production, not for the
    // entire residency of the retained result. Unknown/external requests
    // retain their conservative interval.
    const auto producerAccess=knownAccesses?accessStage(key.first)
        :fc::analysis::MemoryAccessInterval{born,dead+1};
    if (auto peers=directReadQueuePeers.find(key); peers!=directReadQueuePeers.end())
      for (Key peer:peers->second)
        if (auto home=cache.find(peer); home!=cache.end())
          protect(home->second,"planned.independent_reader",producerAccess.begin,producerAccess.end,true);
    for(auto p:forbiddenQueues) {
      if (!sharePrePvQueues || !p.get("last_use_before_pv")) {
        protect(p,"operator.concurrent",producerAccess.begin,producerAccess.end,true);
        continue;
      }
      // All inputs are staged before execution. Earlier phases can share a
      // queue with V, but their stored words must survive the V ingress.
      if (auto segments=p.getAs<mlir::ArrayAttr>("segments")) {
        for (auto segment:segments) {
          mlir::NamedAttrList physical(p);
          for (auto attr:llvm::cast<mlir::DictionaryAttr>(segment))
            physical.set(attr.getName(),attr.getValue());
          protect(physical.getDictionary(&s.context),"attention.pre_pv",born,dead+1);
        }
      } else protect(p,"attention.pre_pv",born,dead+1);
    }
    for(auto q:consumerConcurrentQueues)protect(q.home,"consumer.concurrent",q.access.begin,q.access.end,true);
    for(const auto& busy:exclusiveReadQueues)
      if(key!=busy.owner)protect(busy.p,"exclusive.read",busy.begin,busy.end+1,true);
    const auto addRegion=[&](std::string name,I slice,I bank,unsigned side,I row,I count,I begin,I end) {
      if(!resources.addConstraint({name,{slice},{bank},side,row,count,begin,end,true,false}))
        throw GraphSramAllocationFailure("invalid native resource reservation: "+name+
            " slice="+std::to_string(slice)+" bank="+std::to_string(bank)+
            " side="+std::to_string(side)+" rows="+std::to_string(row)+"+"+std::to_string(count)+
            " live="+std::to_string(begin)+".."+std::to_string(end)+
            (begin>=0 && begin<I(planner.nodes.size())?" node="+planner.nodes[begin].name:""));
    };
    for(const auto& [location,ranges]:native)
      for(auto [begin,end]:ranges)addRegion("transport.workspace",location.second,1,
          fc::analysis::memoryHemisphereMask(location.first),begin,end-begin,0,I(planner.nodes.size())+1);
    // Each candidate resides at a fixed address for this whole allocation.
    // A scratch row used anywhere in that interval excludes the same address
    // once, even if many tiled kernels reuse it. Preserve distinct row ends,
    // which the placement policy uses as candidate starting addresses.
    const auto protectScratch=[&](const auto &byLocation,I bank) {
      for(const auto &[location,ranges]:byLocation) {
        auto it=std::lower_bound(ranges.begin(),ranges.end(),born,
            [](const TimedWorkspace &r,I node){ return r.node<node; });
        std::set<Key> seen;
        for(; it!=ranges.end() && it->node<=dead; ++it)
          if(seen.emplace(it->begin,it->end).second)
            addRegion("native.workspace",location.second,bank,
                fc::analysis::memoryHemisphereMask(location.first),it->begin,
                it->end-it->begin,born,dead+1);
      }
    };
    protectScratch(nativeBank0,0);
    protectScratch(nativeTimed,1);
    if(weightPingPong)for(I bank=0;bank<s.target.memory().banks_per_slice;++bank)
      for(I slice:weightSlotSlices)addRegion("weight.page",slice,bank,3,weightPolicy.base_row,
          weightPolicy.rows,0,I(planner.nodes.size())+1);
    fc::analysis::MemoryResourceRequest request;
    request.name="graph."+std::to_string(key.first)+":"+std::to_string(key.second);
    request.rows=rows;request.live_start=born;request.live_end=dead+1;
    request.reserve_queue=true;request.search_rows=true;
    request.queue_accesses=accesses;
    request.prefer_tight_fit=tightFitMemory;
    // Preserve deterministic ordering, including inherited layout preferences.
    for(const auto& entry:live)request.row_candidates.push_back(field(entry.second,"base_row")+
        field(entry.second,"instruction_count"));
    for (auto [allocationBank,first] : homes) {
      if (key.second<=-760 && key.second>=-762 && usedProjectionBands) {
        if(allocationBank!=0 || planes!=4 || first%s.group)continue;
        bool reserved=false;
        for(I b=0;b<planes;++b)
          reserved |= weightSlotSlices.count(first+b) || dynamicPageSlices.count(first+b);
        if(reserved)continue;
      }
      if (tryPeerReceive) {
        bool reserved=false;
        for (I p=0;p<planes;++p)
          reserved |= weightSlotSlices.count(first+p) || dynamicPageSlices.count(first+p) ||
                      llvm::is_contained(concurrentReadSlices,first+p);
        if (reserved) continue;
      }
      // A prototype is a preference, not permission to allocate past MEM.
      if (first < 0 || first + planes > s.target.memory().slices_per_hemisphere)
        continue;
      if(!exportSources.empty()) {
        // Final copies can use S48+ as transient linker scratch. It is not
        // in the native kernel lifetime map during validation export.
        if(txExport && !s.planarTransport() && first+planes>s.linkerScratchSlice())continue;
        bool direct=true;
        for(auto source:exportSources) {
          if(text(source,"hemisphere")!=hemisphere && text(source,"hemisphere")!="both")continue;
          const auto ss=slices(source);
          const I group=s.target.streams().mem_slices_per_register_group;
          for(I p=0;p<planes;++p) {
            if(ss[p]/group==(first+p)/group ||
                (field(source,"bank")==allocationBank && contains(ss,first+p)))direct=false;
          }
        }
        if(!direct)continue;
      }
      bool projection = first < 30 && first + planes > 28;
      I lower = hemisphere == "west" ? (first >= s.linkerScratchSlice() ? depth / 2
                                        : (first < 8 || projection ||
                                           (first <= 25 && first + planes > 24))
                                            ? 2048
                                            : 0)
                                     : (first >= 32  ? depth / 2
                                        : projection ? 2048
                                                     : 0);
      if(s.planarTransport())lower=0;
      V banks{allocationBank};
      if(prototype && field(prototype,"bank_tile_rows"))
        for(I bank=0;bank<s.target.memory().banks_per_slice;++bank)if(bank!=allocationBank)banks.push_back(bank);
      request.candidates.push_back({range(planes,first),banks,
          fc::analysis::memoryHemisphereMask(hemisphere),lower});
    }
    fc::analysis::MemoryResourceSearchStats stats;
    // Keep the ordinary scratch address. Probe the *same* bank, side, queues
    // and lifetime before extending it. Failure leaves the original allocation.
    std::optional<fc::analysis::MemoryResourcePlanner> seedProbe;
    if(key.second==-501 && key.first>=0 && key.first+2<I(planner.nodes.size()) &&
       planner.nodes[key.first+2].preferSplitSeedAssembly && packed && !prototype &&
       hemisphere=="both" && planes==4 && born==key.first && dead==born &&
       rows>0 && rows*8==s.target.memory().bytes_per_word)
      seedProbe.emplace(resources);
    auto result=selectOutputBinding(resources,request,key,prototype,stats);
    if(result && seedProbe && result->banks.size()==1 && result->slices.size()==4) {
      auto extended=*result;
      extended.rows=2*rows;
      if(seedProbe->reserve(extended))rows=extended.rows;
    }
    // PV issues each value byte stream on its bound MEM slice. Only the two
    // bytes of a BF16 lane must remain paired; all streams use one bank/row.
    if (!result && !valueSliceMap.empty() && planes%2==0)
      result=resources.allocateSlicePairs(request,planes/2);
    if(result) {
      const I allocationBank=result->banks.front(),row=result->base_row;
      auto p=s.placement(packed?(planes==4?"fp32_quad_planar":"fp16_pair_planar")
          :(planes==4?"fp32_scalar_broadcast_planar":"fp16_scalar_broadcast_planar"),
          result->slices,hemisphere,allocationBank,row,rows);
      if(prototype)p=s.change(p,J{{"kind",text(prototype,"kind")},{"instruction_count",rows}});
      if(!valueSliceMap.empty()) {
        V routed;
        for(I index:valueSliceMap)routed.push_back(result->slices[index]);
        p=s.change(p,J{{"slices",s.array(routed)}});
      }
      if(prototype && prototype.get("partition_row_sides")) {
        mlir::NamedAttrList mapped(p);
        for(auto name:{"partition_row_sides","partition_row_indices","partition_storage_rows"})
          mapped.set(name,prototype.get(name));
        p=mapped.getDictionary(&s.context);
      }
      if(prototype && prototype.get("dense_attention_role")) {
        mlir::NamedAttrList mapped(prototype);
        for(auto attr:p)mapped.set(attr.getName(),attr.getValue());
        p=mapped.getDictionary(&s.context);
      }
      if(prototype && field(prototype,"bank_tile_rows"))
        p=s.change(p,J{{"bank_tile_rows",field(prototype,"bank_tile_rows")}});
      llvm::json::Array queueAccesses;
      for(auto access:request.queue_accesses)
        queueAccesses.push_back(J{{"begin",access.begin},{"end_exclusive",access.end}});
      memoryResourceAllocations.push_back(J{{"name",request.name},{"side",hemisphere},
          {"slices",s.array(result->slices)},{"banks",s.array(result->banks)},
          {"base_row",row},{"rows",rows},{"live_start",born},{"live_end_exclusive",dead+1},
          {"candidates_checked",stats.candidates},{"storage_rejections",stats.storage_rejections},
          {"queue_rejections",stats.queue_rejections},
          {"queue_accesses",std::move(queueAccesses)},
          {"queue_interval_policy",accesses.empty()?"whole_residency":"complete_node_groups"},
          {"placement_policy",tightFitMemory?"tight_fit":"first_fit"}});
      cache[key]=p;live[key]=p;
      return p;
    }
    if (tryPeerReceive) return {};
    if (!sharePrePvQueues && key.first>=0 && key.second==-3 && !valueSliceMap.empty() &&
        prototype && text(prototype,"dense_attention_role")=="value" &&
        planner.nodes[key.first].projectionConvGroup<0 &&
        llvm::any_of(forbiddenQueues,[](auto p){return bool(p.get("last_use_before_pv"));}))
      return allocate(key,t,hemisphere,packed,prototype,forbiddenQueues,exportSources,concurrentReadSlices,true);
    llvm::errs()<<request.name<<": "<<resources.failureDescription()<<"\n";
    if(txExport)throw GraphSramAllocationFailure("no direct C2C output home");
    for (auto busy : forbiddenQueues)
      llvm::errs() << "unavailable output queue: " << busy << "\n";
    for (const auto &entry : live)
      llvm::errs() << "live graph value " << entry.first.first << ":"
                   << entry.first.second << " through " << last[entry.first]
                   << ": " << entry.second << "\n";
    const I bankRows=fc::analysis::memoryResourceLimits(s.target).rows;
    std::string detail="graph SRAM allocation failed for "+std::to_string(key.first)+":"+
        std::to_string(key.second)+" rows="+std::to_string(rows);
    if (key.first>=0 && key.first<I(planner.nodes.size())) detail+=" at "+planner.nodes[key.first].name;
    if (prototype) detail+=" layout="+text(prototype,"kind");
    detail+=" planes="+std::to_string(planes)+" candidates="+std::to_string(stats.candidates)+
        " storage_rejections="+std::to_string(stats.storage_rejections)+
        " queue_rejections="+std::to_string(stats.queue_rejections);
    if (!stats.blocking_region.empty()) detail+=" blocking_region="+stats.blocking_region;
    if(rows>bankRows) {
      // A single region is one bank of one slice. Oversized values are a
      // graph tiling problem, not a placement-search problem: report the
      // exact capacity so the producer can be tiled instead of guessing.
      detail+=" (exceeds one bank of "+std::to_string(bankRows)+
          " rows; "+std::to_string(planes)+" byte planes hold at most "+
          std::to_string(bankRows*planes)+" rows) for shape ";
      for(size_t d=0;d<t.shape.size();++d)
        detail+=(d?",":"")+std::to_string(t.shape[d]);
      detail+=": tile the producer";
    }
    throw GraphSramAllocationFailure(detail);
  }
  I externalLastUse(const Tensor &value, I fallback) const {
    // Imported constant/view identity describes the external SSA storage.
    // Determine its complete residency before the first C2C home is chosen,
    // including consumers reached through a virtual graph input/join.
    const auto aliases = [&](const Tensor &candidate) {
      if (!candidate.external() || candidate.dtype != value.dtype) return false;
      if (candidate.constant != value.constant)
        return !planner.isArgument(candidate) && !planner.isArgument(value)
            && candidate.shape == value.shape && candidate.data == value.data;
      return !candidate.sourceContiguous || !value.sourceContiguous ||
          (candidate.sourceOffset < value.sourceOffset + value.size() &&
           value.sourceOffset < candidate.sourceOffset + candidate.size());
    };
    I end = fallback;
    for (I ni = 0; ni < I(planner.nodes.size()); ++ni) {
      const auto &node = planner.nodes[ni];
      if (!llvm::any_of(node.inputs, aliases)) continue;
      end = std::max(end, ni);
      if (!node.module)
        for (I oi = 0; oi < I(node.outputs.size()); ++oi)
          if (auto use = last.find({ni, oi}); use != last.end())
            end = std::max(end, use->second);
    }
    if (llvm::any_of(finals, aliases)) end = planner.nodes.size();
    return end;
  }
  Static input(const Tensor &t, mlir::DictionaryAttr original,
               std::string name, bool directNativeIngress = false,
               I directLastUse = 0,
               const std::vector<mlir::DictionaryAttr> &forbiddenQueues = {},
               bool resolveOverlapNative = false, bool mirroredBinding = false,
               bool fixedSourceBinding = false, bool nativeBroadcast = false,
               llvm::ArrayRef<I> concurrentReadSlices = {}, bool preferInwardTap = false) {
    directLastUse = externalLastUse(t, directLastUse);
    if(std::getenv("FTLPU_GRAPH_PROGRESS"))llvm::errs()<<"graph: binding "<<name<<" bytes="<<t.data.size()<<"\n";
    // A later independent projection may already have an immutable C2C home
    // from QKV. Reuse it when its physical queues satisfy the joint plan;
    // isolating execution queues must not imply uploading the tensor twice.
    if(resolveOverlapNative)
      for(const auto& entry:statics) {
        const auto& parent=inputs[entry.second.index];
        const auto home=entry.second.p;
        const auto kind=text(home,"kind"),requested=text(original,"kind");
        const bool compatible=kind=="fp16_pair_planar" && slices(home).size()==2
            && !home.get("storage_shape")
            && field(home,"instruction_count")==field(original,"instruction_count")
            && ((requested=="fp16_pair_planar" && slices(original).size()==2)
                || requested=="fp16_mxm_activation_planar");
        const bool sameSource = planner.isArgument(t) || planner.isArgument(parent)
            ? parent.constant == t.constant && parent.sourceContiguous == t.sourceContiguous
                && parent.sourceOffset == t.sourceOffset && parent.sourceView == t.sourceView
            : parent.data == t.data;
        if(!compatible || parent.dtype!=t.dtype || parent.shape!=t.shape || !sameSource
            || text(home,"hemisphere")!=text(original,"hemisphere")
            || llvm::any_of(forbiddenQueues,[&](auto p){return overlap(home,p);}))continue;
        last[{-2,entry.second.index}]=std::max(last[{-2,entry.second.index}],directLastUse);
        return entry.second;
      }
    // Views of a retained activation use the original upload and carry
    // their logical offset into the on-chip layout conversion.
    if (t.external() && t.sourceContiguous && !fixedSourceBinding && !mirroredBinding && (!resolveOverlapNative || forbiddenQueues.empty()))
      for (const auto &entry : statics) {
        const auto &parent = inputs[entry.second.index];
        if (((planner.isArgument(parent) || planner.isArgument(t)) && parent.constant != t.constant)
            || !parent.sourceContiguous ||
            parent.dtype != t.dtype || parent.size() < t.size() ||
            (parent.shape == t.shape && parent.sourceOffset == t.sourceOffset) ||
            text(entry.second.p,"kind") != "fp16_mxm_distributed_16") continue;
        const I offset = t.sourceOffset-parent.sourceOffset;
        if (offset<0 || offset+t.size()>parent.size() ||
            !std::equal(t.data.begin(),t.data.end(),parent.data.begin()+offset*t.bytes())) continue;
        auto alias = entry.second;
        alias.p = s.change(alias.p,J{{"storage_shape",s.array(parent.shape)},
                                    {"storage_offset",offset}});
        return alias;
      }
    // Equal immutable values can share a reservation across hemispheres;
    // move() routes them to the consumer's final placement. A side change
    // during memory planning must not allocate a new initially uploaded
    // binding in storage already used by an earlier producer.
    // Two independently supplied arguments can contain identical fixture
    // bytes. Only the SSA source and proven view describe reusable storage.
    std::string identity;
    if (planner.isArgument(t)) {
      identity = "argument:" + std::to_string(t.constant) + ":" + std::to_string(t.sourceOffset) + ":";
      identity += t.sourceView;
    } else {
      identity = "literal:";
      identity.append(reinterpret_cast<const char *>(t.data.data()), t.data.size());
    }
    identity += t.dtype;
    for (I d : t.shape)
      identity += "," + std::to_string(d);
    if(!forbiddenQueues.empty()) identity += ":isolated:" + name;
    // A mirrored contraction home must not alias a same-valued single-side
    // upload: both physical fabrics will read their own matrix rows.
    if(mirroredBinding)identity += ":mirrored";
    // These are separate request argument subranges, even when an example
    // packet happens to contain identical bytes in two of them.
    if(fixedSourceBinding)identity += ":argument_range:" + name;
    // A reused external activation has one physical lifetime, even when its
    // consumers request different layouts. Keep a distributed on-chip home
    // and materialize each consumer layout from that shared binding.
    I activationLastUse = directLastUse;
    bool sharedActivation = false;
    mlir::DictionaryAttr activationPrototype;
    if (t.dtype == "bf16" && t.shape.size() == 2 && t.shape[0] > 1) {
      I consumers = 0;
      for (I ni=0; ni<I(planner.nodes.size()); ++ni)
        for (I ai=0; ai<I(planner.nodes[ni].inputs.size()); ++ai) {
          const auto &candidate = planner.nodes[ni].inputs[ai];
          if (candidate.external() && candidate.dtype == t.dtype &&
              (candidate.constant == t.constant || (!planner.isArgument(candidate) && !planner.isArgument(t))) &&
              candidate.sourceContiguous && t.sourceContiguous &&
              candidate.sourceOffset >= t.sourceOffset &&
              candidate.sourceOffset-t.sourceOffset+candidate.size() <= t.size() &&
              std::equal(candidate.data.begin(),candidate.data.end(),
                  t.data.begin()+(candidate.sourceOffset-t.sourceOffset)*t.bytes())) {
            ++consumers;
            activationLastUse = std::max(activationLastUse, ni);
            if (ai >= I(planner.nodes[ni].in.size())) continue;
            auto placement = planner.nodes[ni].in[ai];
            if (candidate.shape == t.shape &&
                text(placement,"kind") == "fp16_mxm_distributed_16")
              activationPrototype = placement;
          }
        }
      sharedActivation = consumers > 1 && bool(activationPrototype);
    }
    identity += sharedActivation ? "shared_activation" : text(original, "kind");
    // Equal weights in different paged kernels are distinct residency
    // intervals. A later head batch must reload its KV page after intervening
    // Q/O pages have reused that physical bank.
    if (original.get("page_last_consumer_node"))
      identity += ":projection_page:" + std::to_string(field(original,"page_consumer_node"));
    else if ((original.getAs<mlir::BoolAttr>("paged_weight") && original.getAs<mlir::BoolAttr>("paged_weight").getValue())
        || (t.byteWeight() && text(original,"kind")=="w8a16_mxm_weight_striped"))
      identity += ":" + name;
    if (!sharedActivation && !scalar(original)) {
      for (I x : slices(original))
        identity += "," + std::to_string(x);
    }
    if (auto it = statics.find(identity); it != statics.end()) {
      auto use = last.find({-2, it->second.index});
      if (use != last.end()) use->second = std::max(use->second, directLastUse);
      return it->second;
    }
    auto p = original;
    I index = inputs.size();
    if (sharedActivation) {
      last[{-2,index}] = activationLastUse;
      auto prototype = s.change(activationPrototype,J{{"hemisphere","east"},
          {"bank",1},{"base_row",0}});
      p = allocate({-2,index},t,"east",1,prototype);
    } else if (directNativeIngress) {
      // The first RMSNorm is the initial consumer of these external values.
      // C2C can pack its distributed activation and broadcast gamma directly
      // into the native placements; a generic two-plane staging binding would
      // immediately require a MEM -> VXM -> MEM layout conversion.
      last[{-2, index}] = directLastUse;
      if (text(p,"kind") == "fp16_pair_planar" || text(p,"kind") == "fp32_quad_planar") {
        // Direct ingress still owns SRAM until the external SSA value's last
        // consumer. Its first norm's preferred home may be reused by native
        // private tables much later, so apply the same lifetime allocator as
        // retained graph results and bind the selected home before emission.
        p = allocate({-2,index},t,text(p,"hemisphere"),1,p,forbiddenQueues,{},concurrentReadSlices);
      } else {
      if(weightPingPong && field(p,"base_row")<weightPolicy.base_row+weightPolicy.rows
          && weightPolicy.base_row<field(p,"base_row")+field(p,"instruction_count")
          && llvm::any_of(slices(p),[&](I slice){return weightSlotSlices.count(slice)!=0;}))
        throw std::runtime_error("direct native ingress overlaps reserved weight capacity: "+name);
      for (const auto &entry : live)
        if (overlap(p, entry.second))
          throw std::runtime_error("direct native input overlaps a live binding: " + name);
      live[{-2, index}] = p;
      }
    } else if (auto paged = p.getAs<mlir::BoolAttr>("paged_weight"); paged && paged.getValue()) {
      // Native composite operators already own their physical page layout.
      // Preserve it and let compiler page SYNCs and runtime C2C feed the data.
    } else if (t.byteWeight() && text(p, "kind") == "w8a16_mxm_weight_striped") {
      p = s.change(p, J{{"bank", weightPingPong ? field(p,"bank") : 0},
                        {"base_row", weightPingPong ? field(p,"base_row") : 0},
                        {"paged_weight", true},
                        {"page_count", 1},
                        {"page_rows", field(p, "instruction_count")},
                        {"page_granularity", t.shape[1] / (s.target.memory().hemispheres*s.target.throughput().mxm_rows)},
                        {"page_role_group_base", 0},
                        {"page_role_group_count", 1},
                        {"page_items_per_slice_group", t.shape[1] / (s.target.memory().hemispheres*s.target.throughput().mxm_rows)},
                        {"page_bank_count", s.target.memory().banks_per_slice},
                        {"page_storage_slices", s.array(slices(p))}});
    } else if (text(p,"kind") == "fp16_depthwise_kernel4") {
      // Keep the existing packed four-tap kernel, but assign its C2C upload
      // directly to eight queues outside the overlapping projection/page slot.
      last[{-2,index}]=directLastUse;
      p=allocate({-2,index},t,text(p,"hemisphere"),1,p,forbiddenQueues);
    } else if (text(p,"kind") == "fp16_vxm_gamma_broadcast") {
      last[{-2,index}] = directLastUse;
      if(nativeBroadcast) {
        // Planar RMSNorm reads one coefficient vector per cycle. Keep the
        // C2C broadcast in its final, lifetime-safe two-plane home.
        p=allocate({-2,index},t,"both",0,p,forbiddenQueues);
      } else {
      // Keep later normalization weights in more, shorter SRAM segments.
      // At use time copy the broadcast rows to the native two-segment home.
      auto prototype = s.change(p,J{{"slices",s.array(range(8))},
          {"hemisphere","west"},{"bank",1},{"base_row",0},
          {"instruction_count",(t.size()+3)/4}});
      p = allocate({-2,index},t,"west",0,prototype);
      }
    } else if (text(p,"kind") == "fp16_projection_bias_x4") {
      // All immutable biases are initialized up front, but retire after
      // their final attention batch. Later FFN temporaries may reuse them.
      I finalUse = directLastUse;
      for (I ni=0; ni<I(planner.nodes.size()); ++ni)
        for (const auto &candidate : planner.nodes[ni].inputs)
          if (candidate.external() && candidate.dtype == t.dtype
              && candidate.shape == t.shape && candidate.data == t.data
              && (candidate.constant == t.constant || (!planner.isArgument(candidate) && !planner.isArgument(t))))
            finalUse = std::max(finalUse,ni);
      last[{-2,index}] = finalUse;
      p = allocate({-2,index},t,text(p,"hemisphere"),1,p);
    } else if (p.get("dense_attention_role")) {
      // The dense kernels consume specialized native word layouts. External
      // arguments have an ordinary planar C2C home and are materialized by
      // the same compiler transport path as an on-chip producer.
      last[{-2,index}] = directLastUse;
      p = allocate({-2,index},t,"east",1,{},forbiddenQueues);
    } else if (scalar(p) || text(p, "kind") == "fp16_pair_planar" ||
               text(p, "kind") == "fp16_mxm_activation_planar" ||
               text(p, "kind") == "fp16_mxm_distributed_16" ||
               text(p, "kind") == "fp32_quad_planar" ||
               ((resolveOverlapNative || fixedSourceBinding) &&
                (text(p,"kind")=="token_partition_planar" ||
                 text(p,"kind")=="token_partition_east_first_planar"))) {
      last[{-2, index}] = directLastUse;
      try {
        p = allocate({-2, index}, t, text(p, "hemisphere"), !scalar(p),
                   forbiddenQueues.empty() && text(p,"kind")!="token_partition_east_first_planar" &&
                       text(p,"kind")!="token_partition_planar" && !(text(p,"kind")=="fp16_pair_planar" && slices(p).size()>2)
                       ?mlir::DictionaryAttr{}:p,forbiddenQueues,{}, {},false,preferInwardTap);
      } catch(const GraphSramAllocationFailure&) {
        // A mirrored immutable vector need not occupy both fabrics from
        // program start. Retain a single-side planar upload and let the
        // ordinary graph transport materialize both sides at its consumer.
        // This is a storage fallback, not a relaxation of consumer queues.
        if(!s.planarTransport() || text(original,"hemisphere")!="both" ||
           text(original,"kind")!="fp32_quad_planar" ||
           t.shape.size()!=2 || t.shape[0]!=1)throw;
        p=allocate({-2,index},t,"east",1,
            s.change(original,J{{"hemisphere","east"}}));
      }
    } else {
      I row = 512;
      for (auto h : {"east", "west"})
        if (text(p, "hemisphere") == h || text(p, "hemisphere") == "both")
          for (I slice : slices(p)) {
            auto key = std::make_pair(std::string(h), slice);
            row = std::max(row, staticEnd[key]);
            for (auto r : native[key])
              row = std::max(row, r.second);
            // Immutable native-format operands are uploaded before execution.
            // Keep them clear of every bank-1 workspace, including raw Q/K
            // staging used before their own projection consumes the bias.
            for (auto r : nativeTimed[key])
              row = std::max(row, r.end);
          }
      // Generic planar inputs were allocated through live[], not staticEnd.
      // Native-format constants uploaded later must also avoid those inputs.
      for (const auto &entry : live) {
        const auto occupied = entry.second;
        if (field(occupied, "bank") != 1) continue;
        const auto side = text(occupied, "hemisphere");
        if (side != "both" && text(p, "hemisphere") != "both"
            && side != text(p, "hemisphere")) continue;
        const auto occupiedSlices = slices(occupied);
        if (llvm::any_of(slices(p), [&](I slice) {
              return llvm::is_contained(occupiedSlices, slice);
            }))
          row = std::max(row, field(occupied, "base_row")
                             + field(occupied, "instruction_count"));
      }
      if (row + field(p, "instruction_count") >
          s.target.memory().sram_depth_rows)
        throw std::runtime_error("immutable binding exceeds SRAM: " + name);
      if (weightPingPong && row+field(p,"instruction_count")>weightPolicy.base_row
          && llvm::any_of(slices(p),[&](I slice){return weightSlotSlices.count(slice)!=0;}))
        throw std::runtime_error("immutable binding overlaps weight ping-pong slot: " + name);
      p = s.change(p, J{{"bank", 1}, {"base_row", row}});
      for (auto h : {"east", "west"})
        if (text(p, "hemisphere") == h || text(p, "hemisphere") == "both")
          for (I slice : slices(p))
            staticEnd[{h, slice}] = row + field(p, "instruction_count");
      live[{-2, index}] = p;
      last[{-2, index}] = directLastUse;
    }
    inputs.push_back(t);
    s.function.insertArgument(s.function.getNumArguments(), type(&s.context, t),
                              mlir::DictionaryAttr{}, s.loc);
    auto binding =
        s.binding(t, p, "input", index, name,
                  s.function.getArgument(s.function.getNumArguments() - 1));
    Static result{p, index, binding};
    statics.emplace(std::move(identity), result);
    return result;
  }
  // Whole-subgraph placement, analogous to the dense attention memory plan:
  // native operator tasks receive final storage before their ICU domains exist.
  void reserveRecurrentStates() {
    for (I ni = 0; ni < I(planner.nodes.size()); ++ni) {
      auto &node = planner.nodes[ni];
      if (!node.recurrent)
        continue;
      const auto &state = node.inputs[5];
      auto read=serialMatrixReads.find({ni,5});
      if (read!=serialMatrixReads.end() && read->second.contract=="read_serial_identity") {
        const I prior=state.refs.front().node;
        if (!recurrentStates.count(prior) || last.at({prior,1})!=ni)
          throw GraphSramAllocationFailure("saved in-place GDN State would overwrite a live result at "+node.name);
        recurrentStates[ni]=recurrentStates.at(prior);
      } else {
        // Reserve carried FP32 state before scalar vectors fragment a bank.
        // Branches and externally retained snapshots need separate storage.
        recurrentStates[ni] =
            allocate({-4, ni}, node.outputs[1], text(node.in[5],"hemisphere"), 1, node.out[1]);
        last[{-4, ni}] = planner.nodes.size() + 1;
      }
    }
  }
  // A long-lived normalized tensor can occupy the consumers' native input
  // area after RMSNorm has finished. Its final transpose still needs a
  // separate bank from the normalization scratch, so retain the native drain
  // area for that phase and plan an explicit on-chip transfer afterwards.
  bool planRetainedRmsNorm(I ni, I oi) {
    auto &node = planner.nodes[ni];
    const Key key{ni, oi};
    if (!llvm::isa<fc::tensor::RmsNormTaskOp>(node.outputSlots[oi].op)
        || node.parallel >= 0 || last[key] <= ni) return false;
    if (auto config=node.outputSlots[oi].op->getAttrOfType<mlir::DictionaryAttr>("config"))
      if (auto planar=config.getAs<mlir::BoolAttr>("planar_streaming"); planar && planar.getValue())
        return false;
    const auto rowsOverlap = [](mlir::DictionaryAttr a, mlir::DictionaryAttr b) {
      return overlap(a,b)
          && field(a,"base_row") < field(b,"base_row") + field(b,"instruction_count")
          && field(b,"base_row") < field(a,"base_row") + field(a,"instruction_count");
    };
    const auto consumesWholeResult = [&](const Tensor &t) {
      if (t.shape != node.outputs[oi].shape || t.refs.size() != size_t(t.size())) return false;
      for (I j=0; j<t.size(); ++j)
        if (t.refs[j].node != ni || t.refs[j].output != oi || t.refs[j].index != j)
          return false;
      return true;
    };
    auto drain = node.out[oi];
    for (I ci=ni+1; ci<=last[key] && ci<I(planner.nodes.size()); ++ci) {
      auto &consumer = planner.nodes[ci];
      bool attentionInput = false;
      if (consumer.function)
        consumer.function.walk([&](fc::tensor::ProjectionTaskOp projection) {
          attentionInput |= projection.getKind() == "query";
        });
      if (!consumer.ffn && !attentionInput) continue;
      for (I ai=0; ai<I(consumer.in.size()); ++ai) {
        auto home = consumer.in[ai];
        if (!consumesWholeResult(consumer.inputs[ai])
            || text(home,"kind") != text(drain,"kind")
            || text(home,"hemisphere") != text(drain,"hemisphere")
            || slices(home).size() != slices(drain).size()
            || field(home,"instruction_count") != field(drain,"instruction_count")
            || overlap(home,drain)) continue;
        bool safe = true;
        for (const auto &entry : live) {
          const auto use = last.find(entry.first);
          if (use == last.end() || use->second > ni)
            safe &= !rowsOverlap(home,entry.second) && !rowsOverlap(drain,entry.second);
        }
        // The native drain must remain independent of the final transpose's
        // source. Earlier RMSNorm feedback storage may be reused at this point.
        auto rms = llvm::cast<fc::tensor::RmsNormTaskOp>(node.outputSlots[oi].op);
        auto normalized = llvm::cast<mlir::DictionaryAttr>(rms.getScratchAllocations()[1])
            .getAs<mlir::DictionaryAttr>("placement");
        safe &= !overlap(drain,normalized);
        for (I future=ni+1; safe && future<=last[key]
             && future<I(planner.nodes.size()); ++future) {
          const auto &next = planner.nodes[future];
          for (auto workspace : next.workspaces) {
            bool alias = false;
            for (I operand=0; operand<I(next.in.size()); ++operand) {
              const bool movableStaging = !next.inputs[operand].external()
                  && llvm::all_of(next.inputSlots[operand], [](const auto &slot) {
                       return llvm::isa<fc::kernel::VectorAluOp>(slot.op);
                     });
              alias |= workspace == next.in[operand]
                  && (consumesWholeResult(next.inputs[operand]) || movableStaging);
            }
            if (!alias && rowsOverlap(home,workspace)) { safe=false; break; }
          }
        }
        if (!safe) continue;
        cache[key] = live[key] = home;
        retainedOutputHomes[key] = home;
        return true;
      }
    }
    return false;
  }
  bool planRetainedAttention(I ni, I oi) {
    auto &node = planner.nodes[ni];
    const Key key{ni,oi};
    auto projection = llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(node.outputSlots[oi].op);
    if (!projection || projection.getKind() != "output" || last[key] <= ni
        || node.outputs[oi].shape[0] < s.target.throughput().mxm_rows) return false;
    const auto drain = node.out[oi];
    bool overwritten = false;
    for (I future=ni+1; future<=last[key] && future<I(planner.nodes.size()); ++future)
      for (auto p : planner.nodes[future].workspaces)
        overwritten |= overlap(drain,p)
            && field(drain,"base_row") < field(p,"base_row") + field(p,"instruction_count")
            && field(p,"base_row") < field(drain,"base_row") + field(drain,"instruction_count");
    if (!overwritten) return false;
    for (const auto &entry : live)
      if (overlap(drain,entry.second)
          && field(drain,"base_row") < field(entry.second,"base_row") + field(entry.second,"instruction_count")
          && field(entry.second,"base_row") < field(drain,"base_row") + field(drain,"instruction_count"))
        throw std::runtime_error("attention native result overlaps a retained graph value");
    const I tile=s.target.throughput().mxm_rows;
    const auto &shape=node.outputs[oi].shape;
    const I rows=((shape[0]+tile-1)/tile)*(shape[1]/tile)*s.target.throughput().tile_rows;
    // Retain partial O results in the standard distributed layout. The copy
    // runs after O drains, before another head batch reuses native scratch.
    auto prototype=s.placement("fp16_mxm_distributed_16",range(16,s.target.memory().slices_per_hemisphere-16),"west",1,0,rows);
    mlir::DictionaryAttr home;
    try { home=allocate(key,node.outputs[oi],"west",1,prototype,{drain}); }
    catch (const std::runtime_error &) {
      prototype=s.change(prototype,J{{"hemisphere","east"}});
      home=allocate(key,node.outputs[oi],"east",1,prototype,{drain});
    }
    retainedOutputHomes[key]=home;
    return true;
  }
  bool planInPlacePointwise(I ni, I oi) {
    auto &node=planner.nodes[ni];
    if (node.parallel>=0 || !llvm::isa<fc::kernel::VectorAluOp>(node.outputSlots[oi].op)) return false;
    auto output=llvm::cast<fc::kernel::VectorAluOp>(node.outputSlots[oi].op);
    if (output.getReduce()) return false;
    // A two-plane native result is already its retained home. Archiving it
    // into a dead four-/sixteen-slice operand adds a layout conversion and
    // a full tensor copy; let the allocator keep the producer's own layout.
    if(text(node.out[oi],"kind")=="fp16_pair_planar" && slices(node.out[oi]).size()==2)
      return false;
    const Key key{ni,oi};
    for (const auto &input : node.inputs) {
      if (input.external() || input.shape!=node.outputs[oi].shape || input.refs.empty()) continue;
      const auto first=input.refs.front();
      const Key parent{first.node,first.output};
      auto home=cache.at(parent);
      if (text(home,"kind")!="fp16_mxm_distributed_16" &&
          !(text(home,"kind")=="fp16_pair_planar" && slices(home).size()>=4)) continue;
      bool contiguous=true;
      for (I i=0;i<input.size();++i)
        contiguous &= input.refs[i].node==first.node && input.refs[i].output==first.output && input.refs[i].index==first.index+i;
      if (!contiguous) continue;
      // Only overwrite elements whose old version has no remaining reader.
      const auto usesOldElements=[&](const Tensor &v) {
        return llvm::any_of(v.refs,[&](const Ref &r) {return r.node==first.node && r.output==first.output &&
            r.index>=first.index && r.index<first.index+input.size();});
      };
      bool safe=true;
      for (I future=ni+1;safe && future<I(planner.nodes.size());++future)
        for (const auto &value : planner.nodes[future].inputs) safe &= !usesOldElements(value);
      for (const auto &value : finals) safe &= !usesOldElements(value);
      for (auto h : {"east","west"})
        if (text(home,"hemisphere")==h || text(home,"hemisphere")=="both")
          for (I slice : slices(home))
            for (auto r : nativeTimed[{h,slice}])
              if (r.node>ni && r.node<=last[key] && field(home,"base_row")<r.end &&
                  r.begin<field(home,"base_row")+field(home,"instruction_count")) safe=false;
      if (!safe) continue;
      V physical=planner.nodes[first.node].outputs[first.output].shape;
      if (auto shape=home.getAs<mlir::ArrayAttr>("storage_shape")) {
        physical.clear();
        for (auto d : shape) physical.push_back(llvm::cast<mlir::IntegerAttr>(d).getInt());
      }
      home=s.change(home,J{{"storage_shape",s.array(physical)},
          {"storage_offset",field(home,"storage_offset")+first.index}});
      // Drain to a short-lived planar scratch, then commit this row view.
      // The next chunk can reuse the scratch after this copy retires.
      const Key scratch{ni,-100-oi};
      last[scratch]=ni;
      auto busy=node.in;
      busy.insert(busy.end(),node.workspaces.begin(),node.workspaces.end());
      auto drain=allocate(scratch,node.outputs[oi],text(node.out[oi],"hemisphere"),1,node.out[oi],busy);
      node.out[oi]=drain;
      node.outputSlots[oi].set(drain);
      cache[key]=live[key]=home;
      retainedOutputHomes[key]=home;
      return true;
    }
    return false;
  }
  bool planGroupedPointwise(I ni, I oi) {
    auto &node=planner.nodes[ni];
    const I word=s.target.memory().bytes_per_word;
    if (node.pointwiseGroup<0 || node.outputs.size()!=1 || node.outputs[oi].dtype!="bf16" ||
        node.pointwiseShape.size()!=2 || node.pointwiseShape[1]%(8*word)) return false;
    // A following RMSNorm can consume each native row tile directly. A
    // multi-pair grouped archive would force a distributed16 conversion
    // and pin all activation queues during the reduction.
    for(auto &consumer:planner.nodes) {
      if(!consumer.module || consumer.inputs.empty() ||
         !llvm::any_of(consumer.inputs[0].refs,[&](const Ref &ref){return ref.node==ni && ref.output==oi;}))continue;
      bool norm=false;
      consumer.function.walk([&](fc::tensor::RmsNormTaskOp){norm=true;});
      if(norm)return false;
    }
    const Key key{ni,oi}, group{node.pointwiseGroup,oi};
    mlir::DictionaryAttr home;
    if (pointwiseHomes.count(group)) home=pointwiseHomes.at(group);
    else {
      auto tensor=node.outputs[oi]; tensor.shape=node.pointwiseShape;
      I finalUse=last[key];
      for (I i=ni;i<I(planner.nodes.size());++i)
        if (planner.nodes[i].pointwiseGroup==node.pointwiseGroup)
          finalUse=std::max(finalUse,last[{i,oi}]);
      const Key reservation{-4,ni};
      last[reservation]=finalUse;
      auto prototype=s.placement("fp16_pair_planar",range(8),"both",1,0,tensor.size()/(8*word));
      home=allocate(reservation,tensor,"both",1,prototype);
      pointwiseHomes[group]=home;
    }
    home=s.change(home,J{{"storage_shape",s.array(node.pointwiseShape)},
        {"storage_offset",node.pointwiseRow*node.pointwiseShape[1]}});
    const Key scratch{ni,-100-oi}; last[scratch]=ni;
    auto busy=node.in;
    busy.insert(busy.end(),node.workspaces.begin(),node.workspaces.end());
    auto drain=allocate(scratch,node.outputs[oi],text(node.out[oi],"hemisphere"),1,node.out[oi],busy);
    node.out[oi]=drain; node.outputSlots[oi].set(drain);
    cache[key]=live[key]=home; retainedOutputHomes[key]=home;
    return true;
  }
  std::vector<mlir::DictionaryAttr> projectionSolveQueues(I ni) {
    const auto& node=planner.nodes[ni];
    auto queues=node.in;
    queues.insert(queues.end(),node.out.begin(),node.out.end());
    queues.insert(queues.end(),node.workspaces.begin(),node.workspaces.end());
    for(I operand=0;operand<I(node.inputs.size());++operand) {
      if(auto external=externalVectorHomes.find({ni,operand});external!=externalVectorHomes.end())
        queues.push_back(external->second);
      for(const auto& ref:node.inputs[operand].refs)
        if(auto home=cache.find({ref.node,ref.output});home!=cache.end()
            && std::find(queues.begin(),queues.end(),home->second)==queues.end())
          queues.push_back(home->second);
    }
    return queues;
  }
  void reserveProjectionConvQueues(I ni, std::vector<mlir::DictionaryAttr>& busy) {
    const I page=planner.nodes[ni].projectionConvGroup;
    if(page<0)return;
    if(ni==page) {
      // A completed projection page feeds the concurrent depthwise wave.
      // Distinct SRAM rows on the same slice and bank still share an ICU.
      for(I j=page+1;j<I(planner.nodes.size()) && planner.nodes[j].projectionConvGroup==page;++j) {
        const auto& conv=planner.nodes[j];
        if(conv.projectionVectorMember) {
          auto used=projectionSolveQueues(j);
          busy.insert(busy.end(),used.begin(),used.end());
          // Layout copies may temporarily route through the linker scratch.
          if(!s.planarTransport())for(I bank=0;bank<s.target.memory().banks_per_slice;++bank)
            busy.push_back(s.placement("reserved_linker_queue",range(4,s.linkerScratchSlice()),"both",bank,0,1));
          continue;
        }
        if(auto tap=externalVectorHomes.find({j,1});tap!=externalVectorHomes.end())
          busy.push_back(tap->second);
        for(const auto& ref:conv.inputs.front().refs) {
          auto home=cache.find({ref.node,ref.output});
          if(home!=cache.end() && !llvm::is_contained(busy,home->second))busy.push_back(home->second);
        }
        for(auto p:conv.workspaces)busy.push_back(p);
      }
      return;
    }
    const auto& projection=planner.nodes[page];
    busy.insert(busy.end(),projection.out.begin(),projection.out.end());
    busy.insert(busy.end(),projection.in.begin(),projection.in.end());
    if(weightPingPong && !weightSlotSlices.empty()) {
      const V slot(weightSlotSlices.begin(),weightSlotSlices.end());
      for(I bank=0;bank<s.target.memory().banks_per_slice;++bank)
        busy.push_back(s.placement("reserved_weight_queue",slot,"both",bank,0,1));
    }
  }
  // A following independent MXM can read resident operands while a packed
  // scale drains. Rank homes away from those queues, including the extra
  // coefficient taps and output stripes. The scheduler still proves overlap.
  void indexMatrixOverlapPorts() {
    spreadQueries=!pairedWindows.empty() && spreadQueryIngress(planner);
    scaleTapSources.clear();
    scaleTemporaries.clear();
    scaleStripePeers.clear();
    scaleOverlapHomes.clear();
    matrixAlternates.clear();
    auto enabled=planner.policies.getAs<mlir::BoolAttr>("ftlpu.graph_schedule_overlap");
    if(enabled && !enabled.getValue())return;
    const auto matrix=[&](I i) {
      const auto &node=planner.nodes[i];
      if(node.inputSlots.size()!=2 || node.inputSlots[1].size()!=1)return false;
      auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(node.inputSlots[1][0].op);
      return op && op.getKind()=="head_matmul";
    };
    // For a train of independent mirrored gathers followed by matmuls,
    // alternate activation queues and keep the result off the next source.
    // These are preferences, never a relaxation of concurrent-port checks.
    for(I i=1;i+2<I(planner.nodes.size());++i) {
      if(!matrix(i) || !matrix(i+2))continue;
      const auto &prior=planner.nodes[i-1], &next=planner.nodes[i+1];
      if(!prior.mirroredJoin || !next.mirroredJoin || next.inputs.size()!=1 ||
         !joinedRegions.count({i-1,0}) || !joinedRegions.count({i+1,0}))continue;
      const auto &lhs=planner.nodes[i].inputs[0], &following=planner.nodes[i+2].inputs[0];
      if(lhs.refs.empty() || following.refs.empty() || lhs.refs.front().node!=i-1 ||
         following.refs.front().node!=i+1)continue;
      auto reads=next.inputs.front().refs.producers();
      if(reads.empty() || llvm::any_of(reads,[&](Key k){return k.first>=i;}))continue;
      prefetchPeers[{i+1,0}].push_back({i-1,0});
      prefetchPeers[{i+1,0}].push_back({i,0});
      matrixAlternates.emplace(i+1,0);
      matrixAlternates.emplace(i,0);
      auto &avoid=prefetchPeers[{i,0}];
      avoid.insert(avoid.end(),reads.begin(),reads.end());
    }
    for(const auto &[n,spec]:packedChains) {
      if(!pairedWindows.empty() && spec.scalar.first>=0) {
        std::set<Key> ports,drains;
        for(auto entry:spec.columns) {
          if(entry.first.first<0 || !matrix(entry.first.first))continue;
          drains.insert(entry.first);
          for(auto &t:planner.nodes[entry.first.first].inputs)
            for(auto p:t.refs.producers())ports.insert(p);
        }
        if(!ports.empty()) {
          scaleTapSources[spec.scalar]=ports;
          for(I c=1;c<spec.count;++c)scaleTapSources[{spec.scalar.first,-100-c}]=ports;
          for(const auto &operand:planner.nodes[spec.scalar.first].inputs)
            for(Key source:operand.refs.producers()) {
              auto &avoid=scaleTapSources[source];
              avoid.insert(ports.begin(),ports.end());
              avoid.insert(drains.begin(),drains.end());
            }
        }
      }
      std::set<Key> sources;
      for(I i=n+1;i<I(planner.nodes.size());++i) {
        const auto &next=planner.nodes[i];
        if(!matrix(i))break;
        std::set<Key> operands;
        for(const auto &input:next.inputs)
          for(Key source:input.refs.producers())operands.insert(source);
        if(operands.empty() || operands.rbegin()->first>=n)break;
        sources.insert(operands.begin(),operands.end());
      }
      if(sources.empty())continue;
      const auto prefer=[&](Key key) {
        scaleOverlapHomes.insert(key);
        auto &peers=prefetchPeers[key];
        peers.insert(peers.end(),sources.begin(),sources.end());
      };
      prefer({n,0});
      for(auto entry:spec.columns)prefer(entry.first);
      for(I c=0;c<spec.count;++c) {
        scaleTemporaries.emplace(n,-17-c);
        prefer({n,-17-c});
      }
      prefer(spec.scalar);
      for(I c=1;c<spec.count;++c) {
        scaleStripePeers.emplace(n,-200-c);
        prefer({n,-200-c});
        prefer({spec.scalar.first,-100-c});
      }
    }
  }
  void indexWideWavePorts() {
    widePortPeers.clear();
    const I capacity=wideWaveCapacity(), count=planner.nodes.size();
    if (capacity<2) return;
    for (I first=0;first<count;) {
      // Collect the physical port preferences before assigning any producer
      // a home. A later head may already have live inputs when head 0 writes.
      std::vector<std::vector<Key>> inputs;
      while (I(inputs.size())<capacity && first+I(inputs.size())<count) {
        const auto &op=planner.nodes[first+inputs.size()];
        if (!op.planarBf16Product || op.inputs.size()!=2) break;
        auto sources=op.inputs[0].refs.producers();
        auto other=op.inputs[1].refs.producers();
        sources.insert(sources.end(),other.begin(),other.end());
        if (llvm::any_of(sources,[&](Key k){return k.first>=first;})) break;
        inputs.push_back(std::move(sources));
      }
      const auto separate=[&](Key a,Key b) {
        if (a!=b) {widePortPeers[a].insert(b);widePortPeers[b].insert(a);}
      };
      for (I i=0;i<I(inputs.size()) && inputs.size()>1;++i) {
        const Key output{first+i,0}; // all result homes are in east MEM
        for (I j=0;j<I(inputs.size());++j) {
          if (i!=j) separate(output,{first+j,0});
          for (Key b:inputs[j]) {
            if (j%2==0) separate(output,b);
            if (i%2==j%2) for (Key a:inputs[i]) separate(a,b);
          }
        }
      }
      first+=std::max<I>(1,inputs.size());
    }
  }
  void indexIndependentPorts() {
    independentPortPeers.clear();
    prefetchPeers.clear();
    indexMatrixOverlapPorts();
    indexWideWavePorts();
    for(const auto &consumer:planner.nodes) {
      if (consumer.planarBf16Product) {
        if (!planner.mxmBufferOverlap) continue;
        // WS loads the next V tile while the previous probability tile is
        // sent to the activation port. Only these two reads need different
        // queues. Preserve shared homes when a view can be consumed directly.
        for (size_t k=2; k<consumer.inputs.size(); k+=2) {
          const auto a=consumer.inputs[k-2].refs.front();
          const auto b=consumer.inputs[k+1].refs.front();
          if (a.node!=b.node) {
            prefetchPeers[{a.node,a.output}].push_back({b.node,b.output});
            prefetchPeers[{b.node,b.output}].push_back({a.node,a.output});
          }
        }
        continue;
      }
      if(!consumer.module || !consumer.function->hasAttr("ftlpu.vector_independent_ports"))continue;
      std::vector<std::vector<Key>> operands;
      std::set<I> joins;
      for (const auto &input:consumer.inputs) {
        operands.push_back(input.refs.producers());
        for (const auto &[node,output]:operands.back())
          if (node>=0 && planner.nodes[node].mirroredJoin) joins.insert(node);
      }
      for (I join:joins) {
        auto &peers=independentPortPeers[join];
        for (const auto &operand:operands) {
          if (llvm::any_of(operand,[&](const Key &key){return key.first==join;})) continue;
          for (const auto &key:operand)
            if (!llvm::is_contained(peers,key)) peers.push_back(key);
        }
      }
    }
  }
  void reserveMatrixPeers(Key key,std::vector<mlir::DictionaryAttr> &queues) const {
    reserveProjectionReaders(key,queues);
    // Native MXM workspaces and drain ports are already bound here. An
    // externally loaded RHS must avoid them from its first C2C placement.
    if (auto users=tileReaders.find(key);users!=tileReaders.end())
      for (Key port:users->second) {
        if (auto read=serialMatrixReads.find(port); read!=serialMatrixReads.end() && read->second.readQueues) {
          const auto &consumer=planner.nodes[port.first];
          for (I other:read->second.readQueues.getAs<mlir::DenseI64ArrayAttr>("distinct_from_inputs").asArrayRef()) {
            // The consumer's prototype is replaced with the resident input
            // below in planMemory(). Use that same home at producer birth.
            auto resident=externalVectorHomes.find({port.first,other});
            queues.push_back(resident==externalVectorHomes.end()
                                 ? consumer.in[other] : resident->second);
          }
          if (consumer.function->hasAttr("ftlpu.vector_register_temporaries"))
            queues.insert(queues.end(),consumer.workspaces.begin(),consumer.workspaces.end());
          for (const auto &slot:consumer.inputSlots[port.second]) {
            auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
            if (!alu || alu.getUseImmediate() || alu.getLhs()==alu.getRhs()) continue;
            const bool lhs=slot.attr=="ftlpu.vector_lhs_placement";
            auto peer=lhs?alu.getRhs():alu.getLhs();
            if (llvm::isa<mlir::BlockArgument>(peer)) continue;
            if (auto home=alu->getAttrOfType<mlir::DictionaryAttr>(
                    lhs?"ftlpu.vector_rhs_placement":"ftlpu.vector_lhs_placement"))
              queues.push_back(slot.reflect(home));
          }
        }
        auto segments=mxmRhsReads.find(port);
        // Both a single affine column view and a segmented RHS stream
        // weights while the previous tile drains. Neither may share its
        // MEM queues with the MXM output or a private workspace.
        const auto serial=serialMatrixReads.find(port);
        const bool columns=serial!=serialMatrixReads.end() &&
                           serial->second.contract=="read_mxm_weight_columns";
        if (!columns && (segments==mxmRhsReads.end() || !segments->second.count(key))) continue;
        const auto &consumer=planner.nodes[port.first];
        queues.insert(queues.end(),consumer.workspaces.begin(),consumer.workspaces.end());
        queues.insert(queues.end(),consumer.out.begin(),consumer.out.end());
      }
    if (auto peers=independentMatrixPeers.find(key);peers!=independentMatrixPeers.end())
      for (Key peer:peers->second)
        if (auto bound=cache.find(peer);bound!=cache.end() && !llvm::is_contained(queues,bound->second))
          queues.push_back(bound->second);
  }
  std::vector<mlir::DictionaryAttr> mirroredJoinQueues(I ni) {
    std::vector<mlir::DictionaryAttr> queues;
    reserveMatrixPeers({ni,0},queues);
    auto entry=independentPortPeers.find(ni);
    if (entry!=independentPortPeers.end())
      for (const auto &peer:entry->second)
        if (auto home=cache.find(peer); home!=cache.end() && !llvm::is_contained(queues,home->second))
          queues.push_back(home->second);
    return queues;
  }
  // A mirrored distributed16 producer can supply both sides of the MXM
  // activation port in token order. Preserve its entire allocated footprint
  // for queue exclusion and attach the start row of each logical head.
  bool planDistributedMatmulLhs(I ni, const std::vector<mlir::DictionaryAttr> &otherQueues) {
    const auto &node=planner.nodes[ni];
    const auto &value=node.inputs[0];
    if(!node.matmulLhsJoin || value.shape!=V{64,32} || value.dtype!="bf16" ||
       value.refs.size()!=2048 || s.target.throughput().tile_rows!=4)return false;
    const auto origin=value.refs.front();
    const Key producer{origin.node,origin.output}, result{ni,0};
    const auto home=cache.at(producer);
    const auto &tensor=planner.nodes[origin.node].outputs[origin.output];
    if(text(home,"kind")!="fp16_mxm_distributed_16" || text(home,"hemisphere")!="both" ||
       slices(home).size()!=16 || field(home,"bank_tile_rows") ||
       tensor.dtype!="bf16" ||
       last.at(producer)<last.at(result))return false;
    if(llvm::any_of(otherQueues,[&](auto p){return overlap(p,home);}))return false;
    // A K-tile epilogue can select either logical head on each side. Both
    // RHS heads must also be available there. Prepared mirrored RHS joins
    // guarantee that contract even when their addresses are assigned later.
    for(I user=ni+1;user<=last.at(result) && user<I(planner.nodes.size());++user) {
      const auto &consumer=planner.nodes[user];
      if(consumer.inputs.empty() || consumer.inputs[0].refs.empty() ||
         consumer.inputs[0].refs.front().node!=ni)continue;
      if(consumer.inputs.size()<2 || consumer.inputs[1].refs.empty())return false;
      const auto rhs=consumer.inputs[1].refs.front();
      if(!planner.nodes[rhs.node].mirroredJoin)return false;
    }

    // Grouped norm keeps its logical [token*head, feature] result type while
    // writing [token, head*feature] physical rows. Use the storage view in
    // the same way as move() when interpreting its flattened references.
    V physical=tensor.shape;
    if(auto storage=home.getAs<mlir::ArrayAttr>("storage_shape")) {
      physical.clear();
      for(auto dimension:storage)physical.push_back(llvm::cast<mlir::IntegerAttr>(dimension).getInt());
    }
    if(physical.size()!=2 || physical[1]<=0 || physical[1]%32)return false;
    const I columns=physical[1], offset=field(home,"storage_offset");
    V baseRows;
    for(I head=0;head<2;++head) {
      const auto first=value.refs[head*1024];
      const I firstRow=(first.index+offset)/columns, column=(first.index+offset)%columns;
      if(firstRow<0 || firstRow%32 || firstRow+32>physical[0] || column<0 || column%32)return false;
      for(I token=0;token<32;++token)for(I lane=0;lane<32;++lane) {
        const auto ref=value.refs[head*1024+token*32+lane];
        if(ref.node!=origin.node || ref.output!=origin.output ||
           ref.index+offset!=(firstRow+token)*columns+column+lane)return false;
      }
      baseRows.push_back(field(home,"base_row")+(firstRow/32*(columns/32)+column/32)*4);
    }
    cache[result]=live[result]=s.change(home,J{{"mxm_lhs_head_rows",s.array(baseRows)}});
    return true;
  }
  // Fold a sole, full-tile transpose consumer into a packed BF16 producer.
  // This is a physical edge fusion before schedule lowering: the VXM cast
  // retains its rounding, wide SXM captures its SR output, and the consumer
  // owns the resulting matrix layout. No FU trace is reconstructed.
  bool canStreamMatmulLhs(I ni) const {
    // The wide SXM captures contiguous input. A resident VXM chain
    // needs several cycles between words, so use the stored tile path.
    if (planner.policies.getAs<mlir::BoolAttr>("ftlpu.vxm_output_each") &&
        planner.policies.getAs<mlir::BoolAttr>("ftlpu.vxm_output_each").getValue())
      return false;
    auto &node=planner.nodes[ni];
    const auto &value=node.inputs[0];
    const I tile=s.target.throughput().mxm_rows;
    const auto wide=planner.policies.getAs<mlir::BoolAttr>("ftlpu.sxm_wide");
    if (!wide || !wide.getValue() || !node.mirroredJoin || value.dtype!="bf16" ||
        tile!=s.target.memory().bytes_per_word || value.shape.size()!=2 ||
        value.shape[1]!=tile || (value.shape[0]!=tile && value.shape[0]!=2*tile) ||
        value.refs.size()!=size_t(value.size())) return false;
    const I groups=value.shape[0]/tile;
    const auto origin=value.refs.front();
    const bool reverseGroups=groups==2 && origin.index==tile;
    if (origin.node<0 || origin.node!=ni-1 || origin.output!=0 ||
        (origin.index!=0 && !reverseGroups)) return false;
    auto &producer=planner.nodes[origin.node];
    if (!producer.module || producer.outputs.size()!=1 || producer.parallel>=0 ||
        producer.outputs[0].shape!=V{tile,groups*tile} ||
        !producer.function->hasAttr("ftlpu.vector_bf16_spill")) return false;
    const auto halves=planner.policies.getAs<mlir::BoolAttr>("ftlpu.vector_bf16_token_halves");
    if (groups==1 && tile==32 && halves && halves.getValue()) return false;
    auto ops=producer.function.getOps<fc::kernel::VectorAluOp>();
    if (std::distance(ops.begin(),ops.end())!=1) return false;
    auto cast=*ops.begin();
    if (cast.getKind()!="multiply" || cast.getReduce() ||
        !cast.getResult().getType().getElementType().isBF16()) return false;
    // Binary FP32 inputs occupy both fixed ingress groups. A single tile
    // drains before the FIFO returns its first beat. Multi-tile capture
    // may overlap the next read and uses only the unary producer.
    if (groups>1 && !cast.getUseImmediate()) return false;
    for (I group=0;group<groups;++group) for (I q=0;q<tile;++q) for (I k=0;k<tile;++k) {
      const auto ref=value.refs[(group*tile+q)*tile+k];
      const I src=reverseGroups?groups-1-group:group;
      if (ref.node!=origin.node || ref.output!=0 || ref.index!=k*groups*tile+src*tile+q) return false;
    }
    const Key source{origin.node,0};
    const auto users=tileReaders.find(source);
    return users!=tileReaders.end() && users->second.size()==1 &&
        users->second.front()==std::make_pair(ni,I(0)) && !publicTileSources.count(source);
  }
  bool planStreamingMatmulLhs(I ni,const std::vector<mlir::DictionaryAttr> &otherQueues) {
    if (!canStreamMatmulLhs(ni)) return false;
    auto &node=planner.nodes[ni];
    const auto &value=node.inputs[0];
    const auto origin=value.refs.front();
    auto &producer=planner.nodes[origin.node];
    auto cast=*producer.function.getOps<fc::kernel::VectorAluOp>().begin();
    const I tile=s.target.throughput().mxm_rows, groups=value.shape[0]/tile;
    const bool reverseGroups=groups==2 && origin.index==tile;
    const Key source{origin.node,0}, result{ni,0};
    const auto home=cache.at(source);
    if(text(home,"kind")!="fp16_pair_planar" || text(home,"hemisphere")!="both" ||
       slices(home).size()!=2 || field(home,"instruction_count")!=groups*tile ||
       llvm::any_of(otherQueues,[&](auto p){return overlap(p,home);}) ||
       llvm::any_of(producer.in,[&](auto p){return overlap(p,home);}))return false;
    // The producer's allocation originally ended at this join. Check the
    // longer consumer lifetime against fixed native workspaces before
    // retaining it; later dynamic allocations see the live alias below.
    const I begin=field(home,"base_row"), end=begin+field(home,"instruction_count");
    for(auto side:{"east","west"})for(I slice:slices(home)) {
      const auto &ranges=field(home,"bank")==0?nativeBank0[{side,slice}]:nativeTimed[{side,slice}];
      for(const auto &range:ranges)
        if(range.node>origin.node && range.node<=last.at(result) && begin<range.end && range.begin<end)
          return false;
    }
    // The two views have the same footprint. Extend this home through all
    // PV users rather than allocating a second transposition buffer.
    cache[result]=live[result]=home;
    node.streamedTransposeJoin=true;
    cast->setAttr("ftlpu.vector_result_tile_transpose",s.b.getUnitAttr());
    if(reverseGroups)cast->setAttr("ftlpu.vector_reverse_transpose_groups",s.b.getUnitAttr());
    return true;
  }
  void reserveAttentionInitializers() {
    // Native masks are uploaded before the entire graph starts, not when the
    // attention node starts. A node-local scratch allocation would let a
    // preceding projection/vector kernel overwrite the initialized values.
    struct MaskHome { std::string role; I rows; mlir::DictionaryAttr home; };
    std::vector<MaskHome> masks;
    for(auto &node:planner.nodes) {
      if(!node.module)continue;
      node.function.walk([&](fc::kernel::AttentionCoreOp core) {
        if(auto causal=core.getConfig().getAs<mlir::BoolAttr>("causal"); !causal || !causal.getValue())return;
        auto original=core->getAttrOfType<mlir::DictionaryAttr>("memory_plan");
        mlir::NamedAttrList plan(original);
        auto busy=node.workspaces;
        for(const char *role:{"causal_mask","causal_mask_mxm1"}) {
          auto old=original.getAs<mlir::DictionaryAttr>(role);
          if(!old)continue;
          const I rows=field(old,"instruction_count");
          auto found=std::find_if(masks.begin(),masks.end(),[&](const MaskHome &entry) {
            return entry.role==role && entry.rows==rows &&
                llvm::none_of(busy,[&](auto p){return overlap(entry.home,p);});
          });
          mlir::DictionaryAttr home;
          if(found!=masks.end())home=found->home;
          else {
            Tensor mask;mask.shape={rows,s.target.memory().bytes_per_word};mask.dtype="bf16";
            const Key key{-7,I(masks.size())};last[key]=planner.nodes.size();
            home=allocate(key,mask,"both",1,old,busy);
            masks.push_back({role,rows,home});
          }
          mlir::NamedAttrList placement(old);
          for(auto attr:home)placement.set(attr.getName(),attr.getValue());
          home=placement.getDictionary(&s.context);
          plan.set(role,home);
          for(auto &workspace:node.workspaces)if(workspace==old)workspace=home;
          busy.push_back(home);
        }
        core->setAttr("memory_plan",plan.getDictionary(&s.context));
      });
    }
  }
  // The MEM ABI remains one planar buffer per stripe. When the physical
  // ports agree, keep one K tile in WS and issue all token stripes against it.
  void planResidentWeightStripes() {
    const auto &hw=s.target.throughput();
    const auto tile=hw.mxm_rows;
    if(!s.target.supports_mxm_weight_activation_overlap() || hw.mxm_weight_buffers!=2)
      return;
    auto &nodes=planner.nodes;
    for(I first=0;first<I(nodes.size());) {
      const I group=nodes[first].projectionWeightGroup;
      I end=first+1;
      while(group>=0 && end<I(nodes.size()) && nodes[end].projectionWeightGroup==group)++end;
      const I count=end-first;
      const I leader=first;
      first=end;
      if(count<2 || count>hw.mxm_accumulator_blocks)continue;
      std::vector<fc::tensor::ProjectionTaskOp> tasks;
      std::set<I> ingress,egress,weights;
      for(I j=leader;j<end;++j) {
        auto &n=nodes[j];
        if(!n.module || n.parallel>=0 || n.projectionSolvePeer>=0 || n.projectionConvGroup>=0 ||
           n.inputs.size()!=2 || n.out.size()!=1 || !n.inputs[0].external() || !n.inputs[1].external() ||
           n.in[1]!=nodes[leader].in[1] || n.function->hasAttr("ftlpu.imem_drain_after"))break;
        auto ops=n.function.getOps<fc::tensor::ProjectionTaskOp>();
        if(!llvm::hasSingleElement(ops))break;
        auto op=*ops.begin();
        auto cfg=op.getConfig();
        auto scale=cfg.getAs<mlir::DictionaryAttr>("w8_scale_home");
        if(op.getKind()!="linear" || !cfg.get("rhs_block_scales") || !scale ||
           field(cfg,"m")!=tile || field(cfg,"n")!=hw.mxms_per_hemisphere*s.target.memory().hemispheres*tile ||
           cfg.get("graph_live_output_columns") || field(n.out[0],"bank_tile_rows")!=tile ||
           text(n.in[0],"kind")!="fp16_pair_planar" || op.getMemoryPlan().get("source_input") ||
           n.in[0].get("projection_source_segments") || n.in[0].get("bank_tile_rows") ||
           (!tasks.empty() && (cfg.get("k")!=tasks.front().getConfig().get("k") ||
              cfg.get("rhs_block_scales")!=tasks.front().getConfig().get("rhs_block_scales") ||
              scale!=tasks.front().getConfig().get("w8_scale_home"))))break;
        tasks.push_back(op);
        for(I slice:slices(n.in[0]))ingress.insert(slice);
        for(I slice:slices(n.out[0]))egress.insert(slice);
        for(auto home:{n.in[1],scale})for(I slice:slices(home))weights.insert(slice);
      }
      if(I(tasks.size())!=count || llvm::any_of(ingress,[&](I slice){return weights.count(slice)||egress.count(slice);}) ||
         llvm::any_of(egress,[&](I slice){return weights.count(slice);}))continue;
      const auto overlap=tasks.back().getConfig().get("paired_sum_overlap");
      separatePlanarStreamDirections |= weightPingPong;
      for(I i=0;i<count;++i) {
        auto task=tasks[i];
        mlir::NamedAttrList cfg(task.getConfig());
        cfg.set("resident_token_stripes",s.b.getI64IntegerAttr(count));
        cfg.set("resident_token_index",s.b.getI64IntegerAttr(i));
        if(overlap)cfg.set("paired_sum_overlap",overlap);
        task->setAttr("config",cfg.getDictionary(&s.context));
        nodes[leader+i].residentStripeFirst=leader;
        nodes[leader+i].residentStripeCount=count;
      }
      planner.strategySelections.push_back(J{{"node",nodes[leader].name},{"selected","reuse_ws_across_token_stripes"},
          {"token_stripes",count},{"accumulator_rows_per_mxm",count*tile}});
    }
    for(I next=1;next<I(nodes.size());++next) {
      auto &head=nodes[next];
      const auto &tail=nodes[next-1];
      if(head.residentStripeFirst!=next || tail.residentStripeFirst<0 || tail.opensActivationWindow ||
         head.residentStripeCount!=tail.residentStripeCount || !weightPingPong ||
         field(head.in[1],"bank")==field(tail.in[1],"bank") ||
         field(head.in[1],"page_consumer_node",-1)!=next ||
         field(tail.in[1],"page_last_consumer_node",-1)!=next-1)continue;
      const I previous=tail.residentStripeFirst;
      auto previousTask=*nodes[previous].function.getOps<fc::tensor::ProjectionTaskOp>().begin();
      const auto previousCfg=previousTask.getConfig();
      const I blocks=field(previousCfg,"k")/tile;
      if(blocks<2 || hw.mxm_prefill_weight_streams<hw.mxms_per_hemisphere ||
         hw.mxm_prefill_weight_streams>=hw.mxm_int8_load_streams_per_cycle)continue;
      auto nextTask=*head.function.getOps<fc::tensor::ProjectionTaskOp>().begin();
      std::set<I> incoming;
      for(auto home:{head.in[1],nextTask.getConfig().getAs<mlir::DictionaryAttr>("w8_scale_home")})
        for(I slice:slices(home))incoming.insert(slice);
      bool independent=true;
      for(I j=previous;j<next;++j)
        for(auto home:{nodes[j].in[0],nodes[j].out[0]})
          for(I slice:slices(home))independent &= !incoming.count(slice);
      if(!independent)continue;
      const I phase=(field(previousCfg,"resident_ws_phase")+blocks)%hw.mxm_weight_buffers;
      for(I j=previous;j<next+head.residentStripeCount;++j) {
        auto task=*nodes[j].function.getOps<fc::tensor::ProjectionTaskOp>().begin();
        mlir::NamedAttrList cfg(task.getConfig());
        if(j<next)cfg.set("yield_before_final_compute",s.b.getUnitAttr());
        else {
          cfg.set("previous_resident_rows",s.b.getI64IntegerAttr(tail.residentStripeCount*tile));
          cfg.set("resident_ws_phase",s.b.getI64IntegerAttr(phase));
        }
        task->setAttr("config",cfg.getDictionary(&s.context));
      }
      head.takesResidentWeightHandoff=true;
      planner.strategySelections.push_back(J{{"node",head.name},{"selected","install_ws_during_previous_final_compute"},
          {"previous_page",nodes[previous].name},{"first_ws_bank",phase}});
    }
  }

  // Both halves are still needed in their original queues while the
  // passive bridge is reading them. Reserve an independent receive pair
  // for this node only, or keep the in-place two-round implementation.
  void tryPeerReceivers(I ni,std::vector<mlir::DictionaryAttr> ports) {
    auto &node=planner.nodes[ni];
    if (!node.preferSplitPeerRhs || ni<2 || node.parallel>=0 ||
        node.activationWindow>=0 || node.deviceTaskDrain ||
        node.inputs.size()!=2 || node.outputs.size()!=1 || ports.size()!=6 ||
        s.target.streams().streams_per_direction!=32 ||
        s.target.memory().slices_per_hemisphere<32) return;
    auto seed=planner.nodes[ni-1].function;
    if (!seed) return;
    auto a=seed->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
    auto z=node.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
    if (!a || a.size()!=2 || !z || z.size()!=3 || a[0]!=z[1] || a[1]!=z[0]) return;
    Tensor tile;
    tile.dtype="f32";
    tile.shape={node.outputs[0].shape[0]/2,node.outputs[0].shape[1]/2};
    V busy;
    auto exclude=[&](mlir::DictionaryAttr p) {
      for (I id:slices(p)) busy.push_back(id);
    };
    for(auto port:ports)exclude(port);
    const Key low{ni,-520}, high{ni,-521};
    last[low]=ni;
    auto l=allocate(low,tile,"both",1,{},ports,{},busy,false,false,true);
    if(!l) {last.erase(low);return;}
    ports.push_back(l);
    exclude(l);
    last[high]=ni;
    auto h=allocate(high,tile,"both",1,{},ports,{},busy,false,false,true);
    if(!h) {
      memoryResourceAllocations.pop_back();
      cache.erase(low);
      live.erase(low);
      last.erase(low);
      last.erase(high);
      return;
    }
    node.workspaces.push_back(l);
    node.workspaces.push_back(h);
  }

  void planMemory() {
    // A shared unary result may feed a second, later whole RHS.
    // Tentatively hold its three extra queues, but retain the usual
    // assembly unless both readers can use the exact original homes.
    // Input 0 is a single, complete local BF16 column pair. Input 1 can
    // be an FP32 value also read by the preceding unary operation.
    std::map<I,Key> delayedRows;
    // An FP32 binary result split in two can be the whole RHS of a
    // four-head binary reader. Keep the second half through the intervening
    // left producer. The actual bypass requires the final physical bindings.
    std::map<I,I> delayedHalves;
    auto halfReader=[&](I writer) -> I {
      const I end=writer+2;
      if(end>=I(planner.nodes.size()))return -1;
      const Key key{writer,0};
      auto &src=planner.nodes[writer], &dst=planner.nodes[end];
      if(src.inputs.size()!=2 || src.outputs.size()!=1 || src.replicateColumns ||
         src.pairedColumnReader<0 || src.projectionPageSum || src.materializedView ||
         src.outputs[0].dtype!="f32" || src.outputs[0].shape.size()!=2 ||
         !src.outputs[0].shape[0] || src.outputs[0].shape[0]%4 ||
         publicTileSources.count(key) || retainedOutputHomes.count(key) ||
         !last.count(key) || last.at(key)!=end || !consumersByValue.count(key) ||
         consumersByValue.at(key)!=V{end} || !directPeerPorts.count({end,1}) ||
         !tileReaders.count(key) || tileReaders.at(key).size()!=1 ||
         dst.pairedColumnReader!=(src.pairedColumnReader^1) ||
         dst.inputs.size()!=2 || dst.outputs.size()!=1 ||
         dst.outputs[0].dtype!="f32" || dst.outputs[0].shape!=src.outputs[0].shape ||
         dst.projectionPageSum || dst.materializedView)return -1;
      for(I i=writer;i<=end;++i) {
        const auto &n=planner.nodes[i];
        if(!n.function || n.parallel>=0 || n.activationWindow>=0 || n.deviceTaskDrain ||
           n.function->hasAttr("ftlpu.imem_drain_after"))return -1;
      }
      auto left=dst.function->getAttrOfType<mlir::IntegerAttr>("ftlpu.previous_row_chain_input");
      auto a=src.function->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.row_chain_planes");
      auto b=dst.function->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.row_chain_planes");
      if(!left || left.getInt()!=0 || !a || !b || a.size()!=3 || b.size()!=9 ||
         !llvm::all_of(a.asArrayRef(),[](I x){return x==4;}) ||
         !llvm::all_of(b.asArrayRef(),[](I x){return x==4;}))return -1;
      const auto &x=dst.inputs[1];
      if(x.external() || x.dtype!="f32" || x.shape!=src.outputs[0].shape ||
         x.refs.empty())return -1;
      const auto ref=x.refs.front();
      return ref.node==writer && ref.output==0 && ref.index==0 &&
             x.refs.isWholeProducer(ref,x.size()) ? end : -1;
    };
    auto localPairReader=[&](I writer) -> I {
      const Key key{writer,0};
      auto &src=planner.nodes.at(writer);
      if(!src.function || src.outputs.size()!=1 || src.inputs.size()!=1 ||
         src.outputs[0].dtype!="bf16" || src.replicateColumns ||
         src.outputs[0].shape.size()!=2 || src.outputs[0].shape[0]%4 ||
         src.parallel>=0 || src.activationWindow>=0 ||
         retainedOutputHomes.count(key) || !last.count(key))return -1;
      auto written=src.function->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.row_chain_planes");
      if(!written || written.size()!=6 || !consumersByValue.count(key))return -1;
      for(I k:{1,3,5})if(written.asArrayRef()[k]!=2)return -1;
      const I user=last.at(key);
      const Key port{user,0};
      auto it=localColumnInputs.find(port);
      if(user<=writer || user>=I(planner.nodes.size()) || it==localColumnInputs.end() ||
         it->second!=key || !directPeerPorts.count(port) ||
         consumersByValue.at(key)!=V{user})return -1;
      auto &dst=planner.nodes.at(user);
      if(!dst.function || dst.inputs.size()!=2 || dst.outputs.size()!=1 ||
         dst.outputs[0].dtype!="f32" || dst.outputs[0].shape!=src.outputs[0].shape ||
         dst.inputs[1].dtype!="bf16" || dst.inputs[1].shape!=src.outputs[0].shape ||
         dst.parallel>=0 || dst.activationWindow>=0 ||
         dst.function->hasAttr("ftlpu.previous_row_chain_input"))return -1;
      auto vec=dst.function->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.row_chain_planes");
      if(!vec || vec.size()!=9)return -1;
      for(I h:{0,3,6})
        if(vec.asArrayRef()[h]!=2 || vec.asArrayRef()[h+1]!=2 ||
           vec.asArrayRef()[h+2]!=4)return -1;
      for(I i=writer;i<user;++i) {
        auto &n=planner.nodes[i];
        if(n.deviceTaskDrain || (n.function && n.function->hasAttr("ftlpu.imem_drain_after")))return -1;
      }
      return user;
    };
    auto secondRowReader=[&](I writer) -> I {
      auto &src=planner.nodes.at(writer);
      const Key key{writer,0};
      if(!src.function || !src.function->hasAttr("ftlpu.share_row_chain_output") ||
         src.outputs.size()!=1 || src.replicateColumns || src.inputs.size()!=1 ||
         src.pairedColumnReader<0 || src.outputs[0].dtype!="f32" ||
         src.outputs[0].shape.size()!=2 || src.outputs[0].shape[0]%4 ||
         publicTileSources.count(key) || retainedOutputHomes.count(key) ||
         !last.count(key) || !consumersByValue.count(key))return -1;
      const I end=last.at(key);
      if(end<=writer+1 || end>=I(planner.nodes.size()) ||
         consumersByValue.at(key)!=V{writer+1,end} ||
         !directPeerPorts.count({writer+1,0}) || !directPeerPorts.count({end,1}))return -1;
      auto &dst=planner.nodes.at(end);
      if(!dst.function || dst.inputs.size()!=2 || dst.outputs.size()!=1 ||
         dst.outputs[0].dtype!="f32" || dst.outputs[0].shape!=src.outputs[0].shape ||
         dst.pairedColumnReader!=(src.pairedColumnReader^1) ||
         dst.function->hasAttr("ftlpu.previous_row_chain_input") ||
         dst.function->hasAttr("ftlpu.subdivide_row_chains") ||
         dst.function->hasAttr("ftlpu.stream_quarter_pairs"))return -1;
      auto planes=dst.function->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.row_chain_planes");
      if(!planes || planes.size()!=9)return -1;
      for(I i:{1,4,7})if(planes.asArrayRef()[i]!=4)return -1;
      for(I i=writer;i<end;++i)
        if(planner.nodes[i].deviceTaskDrain || planner.nodes[i].parallel>=0 ||
           (planner.nodes[i].activationWindow>=0 &&
            (i!=writer || !closesSplitWindow(planner,i))) || !planner.nodes[i].function ||
           planner.nodes[i].function->hasAttr("ftlpu.imem_drain_after"))return -1;
      return end;
    };
    indexIndependentPorts();
    reserveAttentionInitializers();
    std::set<I> residentFamilies;
    std::map<I,mlir::DictionaryAttr> residentHomes;
    for(auto &n:planner.nodes)if(n.module && n.projectionPageFamily>=0)
      for(auto op:n.function.getOps<fc::tensor::ProjectionTaskOp>())
        if(auto flag=op.getConfig().getAs<mlir::BoolAttr>("projection_consumer_overlap");flag && flag.getValue())
          residentFamilies.insert(n.projectionPageFamily);
    I joined = 0;
    for (I ni = 0; ni < I(planner.nodes.size()); ++ni) {
      auto &node = planner.nodes[ni];
      if(std::getenv("FTLPU_GRAPH_PROGRESS"))llvm::errs()<<"graph: memory "<<ni<<" "<<node.name<<"\n";
      I first = ni;
      if(node.planarBf16Product) first=wideCandidateFirst(ni);
      if(node.projectionSolvePeer>=0)first=std::min(first,node.projectionSolvePeer);
      if(node.projectionConvGroup>=0)first=std::min(first,node.projectionConvGroup);
      if (node.parallel >= 0)
        while (first > 0 && planner.nodes[first - 1].parallel == node.parallel)
          --first;
      for (auto it = live.begin(); it != live.end();)
        if (last.count(it->first) && last.at(it->first) < first) {
          if(weightPingPong && planner.quarterFifoPanels)
            retiredCaptureHomes.emplace_back(last.at(it->first),it->second);
          it = live.erase(it);
        }
        else
          ++it;
      if (!node.module) {
        requireGraphNativeReadPorts(ni);
        if (node.planarBf16Product) { planWideBf16Product(ni); continue; }
        if (node.videoGather) { planVideoGather(ni); continue; }
        if (node.gatheredFifo) { planGatheredFifo(ni); continue; }
        if (node.planarRotaryDim) { planPlanarRotary(ni); continue; }
        if (node.projectionBias) { planProjectionBias(ni); continue; }
        if (node.pairedPageSum) { planPairedProjectionSum(ni); continue; }
        if (node.planarNormEpsilon > 0) { planPlanarRmsNorm(ni); continue; }
        if (node.inputs[0].external()) live[{ni,0}] = cache.at({ni,0});
        else if(node.mirroredJoin) {
          auto otherQueues=mirroredJoinQueues(ni);
          if(windowOwner.count(ni)) {
            const auto &window=pairedWindows.at(windowOwner.at(ni));
            for(auto home:windowHomes.at(window.cast))otherQueues.push_back(home);
          }
          auto port=graphNativeReadPorts.find({ni,0});
          if (port!=graphNativeReadPorts.end() && port->second=="gather_unique_matrix_rows") {
            auto geometry=matrixJoinReadViews.at({ni,0});
            auto wrapped=s.b.getDictionaryAttr({s.b.getNamedAttr("planar_read",geometry)});
            bindCompactMxmRows(ni,otherQueues,*fc::analysis::decodePlanarRead(wrapped));
          } else if (auto selected=matrixJoinReadViews.find({ni,0}); selected!=matrixJoinReadViews.end()) {
            if (!planDirectPlanarJoin(ni,otherQueues) || cache.at({ni,0}).get("planar_read")!=selected->second)
              throw GraphSramAllocationFailure("cannot bind saved matrix column view at "+node.name+": "+node.viewReason);
          } else if (port!=graphNativeReadPorts.end() && port->second=="read_mirrored_region_view") {
            if (!planDirectPlanarJoin(ni,otherQueues))
              throw GraphSramAllocationFailure("cannot retain planned mirrored region at "+node.name+": "+node.viewReason);
          } else if (port!=graphNativeReadPorts.end() && port->second=="stream_transpose_words") {
            if (!planStreamingMatmulLhs(ni,otherQueues))
              throw GraphSramAllocationFailure("cannot bind the planned VXM to SXM transpose at "+node.name);
          } else if (port!=graphNativeReadPorts.end() && port->second=="gather_compact_mirrored_region") {
            allocateMatmulJoin(ni,otherQueues);
            node.viewReason="consumer_requires_materialized_layout";
          } else if (port!=graphNativeReadPorts.end() &&
                     (port->second=="gather_mirrored_fifo_tiles" || port->second=="gather_paired_fifo_rows")) {
            node.fifoLocalRows=port->second=="gather_paired_fifo_rows";
            auto exclusions=sharedReadExclusions({ni,0},otherQueues);
            for(auto key:node.inputs[0].refs.producers())exclusions.push_back(cache.at(key));
            allocateMatmulJoin(ni,exclusions);
            node.fifoTileTrain=true;
            node.viewReason="independent_fifo_transpose_queues";
          } else if (joinedRegions.count({ni,0})) {
            allocateMatmulJoin(ni,sharedReadExclusions({ni,0},otherQueues));
            node.viewReason="planned_mirrored_word_assembly";
          } else if(!planStreamingMatmulLhs(ni,otherQueues) && !planDirectPlanarJoin(ni,otherQueues) && !planCompactPlanarJoin(ni,otherQueues) && !planDistributedMatmulLhs(ni,otherQueues))
            allocateMatmulJoin(ni,otherQueues);
        }
        else {
          const Key key{ni,0};
          auto saved=joinedRegions.find(key);
          const auto side=saved==joinedRegions.end() ? (joined%2 ? "east" : "west") : saved->second.second;
          ++joined;
          allocate(key,node.outputs[0],side);
        }
        continue;
      }
      node.stagedInputs.assign(node.inputs.size(), false);
      if(residentFamilies.count(node.projectionPageFamily) && node.inputs[0].external()) {
        const I family=node.projectionPageFamily;
        if(!residentHomes.count(family)) {
          std::vector<mlir::DictionaryAttr> busy;
          I end=ni;
          for(I pi=ni;pi<I(planner.nodes.size());++pi) {
            auto &page=planner.nodes[pi];
            if(page.projectionPageFamily!=family)continue;
            end=pi;busy.push_back(page.in[1]);
            reserveProjectionConvQueues(pi,busy);
            for(I ci=pi+1;ci<I(planner.nodes.size()) && planner.nodes[ci].projectionConvGroup==pi;++ci)
              end=ci;
          }
          const Key inputKey{ni,-200};last[inputKey]=end;
          residentHomes[family]=allocate(inputKey,node.inputs[0],"both",1,node.in[0],busy);
        }
        node.residentProjectionInput=true;
        node.in[0]=residentHomes.at(family);
        for(auto &slot:node.inputSlots[0])slot.set(node.in[0]);
      } else if(node.projectionVectorMember && node.projectionConvGroup==ni) {
        std::vector<mlir::DictionaryAttr> busy;
        reserveProjectionConvQueues(ni,busy);
        busy.push_back(node.in[1]);
        const Key inputKey{ni,-200};
        I end=ni;
        while(end+1<I(planner.nodes.size()) && planner.nodes[end+1].projectionConvGroup==ni)++end;
        last[inputKey]=end;
        auto home=allocate(inputKey,node.inputs[0],"both",1,node.in[0],busy);
        node.in[0]=home;
        for(auto &slot:node.inputSlots[0])slot.set(home);
      }
      for (I idx=0;idx<I(node.inputs.size());++idx) {
        // This activation has a queue-exclusive home for the whole concurrent
        // group. Ordinary producer aliases would bypass that reservation.
        if(idx==0 && (node.residentProjectionInput ||
            (node.projectionVectorMember && node.projectionConvGroup==ni)))continue;
        auto home=externalVectorHomes.find({ni,idx});
        if(home==externalVectorHomes.end()) continue;
        node.in[idx]=home->second;
        for(auto &slot:node.inputSlots[idx]) slot.set(home->second);
        node.stagedInputs[idx]=true;
      }
      if (node.recurrent) {
        node.in[5] = recurrentStates.at(ni);
        if (auto read=serialMatrixReads.find({ni,5}); read!=serialMatrixReads.end() &&
            read->second.contract=="read_serial_identity") {
          const auto source=node.inputs[5].refs.front();
          if (cache.at({source.node,source.output})!=node.in[5])
            throw GraphSramAllocationFailure("saved GDN State producer changed home at "+node.name);
          node.stagedInputs[5]=true;
        }
        for (auto &slot : node.inputSlots[5])
          slot.set(node.in[5]);
      }
      // The FP32 update drains to the opposite side. An explicit RNE
      // conversion drains back to the original side.
      // Use it only if that drain and both direct inputs satisfy the Plan.
      const auto savedDrain=constrainedHomes.find({ni,0});
      if (boundPackedUpdates.count(ni)) {
        if (!planNativePackedUpdate(node))
          throw GraphSramAllocationFailure("cannot bind planned local packed update at "+node.name);
        const auto sides=node.out[0].getAs<mlir::ArrayAttr>("partition_row_sides");
        if (!sides || !std::equal(sides.begin(),sides.end(),packedResultSides.at(ni).begin(),packedResultSides.at(ni).end(),
            [](mlir::Attribute a,I v){return llvm::cast<mlir::IntegerAttr>(a).getInt()==v;}))
          throw GraphSramAllocationFailure("packed update drain disagrees with planned row ownership at "+node.name);
      } else if ((savedDrain==constrainedHomes.end() ||
           savedDrain->second==std::make_pair(std::string("token_partition_planar"),std::string("both"))) &&
          !explicitGathers.count({ni,0}) && !explicitGathers.count({ni,1}))
        planNativePackedUpdate(node);
      if (node.function->hasAttr("native_packed_update_lhs") &&
          node.outputs[0].dtype=="bf16" && planner.policies.get("ftlpu.vxm_rne_boundaries")) {
        Tensor temp;
        temp.shape={node.outputs[0].shape[0]/2,node.outputs[0].shape[1]};
        temp.dtype="f32";
        const I count=packedChains.count(ni)?packedChains.at(ni).count:1;
        temp.shape[1]/=count;
        llvm::SmallVector<mlir::Attribute> buffers;
        if(count>1)for(auto home:scaleCoefficients.at(ni))node.workspaces.push_back(home);
        for(I c=0;c<count;++c) {
          const Key scratch{ni,-17-c};
          last[scratch]=ni;
          auto placement=allocate(scratch,temp,"both",1,{},node.workspaces);
          node.workspaces.push_back(placement);
          buffers.push_back(placement);
        }
        node.function->setAttr("native_packed_rne_scratch",buffers.front());
        if(count>1) {
          node.function->setAttr("native_scale_scratch",s.b.getArrayAttr(buffers));
          llvm::SmallVector<mlir::Attribute> coeff;
          for(auto h:scaleCoefficients.at(ni))coeff.push_back(h);
          node.function->setAttr("native_scale_coefficients",s.b.getArrayAttr(coeff));
        }
      }
      const auto materializationPlacements = node.in;
      if(windowOwner.count(ni)) {
        const auto &window=pairedWindows.at(windowOwner.at(ni));
        llvm::SmallVector<mlir::Attribute> sources;
        if(ni==window.scale) {
          for(auto key:window.scores)sources.push_back(cache.at(key));
          node.stagedInputs[0]=true;
          node.accessPlans.push_back(J{{"input",0},{"decision","direct_local_score_stripes"},
                                      {"stripes",I(sources.size())}});
        } else if(ni!=window.peak) {
          const I parent=ni==window.maximum || ni==window.shifted?window.scale:window.shifted;
          for(auto h:windowHomes.at(parent))sources.push_back(h);
        }
        if(!sources.empty())node.function->setAttr("window_reads",s.b.getArrayAttr(sources));
        const auto ports=windowPort(ni);
        if(ni==window.scale)node.function->setAttr("window_scale_chains",ports.get("chains"));
        if(ports.get("max_inputs_per_issue"))
          node.function->setAttr("window_pair_max",s.b.getUnitAttr());
        if(ni==window.shifted)node.function->setAttr("window_peak_copy",windowHomes.at(window.peak).at(1));
      }
      bindLocalRowSum(ni);
      // Exact compatible edges are true aliases. Layout changes and tensor
      // views remain explicit transports at the consumer, never an archive.
      for (I idx = 0; idx < I(node.inputs.size()); ++idx) {
        auto &value = node.inputs[idx];
        if(node.stagedInputs[idx]) continue;
        if (node.recurrent && idx == 5)
          continue;
        if (value.refs.empty())
          continue;
        auto firstRef = value.refs[0];
        if (auto read=contiguousRowReads.find({ni,idx});read!=contiguousRowReads.end()) {
          auto home=cache.at(read->second.first);
          if (text(home,"kind")!=text(node.in[idx],"kind") || text(home,"hemisphere")!="both" ||
              home.get("storage_offset") || home.get("storage_shape") || home.get("planar_read"))
            throw GraphSramAllocationFailure("contiguous VXM rows need a mirrored planar producer at "+node.name);
          node.in[idx]=s.change(home,J{{"base_row",field(home,"base_row")+read->second.second},
                                      {"instruction_count",value.shape[0]}});
          for (auto &slot:node.inputSlots[idx]) slot.set(node.in[idx]);
          node.stagedInputs[idx]=true;
          continue;
        }
        if (explicitGathers.count({ni,idx})) continue;
        if (auto selected=serialMatrixReads.find({ni,idx}); selected!=serialMatrixReads.end()) {
          const auto &contract=selected->second.contract;
          const auto home=cache.at({firstRef.node,firstRef.output});
          if (contract=="read_mxm_weight_columns") {
            if (!planMxmWeightColumns(ni,idx)) {
              std::string detail;
              llvm::raw_string_ostream os(detail);
              os<<" weight="<<home<<" activation="<<node.in[0]<<" output="<<node.out[0];
              throw GraphSramAllocationFailure("cannot bind the planned column-major MXM weight read at "+node.name+os.str());
            }
            if (node.in[idx].get("planar_read")!=selected->second.relativeWords)
              throw GraphSramAllocationFailure("bound MXM column view differs from saved Plan at "+node.name);
          } else if (contract=="read_serial_identity" || contract=="read_mirrored_solve_matrix") {
            const auto required=contract=="read_serial_identity"?text(node.in[idx],"kind"):"fp32_quad_planar";
            if (text(home,"kind")!=required || text(home,"hemisphere")!="both" ||
                (contract=="read_mirrored_solve_matrix" && wordPlaneCount(home)!=4) ||
                home.get("storage_offset") || home.get("storage_shape") || home.get("planar_read"))
              throw GraphSramAllocationFailure("planned identity view lost its native layout at "+node.name);
            node.in[idx]=home;
            for (auto &slot:node.inputSlots[idx]) slot.set(home);
            node.stagedInputs[idx]=true;
          } else if (contract=="read_mirrored_product_operand") {
            if (text(home,"kind")!="fp16_pair_planar" || text(home,"hemisphere")!="both" ||
                (idx && overlap(home,node.in[0])))
              throw GraphSramAllocationFailure("incompatible paired MXM input at "+node.name);
            node.in[idx]=home;
            for (auto &slot:node.inputSlots[idx]) slot.set(home);
            node.stagedInputs[idx]=true;
          } else {
            std::string reason;
            auto access=analyzePlanarView(value,home,reason);
            if (!access || text(home,"kind")!=text(node.in[idx],"kind") ||
                fc::analysis::encodePlanarRead(s.b,*access)!=selected->second.relativeWords)
              throw GraphSramAllocationFailure("cannot bind the planned vector word read at "+node.name+": "+reason);
            node.in[idx]=withPlanarRead(home,*access);
            for (auto &slot:node.inputSlots[idx]) slot.set(node.in[idx]);
            node.stagedInputs[idx]=true;
          }
          continue;
        }
        if (mxmWholeLhsReads.count({ni,idx})) {
          std::string reason;
          if (!handlePlanarInput(ni,idx,&reason) || !node.stagedInputs[idx])
            throw GraphSramAllocationFailure("cannot bind the planned whole-word MXM LHS at "+node.name+": "+reason);
          continue;
        }
        if (mxmPartialReads.count({ni,idx})) {
          const Key src{firstRef.node,firstRef.output};
          auto home=cache.at(src);
          const auto planned=constrainedHomes.find(src);
          if (planned==constrainedHomes.end() ||
              (planned->second.first!="token_partition_planar" && planned->second.first!="token_partition_east_first_planar") ||
              planned->second.second!="both" || text(home,"kind")!=planned->second.first || text(home,"hemisphere")!="both")
            throw GraphSramAllocationFailure("cannot bind the preceding FP32 K-tile sum at "+node.name);
          node.in[idx]=home;
          for(auto &slot:node.inputSlots[idx]) slot.set(home);
          node.stagedInputs[idx]=true;
          continue;
        }
        if (auto rhs=mxmRhsReads.find({ni,idx});rhs!=mxmRhsReads.end()) {
          bindMxmRhsSegments(ni,idx,rhs->second);
          continue;
        }
        auto query=flashQueryReaders.find({firstRef.node,firstRef.output});
        if (idx==0 && query!=flashQueryReaders.end() && query->second.count(ni)) {
          if (!planFlashQueryAddresses(ni,idx))
            throw GraphSramAllocationFailure("cannot bind the saved Flash Q channel words on independent queues at "+node.name);
          continue;
        }
        if (auto planned=planarHandoffs.find({ni,idx}); value.dtype=="f32" && planned!=planarHandoffs.end()) {
          const auto home=cache.at(planned->second.source);
          if (text(home,"kind")!="fp32_quad_planar" || text(home,"hemisphere")!="both" ||
              wordPlaneCount(home)!=4 || field(home,"address_stride")!=1 || field(home,"bank_tile_rows") ||
              home.get("storage_shape") || home.get("storage_offset") || home.get("planar_read"))
            throw GraphSramAllocationFailure("cannot bind planned FP32 word view at "+node.name);
          auto p=withPlanarRead(home,planned->second.view);
          node.in[idx]=p;
          for (auto &slot:node.inputSlots[idx]) slot.set(p);
          node.stagedInputs[idx]=true;
          continue;
        }
        if (auto port=independentMatrixPorts.find({ni,idx});port!=independentMatrixPorts.end()) {
          auto home=cache.at(port->second);
          const auto other=independentMatrixPorts.at({ni,1-idx});
          if (text(home,"kind")!="fp32_quad_planar" || text(home,"hemisphere")!="both" ||
              slices(home).size()!=4 || overlap(home,cache.at(other)))
            throw GraphSramAllocationFailure("independent FP32 contraction operands require distinct MEM ICUs at "+node.name);
          node.in[idx]=home;
          for(auto &slot:node.inputSlots[idx]) slot.set(home);
          node.stagedInputs[idx]=true;
          continue;
        }
        if (!idx && node.independentActivationSides) {
          if(!planProjectionNativeAddresses(ni,idx))
            throw GraphSramAllocationFailure("independent MXM side input cannot be staged at "+node.name);
          continue;
        }
        if (stripedProjectionPorts.count({ni,idx})) {
          if (!planProjectionNativeAddresses(ni,idx))
            throw GraphSramAllocationFailure("cannot bind local MXM words and their shared peer replica at "+node.name);
          continue;
        }
        if (repeatedProjectionRows.count({ni,idx})) {
          if (!planProjectionNativeAddresses(ni,idx))
            throw GraphSramAllocationFailure("zero-stride activation row conflicts with the MXM input port at "+node.name);
          continue;
        }
        if (pairedProjectionReads.count({ni,idx})) {
          auto source=cache.at({firstRef.node,firstRef.output});
          const auto ids=slices(source); const I word=firstRef.index/32;
          if (ids.size()!=4 || word<0 || word>1 || text(source,"kind")!="fp16_pair_planar" ||
              text(source,"hemisphere")!="both" || source.get("storage_shape"))
            throw GraphSramAllocationFailure("paired projection word cannot bind at "+node.name);
          auto home=s.change(source,J{{"slices",s.array({ids[2*word],ids[2*word+1]})},
                                      {"instruction_count",value.shape[0]}});
          for (auto &slot:node.inputSlots[idx]) slot.set(home);
          node.in[idx]=home; node.stagedInputs[idx]=true; continue;
        }
        if (auto window=convWindowReads.find({ni,idx}); window!=convWindowReads.end()) {
          auto source=cache.at({firstRef.node,firstRef.output});
          const I block=firstRef.index/32,rows=value.shape[0];
          const bool striped=window->second;
          const auto side=striped ? (block%2 ? "west" : "east") : text(source,"hemisphere");
          if (text(source,"kind")!=(striped ? "fp16_hemisphere_pair_planar" : "fp16_pair_planar") ||
              source.get("storage_shape") || (!striped && side!=text(node.in[idx],"hemisphere")))
            throw GraphSramAllocationFailure("saved Conv window cannot bind the projection drain at "+node.name);
          auto view=s.change(source,J{{"kind","fp16_pair_planar"},{"hemisphere",side},
              {"base_row",field(source,"base_row")+(striped ? block/2 : block)*rows},
              {"instruction_count",value.size()/32}});
          node.in[idx]=view;
          for (auto &slot:node.inputSlots[idx]) slot.set(view);
          node.function->setAttr("ftlpu.depthwise_conv_direct_input",s.b.getBoolAttr(true));
          node.stagedInputs[idx]=true;
          continue;
        }
        if (auto state=stateFeedbackReads.find({ni,idx}); state!=stateFeedbackReads.end()) {
          auto home=cache.at(state->second.source);
          if (state->second.tokenRow) {
            const I width=planner.nodes[firstRef.node].outputs[firstRef.output].shape[1];
            if (text(home,"kind")!="fp32_quad_planar" || text(home,"hemisphere")!="both" ||
                home.get("storage_shape") || home.get("storage_offset"))
              throw GraphSramAllocationFailure("saved coefficient row cannot bind at "+node.name);
            home=s.change(home,J{{"base_row",field(home,"base_row")+firstRef.index/width},{"instruction_count",1}});
          } else if (text(home,"kind")!=text(node.in[idx],"kind") ||
                     text(home,"hemisphere")!=text(node.in[idx],"hemisphere"))
            throw GraphSramAllocationFailure("saved FP32 matrix alias has an incompatible home at "+node.name);
          node.in[idx]=home;
          for (auto &slot:node.inputSlots[idx]) slot.set(home);
          node.stagedInputs[idx]=true;
          continue;
        }
        // A joint pair writes each output word directly into its own mirrored
        // byte pair. A narrow pointwise consumer aliases that pair; neither
        // splitting the matrix nor establishing token ownership needs a copy.
        if(value.shape.size()==2 && value.shape[1]<=32 && !node.inputSlots[idx].empty() &&
            llvm::all_of(node.inputSlots[idx],[](const auto &slot){return llvm::isa<fc::kernel::VectorAluOp>(slot.op);})) {
          auto source=cache.at({firstRef.node,firstRef.output});
          const auto &shape=planner.nodes[firstRef.node].outputs[firstRef.output].shape;
          const auto ids=slices(source);
          const I word=shape.size()==2 && shape[1]>0 ? firstRef.index%shape[1]/32 : -1;
          bool valid=shape.size()==2 && shape[0]==value.shape[0] && shape[1]==64 && ids.size()==4 &&
              text(source,"kind")=="fp16_pair_planar" && text(source,"hemisphere")=="both" &&
              firstRef.index==word*32 && !source.get("storage_shape") && value.dtype=="bf16";
          for(I j=0;valid && j<value.size();++j) {
            const auto ref=value.refs[j];valid=ref.node==firstRef.node && ref.output==firstRef.output &&
                ref.index==(j/value.shape[1])*64+word*32+j%value.shape[1];
          }
          if(valid) {
            auto home=s.change(source,J{{"slices",s.array({ids[2*word],ids[2*word+1]})},{"instruction_count",value.shape[0]}});
            node.in[idx]=home;for(auto &slot:node.inputSlots[idx])slot.set(home);
            node.stagedInputs[idx]=true;continue;
          }
        }
        // Shared-weight contractions may use the same native D in two ops.
        // Alias all operand slots together; a second use is not a layout copy.
        if(text(node.in[idx],"kind")=="token_partition_east_first_planar" &&
           !node.inputSlots[idx].empty() && llvm::all_of(node.inputSlots[idx],[](const auto &slot) {
             auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
             return op && (op.getKind()=="head_matmul" || op.getKind()=="head_cross_product");
           })) {
          auto home=cache.at({firstRef.node,firstRef.output});
          bool identity=text(home,"kind")=="token_partition_east_first_planar" &&
              planner.nodes[firstRef.node].outputs[firstRef.output].shape==value.shape;
          for(I j=0;identity && j<value.size();++j)
            identity=value.refs[j].node==firstRef.node && value.refs[j].output==firstRef.output && value.refs[j].index==j;
          if(identity) {
            node.in[idx]=home;for(auto &slot:node.inputSlots[idx])slot.set(home);
            node.stagedInputs[idx]=true;continue;
          }
        }
        if(node.inputSlots[idx].size()==1) {
          auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(node.inputSlots[idx][0].op);
          if(op && idx==0 && op.getKind()=="head_matmul") {
            auto home=cache.at({firstRef.node,firstRef.output});
            if(home.get("mxm_lhs_head_rows")) {
              node.in[idx]=home;node.inputSlots[idx][0].set(home);
              node.stagedInputs[idx]=true;continue;
            }
          }
          if(op && idx==2 && node.in.size()==3 && op.getRhs()==node.function.getArgument(idx)) {
            auto product=op.getLhs().getDefiningOp<fc::kernel::VectorAluOp>();
            const auto fullMirrored=[](mlir::DictionaryAttr p) {
              return text(p,"hemisphere")=="both" &&
                  (p.get("mxm_lhs_head_rows") || (text(p,"kind")=="fp16_pair_planar" && slices(p).size()==2) ||
                   (text(p,"kind")=="fp32_quad_planar" && slices(p).size()==4));
            };
            // With full matrix operands on both sides, choose their logical
            // half to match the prior sum already resident on each side.
            // Otherwise retain the normal full-quad staging fallback.
            if(isNativeMatmulAdd(product,op) && product.getLhs()==node.function.getArgument(0) &&
               product.getRhs()==node.function.getArgument(1) &&
               fullMirrored(node.in[0]) && fullMirrored(node.in[1])) {
              auto home=cache.at({firstRef.node,firstRef.output});
              const auto kind=text(home,"kind");
              bool identity=value.dtype=="f32" && slices(home).size()==4 &&
                  text(home,"hemisphere")=="both" && !home.get("storage_shape") &&
                  (kind=="token_partition_planar" || kind=="token_partition_east_first_planar") &&
                  planner.nodes[firstRef.node].outputs[firstRef.output].shape==value.shape;
              for(I j=0;identity && j<value.size();++j)
                identity=value.refs[j].node==firstRef.node && value.refs[j].output==firstRef.output && value.refs[j].index==j;
              if(identity) {
                node.in[idx]=home;node.inputSlots[idx][0].set(home);node.stagedInputs[idx]=true;continue;
              }
            }
          }
          if(op && ((op.getKind()=="unit_lower_solve" || op.getKind()=="unit_lower_solve_blocked") || op.getKind()=="head_scale" || op.getKind()=="unit_lower_inverse" || op.getKind()=="head_matmul" || op.getKind()=="head_cross_product")) {
            if(op.getKind()=="head_scale" && idx==0) {
              llvm::SmallVector<mlir::Attribute> words;
              for(I at=0;at<value.size();at+=32) {
                const auto ref=value.refs[at];auto home=cache.at({ref.node,ref.output});
                const auto shape=planner.nodes[ref.node].outputs[ref.output].shape;
                const auto ids=slices(home);const I token=ref.index/shape[1],col=ref.index%shape[1];
                for(I lane=0;lane<32;++lane) {
                  auto q=value.refs[at+lane];
                  if(q.node!=ref.node || q.output!=ref.output || q.index!=ref.index+lane)
                    throw std::runtime_error("head_scale requires contiguous feature vectors");
                }
                I address=0;
                if(text(home,"kind")=="fp16_mxm_distributed_16" && ids.size()==16) {
                  address=((token/32)*(shape[1]/32)+col/32)*4+(token%32)/8;
                  home=s.change(home,J{{"kind","fp16_pair_planar"},{"slices",s.array({ids[2*(token%8)],ids[2*(token%8)+1]})}});
                } else if(text(home,"kind")=="fp16_pair_planar" && ids.size()==2) address=(col/32)*shape[0]+token;
                else throw std::runtime_error("head_scale requires a native planar/distributed value producer");
                words.push_back(s.b.getDictionaryAttr({s.b.getNamedAttr("placement",home),s.b.getNamedAttr("address",s.b.getI64IntegerAttr(field(home,"base_row")+address))}));
              }
              op->setAttr("solve.value_words",s.b.getArrayAttr(words));node.stagedInputs[idx]=true;continue;
            }
            bool identity=planner.nodes[firstRef.node].outputs[firstRef.output].shape==value.shape;
            for(I j=0;identity && j<value.size();++j) identity=value.refs[j].node==firstRef.node && value.refs[j].output==firstRef.output && value.refs[j].index==j;
            if(identity) {
              auto home=cache.at({firstRef.node,firstRef.output});
              const auto kind=text(home,"kind");
              const bool mxmSolve=op.getKind()=="unit_lower_inverse" || op.getKind()=="head_matmul";
              const auto required=op.getKind()=="unit_lower_inverse"?"token_partition_east_first_planar":"token_partition_planar";
              bool matchingMatmulHomes=false;
              const auto mirroredBf16=[](mlir::DictionaryAttr p) {
                return text(p,"kind")=="fp16_pair_planar" && text(p,"hemisphere")=="both" && slices(p).size()==2;
              };
              if(op.getKind()=="head_matmul" && idx<2 && node.inputs.size()>=2 &&
                 (kind=="token_partition_east_first_planar" || kind=="fp32_quad_planar" || mirroredBf16(home)) && !node.inputs[1-idx].refs.empty()) {
                const auto other=node.inputs[1-idx].refs.front();
                const auto found=cache.find({other.node,other.output});
                matchingMatmulHomes=found!=cache.end() &&
                    (text(found->second,"kind")=="token_partition_east_first_planar" ||
                     text(found->second,"kind")=="fp32_quad_planar" || mirroredBf16(found->second) ||
                     found->second.get("mxm_lhs_head_rows"));
                const auto &otherValue=node.inputs[1-idx];
                matchingMatmulHomes &= planner.nodes[other.node].outputs[other.output].shape==otherValue.shape;
                for(I j=0;matchingMatmulHomes && j<otherValue.size();++j)
                  matchingMatmulHomes=otherValue.refs[j].node==other.node &&
                      otherValue.refs[j].output==other.output && otherValue.refs[j].index==j;
              }
              if((kind=="fp32_quad_planar" && op.getKind()!="head_matmul") || (op.getKind()=="head_cross_product" && kind=="token_partition_east_first_planar") || matchingMatmulHomes || (mxmSolve ? kind==required :
                  (kind=="token_partition_east_first_planar" || kind=="token_partition_planar"))) {
                node.in[idx]=home;node.inputSlots[idx][0].set(home);node.stagedInputs[idx]=true;continue;
              }
            }
          }
        }

        if(idx<=1 && !node.inputSlots[idx].empty() &&
            llvm::all_of(node.inputSlots[idx],[](const auto &slot) {
                auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
                return op && (op.getKind()=="weighted_gram" || op.getKind()=="cross_gram" || op.getKind()=="head_last_row_scale_transpose");
            })) {
          auto source=cache.at({firstRef.node,firstRef.output});
          const auto &shape=planner.nodes[firstRef.node].outputs[firstRef.output].shape;
          bool identity=value.size()==product(shape) && firstRef.index==0;
          for(I j=0;identity && j<value.size();++j)
            identity=value.refs[j].node==firstRef.node && value.refs[j].output==firstRef.output && value.refs[j].index==j;
          if(identity && text(source,"kind")=="fp16_mxm_distributed_16" && slices(source).size()==16 &&
              llvm::isa<fc::tensor::L2NormTaskOp>(planner.nodes[firstRef.node].outputSlots[firstRef.output].op)) {
            node.in[idx]=source;
            for(auto &slot:node.inputSlots[idx]) slot.set(source);
            node.stagedInputs[idx]=true;
            // This consumer reads alternating native L2 heads on their home
            // hemisphere. Do not mirror the producer merely for this edge.
            bool partitionConsumers=true;
            for(auto &consumer:planner.nodes) for(I operand=0;operand<I(consumer.inputs.size());++operand) {
              const bool uses=llvm::any_of(consumer.inputs[operand].refs,[&](const Ref &ref) {
                return ref.node==firstRef.node && ref.output==firstRef.output;
              });
              if(!uses)continue;
              partitionConsumers &= operand<=1 && I(consumer.inputSlots.size())>operand && !consumer.inputSlots[operand].empty() &&
                  llvm::all_of(consumer.inputSlots[operand],[](const auto &slot) {
                    auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
                    return op && (op.getKind()=="weighted_gram" || op.getKind()=="cross_gram" || op.getKind()=="head_last_row_scale_transpose");
                  });
            }
            if(partitionConsumers)
              planner.nodes[firstRef.node].function->setAttr("ftlpu.l2_native_partition_output",s.b.getUnitAttr());
            continue;
          }
        }
        // Publish the two native operands atomically. A partial word plan
        // would skip staging one operand while the other still needs the
        // ordinary path, leaving the native SiLU emitter without an input.
        if(node.function->hasAttr("ftlpu.native_silu_multiply") && node.inputs.size()==2) {
          struct WordPlan {
            llvm::SmallVector<mlir::Attribute> words;
            V rowSides,rowIndices;
          } plans[2];
          bool valid=true;
          for(I operand=0;valid && operand<2;++operand) {
            const auto &input=node.inputs[operand];auto &plan=plans[operand];
            valid=!input.external() && input.dtype=="bf16" && input.shape.size()==2 &&
                input.shape==node.inputs[0].shape && input.shape[0]%2==0 && input.shape[1]%32==0 &&
                I(input.refs.size())==input.size();
            if(!valid)break;
            I localRows[2]={0,0};const I rows=input.shape[0],blocks=input.shape[1]/32;
            for(I block=0;valid && block<blocks;++block) for(I row=0;valid && row<rows;++row) {
              const I at=row*input.shape[1]+block*32;
              const auto ref=input.refs[at];auto p=cache.at({ref.node,ref.output});
              const auto &shape=planner.nodes[ref.node].outputs[ref.output].shape;
              valid=shape.size()==2 && shape[1]%32==0 && ref.index%32==0 && slices(p).size()==2 && !p.get("storage_shape");
              for(I lane=0;valid && lane<32;++lane) {
                const auto r=input.refs[at+lane];
                valid=r.node==ref.node && r.output==ref.output && r.index==ref.index+lane;
              }
              if(!valid)break;
              I side=0,address=0;
              if(text(p,"kind")=="fp16_hemisphere_pair_planar") {
                const I col=ref.index%shape[1];side=col/32%2;
                address=field(p,"base_row")+(col/64)*shape[0]+ref.index/shape[1];
              } else if(text(p,"kind")=="token_partition_planar" && p.get("partition_row_sides")) {
                const I logicalRow=ref.index/shape[1];
                side=llvm::cast<mlir::IntegerAttr>(p.getAs<mlir::ArrayAttr>("partition_row_sides")[logicalRow]).getInt();
                const I local=llvm::cast<mlir::IntegerAttr>(p.getAs<mlir::ArrayAttr>("partition_row_indices")[logicalRow]).getInt();
                address=field(p,"base_row")+(ref.index%shape[1]/32)*field(p,"partition_storage_rows")+local;
              } else {valid=false;break;}
              if(side<0 || side>1 || (block>0 && plan.rowSides[row]!=1-side)) {valid=false;break;}
              p=s.change(p,J{{"kind","fp16_pair_planar"},{"hemisphere",side?"west":"east"}});
              plan.words.push_back(s.b.getDictionaryAttr({s.b.getNamedAttr("placement",p),s.b.getNamedAttr("address",s.b.getI64IntegerAttr(address))}));
              if(block==0) {plan.rowSides.push_back(1-side);plan.rowIndices.push_back(localRows[side]++);}
            }
            valid &= localRows[0]==rows/2 && localRows[1]==rows/2;
          }
          valid &= plans[0].rowSides==plans[1].rowSides && plans[0].rowIndices==plans[1].rowIndices &&
              plans[0].words.size()==plans[1].words.size();
          if(valid) {
            for(I operand=0;operand<2;++operand) {
              node.function->setAttr("native_pointwise_words_"+std::to_string(operand),s.b.getArrayAttr(plans[operand].words));
              node.stagedInputs[operand]=true;
            }
            node.out[0]=s.change(node.out[0],J{{"kind","token_partition_planar"},{"hemisphere","both"},
                {"partition_row_sides",s.array(plans[0].rowSides)},{"partition_row_indices",s.array(plans[0].rowIndices)},
                {"partition_storage_rows",node.inputs[0].shape[0]/2}});
            continue;
          }
        }
        // A row-wise scalar broadcast can retain a compact table of vectors:
        // repeat a packed coefficient word 32 times through the wide SXM.
        // The consumer repeats table addresses instead of expanding to state size.
        if(value.shape.size()==2 && value.shape[1]%32==0 && !node.inputSlots[idx].empty() &&
            node.function->hasAttr("ftlpu.vector_bf16_spill") &&
            llvm::all_of(node.inputSlots[idx],[](const auto &slot){return llvm::isa<fc::kernel::VectorAluOp>(slot.op);}) &&
            (*node.module)->getAttrOfType<mlir::BoolAttr>("ftlpu.sxm_wide")) {
          const Key sourceKey{firstRef.node,firstRef.output};
          const auto &sourceTensor=planner.nodes[firstRef.node].outputs[firstRef.output];
          auto source=cache.at(sourceKey);
          const I heads=sourceTensor.shape.back(), width=value.shape[1];
          std::optional<fc::plan::ScalarBroadcastRows> rows;
          auto saved=plannedScalarTables.find({ni,idx});
          if(saved!=plannedScalarTables.end()) {
            auto g=saved->second;
            rows=fc::plan::ScalarBroadcastRows{field(g,"source_row",-1),field(g,"head_base",-1),
                field(g,"row_repeat",0),field(g,"head_stride",0),true};
          } else if(sourceTensor.shape.size()==2 && value.dtype=="f32") {
            rows=fc::plan::scalarBroadcastRows(value.refs,value.shape[0],width,sourceTensor.shape[0],heads,32);
          }
          const bool canBind=text(source,"kind")=="fp32_quad_planar" && text(source,"hemisphere")=="both" &&
              !source.get("storage_shape") && !source.get("storage_offset");
          if(saved!=plannedScalarTables.end() && !canBind)
            throw GraphSramAllocationFailure("cannot bind planned wide scalar table at "+node.name);
          if(rows && rows->singleTable && canBind) {
            const I repeat=rows->repeat,headBase=rows->headBase,headStride=rows->stride;
            const BroadcastKey tableKey{firstRef.node,firstRef.output,rows->sourceRow};
            if(!wideBroadcastHomes.count(tableKey)) {
              Tensor table=sourceTensor;table.shape={heads,32};
              const Key reservation{-5,I(wideBroadcastHomes.size())};last[reservation]=last[sourceKey];
              wideBroadcastHomes[tableKey]=allocate(reservation,table,"both",1);
            }
            auto home=s.change(wideBroadcastHomes.at(tableKey),J{{"broadcast_row_repeat",repeat},
                {"broadcast_head_base",headBase},{"broadcast_head_stride",headStride}});
            node.in[idx]=home;
            for(auto &slot:node.inputSlots[idx]) slot.set(home);
            node.stagedInputs[idx]=true;
            wideBroadcastOperands[{ni,idx}]=tableKey;
            continue;
          }
        }
        // A single packed row of a mirrored pointwise producer is already a
        // complete vector operand. Preserve its address instead of copying a
        // token view into the consumer's provisional activation allocation.
        if (value.shape.size()==2 && value.shape[0]==1 && value.shape[1]<=32 &&
            !node.inputSlots[idx].empty() &&
            llvm::all_of(node.inputSlots[idx],[&](const auto &slot){
              return (node.function->hasAttr("ftlpu.vector_bf16_spill") &&
                      llvm::isa<fc::kernel::VectorAluOp>(slot.op)) ||
                  ((idx==1 || idx==4) && llvm::isa<fc::kernel::ScaledMatvecOp>(slot.op));
            })) {
          auto source=cache.at({firstRef.node,firstRef.output});
          const auto &shape=planner.nodes[firstRef.node].outputs[firstRef.output].shape;
          const auto kind=text(source,"kind");
          bool valid=shape.size()==2 && shape[1]==value.shape[1] &&
              firstRef.index%shape[1]==0 && text(source,"hemisphere")=="both" &&
              !source.get("storage_shape") && !source.get("storage_offset") &&
              ((value.dtype=="f32" && kind=="fp32_quad_planar" && slices(source).size()==4) ||
               (value.dtype=="bf16" && kind=="fp16_pair_planar" && slices(source).size()==2));
          for(I j=0;valid && j<value.size();++j) {
            const auto r=value.refs[j];
            valid=r.node==firstRef.node && r.output==firstRef.output && r.index==firstRef.index+j;
          }
          if(valid) {
            auto home=s.change(source,J{{"base_row",field(source,"base_row")+firstRef.index/shape[1]},
                {"instruction_count",1}});
            node.in[idx]=home;
            for(auto &slot:node.inputSlots[idx]) slot.set(home);
            node.stagedInputs[idx]=true;
            continue;
          }
        }
        // Decode causal windows are logical views of history and projection
        // words. Describe those homes directly instead of joining a window.
        if (idx==0 && node.function->hasAttr("ftlpu.depthwise_conv_paired") &&
            value.shape.size()==2 && value.shape[0]<=4 &&
            value.shape[1]%32==0 && node.inputSlots[idx].size()==1 &&
            llvm::isa<fc::tensor::DepthwiseConv1DTaskOp>(node.inputSlots[idx][0].op)) {
          llvm::SmallVector<mlir::Attribute> words;
          bool valid=true;
          for(I block=0;valid && block<value.shape[1]/32;++block)
            for(I row=0;valid && row<value.shape[0];++row) {
              I at=row*value.shape[1]+block*32;
              const auto ref=value.refs[at];
              auto p=cache.at({ref.node,ref.output});
              const auto shape=planner.nodes[ref.node].outputs[ref.output].shape;
              const bool paired=text(p,"kind")=="fp16_hemisphere_pair_planar";
              valid=shape.size()==2 && !p.get("storage_shape") &&
                  (paired || text(p,"kind")=="fp16_pair_planar") &&
                  ref.index%shape[1]%32==0;
              for(I lane=0;valid && lane<32;++lane) {
                const auto r=value.refs[at+lane];
                valid=r.node==ref.node && r.output==ref.output && r.index==ref.index+lane;
              }
              if(!valid) break;
              if(paired) p=s.change(p,J{{"hemisphere",ref.index%shape[1]/32%2?"west":"east"}});
              const I address=ref.index%shape[1]/(paired?64:32)*shape[0]+ref.index/shape[1];
              words.push_back(s.b.getDictionaryAttr({s.b.getNamedAttr("placement",p),
                  s.b.getNamedAttr("row",s.b.getI64IntegerAttr(address))}));
            }
          if(valid) {
            // Native words may live on either hemisphere. The emitter stages
            // opposite-side words into a real local window before the MAC
            // phase. Allocate that window even though no generic graph copy
            // is needed; a standalone slice preference is not physical SRAM.
            std::vector<mlir::DictionaryAttr> busy=node.workspaces;
            for(I other=1;other<I(node.in.size());++other)busy.push_back(node.in[other]);
            for(const auto& word:words) {
              auto p=llvm::cast<mlir::DictionaryAttr>(word).getAs<mlir::DictionaryAttr>("placement");
              if(!llvm::is_contained(busy,p))busy.push_back(p);
            }
            const Key staging{ni,-idx-1};last[staging]=ni;
            auto home=allocate(staging,value,text(node.in[idx],"hemisphere"),true,node.in[idx],busy);
            node.in[idx]=home;
            for(auto &slot:node.inputSlots[idx])slot.set(home);
            node.inputSlots[idx][0].op->setAttr("native_window_words",s.b.getArrayAttr(words));
            node.stagedInputs[idx]=true;
            continue;
          }
        }
        // Packed beta/decay rows live on their producer's token hemisphere.
        // Broadcast locally through SXM; VXM can select that hemisphere for
        // its RHS while the recurrent state remains in its retained home.
        if (node.recurrent && text(node.in[idx],"hemisphere") != "both" && (idx == 3 || idx == 4)) {
          auto source = cache.at({firstRef.node, firstRef.output});
          const auto &shape = planner.nodes[firstRef.node].outputs[firstRef.output].shape;
          std::string hemisphere = text(source,"hemisphere");
          if (text(source,"kind") == "token_partition_planar")
            hemisphere = firstRef.index / shape[1] < (shape[0]+1)/2 ? "west" : "east";
          if (hemisphere != "both") {
            node.in[idx] = s.change(node.in[idx], J{{"hemisphere",hemisphere}});
            for (auto &slot : node.inputSlots[idx]) slot.set(node.in[idx]);
          }
        }

        // A grouped last-axis reduction may view columns from several native
        // distributed producers. Describe those columns before scheduling;
        // the L2 emitter transposes each group directly from its producer.
        const auto planarNorm = [&]() {
          if(node.inputSlots[idx].empty())return false;
          auto config=node.inputSlots[idx][0].op->getAttrOfType<mlir::DictionaryAttr>("config");
          auto flag=config?config.getAs<mlir::BoolAttr>("planar_streaming"):mlir::BoolAttr{};
          return flag && flag.getValue();
        }();
        if (idx == 0 && node.inputSlots[idx].size() == 1 && (!planarNorm || node.localNormalizationRows) &&
            llvm::isa<fc::tensor::L2NormTaskOp,fc::tensor::RmsNormTaskOp>(node.inputSlots[idx][0].op)) {
          // Wide SXM accepts row vectors directly from a planar producer.
          // Describe the logical view rather than materializing distributed16
          // (including duplicated padding heads) before the transpose.
          const auto widePolicy=(*node.module)->getAttrOfType<mlir::BoolAttr>("ftlpu.sxm_wide");
          bool planar=widePolicy && widePolicy.getValue() && value.shape[0]==32
              && value.shape[1]%32==0;
          llvm::SmallVector<mlir::Attribute> words;
          for(I i=0;planar && i<value.size();i+=32) {
            const auto ref=value.refs[i];auto p=cache.at({ref.node,ref.output});
            const auto &shape=planner.nodes[ref.node].outputs[ref.output].shape;
            I storageRows=shape[0],storageRow=ref.index/shape[1];
            // A semantic FP32 -> BF16 truncating view aliases the upper
            // two byte planes. Readout is already mirrored on both fabrics;
            // assign complete heads to each side without moving the data.
            if(value.dtype=="bf16" && planner.nodes[ref.node].outputs[ref.output].dtype=="f32"
                && (text(p,"kind")=="fp32_quad_planar" || text(p,"kind")=="token_partition_planar"
                    || text(p,"kind")=="token_partition_east_first_planar") && slices(p).size()==4) {
              const auto ids=slices(p);
              auto side=text(p,"hemisphere")=="both"
                  ? (ref.index/shape[1]<shape[0]/2?"west":"east") : text(p,"hemisphere");
              if(text(p,"kind")!="fp32_quad_planar") {
                storageRows=(shape[0]+1)/2;
                if(text(p,"kind")=="token_partition_east_first_planar")side=storageRow<storageRows?"east":"west";
                storageRow%=storageRows;
              }
              p=s.change(p,J{{"kind","fp16_pair_planar"},{"slices",s.array({ids[2],ids[3]})},
                  {"hemisphere",side}});
            }
            // Mirrored BF16 readouts already contain each complete row on
            // both fabrics. Alternate reduction rows between them; the norm
            // result naturally leaves on the opposite fabric. No copy is
            // needed to establish the paired-head ownership.
            if(value.dtype=="bf16" && text(p,"kind")=="fp16_pair_planar"
                && text(p,"hemisphere")=="both" && slices(p).size()==2)
              p=s.change(p,J{{"hemisphere",(i/value.shape[1])%2?"east":"west"}});
            planar=shape.size()==2 && shape[1]%32==0 && ref.index%32==0
                && text(p,"kind")=="fp16_pair_planar" && !p.get("storage_shape")
                && slices(p).size()==2;
            if(planar && node.localNormalizationRows) {
              for(I id:slices(p))
                planar &= s.target.transport_latency(fc::target::StreamEndpoint::Mem,
                    fc::target::StreamEndpoint::SxmInput,fc::target::StreamDirection::East,id).has_value();
              planar &= llvm::none_of(node.workspaces,[&](auto scratch){return overlap(scratch,p);});
              if(!planar)node.accessPlans.push_back(J{{"input",idx},{"decision","materialize"},
                  {"reason","producer_queue_cannot_feed_sxm_concurrently_with_replay"}});
            }
            // Single-vector BF16 rows retain the generic reduction schedule:
            // its accumulator drain does not use this multi-vector feedback.
            if(value.shape[1]==32 && planner.nodes[ref.node].outputs[ref.output].dtype=="bf16")
              planar=false;
            for(I j=0;planar && j<32;++j) {
              auto r=value.refs[i+j];planar=r.node==ref.node && r.output==ref.output && r.index==ref.index+j;
            }
            if(planar) {
              mlir::NamedAttrList d;d.set("placement",p);
              d.set("address",s.b.getI64IntegerAttr(field(p,"base_row")+
                  (ref.index%shape[1]/32)*storageRows+storageRow));
              words.push_back(d.getDictionary(&s.context));
            }
          }
          if(!planar && node.localNormalizationRows)
            throw NormalizationHandoffRetry(node.name+": planned source words cannot feed the local SXM/replay queues");
          if(planar && node.localNormalizationRows) {
            const I blocks=value.shape[1]/32;
            std::set<std::string> sides;
            for(I row=0;planar && row<32;++row) {
              auto side=[&](I b) {
                auto w=llvm::cast<mlir::DictionaryAttr>(words[row*blocks+b]);
                return text(w.getAs<mlir::DictionaryAttr>("placement"),"hemisphere");
              };
              const auto owner=side(0);sides.insert(owner);
              for(I b=1;b<blocks;++b)planar &= side(b)==owner;
            }
            planar &= sides.size()==2;
            // A tile with a single fabric owner or split heads uses the legal
            // original mirrored ingress, retaining the logical channel view.
            if(!planar)throw NormalizationHandoffRetry(node.name+
                ": planned reduction tile does not have two local row groups");
          }
          if(planar) {
            node.inputSlots[idx][0].op->setAttr("native_planar_words",s.b.getArrayAttr(words));
            if(!node.localNormalizationRows)node.out[0]=s.change(node.out[0],J{{"kind","fp16_pair_planar"},
                {"slices",s.array(range(2,s.linkerScratchSlice()))},{"hemisphere","west"},
                {"instruction_count",value.size()/32}});
            const auto partition=(*node.module)->getAttrOfType<mlir::BoolAttr>("ftlpu.l2_head_partition");
            if(localNormResults.count({ni,0}) || (partition && partition.getValue())) {
              const I blocks=value.shape[1]/32;
              V heads[2],rowSides,rowIndices;
              for(I row=0;row<32;++row) {
                const auto p=llvm::cast<mlir::DictionaryAttr>(words[row*blocks]).getAs<mlir::DictionaryAttr>("placement");
                const I side=text(p,"hemisphere")=="west"?1:0;
                for(I b=1;b<blocks;++b)
                  if(text(llvm::cast<mlir::DictionaryAttr>(words[row*blocks+b]).getAs<mlir::DictionaryAttr>("placement"),"hemisphere")!=text(p,"hemisphere"))
                    throw std::runtime_error("decode L2 head spans hemispheres after producer partition");
                I local=0;
                for(;local<I(heads[side].size());++local) {
                  bool same=true;
                  for(I b=0;b<blocks;++b) same &= words[row*blocks+b]==words[heads[side][local]*blocks+b];
                  if(same) break;
                }
                if(local==I(heads[side].size())) heads[side].push_back(row);
                // Fixed VXM outputs leave on the opposite fabric. Retain that
                // native home rather than copying normalized heads back.
                rowSides.push_back(1-side);rowIndices.push_back(local);
              }
              llvm::SmallVector<mlir::Attribute> paired;
              for(I side=0;side<2;++side) {
                if(heads[side].empty()) throw std::runtime_error("decode head partition needs heads on both fabrics");
                for(I row=0;row<32;++row) for(I b=0;b<blocks;++b)
                  paired.push_back(words[heads[side][std::min<I>(row,heads[side].size()-1)]*blocks+b]);
              }
              node.inputSlots[idx][0].op->setAttr("native_partitioned_planar_words",s.b.getArrayAttr(paired));
              node.out[0]=s.change(node.out[0],J{{"kind","token_partition_planar"},{"hemisphere","both"},
                  {"partition_row_sides",s.array(rowSides)},{"partition_row_indices",s.array(rowIndices)},
                  {"partition_storage_rows",32}});
            }
            if(node.localNormalizationRows)node.accessPlans.push_back(J{{"input",idx},
                 {"decision","direct_partitioned_normalization"},{"logical_words",value.size()/32}});
            node.stagedInputs[idx]=true;continue;
          }
          if(llvm::isa<fc::tensor::RmsNormTaskOp>(node.inputSlots[idx][0].op)) continue;
          const auto &firstShape = planner.nodes[firstRef.node].outputs[firstRef.output].shape;
          I tokens = firstShape[0];
          const I width = value.shape[1];
          // A consumer may normalize one aligned token chunk of a larger
          // Conv producer. Infer the logical head stride from its view;
          // producer row count is not the consumer's token count.
          for (I row=1; row<value.shape[0]; ++row) {
            const auto ref=value.refs[row*width];
            if(ref.node==firstRef.node && ref.output==firstRef.output &&
                ref.index==firstRef.index+firstShape[1] && value.shape[0]%row==0) {
              tokens=value.shape[0]/row; break;
            }
          }
          const I groups = tokens ? value.shape[0] / tokens : 0;
          bool compatible = tokens > 0 && tokens % 32 == 0 && width % 32 == 0 &&
              groups > 1 && value.shape[0] == tokens * groups;
          llvm::SmallVector<mlir::Attribute> sources;
          for (I g = 0; compatible && g < groups; ++g) {
            auto ref = value.refs[g * width];
            auto src = cache.at({ref.node, ref.output});
            const auto &shape = planner.nodes[ref.node].outputs[ref.output].shape;
            I column = ref.index % shape[1], firstToken = ref.index / shape[1];
            compatible = shape.size() == 2 && firstToken%32==0 && shape[0] >= firstToken+tokens &&
                column % 32 == 0 && column + width <= shape[1] &&
                text(src, "kind") == "fp16_mxm_distributed_16" &&
                !src.get("storage_shape") && slices(src).size() == 16;
            for (I t = 0; compatible && t < tokens; ++t)
              for (I f = 0; compatible && f < width; ++f) {
                auto r = value.refs[(t * groups + g) * width + f];
                compatible = r.node == ref.node && r.output == ref.output &&
                    r.index == (firstToken+t) * shape[1] + column + f;
              }
            if (compatible) {
              mlir::NamedAttrList descriptor;
              descriptor.set("placement", s.change(src,J{{"base_row",
                  field(src,"base_row")+(firstToken/32)*(shape[1]/8)}}));
              descriptor.set("column", s.b.getI64IntegerAttr(column));
              descriptor.set("columns", s.b.getI64IntegerAttr(shape[1]));
              sources.push_back(descriptor.getDictionary(&s.context));
            }
          }
          if (!compatible && tokens > 0 && tokens % 32 == 0 && width % 32 == 0
              && groups > 1 && value.shape[0] == tokens * groups) {
            // A head may span native words on both hemispheres. Describe each
            // word to the transpose itself instead of copying the full head.
            compatible = true; sources.clear();
            for (I g = 0; compatible && g < groups; ++g) {
              llvm::SmallVector<mlir::Attribute> chunks;
              for (I c = 0; compatible && c < width; c += 32) {
                const auto ref = value.refs[g * width + c];
                auto src = cache.at({ref.node, ref.output});
                const auto &shape = planner.nodes[ref.node].outputs[ref.output].shape;
                const I column = ref.index%shape[1], firstToken=ref.index/shape[1];
                compatible = shape.size() == 2 && firstToken%32==0 && shape[0]>=firstToken+tokens && column % 32 == 0
                    && column + 32 <= shape[1] && text(src,"kind") == "fp16_mxm_distributed_16"
                    && !src.get("storage_shape") && slices(src).size() == 16;
                for (I t = 0; compatible && t < tokens; ++t)
                  for (I f = 0; compatible && f < 32; ++f) {
                    const auto r = value.refs[(t * groups + g) * width + c + f];
                    compatible = r.node == ref.node && r.output == ref.output
                        && r.index == (firstToken+t) * shape[1] + column + f;
                  }
                mlir::NamedAttrList d;
                d.set("placement",s.change(src,J{{"base_row",
                    field(src,"base_row")+(firstToken/32)*(shape[1]/8)}})); d.set("column",s.b.getI64IntegerAttr(column));
                d.set("columns",s.b.getI64IntegerAttr(shape[1]));
                chunks.push_back(d.getDictionary(&s.context));
              }
              mlir::NamedAttrList d; d.set("chunks",s.b.getArrayAttr(chunks));
              sources.push_back(d.getDictionary(&s.context));
            }
          }
          if (compatible) {
            auto *owner = node.inputSlots[idx][0].op;
            owner->setAttr("native_input_groups", s.b.getArrayAttr(sources));
            owner->setAttr("native_input_rows", s.b.getI64IntegerAttr(tokens));
            node.stagedInputs[idx] = true;
            continue;
          }
        }
        // A packed pointwise consumer can read a column-word view of a
        // paired projection directly, including a partially occupied word.
        // Keep logical head count unchanged; padding lanes are independent.
        const auto firstPlacement = cache.at({firstRef.node, firstRef.output});
        const auto &producerShape = planner.nodes[firstRef.node].outputs[firstRef.output].shape;
        // A channel block of a planar causal window occupies consecutive
        // vector words. Rebind its base address instead of staging a second
        // window before every Conv group. Preserve the selected hemisphere.
        if (idx == 0 && node.inputSlots[idx].size() == 1
            && llvm::isa<fc::tensor::DepthwiseConv1DTaskOp>(node.inputSlots[idx][0].op)
            && text(firstPlacement,"kind") == "fp16_pair_planar"
            && text(firstPlacement,"hemisphere") == text(node.in[idx],"hemisphere")
            && !firstPlacement.get("storage_shape")
            && producerShape.size() == 2 && value.shape.size() == 2
            && value.shape[0] == producerShape[0]
            && firstRef.index % 32 == 0 && firstRef.index < producerShape[1]
            && value.shape[1] % 32 == 0) {
          bool contiguous = true;
          for (I j=0; contiguous && j<value.size(); ++j) {
            const auto ref=value.refs[j];
            contiguous = ref.node==firstRef.node && ref.output==firstRef.output
                && ref.index==firstRef.index+(j/value.shape[1])*producerShape[1]+j%value.shape[1];
          }
          if (contiguous) {
            auto p=s.change(firstPlacement,J{
                {"base_row",field(firstPlacement,"base_row")+(firstRef.index/32)*producerShape[0]},
                {"instruction_count",value.size()/32}});
            node.in[idx]=p;node.inputSlots[idx][0].set(p);
            node.function->setAttr("ftlpu.depthwise_conv_direct_input",s.b.getBoolAttr(true));
            node.stagedInputs[idx]=true;
            continue;
          }
        }
        if (idx == 0 && node.inputSlots[idx].size() == 1
            && llvm::isa<fc::tensor::DepthwiseConv1DTaskOp>(node.inputSlots[idx][0].op)
            && text(firstPlacement, "kind") == "fp16_hemisphere_pair_planar"
            && !firstPlacement.get("storage_shape") && slices(firstPlacement).size() == 2
            && producerShape.size() == 2 && value.shape.size() == 2
            && firstRef.index % 32 == 0 && value.shape[1] % 32 == 0) {
          const I col = firstRef.index % producerShape[1];
          bool affine = firstRef.index / producerShape[1] == 0 && value.shape[0] == producerShape[0];
          for (I j = 0; affine && j < value.size(); ++j) {
            const auto ref = value.refs[j]; const I c = j % value.shape[1];
            affine = ref.node == firstRef.node && ref.output == firstRef.output
                && ref.index == (j / value.shape[1]) * producerShape[1] + col + (c / 32) * 64 + c % 32;
          }
          if (affine) {
            auto p = s.change(firstPlacement, J{{"kind", "fp16_pair_planar"},
                {"hemisphere", (col / 32) % 2 ? "west" : "east"},
                {"base_row", field(firstPlacement,"base_row") + (col / 64) * producerShape[0]},
                {"instruction_count", value.size() / 32}});
            node.in[idx] = p;
            node.inputSlots[idx][0].set(p);
            node.function->setAttr("ftlpu.depthwise_conv_direct_input", s.b.getBoolAttr(true));
            node.stagedInputs[idx] = true;
            continue;
          }
        }
        if (text(firstPlacement,"kind")=="token_partition_planar"
            && node.function->hasAttr("ftlpu.vector_bf16_token_halves")
            && value.shape.size()==2 && value.shape[0]==32 && value.shape[1]<=32
            && producerShape.size()==2 && producerShape[0]==32 && firstRef.index==0
            && !firstPlacement.get("partition_row_sides")) {
          bool direct=true;
          for(I j=0;j<value.size();++j) {
            const auto ref=value.refs[j];
            direct &= ref.node==firstRef.node && ref.output==firstRef.output
                && ref.index==(j/value.shape[1])*producerShape[1]+j%value.shape[1];
          }
          if(direct) {
            node.in[idx]=firstPlacement;
            for(auto &slot:node.inputSlots[idx]) slot.set(firstPlacement);
            node.stagedInputs[idx]=true;
            continue;
          }
        }
        if (text(firstPlacement, "kind") == "token_partition_planar"
            && value.shape.size() == 2 && producerShape.size() == 2
            && value.shape[1] <= s.target.memory().bytes_per_word) {
          const I half = (producerShape[0] + 1) / 2;
          const I row = firstRef.index / producerShape[1], col = firstRef.index % producerShape[1];
          const I side = row >= half, local = row - side * half;
          bool view = col % s.target.memory().bytes_per_word == 0
              && local + value.shape[0] <= half;
          for (I j = 0; view && j < value.size(); ++j) {
            auto ref = value.refs[j];
            view = ref.node == firstRef.node && ref.output == firstRef.output
                && ref.index == firstRef.index + j / value.shape[1] * producerShape[1] + j % value.shape[1];
          }
          if (view && text(node.in[idx], "hemisphere") == (side ? "east" : "west")) {
            auto p = s.change(firstPlacement, J{{"kind", value.dtype == "f32" ? "fp32_quad_planar" : "fp16_pair_planar"},
                {"hemisphere", side ? "east" : "west"},
                {"base_row", field(firstPlacement,"base_row") + col / s.target.memory().bytes_per_word * half + local},
                {"instruction_count", value.shape[0]}});
            node.in[idx] = p;
            for (auto &slot : node.inputSlots[idx]) slot.set(p);
            node.stagedInputs[idx] = true;
            continue;
          }
        }
        const I wordElements = s.target.memory().bytes_per_word;
        if (!node.function->hasAttr("ftlpu.vector_bf16_spill")
            && !node.function->hasAttr("ftlpu.vector_fixed_ports")
            && text(firstPlacement, "kind") == "fp16_hemisphere_pair_planar"
            && text(node.in[idx], "kind") == "fp16_pair_planar"
            && slices(firstPlacement).size() == 2 && !firstPlacement.get("storage_shape")
            && producerShape.size() == 2 && value.shape.size() == 2
            && firstRef.index / producerShape[1] + value.shape[0] <= producerShape[0]
            && value.shape[1] <= wordElements
            && firstRef.index % producerShape[1] % wordElements == 0
            && firstRef.index % producerShape[1] + value.shape[1] <= producerShape[1]
            && (!node.function->hasAttr("ftlpu.vector_token_partition")
                || text(node.in[idx], "hemisphere") ==
                    (firstRef.index % producerShape[1] / wordElements % 2 ? "west" : "east"))
            && !node.inputSlots[idx].empty()
            && llvm::all_of(node.inputSlots[idx], [](const auto &slot) {
                 return llvm::isa<fc::kernel::VectorAluOp>(slot.op);
               })) {
          bool view = true;
          for (I j = 0; view && j < value.size(); ++j) {
            const auto ref = value.refs[j];
            view = ref.node == firstRef.node && ref.output == firstRef.output
                && ref.index == (j / value.shape[1]) * producerShape[1]
                                    + firstRef.index + j % value.shape[1];
          }
          if (view) {
            auto p = s.change(firstPlacement, J{{"kind", "fp16_pair_planar"},
                {"hemisphere", (firstRef.index % producerShape[1] / wordElements) % 2 ? "west" : "east"},
                {"base_row", field(firstPlacement, "base_row")
                    + (firstRef.index % producerShape[1]) / (2 * wordElements) * producerShape[0]
                    + firstRef.index / producerShape[1]},
                {"instruction_count", value.shape[0]}});
            node.in[idx] = p;
            for (auto &slot : node.inputSlots[idx]) slot.set(p);
            // Per-channel constants should enter from the same fabric as
            // the packed projection operand. In particular an opposite-side
            // scalar broadcast must not delay the binary head while raw
            // projection lanes continue through its previous-result SRs.
            for (I ci = 0; ci < I(node.inputs.size()); ++ci) {
              const auto &constant = node.inputs[ci];
              if (!constant.external() || constant.shape != V{1, value.shape[1]}
                  || node.inputSlots[ci].empty() || scalar(node.in[ci])) continue;
              const bool rowOperand = llvm::all_of(node.inputSlots[ci], [&](const auto &slot) {
                auto op = llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
                return op && !op.getUseImmediate()
                    && op.getLhs() == node.function.getArgument(idx)
                    && op.getRhs() == node.function.getArgument(ci);
              });
              if (!rowOperand) continue;
              auto constantPlacement = s.change(node.in[ci], J{{"hemisphere", text(p, "hemisphere")}});
              node.in[ci] = constantPlacement;
              for (auto &slot : node.inputSlots[ci]) slot.set(constantPlacement);
            }
            node.stagedInputs[idx] = true; // already resident in the consumer layout
            continue;
          }
        }
        if(planProjectionNativeAddresses(ni,idx) || planFlashQueryAddresses(ni,idx) ||
           planMxmWeightColumns(ni,idx) || planSegmentedMxmRhs(ni,idx) || handlePlanarInput(ni,idx))continue;
        bool identity = true;
        for (I j = 0; j < value.size(); ++j)
          identity &= value.refs[j].node == firstRef.node &&
                      value.refs[j].output == firstRef.output &&
                      value.refs[j].index == j;
        auto key = Key{firstRef.node, firstRef.output};
        if (!identity ||
            planner.nodes[key.first].outputs[key.second].shape != value.shape)
          continue;
        auto src = cache.at(key), old = node.in[idx];
        if (auto shape = src.getAs<mlir::ArrayAttr>("storage_shape")) {
          V physical;
          for (auto d : shape) physical.push_back(llvm::cast<mlir::IntegerAttr>(d).getInt());
          if (physical != value.shape)
            continue; // The consumer must account for this physical view.
        }
        // A linear MXM consumes a two-slice activation pair, while the
        // preceding feedback RMSNorm produces sixteen distributed slices.
        // Stage that edge in the projection's own closed-form MEM/SR domain
        // instead of materializing it through the generic VXM copy bridge.
        if (text(src, "kind") == "fp16_mxm_distributed_16" &&
            text(old, "kind") == "fp16_pair_planar" &&
            slices(src).size() == 16 && slices(old).size() == 2 &&
            value.shape.size() == 2 && value.shape[0] % 32 == 0 &&
            value.shape[1] % 32 == 0 &&
            node.inputSlots[idx].size() == 1) {
          auto *owner = node.inputSlots[idx][0].op;
          if (auto projection = llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(owner);
              projection && projection.getKind() == "linear") {
            mlir::NamedAttrList plan(projection.getMemoryPlan());
            if (!plan.get("source_input")) {
              plan.set("source_input", src);
              owner->setAttr("memory_plan", plan.getDictionary(owner->getContext()));
              node.stagedInputs[idx] = true;
            }
          }
        }
        if (node.stagedInputs[idx])
          continue;
        // Attention Q/K/V are mathematical ownership layouts, not generic
        // planar matrices. Equal shape and byte-plane count do not imply
        // equal physical token/head order. Keep the consumer transport when
        // a plain producer has not established that storage contract.
        if(old.get("dense_attention_role")!=src.get("dense_attention_role"))
          continue;
        if (text(src, "kind") != text(old, "kind") ||
            text(src, "hemisphere") != text(old, "hemisphere") ||
            slices(src).size() != slices(old).size())
          continue;
        // Conv's mirrored pipeline and RMSNorm's distributed transpose have
        // fixed input/output sides; compatible aliases preserve those sides.
        node.in[idx] = src;
        for (auto &slot : node.inputSlots[idx])
          slot.set(src);
      }
      // Every graph materialization writes a native input role. Plan that
      // destination by its actual copy/alias behavior, independently of the
      // native operator kind. External residency and private native tables
      // participate in the same lifetime check as retained producer outputs.
      bool tightFitVectorPorts=false;
      if(tightFitMemory)node.function.walk([&](fc::kernel::VectorAluOp op) {
        tightFitVectorPorts |= !op.getUseImmediate() && op.getLhs()!=op.getRhs();
      });
      for (I idx = 0; idx < I(node.inputs.size()); ++idx) {
        auto &value = node.inputs[idx];
        auto p = node.in[idx];
        if(idx==0 && node.residentProjectionInput)continue;
        bool tightFitConflict=false;
        // Two stream operands of one ALU issue must use independent MEM
        // queues, including when both inputs alias prior producers. Different
        // addresses on the same slice and bank do not provide a second port.
        for (const auto &slot : node.inputSlots[idx]) {
          auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
          if (!alu || alu.getUseImmediate() || alu.getLhs()==alu.getRhs()) continue;
          auto peer=slot.attr=="ftlpu.vector_lhs_placement" ? alu.getRhs() : alu.getLhs();
          auto arg=llvm::dyn_cast<mlir::BlockArgument>(peer);
          if (arg && arg.getOwner()==&node.function.front() &&
              separatePlanarPorts(node,idx,arg.getArgNumber()) && overlap(p,node.in.at(arg.getArgNumber())))
            tightFitConflict=true;
        }
        // A compact ALU chain streams its ingress while writing the MEM
        // tails of earlier chains. Row-disjoint homes on a private tail's
        // ICU still cannot issue those two domains concurrently.
        if(node.function->hasAttr("ftlpu.vector_register_temporaries"))
          for(auto workspace:node.workspaces)
            if(overlap(p,workspace))tightFitConflict=true;
        if(tightFitVectorPorts) {
          for(I other=0;other<I(node.in.size());++other)
            if(separatePlanarPorts(node,idx,other) && overlap(p,node.in[other]))tightFitConflict=true;
          // Composite vector regions also read private intermediate values.
          // An external operand in a different row of that same queue is
          // still illegal when both operands are issued together.
          for(const auto& slot:node.inputSlots[idx]) {
            auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
            if(!alu || alu.getUseImmediate() || alu.getLhs()==alu.getRhs())continue;
            // A captured peer finishes reading before the streamed chain issues.
            auto peer=slot.attr=="ftlpu.vector_lhs_placement"?alu.getRhs():alu.getLhs();
            if (auto arg=llvm::dyn_cast<mlir::BlockArgument>(peer);
                arg && arg.getOwner()==&node.function.front() &&
                !separatePlanarPorts(node,idx,arg.getArgNumber()))continue;
            auto other=alu->getAttrOfType<mlir::DictionaryAttr>(
                slot.attr=="ftlpu.vector_lhs_placement"
                    ?"ftlpu.vector_rhs_placement":"ftlpu.vector_lhs_placement");
            if(other && overlap(p,slot.reflect(other)))tightFitConflict=true;
          }
        }
        // Native contraction reads K while scaling the matrix with its
        // private broadcast table. Public input aliases must preserve that
        // queue separation even when their SRAM row ranges do not overlap.
        // Phase-zero scale/coefficient ingress is already drained before
        // these reads and does not need a separate table queue here.
        for(const auto& slot:node.inputSlots[idx]) {
          auto contraction=llvm::dyn_cast<fc::kernel::ScaledMatvecOp>(slot.op);
          if(!contraction)continue;
          // Public inputs are materialized before native execution. A later
          // input (notably Q in readout) must survive private table writes
          // from earlier phases, even if its reads never overlap in time.
          for(const char* name:{"scale_table","coefficient_table",
                                "correction_table","correction_table_alt"}) {
            auto workspace=contraction->getAttrOfType<mlir::DictionaryAttr>(name);
            if(!workspace)continue;
            auto other=slot.reflect(workspace);
            if(overlap(p,other) &&
               field(p,"base_row")<field(other,"base_row")+field(other,"instruction_count") &&
               field(other,"base_row")<field(p,"base_row")+field(p,"instruction_count"))
              tightFitConflict=true;
          }
          if(slot.attr!="matrix_placement" && slot.attr!="vector_placement" &&
             slot.attr!="value_placement")continue;
          auto table=contraction->getAttrOfType<mlir::DictionaryAttr>("scale_table");
          if(table && overlap(p,slot.reflect(table)))tightFitConflict=true;
          // The beta capture/epilogue reads its broadcast table while C0
          // is still streaming matrix tiles. Distinct rows on that ICU
          // cannot carry the two simultaneously active read domains.
          auto coefficientTable=contraction->getAttrOfType<mlir::DictionaryAttr>("coefficient_table");
          if(coefficientTable && overlap(p,slot.reflect(coefficientTable)))tightFitConflict=true;
          for(const char* peer:{"matrix_placement","vector_placement","value_placement"})
            if(slot.attr!=peer)
              if(auto other=contraction->getAttrOfType<mlir::DictionaryAttr>(peer);
                  other && overlap(p,slot.reflect(other)))tightFitConflict=true;
        }
        std::vector<mlir::DictionaryAttr> concurrentQueues;
        if(node.projectionVectorMember && node.projectionConvGroup!=ni) {
          reserveProjectionConvQueues(ni,concurrentQueues);
          for(auto queue:concurrentQueues)if(overlap(p,queue))tightFitConflict=true;
        }
        if (tightFitConflict && (localSumRhs.count(ni) || pageSumReads.count({ni,idx,0}) || stripedProjectionPorts.count({ni,idx}) || stateFeedbackReads.count({ni,idx}) || repeatedProjectionRows.count({ni,idx}) ||
                                 convWindowReads.count({ni,idx}) || pairedProjectionReads.count({ni,idx})))
          throw GraphSramAllocationFailure("saved State read overlaps a simultaneous contraction port at "+node.name+" operand "+std::to_string(idx));
        if ((node.stagedInputs[idx] && !tightFitConflict) || (node.recurrent && idx == 5)) continue;
        if (auto paged=p.getAs<mlir::BoolAttr>("paged_weight"); paged && paged.getValue()) continue;
        bool alias = false;
        if (value.external()) {
          // Match the actual external copy branches in prepare()/build().
          // Other native-format constants are bound directly and do not
          // write this prototype through a graph layout conversion.
          const auto kind=text(p,"kind");
          if (!(scalar(p) || p.get("dense_attention_role") ||
                kind=="fp16_pair_planar" || kind=="fp32_quad_planar" ||
                kind=="fp16_mxm_activation_planar" || kind=="fp16_mxm_distributed_16" ||
                kind=="fp16_projection_bias_x4")) continue;
          alias = nodeInput(ni,idx).p == p;
        } else if (!value.refs.empty()) {
          const auto ref = value.refs.front();
          alias = cache.at({ref.node,ref.output}) == p
              && planner.nodes[ref.node].outputs[ref.output].shape == value.shape;
          for (I j = 0; alias && j < value.size(); ++j)
            alias = value.refs[j].node == ref.node
                && value.refs[j].output == ref.output && value.refs[j].index == j;
        }
        // Two fixed VXM inputs are issued together. A row-scale operand
        // can be scalar-broadcast while the value operand is packed, but
        // their MEM ICUs must still be distinct, even for disjoint rows.
        const auto update=node.function->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_packed_update");
        // Unmaterialized public roles are only preferences. A view spanning
        // several projection pages cannot inherit one producer home, and its
        // historical staging slice may not exist on this target.
        bool conflict=tightFitConflict || field(p,"bank")<0 ||
            field(p,"bank")>=s.target.memory().banks_per_slice ||
            field(p,"base_row")<0 || field(p,"instruction_count")<=0 ||
            field(p,"base_row")+field(p,"instruction_count")>s.target.memory().sram_depth_rows ||
            llvm::any_of(slices(p),[&](I id){return id<0 || id>=s.target.memory().slices_per_hemisphere;});
        if((update && update.getValue()) || node.function->hasAttr("ftlpu.vector_independent_ports"))
          for(I other=0;other<I(node.in.size());++other)
            if(other!=idx && overlap(p,node.in[other])) conflict=true;
        if (alias && !conflict) continue;
        for (const auto &entry : live)
          conflict |= overlap(p,entry.second)
              && field(p,"base_row") < field(entry.second,"base_row") + field(entry.second,"instruction_count")
              && field(entry.second,"base_row") < field(p,"base_row") + field(p,"instruction_count");
        if (!conflict) continue;
        const Key staging{ni, -idx-1};
        last[staging] = ni;
        std::vector<mlir::DictionaryAttr> busy = node.workspaces;
        busy.insert(busy.end(),concurrentQueues.begin(),concurrentQueues.end());
        for (I other = 0; other < I(node.in.size()); ++other)
          if (other != idx) busy.push_back(node.in[other]);
        // A direct read's extent belongs to the producer. Once the alias
        // is dropped the copy writes the full native consumer operand.
        if (tightFitConflict && node.stagedInputs[idx] && p.get("planar_read")) {
          p = materializationPlacements[idx];
          for (auto &entry : node.accessPlans)
            if (auto *plan = entry.getAsObject(); plan && plan->getInteger("input") == idx &&
                plan->getString("decision") == "address_view")
              entry = J{{"input",idx},{"decision","materialize_or_legacy"},
                        {"reason", "adopted word view overlaps a concurrent execution queue"}};
        }
        p = allocate(staging,value,text(p,"hemisphere"),!scalar(p),p,busy);
        // The Key transport and the QK reader must address the same two
        // halves after moving a native four-plane staging allocation.
        if (auto role=p.getAs<mlir::StringAttr>("dense_attention_role"); role && role.getValue()=="key") {
          auto previous=p.getAs<mlir::ArrayAttr>("segments");
          if (previous) {
            auto ids=slices(p);
            if (ids.size()!=4 || previous.size()!=2)
              throw GraphSramAllocationFailure("invalid split Key port at "+node.name);
            llvm::SmallVector<mlir::Attribute> rebound;
            for (size_t half=0;half<2;++half) {
              mlir::NamedAttrList segment(llvm::cast<mlir::DictionaryAttr>(previous[half]));
              segment.set("base_row",p.get("base_row"));
              segment.set("bank",p.get("bank"));
              segment.set("slices",s.b.getI64ArrayAttr(llvm::ArrayRef<I>(ids).slice(half*2,2)));
              rebound.push_back(segment.getDictionary(&s.context));
            }
            mlir::NamedAttrList binding(p);
            binding.set("segments",s.b.getArrayAttr(rebound));
            p=binding.getDictionary(&s.context);
          }
        }
        node.in[idx] = p;
        // A previously adopted producer view now needs a normal planned
        // materialization; keep its immutable/source binding unchanged.
        if(tightFitConflict)node.stagedInputs[idx]=false;
        for (auto &slot : node.inputSlots[idx]) slot.set(p);
      }
      // Identity aliases do not necessarily set stagedInputs in the
      // first pass. Recheck after all competing operands were allocated.
      if (auto it=localColumnInputs.find({ni,0});it!=localColumnInputs.end()) {
        const auto home=cache.at(it->second);
        const auto &writer=planner.nodes.at(it->second.first);
        if (!home || retainedOutputHomes.count(it->second) || writer.out.at(it->second.second)!=home ||
            node.in.front()!=home || text(home,"hemisphere")!="both" ||
            text(home,"kind")!="fp16_pair_planar" || home.get("planar_read") ||
            home.get("storage_shape") || home.get("storage_offset") || overlap(home,node.in.at(1)))
          throw GraphSramAllocationFailure("paired column operand lost its local producer at "+node.name+
                                           "; replan with both peer columns");
      }
      for (I oi = 0; oi < I(node.outputs.size()); ++oi) {
        Key key{ni, oi};
        if (retainsMxmAccumulator(key)) {
          if (last.count(key)) throw GraphSramAllocationFailure("ACC partial has a MEM reader at "+node.name);
          continue;
        }
        if (!last.count(key))
          continue;
        const auto users=consumersByValue.find(key);
        const auto consumers=users==consumersByValue.end()?llvm::ArrayRef<I>{}:llvm::ArrayRef<I>(users->second);
        auto matmul=llvm::dyn_cast<fc::kernel::VectorAluOp>(node.outputSlots[oi].op);
        bool matmulAdd=false;
        if(matmul) {
          auto prior=matmul.getLhs().getDefiningOp<fc::kernel::VectorAluOp>();
          if(isNativeMatmulCast(prior,matmul) &&
             isNativeMatmulAdd(prior.getLhs().getDefiningOp<fc::kernel::VectorAluOp>(),prior))matmul=prior;
        }
        if(matmul && node.in.size()==3) {
          auto product=matmul.getLhs().getDefiningOp<fc::kernel::VectorAluOp>();
          if(isNativeMatmulAdd(product,matmul) && product.getLhs()==node.function.getArgument(0) &&
             product.getRhs()==node.function.getArgument(1) && matmul.getRhs()==node.function.getArgument(2)) {
            matmul=product;matmulAdd=true;
          }
        }
        if(matmul && matmul.getKind()=="head_matmul" && node.in.size()>=2 &&
           !((mxmPartialReads.count({ni,2}) || mxmWholeLhsReads.count({ni,0}) || independentMatrixPorts.count({ni,0})) && constrainedHomes.count(key)) &&
           (node.in[0].get("mxm_lhs_head_rows") || text(node.in[0],"kind")=="token_partition_east_first_planar" || text(node.in[0],"kind")=="fp32_quad_planar" ||
            (text(node.in[0],"kind")=="fp16_pair_planar" && text(node.in[0],"hemisphere")=="both" && slices(node.in[0]).size()==2)) &&
           (text(node.in[1],"kind")=="token_partition_east_first_planar" || text(node.in[1],"kind")=="fp32_quad_planar" ||
            (text(node.in[1],"kind")=="fp16_pair_planar" && text(node.in[1],"hemisphere")=="both" && slices(node.in[1]).size()==2))) {
          // Read matching native head groups where their producers left them.
          // MXM drains across the passive bridge, so only the output ownership
          // changes; no H/D interleave or hemisphere copy is required.
          // Replicated quad-planar matrices also read logical heads 0..H/2
          // on East, unlike the default West-first partitioned inputs.
          node.out[oi]=s.change(node.out[oi],J{{"kind","token_partition_planar"}});
        }
        if(matmulAdd && !mxmPartialReads.count({ni,2}) && node.in.size()==3 &&
           text(node.in[0],"hemisphere")=="both" && text(node.in[1],"hemisphere")=="both" &&
           (node.in[0].get("mxm_lhs_head_rows") || text(node.in[0],"kind")=="fp16_pair_planar" || text(node.in[0],"kind")=="fp32_quad_planar") &&
           (text(node.in[1],"kind")=="fp16_pair_planar" || text(node.in[1],"kind")=="fp32_quad_planar") &&
           (text(node.in[2],"kind")=="token_partition_planar" || text(node.in[2],"kind")=="token_partition_east_first_planar")) {
          // VXM follows the prior sum's owner; the streamed result crosses
          // once to the opposite fabric. Successive K tiles alternate owners
          // instead of copying the partial sum back into mirrored storage.
          node.out[oi]=s.change(node.out[oi],J{{"kind",text(node.in[2],"kind")=="token_partition_planar"?
              "token_partition_east_first_planar":"token_partition_planar"}});
        }
        if (planRetainedRmsNorm(ni,oi) || planRetainedAttention(ni,oi) || planInPlacePointwise(ni,oi) || planGroupedPointwise(ni,oi))
          continue;
        if (oi==3 && llvm::isa<fc::kernel::ScaledMatvecOp>(node.outputSlots[oi].op)) {
          // The contraction/product phase drains completely before rank-one
          // update begins. If KS has no graph consumer, its SRAM is dead at
          // this boundary (the correction uses the returning MXM stream).
          // Keep observable KS snapshots live; never retire scaled state or
          // correction, which the update still reads.
          const Key productKey{ni,1};
          if(last.count(productKey) && last.at(productKey)==ni) {
            live.erase(productKey);
            node.outputSlots[oi].op->setAttr("ftlpu.product_contraction_lifetime",s.b.getUnitAttr());
            node.accessPlans.push_back(J{{"decision","retire_internal_scaled_matvec_product"},
                {"output",1},{"before_output",3},{"boundary","contraction_drain_before_rank_one"}});
          }
          // The rank-one phase starts only after scaling/contraction drains.
          // Reuse a dead external matrix home, preserving the separately
          // retained scaled matrix. Never overwrite a shared/live snapshot.
          const auto &matrix=node.inputs[0];
          auto home=node.in[0];
          Key matrixKey{-1,-1};
          bool reusable=false;
          if(matrix.external()) reusable=externalVectorHomes.count({ni,0});
          else if(!matrix.refs.empty()) {
            const auto ref=matrix.refs[0];matrixKey={ref.node,ref.output};
            reusable=last.at(matrixKey)==ni && cache.at(matrixKey)==home &&
                planner.nodes[ref.node].outputs[ref.output].shape==matrix.shape;
            for(I j=0;reusable && j<matrix.size();++j)
              reusable=matrix.refs[j].node==ref.node && matrix.refs[j].output==ref.output && matrix.refs[j].index==j;
          }
          // Non-overlapping rows still share one MEM ICU queue. The update
          // writes must not interleave with K or broadcast-table reads.
          for(I operand=1;operand<I(node.in.size());++operand)
            if(overlap(home,node.in[operand]))reusable=false;
          for(auto workspace:node.workspaces)
            if(overlap(home,workspace))reusable=false;
          const auto sameSource=[&](const Tensor &t) {
            return t.external() && (t.constant==matrix.constant ||
                (!planner.isArgument(t) && !planner.isArgument(matrix) && t.dtype==matrix.dtype && t.data==matrix.data));
          };
          for(I future=ni+1;future<I(planner.nodes.size());++future)
            for(const auto &t:planner.nodes[future].inputs)
              if(sameSource(t))reusable=false;
          for(const auto &t:finals)if(sameSource(t))reusable=false;
          const auto intersects=[&](mlir::DictionaryAttr other) {
            return overlap(home,other)
                && field(home,"base_row")<field(other,"base_row")+field(other,"instruction_count")
                && field(other,"base_row")<field(home,"base_row")+field(home,"instruction_count");
          };
          for(const auto &entry:externalVectorHomes)
            if(entry.first.first>=ni && entry.first!=Key{ni,0} && intersects(entry.second))reusable=false;
          for(const auto &entry:live)
            if(intersects(entry.second) && entry.first!=matrixKey &&
                !(entry.first.first==-2 && entry.second==home))reusable=false;
          // Reusing the old state extends its physical residency to the
          // updated state's last consumer. A head group may now be a graph
          // output and must survive later FFN pages/private workspaces.
          // The old matrix's lifetime alone cannot prove this reuse safe.
          for(I future=ni+1;future<=last.at(key) && future<I(planner.nodes.size());++future)
            for(auto workspace:planner.nodes[future].workspaces)
              if(intersects(workspace))reusable=false;
          for(const auto &busy:exclusiveReadQueues)
            if(busy.owner!=key && ni<=busy.end && last.at(key)>=busy.begin && overlap(home,busy.p))
              reusable=false;
          if(reusable) {
            node.outputSlots[oi].set(home);node.out[oi]=home;
            cache[key]=live[key]=home;
            continue;
          }
        }
        // Choose the consumer layout at the L2 producer. Four physical rows
        // hold one D32 tile; alternate their bank without duplicating K.
        if(auto norm=llvm::dyn_cast<fc::tensor::L2NormTaskOp>(node.outputSlots[oi].op);
            norm && norm.getInput().getType().getDimSize(1)==128 && norm->hasAttr("native_input_groups")) {
          bool used=false, onlyGram=true;
          for(auto &consumer:planner.nodes) for(I operand=0;operand<I(consumer.inputs.size());++operand) {
            if(!llvm::any_of(consumer.inputs[operand].refs,[&](const Ref &ref){return ref.node==ni && ref.output==oi;})) continue;
            used=true;
            if(!consumer.module) { onlyGram=false; continue; }
            const auto &view=consumer.inputs[operand];
            onlyGram &= view.size()==node.outputs[oi].size();
            for(I j=0;onlyGram && j<view.size();++j)
              onlyGram &= view.refs[j].node==ni && view.refs[j].output==oi && view.refs[j].index==j;
            onlyGram &= operand<=1 && !consumer.inputSlots[operand].empty() && llvm::all_of(consumer.inputSlots[operand],[](const auto &slot){
              auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op); return op && (op.getKind()=="weighted_gram" || op.getKind()=="cross_gram" || op.getKind()=="head_last_row_scale_transpose");
            });
          }
          auto groups=norm->getAttrOfType<mlir::ArrayAttr>("native_input_groups");
          bool paired=groups && !groups.empty() && groups.size()%2==0 && integer(norm,"native_input_rows")==32;
          for(I g=0;paired && g<I(groups.size());++g) {
            auto descriptor=llvm::cast<mlir::DictionaryAttr>(groups[g]);
            auto source=descriptor.getAs<mlir::DictionaryAttr>("placement");
            paired=source && !descriptor.getAs<mlir::ArrayAttr>("chunks") &&
                (text(source,"hemisphere")=="east")== (g%2==0);
          }
          auto wide=(*node.module)->getAttrOfType<mlir::BoolAttr>("ftlpu.sxm_wide");
          auto split=(*node.module)->getAttrOfType<mlir::BoolAttr>("ftlpu.l2_head_partition");
          if(used && onlyGram && paired && wide && wide.getValue() && split && split.getValue()
              && s.target.throughput().mxm_weight_activation_overlap_enabled)
            node.out[oi]=s.change(node.out[oi],J{{"bank_tile_rows",4}});
        }
        std::vector<mlir::DictionaryAttr> busy;
        for(const auto& slots:node.inputSlots)for(const auto& slot:slots)
          if(auto words=slot.op->getAttrOfType<mlir::ArrayAttr>("native_window_words"))
            for(auto word:words) {
              auto p=llvm::cast<mlir::DictionaryAttr>(word).getAs<mlir::DictionaryAttr>("placement");
              if(!llvm::is_contained(busy,p))busy.push_back(p);
            }
        for(I operand=0;operand<I(node.in.size());++operand) {
          auto home=node.in[operand];
          const bool legal=llvm::all_of(slices(home),[&](I id) {
            return id>=0 && id<s.target.memory().slices_per_hemisphere;
          });
          if(legal)busy.push_back(home);
          else if(node.stagedInputs[operand]) {
            // A direct native reader can retain its standalone prototype
            // while consuming actual producer word descriptors. Reserve the
            // physical producer queues, never nonexistent prototype slices.
            for(const auto& ref:node.inputs[operand].refs)
              if(auto p=cache.find({ref.node,ref.output});p!=cache.end() &&
                  !llvm::is_contained(busy,p->second))busy.push_back(p->second);
          } else throw GraphSramAllocationFailure("unassigned native operand: "+node.name);
        }
        const bool compactChain=node.function->hasAttr("ftlpu.vector_register_temporaries") &&
            llvm::isa<fc::kernel::VectorAluOp>(node.outputSlots[oi].op);
        llvm::SmallVector<mlir::Operation*> outputChain;
        if(compactChain) {
          outputChain.push_back(node.outputSlots[oi].op);
          for(size_t step=0;step<outputChain.size();++step)
            for(auto operand:outputChain[step]->getOperands())
              if(auto *producer=operand.getDefiningOp();producer &&
                  producer->hasAttr("ftlpu.vector_register_result") &&
                  !llvm::is_contained(outputChain,producer))outputChain.push_back(producer);
          // Separate ALU chains drain before the next chain starts. Keep
          // the queue exclusions of this chain's ingress; live[] continues
          // to protect the SRAM bytes of every other input and output.
          busy.clear();
          for(I input=0;input<I(node.in.size());++input)
            if(llvm::any_of(node.inputSlots[input],[&](const auto& slot) {
                return llvm::is_contained(outputChain,slot.op);
              }))busy.push_back(node.in[input]);
        }
        reserveMatrixPeers(key,busy);
        for(auto input:node.in)
          if(auto segments=input.getAs<mlir::ArrayAttr>("flash_source_segments"))
            for(auto segment:segments)busy.push_back(llvm::cast<mlir::DictionaryAttr>(segment));
        for(auto input:node.in)
          if(auto segments=input.getAs<mlir::ArrayAttr>("projection_source_segments"))
            for(auto segment:segments)busy.push_back(llvm::cast<mlir::DictionaryAttr>(segment));
        if (node.projectionPageFamily>=0 && text(node.out[oi],"kind")=="fp32_hemisphere_pair_planar")
          reservePairedSumPeers(key,consumers,busy);
        reserveProjectionConvQueues(ni,busy);
        if(node.projectionSolvePeer>=0) {
          auto peerQueues=projectionSolveQueues(node.projectionSolvePeer);
          busy.insert(busy.end(),peerQueues.begin(),peerQueues.end());
        }
        // Native head scaling reads V from per-word producer descriptors,
        // not from its standalone input prototype. Its pipelined writes must
        // not share those actual MEM ICU queues, even at disjoint addresses.
        if (auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(node.outputSlots[oi].op))
          if (auto words=op->getAttrOfType<mlir::ArrayAttr>("solve.value_words"))
            for (auto word:words) {
              auto p=llvm::cast<mlir::DictionaryAttr>(word).getAs<mlir::DictionaryAttr>("placement");
              if (std::find(busy.begin(),busy.end(),p)==busy.end()) busy.push_back(p);
            }
        // Returned intermediates can still feed a later ALU in this region.
        // Moving their homes must preserve separate read/write ICU queues,
        // not merely disjoint SRAM rows (e.g. softmax denominator and result).
        if (llvm::isa<fc::kernel::VectorAluOp>(node.outputSlots[oi].op))
          for (I other=0; other<I(node.out.size()); ++other)
            if (other!=oi && (!compactChain || llvm::any_of(outputChain,[&](auto *op) {
                  return llvm::any_of(op->getOperands(),[&](auto value) {
                    return value.getDefiningOp()==node.outputSlots[other].op;
                  });
                }))) busy.push_back(node.out[other]);
        if(node.function->hasAttr("ftlpu.native_silu_multiply"))
          for(const auto &operand:node.inputs)for(const auto &ref:operand.refs) {
            auto home=cache.find({ref.node,ref.output});
            if(home!=cache.end() && std::find(busy.begin(),busy.end(),home->second)==busy.end())busy.push_back(home->second);
          }
        if (llvm::isa<fc::kernel::ScaledMatvecOp>(node.outputSlots[oi].op)) {
          // Packed scale/beta ingress finishes before contraction starts;
          // all following phases consume the private broadcast tables.
          // Their source queues can therefore accept results at disjoint
          // rows. allocate() still protects live source SRAM addresses.
          busy.clear();
          const I heads=node.inputs[2].shape[0];
          for(I operand=0;operand<I(node.in.size());++operand) {
            // KS is written only during contraction, before any query read.
            // For a one-head tile the correction broadcast also finishes
            // before readout starts. Different addresses on the query queue
            // are therefore legal for these two phase-local results.
            const bool queryAfterResult=operand==5 && (oi==1 || (oi==2 && heads==1));
            if(operand!=1 && operand!=4 && !queryAfterResult)busy.push_back(node.in[operand]);
          }
          if(oi>=3) {
            // Updated-state writes and readout both start after all original
            // matrix and V reads drain. Only K and Q remain public readers.
            busy={node.in[2]};
            if(node.in.size()>5)busy.push_back(node.in[5]);
          }
        }
        for(auto workspace:node.workspaces) {
          auto contraction=llvm::dyn_cast<fc::kernel::ScaledMatvecOp>(node.outputSlots[oi].op);
          // Correction expansion starts after the contraction drain. KS is
          // never read from MEM by that phase; its optional public snapshot
          // still has live storage, but need not reserve an idle ICU queue.
          if(contraction && oi==1 &&
              (workspace==contraction->getAttr("correction_table") ||
               workspace==contraction->getAttr("correction_table_alt")))continue;
          // Scale and beta tables are read only by the earlier contraction.
          // Their SRAM is still reserved, but their queues are idle during
          // rank-one update/readout; correction tables remain concurrent.
          if(contraction && oi>=3 &&
              (workspace==contraction->getAttr("scale_table") ||
               workspace==contraction->getAttr("coefficient_table")))continue;
          busy.push_back(workspace);
        }
        // Direct planar RMSNorm reads later feature words while the SXM taps
        // earlier words into its replay buffer. Reserve distinct MEM ICU
        // queues at the producer, even when the SRAM rows do not overlap.
        for(I user:consumers) {
          auto &consumer=planner.nodes[user];
          if(!consumer.module || consumer.inputs.empty() ||
             !consumer.function->hasAttr("ftlpu.norm_retained_matrix_input") ||
             !llvm::any_of(consumer.inputs[0].refs,[&](const Ref &ref){return ref.node==ni && ref.output==oi;}))continue;
          consumer.function.walk([&](fc::tensor::RmsNormTaskOp norm) {
            if(norm.getInput().getType().getDimSize(0)!=32)return;
            auto scratch=norm.getScratchAllocations();
            if(!scratch.empty())busy.push_back(llvm::cast<mlir::DictionaryAttr>(scratch[0]).getAs<mlir::DictionaryAttr>("placement"));
          });
        }
        // Shared-D products and native SiLU chains read multiple producer
        // homes concurrently. Reserve independent operand queues at their
        // producers, without staging them.
        for(I user:consumers) {
          auto &consumer=planner.nodes[user];
          // Synthetic view/materialization nodes have no native function.
          if(!consumer.module) continue;
          bool hasScale=false,hasMatmul=false;
          consumer.function.walk([&](fc::kernel::VectorAluOp op) {
            hasScale |= op.getKind()=="head_last_row_scale_transpose";
            hasMatmul |= op.getKind()=="head_matmul";
          });
          const auto packedUpdate=consumer.function->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_packed_update");
          const bool distinctOperands=consumer.function->hasAttr("ftlpu.vector_scalar_layout") ||
              consumer.function->hasAttr("ftlpu.vector_independent_ports") ||
              (packedUpdate && packedUpdate.getValue());
          if(!(hasScale && hasMatmul) && !consumer.function->hasAttr("ftlpu.native_silu_multiply") && !distinctOperands)continue;
          for(I i=0;i<I(consumer.inputs.size());++i) {
            auto &operand=consumer.inputs[i];
            // Segments of one SiLU operand are read consecutively, so they
            // may share a queue at distinct addresses. Only the other operand
            // is simultaneous; spreading every segment over new queues can
            // also push the norm's return path onto its feedback SR fabric.
            if((consumer.function->hasAttr("ftlpu.native_silu_multiply") || distinctOperands) &&
                llvm::any_of(operand.refs,[&](const Ref &ref){return ref.node==ni && ref.output==oi;}))continue;
            // The FU reads an explicitly gathered operand from its staging
            // queue. Its scattered source rows have already been consumed.
            if(explicitGathers.count({user,i})) {
              busy.push_back(consumer.in[i]);
              continue;
            }
            for(const auto &ref:operand.refs) {
              auto home=cache.find({ref.node,ref.output});
              if(home!=cache.end() && std::find(busy.begin(),busy.end(),home->second)==busy.end())busy.push_back(home->second);
            }
          }
        }
        // ScaledMatvec overlaps successive heads: a previous head's delta
        // broadcast can still read while KS/readout writes the next result.
        // Separate result queues, even when their SRAM row ranges differ.
        if (llvm::isa<fc::kernel::ScaledMatvecOp>(node.outputSlots[oi].op))
          for (I prior=0; prior<oi; ++prior)
            if (oi<3 || prior!=1)
              busy.push_back(node.out[prior]);
        // A streamed Gram epilogue reads its coefficient while the final K
        // activation domain is still live. Plan the producer's final home
        // on independent ICU queues; different SRAM rows are insufficient.
        // This keeps the fused SXM output native instead of copying it at A.
        // Pipelined head_scale likewise broadcasts beta while native V reads
        // are active; choose beta's producer home off the V ICU queues.
        for (I user:consumers) {
          auto &consumer=planner.nodes[user];
          if (consumer.inputs.size()<2 || consumer.inputSlots.size()<2 ||
              consumer.inputSlots[1].empty()) continue;
          if (!llvm::all_of(consumer.inputSlots[1],[](const auto &slot) {
                auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
                return op && (op.getKind()=="head_last_row_scale_transpose" || op.getKind()=="head_scale" || (op.getKind()=="unit_lower_solve" || op.getKind()=="unit_lower_solve_blocked") || (op.getKind()=="weighted_gram" && op.getRhs().getType().getElementType().isBF16()));
              })) continue;
          if (!llvm::any_of(consumer.inputs[1].refs,[&](const Ref &ref) {
                return ref.node==ni && ref.output==oi;
              })) continue;
          for (const auto &ref : consumer.inputs[0].refs) {
            auto home=cache.find({ref.node,ref.output});
            if (home!=cache.end() && std::find(busy.begin(),busy.end(),home->second)==busy.end())
              busy.push_back(home->second);
          }
        }
        for(I user:consumers) {
          auto &consumer=planner.nodes[user];
          if(consumer.inputs.size()!=3 || consumer.inputSlots.size()!=3 || consumer.inputSlots[0].empty()) continue;
          auto contraction=llvm::dyn_cast<fc::kernel::VectorAluOp>(consumer.inputSlots[0][0].op);
          if(!contraction || contraction.getKind()!="cross_gram") continue;
          if(!llvm::any_of(consumer.inputs[2].refs,[&](const Ref &ref){return ref.node==ni && ref.output==oi;})) continue;
          for(I operand=0;operand<2;++operand) for(const auto &ref:consumer.inputs[operand].refs) {
            auto home=cache.find({ref.node,ref.output});
            if(home!=cache.end() && std::find(busy.begin(),busy.end(),home->second)==busy.end()) busy.push_back(home->second);
          }
        }
        if(oi==4 && llvm::isa<fc::kernel::ScaledMatvecOp>(node.outputSlots[oi].op))
          // Readout returns while the next updated-state tile still drains.
          // Different rows cannot make two commands share this MEM ICU.
          busy.push_back(node.out[3]);
        if (node.ffn) {
          // The FFN result is written by Down after Gate/Up have retired.
          // Protect Down's live operand queues, rather than every queue that
          // was used earlier anywhere inside the composite operator.
          busy.clear();
          auto down=llvm::cast<fc::tensor::MatmulTaskOp>(node.outputSlots[oi].op);
          for (auto array : {down.getLhsAllocations(),down.getRhsAllocations()})
            for (auto a : array) {
              auto p=llvm::cast<mlir::DictionaryAttr>(a).getAs<mlir::DictionaryAttr>("placement");
              busy.push_back(p);
              // Logical weight stream slices can differ from their physical
              // C2C page homes. Down reads partial sums while reading weights,
              // so exclude every physical page queue, not only logical IDs.
              if(auto storage=p.getAs<mlir::ArrayAttr>("page_storage_slices"))
                if(auto banks=p.getAs<mlir::ArrayAttr>("page_banks")) {
                  std::set<I> used;
                  for(auto b:banks)used.insert(llvm::cast<mlir::IntegerAttr>(b).getInt());
                  V ids;for(auto id:storage)ids.push_back(llvm::cast<mlir::IntegerAttr>(id).getInt());
                  for(I bank:used)busy.push_back(s.change(p,J{{"slices",s.array(ids)},{"bank",bank}}));
                }
            }
        }
        if (auto output = llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(node.outputSlots[oi].op);
            output && output.getKind() == "output") {
          // A composite attention result is produced only after Q/K/RoPE,
          // softmax and PV have retired. Respect the native late-stage plan
          // instead of treating every scratch queue as live at O projection.
          busy.clear();
          for (auto entry : output.getMemoryPlan())
            if (entry.getName().strref() != "result")
              if (auto p = llvm::dyn_cast<mlir::DictionaryAttr>(entry.getValue())) busy.push_back(p);
          node.function.walk([&](fc::tensor::SigmoidMultiplyTaskOp gate) {
            busy.push_back(gate.getMemoryPlan().getAs<mlir::DictionaryAttr>("gated_context"));
          });
        }
        // A narrow projection used exclusively by token-partitioned vector
        // consumers can scatter its first output word directly at the MXM
        // stream egress. Padded feature words must have no live consumers.
        if (auto projection = llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(node.outputSlots[oi].op);
            projection && projection.getKind() == "linear" && node.projectionSolvePeer<0
            && s.target.memory().hemispheres == 2
            && s.target.throughput().mxm_rows == s.target.memory().bytes_per_word
            && node.outputs[oi].shape == V{s.target.throughput().mxm_rows,
                                          2 * s.target.memory().bytes_per_word}) {
          const I word = s.target.memory().bytes_per_word;
          auto policy = fc::target::mxm_execution_policy_from_operation(projection.getOperation());
          if (mlir::failed(policy)) throw std::runtime_error("invalid projection execution policy");
          const auto inputType = llvm::cast<mlir::RankedTensorType>(projection.getInput().getType());
          const auto weightType = llvm::cast<mlir::RankedTensorType>(projection.getWeight().getType());
          auto strategy = fc::target::plan_mxm_execution_strategy(
              {node.outputs[oi].shape[0], node.outputs[oi].shape[1], inputType.getShape()[1],
               inputType.getElementType().isBF16(), weightType.getElementType().isInteger(8),
               true, true}, s.target, *policy);
          bool eligible = mlir::succeeded(strategy) && strategy->uses_local_dequant(), used = false;
          for (auto &consumer : planner.nodes)
            for (auto &input : consumer.inputs)
              for (auto ref : input.refs) if (ref.node == ni && ref.output == oi) {
                used = true;
                eligible &= consumer.function && (consumer.function->hasAttr("ftlpu.vector_token_partition")
                    || consumer.function->hasAttr("ftlpu.vector_bf16_token_halves"))
                    && ref.index % (2 * word) < word;
              }
          for (auto &output : finals)
            for (auto ref : output.refs)
              if (ref.node == ni && ref.output == oi) eligible = false;
          if (used && eligible)
            node.out[oi] = s.change(node.out[oi], J{{"kind", "token_partition_planar"},
                {"instruction_count", s.target.throughput().mxm_rows}});
        }
        // A direct graph output keeps its public single-bank layout. Internal
        // page sums can explicitly request striped writes in their saved Plan;
        // the bias reader also supports two local MXM writers. Tight-fit plans
        // retain compact results when other live values need the second bank.
        // Only the terminal, unconsumed BF16 result may use diagnostic
        // row pieces. The allocator reserves both banks before choosing rows.
        bool pairedDrain=false;
        if (oi==0 && finals.size()==1 && node.outputs[oi].dtype=="bf16" &&
            (node.residentWaveHead>=0 || (planner.packActivationScales && residentPageRoute(node)) ||
             (ni+1==I(planner.nodes.size()) && finals.front().shape==node.outputs[oi].shape)) &&
            text(node.out[oi],"kind")=="fp16_hemisphere_pair_planar") {
          auto task=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(node.outputSlots[oi].op);
          pairedDrain=task && task.getConfig().contains("paired_planar_drain");
        }
        if (pairedDrain || stripedPageSumSources.count(key) ||
            (last.at(key)<I(planner.nodes.size()) && canStripeProjectionResult(node,oi,consumers)))
          node.out[oi]=s.change(node.out[oi],J{{"bank_tile_rows",node.outputs[oi].shape[0]}});
        if(node.localNormalizationRows)preferPassiveNormOutput(ni,oi,consumers);
        const bool partition = node.function->hasAttr("ftlpu.vector_token_partition");
        // Mirrored RMSNorm needs both column halves. Place the producer
        // farther from the VXM boundary than that consumer's input so one
        // inward read can tap the local home and continue to the other side.
        // allocate() still proves lifetime/capacity and excludes active queues.
        if(text(node.out[oi],"kind")=="fp16_hemisphere_pair_planar") {
          I inputGroup=-1;
          for(const auto &consumer:planner.nodes) {
            if(consumer.inputs.empty() || consumer.inputSlots.empty() || consumer.inputSlots[0].size()!=1)continue;
            auto norm=llvm::dyn_cast<fc::tensor::RmsNormTaskOp>(consumer.inputSlots[0][0].op);
            if(!norm)continue;
            auto planar=norm.getConfig().getAs<mlir::BoolAttr>("planar_streaming");
            if(!planar || !planar.getValue())continue;
            if(llvm::none_of(consumer.inputs[0].refs,[&](const Ref &ref){return ref.node==ni && ref.output==oi;}))continue;
            for(I slice:slices(consumer.in[0]))inputGroup=std::max(inputGroup,slice/s.group);
          }
          if(inputGroup>=0) {
            const auto storage=s.target.activation_storage_slices();
            for(size_t pair=0;pair+1<storage.size();pair+=2)
              if(storage[pair]/s.group>inputGroup && storage[pair+1]==storage[pair]+1) {
                node.out[oi]=s.change(node.out[oi],J{{"slices",s.array({storage[pair],storage[pair+1]})}});
                break;
              }
          }
        }
        const Key partitionKey{node.parallel, oi};
        if(scoreStripe.count(key))
          for(auto prior:pairedWindows.at(tileReaders.at(key).front().first).scores)
            if(prior.first<ni)busy.push_back(cache.at(prior));
        if(windowOwner.count(ni)) {
          const auto &window=pairedWindows.at(windowOwner.at(ni));
          if(ni==window.scale)for(auto src:window.scores)busy.push_back(cache.at(src));
          else {
            // Peak and its tap are held for the entire exponential command.
            // Neither may share an ICU with any stripe of the score input.
            I parent=ni==window.maximum || ni==window.peak || ni==window.shifted?window.scale:window.shifted;
            for(auto h:windowHomes.at(parent))busy.push_back(h);
            if(ni==window.shifted)for(auto h:windowHomes.at(window.peak))busy.push_back(h);
          }
        }
        // Each simultaneous channel group has its own set of MEM read queues.
        if(auto it=packedChainUsers.find(key);it!=packedChainUsers.end()) {
          auto &spec=packedChains.at(it->second);
          for(auto [peer,lane]:spec.columns)
            if(peer.first<ni && (key==spec.scalar || lane!=spec.columns.at(key)))
              busy.push_back(cache.at(peer));
        }
        if(packedChains.count(ni)) {
          busy.insert(busy.end(),node.workspaces.begin(),node.workspaces.end());
          const I words=node.outputs[oi].size()/(64*packedChains.at(ni).count);
          node.out[oi]=s.change(node.out[oi],J{{"instruction_count",words}});
        }
        excludeProjectionBands(ni,busy);
        if(node.projectionPageSum)excludeProjectionBands(ni+1,busy);
        // Retained slices are read by this task together with its logical
        // input. A lifetime check excludes overlapping addresses only. The
        // result also needs a different single-port queue, even at other rows.
        if (node.function->hasAttr("ftlpu.previous_row_chain_input")) {
          auto &producer=planner.nodes.at(ni-1);
          const I stride=producer.inputs.size()+1;
          auto homes=producer.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
          if (!homes || homes.empty() || homes.size()%stride)
            throw GraphSramAllocationFailure("return to planning: missing retained row ports at "+node.name);
          for (I port=stride-1;port<I(homes.size());port+=stride)
            busy.push_back(llvm::cast<mlir::DictionaryAttr>(homes[port]));
        }
        if(auto it=delayedHalves.find(ni);it!=delayedHalves.end())
          busy.push_back(cache.at({it->second,-502}));
        if(auto it=delayedRows.find(ni);it!=delayedRows.end()) {
          for(I port:{-501,-503,-505})busy.push_back(cache.at({it->second.first,port}));
        }
        // A direct FP32 word view keeps the producer's queues. Reserve the
        // consumer's simultaneous ports (including already bound C2C inputs)
        // before choosing the result home, just as for a joined tensor.
        if (node.outputs[oi].dtype=="f32" && competingReadPorts.count(key))
          busy=sharedReadExclusions(key,std::move(busy));
        mlir::DictionaryAttr dest;
        if (partition && partitionOutputHomes.count(partitionKey)) {
          dest = s.change(partitionOutputHomes.at(partitionKey), J{{"hemisphere", "east"},
              {"instruction_count", field(node.out[oi], "instruction_count")}});
          cache[key] = live[key] = dest;
        } else if (partition) {
          auto prototype = s.change(node.out[oi], J{{"hemisphere", "both"}});
          if (ni + 1 < I(planner.nodes.size()) && planner.nodes[ni+1].parallel == node.parallel) {
            auto &peer = planner.nodes[ni+1];
            busy.insert(busy.end(), peer.in.begin(), peer.in.end());
            busy.insert(busy.end(), peer.workspaces.begin(), peer.workspaces.end());
            last[key] = std::max(last[key], last[{ni+1,oi}]);
          }
          auto home = allocate(key, node.outputs[oi], "both", 1, prototype, busy);
          partitionOutputHomes[partitionKey] = home;
          dest = s.change(home, J{{"hemisphere", "west"}});
          cache[key] = dest; // live retains both halves until their final consumer
        } else if (auto projection = llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(node.outputSlots[oi].op);
                   projection && projection.getKind() == "output"
                   && [&] {
                     const auto p = node.out[oi];
                     const I begin = field(p, "base_row"), end = begin + field(p, "instruction_count");
                     // The native attention allocator has already checked O
                     // against its live context. Earlier Q/K/RoPE scratch is
                     // retired here; only retained values and later kernels
                     // can invalidate this late result placement.
                     for (const auto &entry : live)
                       if (overlap(p, entry.second)
                           && begin < field(entry.second,"base_row") + field(entry.second,"instruction_count")
                           && field(entry.second,"base_row") < end) return false;
                     for (auto h : {"east", "west"})
                       if (text(p,"hemisphere") == h || text(p,"hemisphere") == "both")
                         for (I slice : slices(p))
                           for (auto r : nativeTimed[{h,slice}])
                             if (r.node > ni && r.node <= last[key]
                                 && begin < r.end && r.begin < end) return false;
                     return true;
                   }()) {
          dest = node.out[oi];
          cache[key] = live[key] = dest;
        } else
        if (node.recurrent && oi == 1) {
          dest = recurrentStates.at(ni);
          cache[key] = dest;
        } else
          try {
            dest = allocate(key, node.outputs[oi], node.recurrent ? text(node.out[oi],"hemisphere") : "west",
                            !scalar(node.out[oi]), node.out[oi], busy);
          } catch (const std::runtime_error &) {
            if (!llvm::isa<fc::kernel::VectorAluOp>(node.outputSlots[oi].op))
              throw;
            // A VXM result can drain to either hemisphere. Spread long-lived
            // reduction outputs instead of introducing an archive transfer.
            auto alternate = s.change(
                node.out[oi],
                J{{"hemisphere", text(node.out[oi], "hemisphere") == "west"
                                     ? "east"
                                     : "west"}});
            dest = allocate(key, node.outputs[oi], "west", !scalar(alternate),
                            alternate, busy);
          }
        if (auto *owner = node.outputSlots[oi].op;
            owner->hasAttr("native_input_groups")) {
          const I tokens = integer(owner, "native_input_rows");
          dest = s.change(dest, J{{"storage_shape", s.array(
              {tokens, node.outputs[oi].size() / tokens})}});
          cache[key] = live[key] = dest;
        }
        if(auto user=packedChainUsers.find(key);user!=packedChainUsers.end() &&
            packedChains.at(user->second).scalar==key) {
          // All coefficient copies tap one outward result at different SR groups.
          auto &copies=scaleCoefficients[user->second];
          copies={dest};
          const I count=packedChains.at(user->second).count;
          for(I c=1;c<count;++c) {
            Key extra{ni,-100-c};
            last[extra]=user->second;
            busy.push_back(copies.back());
            copies.push_back(allocate(extra,node.outputs[oi],"both",0,dest,busy,copies));
          }
          llvm::sort(copies,[](auto a,auto b){return slices(a).front()<slices(b).front();});
          llvm::SmallVector<mlir::Attribute> taps;
          for(auto h:copies)taps.push_back(h);
          node.function->setAttr("native_scale_taps",s.b.getArrayAttr(taps));
        }
        if(auto it=packedChains.find(ni);it!=packedChains.end()) {
          auto &stripes=scaleStripes[ni];
          stripes={dest};
          const I count=it->second.count;
          for(I c=1;c<count;++c) {
            Key extra{ni,-200-c};
            last[extra]=last.at(key);
            busy.push_back(stripes.back());
            auto home=allocate(extra,node.outputs[oi],"both",1,dest,busy);
            // Each stripe has its own output binding. The C2C loader
            // validates and reads the pieces per bank in logical order.
            stripes.push_back(home);
          }
          llvm::SmallVector<mlir::Attribute> outputs;
          for(auto h:stripes)outputs.push_back(h);
          node.function->setAttr("native_scale_outputs",s.b.getArrayAttr(outputs));
        }
        if(windowOwner.count(ni)) {
          const auto &window=pairedWindows.at(windowOwner.at(ni));
          if(ni==window.scale || ni==window.shifted || ni==window.cast || ni==window.peak) {
            auto &homes=windowHomes[ni];
            homes={dest};
            const bool peak=ni==window.peak;
            auto pattern=peak?dest:s.change(dest,J{{"instruction_count",s.target.memory().bytes_per_word}});
            const I count=peak?2:I(window.scores.size());
            for(I c=1;c<count;++c) {
              const Key extra{ni,-300-c};
              last[extra]=last.at(key);
              busy.push_back(homes.back());
              homes.push_back(allocate(extra,node.outputs[oi],"both",1,pattern,busy,
                                       peak?homes:std::vector<mlir::DictionaryAttr>{}));
            }
            llvm::SmallVector<mlir::Attribute> ports;
            for(auto h:homes)ports.push_back(h);
            if(peak) {
              if(slices(homes.back()).front()<slices(dest).front())std::swap(ports[0],ports[1]);
              node.function->setAttr("native_scale_taps",s.b.getArrayAttr(ports));
            } else node.function->setAttr("window_writes",s.b.getArrayAttr(ports));
            if(ni==window.cast) {
              mlir::NamedAttrList attrs(dest);
              attrs.set("window_tiles",s.b.getArrayAttr(ports));
              cache[key]=attrs.getDictionary(&s.context);
            }
          }
        }
        if(oi==0 && node.projectionPageFamily>=0 && consumers.size()==2)
          planProjectionBands(key,consumers,busy,dest);
        node.outputSlots[oi].set(dest);
        node.out[oi] = dest;
      }
      if(node.function)if(auto planes=node.function->getAttrOfType<mlir::DenseI64ArrayAttr>(
          "ftlpu.row_chain_planes")) {
        std::vector<mlir::DictionaryAttr> ports=node.in;
        ports.insert(ports.end(),node.out.begin(),node.out.end());
        const auto width=ports.size();
        if(!width || planes.size()%width)throw GraphSramAllocationFailure(
            "incomplete paired row port binding at "+node.name);
        llvm::SmallVector<mlir::Attribute> scratch;
        // A shared scratch has the same lifetime and queue exclusions
        // as a private one. Its writer still assembles all logical rows.
        const bool keep=node.function->hasAttr("ftlpu.keep_row_chain_output") ||
            node.function->hasAttr("ftlpu.share_row_chain_output");
        const bool subdivide=node.function->hasAttr("ftlpu.subdivide_row_chains");
        const bool streamPairs=node.function->hasAttr("ftlpu.stream_quarter_pairs");
        const auto prev=node.function->getAttrOfType<mlir::IntegerAttr>("ftlpu.previous_row_chain_input");
        std::map<I,mlir::DictionaryAttr> retained;
        const I later=rowMode!=DelayedRowMode::None && width==2 && planes.size()==6 ?
            (keep ? secondRowReader(ni) : localPairReader(ni)) : -1;
        const I nextHalf=rowMode==DelayedRowMode::WholeAndSplit &&
            !keep && width==3 && planes.size()==3 ?
            halfReader(ni) : -1;
        const I word=s.target.memory().bytes_per_word;
        const bool terminal=tryTerminalBands &&
            !keep && later<0 && width==2 && planes.size()==6 && pairedSumRounds.count(ni) &&
            word>0 && word%4==0 && node.outputs.front().shape==V{word,2*word} &&
            !node.deviceTaskDrain && !node.materializedView && node.parallel<0 &&
            node.activationWindow<0 && !node.function->hasAttr("ftlpu.imem_drain_after") &&
            node.pairedColumnReader>=0 && node.pairedColumnReader<=1 &&
            finals.size()==1 && externalOutputs.count(0) && !planner.persistentAttentionOutputs.count(0) &&
            !consumersByValue.count({ni,0}) && !retainedOutputHomes.count({ni,0}) &&
            last.count({ni,0}) && last.at({ni,0})==I(planner.nodes.size()) &&
            planes[0]==4 && planes[1]==2 && planes[2]==4 && planes[3]==2 &&
            planes[4]==4 && planes[5]==2;
        if(terminal)terminalBands.insert(ni);
        if(nextHalf>=0) {
          reservedDelayedRows=true;
          delayedHalves.emplace(nextHalf,ni);
          boundHalfReaders.push_back(ni);
          boundHalfReaders.push_back(nextHalf);
        }
        if(later>=0) {
          reservedDelayedRows=true;
          delayedRows.emplace(later,Key{ni,keep?1:0});
        }
        if(auto it=delayedRows.find(ni);it!=delayedRows.end()) {
          const auto [from,arg]=it->second;
          auto &src=planner.nodes.at(from);
          const auto main=src.out.at(0);
          const auto inputHome=node.in.at(arg);
          const I rows=node.inputs.at(arg).shape.at(0);
          auto exact=[&](Node &reader,I port) {
            auto in=reader.in.at(port);
            auto &slots=reader.inputSlots.at(port);
            return !slots.empty() && (in==main ||
                in==withPlanarRead(main,ReadPlan{rows,2,0,rows,1,0,rows})) &&
                llvm::all_of(slots,[&](const auto &slot){return slot.op && slot.get()==in;});
          };
          bool direct=cache.at({from,0})==main && width==3 && !prev &&
              text(main,"hemisphere")=="both" && text(main,"kind")==(arg?"fp32_quad_planar":"fp16_pair_planar") &&
              !retainedOutputHomes.count({from,0}) &&
              !main.get("storage_shape") && !main.get("storage_offset") &&
              !main.get("native_read_home") && !main.get("planar_read") &&
              !field(main,"bank_tile_rows") && field(main,"instruction_count")==rows*2 &&
              (!arg || exact(planner.nodes.at(from+1),0)) && exact(node,arg) &&
              !overlap(inputHome,node.in.at(1-arg)) && !overlap(inputHome,node.out.at(0));
          for(I h=0;h<3;++h) {
            const auto entry=cache.at({from,-501-2*h});
            if(field(entry,"instruction_count")!=rows/4 ||
               llvm::any_of(ports,[&](auto other){return overlap(entry,other);}))direct=false;
          }
          if(direct) {
            for(I h=0;h<3;++h) {
              auto entry=cache.at({from,-501-2*h});
              ports.push_back(entry);
              retained[3*h+arg]=entry;
            }
            src.function->setAttr("ftlpu.keep_row_chain_output",s.b.getUnitAttr());
            node.function->setAttr(arg?"ftlpu.retained_row_rhs":"ftlpu.retained_row_lhs",s.b.getUnitAttr());
          }
        }
        if(prev) {
          auto &src=planner.nodes.at(ni-1);
          const I sourceWidth=src.inputs.size()+1;
          auto old=src.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
          auto port=node.in.at(prev.getInt());
          const auto first=src.out.at(0);
          if(node.inputs.size()==2) {
            const auto rhs=node.inputs[1].refs.front();
            const bool local=node.projectionPageSum && localSumRhs.count(ni);
            if(node.projectionPageSum && (!local || localSumRhs.at(ni).source!=Key{rhs.node,rhs.output}))
              throw GraphSramAllocationFailure("return to planning: missing native page sum pair at "+node.name);
            if(prev.getInt()!=0 || port!=first || text(port,"hemisphere")!="both" ||
               text(node.in.at(1),"hemisphere")!="both" ||
               text(port,"kind")!="fp32_quad_planar" ||
               text(node.in.at(1),"kind")!=(local?"fp32_hemisphere_pair_planar":"fp32_quad_planar") ||
               node.in.at(1)!=(local?localRowSumView(ni,1):planner.nodes.at(rhs.node).out.at(rhs.output)) ||
               node.in.at(1).get("native_read_home") || port.get("planar_read") ||
               (!local && node.in.at(1).get("planar_read")) || overlap(port,node.in.at(1)))
              throw GraphSramAllocationFailure("return to planning: binary split-row operands need distinct direct ports at "+node.name);
          }
          const I inputRows=node.inputs.at(prev.getInt()).shape.at(0);
          if(!old || (!subdivide && !streamPairs && old.size()/sourceWidth!=planes.size()/width) ||
             ((subdivide || streamPairs) && (sourceWidth!=2 || width!=2 || prev.getInt()!=0 ||
               (subdivide && (old.size()!=2 || planes.size()!=6)) ||
               (streamPairs && (old.size()!=6 || planes.size()!=2 || inputRows%4 || subdivide)) ||
               first.get("planar_read") ||
               (port!=first && port!=withPlanarRead(first,ReadPlan{inputRows,2,0,inputRows,1,0,inputRows})) ||
               text(port,"kind")!="fp32_quad_planar" || text(port,"hemisphere")!="both")) ||
             field(port,"base_row")!=field(first,"base_row") || field(port,"bank")!=field(first,"bank") ||
             slices(port)!=slices(first) || port.get("native_read_home"))
            throw GraphSramAllocationFailure("return to planning: split-row input is not a direct read at "+node.name);
          for(I h=0;h<I(old.size()/sourceWidth);++h) {
            auto home=llvm::cast<mlir::DictionaryAttr>(old[(h+1)*sourceWidth-1]);
            if(llvm::any_of(ports,[&](auto other){return overlap(home,other);}))
              throw GraphSramAllocationFailure("return to planning: retained row ports conflict at "+node.name);
            // Head 2 owns the producer's second half. The other
            // two auxiliary inputs are allocated below.
            if(streamPairs) {
              if(h==1)retained[0]=home;
              else node.workspaces.push_back(home);
            } else retained[(subdivide ? 1 : h)*width+prev.getInt()]=home;
            ports.push_back(home);
          }
          if(streamPairs)
            node.function->setAttr("ftlpu.row_chain_continuations",s.b.getArrayAttr({old[1],old[5]}));
        }
        if(projectedLeft.count(ni) || projectedRight.count(ni)) {
          const bool firstAdd=!localSumRhs.count(ni);
          if(width!=3 || planes.size()!=9 || !projectedRight.count(ni) ||
             bool(projectedLeft.count(ni))!=firstAdd ||
             (firstAdd ? (bool(prev) || !retained.empty() || node.pairedPageSum)
                       : (!prev || prev.getInt()!=0 || retained.size()!=3)))
            throw GraphSramAllocationFailure("incomplete split projection consumer at "+node.name);
          for(I arg=firstAdd?0:1;arg<2;++arg) {
            auto &homes=(arg?projectedRight:projectedLeft).at(ni);
            if(homes.size()!=3 || node.in.at(arg)!=localRowSumView(ni,arg))
              throw GraphSramAllocationFailure("invalid split projection view at "+node.name);
            for(I k=0;k<3;++k) {
              auto p=homes[k];
              if(llvm::any_of(ports,[&](auto other){return overlap(p,other);}) ||
                 !retained.emplace(k*3+arg,p).second)
                throw GraphSramAllocationFailure("split projection queue conflict at "+node.name);
              ports.push_back(p);
            }
          }
          if(firstAdd)node.function->setAttr("ftlpu.projected_row_lhs",s.b.getUnitAttr());
          node.function->setAttr("ftlpu.projected_row_rhs",s.b.getUnitAttr());
        }
        bool splitRhs=false;
        if(auto it=delayedHalves.find(ni);it!=delayedHalves.end()) {
          const I from=it->second, rows=node.inputs[1].shape[0];
          auto &src=planner.nodes[from];
          auto main=src.out.at(0), high=cache.at({from,-502});
          auto old=src.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
          auto full=[&](mlir::DictionaryAttr home,I size) {
            return home && text(home,"hemisphere")=="both" &&
                text(home,"kind")=="fp32_quad_planar" &&
                field(home,"instruction_count")==size && field(home,"address_stride",1)==1 &&
                !home.get("storage_shape") && !home.get("storage_offset") &&
                !home.get("planar_read") && !home.get("native_read_home") &&
                !field(home,"bank_tile_rows");
          };
          auto &slots=node.inputSlots.at(1);
          if(prev && !subdivide && !streamPairs && old && old.size()==3 && old[2]==high &&
             main==cache.at({from,0}) && main==node.in.at(1) &&
             full(main,rows*2) && full(high,rows/2) && !slots.empty() &&
             llvm::all_of(slots,[&](const auto &slot){return slot.op && slot.get()==main;}) &&
             !llvm::any_of(ports,[&](auto h){return overlap(h,high);})) {
            splitRhs=true;
            ports.push_back(high);
            retained[4]=high; // input 1 of head 2
            src.function->setAttr("ftlpu.keep_row_chain_output",s.b.getUnitAttr());
            node.function->setAttr("ftlpu.split_half_rhs",s.b.getUnitAttr());
          }
        }
        for (I i=0;i<planes.size();++i) {
          if(auto it=retained.find(i);it!=retained.end()) {
            scratch.push_back(it->second);
            node.workspaces.push_back(it->second);
            continue;
          }
          const Key key{ni,-500-i};
          const bool carried=(keep || later>=0) && (i+1)%width==0;
          // Egress reads each auxiliary output only after the final drain.
          // Do not manufacture an adjacent consumer or reserve its queues.
          last[key]=terminal && (i+1)%width==0 ? last.at({ni,0}) : ni+carried;
          // This auxiliary output bypasses the normal operand reference
          // table. Its next frame reads the same queue as well as the rows.
          if(carried && keep)consumersByValue[key]={ni+1};
          if(carried && later>=0) {
            last[key]=later;
            consumersByValue[key].push_back(later);
          }
          if(nextHalf>=0 && i==2) {
            last[key]=nextHalf;
            consumersByValue[key]={nextHalf};
          }
          Tensor tile;
          tile.shape={node.outputs[0].shape[0]/(1+I(planes.size()/width)),node.outputs[0].shape[1]/2};
          tile.dtype=planes[i]==4?"f32":"bf16";
          std::vector<mlir::DictionaryAttr> peer{ports.at(i%width)};
          if(subdivide && i==2*width)peer[0]=retained.at(width);
          if(splitRhs && i==7)peer[0]=retained.at(4);
          auto excluded=ports;
          if(carried && node.projectionPageSum)excludeProjectionBands(ni+1,excluded);
          if(carried && delayedHalves.count(ni+1))
            excluded.push_back(cache.at({delayedHalves.at(ni+1),-502}));
          if(carried && planner.nodes.at(ni+1).inputs.size()==2) {
            const auto rhs=planner.nodes.at(ni+1).inputs[1].refs.front();
            const Key srcKey{rhs.node,rhs.output};
            auto entry=cache.find(srcKey);
            if(entry==cache.end() || !entry->second ||
               entry->second!=planner.nodes.at(rhs.node).out.at(rhs.output))
              throw GraphSramAllocationFailure("return to planning: split-row right input lacks a stable home at "+node.name);
            excluded.push_back(entry->second);
          }
          auto home=allocate(key,tile,"both",1,{},excluded,peer);
          ports.push_back(home);
          scratch.push_back(home);
          node.workspaces.push_back(home);
        }
        node.function->setAttr("ftlpu.row_chain_scratch",s.b.getArrayAttr(scratch));
        if (node.preferSplitPeerRhs) tryPeerReceivers(ni,ports);
        // Only the unary prefix has the verified two-byte input pairs
        // available on both hemispheres. This is a private Tensor binding.
        if(splitPrefixSlot(node) && node.inputs.size()==1)
          node.function->setAttr("ftlpu.reuse_row_chain_ports",s.b.getUnitAttr());
      }
      if (node.function && (node.function->hasAttr("ftlpu.sigmoid_heads") ||
                            node.function->hasAttr("ftlpu.product_heads"))) {
        const bool product=node.function->hasAttr("ftlpu.product_heads");
        const bool wideGate=node.function->hasAttr("ftlpu.gate_mul_heads");
        std::vector<mlir::DictionaryAttr> ports=node.in;
        ports.insert(ports.end(),node.out.begin(),node.out.end());
        llvm::SmallVector<mlir::Attribute> scratch;
        for (I i=0;i<(wideGate?4:3);++i) {
          const Key key{ni,-100-i};
          last[key]=ni;
          Tensor tile;
          tile.shape={node.outputs[0].shape[0]/(wideGate && !i?2:4),node.outputs[0].shape[1]};
          tile.dtype=(product?i==0:i!=0)?"f32":"bf16";
          // Passive SR paths require different register groups for each
          // corresponding plane. Keep all simultaneously used ports disjoint.
          std::vector<mlir::DictionaryAttr> peer;
          if (product && i<2) peer.push_back(node.in.at(i));
          else if (product || i==3) peer.push_back(node.out.at(0));
          auto home=allocate(key,tile,"both",1,{},ports,peer);
          ports.push_back(home);
          scratch.push_back(home);
          node.workspaces.push_back(home);
        }
        node.function->setAttr(product?"ftlpu.product_scratch":"ftlpu.sigmoid_scratch",
                               s.b.getArrayAttr(scratch));
      }
      if (node.projectionPageSum) planNativePageSumReads(node);
      else planLocalPlanarReads(ni);
    }
    // All assignments are now fixed. Only now may native emitters generate
    // MEM/MXM/VXM/SXM domains, deriving route timing from the chosen slices.
    planResidentWeightStripes();
    for (auto &node : planner.nodes) {
      if (!node.module) continue;
      // Public roles and all port geometry are part of the placed Tensor.
      node.function.walk([](fc::kernel::ScaledMatvecOp op) {
        op->removeAttr("ftlpu.graph_role_prototypes");
      });
      const I nodeIndex=&node-planner.nodes.data();
      const auto firstUse=consumersByValue.lower_bound({nodeIndex,0});
      const bool terminal=firstUse==consumersByValue.end() || firstUse->first.first!=nodeIndex;
      if(terminal) {
        node.function->setAttr("ftlpu.vector_native_partition_outputs",s.b.getUnitAttr());
        node.function->setAttr("ftlpu.l2_native_partition_output",s.b.getUnitAttr());
      }
      node.function.walk([&](fc::tensor::ProjectionTaskOp op) {
        const auto config = op.getConfig();
        const auto scales = config.getAs<mlir::DenseF32ArrayAttr>("rhs_block_scales");
        node.nativeProjectionReport.push_back(J{{"kind", op.getKind().str()},
            {"m", field(config, "m")}, {"n", field(config, "n")}, {"k", field(config, "k")},
            {"weight_dtype", llvm::isa<mlir::Float8E4M3FNType>(op.getWeight().getType().getElementType()) ? "f8E4M3FN" : "i8"},
            {"rhs_scale_block_count", scales ? I(scales.size()) : 0}});
      });
    }
  }

  void bindPublicOutputs(const std::map<I,Static> &returnedInputs) {
    // Public gathers start after the final tile drains. Reconstruct its live
    // set before assigning any egress rows, then restore the tile live set.
    auto tileLive=live;
    for (auto it=live.begin(); it!=live.end();) {
      auto end=last.find(it->first);
      if (end==last.end() || end->second<I(planner.nodes.size())) it=live.erase(it);
      else ++it;
    }
    bool usedTxHome=false;
    // Export complete physical token halves as matrices. A sliced/permuted
    // logical row uses the same planar binding ABI with its actual word stride.
    const auto partitionedOutputPieces=[&](const Tensor &value)->mlir::DictionaryAttr {
      if((value.dtype!="bf16" && value.dtype!="f32") || value.refs.empty() ||
          I(value.refs.size())!=value.size())return {};
      const I lanes=s.target.memory().bytes_per_word;
      llvm::SmallVector<mlir::Attribute> pieces;
      std::set<std::tuple<I,I,I,I>> used;
      for(I at=0;at<value.size();) {
        const auto ref=value.refs[at];
        const auto found=cache.find({ref.node,ref.output});
        if(ref.node<0 || found==cache.end())return {};
        auto p=found->second;
        const auto kind=text(p,"kind");
        const auto &part=planner.nodes[ref.node].outputs[ref.output];
        if((kind!="token_partition_planar" && kind!="token_partition_east_first_planar") ||
            text(p,"hemisphere")!="both" || p.get("dense_attention_role") || p.get("storage_shape") ||
            p.get("storage_offset") || p.get("planar_read") || field(p,"bank_tile_rows") ||
            field(p,"address_stride")!=1 || slices(p).size()!=size_t(value.bytes()) ||
            part.dtype!=value.dtype || part.shape.size()!=2 || ref.index<0 || ref.index>=part.size()) return {};
        const I rows=part.shape[0],columns=part.shape[1],row=ref.index/columns,col=ref.index%columns;
        if(col%lanes)return {};
        const auto owners=p.getAs<mlir::ArrayAttr>("partition_row_sides");
        const auto indices=p.getAs<mlir::ArrayAttr>("partition_row_indices");
        I height=owners?field(p,"partition_storage_rows"):(rows+1)/2;
        if(height<=0 || height>rows || bool(owners)!=bool(indices) ||
            (owners && (I(owners.size())!=rows || I(indices.size())!=rows)))return {};
        const auto physical=[&](I r)->std::pair<I,I> {
          if(owners)return {llvm::cast<mlir::IntegerAttr>(owners[r]).getInt(),
                            llvm::cast<mlir::IntegerAttr>(indices[r]).getInt()};
          return {(r<height)!=(kind=="token_partition_east_first_planar"),r%height};
        };
        auto [side,local]=physical(row);
        if(side<0 || side>1 || local<0 || local>=height)return {};
        const I physicalStart=local;
        if(auto stripes=scaleStripes.find(ref.node);stripes!=scaleStripes.end()) {
          height/=I(stripes->second.size());
          p=stripes->second.at(local/height);
          local%=height;
        }
        const I bank=field(p,"bank");
        const auto consecutive=[&](I delta) {
          if(at+delta>=value.size())return false;
          const auto next=value.refs[at+delta];
          return next.node==ref.node && next.output==ref.output && next.index==ref.index+delta;
        };
        I count=1;
        while(col+count<columns && consecutive(count))++count;
        bool full=col==0 && count==columns && local==0 && row+height<=rows &&
            height*columns<=value.size()-at;
        for(I j=1;full && j<height;++j)full=physical(row+j)==std::make_pair(side,physicalStart+j);
        for(I j=count;full && j<height*columns;++j)full=consecutive(j);
        const I width=full?columns:count, pieceRows=full?height:1;
        if(full)count=pieceRows*width;
        const I words=pieceRows*((width+lanes-1)/lanes);
        const I offset=(col/lanes)*height+local,stride=full?1:height;
        const I base=field(p,"base_row")+offset,lastOffset=offset+(words-1)*stride;
        if(base<0 || lastOffset>=field(p,"instruction_count") ||
            field(p,"base_row")+lastOffset>=s.target.memory().words_per_bank)return {};
        for(I slice:slices(p))for(I word=0;word<words;++word)
          if(!used.emplace(side,slice,bank,base+word*stride).second)return {};
        auto piece=s.placement(value.bytes()==4?"fp32_quad_planar":"fp16_pair_planar",
            slices(p),side?"west":"east",bank,base,words);
        pieces.push_back(s.change(piece,J{{"address_stride",stride},{"storage_shape",s.array({pieceRows,width})}}));
        at+=count;
      }
      if(pieces.empty() || pieces.size()>1048576)return {};
      mlir::NamedAttrList attrs(llvm::cast<mlir::DictionaryAttr>(pieces.front()));
      attrs.erase("storage_shape");
      attrs.set("output_pieces",s.b.getArrayAttr(pieces));
      return attrs.getDictionary(&s.context);
    };
    auto selectOutputHome=[&](I i,bool preferTx)->OutputHome {
      auto value = finals[i];
      if (auto home=videoHistoryHome(value)) return {home,value.shape,false};
      if (auto arg = returnedInputs.find(i); arg != returnedInputs.end())
        return {arg->second.p,value.shape,false};
      if (value.refs.empty())
        throw std::runtime_error("graph output has no input binding or producer");
      bool identity = true;
      auto first = value.refs[0];
      const bool persistentKeyPrefix = planner.persistentAttentionOutputs.count(i);
      for (I j = 0; j < I(value.refs.size()); ++j)
        identity &= value.refs[j].node == first.node &&
                    value.refs[j].output == first.output &&
                    value.refs[j].index == j;
      // Keep the ordinary logical [M,4T] result. Each row is two
      // consecutive hemisphere pairs, residing on opposite bank queues.
      if (identity && !persistentKeyPrefix && first.node>=0 && value.dtype=="bf16" &&
          cache.count({first.node,first.output})) {
        auto home=cache.at({first.node,first.output});
        const I rows=field(home,"bank_tile_rows");
        if (rows && text(home,"kind")=="fp16_hemisphere_pair_planar") {
          const I cols=2*s.target.throughput().mxm_rows;
          if (value.shape!=V{rows,2*cols} || field(home,"instruction_count")!=2*rows ||
              field(home,"address_stride")!=1 || text(home,"hemisphere")!="both")
            throw GraphSramAllocationFailure("invalid bank-striped public projection shape");
          mlir::NamedAttrList attrs(home);
          attrs.erase("bank_tile_rows");
          auto base=attrs.getDictionary(&s.context);
          llvm::SmallVector<mlir::Attribute> pieces;
          for(I row=0;row<rows;++row) for(I group=0;group<2;++group)
            pieces.push_back(s.change(base,J{{"storage_shape",s.array({1,cols})},
                {"instruction_count",1},{"bank",field(home,"bank")^group},
                {"base_row",field(home,"base_row")+group*rows+row}}));
          attrs.set("output_pieces",s.b.getArrayAttr(pieces));
          return {attrs.getDictionary(&s.context),value.shape,false};
        }
      }
      // Consecutive N pages already form one native hemisphere-pair matrix:
      // every N64 advances the physical row by M on each hemisphere. Prove
      // that address/lane/hemisphere map before exporting the logical concat;
      // do not gather projection pages just to construct a diagnostic output.
      if(auto native=contiguousPairView(value))return {native,value.shape,false};
      if(auto pieces=flashOutputPieces(value))return {pieces,value.shape,false};
      // Interleaved complete four-word groups already occupy matching native
      // distributed allocations. Export their physical halves, not a gathered
      // planar archive. Validate every logical element before selecting this ABI.
      if(!identity && value.dtype=="bf16" && value.shape.size()==2 && value.shape[1]%256==0) {
        const I columns=value.shape[1], local=columns/2;
        auto even=value.refs[0], odd=value.refs[128];
        auto ep=cache.at({even.node,even.output}), wp=cache.at({odd.node,odd.output});
        bool direct=text(ep,"kind")=="fp16_mxm_distributed_16" && text(wp,"kind")==text(ep,"kind")
            && text(ep,"hemisphere")=="east" && text(wp,"hemisphere")=="west"
            && s.change(ep,J{{"hemisphere","west"}})==wp
            && planner.nodes[even.node].outputs[even.output].shape==V({value.shape[0],local})
            && planner.nodes[odd.node].outputs[odd.output].shape==V({value.shape[0],local});
        for(I j=0;direct && j<value.size();++j) {
          const I c=j%columns; const auto owner=(c/128)%2 ? odd : even;
          const auto ref=value.refs[j];
          direct=ref.node==owner.node && ref.output==owner.output
              && ref.index==(j/columns)*local+(c/256)*128+c%128;
        }
        if(direct) {
          auto p=s.change(ep,J{{"kind","fp16_mxm_compact_block4_partition_distributed_16"},{"hemisphere","both"}});
          return {p,value.shape,false};
        }
      }
      // A prefix of a padded native tile is not the complete storage tensor.
      // Export only the requested live rows, not its unused physical lanes.
      if (identity)
        identity = value.size() == planner.nodes[first.node].outputs[first.output].size();
      // The binary token-partition layout encodes two canonical half orders.
      // An explicit row map must be proven by physical pieces, even if its
      // tensor references are an identity view of a single producer.
      if(identity && cache.at({first.node,first.output}).get("partition_row_sides"))identity=false;
      if(!identity)
        if(auto pieces=partitionedOutputPieces(value))return {pieces,value.shape,false};
      // A column concat or a partial RoPE result is a view of live planar
      // producers. C2C can read those addresses directly. Describe complete
      // logical row runs with the existing strided output-piece ABI; do not
      // construct an on-chip archive just for host validation. This is only
      // an output binding, never a replacement for a consumer layout.
      if (!persistentKeyPrefix && !identity && (value.dtype=="bf16" || value.dtype=="f32")) {
        // A saved single-side Tensor keeps its old peer copies. The final
        // physical result check below still verifies every bound address.
        const auto useOwners = [&]() {
          if(value.dtype!="bf16" || value.shape.size()!=2 || finals.size()!=1 ||
             externalOutputs.size()!=1 || value.refs.empty() || pairedSumRounds.empty())
            return false;
          for(Key key:value.refs.producers()) {
            if(key.second!=0 || !pairedSumRounds.count(key.first) ||
               consumersByValue.count(key) || retainedOutputHomes.count(key) ||
               !last.count(key) || last.at(key)<I(planner.nodes.size()) ||
               !cache.count(key))return false;
            const auto &node=planner.nodes.at(key.first);
            if(!node.function || !node.replicateColumns || node.outputs.size()!=1 ||
               node.pairedColumnReader<0 || node.pairedColumnReader>1 ||
               node.materializedView || node.deviceTaskDrain || node.parallel>=0 ||
               node.activationWindow>=0 || node.function->hasAttr("ftlpu.imem_drain_after"))
              return false;
            const auto &part=node.outputs.front();
            auto home=cache.at(key);
            const I word=s.target.memory().bytes_per_word;
            if(part.dtype!="bf16" || part.shape.size()!=2 || part.shape[1]!=2*word ||
               part.shape[0]<=0 || node.out.at(0)!=home ||
               text(home,"hemisphere")!="both" || text(home,"kind")!="fp16_pair_planar" ||
               slices(home).size()!=2 || home.get("partition_row_sides") ||
               field(home,"instruction_count")!=2*part.shape[0] ||
               field(home,"address_stride")!=1 || field(home,"bank_tile_rows") ||
               home.get("storage_shape") || home.get("storage_offset") ||
               home.get("planar_read") || home.get("native_read_home"))return false;
          }
          return true;
        }();
        bool haveEast=false,haveWest=false;
        llvm::SmallVector<mlir::Attribute> pieces;
        mlir::DictionaryAttr firstPlacement;
        std::set<std::tuple<I,I,I,I>> physicalRows;
        bool direct=!value.refs.empty();
        I at=0;
        while(direct && at<value.size()) {
          const auto ref=value.refs[at];
          auto found=cache.find({ref.node,ref.output});
          if(ref.node<0 || found==cache.end()) {direct=false;break;}
          auto p=found->second;
          const auto &part=planner.nodes[ref.node].outputs[ref.output];
          const auto kind=text(p,"kind");
          // A logical update may mix partial planar producers (e.g. RoPE)
          // with complete striped ingress regions. Preserve the latter's
          // native geometry instead of gathering the complete result.
          const auto side=text(p,"hemisphere");
          const I stripe=(side=="both"?4:2)*s.target.memory().bytes_per_word;
          if(ref.index==0 && value.dtype=="bf16" && part.dtype==value.dtype &&
             kind=="fp16_pair_planar" && slices(p).size()==4 &&
             (side=="both" || side=="east" || side=="west") &&
             part.shape.size()==2 && part.shape[1]%stripe==0 &&
             !p.get("storage_shape") && !p.get("storage_offset") && !p.get("dense_attention_role") &&
             !field(p,"bank_tile_rows") && field(p,"address_stride")==1 &&
             part.size()>0 && part.size()<=value.size()-at &&
             field(p,"instruction_count")==part.size()/stripe) {
            for(I j=0;j<part.size() && direct;++j) {
              const auto &next=value.refs[at+j];
              direct=next.node==ref.node && next.output==ref.output && next.index==j;
            }
            for(I h=0;h<2 && direct;++h)if(side=="both" || h==I(side=="west"))
              for(I slice:slices(p))for(I j=0;j<field(p,"instruction_count");++j)
                direct &= physicalRows.emplace(h,slice,field(p,"bank"),field(p,"base_row")+j).second;
            if(!direct)break;
            if(!firstPlacement)firstPlacement=p;
            pieces.push_back(s.change(p,J{{"storage_shape",s.array(part.shape)}}));
            at+=part.size();
            continue;
          }
          bool paired=kind=="fp16_hemisphere_pair_planar" || kind=="fp32_hemisphere_pair_planar";
        // A resident N band alternates banks for consecutive pairs of
        // output words. Split the diagnostic view before resolving a
        // stripe, preserving the original row stride and cropped tail.
        const I bankRows=field(p,"bank_tile_rows");
        const bool bankPair=bankRows && paired && value.dtype=="bf16" &&
            planner.nodes[ref.node].residentWaveHead>=0 && part.shape.size()==2 &&
            part.shape[0]==bankRows && part.shape[1]==4*s.target.memory().bytes_per_word &&
            field(p,"instruction_count")==2*bankRows;
          direct=(!p.get("dense_attention_role") || !llvm::StringRef(text(p,"dense_attention_role")).starts_with("flash_")) && part.dtype==value.dtype && part.shape.size()==2 &&
              slices(p).size()==size_t(value.bytes()) &&
              (paired || kind=="fp16_pair_planar" || kind=="fp32_quad_planar") &&
              !p.get("storage_shape") && (!bankRows || bankPair) &&
              field(p,"address_stride")==1 && ref.index>=0 && ref.index<part.size();
          if(!direct)break;
          const I rows=part.shape[0],columns=part.shape[1];
          const I lanes=s.target.memory().bytes_per_word;
          const I nativeGroup=lanes*(paired?2:1);
          I group=nativeGroup;
          const I column=ref.index%columns,row=ref.index/columns;
          direct=column%lanes==0 && (!paired || (columns%nativeGroup==0 && text(p,"hemisphere")=="both"));
          I count=1;
          while(direct && at+count<value.size() && column+count<columns) {
            const auto next=value.refs[at+count];
            if(next.node!=ref.node || next.output!=ref.output || next.index!=ref.index+count)break;
            ++count;
          }
          if(!direct) break;
          // A logical channel permutation may export only one N32 word of a
          // native N64 pair here. C2C already supports that single-fabric
          // planar binding. Keep bilateral pieces for complete adjacent pairs.
          if(bankPair) {
          count=std::min(count,nativeGroup-column%nativeGroup);
          mlir::NamedAttrList attrs(p);
          attrs.erase("bank_tile_rows");
          attrs.set("bank",s.b.getI64IntegerAttr(field(p,"bank")^(column/nativeGroup)));
          p=attrs.getDictionary(&s.context);
        }
        if(paired && (column%nativeGroup || count<nativeGroup)) {
            count=std::min(count,lanes);
            p=s.change(p,J{{"kind",value.bytes()==2?"fp16_pair_planar":"fp32_quad_planar"},
                           {"hemisphere",(column/lanes)%2?"west":"east"}});
            group=lanes;
            paired=false;
          } else if(paired)count=count/nativeGroup*nativeGroup;
          I offset=column/nativeGroup*rows+row;
          if(useOwners) {
            if(terminalBands.count(ref.node) && row>=rows/4) {
              auto band=terminalBand(ref.node,row);
              p=band.first;
              offset=band.second;
            }
            // The two columns are stored at distinct row offsets even
            // though only one hemisphere has computed each column.
            count=std::min(count,lanes);
            const bool west=column/lanes==planner.nodes[ref.node].pairedColumnReader;
            haveEast|=!west;
            haveWest|=west;
            p=s.change(p,J{{"hemisphere",west?"west":"east"}});
          }
          const I wordsInRun=(count+group-1)/group;
          const I base=field(p,"base_row")+offset;
          if(base+(wordsInRun-1)*rows>=s.target.memory().words_per_bank) {direct=false;break;}
          // Output pieces must not alias within one logical result. A
          // broadcast/repeated view still needs its normal materialization.
          for(I h=0;h<2;++h) if(paired || h==I(text(p,"hemisphere")!="east"))
            for(I slice:slices(p))for(I word=0;word<wordsInRun;++word)
              direct &= physicalRows.emplace(h,slice,field(p,"bank"),base+word*rows).second;
          if(!direct)break;
          p=s.change(p,J{{"base_row",base},{"instruction_count",wordsInRun},
              {"address_stride",useOwners?I(1):rows},{"storage_shape",s.array({1,count})}});
          if(!paired && text(p,"hemisphere")=="both")p=s.change(p,J{{"hemisphere","west"}});
          if(!firstPlacement)firstPlacement=p;
          // Adjacent logical words from one producer form one strided C2C
          // piece. Do not emit a separate diagnostic binding for every row.
          bool merged=false;
          // Each owner-specific piece names one word on its actual side.
          if(!useOwners && !pieces.empty()) {
            auto prior=llvm::cast<mlir::DictionaryAttr>(pieces.back());
            const I words=field(prior,"instruction_count"),more=count/group;
            const I stride=words==1?base-field(prior,"base_row"):field(prior,"address_stride");
            if(count%group==0 && prior.getAs<mlir::ArrayAttr>("storage_shape") &&
               llvm::cast<mlir::IntegerAttr>(prior.getAs<mlir::ArrayAttr>("storage_shape")[1]).getInt()==words*group &&
               stride>0 && text(prior,"kind")==text(p,"kind") &&
               text(prior,"hemisphere")==text(p,"hemisphere") && slices(prior)==slices(p) &&
               field(prior,"bank")==field(p,"bank") &&
               base==field(prior,"base_row")+words*stride && (more==1 || rows==stride)) {
              pieces.back()=s.change(prior,J{{"instruction_count",words+more},{"address_stride",stride},
                  {"storage_shape",s.array({1,(words+more)*group})}});
              merged=true;
            }
          }
          if(!merged)pieces.push_back(p);
          at+=count;
        }
        if(direct && at==value.size() && !pieces.empty() && pieces.size()<=1048576 &&
           (!useOwners || (haveEast && haveWest))) {
          if(useOwners)
            for(Key key:value.refs.producers())localPageExports.insert(key.first);
          auto attrs=mlir::NamedAttrList(firstPlacement.getValue());
          attrs.erase("storage_shape");
          attrs.set("output_pieces",s.b.getArrayAttr(pieces));
          return {attrs.getDictionary(&s.context),value.shape,false};
        }
      }
      // A concatenation of complete native tensors can be exported directly
      // from its producer addresses. C2C packs each piece into the logical
      // output in order, after all consumers have completed.
      auto nativePieces = planner.policies.getAs<mlir::BoolAttr>("ftlpu.native_output_pieces");
      const bool planarDensePieces = !value.refs.empty() && llvm::all_of(value.refs,[&](const Ref &ref) {
        auto found=cache.find({ref.node,ref.output});
        return found!=cache.end() && found->second.get("dense_attention_role") && text(found->second,"dense_attention_role")=="context"
            && text(found->second,"kind")=="fp16_pair_planar";
      });
      if ((persistentKeyPrefix || (!identity && ((nativePieces && nativePieces.getValue()) || planarDensePieces))) &&
          (value.dtype == "f32" || value.dtype == "bf16")) {
        llvm::SmallVector<mlir::Attribute> pieces;
        mlir::DictionaryAttr firstPlacement;
        bool direct = true;
        I offset = 0;
        while (direct && offset < value.size()) {
          const auto ref = value.refs[offset];
          auto found = cache.find({ref.node,ref.output});
          if (ref.node < 0 || found == cache.end()) { direct = false; break; }
          auto p = found->second;
          const auto &part = planner.nodes[ref.node].outputs[ref.output];
          const auto kind = text(p,"kind");
          // Two byte-plane pairs stripe complete BF16 words within a side.
          // A dual-side stripe additionally alternates feature words across
          // hemispheres; both are needed during egress.
          const auto side = text(p,"hemisphere");
          const I stripeWidth = (side=="both" ? 4 : 2)*s.target.memory().bytes_per_word;
          const bool stripedBf16 = value.dtype=="bf16" && part.dtype==value.dtype &&
              kind=="fp16_pair_planar" && slices(p).size()==4 &&
              (side=="east" || side=="west" || side=="both") &&
              field(p,"address_stride")==1 && !p.get("storage_offset") &&
              part.shape.size()==2 && part.shape[1]%stripeWidth==0 &&
              field(p,"instruction_count")==part.size()/stripeWidth;
          direct = (!p.get("dense_attention_role") || text(p,"dense_attention_role")=="context") && (kind == "fp32_quad_planar" || kind == "fp16_pair_planar") &&
              (slices(p).size() == size_t(value.bytes()) || stripedBf16) && part.shape.size() == 2 &&
              !p.get("storage_shape") && !field(p,"bank_tile_rows") &&
              part.size() > 0 && part.size() <= value.size()-offset;
          for (I j = 0; direct && j < part.size(); ++j) {
            const auto item = value.refs[offset+j];
            direct = item.node == ref.node && item.output == ref.output && item.index == j;
          }
          if (!direct) break;
          if (side == "both" && !stripedBf16) p = s.change(p,J{{"hemisphere","west"}});
          for (auto attr : pieces) {
            auto prior = llvm::cast<mlir::DictionaryAttr>(attr);
            if (overlap(prior,p) && field(prior,"base_row") < field(p,"base_row")+field(p,"instruction_count") &&
                field(p,"base_row") < field(prior,"base_row")+field(prior,"instruction_count"))
              direct = false;
          }
          if (!firstPlacement) firstPlacement = p;
          pieces.push_back(s.change(p,J{{"storage_shape",s.array(part.shape)}}));
          offset += part.size();
        }
        if (direct && (pieces.size() > 1 || (persistentKeyPrefix && !pieces.empty()))) {
          auto attrs = mlir::NamedAttrList(firstPlacement.getValue());
          attrs.set("output_pieces",s.b.getArrayAttr(pieces));
          return {attrs.getDictionary(&s.context),value.shape,false};
        }
        if (persistentKeyPrefix)
          throw std::runtime_error("packed attention cache prefix requires complete native producer pieces");
      }
      // A concatenation of matching physical token partitions is only a
      // logical view. Export the native row-partition layout without FU copies.
      if (!identity && value.shape.size() == 2 && value.shape[0] >= 2
          && first.node >= 0 && cache.count({first.node, first.output})) {
        const I half = (value.shape[0] + 1) / 2, width = value.shape[1];
        const auto right = value.refs[half * width];
        auto leftP = cache.at({first.node, first.output});
        auto rightIt = cache.find({right.node, right.output});
        auto rightP = rightIt == cache.end() ? mlir::DictionaryAttr{} : rightIt->second;
        bool partitioned = rightP && right.node >= 0 && text(leftP,"kind") == "fp32_quad_planar"
            && text(rightP,"kind") == "fp32_quad_planar"
            && text(leftP,"hemisphere") == "west" && text(rightP,"hemisphere") == "east"
            && slices(leftP) == slices(rightP) && field(leftP,"base_row") == field(rightP,"base_row")
            && field(leftP,"bank") == field(rightP,"bank")
            && planner.nodes[first.node].parallel >= 0
            && planner.nodes[first.node].parallel == planner.nodes[right.node].parallel;
        for (I j = 0; partitioned && j < value.size(); ++j) {
          const auto ref = value.refs[j], owner = j < half * width ? first : right;
          partitioned = ref.node == owner.node && ref.output == owner.output
              && ref.index == j % (half * width);
        }
        if (partitioned) {
          auto p = s.change(leftP, J{{"kind", "token_partition_planar"}, {"hemisphere", "both"}});
          return {p,value.shape,false};
        }
      }
      // Export a linear tensor view from its actual storage geometry. Runtime
      // already unpacks native distributed matrices, so no FU copy is needed
      // merely to present a flat tensor to the caller.
      if (identity) {
        auto native = cache.at({first.node, first.output});
        const auto kind = text(native, "kind");
        const bool externalPlanar = scalar(native) || kind == "token_partition_planar"
            || kind == "token_partition_east_first_planar" ||
            (kind == "fp16_pair_planar" && slices(native).size() == 2) ||
            kind == "fp32_quad_planar" ||
            kind == "fp16_mxm_distributed_16" ||
            kind == "fp16_mxm_block4_partition_distributed_16" ||
            kind == "fp16_vxm_distributed_16";
        if (!externalPlanar || (native.get("dense_attention_role") && llvm::StringRef(text(native,"dense_attention_role")).starts_with("flash_")))
          identity = false;
      }
      // A narrow logical matrix need not consume a whole MEM row per scalar
      // during diagnostic gathering. Pack its flat order into full vectors;
      // the public logical shape remains in finals and output coverage.
      if(!identity && value.shape.back()%32 && value.size()%32==0)
        value.shape={1,value.size()};
      mlir::DictionaryAttr finalPrototype;
      if (!identity && value.dtype == "bf16"
          && value.size()/s.target.memory().bytes_per_word > s.target.memory().sram_depth_rows
          && value.shape.back() % (4*s.target.memory().bytes_per_word) == 0)
        finalPrototype = s.placement("fp16_pair_planar", {16,17,18,19}, "both", 1, 0,
            value.size()/(4*s.target.memory().bytes_per_word));
      const bool packedPieces = !identity && llvm::all_of(value.refs, [&](const auto &ref) {
        const auto kind = text(cache.at({ref.node, ref.output}), "kind");
        return kind == "fp16_pair_planar" || kind == "fp32_quad_planar";
      });
      mlir::DictionaryAttr p;
      if(identity)p=cache.at({first.node,first.output});
      else {
        // Only re-place an output that already needs gathering. A direct
        // producer binding costs no archive copy and keeps its exact layout.
        if(preferTx && packedPieces && !finalPrototype) {
          std::set<Key> producers;
          for(const auto& ref:value.refs)producers.insert({ref.node,ref.output});
          std::vector<mlir::DictionaryAttr> sources;
          const size_t planes=value.dtype=="f32"?4:2;
          for(auto producer:producers) {
            auto home=cache.at(producer);
            if(slices(home).size()!=planes || field(home,"bank_tile_rows")) {
              sources.clear();break;
            }
            sources.push_back(home);
          }
          if(!sources.empty()) {
            try {
              p=allocate({-3,i},value,"west",1,{}, {},sources);
              usedTxHome=true;
            }
            catch(const GraphSramAllocationFailure&) {
              // No direct-copy destination fits. Preserve the original plan.
            }
          }
        }
        if(!p)p=allocate({-3,i},value,"west",packedPieces?1:-1,finalPrototype);
      }
      V exportedShape=value.shape;
      if (identity) {
        exportedShape=planner.nodes[first.node].outputs[first.output].shape;
        if (auto shape = p.getAs<mlir::ArrayAttr>("storage_shape")) {
          exportedShape.clear();
          for (auto d : shape) exportedShape.push_back(llvm::cast<mlir::IntegerAttr>(d).getInt());
        }
      }
      return {p,std::move(exportedShape),!identity};
    };
    // All exported buffers coexist through HostOutput. An earlier small
    // TX-optimized home can fragment the only legal run for a later large
    // tensor. Choose the complete set before emitting the first copy.
    outputHomes.resize(finals.size());
    // Export homes coexist until HostOutput. Avoid a default-inserted zero
    // lifetime when a later gather consults an earlier final allocation.
    for(I i:externalOutputs)last[{-3,i}]=planner.nodes.size();
    try {
      for(I i:externalOutputs)outputHomes[i]=selectOutputHome(i,true);
    } catch(const GraphSramAllocationFailure &) {
      if(!usedTxHome)throw;
      for(I i=0;i<I(finals.size());++i) {
        cache.erase({-3,i});
        live.erase({-3,i});
      }
      for(I i:externalOutputs)outputHomes[i]=selectOutputHome(i,false);
    }
    live=std::move(tileLive);
  }

  // Decide only after allocation, before publishing or verifying a Tensor.
  // The two adjacent scratch reservations must already abut at the same
  // physical rows. Never extend a lease through an unallocated interval.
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

  mlir::OwningOpRef<mlir::ModuleOp> build() {
    if(std::getenv("FTLPU_GRAPH_PROGRESS"))llvm::errs()<<"graph: building input bindings\n";
    fs::create_directories(directory);
    reserveRecurrentStates();
    // The reserved state lifetime is already part of the whole-graph plan.
    // Upload a nonzero initial image directly there, without an archive copy.
    for (I ni=0;ni<I(planner.nodes.size());++ni) {
      const auto& node=planner.nodes[ni];
      if (!node.recurrent || !node.inputs[5].external()) continue;
      const auto& state=node.inputs[5];
      if (llvm::all_of(state.data,[](uint8_t x){return x==0;})) continue;
      const I index=inputs.size(); inputs.push_back(state);
      s.function.insertArgument(s.function.getNumArguments(),type(&s.context,state),mlir::DictionaryAttr{},s.loc);
      initialStateBindings[ni]=s.binding(state,recurrentStates.at(ni),"input",index,
          "initial_recurrent_state",s.function.getArgument(s.function.getNumArguments()-1));
    }
    // Direct C2C bindings for an isolated attention core have fixed native
    // ports. Reserve their live ranges before placing movable graph constants.
    if (planner.nodes.size()==1) {
      auto &node=planner.nodes.front();
      for (I i=0; i<I(node.in.size()); ++i) {
        if (!node.inputs[i].external() || !node.in[i].get("dense_attention_role")) continue;
        bindDenseIngress(node.inputs[i],node.in[i],node.name+".input"+std::to_string(i));
        overlapExternalBindings[{0,i}]={node.in[i],-1,{}};
      }
    }
    Tensor mask;
    mask.shape = {4, 32};
    mask.dtype = "f32";
    mask.constant = 100000;
    mask.data.resize(4 * 32 * 4);
    for (I tile = 0; tile < 4; ++tile)
      for (I lane = 0; lane < 32; ++lane) {
        float x = lane / 8 == tile ? 1.f : 0.f;
        std::memcpy(mask.data.data() + (tile * 32 + lane) * 4, &x, 4);
      }
    const auto maskHome=s.placement("fp32_quad_planar", range(4,s.linkerScratchSlice()), "east",1,0,4);
    try {
      s.maskPlacement=input(mask,maskHome,"layout_tile_masks",false,I(planner.nodes.size()),
          s.planarTransport()?std::vector<mlir::DictionaryAttr>{}:
          std::vector<mlir::DictionaryAttr>{s.placement("fp32_quad_planar",range(s.linkerScratchSlice()),"east",1,0,1)}).p;
    } catch(const std::runtime_error &error) {
      if(std::string(error.what()).find("graph SRAM allocation failed") == std::string::npos)throw;
      // A large FFN can occupy all upper slices. Only the packer's ping-pong
      // queues (0..7) and staging queues (32..47) must be excluded; ordinary
      // activation queues remain legal when lifetime/row checks permit.
      V excluded=range(8);const auto staging=range(16,32);
      excluded.insert(excluded.end(),staging.begin(),staging.end());
      s.maskPlacement=input(mask,maskHome,"layout_tile_masks",false,I(planner.nodes.size()),
          {s.placement("fp32_quad_planar",excluded,"east",1,0,1)}).p;
    }
    Tensor zero;
    zero.shape = {1, 1};
    zero.dtype = "f32";
    zero.constant = 100001;
    zero.data.resize(4);
    auto zeroP = input(zero,
                       s.placement("fp32_scalar_broadcast_planar",
                                   range(4,s.linkerScratchSlice()), "east", 1, 0, 1),
                       "state_zero_word",false,I(planner.nodes.size()))
                     .p;
    for (I ni = 0; ni < I(planner.nodes.size()); ++ni) {
      auto &node = planner.nodes[ni];
      if (!node.module) {
        if (node.videoGather) { bindVideoGather(ni); continue; }
        if (node.inputs[0].external()) {
          const auto& value=node.inputs[0];
          auto prototype=s.placement(value.dtype=="f32"?"fp32_quad_planar":"fp16_pair_planar",
              value.dtype=="f32"?V{44,45,46,47}:V{44,45},
              node.mirroredJoin?"both":node.headIngressArgument>=0 && !node.headIngressWest?"east":"west",1,0,
              value.shape[0]*((value.shape[1]+s.target.memory().bytes_per_word-1)/s.target.memory().bytes_per_word));
          const I word = s.target.memory().bytes_per_word;
          if(node.partitionQueryIngress)
            prototype=s.change(prototype,J{{"kind","token_partition_east_first_planar"},
                {"instruction_count",value.shape[0]/2*(value.shape[1]/word)}});
          const Key ingressKey{ni,0};
          auto saved=ingressGeometry.find(ingressKey);
          auto geometry=saved!=ingressGeometry.end() ? saved->second : mlir::DictionaryAttr{};
          if (geometry) {
            const I pairs=field(geometry,"word_groups");
            prototype=s.change(prototype,J{{"kind",text(geometry,"layout")},
                {"hemisphere",text(geometry,"hemisphere")},{"instruction_count",field(geometry,"rows_per_group")}});
            if (pairs>1) prototype=s.change(prototype,J{{"slices",s.array(range(2*pairs,32))}});
          }
          auto busy=sharedReadExclusions(ingressKey,node.mirroredJoin ? mirroredJoinQueues(ni) :
              std::vector<mlir::DictionaryAttr>{});
          I rotaryFirst=planner.nodes.size(),rotaryLast=-1;
          if(rotaryTileOverlap())for(I ci=0;ci<I(planner.nodes.size());++ci) {
            const auto &consumer=planner.nodes[ci];
            if(!consumer.planarRotaryDim || !llvm::any_of(consumer.inputs[1].refs,
                [ni](const Ref &r){return r.node==ni;}))continue;
            rotaryFirst=std::min(rotaryFirst,ci);rotaryLast=std::max(rotaryLast,ci);
            // Earlier external producers already have C2C homes; later
            // retained producers will honor the queue reservation below.
            std::set<Key> producers;
            for(const auto &r:consumer.inputs[0].refs)producers.insert({r.node,r.output});
            for(const auto &key:producers)if(auto it=cache.find(key);it!=cache.end())
              if(!llvm::is_contained(busy,it->second))busy.push_back(it->second);
          }
          // Keep retained graph inputs off the native core's destination
          // queues. Row-disjoint storage on the same ICU would still require
          // a two-hop copy through scratch to serialize read and write.
          // Multi-row tensors retain C2C striping: forcing their native
          // queue exclusions can cost more DDR time than the copy saves.
          if(value.shape[0]==1) for (const auto &consumer : planner.nodes)
            for (I ai=0;ai<I(consumer.inputs.size()) && ai<I(consumer.in.size());++ai)
              if (consumer.in[ai].get("dense_attention_role") &&
                  llvm::any_of(consumer.inputs[ai].refs,[&](const Ref &ref){return ref.node==ni;}) &&
                  !llvm::is_contained(busy,consumer.in[ai])) {
                busy.push_back(consumer.in[ai]);
                if(auto segments=consumer.in[ai].getAs<mlir::ArrayAttr>("segments"))
                  for(auto attr:segments) {
                    auto segment=llvm::cast<mlir::DictionaryAttr>(attr);
                    busy.push_back(s.change(consumer.in[ai],J{{"slices",s.array(slices(segment))},
                        {"bank",field(segment,"bank")}}));
                  }
              }
          if(node.headIngressArgument>=0)for(auto& consumer:planner.nodes) {
            if(!consumer.module || consumer.inputs.empty() ||
                !llvm::any_of(consumer.inputs[0].refs,[&](Ref ref){return ref.node==ni;}))continue;
            consumer.function.walk([&](fc::tensor::L2NormTaskOp norm) {
              // Wide SXM simultaneously reads subsequent words and taps
              // earlier transposed data into feedback scratch on both sides.
              const auto scratch=norm.getScratchAllocations();
              if(!scratch.empty()) {
                auto replay=llvm::cast<mlir::DictionaryAttr>(scratch[0]).getAs<mlir::DictionaryAttr>("placement");
                if(replay)busy.push_back(s.change(replay,J{{"hemisphere","both"}}));
              }
            });
          }
          // A projected current row and its external history can be consumed
          // while the next projection reads X. SRAM rows are not independent
          // issue slots on the same MEM ICU. Prevent the history binding
          // allocator from reusing X's queues just because row ranges fit.
          for(I j=ni+1;j<I(planner.nodes.size());++j) {
            const auto& peer=planner.nodes[j];
            if(peer.projectionConvGroup<0 || peer.projectionConvGroup==j ||
               peer.inputs.empty() || !llvm::any_of(peer.inputs[0].refs,
                   [ni](const Ref& ref){return ref.node==ni;}))continue;
            const auto used=projectionSolveQueues(peer.projectionConvGroup);
            for(auto q:used)if(q && !llvm::is_contained(busy,q))busy.push_back(q);
          }
          const auto users=consumersByValue.find(ingressKey);
          const auto residentPolicy=planner.policies.getAs<mlir::BoolAttr>("ftlpu.vxm_output_each");
          const bool inwardTap=residentPolicy && residentPolicy.getValue() &&
              !weightPingPong && !node.mirroredJoin && !node.partitionQueryIngress &&
              value.dtype=="bf16" && value.shape[1]%word==0 && users!=consumersByValue.end() &&
              llvm::any_of(users->second,[&](I user) {
                return planner.nodes[user].mirroredJoin && joinedRegions.count({user,0});
              });
          const auto home=input(value,prototype,node.name,false,
              busy.empty() && !node.mirroredJoin && node.headIngressArgument<0 ? 0:ni,
              busy,false,node.mirroredJoin,node.headIngressArgument>=0 || node.partitionQueryIngress,
              false,{},inwardTap);
          if (saved!=ingressGeometry.end() &&
              (I(slices(home.p).size())!=field(geometry,"word_groups")*value.bytes() ||
               field(home.p,"instruction_count")!=field(geometry,"rows_per_group")))
            throw GraphSramAllocationFailure("C2C word grouping or row count conflicts at "+node.name);
          cache[{ni,0}]=home.p;
          for(I user=ni+1;user<I(planner.nodes.size());++user) {
            const auto &consumer=planner.nodes[user];
            if(consumer.projectionBias && consumer.inputs[1].refs.front().node==ni)
              exclusiveReadQueues.push_back({{-2,home.index},user,user,home.p});
          }
          if(rotaryLast>=0)
            exclusiveReadQueues.push_back({{-2,home.index},rotaryFirst,rotaryLast,home.p});
          if(node.headIngressArgument>=0)
            headIngressReport.push_back(J{{"source_argument",node.headIngressArgument},
               {"binding",home.index},{"offset_bytes",node.headIngressOffset},
               {"size_bytes",value.size()*value.bytes()},{"hemisphere",text(home.p,"hemisphere")}});
        }
        continue;
      }
      bool initialRmsNorm = false;
      if (ni == 0)
        node.function.walk([&](fc::tensor::RmsNormTaskOp) {
          initialRmsNorm = true;
        });
      for (I i = 0; i < I(node.inputs.size()); ++i)
        if (node.inputs[i].external() && !(node.recurrent && i == 5)) {
          if (planner.nodes.size()==1 && node.in[i].get("dense_attention_role")) continue;
          std::vector<mlir::DictionaryAttr> concurrentInputs;
          if(node.projectionSolvePeer>=0)
            concurrentInputs=projectionSolveQueues(node.projectionSolvePeer);
          reserveReaderSources({ni,i},concurrentInputs);
          bool directGramMask = false;
          for (const auto &slot : node.inputSlots[i]) {
            auto mask = llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
            if (!mask || mask.getKind() != "head_mask" ||
                slot.attr != "ftlpu.vector_rhs_placement") continue;
            auto scale = mask.getLhs().getDefiningOp<fc::kernel::VectorAluOp>();
            if (!scale || scale.getKind() != "gram_row_scale") continue;
            // The mask and broadcast beta are read while the product is
            // written. All three streams require distinct physical queues.
            for (const char *name : {"gram_scale.broadcast", "gram_scale.masked"})
              if (auto home = scale->getAttrOfType<mlir::DictionaryAttr>(name))
                concurrentInputs.push_back(slot.reflect(home));
            directGramMask = true;
          }
          // Every Conv coefficient home must reach the native emitter before
          // scheduling, including an independent Conv. Late legacy relocation
          // adjusts only row/bank, so moving an eight-plane coefficient bank
          // there would leave its reads on the old slices and SR latencies.
          const bool convTaps=text(node.in[i],"kind")=="fp16_depthwise_kernel4"
              && !node.inputSlots[i].empty()
              && llvm::all_of(node.inputSlots[i],[](const auto& slot) {
                   return llvm::isa<fc::tensor::DepthwiseConv1DTaskOp>(slot.op);
                 });
          if(convTaps) {
            reserveProjectionConvQueues(ni,concurrentInputs);
            concurrentInputs.insert(concurrentInputs.end(),node.workspaces.begin(),node.workspaces.end());
            // Public native roles are preferences until graph allocation.
            // Protect actual ingress/producer homes, never an unassigned
            // standalone prototype (which can be outside a compact target).
            // Producers not assigned yet will exclude this coefficient home
            // through consumerConcurrentQueues when their request is made.
            if(auto binding=overlapExternalBindings.find({ni,0});binding!=overlapExternalBindings.end())
              concurrentInputs.push_back(binding->second.p);
            for(const auto& ref:node.inputs[0].refs)
              if(auto home=cache.find({ref.node,ref.output});home!=cache.end()
                  && !llvm::is_contained(concurrentInputs,home->second))
                concurrentInputs.push_back(home->second);
            // The native window reads history/projected words at their
            // producer homes rather than node.in[0]. Coefficients arrive
            // on distinct SRs on those very cycles, so they also require
            // independent MEM issue queues.
            // One coefficient upload is shared by the independent requests
            // in this wave. Reserve against *all* their history homes before
            // selecting that upload's queues; a later request may use a
            // different slice pair even though its coefficient bytes match.
            const I leader=node.projectionConvGroup;
            for(I peer=leader+1;leader>=0 && peer<I(planner.nodes.size()) &&
                planner.nodes[peer].projectionConvGroup==leader;++peer) {
              const auto& member=planner.nodes[peer];
              if(member.in.empty() || member.function->hasAttr("ftlpu.depthwise_conv_mirror")!=
                  node.function->hasAttr("ftlpu.depthwise_conv_mirror"))continue;
              Key prev{-1,-1};
              for(const auto& ref:member.inputs[0].refs) {
                Key key{ref.node,ref.output};
                if(key==prev)continue;
                prev=key;
                auto home=cache.find(key);
                if(home!=cache.end() && !llvm::is_contained(concurrentInputs,home->second))
                  concurrentInputs.push_back(home->second);
              }
            }
          }
          const auto fp32InputPolicy=(*node.module)->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_fp32_ingress");
          bool binaryFp32=false;
          if(fp32InputPolicy && fp32InputPolicy.getValue())
            node.function.walk([&](fc::kernel::VectorAluOp op) {
              binaryFp32 |= !op.getUseImmediate() && op.getLhs()!=op.getRhs()
                  && (op.getKind()=="add" || op.getKind()=="subtract"
                      || op.getKind()=="multiply" || op.getKind()=="max" || op.getKind()=="head_last_row_scale_transpose" || op.getKind()=="head_scale" || (op.getKind()=="unit_lower_solve" || op.getKind()=="unit_lower_solve_blocked"));
            });
          // Concurrent fixed-port operands need independent MEM ICU queues,
          // even when the C2C allocator could place them in disjoint rows.
          if(binaryFp32 || !node.function.getOps<fc::kernel::ScaledMatvecOp>().empty())
            for(I earlier=0;earlier<i;++earlier)
              concurrentInputs.push_back(externalVectorHomes.count({ni,earlier})
                  ? externalVectorHomes.at({ni,earlier}) : node.in[earlier]);
          bool planarGamma=false;
          if(ni>0 && i==1 && node.inputSlots[i].size()==1)
            if(auto norm=llvm::dyn_cast<fc::tensor::RmsNormTaskOp>(node.inputSlots[i][0].op))
              if(auto flag=norm.getConfig().getAs<mlir::BoolAttr>("planar_streaming"))
                planarGamma=flag.getValue() && slices(node.in[i]).size()==2;
          if(planarGamma) {
            concurrentInputs.push_back(node.in[0]);
            concurrentInputs.insert(concurrentInputs.end(),node.workspaces.begin(),node.workspaces.end());
            concurrentInputs.insert(concurrentInputs.end(),node.out.begin(),node.out.end());
          }
          const bool directIngress = directGramMask || (initialRmsNorm &&
                    (text(node.in[i], "kind") == "fp16_mxm_distributed_16" ||
                     text(node.in[i], "kind") == "fp16_pair_planar" ||
                     text(node.in[i], "kind") == "fp16_vxm_gamma_broadcast"))
                    || (ni == 0
                        && (text(node.in[i], "kind") == "fp16_mxm_distributed_16"
                            || (node.ffn && i == 0 &&
                                text(node.in[i], "kind") == "fp16_mxm_activation_planar")));
          auto prior=input(node.inputs[i], node.in[i],
                node.name + ".input" + std::to_string(i), directIngress,
                node.ffn ? I(planner.nodes.size()) : ni,
                concurrentInputs,node.projectionSolvePeer>=0,false,false,planarGamma);
          // Preserve this exact upload binding even if the consumer's copy
          // destination is subsequently relocated. Re-keying input() from a
          // new staging slice would otherwise create another initial upload.
          overlapExternalBindings[{ni,i}]=prior;
          if (directIngress && (text(prior.p,"kind")=="fp16_pair_planar" ||
                                text(prior.p,"kind")=="fp32_quad_planar"))
            externalVectorHomes[{ni,i}]=prior.p;
          if(planarGamma) {
            externalVectorHomes[{ni,i}]=prior.p;
            overlapExternalBindings[{ni,i}]=prior;
          }
          if(convTaps) {
            externalVectorHomes[{ni,i}]=prior.p;
            overlapExternalBindings[{ni,i}]=prior;
            // The coefficient and activation ports read concurrently. The
            // activation producer is assigned later, so row-disjoint live
            // allocations are insufficient: publish the actual coefficient
            // read queues for this execution interval before planning any
            // producer/input staging home. Mirrored/overlapped peers share
            // the same interval and must honor each other's reservations.
            I begin=ni,end=ni;
            if(node.parallel>=0) {
              while(begin>0 && planner.nodes[begin-1].parallel==node.parallel)--begin;
              while(end+1<I(planner.nodes.size()) && planner.nodes[end+1].parallel==node.parallel)++end;
            }
            if(node.projectionConvGroup>=0) {
              begin=std::min(begin,node.projectionConvGroup);
              while(end+1<I(planner.nodes.size()) &&
                  planner.nodes[end+1].projectionConvGroup==node.projectionConvGroup)++end;
            }
            exclusiveReadQueues.push_back({{-2,prior.index},begin,end,prior.p});
          }
          if(node.projectionSolvePeer>=0) {
            overlapExternalBindings[{ni,i}]=prior;
            // Resolve configurable native inputs before emitting their read
            // domains. Late bank relocation would invalidate queue isolation.
            const auto kind=text(prior.p,"kind");
            if(kind==text(node.in[i],"kind") &&
                text(prior.p,"hemisphere")==text(node.in[i],"hemisphere") &&
                (kind=="token_partition_planar" || kind=="token_partition_east_first_planar"))
              externalVectorHomes[{ni,i}]=prior.p;
          }
          // Packed VXM inputs have configurable slice/base addresses. Read
          // the lifetime-safe C2C home directly instead of copying the whole
          // tensor back into the emitter's provisional input slots.
          if (!node.inputSlots[i].empty() &&
              llvm::all_of(node.inputSlots[i],[&](const auto &slot) {
                if(llvm::isa<fc::kernel::VectorAluOp,fc::kernel::ScaledMatvecOp>(slot.op)) return true;
                auto projection=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(slot.op);
                return i==0 && projection && projection.getKind()=="linear";
              }) && text(prior.p,"kind")==text(node.in[i],"kind") &&
              text(prior.p,"hemisphere")==text(node.in[i],"hemisphere") &&
              (text(prior.p,"kind")=="fp32_quad_planar" ||
               text(prior.p,"kind")=="fp16_pair_planar"))
            externalVectorHomes[{ni,i}]=prior.p;
          // Linear projection's activation read domains accept arbitrary
          // slices/base/bank. All pages can use the immutable C2C home; a
          // provisional bank-0 address is not an execution requirement.
          if(i==0 && !node.inputSlots[i].empty() &&
              llvm::all_of(node.inputSlots[i],[](const auto &slot) {
                auto projection=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(slot.op);
                return projection && projection.getKind()=="linear";
              }) && text(prior.p,"kind")=="fp16_pair_planar" && slices(prior.p).size()==2
              && text(prior.p,"hemisphere")=="both" && !prior.p.get("storage_shape"))
            externalVectorHomes[{ni,i}]=prior.p;
        }
    }
    // A returned graph argument has no FU producer. Bind its readback to a
    // real ingress allocation that externalLastUse retains until graph exit.
    std::map<I, Static> returnedInputs;
    for (I i : externalOutputs) {
      const auto &value = finals[i];
      if (!value.external()) continue;
      if (!value.sourceContiguous || (value.dtype != "bf16" && value.dtype != "f32" && value.dtype != "f16"))
        throw std::runtime_error("external result requires a contiguous floating-point input view");
      const auto planar = value.bytes() == 4 ? "fp32_quad_planar" : "fp16_pair_planar";
      for (const auto &entry : statics) {
        const auto &binding = entry.second;
        const auto &src = inputs.at(binding.index);
        if (src.constant == value.constant && src.sourceContiguous &&
            src.sourceOffset == value.sourceOffset && src.shape == value.shape &&
            src.dtype == value.dtype && text(binding.p,"kind") == planar &&
            slices(binding.p).size() == size_t(value.bytes()) && !binding.p.get("storage_shape") &&
            !field(binding.p,"bank_tile_rows")) {
          returnedInputs.emplace(i,binding);
          break;
        }
      }
      if (!returnedInputs.count(i)) {
        const I lanes = s.target.memory().bytes_per_word;
        const I width = value.shape.back();
        const I rows = value.size() / width * ((width + lanes - 1) / lanes);
        auto home = s.placement(planar,range(value.bytes()),"west",1,0,rows);
        returnedInputs.emplace(i,input(value,home,"returned_input"+std::to_string(i),
                                      true,I(planner.nodes.size()),{},false,false,true));
      }
    }
    if(std::getenv("FTLPU_GRAPH_PROGRESS"))llvm::errs()<<"graph: planning retained memory\n";
    // Immutable tile scales are ordinary planar C2C inputs. Reserve them
    // before activation/temporary planning so every consumer sees a stable row.
    // A scale table can serve several token stripes. Rank candidates against
    // every known activation home before allocating the one shared upload.
    llvm::DenseMap<mlir::Attribute,V> scaleActivationSlices;
    for (I n:independentProjectionScales) {
      auto home=externalVectorHomes.find({n,0});
      auto incoming=overlapExternalBindings.find({n,0});
      if (home==externalVectorHomes.end() && incoming==overlapExternalBindings.end()) continue;
      auto placement=home!=externalVectorHomes.end()?home->second:incoming->second.p;
      auto op=llvm::cast<fc::tensor::ProjectionTaskOp>(planner.nodes[n].inputSlots[0][0].op);
      auto &ports=scaleActivationSlices[op.getConfig().get("rhs_block_scales")];
      for (I slice:slices(placement))
        if (!llvm::is_contained(ports,slice)) ports.push_back(slice);
      // A following page can consume its scales while the previous page
      // is still reading its last activation stripe.
      const I group=planner.nodes[n].projectionWeightGroup;
      if(n>0 && group>=0 && planner.nodes[n-1].projectionWeightGroup>=0 &&
         planner.nodes[n-1].projectionWeightGroup!=group)
        for(I j=n-1;j>=0 && planner.nodes[j].projectionWeightGroup==planner.nodes[n-1].projectionWeightGroup;--j)
          if(auto previous=externalVectorHomes.find({j,0});previous!=externalVectorHomes.end())
            for(I slice:slices(previous->second))
              if(!llvm::is_contained(ports,slice))ports.push_back(slice);
    }
    // Keep a single upload for an immutable table reused across stripes.
    // On interleaved projections, adjacent tables can share a planar C2C
    // binding. Only the upload is shared: each IW port reads its own
    // subrange, in exactly the original K and N order.
    struct ScaleRange {
      mlir::DenseF32ArrayAttr values;
      std::string name;
      std::vector<fc::tensor::ProjectionTaskOp> users;
      bool fuse;
    };
    std::vector<ScaleRange> tables;
    llvm::DenseMap<mlir::Attribute,size_t> tableIndex;
    for (auto &node : planner.nodes) if (node.module)
      for (auto op : node.function.getOps<fc::tensor::ProjectionTaskOp>()) {
        auto scales=op.getConfig().getAs<mlir::DenseF32ArrayAttr>("rhs_block_scales");
        const auto element=op.getWeight().getType().getElementType();
        // E8M0 powers of two are exact on the existing BF16 parameter
        // port. Weight bytes remain E4M3FN through the native MXM load.
        if(!scales || (!element.isInteger(8) && !llvm::isa<mlir::Float8E4M3FNType>(element))) continue;
        auto [pos,inserted]=tableIndex.try_emplace(scales,tables.size());
        // During a resident K handoff the next scale is read while the
        // previous page is still streaming activations. Allocate the table
        // against every active port, even across table packing boundaries.
        const bool fuse=element.isInteger(8) && op.getConfig().get("acc_reduction") &&
            (op.getConfig().contains("resident_k_chain") ||
             (planner.packActivationScales && op.getConfig().get("resident_activation_overlap")));
        if(inserted)tables.push_back({scales,node.name+".w8_scales",{},fuse});
        auto &range=tables[pos->second];
        range.fuse &= fuse;
        range.users.push_back(op);
      }
    for (size_t first=0;first<tables.size();) {
      const I word=s.target.memory().bytes_per_word;
      I rows=tables[first].values.size();
      size_t end=first+1;
      // Limit contiguous reservations so a group does not monopolize a
      // bank. Exclude the union of all concurrent activation read ports.
      const I limit=s.target.memory().words_per_bank/4;
      while(tables[first].fuse && end<tables.size() && tables[end].fuse &&
            rows+tables[end].values.size()<=limit)rows+=tables[end++].values.size();
      Tensor table;
      table.shape={rows,word}; table.dtype="bf16"; table.constant=100001;
      table.data.resize(rows*word*2);
      V ports;
      I row=0;
      for(size_t i=first;i<end;++i) {
        if(llvm::any_of(tables[i].users,[](auto op) {return op.getConfig().contains("resident_k_chain");}))
          for(const auto &item:scaleActivationSlices)
            for(I slice:item.second)if(!llvm::is_contained(ports,slice))ports.push_back(slice);
        for(I slice:scaleActivationSlices.lookup(tables[i].values))
          if(!llvm::is_contained(ports,slice))ports.push_back(slice);
        for(float scale:tables[i].values.asArrayRef()) {
          if(!std::isfinite(scale) || scale<=0)throw std::runtime_error("invalid W8 block scale");
          const auto bits=ftlpu::Bf16::from_float(scale).bits();
          for(I lane=0;lane<word;++lane)std::memcpy(table.data.data()+2*(row*word+lane),&bits,2);
          ++row;
        }
      }
      auto proto=s.placement("fp16_pair_planar",range(2),"both",1,0,rows);
      auto home=input(table,proto,tables[first].name,true,I(planner.nodes.size()),
                      {},false,true,false,false,ports).p;
      row=0;
      for(size_t i=first;i<end;++i) {
        const I count=tables[i].values.size();
        auto view=count==rows ? home : s.change(home,J{{"base_row",field(home,"base_row")+row},
                                                       {"instruction_count",count}});
        for(auto op:tables[i].users) {
          mlir::NamedAttrList cfg(op.getConfig());
          cfg.set("w8_scale_home",view);
          op->setAttr("config",cfg.getDictionary(&s.context));
        }
        row+=count;
      }
      first=end;
    }
    // The later input binding is a physical decision, reconstructed on
    // every Plan replay before comparing any supplied Tensor program.
    for(auto &n:planner.nodes)if(n.function) {
      n.function->removeAttr("ftlpu.split_half_rhs");
      n.function->removeAttr("ftlpu.projected_row_lhs");
      n.function->removeAttr("ftlpu.projected_row_rhs");
      n.function->removeAttr("ftlpu.retained_row_rhs");
      n.function->removeAttr("ftlpu.retained_row_lhs");
    }
    planMemory();
    for(auto &n:planner.nodes)if(n.function) {
      n.function->removeAttr("ftlpu.peer_receive_halves");
      n.function->removeAttr("ftlpu.split_seed_write");
      n.function->removeAttr("ftlpu.split_seed_read");
    }
    std::set<I> deferredPeerColumns;
    for(I i=0;i<I(planner.nodes.size());++i) {
      auto &n=planner.nodes[i];
      if(n.function)n.function->removeAttr("ftlpu.split_peer_rhs");
      if(i>=2 && n.preferSplitPeerRhs && bindSplitPeerRhs(i))
        deferredPeerColumns.insert(i-2);
    }
    for (const auto &[ni,region]:localSumRhs) {
      const auto &n=planner.nodes.at(ni);
      const auto r=n.inputs[0].refs.front();
      if (n.in[0]!=cache.at({r.node,r.output}) || n.in[1]!=localRowSumView(ni,1) ||
          overlap(n.in[0],n.in[1]) || retainedOutputHomes.count(region.source))
        throw GraphSramAllocationFailure("return to planning: local sum source changed at "+n.name);
      for (I arg=0;arg<2;++arg)
        if (!n.stagedInputs.at(arg) || n.inputSlots.at(arg).empty() ||
            llvm::any_of(n.inputSlots.at(arg),[&](const auto &slot){
              return !slot.op || slot.get()!=n.in.at(arg);
            }) || overlap(n.in.at(arg),n.out.at(0)))
          throw GraphSramAllocationFailure("return to planning: local sum port changed at "+n.name);
    }
    for (const auto &[port,region]:pageSumReads) {
      const auto [ni,arg,group]=port;
      const auto &n=planner.nodes.at(ni);
      if (n.pairedPageSum) continue;
      if (group!=0 || !n.stagedInputs.at(arg) || n.in.at(arg)!=localRowSumView(ni,arg) ||
          n.inputSlots.at(arg).empty() || llvm::any_of(n.inputSlots.at(arg),[&](const auto &slot){
            return !slot.op || slot.get()!=n.in.at(arg);
          }) ||
          overlap(n.in.at(0),n.in.at(1)) || overlap(n.in.at(arg),n.out.at(0)))
        throw GraphSramAllocationFailure("return to planning: lost local sum read at "+n.name);
    }
    for (const auto &[port,read]:serialMatrixReads) {
      const auto &node=planner.nodes[port.first];
      if (!node.stagedInputs[port.second])
        throw GraphSramAllocationFailure("cannot retain "+read.contract+" at "+node.name+
            " operand "+std::to_string(port.second)+" on its producer MEM queue");
      for (I other=0;other<I(node.in.size());++other)
        if (separatePlanarPorts(node,port.second,other) && overlap(node.in[port.second],node.in[other]))
          throw GraphSramAllocationFailure("simultaneous planned reads share a MEM ICU at "+node.name);
    }
    for (const auto &[port,previous]:flashKvPreparation) {
      const auto &n=planner.nodes[port.first];
      if (previous>=0 && n.in[port.second]!=planner.nodes[previous].in[port.second])
        throw GraphSramAllocationFailure("resident Flash K/V port changed binding at "+n.name+
            " input "+std::to_string(port.second));
    }
    for (const auto &[port,handoff]:planarHandoffs) {
      const auto &node=planner.nodes[port.first];
      if (node.inputs[port.second].dtype!="f32") continue;
      if (!node.stagedInputs[port.second] ||
          node.in[port.second]!=withPlanarRead(cache.at(handoff.source),handoff.view))
        throw GraphSramAllocationFailure("cannot realize saved FP32 word view at "+node.name);
      for (I j=0;j<I(node.in.size());++j)
        if (separatePlanarPorts(node,port.second,j) && overlap(node.in[port.second],node.in[j]))
          throw GraphSramAllocationFailure("simultaneous FP32 reads share a MEM ICU at "+node.name);
    }
    for (const auto &[port,source]:independentMatrixPorts) {
      const auto &n=planner.nodes[port.first];
      if (!n.stagedInputs.at(port.second) || n.in.at(port.second)!=cache.at(source))
        throw GraphSramAllocationFailure("contraction lost its planned direct MEM input at "+n.name+
            " operand "+std::to_string(port.second)+"; replan its simultaneous reads");
    }
    for (const auto &[key, required] : constrainedHomes) {
      auto home=cache.at(key);
      if (text(home,"kind")!=required.first || text(home,"hemisphere")!=required.second)
        throw GraphSramAllocationFailure("cannot bind "+planner.nodes[key.first].name+" result "+
            std::to_string(key.second)+" to the planned "+required.first+" layout on "+required.second+
            "; placed "+text(home,"kind")+" on "+text(home,"hemisphere"));
    }
    // Check read-port conflicts before publishing a physical Tensor.
    auto handoffReport=reportPlanarHandoffs();
    bindPublicOutputs(returnedInputs);
    for(I index:terminalBands) {
      if(!localPageExports.count(index))
        throw GraphSramAllocationFailure("separate output bands need complete owner-specific reads");
      planner.nodes[index].function->setAttr("ftlpu.keep_row_chain_output",s.b.getUnitAttr());
    }
    peerRelayBindings=bindPeerRelays();
    return boundTensorGraph(zeroP,returnedInputs,deferredPeerColumns,handoffReport);
  }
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
  mlir::NamedAttrList policies;
  if(auto attr=module->getAttr("ftlpu.graph_schedule_overlap"))
    policies.set("ftlpu.graph_schedule_overlap",attr);
  auto streamVxm = module->getAttrOfType<mlir::BoolAttr>("ftlpu.vxm_output_each");
  auto boundaryRne=module->getAttrOfType<mlir::BoolAttr>("ftlpu.vxm_rne_boundaries");
  // NVX1 is the only executable vector format. Decide this before
  // partitioning: conversion frames change ownership and live ranges.
  const bool hasVectorWork=llvm::any_of(function.front(),[](mlir::Operation &op) {
    return llvm::isa<fc::kernel::BiasAddOp,fc::kernel::VectorAluOp,
        fc::kernel::SoftmaxOp,fc::kernel::FlashAttentionOp,fc::kernel::RmsNormOp,
        fc::kernel::ElementwiseOp,fc::kernel::L2NormOp,fc::kernel::LayerNormOp,
        fc::kernel::GridRotaryRmsNormOp,fc::kernel::RopeOp,fc::kernel::MultiAxisRopeOp,
        fc::kernel::DenseAttentionOp,fc::kernel::AttentionCoreOp,fc::kernel::SwishOp,
        fc::kernel::SigmoidMultiplyOp,fc::kernel::SwigluOp,fc::kernel::ScaledMatvecOp,
        fc::kernel::DepthwiseConv1DOp,fc::kernel::GatedDeltaRuleOp>(op);
  }) || planner.canUseResidentHc(function);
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
  // Wide gated projections can additionally keep native output pieces.
  const auto gated=[&]() {
    const auto word=target->memory().bytes_per_word;
    if(word<=32 || word!=target->throughput().mxm_rows ||
       target->streams().streams_per_direction<28) return false;
    auto spill=function->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_bf16_spill");
    if(!spill)spill=module->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_bf16_spill");
    auto legacy=module->getAttrOfType<mlir::BoolAttr>("ftlpu.norm_distributed16");
    if((spill && !spill.getValue()) || (legacy && legacy.getValue()))return false;
    bool product=false;
    for(auto &op:function.front()) {
      if(llvm::isa<fc::kernel::ReshapeOp,fc::kernel::TransposeOp,
                   fc::kernel::SliceRowsOp,mlir::func::ReturnOp>(op)) continue;
      if(auto mm=llvm::dyn_cast<fc::kernel::MatmulOp>(op)) {
        if(!mm->hasAttr("rhs_block_scales") ||
           !mm.getLhs().getType().getElementType().isBF16() ||
           !mm.getRhs().getType().getElementType().isInteger(8) ||
           !mm.getResult().getType().getElementType().isF32()) return false;
        continue;
      }
      auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(op);
      if(!alu || alu.getReduce() || !alu.getResult().getType().getElementType().isBF16() ||
         alu.getResult().getType().getRank()!=2) return false;
      if(alu.getKind()=="cast" && alu.getUseImmediate() &&
         alu.getLhs().getDefiningOp<fc::kernel::MatmulOp>()) continue;
      if(alu.getLhs().getType()!=alu.getResult().getType()) return false;
      if(alu.getKind()=="silu" && alu.getUseImmediate()) continue;
      if(alu.getKind()!="multiply" || alu.getUseImmediate() ||
         alu.getRhs().getType()!=alu.getLhs().getType() ||
         !alu->hasAttr("ftlpu.vector_require_fp32")) return false;
      auto active=alu.getLhs().getDefiningOp<fc::kernel::VectorAluOp>();
      if(!active || active.getKind()!="silu") return false;
      product=true;
    }
    return product;
  };
  const bool allowNativeVxm=ftlpu::hw::config::kSxmUseFifo && (!widePolicy || widePolicy.getValue()) &&
      (!spillRne || !spillRne.getValue()) && (!fp32Ingress || fp32Ingress.getValue()) &&
      ((!streamVxm && !boundaryRne) || (streamVxm && streamVxm.getValue() &&
       boundaryRne && boundaryRne.getValue()));
  planner.residentHeadRotary=allowNativeVxm && planner.canUseResidentHeadRotary(function);
  const bool gatedProjection=allowNativeVxm && gated();
  const bool allowNativeVideo=allowNativeVxm && !module->hasAttr("ftlpu.norm_distributed16") &&
      !module->hasAttr("ftlpu.vector_bf16_spill") && !function->hasAttr("ftlpu.vector_bf16_spill");
  planner.shortVideoIngress=allowNativeVideo && planner.canPackShortVideo(function);
  planner.videoEgress=allowNativeVideo && planner.canUnpackNormalizedVideo(function);
  const bool savedShort=suppliedPlan && suppliedPlan->hasAttr("ftlpu.plan.short_biased_attention");
  planner.shortBiasedAttention=allowNativeVideo && (!suppliedPlan || savedShort) &&
      planner.canUseShortBiasedAttention(function);
  if(savedShort && (!planner.shortBiasedAttention ||
     !suppliedPlan->getAttrOfType<mlir::UnitAttr>("ftlpu.plan.short_biased_attention")))
    throw std::runtime_error("invalid short biased attention plan");
  if (planner.residentHeadRotary || gatedProjection || planner.shortVideoIngress || planner.videoEgress || planner.shortBiasedAttention) {
    streamVxm=boundaryRne=mlir::BoolAttr::get(&context,true);
    if(gatedProjection || planner.shortVideoIngress || planner.videoEgress || planner.shortBiasedAttention) policies.set("ftlpu.native_output_pieces",streamVxm);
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
  if(planner.shortBiasedAttention)
    (*planner.kernelHandoffPlan)->setAttr("ftlpu.plan.short_biased_attention",mlir::UnitAttr::get(&context));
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
