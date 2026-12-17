#include "KernelToTensorLowering.hpp"
#include "ftlpu/compiler/Dialect/Tensor/IR/fixed_task_ports.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/kernel_regions.hpp"
#if FTLPU_HAS_NMX2_PROJECTION
#include "ftlpu/compiler/Dialect/Plan/Analysis/moe_matmul.hpp"
#endif
#include "mlir/Pass/PassManager.h"
#include "ftlpu/compiler/Dialect/Kernel/Analysis/decoder_graph.hpp"

#include "ftlpu/compiler/Dialect/Kernel/IR/kernel_dialect.hpp"
#include "ftlpu/compiler/Dialect/Tensor/Analysis/attention_core_binding.hpp"
#include "ftlpu/compiler/Dialect/Tensor/Analysis/physical_memory_allocator.hpp"
#include "ftlpu/compiler/Dialect/Tensor/Analysis/planar_word_binding.hpp"
#include "ftlpu/compiler/Support/float_format.hpp"
#include "ftlpu/compiler/Transforms/passes.hpp"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

#include "AttentionCoreBinding.inc"

namespace ftlpu::compiler {
namespace {
using namespace tensor_lowering;

class BindNativePlanPass final
    : public mlir::PassWrapper<BindNativePlanPass, mlir::OperationPass<mlir::func::FuncOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BindNativePlanPass)

    BindNativePlanPass() = default;
    BindNativePlanPass(mlir::ModuleOp plan, int64_t weightBank)
        : plan_(plan), weight_bank_(weightBank)
    {
    }

    llvm::StringRef getArgument() const final { return "ftlpu-bind-native-plan"; }
    llvm::StringRef getDescription() const final
    {
        return "Bind a verified native Plan to physical Tensor ports and workspaces";
    }

    void runOnOperation() final
    {
        mlir::func::FuncOp function = getOperation();
        plan::NativeBinding binding;
        auto &decoderGraph=binding.graph;
        try { binding=plan::bindNativeFunction(plan_,function); }
        catch (const std::exception &error) { function.emitError(error.what()); signalPassFailure(); return; }
        for (auto &[root,ports]:binding.ffnInterfaces) root->setAttr("ftlpu.ffn_interface",ports);
        if (auto layout=plan_->getAttr("ftlpu.plan.vector_operand_layout"))
            function->setAttr("ftlpu.vector_operand_layout",layout);
        if (auto ports=plan_->getAttr("ftlpu.plan.projection_ports"))
            (*function.getOps<kernel::MatmulOp>().begin())->setAttr("ftlpu.projection_ports",ports);
        if (auto resources=plan_->getAttrOfType<mlir::ArrayAttr>("ftlpu.plan.depthwise_resources"))
            for (auto [op,geometry]:llvm::zip(function.getOps<kernel::DepthwiseConv1DOp>(),resources))
                op->setAttr("ftlpu.depthwise_geometry",geometry);
        if (auto resources=plan_->getAttrOfType<mlir::ArrayAttr>("ftlpu.plan.rms_resources"))
            for (auto [op,geometry]:llvm::zip(function.getOps<kernel::RmsNormOp>(),resources))
                op->setAttr("ftlpu.rms_geometry",geometry);
        if (auto resources=plan_->getAttrOfType<mlir::ArrayAttr>("ftlpu.plan.l2_resources"))
            for (auto [op,geometry]:llvm::zip(function.getOps<kernel::L2NormOp>(),resources))
                op->setAttr("ftlpu.l2_port_geometry",geometry);
        if (auto stages=plan_->getAttr("ftlpu.plan.vector_chains")) function->setAttr("ftlpu.vector_chain_geometry",stages);
        if (auto ports=plan_->getAttrOfType<mlir::ArrayAttr>("ftlpu.plan.mxm_k_tile_ports"))
            for (auto [op,geometry]:llvm::zip(function.getOps<kernel::VectorAluOp>(),ports))
                op->setAttr("ftlpu.mxm_k_tile_geometry",geometry);
        if (auto ports=plan_->getAttrOfType<mlir::DictionaryAttr>("ftlpu.plan.vector_ports"))
            function->setAttr("ftlpu.vector_port_geometry",ports);
        if (auto choices=plan_->getAttrOfType<mlir::ArrayAttr>("ftlpu.plan.delta_rule_resources"))
            for (auto [op,choice]:llvm::zip(function.getOps<kernel::GatedDeltaRuleOp>(),choices))
                op->setAttr("ftlpu.delta_rule_geometry",choice);
        if (auto resources=plan_->getAttrOfType<mlir::ArrayAttr>("ftlpu.plan.scaled_matvec_resources"))
            for (auto [op,geometry]:llvm::zip(function.getOps<kernel::ScaledMatvecOp>(),resources))
                op->setAttr("ftlpu.scaled_matvec_resources",geometry);
        if (!function.getBody().hasOneBlock()) {
            function.emitError("MEM lifetime allocation currently requires a single-block function");
            signalPassFailure();
            return;
        }

        auto target_model =
            target::LPUTargetModel::from_operation(function);
        if (mlir::failed(target_model)) {
            signalPassFailure();
            return;
        }
        const target::LPUTargetModel& target = *target_model;
        llvm::SmallVector<kernel::AttentionCoreOp> cores;
        function.walk([&](kernel::AttentionCoreOp core) { cores.push_back(core); });
        if (!cores.empty()) {
            // A graph-scheduler node owns this complete physical workspace;
            // unrelated operators must remain separate nodes so their live
            // intervals cannot silently overlap the native attention plan.
            if (cores.size() != 1 || function.getNumArguments() != cores.front()->getNumOperands()
                || llvm::any_of(function.getBody().front(), [&](mlir::Operation& op) {
                    return &op != cores.front().getOperation()
                        && !llvm::isa<mlir::func::ReturnOp>(op);
                })) {
                function.emitError("attention_core memory planning requires an isolated Q/K/V core with optional sink tensor");
                signalPassFailure();
                return;
            }
            mlir::OpBuilder builder(function.getContext());
            auto core = cores.front();
            mlir::NamedAttrList config(core.getConfig());
            config.set("kv_cache_resident_tokens", config.get("kv_seq_len"));
            auto configuration = config.getDictionary(builder.getContext());
            mlir::FailureOr<mlir::DictionaryAttr> memory = mlir::failure();
            try {
                auto resources=plan_->getAttrOfType<mlir::DictionaryAttr>("ftlpu.plan.flash_resources");
                if (!resources) resources=plan_->getAttrOfType<mlir::DictionaryAttr>("ftlpu.plan.dense_attention_resources");
                if (!resources) throw std::runtime_error("missing attention port table");
                memory = tensor::bindAttentionCoreMemory(builder, configuration, target, resources);
            } catch (const std::runtime_error &error) {
                core.emitError("Plan -> Tensor requires replanning: ") << error.what();
                signalPassFailure();
                return;
            }
            if (mlir::failed(memory)) {
                core.emitError("cannot allocate native attention QK/softmax/PV memory within the supported shape and target capacity");
                signalPassFailure();
                return;
            }
            core->setAttr("config", configuration);
            core->setAttr("memory_plan", *memory);
            return;
        }
        if (!function.getOps<kernel::IndexerScoreOp>().empty() ||
            !function.getOps<kernel::Top512IndicesOp>().empty()) {
            llvm::SmallVector<mlir::Operation *> operations;
            for (auto &op : function.front()) operations.push_back(&op);
            for (auto region : plan_.getOps<plan::PlanRegionOp>()) {
                auto *op = operations[region.getIdAttr().getInt()];
                auto geometry = region->getAttrOfType<mlir::DictionaryAttr>("csa2");
                if (!geometry) {
                    op->emitError("CSA2 requires an isolated Indexer, selector, or their direct connection");
                    signalPassFailure(); return;
                }
                const bool indexer = llvm::isa<kernel::IndexerScoreOp>(op);
                mlir::OpBuilder b(op);
                auto abi = tensor::csa2Ports(b, indexer);
                mlir::NamedAttrList ports;
                for (auto role : geometry.getAs<mlir::ArrayAttr>("roles").getAsRange<mlir::StringAttr>()) {
                    auto physical = abi.getAs<mlir::DictionaryAttr>(role.getValue());
                    if (!physical) {
                        op->emitError("Plan -> Tensor cannot bind CSA2 port ") << role;
                        signalPassFailure(); return;
                    }
                    ports.set(role.getValue(), physical);
                }
                mlir::OperationState state(op->getLoc(), indexer ?
                    tensor::IndexerScoreTaskOp::getOperationName() : tensor::Top512TaskOp::getOperationName());
                state.addOperands(op->getOperands());
                state.addTypes(op->getResultTypes());
                state.addAttribute("physical_ports", ports.getDictionary(b.getContext()));
                const auto key = indexer ? "groups_per_page" : "pack_limit";
                state.addAttribute(key, geometry.get(key));
                if (indexer) state.addAttribute("ftlpu.weight_buffers", geometry.get("weight_buffers"));
                op->replaceAllUsesWith(b.create(state));
                op->erase();
            }
            return;
        }
        for (auto &op : llvm::make_early_inc_range(function.front())) {
            bool page=llvm::isa<kernel::PackedFp4ProjectionOp>(op);
            if (!page && !llvm::isa<kernel::MoeOp>(op)) continue;
            if (function.front().getOperations().size()!=2 || !llvm::isa<mlir::func::ReturnOp>(function.front().back())) {
                op.emitError("fixed device task requires an isolated region"); signalPassFailure(); return;
            }
            mlir::OpBuilder b(&op);
            mlir::OperationState state(op.getLoc(),page ? tensor::PackedFp4PageTaskOp::getOperationName() :
                                                       tensor::MoeTileTaskOp::getOperationName());
            state.addOperands(op.getOperands()); state.addTypes(op.getResultTypes());
            state.addAttributes(op.getAttrs());
            auto abi=page?tensor::packedPagePorts(b):tensor::expertTilePorts(b);
            mlir::NamedAttrList ports;
            auto roles=plan_->getAttrOfType<mlir::ArrayAttr>("ftlpu.plan.fixed_port_roles");
            if (!roles || roles.size()!=abi.size()) {
                op.emitError("missing fixed device port roles in Plan"); signalPassFailure(); return;
            }
            for (auto entry:roles) {
                auto role=llvm::cast<mlir::StringAttr>(entry);
                auto port=abi.getAs<mlir::DictionaryAttr>(role.getValue());
                const auto coordinate=[&](llvm::StringRef name) {return port.getAs<mlir::IntegerAttr>(name).getInt();};
                if (!port || coordinate("slice")>=target.memory().slices_per_hemisphere ||
                    coordinate("bank")>=target.memory().banks_per_slice || coordinate("side")>=target.memory().hemispheres ||
                    coordinate("base_row")>=target.memory().sram_depth_rows) {
                    op.emitError("Plan -> Tensor cannot bind fixed device port ") << role;
                    signalPassFailure(); return;
                }
                ports.set(role,port);
            }
#if FTLPU_HAS_NMX2_PROJECTION
            if (!page) {
                const auto selection = plan_->getAttrOfType<mlir::DictionaryAttr>(plan::moe_plan_key);
                try {
                    plan::checkMoeKernel(&op, selection);
                } catch (const std::exception &e) {
                    op.emitError("Plan -> Tensor requires MoE replanning: ") << e.what();
                    signalPassFailure();
                    return;
                }
                state.attributes.set("ftlpu.moe_matmuls", selection);
            }
#endif
            state.addAttribute("physical_ports",ports.getDictionary(b.getContext()));
            auto *placed=b.create(state);
            op.replaceAllUsesWith(placed);
            op.erase();
            return;
        }
        EastMemoryAllocator allocator(target);
        llvm::SmallVector<kernel::MatmulOp> matmuls;
        llvm::SmallVector<kernel::SwigluOp> swiglus;
        llvm::SmallVector<kernel::RmsNormOp> rmsNorms;
        llvm::SmallVector<kernel::ElementwiseOp> elementwiseOps;
        llvm::SmallVector<kernel::DepthwiseConv1DOp> depthwiseConvs;
        llvm::SmallVector<kernel::FfnGraph, 2> ffns;
        llvm::SmallDenseSet<mlir::Operation*, 16> ffn_operations;
        llvm::SmallDenseSet<mlir::Operation*, 16> fixed_ffn_operations;
        llvm::SmallVector<kernel::AttentionGraph, 2> attentions;
        llvm::SmallDenseSet<mlir::Operation*, 32> attention_operations;
        llvm::SmallVector<mlir::Operation*, 64> operation_order;
        for (mlir::Operation& operation : function.getBody().front()) {
            operation_order.push_back(&operation);
            if (auto matmul = llvm::dyn_cast<kernel::MatmulOp>(&operation)) matmuls.push_back(matmul);
            if (auto swiglu = llvm::dyn_cast<kernel::SwigluOp>(&operation)) swiglus.push_back(swiglu);
            if (auto rmsNorm =
                    llvm::dyn_cast<kernel::RmsNormOp>(&operation))
                rmsNorms.push_back(rmsNorm);
            if (auto elementwise =
                    llvm::dyn_cast<kernel::ElementwiseOp>(&operation))
                elementwiseOps.push_back(elementwise);
            if (auto conv =
                    llvm::dyn_cast<kernel::DepthwiseConv1DOp>(&operation))
                depthwiseConvs.push_back(conv);
        }
        for (auto& matched : decoderGraph.attentions) {
            auto* graph = &matched;
            attention_operations.insert(
                graph->operations.begin(), graph->operations.end());
            attentions.push_back(std::move(*graph));
        }
        llvm::erase_if(matmuls, [&](kernel::MatmulOp op) {
            return attention_operations.contains(op.getOperation());
        });
        for (auto& matched : decoderGraph.ffns) {
            auto* graph = &matched;
            ffn_operations.insert(
                graph->operations.begin(), graph->operations.end());
            if (is_w8a16_ffn(*graph, target))
                fixed_ffn_operations.insert(
                    graph->operations.begin(), graph->operations.end());
            ffns.push_back(std::move(*graph));
        }
        llvm::erase_if(matmuls, [&](kernel::MatmulOp op) {
            return ffn_operations.contains(op.getOperation());
        });
        llvm::erase_if(elementwiseOps, [&](kernel::ElementwiseOp op) {
            return ffn_operations.contains(op.getOperation())
                || attention_operations.contains(op.getOperation());
        });

        FunctionMemoryPlanner planner(function, allocator, std::move(binding.lastUses));
        auto allocate_value = [&](mlir::Value value, PlacementKind kind) {
            return planner.allocate(value, kind);
        };

        auto argument_kind = [&](mlir::BlockArgument arg) {
            return binding.weightInputs[arg.getArgNumber()] ? PlacementKind::Weight : PlacementKind::Activation;
        };

        // Function arguments are model inputs and coexist in MEM at entry.
        int64_t rmsWeightBase = 0;
        llvm::DenseMap<mlir::Value, FeedbackGammaPlacement>
            feedbackRmsWeightPlacements;
        if (target.uses_dedicated_slice_roles()) {
            const auto distributedSlices =
                target.mxm_distributed_activation_slices();
            llvm::SmallVector<int64_t> constantSlices;
            for (int64_t slice : target.activation_storage_slices())
                if (!llvm::is_contained(distributedSlices, slice))
                    constantSlices.push_back(slice);
            // Ordinary planar operands do not occupy a dedicated 16-slice
            // plane. On a compact partition, resident constants use upper
            // rows of ordinary activation pairs. Their exact placements are
            // propagated to the norm and reserved by attention/FFN planners.
            // Those planners still reject overlapping rows or ICU lifetimes.
            if (constantSlices.size() < 2) {
                const auto storage = target.activation_storage_slices();
                if (storage.size() >= 4)
                    constantSlices.assign(storage.end()-4, storage.end());
            }
            if (constantSlices.size() < 2) {
                function.emitError(
                    "feedback RMSNorm requires an activation constant slice pair");
                signalPassFailure();
                return;
            }
            const std::size_t pairCount = constantSlices.size() / 2;
            llvm::SmallVector<int64_t> nextRows(
                pairCount, target.memory().words_per_bank);
            // Attention keeps the direct-stream RoPE table in the weight
            // bank. Put eagerly uploaded gamma constants in the opposite
            // activation bank so host initialization cannot overwrite either
            // constant before execution begins.
            int64_t constantBank = target.memory().banks_per_slice > 1
                ? (std::max<int64_t>(0, weight_bank_) + 1)
                    % target.memory().banks_per_slice
                : 0;
            if (auto plannedBank = function->getAttrOfType<mlir::IntegerAttr>("ftlpu.feedback_gamma_bank")) {
                constantBank = plannedBank.getInt();
                if (constantBank < 0 || constantBank >= target.memory().banks_per_slice) {
                    function.emitError("feedback gamma bank is outside target memory");
                    signalPassFailure(); return;
                }
            }
            // Small-bank decode can keep a gamma across two disjoint slice
            // pairs. Each row broadcasts one feature to every physical lane;
            // the second pair holds the tail after the first bank-depth rows.
            // Two eagerly initialized gamma vectors must also use different
            // banks, since both are live before the first instruction runs.
            const bool segmentedGamma = llvm::any_of(rmsNorms,
                [&](kernel::RmsNormOp rmsNorm) {
                    return rmsNorm.getWeight().getType().getNumElements()
                        > target.memory().words_per_bank;
                });
            if (segmentedGamma && (pairCount < 2
                    || target.memory().banks_per_slice < 2)) {
                function.emitError(
                    "segmented RMSNorm gamma needs two slice pairs and two banks");
                signalPassFailure();
                return;
            }
            int64_t segmentedCount = 0;
            for (kernel::RmsNormOp rmsNorm : llvm::reverse(rmsNorms)) {
                if (feedbackRmsWeightPlacements.contains(rmsNorm.getWeight()))
                    continue;
                const int64_t rows =
                    rmsNorm.getWeight().getType().getNumElements();
                // A dual-MXM compact prefill stores context in both banks of
                // slices 16..19. The post-attention gamma must survive that
                // operator, so split it over four activation slices in the
                // upper rows of the Query bank, below its cache tail. The first
                // gamma retires before attention and retains its old layout.
                const int64_t gammaRows = (rows + 1) / 2;
                const int64_t cacheTailReserve =
                    rmsNorm.getInput().getType().getDimSize(0) * 2;
                const int64_t gammaBase = target.memory().words_per_bank
                    - cacheTailReserve - gammaRows;
                // A wide prefill decoder's transient RoPE products can consume
                // more than half of the constant-slice bank. Keep both
                // RMSNorm gammas compact in opposite banks of four upper
                // activation planes; materialize each broadcast at its norm.
                // Slices 0/1 and 8/9 belong to projection input staging.
                if (rmsNorms.size() == 2
                    && target.throughput().mxms_per_hemisphere == 1
                    && target.memory().banks_per_slice == 2
                    && target.memory().words_per_bank > 2048
                    && rows >= target.memory().words_per_bank / 2
                    && rows <= target.memory().words_per_bank
                    && rmsNorm.getInput().getType().getDimSize(0)
                        == target.throughput().mxm_rows
                    && distributedSlices.size() >= 8 && pairCount >= 2) {
                    feedbackRmsWeightPlacements[rmsNorm.getWeight()] = {
                        target.memory().words_per_bank - gammaRows,
                        distributedSlices[4],
                        (constantBank + (rmsNorm == rmsNorms.back() ? 0 : 1))
                            % target.memory().banks_per_slice,
                        gammaRows};
                    continue;
                }
                if (rmsNorms.size() == 2 && rmsNorm == rmsNorms.back()
                    && target.throughput().mxms_per_hemisphere == 2
                    && target.throughput().mxm_rows == 64
                    && target.memory().banks_per_slice == 2
                    && target.memory().words_per_bank <= 2048
                    && rmsNorm.getInput().getType().getDimSize(0)
                        == target.throughput().mxm_rows
                    && gammaBase >= target.memory().words_per_bank / 2) {
                    feedbackRmsWeightPlacements[rmsNorm.getWeight()] = {
                        gammaBase, distributedSlices.front(),
                        1 - constantBank, gammaRows};
                    continue;
                }
                if (segmentedGamma) {
                    if (rows > 2 * target.memory().words_per_bank
                        || segmentedCount >= target.memory().banks_per_slice) {
                        function.emitError(
                            "RMSNorm gamma vectors exceed segmented slice-pair banks");
                        signalPassFailure();
                        return;
                    }
                    const bool compactDecodeGamma =
                        target.uses_dedicated_slice_roles()
                        && target.memory().words_per_bank <= 1024
                        && target.throughput().mxms_per_hemisphere == 1
                        && rmsNorms.size() == 2
                        && llvm::all_of(rmsNorms, [](kernel::RmsNormOp norm) {
                            return norm.getInput().getType().getDimSize(0) == 1;
                        });
                    // Reverse traversal visits the FFN gamma first. Keep it
                    // on activation bank 0. The attention gamma is consumed
                    // before page-1 Q weights or Gate prefetch touch bank-0
                    // weight slices, so that bank can stage it without
                    // overlapping the persistent bank-1 Key cache.
                    const int64_t gammaSliceBase =
                        compactDecodeGamma && segmentedCount == 1
                        ? target.weight_storage_slices().front()
                        : constantSlices[0];
                    const int64_t gammaBank =
                        compactDecodeGamma ? constantBank
                        : (constantBank + segmentedCount)
                            % target.memory().banks_per_slice;
                    feedbackRmsWeightPlacements[rmsNorm.getWeight()] = {
                        0, gammaSliceBase, gammaBank};
                    ++segmentedCount;
                    continue;
                }
                std::optional<std::size_t> selected;
                for (std::size_t pair = 0; pair < pairCount; ++pair) {
                    // Spread gamma constants across slice pairs before
                    // stacking them below each other. Lower rows are also
                    // needed by attention and FFN activation scratch.
                    if (nextRows[pair] >= rows
                        && (!selected || nextRows[pair] > nextRows[*selected])) {
                        selected = pair;
                    }
                }
                if (!selected.has_value()) {
                    function.emitError(
                        "RMSNorm gamma constants exceed the activation constant slice pairs");
                    signalPassFailure();
                    return;
                }
                const auto pair = *selected;
                nextRows[pair] -= rows;
                feedbackRmsWeightPlacements[rmsNorm.getWeight()] = {
                    nextRows[pair], constantSlices[2 * pair],
                    constantBank};
            }
        } else if (weight_bank_ >= 0) {
            int64_t totalRows = 0;
            for (kernel::RmsNormOp rmsNorm : rmsNorms)
                totalRows += rmsNorm.getWeight().getType().getNumElements();
            if (totalRows > target.memory().words_per_bank) {
                function.emitError(
                    "paged RMSNorm weights exceed one SRAM bank");
                signalPassFailure();
                return;
            }
            rmsWeightBase = target.memory().words_per_bank - totalRows;
        }
        for (mlir::BlockArgument argument : function.getArguments()) {
            if (argument.use_empty()) continue;
            const auto type =
                llvm::dyn_cast<mlir::RankedTensorType>(argument.getType());
            const auto ports=binding.inputPorts[argument.getArgNumber()];
            const auto hasPort=[&](llvm::StringRef role) {
                return llvm::is_contained(ports,mlir::StringAttr::get(function.getContext(),role));
            };
            if (hasPort("streaming_norm_ingress") || hasPort("native_16bit_ingress"))
                continue;
            if (hasPort("feedback_norm_ingress")) {
                const int64_t bytes = type.getNumElements() * 2;
                // A decode token still occupies one physical MXM row
                // group. Reserve every SRAM row addressed by that group
                // so later scratch cannot overwrite the live residual.
                const int64_t physicalRowSpan =
                    ((type.getDimSize(0)
                          + target.throughput().mxm_rows - 1)
                         / target.throughput().mxm_rows)
                    * (type.getDimSize(1)
                       / target.memory().bytes_per_word)
                    * target.throughput().tile_rows;
                const int64_t inputBank =
                    target.uses_dedicated_slice_roles()
                        && weight_bank_ >= 0
                    ? (weight_bank_ + 1)
                        % target.memory().banks_per_slice
                    : 0;
                const int64_t inputBase =
                    type.getDimSize(0) == 1
                        && target.uses_dedicated_slice_roles()
                        && target.memory().words_per_bank <= 1024
                    ? target.memory().words_per_bank
                        - type.getDimSize(1)
                            / target.throughput().mxm_rows
                        - physicalRowSpan
                    : target.uses_dedicated_slice_roles() ? 0 : 4096;
                if (inputBase < 0) {
                    function.emitError(
                        "decode residual input does not fit below attention staging");
                    signalPassFailure();
                    return;
                }
                const auto allocation = fixed_allocation(
                    PlacementKind::Activation,
                    target.mxm_distributed_activation_slices(),
                    inputBase,
                    physicalRowSpan, bytes,
                    "fp16_mxm_distributed_16", "both", inputBank);
                if (mlir::failed(planner.bind(argument, allocation))) {
                    function.emitError(
                        "conflicting distributed input placement");
                    signalPassFailure();
                    return;
                }
                continue;
            }
            if (hasPort("norm_gain")) {
                const auto type =
                    llvm::cast<mlir::RankedTensorType>(
                        argument.getType());
                // Feedback RMSNorm chooses weight slices from the actual
                // input placement when the op is lowered. Binding every
                // RMSNorm weight to one target-wide slice set here can
                // collide with the second norm's transpose scratch.
                const int64_t instructions = type.getNumElements();
                const int64_t baseRow = weight_bank_ < 0
                    ? 7168 + rmsWeightBase : rmsWeightBase;
                if (!target.uses_dedicated_slice_roles()) {
                    feedbackRmsWeightPlacements[argument] = {
                        baseRow, -1};
                    rmsWeightBase += instructions;
                } else if (!feedbackRmsWeightPlacements.contains(argument)) {
                    function.emitError(
                        "feedback RMSNorm gamma was not assigned to the activation constant area");
                    signalPassFailure();
                    return;
                }
                continue;
            }
            bool fixed_w8a16_operand = hasPort("delta_rule_port");
            for (mlir::OpOperand& use : argument.getUses()) {
                // The recurrent operator owns disjoint, packed physical
                // buffers, including a state that can occupy a whole bank.
                fixed_w8a16_operand |=
                    fixed_ffn_operations.contains(use.getOwner());
                fixed_w8a16_operand |=
                    attention_operations.contains(use.getOwner());
            }
            if (fixed_w8a16_operand) continue;
            // A native W8A16 projection supplies its own planar input and
            // striped weight bindings. A generic single-slice reservation
            // here rejects operands that fit their actual placement.
            if (hasPort("w8a16_projection_port") || hasPort("vxm_operand")) continue;
            if (mlir::failed(allocate_value(argument, argument_kind(argument)))) {
                function.emitError("Plan -> Tensor requires replanning: cannot allocate Kernel argument ")
                    << argument.getArgNumber() << " of type " << argument.getType() << " in the east MEM hemisphere";
                signalPassFailure();
                return;
            }
        }

        llvm::DenseMap<mlir::Operation*, size_t> attention_roots;
        llvm::DenseMap<mlir::Operation*, size_t> ffn_roots;
        for (size_t index = 0; index < attentions.size(); ++index)
            attention_roots[attentions[index].output.getOperation()] = index;
        for (size_t index = 0; index < ffns.size(); ++index)
            ffn_roots[ffns[index].output.getOperation()] = index;

        mlir::IRRewriter rewriter(&getContext());
        const auto priorWeightPages = function->getAttrOfType<mlir::BoolAttr>("ftlpu.prior_weight_pages");
        bool loweredPagedAttention = priorWeightPages && priorWeightPages.getValue();
        for (mlir::Operation* operation : operation_order) {
            planner.release_before(operation);
            if (auto found = attention_roots.find(operation);
                found != attention_roots.end()) {
                if (mlir::failed(lower_attention(
                        attentions[found->second], target,
                        weight_bank_, feedbackRmsWeightPlacements, rewriter))) {
                    signalPassFailure();
                    return;
                }
                loweredPagedAttention |= weight_bank_ >= 0;
                continue;
            }
            if (auto found = ffn_roots.find(operation);
                found != ffn_roots.end()) {
                if (mlir::failed(lower_ffn(ffns[found->second], target,
                        allocator, allocate_value, weight_bank_,
                        loweredPagedAttention, rewriter))) {
                    signalPassFailure();
                    return;
                }
                continue;
            }
            if (attention_operations.contains(operation)
                || ffn_operations.contains(operation))
                continue;
            if (auto op = llvm::dyn_cast<kernel::L2NormOp>(operation)) {
                if (mlir::failed(lower_l2_norm(op, target, planner, rewriter))) {
                    signalPassFailure();
                    return;
                }
                continue;
            }
            if (auto op = llvm::dyn_cast<kernel::RmsNormOp>(operation)) {
                int64_t feedbackWeightBaseRow = 0;
                int64_t feedbackWeightSliceBase = -1;
                int64_t feedbackWeightBank =
                    std::max<int64_t>(0, weight_bank_);
                auto found =
                    feedbackRmsWeightPlacements.find(op.getWeight());
                if (found == feedbackRmsWeightPlacements.end()) {
                    op.emitError(
                        "feedback RMSNorm weight is not a function argument");
                    signalPassFailure();
                    return;
                }
                feedbackWeightBaseRow = found->second.base_row;
                feedbackWeightSliceBase = found->second.slice_base;
                feedbackWeightBank = found->second.bank;
                if (mlir::failed(lower_rms_norm(
                        op, target, feedbackWeightBaseRow,
                        feedbackWeightSliceBase,
                        feedbackWeightBank, weight_bank_,
                        found->second.segment_rows, planner,
                        rewriter))) {
                    signalPassFailure();
                    return;
                }
                continue;
            }
            if (auto op = llvm::dyn_cast<kernel::ElementwiseOp>(operation)) {
                if (mlir::failed(lower_elementwise(
                        op, target, allocator, allocate_value,
                        weight_bank_, rewriter))) {
                    signalPassFailure();
                    return;
                }
                continue;
            }
            if (auto op =
                    llvm::dyn_cast<kernel::DepthwiseConv1DOp>(operation)) {
                if (mlir::failed(lower_depthwise_conv1d(
                        op, allocator, allocate_value, rewriter))) {
                    signalPassFailure();
                    return;
                }
                continue;
            }
            if (auto op =
                    llvm::dyn_cast<kernel::GatedDeltaRuleOp>(operation)) {
                if (mlir::failed(lower_gated_delta_rule(
                        op, allocator, allocate_value, rewriter))) {
                    signalPassFailure();
                    return;
                }
                continue;
            }
            if (auto op = llvm::dyn_cast<kernel::SwigluOp>(operation)) {
                if (mlir::failed(lower_swiglu(
                        op, allocator, allocate_value, rewriter))) {
                    signalPassFailure();
                    return;
                }
                continue;
            }
            if (auto op = llvm::dyn_cast<kernel::MatmulOp>(operation)) {
                if (mlir::failed(lower_matmul(
                        op, target, planner, allocate_value, rewriter))) {
                    signalPassFailure();
                    return;
                }
            }
        }
    }

private:
    mlir::ModuleOp plan_;
    int64_t weight_bank_ = -1;
};

} // namespace

mlir::LogicalResult plan::allocateNativeFunction(mlir::func::FuncOp function, mlir::ModuleOp selected, int64_t weightBank) {
    mlir::PassManager manager(function.getContext(),function.getOperationName());
    manager.enableVerifier(false);
    manager.addPass(std::make_unique<BindNativePlanPass>(selected,weightBank));
    return manager.run(function);
}

} // namespace ftlpu::compiler
