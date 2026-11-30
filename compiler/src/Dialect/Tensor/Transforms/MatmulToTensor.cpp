#include "KernelToTensorLowering.hpp"

#include "ftlpu/compiler/Support/float_format.hpp"
#include "ftlpu/compiler/Target/mxm_execution_strategy.hpp"

#include <cmath>

namespace ftlpu::compiler::tensor_lowering {

mlir::LogicalResult lower_matmul(kernel::MatmulOp op,
    const target::LPUTargetModel& target,
    FunctionMemoryPlanner& planner,
    AllocateValueFn allocate_value, mlir::IRRewriter& rewriter)
{
    const auto lhsType = op.getLhs().getType();
    const auto rhsType = op.getRhs().getType();
    const auto resultType = op.getResult().getType();
    const int64_t tile = target.throughput().mxm_rows;
    const bool fp8 = llvm::isa<mlir::Float8E4M3FNType>(rhsType.getElementType());
    const bool fp32Partial = resultType.getElementType().isF32();
    const auto blockScales = op->getAttrOfType<mlir::DenseF32ArrayAttr>("rhs_block_scales");
    if (fp8 && (!lhsType.getElementType().isBF16() || tile != 32
        || (!resultType.getElementType().isBF16() && !fp32Partial)
        || op.getK() % tile || op.getM() != tile || op.getN() % (2 * tile)))
        return op.emitOpError("FP8 IW projection requires BF16 X[32,K], K32-aligned, and E4M3FN W[K,N], N64-aligned");
    if (op->hasAttr("rhs_block_scales") && ((!fp8 && !rhsType.getElementType().isInteger(8)) || !blockScales
        || blockScales.size() != (op.getN() / tile) * (op.getK() / tile)
        || llvm::any_of(blockScales.asArrayRef(), [](float scale) {
            return !std::isfinite(scale) || scale <= 0.f;
        })))
        return op.emitOpError("rhs_block_scales requires positive finite scales in output-tile, reduction-tile order");
    if (fp8 && !llvm::isa<mlir::BlockArgument>(op.getLhs()))
        return op.emitOpError("use connected graph layout planning for an intermediate FP8 projection activation");
    const bool w8a16 = is_lpu_16bit_float(lhsType.getElementType())
        && (fp8 || rhsType.getElementType().isInteger(8))
        && (is_lpu_16bit_float(resultType.getElementType()) || fp32Partial);
    const auto outputTileAttr = op->getAttr("ftlpu.output_tile_n");
    const auto outputTile = llvm::dyn_cast_if_present<mlir::IntegerAttr>(outputTileAttr);
    if (outputTileAttr && (!outputTile || !outputTile.getType().isInteger(64) || !w8a16 || fp8 || fp32Partial)) {
        return op.emitError("ftlpu.output_tile_n requires an i64 on a W8A16 projection");
    }
    if (w8a16) {
        if ((op.getM() > tile && op.getM() % tile) || op.getN() % (2 * tile)
            || op.getK() % tile) {
            op.emitError(
                "W8A16 linear projection requires M/K aligned to the "
                "MXM tile and N aligned to two MXM tiles");
            return mlir::failure();
        }
        auto executionPolicy =
            target::mxm_execution_policy_from_operation(op.getOperation());
        if (mlir::failed(executionPolicy)) {
            op.emitError("invalid MXM execution policy");
            return mlir::failure();
        }
        auto strategy = target::plan_mxm_execution_strategy(
            {static_cast<int64_t>(op.getM()),
                static_cast<int64_t>(op.getN()),
                static_cast<int64_t>(op.getK()),
                lhsType.getElementType().isBF16(),
                (fp8 || rhsType.getElementType().isInteger(8)),
                is_lpu_16bit_float(resultType.getElementType()) || fp32Partial, true},
            target, *executionPolicy);
        if (mlir::failed(strategy)) {
            op.emitError("cannot select an MXM execution strategy");
            return mlir::failure();
        }
        if (fp8 && !strategy->uses_local_dequant())
            return op.emitOpError("FP8 IW requires weight-stationary local dequantization");
        int64_t outputGroupsPerTile = 1;
        if (outputTile) {
            const int64_t columns = outputTile.getInt();
            if (columns <= 0 || columns % (2 * tile) || op.getN() % columns)
                return op.emitError("output tile must divide N and align to two MXM tiles");
            outputGroupsPerTile = columns / (2 * tile);
            const int64_t accumulatorRows =
                target.throughput().mxm_accumulator_blocks * tile;
            if (outputGroupsPerTile > accumulatorRows / lhsType.getDimSize(0))
                return op.emitError("output tile exceeds MXM accumulator capacity");
        }
        const auto activationSlices = target.attention_activation_slices();
        const auto weightSlices =
            target.attention_output_weight_slices();
        const auto resultSlices = target.attention_result_slices();
        const std::size_t expectedActivationSlices = 2;
        const std::size_t expectedResultSlices = 4;
        if (activationSlices.size() < expectedActivationSlices
            || weightSlices.size() != 8
            || resultSlices.size() != expectedResultSlices) {
            op.emitError(
                "target does not provide the W8A16 linear projection "
                "memory lanes");
            return mlir::failure();
        }
        const int64_t lhsBytes = lhsType.getNumElements() * 2;
        const int64_t rhsBytes = rhsType.getNumElements();
        const int64_t resultBytes = resultType.getNumElements() * (fp32Partial ? 4 : 2);
        auto input = fixed_allocation(PlacementKind::Activation,
            llvm::ArrayRef<int64_t>(activationSlices).take_front(2),
            0, op.getM() * op.getK() / tile, lhsBytes,
            "fp16_pair_planar", "both");
        auto weight = fixed_allocation(PlacementKind::Weight,
            weightSlices, 0,
            (op.getN() / (2 * tile)) * (op.getK() / tile) * (tile / weightSlices.size()),
            rhsBytes, "w8a16_mxm_weight_striped", "both");
        auto result = fixed_allocation(PlacementKind::FinalResult,
            llvm::ArrayRef<int64_t>(resultSlices).take_front(fp32Partial ? 4 : 2), 0,
            op.getM() * op.getN() / (2 * tile),
            resultBytes, fp32Partial ? "fp32_hemisphere_pair_planar" : "fp16_hemisphere_pair_planar", "both",
            target.memory().banks_per_slice > 1 ? 1 : 0);
        const bool replicated = llvm::any_of(op.getResult().getUsers(),
            [](mlir::Operation* user) { return llvm::isa<kernel::SigmoidMultiplyOp>(user); });
        const bool narrowPair=op->hasAttr("ftlpu.replicated_narrow_pair");
        if(narrowPair) {
            if(op.getM()!=tile || op.getN()!=2*tile || !strategy->uses_local_dequant())
                return op.emitError("paired narrow projections require one local-dequant output tile");
            result=fixed_allocation(PlacementKind::Result,resultSlices,0,op.getM(),
                resultBytes,"fp16_pair_planar","both",target.memory().banks_per_slice>1?1:0);
        }
        mlir::DictionaryAttr sourceInput;
        if (replicated) {
            auto inherited = get_value_placement(op.getLhs());
            if (mlir::failed(inherited)) {
                op.emitError("gated projection requires a planned activation input");
                return mlir::failure();
            }
            sourceInput = *inherited;
            const auto storage = target.weight_storage_slices();
            if (storage.size() < 8) {
                op.emitError("gated projection requires eight weight storage slices");
                return mlir::failure();
            }
            input.slices = {storage[storage.size()-8], storage[storage.size()-7]};
            input.bank = target.memory().banks_per_slice > 1 ? 1 : 0;
            result = fixed_allocation(PlacementKind::Result,
                resultSlices,
                target.memory().words_per_bank/2, op.getM()*op.getN()/(2*tile),
                resultBytes, "fp16_pair_planar", "both", input.bank);
        }
        auto memoryPlan = rewriter.getDictionaryAttr({
            rewriter.getNamedAttr(
                "input", make_placement_attr(rewriter, input)),
            rewriter.getNamedAttr(
                "weight", make_placement_attr(rewriter, weight)),
            rewriter.getNamedAttr(
                "result", make_placement_attr(rewriter, result)),
        });
        auto config = rewriter.getDictionaryAttr({
            rewriter.getNamedAttr(
                "m", rewriter.getI64IntegerAttr(op.getM())),
            rewriter.getNamedAttr(
                "n", rewriter.getI64IntegerAttr(op.getN())),
            rewriter.getNamedAttr(
                "k", rewriter.getI64IntegerAttr(op.getK())),
            rewriter.getNamedAttr(
                "rhs_scale", op.getRhsScaleAttr()),
        });
        if (const auto tiling = op->getAttrOfType<mlir::DictionaryAttr>("ftlpu.triton_linear_tiling")) {
            mlir::NamedAttrList flags(config);
            flags.set("linear_tiling", tiling);
            config = flags.getDictionary(rewriter.getContext());
        }
        if (outputTile) {
            mlir::NamedAttrList flags(config);
            flags.set("output_groups_per_tile",
                rewriter.getI64IntegerAttr(outputGroupsPerTile));
            if (op->hasAttr("ftlpu.triton_overlap_weights"))
                flags.set("overlap_weights", rewriter.getBoolAttr(true));
            config = flags.getDictionary(rewriter.getContext());
        }
        if (replicated) {
            if (outputGroupsPerTile != 1)
                return op.emitError("grouped output tiles require a non-replicated result");
            mlir::NamedAttrList plan(memoryPlan);
            plan.set("source_input", sourceInput);
            mlir::NamedAttrList paged(make_placement_attr(rewriter, weight));
            paged.set("paged_weight", rewriter.getBoolAttr(true));
            paged.set("page_count", rewriter.getI64IntegerAttr(1));
            paged.set("page_rows", rewriter.getI64IntegerAttr(weight.instruction_count));
            paged.set("page_granularity", rewriter.getI64IntegerAttr(op.getN()/(2*tile)));
            paged.set("page_items_per_slice_group", rewriter.getI64IntegerAttr(op.getN()/(2*tile)));
            paged.set("page_role_group_base", rewriter.getI64IntegerAttr(0));
            paged.set("page_role_group_count", rewriter.getI64IntegerAttr(1));
            paged.set("page_bank_count", rewriter.getI64IntegerAttr(2));
            paged.set("page_storage_slices", rewriter.getI64ArrayAttr(weight.slices));
            plan.set("weight", paged.getDictionary(rewriter.getContext()));
            for (auto key : {"input", "result"}) {
                mlir::NamedAttrList locked(llvm::cast<mlir::DictionaryAttr>(plan.get(key)));
                locked.set("bank_locked", rewriter.getBoolAttr(true));
                plan.set(key, locked.getDictionary(rewriter.getContext()));
            }
            memoryPlan = plan.getDictionary(rewriter.getContext());
            mlir::NamedAttrList flags(config);
            flags.set("replicated_result", rewriter.getBoolAttr(true));
            config = flags.getDictionary(rewriter.getContext());
        }
        if (fp8 || blockScales) {
            mlir::NamedAttrList flags(config);
            if (auto west = op->getAttrOfType<mlir::FloatAttr>("rhs_scale_west"))
                flags.set("rhs_scale_west", west);
            if (blockScales) flags.set("rhs_block_scales", blockScales);
            if (auto live=op->getAttrOfType<mlir::IntegerAttr>("graph_live_output_columns"))
                flags.set("graph_live_output_columns",live);
            if (auto order=op->getAttrOfType<mlir::BoolAttr>("graph_pair_order_reversed"))
                flags.set("graph_pair_order_reversed",order);
            config = flags.getDictionary(rewriter.getContext());
        }
        const mlir::Value oldResult = op.getResult();
        if(narrowPair) {
            mlir::NamedAttrList flags(config);
            flags.set("replicated_result",rewriter.getBoolAttr(true));
            flags.set("rhs_scale_west",op->getAttr("rhs_scale_west"));
            config=flags.getDictionary(rewriter.getContext());
        }
        if (replicated && mlir::failed(planner.bind(oldResult, result))) {
            op.emitError("gated projection result conflicts with a live dense tensor");
            return mlir::failure();
        }
        rewriter.setInsertionPoint(op);
        mlir::OperationState state(
            op.getLoc(), tensor::ProjectionTaskOp::getOperationName());
        state.addOperands({op.getLhs(), op.getRhs()});
        state.addTypes(resultType);
        state.addAttributes({
            rewriter.getNamedAttr(
                "kind", rewriter.getStringAttr("linear")),
            rewriter.getNamedAttr("config", config),
            rewriter.getNamedAttr("memory_plan", memoryPlan),
        });
        auto lowered = llvm::cast<tensor::ProjectionTaskOp>(
            rewriter.create(state));
        planner.replace_value(oldResult, lowered.getResult());
        rewriter.replaceOp(op, lowered.getResult());
        return mlir::success();
    }

    const auto lhs = allocate_value(op.getLhs(), PlacementKind::Activation);
    const auto rhs = allocate_value(op.getRhs(), PlacementKind::Weight);
    const auto result =
        planner.allocate(op.getResult(), PlacementKind::Result);
    if (mlir::failed(lhs) || mlir::failed(rhs) || mlir::failed(result)) {
        op.emitError("cannot allocate static tensor storage in the east MEM hemisphere");
        return mlir::failure();
    }

    const mlir::Value old_result = op.getResult();
    rewriter.setInsertionPoint(op);
    auto lowered = rewriter.create<tensor::MatmulOp>(op.getLoc(), op.getLhs(), op.getRhs(),
        op.getResult().getType(), op.getM(), op.getN(), op.getK(), op.getUnitAttr(),
        op.getRhsScaleAttr(),
        make_address_attr(rewriter, *lhs), make_placement_attr(rewriter, *lhs),
        make_address_attr(rewriter, *rhs), make_placement_attr(rewriter, *rhs),
        make_address_attr(rewriter, *result), make_placement_attr(rewriter, *result),
        lhs->bytes, rhs->bytes, result->bytes);
    planner.replace_value(old_result, lowered.getResult());
    rewriter.replaceOp(op, lowered.getResult());
    return mlir::success();
}

} // namespace ftlpu::compiler::tensor_lowering
