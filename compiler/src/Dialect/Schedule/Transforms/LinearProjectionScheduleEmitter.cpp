#include "ftlpu/compiler/Dialect/Schedule/Transforms/stream_schedule_emitters.hpp"

#include "AttentionEmitterUtils.hpp"
#include "CommonBarrierSchedule.hpp"
#include "ProjectionGemmSchedule.hpp"
#include "ftlpu/compiler/Dialect/Schedule/IR/schedule_dialect.hpp"
#include "ftlpu/compiler/Dialect/Stream/IR/stream_dialect.hpp"
#include "ftlpu/compiler/Support/float_format.hpp"
#include "ftlpu/compiler/Target/mxm_execution_strategy.hpp"
#include "ftlpu/compiler/Dialect/Schedule/IR/native_matmul.hpp"
#include "ftlpu/compiler/Native/matmul_plan.hpp"
#include "ftlpu/compiler/Target/projection_ws_timing.hpp"
#include "ftlpu/compiler/Transforms/triton_kernels.hpp"

#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <array>
#include <limits>

namespace ftlpu::compiler::schedule {
using namespace attention_detail;
namespace {

int64_t elementTypeBytes(mlir::Type type)
{
    if (type.isInteger(8) || llvm::isa<mlir::Float8E4M3FNType>(type)) return 1;
    if (is_lpu_16bit_float(type)) return 2;
    if (type.isF32()) return 4;
    return 0;
}

int64_t argumentIndex(mlir::Value value)
{
    if (auto argument = llvm::dyn_cast<mlir::BlockArgument>(value))
        return argument.getArgNumber();
    return -1;
}

llvm::SmallVector<int64_t> slices(mlir::DictionaryAttr placement)
{
    llvm::SmallVector<int64_t> result;
    const auto values =
        placement.getAs<mlir::ArrayAttr>("slices");
    if (!values) return result;
    for (mlir::Attribute value : values)
        result.push_back(
            llvm::cast<mlir::IntegerAttr>(value).getInt());
    return result;
}

BindingOp createBinding(mlir::IRRewriter& rewriter,
    mlir::Location location, mlir::ValueRange source, int64_t index,
    llvm::StringRef access, llvm::StringRef role,
    mlir::RankedTensorType type, mlir::DictionaryAttr placement)
{
    mlir::OperationState state(
        location, BindingOp::getOperationName());
    state.addOperands(source);
    state.addTypes(type);
    state.addAttributes({
        rewriter.getNamedAttr(
            "index", rewriter.getI64IntegerAttr(index)),
        rewriter.getNamedAttr(
            "access", rewriter.getStringAttr(access)),
        rewriter.getNamedAttr(
            "role", rewriter.getStringAttr(role)),
        rewriter.getNamedAttr("bytes",
            rewriter.getI64IntegerAttr(type.getNumElements()
                * elementTypeBytes(type.getElementType()))),
        rewriter.getNamedAttr("placement", placement),
    });
    return llvm::cast<BindingOp>(rewriter.create(state));
}

mlir::FailureOr<mlir::Value> emitLinearProjection(
    mlir::IRRewriter& rewriter, stream::MxmOp op,
    const target::LPUTargetModel& target, int64_t outputIndex)
{
    const auto memoryPlan = *op.getMemoryPlan();
    const auto replicatedAttr = op.getConfigAttr().getAs<mlir::BoolAttr>("replicated_result");
    const bool replicated = replicatedAttr && replicatedAttr.getValue();
    const auto overlapAttr =
        op.getConfigAttr().getAs<mlir::BoolAttr>("projection_solve_overlap");
    const bool solveOverlap = overlapAttr && overlapAttr.getValue();
    const auto convOverlapAttr =
        op.getConfigAttr().getAs<mlir::BoolAttr>("projection_conv_overlap");
    const bool convOverlap = convOverlapAttr && convOverlapAttr.getValue();
    const auto vectorOverlapAttr =
        op.getConfigAttr().getAs<mlir::BoolAttr>("projection_vector_overlap");
    const bool vectorOverlap = convOverlap ||
        (vectorOverlapAttr && vectorOverlapAttr.getValue());
    const auto inputPlacement =
        memoryPlan.getAs<mlir::DictionaryAttr>("input");
    const auto weightPlacement =
        memoryPlan.getAs<mlir::DictionaryAttr>("weight");
    const auto resultPlacement =
        memoryPlan.getAs<mlir::DictionaryAttr>("result");
    const auto mAttr = op.getConfigAttr().getAs<mlir::IntegerAttr>("m");
    const auto nAttr = op.getConfigAttr().getAs<mlir::IntegerAttr>("n");
    const auto kAttr = op.getConfigAttr().getAs<mlir::IntegerAttr>("k");
    const auto scaleAttr =
        op.getConfigAttr().getAs<mlir::FloatAttr>("rhs_scale");
    if (!inputPlacement || !weightPlacement || !resultPlacement
        || !mAttr || !nAttr || !kAttr || !scaleAttr) {
        op.emitError("linear projection has an incomplete physical plan");
        return mlir::failure();
    }
    const auto inputSlices = slices(inputPlacement);
    const auto nativeInputs = inputPlacement.getAs<mlir::ArrayAttr>("projection_source_segments");
    const auto weightSlices = slices(weightPlacement);
    const auto resultSlices = slices(resultPlacement);
    const auto inputType =
        llvm::cast<mlir::RankedTensorType>(op.getLhs().getType());
    const auto weightType =
        llvm::cast<mlir::RankedTensorType>(op.getRhs().getType());
    const auto resultType =
        llvm::cast<mlir::RankedTensorType>(op.getResult().getType());
    const int64_t m = mAttr.getInt();
    const int64_t n = nAttr.getInt();
    const int64_t k = kAttr.getInt();
    const auto secondScales=op.getConfigAttr().getAs<mlir::DenseF32ArrayAttr>("rhs_second_scales");
    const auto scaleSplit=op.getConfigAttr().getAs<mlir::IntegerAttr>("rhs_scale_split");
    const auto blockScales = op.getConfigAttr().getAs<mlir::DenseF32ArrayAttr>("rhs_block_scales");
    const bool fp8Blocks = llvm::isa<mlir::Float8E4M3FNType>(weightType.getElementType());
    const int64_t scaleWidth=fp8Blocks ? 32 : target.throughput().mxm_rows;
    if (op.getConfigAttr().get("rhs_block_scales") && (!blockScales
        || (!weightType.getElementType().isInteger(8) &&
            (!fp8Blocks || m>target.throughput().mxm_rows || target.throughput().mxm_rows%32))
        || k % target.throughput().mxm_rows || n % (2*target.throughput().mxm_rows)
        || blockScales.size() != (n/scaleWidth)*(k/scaleWidth)
        || llvm::any_of(blockScales.asArrayRef(), [](float scale) {
            return !std::isfinite(scale) || scale <= 0.f;
        }))) {
        op.emitError("block scales require positive finite entries per output and reduction tile");
        return mlir::failure();
    }
    const bool fp32Partial = resultType.getElementType().isF32();
    auto executionPolicy =
        target::mxm_execution_policy_from_operation(op.getOperation());
    if (mlir::failed(executionPolicy)) {
        op.emitError("invalid MXM execution policy");
        return mlir::failure();
    }
    auto execution = target::plan_mxm_execution_strategy(
        {m, n, k, inputType.getElementType().isBF16(),
            (weightType.getElementType().isInteger(8) || llvm::isa<mlir::Float8E4M3FNType>(weightType.getElementType())),
            is_lpu_16bit_float(resultType.getElementType()) || fp32Partial, true},
        target, *executionPolicy);
    if (mlir::failed(execution)) {
        op.emitError("cannot select an MXM execution strategy");
        return mlir::failure();
    }
    const auto weightInputMode = llvm::isa<mlir::Float8E4M3FNType>(weightType.getElementType())
        ? llvm::StringRef("fp8_dequant_bf16") : execution->weight_input_mode();
    const bool localDequant = execution->uses_local_dequant();
    const std::size_t expectedActivationSlices = 2;
    const std::size_t expectedResultSlices = replicated || fp32Partial ? 4 : 2;
    if (inputSlices.size() != expectedActivationSlices
        || weightSlices.size() != 8
        || resultSlices.size() != expectedResultSlices) {
        op.emitError(
            "linear projection physical layout does not match the "
            "selected MXM execution strategy");
        return mlir::failure();
    }

    const int64_t tile = target.throughput().mxm_rows;
    const bool tokenPartition = resultPlacement.getAs<mlir::StringAttr>("kind").getValue()
        == "token_partition_planar";
    if (tokenPartition && (!localDequant || m != tile || n != 2 * tile || replicated)) {
        op.emitError("token-partitioned projection requires one locally dequantized output tile");
        return mlir::failure();
    }
    if (replicated && (!localDequant || m != tile)) {
        op.emitError("replicated gated projection requires one token tile with local dequantization");
        return mlir::failure();
    }
    // NMX2 encodes the weight tile and token span separately. Only the
    // native striped path below keeps one contiguous ACC range across all
    // K pages while reusing each loaded panel for more than one tile of M.
    const auto config = op.getConfigAttr();
    const auto weightLayout = weightPlacement.getAs<mlir::StringAttr>("kind");
    const auto tokenStripes = config.getAs<mlir::IntegerAttr>("resident_token_stripes");
    const bool longSweep = target::NativeProjectionTiming::supportsLongSweep(target,m) &&
        localDequant && blockScales && !scaleSplit && !secondScales &&
        inputType.getElementType().isBF16() && weightType.getElementType().isInteger(8) &&
        (resultType.getElementType().isBF16() || fp32Partial) &&
        weightLayout && weightLayout.getValue()=="w8a16_mxm_weight_striped" &&
        config.getAs<mlir::DictionaryAttr>("acc_reduction") && config.contains("split_mxm_results") &&
        config.contains("resident_activation_overlap") && config.contains("resident_product_overlap") &&
        (!tokenStripes || tokenStripes.getInt()==1) && !config.contains("yield_before_final_compute") &&
        !config.contains("linear_tiling") && !config.contains("grouped_acc_context") &&
        !replicated && !tokenPartition && !solveOverlap && !vectorOverlap;
    if ((m > tile && m % tile && !longSweep) || n % (2 * tile) || k % tile
        || (m < tile && !localDequant)
        || m > target.throughput().mxm_accumulator_blocks * tile) {
        op.emitError("linear projection dimensions are not MXM aligned");
        return mlir::failure();
    }
    const int64_t inputBase =
        inputPlacement.getAs<mlir::IntegerAttr>("base_row").getInt();
    const int64_t weightBase =
        weightPlacement.getAs<mlir::IntegerAttr>("base_row").getInt();
    const int64_t resultBase =
        resultPlacement.getAs<mlir::IntegerAttr>("base_row").getInt();
    const int64_t resultBank = resultPlacement.getAs<mlir::IntegerAttr>("bank").getInt();
    const int64_t inputBinding = argumentIndex(op.getLhs());
    const int64_t weightBinding = argumentIndex(op.getRhs());
    // FP8 tile scales are explicit constants on the projection.
    const int64_t scaleBinding = llvm::isa<mlir::Float8E4M3FNType>(
        weightType.getElementType()) ? -1 : weightBinding;
    if (weightBinding < 0) {
        op.emitError(
            "linear projection weight must be a function argument");
        return mlir::failure();
    }

    rewriter.setInsertionPoint(op);
    if (inputBinding >= 0) createBinding(rewriter, op.getLoc(), op.getLhs(), inputBinding,
        "input", "activation",
        llvm::cast<mlir::RankedTensorType>(op.getLhs().getType()),
        inputPlacement);
    createBinding(rewriter, op.getLoc(), op.getRhs(), weightBinding,
        "input", "weight",
        llvm::cast<mlir::RankedTensorType>(op.getRhs().getType()),
        weightPlacement);

    const llvm::StringRef dataFormat = lpu_16bit_data_format(
        llvm::cast<mlir::RankedTensorType>(op.getLhs().getType())
            .getElementType());
    const auto readLatency = [&](int64_t slice) {
        return slice
                / target.streams().mem_slices_per_register_group
            + 2;
    };
    const auto weightReadLatency = [&](int64_t slice) {
        if (!localDequant) return readLatency(slice);
        const auto latency = target.transport_latency(
            target::StreamEndpoint::Mem,
            target::StreamEndpoint::MxmWeight,
            target::StreamDirection::East, slice);
        return latency.value_or(-1);
    };
    int64_t maxWeightLatency = 0;
    for (int64_t slice : weightSlices) {
        if (weightReadLatency(slice) < 0)
            return mlir::failure();
        maxWeightLatency =
            std::max(maxWeightLatency, weightReadLatency(slice));
    }
    const int64_t weightToIw =
        target.throughput().vxm_weight_to_iw_latency;
    const int64_t vectorWeightLoadLead =
        (target.memory().hemispheres - 1)
            * target.throughput().lanes_per_tile
        + 3 + weightToIw + 1;
    const int64_t tokenBlocks = (m + tile - 1) / tile;
    if(nativeInputs && (!localDequant || m<=0 || (m>tile && !longSweep) || k%64 || solveOverlap || vectorOverlap)) {
        op.emitError("native projection addresses require independent full-M locally dequantized tiles");
        return mlir::failure();
    }
    if (solveOverlap && (!localDequant || tokenBlocks != 1
        || replicated || tokenPartition)) {
        op.emitError("projection/solve overlap requires a single token tile "
            "with local dequantization and hemisphere-local results");
        return mlir::failure();
    }
    const int64_t reductionBlocks = k / tile;
    const int64_t outputGroups = n / (2 * tile);
    // A paired partial may have a shorter final K page on the west.
    // The address map lists precisely the consumed words. Padding is a
    // property of the weight page, never a request to execute extra MACs.
    int64_t westBlocks=reductionBlocks;
    if (inputPlacement.contains("projection_west_blocks")) {
        const auto blocks=inputPlacement.getAs<mlir::IntegerAttr>("projection_west_blocks");
        const auto kind=weightPlacement.getAs<mlir::StringAttr>("kind");
        const auto stripes=op.getConfigAttr().getAs<mlir::IntegerAttr>("resident_token_stripes");
        const auto chain=op.getConfigAttr().getAs<mlir::DictionaryAttr>("acc_reduction");
        if (!blocks || !blocks.getType().isSignlessInteger(64) ||
            blocks.getInt()<=0 || blocks.getInt()>=reductionBlocks ||
            !nativeInputs || nativeInputs.size()!=size_t(reductionBlocks+blocks.getInt()) ||
            !fp32Partial || !blockScales || scaleSplit || secondScales ||
            !weightType.getElementType().isInteger(8) || !inputType.getElementType().isBF16() ||
            !kind || kind.getValue()!="w8a16_mxm_weight_striped" ||
            !chain || n!=2*tile || (m!=tile && !longSweep) || k%tile ||
            op.getConfigAttr().contains("paired_w8_stripes") ||
            !target::NativeProjectionTiming::fits(target) || (stripes && stripes.getInt()!=1) ||
            op.getConfigAttr().contains("yield_before_final_compute"))
            return op.emitOpError("invalid asymmetric native W8 projection page");
        westBlocks=blocks.getInt();
    }
    const bool continuousMultiTile = localDequant && tile == 32 && tokenBlocks > 1
        && !replicated && !tokenPartition && target.supports_mxm_weight_activation_overlap()
        && target.throughput().mxm_weight_buffers == 2 && reductionBlocks % 2 == 0;
    if (vectorOverlap && (solveOverlap || !localDequant || replicated || tokenPartition
        || m % tile || (tokenBlocks > 1 && !continuousMultiTile)
        || target.streams().streams_per_direction != 32
        || target.throughput().mxm_prefill_weight_streams != 1)) {
        op.emitError("projection/vector overlap requires hemisphere-local OneVector projection tiles");
        return mlir::failure();
    }
    // C3/C7 FP32 results occupy forward ports 2..17. A page consumer
    // and the wide transpose uses forward 16..19. Keep MXM activations on
    // 20/21, with MXM results on reverse
    // 10/11 (packed 42/43), outside VXM reverse operand ports 0..7/16..23.
    const auto sumFlag=op.getConfigAttr().getAs<mlir::BoolAttr>("paired_sum_overlap");
    const auto ports=op.getPortsAttr().asArrayRef();
    const int64_t resultStream=ports[2], weightStreamBase=ports[3];
    const auto activationStreamFor=[&](int64_t hemisphere) {return ports[hemisphere];};
    const auto grouped = op.getConfigAttr().getAs<mlir::IntegerAttr>("output_groups_per_tile");
    const int64_t groupsPerTile = grouped ? grouped.getInt() : 1;
    const auto overlap = config.getAs<mlir::BoolAttr>("overlap_weights");
    if (longSweep && (groupsPerTile != 1 || (overlap && overlap.getValue())))
        return op.emitOpError("rectangular W8 sweeps require one native ACC span per MXM");
    const bool compactBands = resultPlacement.contains("compact_projection_bands");
    if (compactBands && (!longSweep || !resultPlacement.getAs<mlir::UnitAttr>("compact_projection_bands") ||
        !resultPlacement.contains("projection_row_bands") ||
        !resultPlacement.getAs<mlir::IntegerAttr>("instruction_count") ||
        resultPlacement.getAs<mlir::IntegerAttr>("instruction_count").getInt()!=m/2))
        return op.emitOpError("compact W8 drain requires two contiguous quarter-row groups");
    // The direct row consumer requires the striped accumulator drain.
    // A generic contiguous write would leave the three extra homes empty.
    if (resultPlacement.contains("projection_row_bands")) {
        const auto kind=weightPlacement.getAs<mlir::StringAttr>("kind");
        const auto stripes=op.getConfigAttr().getAs<mlir::IntegerAttr>("resident_token_stripes");
        if (!resultPlacement.getAs<mlir::ArrayAttr>("projection_row_bands") ||
            !fp32Partial || !blockScales || !weightType.getElementType().isInteger(8) ||
            !inputType.getElementType().isBF16() || !kind || kind.getValue()!="w8a16_mxm_weight_striped" ||
            !op.getConfigAttr().contains("acc_reduction") || !op.getConfigAttr().contains("paired_w8_stripes") ||
            !target::NativeProjectionTiming::fits(target) || (stripes && stripes.getInt()!=1) ||
            op.getConfigAttr().contains("yield_before_final_compute"))
            return op.emitOpError("projection bands require native striped W8 accumulator output");
    }
    if (fp32Partial && (!localDequant || (tokenBlocks != 1 && !longSweep) || groupsPerTile != 1
        || replicated || tokenPartition || solveOverlap || vectorOverlap
        || op.getConfigAttr().get("linear_tiling")
        || (op.getConfigAttr().getAs<mlir::BoolAttr>("overlap_weights") &&
            op.getConfigAttr().getAs<mlir::BoolAttr>("overlap_weights").getValue())))
        return op.emitOpError("FP32 accumulator export requires a local-dequant single token tile with four planar result streams");
    const int64_t accumulatorRows =
        target.throughput().mxm_accumulator_blocks * tile;
    if (grouped && (groupsPerTile <= 0 || outputGroups % groupsPerTile
        || groupsPerTile > accumulatorRows / m
        || (groupsPerTile != 1 && (replicated || tokenPartition)))) {
        op.emitError("invalid projection output tile for this placement");
        return mlir::failure();
    }
    const auto pagedAttr = weightPlacement.getAs<mlir::BoolAttr>("paged_weight");
    const int64_t weightPage = pagedAttr && pagedAttr.getValue() ? 0 : -1;
    int64_t stagingEnd = 0;
    if (const auto source = memoryPlan.getAs<mlir::DictionaryAttr>("source_input")) {
        const bool pair=source.getAs<mlir::StringAttr>("kind").getValue()=="fp16_pair_planar"
            && source.getAs<mlir::ArrayAttr>("slices").size()==2;
        stagingEnd = pair
            ? emitPlanarActivationStaging(rewriter, op.getLoc(), target, source,inputPlacement,m,k)
            : emitDistributedActivationStaging(rewriter, op.getLoc(), target,source,inputPlacement,m,k);
        if (stagingEnd < 0) {
            op.emitError("cannot stage projection input with independent MEM ICU queues");
            return mlir::failure();
        }
    }
    const int64_t localMxm = 0;
    const int64_t accumulatorBase = accumulatorRows - groupsPerTile * m;
    const int64_t accumulatorLatency =
        target.throughput().mxm0_accumulator_latency;
    const float scale =
        static_cast<float>(scaleAttr.getValueAsDouble());
    const auto westScale=op.getConfigAttr().getAs<mlir::FloatAttr>("rhs_scale_west");
    const auto scaleFor=[&](int64_t hemisphere) {
        return hemisphere && westScale?static_cast<float>(westScale.getValueAsDouble()):scale;
    };
    const auto blockScaleFor = [&](int64_t hemisphere, int64_t outputGroup,
                                   int64_t reduction) {
        return blockScales
            ? blockScales.asArrayRef()[(outputGroup * 2 + hemisphere) * reductionBlocks + reduction]
            : scaleFor(hemisphere);
    };
    const auto nativeWordsFor = [&](int64_t hemisphere) {
        const int64_t blocks=hemisphere ? westBlocks : reductionBlocks;
        llvm::SmallVector<mlir::DictionaryAttr> words(blocks);
        for(auto attr:nativeInputs) {
            auto p=llvm::cast<mlir::DictionaryAttr>(attr);
            if(p.getAs<mlir::IntegerAttr>("logical_side").getInt()!=hemisphere)continue;
            const auto block=p.getAs<mlir::IntegerAttr>("logical_block").getInt();
            if(block<0 || block>=blocks || words[block] || slices(p).size()!=2 ||
                p.getAs<mlir::StringAttr>("hemisphere").getValue()!=(hemisphere?"west":"east") ||
                p.getAs<mlir::IntegerAttr>("instruction_count").getInt()!=m)
                throw std::runtime_error("invalid native projection input word");
            words[block]=p;
        }
        if(llvm::any_of(words,[](auto p){return !p;}))
            throw std::runtime_error("incomplete native projection input words");
        return words;
    };
    const auto emitNativeInput = [&](int64_t hemisphere,int64_t computeCycle,
                                     int64_t period,int64_t groupPeriod,int64_t activationStream) {
        const auto words = nativeWordsFor(hemisphere);
        // Finish each segment before selecting the next one on a MEM ICU.
        // N is outside this segment sequence; issuing an N-loop per segment
        // would interleave unfinished instructions on the same queue.
        const auto rowStride=[](mlir::DictionaryAttr p)->int64_t {
            auto stride=p.getAs<mlir::IntegerAttr>("logical_row_stride");
            return stride?stride.getInt():1;
        };
        const auto address=[](mlir::DictionaryAttr p) {
            return p.getAs<mlir::IntegerAttr>("base_row").getInt();
        };
        for(int64_t group=0;group<outputGroups;++group)for(int64_t first=0;first<reductionBlocks;) {
            auto p=words[first];const auto ids=slices(p);
            const int64_t base=address(p),rowStep=rowStride(p);
            if(rowStep!=0 && rowStep!=1)throw std::runtime_error("invalid native projection row stride");
            const int64_t bank=p.getAs<mlir::IntegerAttr>("bank").getInt();
            int64_t stop=first+1;
            const int64_t blockStep=rowStep?m:1;
            while(stop<reductionBlocks && slices(words[stop])==ids &&
                words[stop].getAs<mlir::IntegerAttr>("bank").getInt()==bank &&
                rowStride(words[stop])==rowStep && address(words[stop])==base+(stop-first)*blockStep)++stop;
            const bool wholeReduction=first==0 && stop==reductionBlocks;
            for(int64_t byte=0;byte<2;++byte) {
                const auto latency=target.transport_latency(target::StreamEndpoint::Mem,
                    target::StreamEndpoint::MxmActivation,target::StreamDirection::East,ids[byte]);
                if(!latency)throw std::runtime_error("native projection input route is unavailable");
                emitMemDomain(rewriter,op.getLoc(),computeCycle+group*groupPeriod+first*period-*latency,
                    hemisphere*target.memory().slices_per_hemisphere+ids[byte],"read",base,
                    activationStream+byte,m,1,rowStep,"sram",-1,stop-first,period,blockStep,
                    wholeReduction?outputGroups:1,groupPeriod,0,bank);
            }
            if(wholeReduction)return;
            first=stop;
        }
    };

    if (const auto tiling = op.getConfigAttr().getAs<mlir::DictionaryAttr>("linear_tiling")) {
        const auto bm = tiling.getAs<mlir::IntegerAttr>("block_m");
        const auto bn = tiling.getAs<mlir::IntegerAttr>("block_n");
        const auto bk = tiling.getAs<mlir::IntegerAttr>("block_k");
        const auto orderAttr = tiling.getAs<mlir::StringAttr>("loop_order");
        const auto reuse = tiling.getAs<mlir::BoolAttr>("reuse_weights");
        const auto &throughput = target.throughput();
        const auto &memory = target.memory();
        if (!bm || !bn || !bk || !orderAttr || !reuse
            || !is_triton_loop_order(orderAttr.getValue()) || !localDequant
            || memory.hemispheres != 2 || throughput.mxms_per_hemisphere != 1
            || throughput.mxm_weight_buffers != 2 || !target.supports_mxm_weight_activation_overlap()
            || target.streams().streams_per_direction < 12 || replicated || tokenPartition
            || weightPage >= 0 || inputBinding < 0 || tile != 32 || throughput.mxm_columns != tile
            || bm.getInt() <= 0 || bm.getInt() % tile || m % bm.getInt()
            || bn.getInt() <= 0 || bn.getInt() % (2 * tile) || n % bn.getInt()
            || bk.getInt() <= 0 || bk.getInt() % tile || k % bk.getInt()) {
            op.emitError("invalid tiled W8A16 projection or unsupported double-buffered target");
            return mlir::failure();
        }
        const int64_t inputBank = inputPlacement.getAs<mlir::IntegerAttr>("bank").getInt();
        const int64_t weightBank = weightPlacement.getAs<mlir::IntegerAttr>("bank").getInt();
        if (llvm::any_of(weightSlices, [&](int64_t slice) {
                return llvm::is_contained(inputSlices, slice)
                    || (resultBank == weightBank && llvm::is_contained(resultSlices, slice));
            }) || (resultBank == inputBank && llvm::any_of(inputSlices, [&](int64_t slice) {
                return llvm::is_contained(resultSlices, slice);
            }))) {
            op.emitError("tiled W8A16 double buffering requires independent operand and result queues");
            return mlir::failure();
        }
        const auto order = orderAttr.getValue();
        const int64_t mTiles = bm.getInt() / tile, nTiles = bn.getInt() / (2 * tile);
        const int64_t kTiles = bk.getInt() / tile;
        const int64_t liveRows = triton_linear_accumulator_rows(order, bm.getInt(), bn.getInt());
        if (liveRows > accumulatorRows) {
            op.emitError("tiled W8A16 projection exceeds live accumulator capacity");
            return mlir::failure();
        }
        const auto axis = [](char dim) -> std::size_t { return dim == 'm' ? 0 : dim == 'n' ? 1 : 2; };
        const auto outer = axis(order[0]), middle = axis(order[1]), inner = axis(order[2]);
        const std::array<int64_t, 3> extents{mTiles, nTiles, reductionBlocks};
        const std::array<int64_t, 3> inputStrides{tile, 0, m};
        const std::array<int64_t, 3> weightStrides{0, reductionBlocks * 4, 4};
        const std::array<int64_t, 3> outputStrides{tile, m, 0};
        const bool keepM = order.find('m') > order.find('k');
        const bool keepN = order.find('n') > order.find('k');
        const std::array<int64_t, 3> accumulatorStrides{
            keepM ? tile : 0, keepN ? (keepM ? mTiles : 1) * tile : 0, 0};

        std::array<int64_t, 2> inputLatency{}, resultLatency{};
        const int64_t lead = throughput.mxm_local_load_to_compute_latency;
        for (std::size_t byte = 0; byte < inputSlices.size(); ++byte) {
            const auto input = target.transport_latency(target::StreamEndpoint::Mem,
                target::StreamEndpoint::MxmActivation, target::StreamDirection::East, inputSlices[byte]);
            const auto result = target.transport_latency(target::StreamEndpoint::MxmResult,
                target::StreamEndpoint::Mem, target::StreamDirection::West, resultSlices[byte]);
            if (!input || !result) {
                op.emitError("tiled W8A16 projection is missing an operand or result route");
                return mlir::failure();
            }
            inputLatency[byte] = *input;
            resultLatency[byte] = *result + target.mxm_first_result_latency();
            maxWeightLatency = std::max(maxWeightLatency, *input - lead);
        }
        const int64_t period = std::max({tile, int64_t{4}, lead,
            (target.mxm_result_window_cycles(tile) + lead + 1) / 2});
        const int64_t firstLoad = stagingEnd + maxWeightLatency;
        int64_t computeCycle = firstLoad + lead, installed = 0, lastWrite = 0;
        const auto loc = op.getLoc();

        // Explicit co-tenant traffic used by the contention experiment. Reserve
        // a periodic window on the east weight bank and emit its actual reads
        // so the SRAM port is also occupied when the binary runs on CModel.
        const auto reservation = op->getParentOfType<mlir::ModuleOp>()
            ->getAttrOfType<mlir::DictionaryAttr>("ftlpu.linear_weight_bank_reservation");
        int64_t busyStart = 0, busyLength = 0, busyPeriod = 0, busyCount = 0;
        const int64_t reservedLatency = weightReadLatency(weightSlices.front());
        if (reservation) {
            const auto start = reservation.getAs<mlir::IntegerAttr>("start");
            const auto length = reservation.getAs<mlir::IntegerAttr>("length");
            const auto interval = reservation.getAs<mlir::IntegerAttr>("period");
            const auto count = reservation.getAs<mlir::IntegerAttr>("count");
            const auto weightRows = weightPlacement.getAs<mlir::IntegerAttr>("instruction_count").getInt();
            if (!start || !length || !interval || !count || start.getInt() < 0
                || length.getInt() <= 0 || interval.getInt() <= length.getInt()
                || interval.getInt() - length.getInt() < 4
                || count.getInt() <= 0 || count.getInt() > memory.sram_depth_rows
                || start.getInt() > std::numeric_limits<int64_t>::max() - length.getInt()
                || count.getInt() - 1 > (std::numeric_limits<int64_t>::max()
                    - start.getInt() - length.getInt()) / interval.getInt()
                || weightBase + weightRows > memory.sram_depth_rows - length.getInt()) {
                op.emitError("weight SRAM reservation needs a four-cycle free slot between bursts and a disjoint scratch range");
                return mlir::failure();
            }
            busyStart = start.getInt();
            busyLength = length.getInt();
            busyPeriod = interval.getInt();
            busyCount = count.getInt();
            for (int64_t burst = 0; burst < busyCount; ++burst) {
                emitMemDomain(rewriter, loc, busyStart + burst * busyPeriod, weightSlices.front(), "read",
                    memory.sram_depth_rows - busyLength, target.streams().streams_per_direction - 1,
                    busyLength, 1, 1, "sram", -1, 1, 1, 0, 1, 1, 0, weightBank);
            }
        }

        // Emit runs along the innermost axis. K-outer orders keep this panel's
        // partial sums resident until all K slabs have finished.
        for (int64_t panelM = 0; panelM < tokenBlocks; panelM += mTiles) {
            for (int64_t panelN = 0; panelN < outputGroups; panelN += nTiles) {
                std::array<int64_t, 3> position{};
                for (position[outer] = 0; position[outer] < extents[outer]; ++position[outer]) {
                    for (position[middle] = 0; position[middle] < extents[middle]; ++position[middle]) {
                        const bool retainWeight = reuse.getValue() && inner == 0;
                        // A recurring reservation can delay individual weight
                        // installs. An entire resident-weight run still needs one install.
                        const int64_t runSize = reservation && !retainWeight ? 1
                            : inner == 2 ? kTiles : extents[inner];
                        for (position[inner] = 0; position[inner] < extents[inner]; position[inner] += runSize) {
                            const auto [row, group, reduction] = position;
                            const int64_t rowStart = (panelM + row) * tile;
                            const int64_t outputGroup = panelN + group;
                            const int64_t accumulator = row * accumulatorStrides[0]
                                + group * accumulatorStrides[1];
                            const bool finishes = reduction + (inner == 2 ? runSize : 1) == reductionBlocks;
                            const int64_t loads = retainWeight ? 1 : runSize;
                            const int64_t buffer = installed % 2;
                            if (reservation) {
                                const int64_t read = computeCycle - lead - reservedLatency;
                                if (read + 4 > busyStart) {
                                    const int64_t burst = (read + 3 - busyStart) / busyPeriod;
                                    if (burst < busyCount) {
                                        const int64_t end = busyStart + burst * busyPeriod + busyLength;
                                        computeCycle += std::max(int64_t{0}, end - read);
                                    }
                                }
                            }
                            MxmDomain load;
                            load.repeat_count = 4;
                            load.repeat_weight_column_stride = -1;
                            load.wave_count = loads;
                            load.wave_interval = period;
                            load.weight_buffer_mode = loads > 1 ? "toggle_dim1" : "fixed";
                            auto compute = load;
                            compute.repeat_count = tile;
                            compute.repeat_weight_column_stride = 0;
                            compute.wave_count = runSize;
                            compute.wave_accumulator_address_stride = accumulatorStrides[inner];
                            if (finishes && inner == 2) {
                                compute.terminal_dimension = 1;
                                compute.terminal_accumulator_destination = "stream";
                                compute.terminal_accumulator_clear = true;
                                compute.terminal_accumulator_output_format = dataFormat;
                            }
                            const bool allFinish = finishes && inner != 2;
                            for (int64_t hemi = 0; hemi < memory.hemispheres; ++hemi) {
                                const int64_t base = hemi * memory.slices_per_hemisphere;
                                const int64_t activationStream = 8 + hemi * 2;
                                const int64_t loadCycle = computeCycle - lead;
                                for (int64_t stream = 0; stream < 8; ++stream) {
                                    const auto slice = weightSlices[stream];
                                    emitMemDomain(rewriter, loc, loadCycle - weightReadLatency(slice), base + slice,
                                        "read", weightBase + (outputGroup * reductionBlocks + reduction) * 4,
                                        stream, 4, 1, 1, "sram", weightBinding,
                                        loads, period, weightStrides[inner], 1, 1, 0, weightBank);
                                }
                                emitMxmDequantDomain(rewriter, loc, loadCycle, hemi, scale, 4, 1,
                                    loads, period, 1, 1, weightBinding);
                                emitMxmDomain(rewriter, loc, loadCycle, hemi, "iw", buffer, 3,
                                    0, 0, 0, 1, "sram", true, "supercell", 0, dataFormat,
                                    "int8_dequant_bf16", {}, load);
                                emitMxmDomain(rewriter, loc, computeCycle, hemi, "compute", buffer, 0,
                                    activationStream, 0, accumulator, 1, allFinish ? "stream" : "sram",
                                    allFinish, "supercell", 0, dataFormat, {},
                                    allFinish ? dataFormat : llvm::StringRef{}, compute);
                                for (std::size_t byte = 0; byte < inputSlices.size(); ++byte) {
                                    emitMemDomain(rewriter, loc, computeCycle - inputLatency[byte],
                                        base + inputSlices[byte], "read", inputBase + reduction * m + rowStart,
                                        activationStream + byte, tile, 1, 1, "sram", inputBinding,
                                        runSize, period, inputStrides[inner], 1, 1, 0, inputBank);
                                    if (!finishes) continue;
                                    const int64_t write = computeCycle + resultLatency[byte]
                                        + (inner == 2 ? (runSize - 1) * period : 0);
                                    const int64_t writeCount = inner == 2 ? 1 : runSize;
                                    emitMemDomain(rewriter, loc, write, base + resultSlices[byte], "write",
                                        resultBase + outputGroup * m + rowStart,
                                        target.streams().streams_per_direction + byte, tile, 1, 1, "sram", -1,
                                        writeCount, period, outputStrides[inner], 1, 1, 0, resultBank);
                                    lastWrite = std::max(lastWrite, write + (writeCount - 1) * period + tile);
                                }
                            }
                            installed += loads;
                            computeCycle += runSize * period;
                        }
                    }
                }
            }
        }
        mlir::OperationState timeline(loc, TimelineOp::getOperationName());
        timeline.addAttributes({
            rewriter.getNamedAttr("name", rewriter.getStringAttr("linear_projection")),
            rewriter.getNamedAttr("start", rewriter.getI64IntegerAttr(0)),
            rewriter.getNamedAttr("end", rewriter.getI64IntegerAttr(busyCount == 0 ? lastWrite
                : std::max(lastWrite, busyStart + (busyCount - 1) * busyPeriod + busyLength))),
            rewriter.getNamedAttr("ftlpu.accumulator_rows_per_mxm", rewriter.getI64IntegerAttr(liveRows))});
        rewriter.create(timeline);
        return createBinding(rewriter, loc, {}, outputIndex, "output", "result", resultType, resultPlacement).getValue();
    }

    if (localDequant && (tokenBlocks == 1 || longSweep) && groupsPerTile == 1
        && (!overlap || !overlap.getValue())) {
        const int64_t accumulatorAddress = accumulatorBase;
        // Emit the projection's loop nest directly. Final-K compute exports
        // BF16 and clears its accumulator, so no accumulator-read command
        // has to interrupt the compute domain instruction between output groups.
        // MEM transport is a startup lead, not a per-K bubble. With two
        // weight buffers the next K tile loads while the current tile computes.
        // Block IW needs a complete supercell column on parallel streams.
        // When the configured budget is smaller, schedule native column IW.
        const int64_t stripes = weightSlices.size();
        const auto timing = target::ProjectionWsTiming::get(
            target, m, reductionBlocks, stripes, maxWeightLatency);
        const auto &[columnLoad, pingPong, rowsPerLoad, loadIssues, loadLead, period, groupPeriod] = timing;
        const int64_t weightCycle = stagingEnd + maxWeightLatency;
        const int64_t computeCycle = weightCycle + loadLead;
        // Co-located MXMs can consume one broadcast activation. Time-share
        // the weight slices and the result slices, each with one physical port.
        const int64_t unitsPerSide = target.throughput().mxms_per_hemisphere;
        const int64_t scaleWords=tile/scaleWidth;
        if (blockScales && (weightType.getElementType().isInteger(8) || fp8Blocks)) {
            const auto home=op.getConfigAttr().getAs<mlir::DictionaryAttr>("w8_scale_home");
            if (!home || slices(home).size()!=2 || replicated || tokenPartition ||
                solveOverlap || vectorOverlap)
                return op.emitOpError("block W8 projection requires a two-plane scale home and ordinary planar operands");
            const auto planes=slices(home);
            const auto stripeCountAttr=op.getConfigAttr().getAs<mlir::IntegerAttr>("resident_token_stripes");
            const auto stripeIndexAttr=op.getConfigAttr().getAs<mlir::IntegerAttr>("resident_token_index");
            const int64_t stripeCount=stripeCountAttr?stripeCountAttr.getInt():1;
            const int64_t stripeIndex=stripeIndexAttr?stripeIndexAttr.getInt():0;
            // Each side of an ordinary striped page owns alternating N tiles.
            // The native shift loader has no column address: the eight slices
            // must supply descending logical N, in a single SR, for the whole
            // physical K tile. Keep the Plan's activation/scale/result homes.
            const auto weightKind = weightPlacement.getAs<mlir::StringAttr>("kind");
            using WS = target::NativeProjectionTiming;
            if (scaleSplit || secondScales) {
                if (!scaleSplit || !secondScales || !weightKind ||
                    weightKind.getValue()!="w8a16_mxm_weight_striped" || fp8Blocks ||
                    !inputType.getElementType().isBF16() || stripeCount!=1 ||
                    op.getConfigAttr().contains("yield_before_final_compute") || !WS::fits(target) ||
                    !op.getConfigAttr().contains("acc_reduction") || !op.getConfigAttr().contains("split_mxm_results") ||
                    secondScales.size()*2!=blockScales.size() || scaleSplit.getInt()<=tile/2 ||
                    scaleSplit.getInt()>=tile || (n!=2*tile && n!=4*tile) ||
                    home.getAs<mlir::IntegerAttr>("instruction_count").getInt()!=blockScales.size()+secondScales.size() ||
                    llvm::any_of(secondScales.asArrayRef(),[](float x){return !std::isfinite(x) || x<=0.f;}))
                    return op.emitOpError("invalid native W8 split scale binding");
            }
            if (weightKind && weightKind.getValue() == "w8a16_mxm_weight_striped" &&
                inputType.getElementType().isBF16() && stripeCount == 1 &&
                !op.getConfigAttr().contains("yield_before_final_compute") &&
                WS::fits(target)) {
                const int64_t weightBank = weightPlacement.getAs<mlir::IntegerAttr>("bank").getInt();
                const int64_t scaleBank = home.getAs<mlir::IntegerAttr>("bank").getInt();
                const int64_t scaleBase = home.getAs<mlir::IntegerAttr>("base_row").getInt();
                const auto liveColumns = op.getConfigAttr().getAs<mlir::IntegerAttr>("graph_live_output_columns");
                const int64_t liveTiles = liveColumns && liveColumns.getInt() > 0
                    ? 1 + (liveColumns.getInt()-1)/tile : n/tile;
                if (liveColumns && liveColumns.getInt() <= 0)
                    return op.emitOpError("invalid cropped W8 projection width");
                const auto reverse = op.getConfigAttr().getAs<mlir::BoolAttr>("graph_pair_order_reversed");
                const auto resultStripe = resultPlacement.getAs<mlir::IntegerAttr>("bank_tile_rows");
                if (liveTiles <= 0 || liveTiles > n / tile ||
                    (resultStripe && resultStripe.getInt() && resultStripe.getInt() != m))
                    return op.emitOpError("invalid native W8 result tile placement");
                int64_t cursor = stagingEnd + WS::launch;
                int64_t ready = cursor;
                const auto chain=op.getConfigAttr().getAs<mlir::DictionaryAttr>("acc_reduction");
                const bool startsReduction=!chain || chain.getAs<mlir::IntegerAttr>("first_k").getInt()==0;
                const bool endsReduction=!chain || chain.getAs<mlir::IntegerAttr>("first_k").getInt()+k==
                    chain.getAs<mlir::IntegerAttr>("total_k").getInt();
                if (westBlocks!=reductionBlocks && (startsReduction || !endsReduction ||
                    liveTiles!=2 || (reverse && reverse.getValue())))
                    return op.emitOpError("asymmetric W8 requires two independent final reductions");
                if (chain && (outputGroups>unitsPerSide || groupsPerTile!=1 || (reverse && reverse.getValue())))
                    return op.emitOpError("ACC handoff requires a fixed output tile per MXM");
                namespace mm = compiler::matmul;
                const mm::UnitMap owners{unitsPerSide, std::min<int64_t>(unitsPerSide, outputGroups)};
                const bool paired = weightPlacement.contains("paired_w8_stripes");
                const bool dualDrain=op.getConfigAttr().contains("paired_planar_drain");
                int64_t chainBase=accumulatorBase;
                if (auto slot=op.getConfigAttr().getAs<mlir::IntegerAttr>("grouped_acc_context")) {
                    if (!chain || !paired || dualDrain || m!=tile || liveTiles!=4 ||
                        !slot.getType().isSignlessInteger(64) || slot.getInt()<0 ||
                        slot.getInt()>=accumulatorRows/tile ||
                        !op.getConfigAttr().contains("split_mxm_results"))
                        return op.emitOpError("invalid grouped output accumulator context");
                    chainBase=slot.getInt()*tile;
                }
                if (dualDrain && (!paired || (endsReduction && (fp32Partial || !resultStripe ||
                        resultStripe.getInt()!=m || resultSlices.size()!=2))))
                    return op.emitOpError("paired planar drain requires independent BF16 result banks");
                if (paired != op.getConfigAttr().contains("paired_w8_stripes") ||
                    (paired && (!chain || unitsPerSide != 2 || outputGroups != 2 ||
                        (liveTiles != 4 && !(liveTiles == 3 && (!endsReduction || (dualDrain && !fp32Partial)) &&
                            op.getConfigAttr().contains("split_mxm_results") &&
                            (!reverse || !reverse.getValue()))) ||
                        stripes != 8 || !pingPong || (m != tile && !longSweep))))
                    return op.emitOpError("paired W8 plan and physical projection ports disagree")
                        << " tiles=" << liveTiles << " stripes=" << stripes << " paired=" << paired
                        << " end=" << endsReduction << " split=" << op.getConfigAttr().contains("split_mxm_results")
                        << " dual=" << dualDrain << " fp32=" << fp32Partial;
                // Each side drains two consecutive column groups. A row band
                // changes only the receiving MEM queue, never the producer.
                const auto bands=resultPlacement.getAs<mlir::ArrayAttr>("projection_row_bands");
                const bool parallelBands=resultPlacement.contains("parallel_band_drain");
                // Only a closing grouped FP32 page with two reserved banks
                // and two independent result buses may drain both MXMs on
                // one activation. A saved one-bank Tensor stays serialized.
                const bool parallelOutput=op.getConfigAttr().contains("grouped_acc_context") &&
                    endsReduction && fp32Partial && resultStripe && resultStripe.getInt()==m &&
                    resultSlices.size()==4 && target.memory().banks_per_slice==2 && !bands;
                if (parallelBands && (!resultPlacement.getAs<mlir::UnitAttr>("parallel_band_drain") ||
                    !bands || dualDrain || !op.getConfigAttr().contains("split_mxm_results")))
                    return op.emitOpError("parallel FP32 bands require independent result streams");
                if (bands && (!paired || !endsReduction || !fp32Partial || resultSlices.size()!=4 ||
                        (resultStripe && resultStripe.getInt()) || m%4 || bands.size()!=3))
                    return op.emitOpError("invalid native row-band projection drain");
                if (bands) for (auto a:bands) {
                    auto h=llvm::dyn_cast<mlir::DictionaryAttr>(a);
                    if (!h || slices(h).size()!=4 ||
                        h.getAs<mlir::IntegerAttr>("instruction_count").getInt()!=m/2 ||
                        h.getAs<mlir::IntegerAttr>("address_stride").getInt()!=1 ||
                        h.getAs<mlir::StringAttr>("hemisphere").getValue()!="both")
                        return op.emitOpError("invalid native projection band home");
                }
                // Native W8 reads the next scale on 1/2 and striped weights
                // on 0 or 6 while consuming the shared BF16 pair on 8/9.
                // Require distinct MEM slices, even across banks. Segmented
                // activation views can change their ports between K blocks.
                const int64_t privateStripes = paired ? stripes/2 : stripes;
                for (int64_t outer = 0; outer < (paired ? reductionBlocks : outputGroups); ++outer) {
                    for (int64_t inner = 0; inner < (paired ? outputGroups : reductionBlocks); ++inner) {
                        const int64_t g = paired ? inner : outer;
                        const int64_t kb = paired ? outer : inner;
                        // Test the actual read planes on every live side. A segmented
                        // view is not by itself a reason to serialize the whole page.
                        const auto reduction = compiler::matmul::Reduction{startsReduction, endsReduction}
                            .part(kb, reductionBlocks);
                        const bool last = reduction.last;
                        const auto successor = owners.successor(pingPong, g, outputGroups,
                            kb + 1 < reductionBlocks, last, paired);
                        bool prefetch = successor != mm::Prefetch::Drain;
                        // The two scale bytes use the same queues on successive
                        // cycles. Align both Computes to the later Load; issue
                        // just one broadcast activation. Serialize result bursts
                        // only if they still share their MEM or SR ports.
                        const bool broadcast = paired && (!last || dualDrain || parallelBands || parallelOutput);
                        const int64_t parameter = cursor + (broadcast ? g : 0);
                        const int64_t load = parameter + WS::loadOffset;
                        const int64_t compute = cursor + int64_t(broadcast) + WS::computeOffset(tile);
                        // The resident product uses fixed VXM inputs and
                        // outputs on SR 0..3, 8..9, 16..21 (folded IDs).
                        const bool productWindow=op.getConfigAttr().contains("resident_product_overlap");
                        // Four VXM heads occupy low forward SRs. Keep all
                        // MXM ingress on distinct high forward routes. RX
                        // independently leases reverse SRs at runtime.
                        const bool activationWindow=op.getConfigAttr().contains("resident_activation_overlap");
                        const bool siblingWeight=owners.local(g)==1 &&
                            (paired || op.getConfigAttr().contains("reserved_sibling_weight"));
                        const int64_t weightStream = activationWindow ? (siblingWeight ? 26 : 24)
                            : siblingWeight ? 6 : productWindow ? 4 : 0;
                        const int64_t activationPort=activationWindow?30:productWindow?14:8;
                        // Keep both output pairs below the VXM's second hemisphere
                        // input ports while the activation and projection overlap.
                        const bool pairedPorts=op.getConfigAttr().contains("paired_activation_ports");
                        // Keep a full FP32 return lane per local MXM for the
                        // entire invocation, even for two-byte BF16 bursts.
                        const bool splitResults=op.getConfigAttr().contains("split_mxm_results");
                        if (splitResults && (!activationWindow || !productWindow || pairedPorts ||
                            unitsPerSide!=2 || target.streams().streams_per_direction!=32 ||
                            target.throughput().mxm_result_streams!=4))
                            return op.emitOpError("invalid independent MXM result route");
                        const int64_t resultPort=splitResults ?
                            44-4*owners.local(g) :
                            (productWindow?44:48)+((dualDrain || pairedPorts)?2*owners.local(g):0);
                        const int64_t result = compute + WS::resultOffset();
                        for (int64_t side = 0; side < 2; ++side) {
                            if (2*g + (reverse && reverse.getValue() ? 1-side : side) >= liveTiles) continue;
                            const int64_t sideBlocks=side ? westBlocks : reductionBlocks;
                            if (kb>=sideBlocks) continue;
                            const auto sideReduction=mm::Reduction{startsReduction,endsReduction}
                                .part(kb,sideBlocks);
                            const auto unit = owners.unit(side,g);
                            const auto base = side * target.memory().slices_per_hemisphere;
                            const auto read = [&](int64_t at, int64_t slice, int64_t row, int64_t port,
                                int64_t count, int64_t interval, int64_t stride, int64_t bank,
                                int64_t binding = -1, int64_t page = -1) {
                                emitMem(rewriter,op.getLoc(),at-WS::hop(slice),base+slice,"read",row,port,
                                    count,interval,stride,"sram",binding,bank,page);
                                op->getPrevNode()->setAttr("delay3",rewriter.getBoolAttr(true));
                            };
                            for (int byte = 0; byte < 2; ++byte) {
                                read(parameter,planes[byte],scaleBase+((g*2+side)*reductionBlocks+kb)*scaleWords,
                                    (activationWindow?28:productWindow?10:1)+byte,scaleWords,
                                    scaleWords>1?32:1,scaleWords>1?1:0,scaleBank);
                                op->getPrevNode()->setAttr("graph_scale_home",rewriter.getUnitAttr());
                            }
                            const auto secondWord=g*2+side-n/(2*tile);
                            const bool switchScale=scaleSplit && secondWord>=0;
                            if (switchScale) for (int byte=0;byte<2;++byte) {
                                // Parameter bytes use the same physical route as the
                                // first scale. Preload the inactive bank mid-sweep.
                                read(parameter+tile/2,planes[byte],
                                    scaleBase+blockScales.size()+secondWord*reductionBlocks+kb,
                                    (activationWindow?28:productWindow?10:1)+byte,1,1,0,scaleBank);
                                op->getPrevNode()->setAttr("graph_scale_home",rewriter.getUnitAttr());
                            }
                            for (int64_t s = 0; s < privateStripes; ++s) {
                                const auto sweep = compiler::matmul::native_weight_sweep(tile,privateStripes,s);
                                read(load+sweep.first_beat,weightSlices[(paired ? g*privateStripes : 0)+s],
                                    weightBase+((paired ? 0 : g*reductionBlocks)+kb)*sweep.rows,
                                    weightStream,sweep.rows,sweep.interval,1,weightBank,weightBinding,weightPage);
                            }
                            const auto source = nativeInputs ? nativeWordsFor(side)[kb] : inputPlacement;
                            const auto inputPlanes = slices(source);
                            const auto sourceBank = source.getAs<mlir::IntegerAttr>("bank").getInt();
                            // Scale and activation reads have separate SR ports.
                            // Only a shared (slice, bank) serializes them on
                            // one MEM ICU. Keep the weight route exclusion.
                            for (auto slice : inputPlanes) {
                                const mm::Planes input{slice, sourceBank};
                                for (auto weight : weightSlices)
                                    if (input.conflicts({weight,weightBank}, true)) prefetch = false;
                                for (auto scale : planes)
                                    if (input.conflicts({scale,scaleBank})) prefetch = false;
                            }
                            const auto row = nativeInputs ? source.getAs<mlir::IntegerAttr>("base_row").getInt() : inputBase+kb*m;
                            const auto stride = source.getAs<mlir::IntegerAttr>("logical_row_stride");
                            if (!broadcast || !g) for (int byte = 0; byte < 2; ++byte)
                                read(compute,inputPlanes[byte],row,activationPort+byte,m,1,stride?stride.getInt():1,
                                    sourceBank,nativeInputs?-1:inputBinding);
                            using Params = std::array<int32_t, 5>;
                            const MatmulPorts ports{unit, weightStream, activationPort, resultPort,
                                activationWindow ? Params{28,29,16,17,18} :
                                productWindow ? Params{10,11,12,13,5} : Params{1,2,3,4,5}};
                            emitMatmulTile(rewriter, op.getLoc(), ports, parameter, load, compute, m,
                                kb % target.throughput().mxm_weight_buffers,
                                fp8Blocks ? rtl::WeightFormat::Fp8E4M3Fn : rtl::WeightFormat::Int8,
                                sideReduction, chainBase, !fp32Partial);
                            if (switchScale) op->getPrevNode()->setAttr("second_scale_at",scaleSplit);
                            if (sideReduction.last) {
                                const auto bank = resultStripe && resultStripe.getInt() ? resultBank ^ (g%2) : resultBank;
                                for (int64_t b = 0; b < int64_t(resultSlices.size()); ++b) {
                                    const auto slice = resultSlices[b];
                                    const auto write = result + WS::writeOffset(slice);
                                    if (bands) {
                                        const auto rows=m/4;
                                        for (int64_t h=0;h<4;++h) {
                                            // Stagger the two drains by half the ring. Each
                                            // queue has one idle quarter between its writes.
                                            const int64_t dest=parallelBands && g ? (h^2) : h;
                                            auto receiver=dest?llvm::cast<mlir::DictionaryAttr>(bands[dest-1]):resultPlacement;
                                            const auto plane=slices(receiver)[b];
                                            const auto first=receiver.getAs<mlir::IntegerAttr>("base_row").getInt();
                                            const auto destBank=receiver.getAs<mlir::IntegerAttr>("bank").getInt();
                                            const auto at=result+h*rows+WS::writeOffset(plane);
                                            emitMem(rewriter,op.getLoc(),at,base+plane,"write",first+g*((dest || compactBands)?rows:m),
                                                resultPort+b,rows,1,1,"sram",-1,destBank);
                                            ready=std::max(ready,at+rows);
                                        }
                                    } else {
                                        emitMem(rewriter,op.getLoc(),write,base+slice,"write",resultBase+g*m,
                                            resultPort+b,m,1,1,"sram",-1,bank);
                                    }
                                    ready = std::max(ready,write+m);
                                }
                            }
                        }
                        ready = std::max(ready,result+m);
                        if (broadcast && g == 0) continue;
                        const int64_t drained = ready + WS::launch;
                        if (op.getConfigAttr().contains("resident_k_chain") &&
                            (!endsReduction || op.getConfigAttr().contains("resident_join_next")) &&
                            kb+1==reductionBlocks && g+1==outputGroups) {
                            if ((!dualDrain && outputGroups!=1) || reductionBlocks%2 || !pingPong || stagingEnd)
                                return op.emitOpError("resident K boundary has incompatible WS phase");
                            // Same dependency as two successive K blocks in one page.
                            // The successor's local cursor already includes WS::launch.
                            const auto next=cursor+WS::prefetchPeriod(tile,m,period,compute-cursor,false)-WS::launch;
                            mlir::OperationState edge(op.getLoc(),TimelineOp::getOperationName());
                            edge.addAttribute("name",rewriter.getStringAttr("resident_ws.next_k"));
                            edge.addAttribute("start",rewriter.getI64IntegerAttr(next-1));
                            edge.addAttribute("end",rewriter.getI64IntegerAttr(next));
                            rewriter.create(edge);
                        }
                        if (prefetch) {
                            // Compute and Backend shift by the same amount on
                            // successive tiles. It is the next Backend read,
                            // not the next Compute launch, that needs ACC data.
                            // Leave a writeback gap after m sequential rows to
                            // avoid both same-row hazards and parity conflicts.
                            // The previous load has finished at compute, and
                            // the next load uses an alternate buffer or unit.
                            if (successor == mm::Prefetch::PairedEgress)
                                cursor += m; // different unit, no same-ACC dependency
#ifdef FTLPU_EXPERIMENTAL_PAGE_HOLD
                            // At steady state each buffer is reused every two
                            // K steps. The first shifted write reaches the
                            // array after dequantization. The last activation
                            // of the old panel must already have left it at
                            // that edge. The two streams have identical skew.
                            else if (successor == mm::Prefetch::NextK && pingPong &&
                                     activationWindow && !fp8Blocks && !scaleSplit &&
                                     (m == tile || longSweep) && !(m%2) && reductionBlocks>1 &&
                                     rtl::Config::accumulator_banks==2 &&
                                     rtl::Config::read_to_write%2 &&
                                     target.throughput().mxm_weight_buffers==2 &&
                                     chain && !(paired && !dualDrain && startsReduction && !endsReduction &&
                                        !op.getConfigAttr().contains("grouped_acc_context") &&
                                        chain.getAs<mlir::IntegerAttr>("total_k").getInt()<2*k) &&
                                     !op.getConfigAttr().contains("resident_k_chain") &&
                                     (!paired || (broadcast &&
                                        (dualDrain || parallelBands || parallelOutput || !endsReduction || kb+2<reductionBlocks)))) {
                                const int64_t reuse=compute-cursor+m+1-
                                    WS::loadOffset-rtl::Config::dequant_stages;
                                // Keep successive row-zero reads on the same
                                // bank phase. A pending write is on the other
                                // bank (odd read-to-write distance).
                                auto step=std::max({period,(reuse+1)/2,
                                    int64_t(rtl::Config::read_to_write+1),tile});
                                step+=step%2;
                                cursor+=std::min(step,WS::prefetchPeriod(
                                    tile,m,period,compute-cursor,false));
                            }
#endif
                            else
                                cursor += WS::prefetchPeriod(tile, m, period, compute - cursor,
                                    fp8Blocks && !paired && successor != mm::Prefetch::NextUnit);
                        } else {
                            cursor = drained;
                        }
                    }
                }
                mlir::OperationState timeline(op.getLoc(),TimelineOp::getOperationName());
                timeline.addAttribute("name",rewriter.getStringAttr("linear_projection"));
                timeline.addAttribute("start",rewriter.getI64IntegerAttr(0));
                timeline.addAttribute("end",rewriter.getI64IntegerAttr(ready));
                rewriter.create(timeline);
                return createBinding(rewriter,op.getLoc(),{},outputIndex,"output","result",resultType,resultPlacement).getValue();
            }
            if (op.getConfigAttr().contains("acc_reduction"))
                return op.emitOpError("planned ACC handoff requires native striped W8 execution");
            if (stripeCount<1 || stripeIndex<0 || stripeIndex>=stripeCount ||
                stripeCount>accumulatorRows/m || (stripeCount>1 &&
                (!pingPong || outputGroups!=unitsPerSide || stagingEnd || !fp32Partial)))
                return op.emitOpError("incompatible resident WS token stripes");
            const auto burstRows=stripeCount*m;
            const auto previousRows=op.getConfigAttr().getAs<mlir::IntegerAttr>("previous_resident_rows");
            const auto wsPhase=op.getConfigAttr().getAs<mlir::IntegerAttr>("resident_ws_phase");
            const bool yieldFinal=op.getConfigAttr().contains("yield_before_final_compute");
            const int64_t resultBytes=fp32Partial?4:2;
            if (fp8Blocks && scaleWords>1)
                return op.emitOpError("wide FP8 needs a native striped weight sweep");
            const auto resultStripe=resultPlacement.getAs<mlir::IntegerAttr>("bank_tile_rows");
            const bool splitResultBanks=resultStripe && resultStripe.getInt()!=0;
            // During a paired VXM sum its two reverse operand groups occupy
            // SR 0..7 and 16..23. Two FP32 MXM writers fit exactly in 8..15.
            const auto writeStream=splitResultBanks && sumFlag && sumFlag.getValue() ? 8 : resultStream;
            if (splitResultBanks && (resultStripe.getInt()!=m || unitsPerSide!=2 ||
                writeStream+unitsPerSide*resultBytes>target.streams().streams_per_direction))
                return op.emitOpError("striped W8 result requires one row tile per bank and distinct MXM result streams");
            const auto liveColumns=op.getConfigAttr().getAs<mlir::IntegerAttr>("graph_live_output_columns");
            if (liveColumns && (liveColumns.getInt()<=0 || liveColumns.getInt()>n))
                return op.emitOpError("invalid live column count for a cropped projection page");
            const int64_t liveTiles=liveColumns ? 1+(liveColumns.getInt()-1)/tile : n/tile;
            const auto order=op.getConfigAttr().getAs<mlir::BoolAttr>("graph_pair_order_reversed");
            const int64_t scaleBase=home.getAs<mlir::IntegerAttr>("base_row").getInt();
            const int64_t scaleBank=home.getAs<mlir::IntegerAttr>("bank").getInt();
            // Scale and weight use the existing IW ingress, in successive slots.
            // The paired sum drains FP32 on forward 6..9 and 14..17. MXM
            // activation uses 10..11; two column IW streams and the scale
            // can time-share 12..13 without delaying the independent VXM sum.
            const bool pairedColumnIngress=sumFlag && sumFlag.getValue() && columnLoad &&
                unitsPerSide<=2 && target.streams().streams_per_direction>=24;
            const auto iwPortBase=pairedColumnIngress?activationStreamFor(0)+2:weightStreamBase;
            const int64_t scaleStream=std::min<int64_t>(iwPortBase,target.streams().streams_per_direction-2);
            int64_t readLead=std::max({maxWeightLatency,weightReadLatency(planes[0]),
                weightReadLatency(planes[1]),int64_t(target.streams().system_register_columns+2)});
            if(previousRows || yieldFinal)
                for(int64_t slice=0;slice<target.memory().slices_per_hemisphere;++slice)
                    readLead=std::max(readLead,weightReadLatency(slice));
            int64_t cursor=stagingEnd+readLead, lastWrite=cursor;
            const bool independentIngress=llvm::none_of(inputSlices,[&](auto slice){
                return llvm::is_contained(weightSlices,slice) || llvm::is_contained(planes,slice);
            });
            const bool independentEgress=llvm::none_of(resultSlices,[&](auto slice){
                return llvm::is_contained(weightSlices,slice) || llvm::is_contained(planes,slice);
            });
            const auto lastActivationStream=std::max(activationStreamFor(0),
                activationStreamFor(target.memory().hemispheres-1))+1;
            // A single K tile finishes each output group. Install the following
            // group in the other WS bank while the MXMs consume this group's
            // activations. Scale and IW occupy the upper forward streams.
            const bool overlapColumnGroups=pingPong && reductionBlocks==1 &&
                outputGroups>unitsPerSide && independentIngress && independentEgress &&
                lastActivationStream<scaleStream;
            int64_t nextComputeFloor=previousRows?readLead+previousRows.getInt():0;
            for (int64_t first=0; first<outputGroups; first+=unitsPerSide) {
                const int64_t count=std::min(unitsPerSide,outputGroups-first);
                // Each vector IW takes one column. Visit a whole physical
                // stripe before changing slices. Rotating the starting stripe
                // gives each local MXM an independent MEM ICU and SR in every
                // phase, using the existing packed weight image.
                const bool parallelIw=columnLoad && count>1 && count<=stripes &&
                    count<=target.throughput().mxm_prefill_weight_streams &&
                    iwPortBase+count<=target.streams().streams_per_direction;
                const auto loadSpan=parallelIw?count+loadIssues:count*(loadIssues+1);
                for (int64_t kTile=0; kTile<reductionBlocks; ++kTile) {
                    const bool final=kTile+1==reductionBlocks;
                    const auto lead=loadSpan-loadIssues+loadLead;
                    auto waveCompute=std::max(cursor+lead,nextComputeFloor);
                    if(final && yieldFinal) {
                        // All nonterminal partials and the final WS tile are
                        // resident here. Stop every ICU on this stable boundary.
                        const auto stop=waveCompute+commonBarrierDrainCycles(target);
                        if(stripeIndex==0) {
                            mlir::OperationState marker(op.getLoc(),TimelineOp::getOperationName());
                            marker.addAttributes({rewriter.getNamedAttr("name",rewriter.getStringAttr("resident_ws.page_stop")),
                                rewriter.getNamedAttr("start",rewriter.getI64IntegerAttr(waveCompute)),
                                rewriter.getNamedAttr("end",rewriter.getI64IntegerAttr(stop))});
                            rewriter.create(marker);
                        }
                        waveCompute=stop+readLead;
                    }
                    const auto compute=waveCompute+stripeIndex*m;
                    for (int64_t side=0; side<target.memory().hemispheres; ++side) {
                        const auto base=side*target.memory().slices_per_hemisphere;
                        const auto activation=activationStreamFor(side);
                        const int64_t logicalSide=order && order.getValue()?1-side:side;
                        const int64_t groupsOnSide=(liveTiles+1-logicalSide)/2;
                        const auto sideCount=std::clamp<int64_t>(groupsOnSide-first,0,count);
                        if (!sideCount) continue;
                        for (int64_t local=0; local<sideCount; ++local) {
                            const auto unit=side*unitsPerSide+local;
                            const auto group=first+local;
                            const auto load=cursor+local*(parallelIw?1:loadIssues+1);
                            const auto iwStart=parallelIw?cursor+count:load+1;
                            const auto weightPort=iwPortBase+(parallelIw?local:0);
                            const auto buffer=(overlapColumnGroups ? first/unitsPerSide : kTile+(wsPhase?wsPhase.getInt():0))
                                % target.throughput().mxm_weight_buffers;
                            if (stripeIndex==0) {
                                for(int byte=0;byte<2;++byte) {
                                    emitMem(rewriter,op.getLoc(),load-weightReadLatency(planes[byte]),
                                        base+planes[byte],"read",scaleBase+(group*2+side)*reductionBlocks+kTile,
                                        scaleStream+byte,1,1,0,"sram",-1,scaleBank);
                                    op->getPrevNode()->setAttr("graph_scale_home",rewriter.getUnitAttr());
                                }
                                emitMxmDequant(rewriter,op.getLoc(),load,unit,1.f);
                                op->getPrevNode()->setAttr("scale_load_stream",rewriter.getI64IntegerAttr(scaleStream));
                                for(int64_t phase=0;phase<stripes;++phase) {
                                    const auto s=parallelIw?(phase+local)%stripes:phase;
                                    const auto offset=parallelIw?phase*rowsPerLoad:(columnLoad?s:0);
                                    emitMemDomain(rewriter,op.getLoc(),iwStart+offset-weightReadLatency(weightSlices[s]),
                                        base+weightSlices[s],"read",weightBase+(group*reductionBlocks+kTile)*rowsPerLoad
                                            +(columnLoad?rowsPerLoad-1:0),weightPort+(columnLoad?0:s),
                                        rowsPerLoad,columnLoad&&!parallelIw?stripes:1,columnLoad?-1:1,"sram",weightBinding,
                                        1,1,0,1,1,0,weightPlacement.getAs<mlir::IntegerAttr>("bank").getInt(),weightPage);
                                    if (parallelIw) {
                                        MxmDomain iw;
                                        iw.repeat_count=rowsPerLoad;
                                        iw.repeat_weight_column_stride=stripes;
                                        const auto lanes=target.throughput().lanes_per_tile;
                                        emitMxmDomain(rewriter,op.getLoc(),iwStart+offset,unit,"iw",buffer,s/lanes,0,0,0,1,
                                            "sram",true,"vector",s%lanes,dataFormat,weightInputMode,{},iw,weightPort);
                                    }
                                }
                                emitMxmDequant(rewriter,op.getLoc(),iwStart,unit,1.f,loadIssues);
                                op->getPrevNode()->setAttr("use_scale_register",rewriter.getUnitAttr());
                                if (!parallelIw) {
                                    MxmDomain iw;
                                    iw.repeat_count=loadIssues;
                                    iw.repeat_weight_column_stride=columnLoad?1:-1;
                                    emitMxmDomain(rewriter,op.getLoc(),iwStart,unit,"iw",buffer,columnLoad?0:loadIssues-1,0,0,
                                        0,1,"sram",true,columnLoad?"vector":"block",0,dataFormat,weightInputMode,{},iw,weightPort);
                                }
                            }
                            MxmDomain rows;
                            rows.repeat_count=m;
                            // A striped result gives each co-located MXM its own bank
                            // and reverse SRs. Both then consume the same activation wave.
                            const auto outputStream=writeStream+(splitResultBanks?local*resultBytes:0);
                            emitMxmDomain(rewriter,op.getLoc(),compute+(final && !splitResultBanks?local*m:0),unit,"compute",buffer,0,
                                activation,outputStream,accumulatorAddress-stripeIndex*m,1,final?"stream":"sram",final,
                                "block",0,dataFormat,{},fp32Partial?"fp32":dataFormat,rows);
                        }
                        const auto activationHome=nativeInputs?nativeWordsFor(side)[kTile]:inputPlacement;
                        const auto activationPlanes=slices(activationHome);
                        const auto activationRow=nativeInputs?activationHome.getAs<mlir::IntegerAttr>("base_row").getInt():
                            inputBase+kTile*m;
                        const auto rowStride=activationHome.getAs<mlir::IntegerAttr>("logical_row_stride");
                        for(int byte=0;byte<2;++byte) {
                            const auto slice=activationPlanes[byte];
                            auto d=target.transport_latency(target::StreamEndpoint::Mem,target::StreamEndpoint::MxmActivation,
                                target::StreamDirection::East,slice);
                            if(!d)return mlir::failure();
                            emitMemDomain(rewriter,op.getLoc(),compute-*d,base+slice,"read",activationRow,
                                activation+byte,m,1,rowStride?rowStride.getInt():1,"sram",nativeInputs?-1:inputBinding,
                                final && !splitResultBanks?sideCount:1,m,0,1,1,0,
                                activationHome.getAs<mlir::IntegerAttr>("bank").getInt());
                        }
                        if(final)for(int byte=0;byte<resultBytes;++byte) {
                            const auto slice=resultSlices[byte];
                            auto d=target.transport_latency(target::StreamEndpoint::MxmResult,target::StreamEndpoint::Mem,
                                target::StreamDirection::West,slice);
                            if(!d)return mlir::failure();
                            const auto write=compute+target.mxm_first_result_latency()+*d;
                            const auto runs=splitResultBanks?sideCount:1;
                            const auto length=splitResultBanks?m:sideCount*m;
                            for (int64_t local=0;local<runs;++local) {
                                const auto group=first+local;
                                const auto bank=splitResultBanks?(resultBank^(group%2)):resultBank;
                                emitMem(rewriter,op.getLoc(),write,base+slice,"write",resultBase+group*m,
                                    target.streams().streams_per_direction+writeStream+local*resultBytes+byte,
                                    length,1,1,"sram",-1,bank);
                            }
                            lastWrite=std::max(lastWrite,write+length);
                        }
                    }
                    if (stripeCount>1 && !final) {
                        const auto firstCompute=compute-stripeIndex*m;
                        // Once the prior tile's final token enters Compute,
                        // its WS bank can receive the next wave. Start IW as
                        // soon as the other bank takes over, including K=1.
                        cursor=std::max(cursor+loadSpan,firstCompute);
                        nextComputeFloor=firstCompute+std::max(burstRows,accumulatorLatency);
                    } else if (overlapColumnGroups) {
                        // The current group has finished IW when Compute starts.
                        // Give its result writeback and any shared activation
                        // queues time to drain before issuing the next Compute.
                        // A third IW consequently cannot overwrite a live bank.
                        cursor=compute;
                        nextComputeFloor=std::max(lastWrite,compute+accumulatorLatency)+readLead;
                    } else if (!final && pingPong && independentIngress)
                        cursor+=std::max({loadSpan,burstRows,accumulatorLatency,(lead+burstRows+1)/2});
                    else
                        cursor=std::max({lastWrite,compute+accumulatorLatency,
                            compute+(final && !splitResultBanks?count:1)*m})+readLead;
                }
            }
            mlir::OperationState timeline(op.getLoc(),TimelineOp::getOperationName());
            timeline.addAttributes({rewriter.getNamedAttr("name",rewriter.getStringAttr("linear_projection")),
                rewriter.getNamedAttr("start",rewriter.getI64IntegerAttr(0)),
                rewriter.getNamedAttr("end",rewriter.getI64IntegerAttr(lastWrite))});
            rewriter.create(timeline);
            return createBinding(rewriter,op.getLoc(),{},outputIndex,"output","result",resultType,resultPlacement).getValue();
        }
        if (unitsPerSide > 1 && outputGroups > 1 && reductionBlocks > 1 &&
            pingPong && !replicated && !tokenPartition &&
            !solveOverlap && !vectorOverlap && !blockScales) {
            int64_t start = weightCycle, end = start;
            for (int64_t first = 0; first < outputGroups; first += unitsPerSide) {
                const int64_t count = std::min(unitsPerSide, outputGroups - first);
                const int64_t lead = (count - 1) * loadIssues + loadLead;
                const int64_t interval = std::max({count * loadIssues, m,
                    accumulatorLatency, (lead + m + 1) / 2});
                const int64_t compute = start + lead;
                const int64_t terminal = compute + (reductionBlocks - 1) * interval;
                for (int64_t side = 0; side < target.memory().hemispheres; ++side) {
                    const auto base = side * target.memory().slices_per_hemisphere;
                    const auto activation = activationStreamFor(side);
                    for (int64_t s = 0; s < stripes; ++s) {
                        const auto slice = weightSlices[s];
                        emitMemDomain(rewriter, op.getLoc(), start - weightReadLatency(slice) + (columnLoad ? s : 0),
                            base + slice, "read", weightBase + first * reductionBlocks * rowsPerLoad
                                + (columnLoad ? rowsPerLoad - 1 : 0),
                            weightStreamBase + (columnLoad ? 0 : s), rowsPerLoad,
                            columnLoad ? stripes : 1, columnLoad ? -1 : 1, "sram", weightBinding,
                            count, loadIssues, reductionBlocks * rowsPerLoad, reductionBlocks,
                            interval, rowsPerLoad, weightPlacement.getAs<mlir::IntegerAttr>("bank").getInt(), weightPage);
                    }
                    if (nativeInputs) {
                        // All local MXMs latch the same activation beat. Only the
                        // terminal K block is replayed to serialize result writes.
                        const auto words = nativeWordsFor(side);
                        for (int64_t block = 0; block < reductionBlocks; ++block) {
                            const auto home = words[block];
                            const auto planes = slices(home);
                            const auto address = home.getAs<mlir::IntegerAttr>("base_row").getInt();
                            const auto stride = home.getAs<mlir::IntegerAttr>("logical_row_stride");
                            const auto bank = home.getAs<mlir::IntegerAttr>("bank").getInt();
                            for (int byte = 0; byte < 2; ++byte) {
                                const auto delay = target.transport_latency(target::StreamEndpoint::Mem,
                                    target::StreamEndpoint::MxmActivation, target::StreamDirection::East, planes[byte]);
                                if (!delay) return mlir::failure();
                                emitMemDomain(rewriter, op.getLoc(), compute + block * interval - *delay,
                                    base + planes[byte], "read", address, activation + byte, m, 1,
                                    stride ? stride.getInt() : 1, "sram", -1,
                                    block + 1 == reductionBlocks ? count : 1, m, 0, 1, 1, 0, bank);
                            }
                        }
                    } else for (int byte = 0; byte < 2; ++byte) {
                        const auto slice = inputSlices[byte];
                        const auto delay = target.transport_latency(target::StreamEndpoint::Mem,
                            target::StreamEndpoint::MxmActivation, target::StreamDirection::East, slice);
                        if (!delay) return mlir::failure();
                        const auto bank = inputPlacement.getAs<mlir::IntegerAttr>("bank").getInt();
                        emitMemDomain(rewriter, op.getLoc(), compute - *delay, base + slice, "read",
                            inputBase, activation + byte, m, 1, 1, "sram", inputBinding,
                            reductionBlocks - 1, interval, m, 1, 1, 0, bank);
                        // Terminal results share the output route. Replay only
                        // the last K activation so each MXM drains in order.
                        emitMemDomain(rewriter, op.getLoc(), terminal - *delay, base + slice, "read",
                            inputBase + (reductionBlocks - 1) * m, activation + byte, m, 1, 1,
                            "sram", inputBinding, count, m, 0, 1, 1, 0, bank);
                    }
                    for (int64_t local = 0; local < count; ++local) {
                        const auto unit = side * unitsPerSide + local;
                        const auto iw = start + local * loadIssues;
                        projection_detail::ProjectionGemmSchedule g{m,reductionBlocks,1,interval,1};
                        projection_detail::ProjectionGemmSchedule::Binding b{
                            unit,0,activation,resultStream,accumulatorAddress,dataFormat};
                        emitMxmDequantDomain(rewriter, op.getLoc(), iw, unit, scaleFor(side),
                            loadIssues, 1, reductionBlocks, interval, 1, 1, scaleBinding);
                        g.emitLoad(rewriter, op.getLoc(), iw, b, loadIssues, columnLoad,
                            weightInputMode, weightStreamBase, "sram");
                        MxmDomain partial;
                        partial.repeat_count = m;
                        partial.wave_count = reductionBlocks - 1;
                        partial.wave_interval = interval;
                        partial.weight_buffer_mode = "toggle_dim1";
                        emitMxmDomain(rewriter, op.getLoc(), compute, unit, "compute", 0, 0, activation,
                            resultStream, accumulatorAddress, 1, "sram", false, "block", 0,
                            dataFormat, {}, "fp32", partial);
                        MxmDomain finalRows;
                        finalRows.repeat_count = m;
                        emitMxmDomain(rewriter, op.getLoc(), terminal + local * m, unit, "compute",
                            (reductionBlocks - 1) % 2, 0, activation, resultStream, accumulatorAddress,
                            1, "stream", true, "block", 0, dataFormat, {},
                            fp32Partial ? "fp32" : dataFormat, finalRows);
                    }
                    for (int byte = 0; byte < (fp32Partial ? 4 : 2); ++byte) {
                        const auto slice = resultSlices[byte];
                        const auto delay = target.transport_latency(target::StreamEndpoint::MxmResult,
                            target::StreamEndpoint::Mem, target::StreamDirection::West, slice);
                        if (!delay) return mlir::failure();
                        const auto write = terminal + target.mxm_first_result_latency() + *delay;
                        emitMemDomain(rewriter, op.getLoc(), write, base + slice, "write", resultBase + first * m,
                            target.streams().streams_per_direction + resultStream + byte,
                            count * m, 1, 1, "sram", -1, 1, 1, 0, 1, 1, 0, resultBank);
                        end = std::max(end, write + count * m);
                    }
                }
                start = terminal + count * m + std::max(accumulatorLatency, maxWeightLatency);
            }
            mlir::OperationState timeline(op.getLoc(), TimelineOp::getOperationName());
            timeline.addAttributes({rewriter.getNamedAttr("name", rewriter.getStringAttr("linear_projection")),
                rewriter.getNamedAttr("start", rewriter.getI64IntegerAttr(0)),
                rewriter.getNamedAttr("end", rewriter.getI64IntegerAttr(end))});
            rewriter.create(timeline);
            return createBinding(rewriter, op.getLoc(), {}, outputIndex, "output", "result",
                resultType, resultPlacement).getValue();
        }
        // The concurrent FP32 forward solve owns West 0..7 and returns
        // results on East 2..5. Keep projection traffic on separate existing
        // SR pairs without changing domains, buffer rotation, or cadence.
        for (int64_t hemisphere = 0; hemisphere < target.memory().hemispheres; ++hemisphere) {
            const int64_t unit = hemisphere * target.throughput().mxms_per_hemisphere;
            const int64_t activationStream = activationStreamFor(hemisphere);
            for (int64_t stream = 0; stream < stripes; ++stream) {
                const int64_t slice = weightSlices[stream];
                emitMemDomain(rewriter, op.getLoc(), weightCycle - weightReadLatency(slice) + (columnLoad ? stream : 0),
                    hemisphere * target.memory().slices_per_hemisphere + slice,
                    "read", weightBase + (columnLoad ? rowsPerLoad - 1 : 0),
                    weightStreamBase + (columnLoad ? 0 : stream), rowsPerLoad,
                    columnLoad ? stripes : 1, columnLoad ? -1 : 1, "sram", weightBinding,
                    reductionBlocks, period, rowsPerLoad, outputGroups, groupPeriod, reductionBlocks * rowsPerLoad,
                    weightPlacement.getAs<mlir::IntegerAttr>("bank").getInt(), weightPage);
            }
            if (blockScales) {
                // The existing dequant instruction has one immediate scale.
                // Emit each constant block in queue order while retaining the
                // shared closed-form MEM, IW and compute K/N domains. The
                // MXM array forms one FP32 K32 partial and the ACC adds those
                // partials in K order; only terminal K converts the output.
                for (int64_t group = 0; group < outputGroups; ++group)
                    for (int64_t reduction = 0; reduction < reductionBlocks; ++reduction)
                        emitMxmDequantDomain(rewriter, op.getLoc(),
                            weightCycle + group * groupPeriod + reduction * period,
                            unit, blockScaleFor(hemisphere, group, reduction),
                            loadIssues, 1, 1, 1, 1, 1, -1);
            } else {
                emitMxmDequantDomain(rewriter, op.getLoc(), weightCycle, unit, scaleFor(hemisphere),
                    loadIssues, 1, reductionBlocks, period, outputGroups, groupPeriod, scaleBinding);
            }
            const projection_detail::ProjectionGemmSchedule gemm{
                m, reductionBlocks, outputGroups, period, groupPeriod};
            const projection_detail::ProjectionGemmSchedule::Binding gemmBinding{
                unit, 0, activationStream, resultStream, accumulatorAddress, dataFormat};
            gemm.emitLoad(rewriter, op.getLoc(), weightCycle, gemmBinding,
                loadIssues, columnLoad, weightInputMode, weightStreamBase, "sram");
            if(nativeInputs)emitNativeInput(hemisphere,computeCycle,period,groupPeriod,activationStream);
            else for (int64_t byte = 0; byte < 2; ++byte) {
                const auto slice = inputSlices[byte];
                const auto latency = target.transport_latency(target::StreamEndpoint::Mem,
                    target::StreamEndpoint::MxmActivation, target::StreamDirection::East, slice);
                if (!latency) return mlir::failure();
                emitMemDomain(rewriter, op.getLoc(), computeCycle - *latency,
                    hemisphere * target.memory().slices_per_hemisphere + slice,
                    "read", inputBase, activationStream + byte, m, 1, 1,
                    "sram", inputBinding, reductionBlocks, period, m,
                    outputGroups, groupPeriod, 0,
                    inputPlacement.getAs<mlir::IntegerAttr>("bank").getInt());
            }
            gemm.emitCompute(rewriter, op.getLoc(), computeCycle,
                gemmBinding, false, {}, fp32Partial ? "fp32" : "");
            if (tokenPartition) {
                if (hemisphere != 0) continue; // only the first feature word is live
                const int64_t half = (m + 1) / 2;
                const int64_t resultCycle = computeCycle + (reductionBlocks - 1) * period
                    + target.mxm_first_result_latency();
                for (int64_t byte = 0; byte < 2; ++byte) {
                    const auto slice = resultSlices[byte];
                    const auto local = target.transport_latency(target::StreamEndpoint::MxmResult,
                        target::StreamEndpoint::Mem, target::StreamDirection::West, slice);
                    const auto bridge = target.transport_latency(target::StreamEndpoint::VxmBridgeResult,
                        target::StreamEndpoint::Mem, target::StreamDirection::East, slice);
                    if (!local || !bridge) return mlir::failure();
                    // Let the first half flow passively to the opposite MEM;
                    // consume the second half at the local result destination.
                    emitMemDomain(rewriter, op.getLoc(), resultCycle + half + *local,
                        slice, "write", resultBase, target.streams().streams_per_direction + byte,
                        m - half, 1, 1, "sram", -1, 1, 1, 0, 1, 1, 0, resultBank);
                    const int64_t delay = target.throughput().accumulator_to_vxm_latency
                        - target.mxm_first_result_latency() + *bridge;
                    emitMemDomain(rewriter, op.getLoc(), resultCycle + delay,
                        target.memory().slices_per_hemisphere + slice,
                        "write", resultBase, byte, half, 1, 1, "sram", -1,
                        1, 1, 0, 1, 1, 0, resultBank);
                }
                continue;
            }
            for (int64_t byte = 0; byte < (fp32Partial ? 4 : 2); ++byte) {
                const auto slice = resultSlices[(replicated ? 2*hemisphere : 0)+byte];
                const auto latency = target.transport_latency(target::StreamEndpoint::MxmResult,
                    target::StreamEndpoint::Mem, target::StreamDirection::West, slice);
                if (!latency) return mlir::failure();
                emitMemDomain(rewriter, op.getLoc(), computeCycle + (reductionBlocks - 1) * period
                        + target.mxm_first_result_latency() + *latency,
                    hemisphere * target.memory().slices_per_hemisphere + slice,
                    replicated ? "write_tap" : "write", resultBase,
                    target.streams().streams_per_direction + resultStream + byte,
                    m, 1, 1, "sram", -1, outputGroups, groupPeriod, m,
                    1, 1, 0, resultBank);
                if (replicated) {
                    const auto bridge = target.transport_latency(target::StreamEndpoint::VxmBridgeResult,
                        target::StreamEndpoint::Mem,target::StreamDirection::East,slice);
                    if (!bridge) return mlir::failure();
                    const auto delay = target.throughput().accumulator_to_vxm_latency
                        - target.mxm_first_result_latency() + *bridge;
                    emitMemDomain(rewriter, op.getLoc(), computeCycle+(reductionBlocks-1)*period
                        +target.mxm_first_result_latency()+delay,
                        (1-hemisphere)*target.memory().slices_per_hemisphere+slice,
                        "write",resultBase,byte,m,1,1,"sram",-1,
                        outputGroups,groupPeriod,m,1,1,0,resultBank);
                }
            }
        }
        mlir::OperationState timeline(op.getLoc(), TimelineOp::getOperationName());
        timeline.addAttributes({rewriter.getNamedAttr("name", rewriter.getStringAttr("linear_projection")),
            rewriter.getNamedAttr("start", rewriter.getI64IntegerAttr(0)),
            rewriter.getNamedAttr("end", rewriter.getI64IntegerAttr(timing.drainedEnd(weightCycle, outputGroups)))});
        rewriter.create(timeline);
        return createBinding(rewriter, op.getLoc(), {}, outputIndex, "output", "result", resultType, resultPlacement).getValue();
    }

    if (continuousMultiTile) {
        // A weight tile is reused by every token tile before advancing K.
        // Load K+1 into the other existing weight buffer while K computes;
        // MEM transport and IW are startup leads, not per-K barriers.
        // The compute descriptor needs [row, token tile, K], leaving no
        // dimension for N. Emit one complete descriptor per output group,
        // in queue order, rather than interleaving unfinished instructions.
        // Odd K retains the fallback: the cross-N load domain resets its
        // toggle_dim1 buffer at each output group.
        const bool columnLoad =
            target.throughput().mxm_prefill_weight_streams == 1;
        const int64_t loadLead = columnLoad ? 32
            : target.throughput().mxm_local_load_to_compute_latency;
        const int64_t period = std::max(
            {m, accumulatorLatency, int64_t{4}, (loadLead + m + 1) / 2});
        const int64_t groupPeriod = reductionBlocks * period;
        const int64_t weightCycle = stagingEnd + maxWeightLatency;
        const int64_t computeCycle = weightCycle + loadLead;
        const projection_detail::ProjectionGemmSchedule loadSchedule{
            m, reductionBlocks, outputGroups, period, groupPeriod};
        for (int64_t hemisphere = 0;
             hemisphere < target.memory().hemispheres; ++hemisphere) {
            const int64_t unit =
                hemisphere * target.throughput().mxms_per_hemisphere;
            const int64_t activationStream = activationStreamFor(hemisphere);
            for (int64_t stream = 0; stream < 8; ++stream) {
                const int64_t slice = weightSlices[stream];
                emitMemDomain(rewriter, op.getLoc(),
                    weightCycle - weightReadLatency(slice)
                        + (columnLoad ? stream : 0),
                    hemisphere * target.memory().slices_per_hemisphere + slice,
                    "read", weightBase + (columnLoad ? 3 : 0),
                    weightStreamBase + (columnLoad ? 0 : stream),
                    4, columnLoad ? 8 : 1, columnLoad ? -1 : 1,
                    "sram", weightBinding,
                    reductionBlocks, period, 4,
                    outputGroups, groupPeriod, reductionBlocks * 4,
                    weightPlacement.getAs<mlir::IntegerAttr>("bank").getInt(),
                    weightPage);
            }
            emitMxmDequantDomain(rewriter, op.getLoc(), weightCycle, unit,
                scaleFor(hemisphere), columnLoad ? 32 : 4, 1,
                reductionBlocks, period, outputGroups, groupPeriod,
                scaleBinding);
            const projection_detail::ProjectionGemmSchedule::Binding binding{
                unit, 0, activationStream, resultStream, accumulatorBase, dataFormat};
            loadSchedule.emitLoad(rewriter, op.getLoc(), weightCycle, binding,
                columnLoad ? 32 : 4, columnLoad,
                weightInputMode, weightStreamBase, "sram");
            for (int64_t byte = 0; byte < 2; ++byte) {
                const int64_t slice = inputSlices[byte];
                const auto latency = target.transport_latency(
                    target::StreamEndpoint::Mem,
                    target::StreamEndpoint::MxmActivation,
                    target::StreamDirection::East, slice);
                if (!latency) return mlir::failure();
                emitMemDomain(rewriter, op.getLoc(), computeCycle - *latency,
                    hemisphere * target.memory().slices_per_hemisphere + slice,
                    "read", inputBase, activationStream + byte,
                    m, 1, 1, "sram", inputBinding,
                    reductionBlocks, period, m,
                    outputGroups, groupPeriod, 0,
                    inputPlacement.getAs<mlir::IntegerAttr>("bank").getInt());
            }
            MxmDomain computeDomain;
            computeDomain.repeat_count = tile;
            computeDomain.wave_count = tokenBlocks;
            computeDomain.wave_interval = tile;
            // MXM's row index wraps at 32. The next token tile must select
            // a different ACC block instead of reusing the first 32 rows.
            computeDomain.wave_accumulator_address_stride = tile;
            computeDomain.group_count = reductionBlocks;
            computeDomain.group_interval = period;
            computeDomain.weight_buffer_mode = "toggle_dim2";
            computeDomain.terminal_dimension = 2;
            computeDomain.terminal_accumulator_destination = "stream";
            computeDomain.terminal_accumulator_clear = true;
            computeDomain.terminal_accumulator_output_format = dataFormat;
            for (int64_t outputGroup = 0;
                 outputGroup < outputGroups; ++outputGroup) {
                emitMxmDomain(rewriter, op.getLoc(),
                    computeCycle + outputGroup * groupPeriod, unit,
                    "compute", 0, 0, activationStream, resultStream,
                    accumulatorBase, 1, "sram", false, "block", 0,
                    dataFormat, {}, {}, computeDomain);
            }
            for (int64_t byte = 0; byte < 2; ++byte) {
                const int64_t slice = resultSlices[byte];
                const auto latency = target.transport_latency(
                    target::StreamEndpoint::MxmResult,
                    target::StreamEndpoint::Mem,
                    target::StreamDirection::West, slice);
                if (!latency) return mlir::failure();
                emitMemDomain(rewriter, op.getLoc(),
                    computeCycle + (reductionBlocks - 1) * period
                        + target.mxm_first_result_latency() + *latency,
                    hemisphere * target.memory().slices_per_hemisphere + slice,
                    "write", resultBase,
                    target.streams().streams_per_direction + resultStream + byte,
                    m, 1, 1, "sram", -1,
                    outputGroups, groupPeriod, m, 1, 1, 0, resultBank);
            }
        }
        mlir::OperationState timeline(op.getLoc(), TimelineOp::getOperationName());
        timeline.addAttributes({
            rewriter.getNamedAttr("name", rewriter.getStringAttr("linear_projection")),
            rewriter.getNamedAttr("start", rewriter.getI64IntegerAttr(0)),
            rewriter.getNamedAttr("end", rewriter.getI64IntegerAttr(
                computeCycle + outputGroups * groupPeriod + 64))});
        rewriter.create(timeline);
        return createBinding(rewriter, op.getLoc(), {}, outputIndex,
            "output", "result", resultType, resultPlacement).getValue();
    }
    if (overlap && overlap.getValue()) {
        const auto &throughput = target.throughput();
        if (!localDequant || tokenBlocks != 1 || replicated || tokenPartition
            || throughput.mxm_weight_buffers != 2
            || !throughput.mxm_weight_activation_overlap_enabled
            || target.streams().streams_per_direction < 8 + 2 * target.memory().hemispheres
            || weightPage >= 0
            || llvm::any_of(weightSlices, [&](int64_t slice) {
                return llvm::is_contained(inputSlices, slice)
                    || (resultBank == weightPlacement.getAs<mlir::IntegerAttr>("bank").getInt()
                        && llvm::is_contained(resultSlices, slice));
            })
            || (resultBank == inputPlacement.getAs<mlir::IntegerAttr>("bank").getInt()
                && llvm::any_of(inputSlices, [&](int64_t slice) {
                    return llvm::is_contained(resultSlices, slice);
                }))) {
            op.emitError("overlapped projection requires one token tile, two MXM "
                         "weight buffers and disjoint weight/input/output slices");
            return mlir::failure();
        }
        for (const auto slice : inputSlices)
            if (const auto latency = target.transport_latency(
                    target::StreamEndpoint::Mem, target::StreamEndpoint::MxmActivation,
                    target::StreamDirection::East, slice))
                maxWeightLatency = std::max(maxWeightLatency, *latency -
                    throughput.mxm_local_load_to_compute_latency);
        const int64_t loadLead = throughput.mxm_local_load_to_compute_latency;
        const int64_t bufferWindow = target.mxm_result_window_cycles(m);
        const int64_t stepPeriod = std::max({
            m, int64_t{4}, loadLead, (bufferWindow + loadLead + 1) / 2});
        int64_t nextLoad = stagingEnd + maxWeightLatency;
        int64_t lastWrite = 0;
        for (int64_t first = 0; first < outputGroups; first += groupsPerTile) {
            const int64_t reductionPeriod = groupsPerTile * stepPeriod;
            const int64_t computeCycle = nextLoad + loadLead;
            const int64_t buffer = first * reductionBlocks % 2;
            const auto toggle = groupsPerTile == 1 ? "toggle_dim2" : "toggle_dim1";
            for (int64_t hemi = 0; hemi < target.memory().hemispheres; ++hemi) {
                const int64_t base = hemi * target.memory().slices_per_hemisphere;
                const int64_t unit = hemi * throughput.mxms_per_hemisphere;
                // Give activations their own eastbound streams while the
                // next weight block uses the low eight streams.
                const int64_t activationStream = 8 + hemi * 2;
                for (int64_t stream = 0; stream < 8; ++stream) {
                    const auto slice = weightSlices[stream];
                    emitMemDomain(rewriter, op.getLoc(), nextLoad - weightReadLatency(slice),
                        base + slice, "read", weightBase + first * reductionBlocks * 4,
                        stream, 4, 1, 1, "sram", weightBinding,
                        groupsPerTile, stepPeriod, reductionBlocks * 4,
                        reductionBlocks, reductionPeriod, 4,
                        weightPlacement.getAs<mlir::IntegerAttr>("bank").getInt());
                }
                emitMxmDequantDomain(rewriter, op.getLoc(), nextLoad, unit, scale, 4, 1,
                    groupsPerTile, stepPeriod, reductionBlocks, reductionPeriod, weightBinding);
                MxmDomain load;
                load.repeat_count = 4;
                load.repeat_weight_column_stride = -1;
                load.wave_count = groupsPerTile;
                load.wave_interval = stepPeriod;
                load.group_count = reductionBlocks;
                load.group_interval = reductionPeriod;
                load.weight_buffer_mode = toggle;
                emitMxmDomain(rewriter, op.getLoc(), nextLoad, unit, "iw", buffer,
                    3, 0, 0, 0, 1, "sram", true, "supercell", 0, dataFormat,
                    execution->weight_input_mode(), {}, load);
                auto compute = load;
                compute.repeat_count = m;
                compute.repeat_weight_column_stride = 0;
                compute.wave_accumulator_address_stride = m;
                compute.terminal_dimension = 2;
                compute.terminal_accumulator_destination = "stream";
                compute.terminal_accumulator_clear = true;
                compute.terminal_accumulator_output_format = dataFormat;
                emitMxmDomain(rewriter, op.getLoc(), computeCycle, unit, "compute", buffer,
                    0, activationStream, 0, accumulatorBase, 1, "sram", false, "supercell", 0,
                    dataFormat, {}, {}, compute);
                for (int64_t byte = 0; byte < 2; ++byte) {
                    const auto inputSlice = inputSlices[byte];
                    const auto resultSlice = resultSlices[byte];
                    const auto inputLatency = target.transport_latency(
                        target::StreamEndpoint::Mem, target::StreamEndpoint::MxmActivation,
                        target::StreamDirection::East, inputSlice);
                    const auto resultLatency = target.transport_latency(
                        target::StreamEndpoint::MxmResult, target::StreamEndpoint::Mem,
                        target::StreamDirection::West, resultSlice);
                    if (!inputLatency || !resultLatency) return mlir::failure();
                    emitMemDomain(rewriter, op.getLoc(), computeCycle - *inputLatency,
                        base + inputSlice, "read", inputBase, activationStream + byte,
                        m, 1, 1, "sram", inputBinding, groupsPerTile, stepPeriod, 0,
                        reductionBlocks, reductionPeriod, m,
                        inputPlacement.getAs<mlir::IntegerAttr>("bank").getInt());
                    const auto write = computeCycle + (reductionBlocks - 1) * reductionPeriod
                        + target.mxm_first_result_latency() + *resultLatency;
                    emitMemDomain(rewriter, op.getLoc(), write, base + resultSlice, "write",
                        resultBase + first * m, target.streams().streams_per_direction + byte,
                        m, 1, 1, "sram", -1, groupsPerTile, stepPeriod, m, 1, 1, 0, resultBank);
                    lastWrite = std::max(lastWrite, write + (groupsPerTile - 1) * stepPeriod + m);
                }
            }
            nextLoad += reductionBlocks * reductionPeriod;
        }
        mlir::OperationState timeline(op.getLoc(), TimelineOp::getOperationName());
        timeline.addAttributes({
            rewriter.getNamedAttr("name", rewriter.getStringAttr("linear_projection")),
            rewriter.getNamedAttr("start", rewriter.getI64IntegerAttr(0)),
            rewriter.getNamedAttr("end", rewriter.getI64IntegerAttr(lastWrite))});
        rewriter.create(timeline);
        return createBinding(rewriter, op.getLoc(), {}, outputIndex, "output", "result",
            resultType, resultPlacement).getValue();
    }

    const bool columnLoad = localDequant
        && target.throughput().mxm_prefill_weight_streams == 1;
    const int64_t columnWeightStream = target.streams().streams_per_direction
        - target.throughput().mxm_int8_load_streams_per_cycle;
    int64_t phaseStart = stagingEnd;

    const int64_t stepsPerTile = reductionBlocks * groupsPerTile;
    for (int64_t tileStart = 0; tileStart < outputGroups; tileStart += groupsPerTile) {
        for (int64_t step = 0; step < stepsPerTile; ++step) {
            // Advance every group's reduction in order while the tile's
            // partial sums occupy separate accumulator ranges.
            const int64_t groupInTile = step % groupsPerTile;
            const int64_t outputGroup = tileStart + groupInTile;
            const int64_t reduction = step / groupsPerTile;
            const int64_t accumulatorAddress = accumulatorBase + groupInTile * m;
            const int64_t dequantStart =
                phaseStart + maxWeightLatency;
            const int64_t firstCompute = localDequant
                ? dequantStart + (columnLoad ? 32 : target.throughput().mxm_local_load_to_compute_latency)
                : dequantStart + vectorWeightLoadLead;
            const int64_t weightBuffer =
                (tileStart * reductionBlocks + step)
                % target.throughput().mxm_weight_buffers;
            for (int64_t hemisphere = 0;
                 hemisphere < target.memory().hemispheres;
                 ++hemisphere) {
                const char* hemi =
                    hemisphere == 0 ? "east" : "west";
                const int64_t cycle = dequantStart + (localDequant ? 0
                    : hemisphere * target.throughput().lanes_per_tile);
                const int64_t address = weightBase
                    + (outputGroup * reductionBlocks + reduction) * 4;
                for (int64_t stream = 0; stream < 8; ++stream) {
                    const int64_t slice = weightSlices[stream];
                    emitMemDomain(rewriter, op.getLoc(), cycle - weightReadLatency(slice) + (columnLoad ? stream : 0),
                        hemisphere * target.memory().slices_per_hemisphere + slice,
                        "read", address + (columnLoad ? 3 : 0),
                        columnLoad ? columnWeightStream : localDequant ? localMxm * target.throughput().mxm_int8_load_streams_per_cycle + stream
                            : target.streams().streams_per_direction + stream,
                        4, columnLoad ? 8 : 1, columnLoad ? -1 : 1, "sram", weightBinding, 1, 1, 0, 1, 1, 0,
                        weightPlacement.getAs<mlir::IntegerAttr>("bank").getInt(), weightPage);
                }
                const int64_t unit = hemisphere * target.throughput().mxms_per_hemisphere + localMxm;
                if (localDequant) {
                    emitMxmDequant(rewriter, op.getLoc(), cycle, unit, scaleFor(hemisphere), columnLoad ? 32 : 4, 1, scaleBinding);
                } else {
                    op.emitOpError("NMX2 projection requires local weight dequantization");
                    return mlir::failure();
                }
                MxmDomain loadDomain;
                loadDomain.repeat_count = columnLoad ? 32 : 4;
                loadDomain.repeat_weight_column_stride = columnLoad ? 1 : -1;
                emitMxmDomain(rewriter, op.getLoc(), cycle + (localDequant ? 0 : weightToIw),
                    unit, "iw", weightBuffer, columnLoad ? 0 : 3, 0, 0, 0, 1,
                    localDequant ? "sram" : "stream", true, columnLoad ? "vector" : "block", 0,
                    dataFormat, weightInputMode, {}, loadDomain,
                    columnLoad ? columnWeightStream : -1);
            }

            const bool finalReduction =
                reduction + 1 == reductionBlocks;
            for (int64_t tokenBlock = 0;
                 tokenBlock < tokenBlocks; ++tokenBlock) {
                const int64_t computeCycle =
                    firstCompute + tokenBlock * tile;
                for (int64_t hemisphere = 0;
                     hemisphere < target.memory().hemispheres;
                     ++hemisphere) {
                    for (int64_t byte = 0; byte < 2; ++byte) {
                        const int64_t slice = inputSlices[byte];
                        const auto latency = target.transport_latency(
                            target::StreamEndpoint::Mem,
                            target::StreamEndpoint::MxmActivation,
                            target::StreamDirection::East, slice);
                        if (!latency) return mlir::failure();
                        emitMem(rewriter, op.getLoc(),
                            computeCycle - *latency,
                            hemisphere
                                    * target.memory()
                                          .slices_per_hemisphere
                                + slice,
                            "read",
                            inputBase + reduction * m
                                + tokenBlock * tile,
                            hemisphere * 2 + byte, tile, 1, 1,
                            "sram", inputBinding,
                            inputPlacement.getAs<mlir::IntegerAttr>("bank").getInt());
                    }
                    emitMxm(rewriter, op.getLoc(), computeCycle,
                        hemisphere
                                * target.throughput()
                                      .mxms_per_hemisphere
                            + localMxm,
                        "compute", weightBuffer, 0,
                        hemisphere * 2, 0, tile, 1,
                        accumulatorAddress + tokenBlock * tile,
                        1, "sram", false, "block", 0,
                        dataFormat);
                }
            }
            phaseStart = firstCompute + tokenBlocks * tile;
            if (!finalReduction) continue;

            const int64_t castStart = phaseStart
                + accumulatorLatency
                + target.throughput().accumulator_read_to_vxm_latency;
            for (int64_t hemisphere = 0;
                 hemisphere < target.memory().hemispheres;
                 ++hemisphere) {
                const int64_t outputStream = 0;
                const int64_t readCycle = phaseStart + accumulatorLatency;
                MxmDomain readDomain;
                readDomain.repeat_count = m;
                readDomain.repeat_accumulator_address_stride = 1;
                emitMxmDomain(rewriter, op.getLoc(), readCycle,
                    hemisphere * target.throughput().mxms_per_hemisphere + localMxm,
                    "accumulator_read", 0, 0, 0, outputStream, accumulatorAddress, 1,
                    "stream", true, "block", 0, dataFormat, {}, dataFormat, readDomain);
                for (int64_t byte = 0; byte < 2; ++byte) {
                    const int64_t slice = resultSlices[byte];
                    const auto latency = target.transport_latency(target::StreamEndpoint::MxmResult,
                        target::StreamEndpoint::Mem, target::StreamDirection::West, slice);
                    if (!latency) return mlir::failure();
                    emitMemDomain(rewriter, op.getLoc(), readCycle + *latency,
                        hemisphere * target.memory().slices_per_hemisphere + slice, "write",
                        resultBase + outputGroup * m,
                        target.streams().streams_per_direction + outputStream + byte,
                        m, 1, 1, "sram", -1, 1, 1, 0, 1, 1, 0, resultBank);
                }
            }

            int64_t finalWriteLatency = 0;
            for (int64_t slice : resultSlices) {
                const auto latency = target.transport_latency(
                    target::StreamEndpoint::MxmResult,
                    target::StreamEndpoint::Mem,
                    target::StreamDirection::West, slice);
                if (!latency) return mlir::failure();
                finalWriteLatency =
                    std::max(finalWriteLatency, *latency);
            }
            phaseStart = castStart + m + finalWriteLatency;
        }
    }

    mlir::OperationState timeline(
        op.getLoc(), TimelineOp::getOperationName());
    timeline.addAttributes({
        rewriter.getNamedAttr(
            "name", rewriter.getStringAttr("linear_projection")),
        rewriter.getNamedAttr(
            "start", rewriter.getI64IntegerAttr(0)),
        rewriter.getNamedAttr(
            "end", rewriter.getI64IntegerAttr(phaseStart)),
    });
    rewriter.create(timeline);
    auto output = createBinding(rewriter, op.getLoc(), {},
        outputIndex, "output", "result",
        llvm::cast<mlir::RankedTensorType>(op.getResult().getType()),
        resultPlacement);
    return output.getValue();
}

} // namespace

mlir::LogicalResult lowerLinearProjectionSchedules(
    mlir::IRRewriter& rewriter, mlir::func::FuncOp function,
    const target::LPUTargetModel& target)
{
    llvm::SmallVector<stream::MxmOp> projections;
    function.walk([&](stream::MxmOp op) {
        if (op.getConfigAttr()) projections.push_back(op);
    });
    int64_t outputIndex = 0;
    for (stream::MxmOp projection : projections) {
        auto result = emitLinearProjection(
            rewriter, projection, target, outputIndex++);
        if (mlir::failed(result)) return mlir::failure();
        rewriter.replaceOp(projection, *result);
    }
    return mlir::success();
}

} // namespace ftlpu::compiler::schedule
