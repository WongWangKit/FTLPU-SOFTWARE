#include "FfnStageEmitter.hpp"

#include "FfnEmitterUtils.hpp"
#include "CommonBarrierSchedule.hpp"
#include "ftlpu/compiler/Support/float_format.hpp"

#include <algorithm>
#include <map>
#include <tuple>

namespace ftlpu::compiler::schedule::ffn_detail {

mlir::FailureOr<mlir::Value> emitFfnDownProjection(
    FfnEmissionContext& context, const FfnSwishEmission& swish)
{
    auto& rewriter = context.rewriter;
    auto& ffn = context.ffn;
    const auto& target = context.target;
    const auto& throughput = target.throughput();
    const int64_t tile = context.tile();
    const int64_t m = context.m();
    const int64_t intermediate = context.hidden();
    const int64_t weightLoadCycles =
        context.projection_timeline.weight_load_cycles;
    const int64_t projectionSlotInterval =
        context.projection_timeline.projection_slot_interval;
    const bool singleMxm = throughput.mxms_per_hemisphere == 1;
    const auto activationType = llvm::cast<mlir::RankedTensorType>(
        ffn.getActivation().getType());
    const llvm::StringRef dataFormat =
        activationType.getElementType().isBF16() ? "bf16" : "fp16";
    const int64_t logicalSlotsPerHemisphere =
        singleMxm ? 2 : throughput.mxms_per_hemisphere;
    const int64_t hiddenBaseRow =
        get_base_row(ffn.getHidden0Placement());
    const int64_t resultBank = ffn.getResultPlacement()
        .getAs<mlir::IntegerAttr>("bank").getInt();
    const int64_t resultBaseRow = get_base_row(ffn.getResultPlacement());
    const auto hiddenKind =
        ffn.getHidden0Placement().getAs<mlir::StringAttr>("kind");
    const bool hiddenDistributed16 = hiddenKind
        && hiddenKind.getValue() == "fp16_mxm_distributed_16";

    const auto downPlacement = context.down_weight_placement;
    const auto downKind = downPlacement.getAs<mlir::StringAttr>("kind");
    const bool denseSplitDown = downKind
        && downKind.getValue() == "w8a16_mxm_weight_wave_split_dense";
    int64_t reductionsPerWeightPage = 0;
    if (const auto paged = downPlacement.getAs<mlir::BoolAttr>(
            "paged_weight"); paged && paged.getValue()) {
        if (const auto granularity = downPlacement.getAs<mlir::IntegerAttr>(
                "page_granularity"))
            reductionsPerWeightPage = granularity.getInt();
    }
    // Preserve the actual materialized hidden placement for checkpoints. The
    // vector path uses four planar slices; it cannot be inferred from RMS2's
    // distributed placement or from the result's layout.
    int64_t hiddenBindingIndex = 65538;
    for (auto binding : ffn.getOperation()->getBlock()->getOps<BindingOp>())
        if (binding.getAccess() == "internal")
            hiddenBindingIndex = std::max(hiddenBindingIndex,
                static_cast<int64_t>(binding.getIndex()) + 1);
    const auto hiddenType = llvm::cast<mlir::RankedTensorType>(
        ffn.multiply.getResult().getType());
    // Hidden allocation reserves an activation-planar envelope, but vector
    // Swish/Down materialize alternating BF16 slice pairs at half that row
    // stride. Export the actual pair-planar layout for runtime unpacking.
    mlir::NamedAttrList hiddenPlacement(ffn.getHidden0Placement());
    if (!hiddenDistributed16)
        hiddenPlacement.set("kind", rewriter.getStringAttr("fp16_pair_planar"));
    mlir::OperationState hiddenBinding(ffn.getLoc(), BindingOp::getOperationName());
    hiddenBinding.addTypes(hiddenType);
    hiddenBinding.addAttributes({
        rewriter.getNamedAttr("index", rewriter.getI64IntegerAttr(hiddenBindingIndex)),
        rewriter.getNamedAttr("access", rewriter.getStringAttr("internal")),
        rewriter.getNamedAttr("role", rewriter.getStringAttr("workspace")),
        rewriter.getNamedAttr("name", rewriter.getStringAttr("ffn.hidden")),
        rewriter.getNamedAttr("bytes", rewriter.getI64IntegerAttr(
            hiddenType.getNumElements() * 2)),
        rewriter.getNamedAttr("placement", hiddenPlacement.getDictionary(rewriter.getContext())),
    });
    rewriter.create(hiddenBinding);
    auto downLastSwishCycle = swish.last_cycle;
    if (reductionsPerWeightPage > 0 && requestsRawMacroBarriers(ffn.getOperation(), target)) {
        // emitFfnSwish includes every owner-to-peer hidden SRAM mirror. Its
        // final MEM issue is a stable functional boundary: Gate/Up temporaries
        // are dead and Down consumes the materialized hidden value. Charge a
        // full drain interval before Down; the final linker still checks exact
        // SRAM reuse and rejects pages that cannot coexist at this stop.
        const auto binding = commonBarrierInputBinding(context.down_raw.getInput());
        const auto pageCount = downPlacement.getAs<mlir::IntegerAttr>("page_count");
        if (!binding || !pageCount || pageCount.getInt() <= 0 || pageCount.getInt() > 65535) {
            ffn.getOperation()->emitError("common Down paging requires a bounded input/page association");
            return mlir::failure();
        }
        const auto begin = swish.last_cycle + 1;
        const auto stop = begin + commonBarrierDrainCycles(target);
        downLastSwishCycle = stop - 1;
        mlir::OperationState cost(ffn.getLoc(), TimelineOp::getOperationName());
        cost.addAttributes({rewriter.getNamedAttr("name", rewriter.getStringAttr("common_barrier.drain_cost")),
            rewriter.getNamedAttr("start", rewriter.getI64IntegerAttr(begin)),
            rewriter.getNamedAttr("end", rewriter.getI64IntegerAttr(stop))});
        rewriter.create(cost);
        for (int64_t page = 0; page < pageCount.getInt(); ++page)
            emitCommonBarrierCandidate(rewriter, ffn.getLoc(), *binding, page, begin, stop);
    }
    auto timeline = planFfnDownProjectionTimeline(
        {context.m(), context.k(), intermediate, context.n()},
        context.projection_timeline, downLastSwishCycle,
        context.down_weight_slices, context.hidden_slices,
        context.result_slices, target, reductionsPerWeightPage,
        requestsRawMacroBarriers(ffn.getOperation(), target)
            && target.icu_memory().common_transport_overlap_version == 1
            ? commonBarrierDrainCycles(target) : 0);
    if (mlir::failed(timeline)) return mlir::failure();
    const bool serializedSlots = timeline->serialized_slots;
    const auto tritonTile = ffn.down0.getConfig().getAs<mlir::IntegerAttr>("output_tile_n");
    if (tritonTile && (tritonTile.getInt() < timeline->columns_per_wave
        || tritonTile.getInt() % timeline->columns_per_wave
        || context.n() % tritonTile.getInt())) {
        ffn.down0.emitError("Triton Down BLOCK_N must contain complete physical output waves");
        return mlir::failure();
    }
    const int64_t wavesPerTile = tritonTile
        ? tritonTile.getInt() / timeline->columns_per_wave : timeline->wave_count;
    int64_t downEnd = timeline->phase_start;
    struct PendingResultWrite {
        mlir::Value source;
        mlir::DictionaryAttr placement;
        int64_t cycle;
        int64_t outputWave;
        int64_t mTile;
        int64_t hemisphere;
        int64_t slice;
        int64_t stream;
        int64_t address;
    };
    std::map<std::tuple<int64_t, int64_t, int64_t>,
        llvm::SmallVector<PendingResultWrite>> pendingResultWrites;
    const int64_t reductionBlockCount =
        timeline->reduction_block_count;
    const int64_t pagesPerOutputWave = reductionsPerWeightPage > 0
        ? (reductionBlockCount + reductionsPerWeightPage - 1)
            / reductionsPerWeightPage
        : 0;
    const auto pageCountAttr = downPlacement.getAs<mlir::IntegerAttr>(
        "page_count");
    const bool flattenedDownPages = reductionsPerWeightPage > 0
        && pageCountAttr
        && pageCountAttr.getInt()
            < timeline->wave_count * pagesPerOutputWave;
    const auto sameWeightStorageDomain = [&](int64_t outputWave,
                                              int64_t lhs,
                                              int64_t rhs) {
        if (reductionsPerWeightPage <= 0) return true;
        const int64_t reductionsPerGroup = downPlacement
            .getAs<mlir::IntegerAttr>("page_items_per_slice_group")
            .getInt();
        const auto domainKey = [&](int64_t reduction) {
            const int64_t flatItem = outputWave * reductionBlockCount
                + reduction;
            const int64_t page = flattenedDownPages
                ? flatItem / reductionsPerWeightPage
                : outputWave * pagesPerOutputWave
                    + reduction / reductionsPerWeightPage;
            const int64_t itemInPage = flattenedDownPages
                ? flatItem % reductionsPerWeightPage
                : reduction % reductionsPerWeightPage;
            const int64_t group = itemInPage / reductionsPerGroup;
            return std::pair {page, group};
        };
        return domainKey(lhs) == domainKey(rhs);
    };
    const auto reductionRun = [&](int64_t outputWave, int64_t reduction) {
        std::pair<int64_t, int64_t> result {0, 0};
        const int64_t blockBase = outputWave * reductionBlockCount;
        int64_t cursor = 0;
        while (cursor < reductionBlockCount) {
            int64_t count = 1;
            int64_t interval = 1;
            if (cursor + 1 < reductionBlockCount
                && sameWeightStorageDomain(
                    outputWave, cursor, cursor + 1)) {
                interval = timeline->blocks[blockBase + cursor + 1]
                    .dequant_start
                    - timeline->blocks[blockBase + cursor].dequant_start;
                while (cursor + count < reductionBlockCount
                    && sameWeightStorageDomain(outputWave, cursor,
                        cursor + count)) {
                    const auto& previous = timeline->blocks[
                        blockBase + cursor + count - 1];
                    const auto& current = timeline->blocks[
                        blockBase + cursor + count];
                    if (current.dequant_start - previous.dequant_start
                        != interval)
                        break;
                    ++count;
                }
            }
            if (cursor == reduction) return std::pair {count, interval};
            if (reduction > cursor && reduction < cursor + count)
                return result;
            cursor += count;
        }
        return result;
    };
    const int64_t mTileCount =
        context.projection_timeline.m_tile_count;
    const auto storageRunBounds = [&](int64_t outputWave,
                                       int64_t reduction) {
        int64_t begin = reduction;
        while (begin > 0
            && sameWeightStorageDomain(
                outputWave, begin - 1, begin))
            --begin;
        int64_t end = reduction + 1;
        while (end < reductionBlockCount
            && sameWeightStorageDomain(
                outputWave, end - 1, end))
            ++end;
        return std::pair {begin, end - begin};
    };
    bool directSingleMxm = singleMxm
        && context.local_weight_dequant
        && (mTileCount == 1 || (hiddenDistributed16 && m == mTileCount * tile))
        && throughput.mxm_weight_buffers == 2
        && timeline->reduction_interval == 2 * projectionSlotInterval
        && projectionSlotInterval >= tile;
    if (directSingleMxm) {
        for (int64_t outputWave = 0;
             outputWave < timeline->wave_count && directSingleMxm;
             ++outputWave) {
            const int64_t blockBase = outputWave * reductionBlockCount;
            for (int64_t begin = 0; begin < reductionBlockCount;) {
                const auto [runBegin, runCount] =
                    storageRunBounds(outputWave, begin);
                if (runBegin != begin || runCount <= 0) {
                    directSingleMxm = false;
                    break;
                }
                const auto& signature = timeline->blocks[
                    blockBase + begin];
                if (signature.tiles.size() != mTileCount
                    || signature.tiles.front().segments.size() != 1) {
                    directSingleMxm = false;
                    break;
                }
                const auto& signatureSegment =
                    signature.tiles.front().segments.front();
                for (int64_t offset = 0; offset < runCount; ++offset) {
                    const auto& current = timeline->blocks[
                        blockBase + begin + offset];
                    if (current.active_hemispheres
                            != signature.active_hemispheres
                        || current.tiles.size() != mTileCount
                        || current.tiles.front().segments.size() != 1
                        || current.tiles.front().compute_cycle
                            != signature.tiles.front().compute_cycle
                                + offset * timeline->reduction_interval) {
                        directSingleMxm = false;
                        break;
                    }
                    const auto& segment =
                        current.tiles.front().segments.front();
                    if (segment.rows != signatureSegment.rows
                        || segment.stream_base
                            != signatureSegment.stream_base) {
                        directSingleMxm = false;
                        break;
                    }
                    // All token tiles share one weight buffer and form the
                    // middle dimension of a non-preemptible compute domain.
                    for (int64_t tokenTile = 0; tokenTile < mTileCount;
                         ++tokenTile) {
                        const auto& tokenSchedule = current.tiles[tokenTile];
                        if (tokenSchedule.segments.size() != 1
                            || tokenSchedule.segments.front().rows != tile
                            || tokenSchedule.segments.front().stream_base
                                != signatureSegment.stream_base
                            || tokenSchedule.compute_cycle
                                != current.tiles.front().compute_cycle
                                    + tokenTile * tile) {
                            directSingleMxm = false;
                            break;
                        }
                    }
                }
                begin += runCount;
            }
        }
    }
    const auto directSlotCycle = [&](int64_t outputWave,
                                      int64_t reduction,
                                      int64_t logicalSlot) {
        const auto [runBegin, runCount] =
            storageRunBounds(outputWave, reduction);
        const int64_t blockBase = outputWave * reductionBlockCount;
        const int64_t runCycle = timeline->blocks[
            blockBase + runBegin].tiles.front().compute_cycle;
        return runCycle
            + (logicalSlot * runCount + reduction - runBegin)
                * projectionSlotInterval;
    };
    const auto hiddenReductionRun = [&](int64_t outputWave,
                                         int64_t reduction,
                                         int64_t mTile,
                                         int64_t step) {
        if (directSingleMxm) {
            const auto [runBegin, runCount] =
                storageRunBounds(outputWave, reduction);
            const int64_t offset = reduction - runBegin;
            if (offset < 0 || offset >= step)
                return std::pair<int64_t, int64_t> {0, 0};
            return std::pair<int64_t, int64_t> {
                1 + (runCount - 1 - offset) / step,
                step * projectionSlotInterval};
        }
        if (mTileCount != 1)
            return std::pair<int64_t, int64_t> {1, 1};
        std::pair<int64_t, int64_t> result {0, 0};
        const int64_t blockBase = outputWave * reductionBlockCount;
        int64_t cursor = reduction % step;
        while (cursor < reductionBlockCount) {
            int64_t count = 1;
            int64_t interval = 1;
            if (cursor + step < reductionBlockCount
                && sameWeightStorageDomain(
                    outputWave, cursor, cursor + step)) {
                interval = timeline->blocks[blockBase + cursor + step]
                    .tiles[mTile]
                    .compute_cycle
                    - timeline->blocks[blockBase + cursor]
                          .tiles[mTile]
                          .compute_cycle;
                while (cursor + count * step < reductionBlockCount) {
                    const int64_t previousReduction =
                        cursor + (count - 1) * step;
                    const int64_t currentReduction = cursor + count * step;
                    // The activation stream is consumed by the MXM domain
                    // for the same dynamic weight page.  Keep its MEM affine
                    // loop inside that page so the linker can place one
                    // page-ready SYNC before every participating ICU.  A
                    // hardware ICU cannot stop halfway through an already
                    // decoded affine loop while the next page arrives.
                    if (!sameWeightStorageDomain(outputWave,
                            previousReduction, currentReduction))
                        break;
                    const auto& previous = timeline->blocks[
                        blockBase + previousReduction];
                    const auto& current = timeline->blocks[
                        blockBase + currentReduction];
                    if (current.tiles[mTile].compute_cycle
                            - previous.tiles[mTile].compute_cycle
                        != interval)
                        break;
                    ++count;
                }
            }
            if (cursor == reduction) return std::pair {count, interval};
            if (reduction > cursor
                && (reduction - cursor) % step == 0
                && reduction < cursor + count * step)
                return result;
            cursor += count * step;
        }
        return result;
    };
    const auto hasClosedComputeDomain = [&](int64_t outputWave,
                                             int64_t hemisphere) {
        if (singleMxm || !context.local_weight_dequant || mTileCount != 1
            || reductionBlockCount <= 0
            || (reductionBlockCount > 1
                && throughput.mxm_weight_buffers != 2))
            return false;
        const auto [weightCount, weightInterval] =
            reductionRun(outputWave, 0);
        (void)weightInterval;
        if (weightCount != reductionBlockCount) return false;
        const int64_t blockBase = outputWave * reductionBlockCount;
        const auto& first = timeline->blocks[blockBase];
        if (hemisphere >= first.active_hemispheres
            || first.tiles.size() != 1
            || first.tiles.front().segments.size() != 1)
            return false;
        const auto& signature = first.tiles.front().segments.front();
        const int64_t interval = reductionBlockCount > 1
            ? timeline->blocks[blockBase + 1].tiles.front().compute_cycle
                - first.tiles.front().compute_cycle
            : 1;
        if (reductionBlockCount > 1 && interval < signature.rows)
            return false;
        for (int64_t reduction = 0; reduction < reductionBlockCount;
             ++reduction) {
            if (reduction != 0
                && !sameWeightStorageDomain(
                    outputWave, reduction - 1, reduction))
                return false;
            const auto& current = timeline->blocks[blockBase + reduction];
            if (hemisphere >= current.active_hemispheres
                || current.tiles.size() != 1
                || current.tiles.front().segments.size() != 1)
                return false;
            const auto& segment = current.tiles.front().segments.front();
            if (segment.rows != signature.rows
                || segment.stream_base != signature.stream_base
                || current.tiles.front().compute_cycle
                    != first.tiles.front().compute_cycle
                        + reduction * interval)
                return false;
            if (throughput.mxm_weight_buffers == 2
                && current.weight_buffer
                    != (first.weight_buffer ^ (reduction & 1)))
                return false;
        }
        return true;
    };

    for (const FfnDownBlockSchedule& block : timeline->blocks) {
        const int64_t outputWave = block.output_wave;
        const int64_t reduction = block.reduction_block;
        const int64_t activeHemispheres = block.active_hemispheres;
        const int64_t weightBuffer = block.weight_buffer;

        const auto [directRunBegin, directRunCount] =
            storageRunBounds(outputWave, reduction);
        const auto [legacyWeightRunCount, legacyWeightRunInterval] =
            reductionRun(outputWave, reduction);
        for (int64_t hemisphere = 0;
             hemisphere < activeHemispheres; ++hemisphere) {
            const int64_t emittedLogicalSlots = serializedSlots
                ? logicalSlotsPerHemisphere : directSingleMxm
                ? 1 : (singleMxm ? 1 : logicalSlotsPerHemisphere);
            for (int64_t logicalSlot = 0;
                 logicalSlot < emittedLogicalSlots;
                 ++logicalSlot) {
                int64_t weightRunCount = legacyWeightRunCount;
                int64_t weightRunInterval = legacyWeightRunInterval;
                if (directSingleMxm) {
                    // Delay the entire storage run by the buffer-retirement
                    // latency.  The former prelude used the undelayed first
                    // load and split each page into two MEM domains.  Its
                    // later loads already used this offset, so moving only
                    // that prelude gives one affine domain without changing
                    // the steady-state load or compute cycles.
                    weightRunCount = reduction == directRunBegin
                        ? directRunCount : 0;
                    weightRunInterval = projectionSlotInterval;
                }
                if (weightRunCount == 0) continue;
                const int64_t localMxm = singleMxm ? 0 : logicalSlot;
                const int64_t unit =
                    hemisphere * throughput.mxms_per_hemisphere
                    + localMxm;
                const int64_t start = serializedSlots
                    ? block.dequant_start + logicalSlot * timeline->second_slot_offsets[outputWave]
                    : directSingleMxm
                    ? directSlotCycle(
                          outputWave, reduction, logicalSlot) - tile
                        + (throughput.mxm_prefill_weight_streams == 1
                            ? 0 : target.mxm_first_result_latency())
                    : singleMxm
                    ? block.dequant_start + logicalSlot * tile
                    : block.dequant_start
                        + (hemisphere * logicalSlotsPerHemisphere
                              + logicalSlot)
                            * weightLoadCycles;
                const auto placement = context.down_weight_placement;
                const int64_t bindingBase = placement
                        .getAs<mlir::IntegerAttr>("base_row")
                        .getInt();
                const int64_t logicalBase = bindingBase
                    + (outputWave * (intermediate / tile) + reduction)
                        * logicalSlotsPerHemisphere
                        * weightLoadCycles
                    + logicalSlot * weightLoadCycles;
                int64_t base = logicalBase;
                int64_t page = -1;
                int64_t bank = placement
                    .getAs<mlir::IntegerAttr>("bank").getInt();
                llvm::SmallVector<int64_t> selectedWeightSlices(
                    context.down_weight_slices.begin(),
                    context.down_weight_slices.end());
                if (auto paged = placement.getAs<mlir::BoolAttr>(
                        "paged_weight"); paged && paged.getValue()) {
                    const int64_t reductionsPerPage = placement
                        .getAs<mlir::IntegerAttr>("page_granularity")
                        .getInt();
                    const int64_t reductionsPerGroup = placement
                        .getAs<mlir::IntegerAttr>(
                            "page_items_per_slice_group")
                        .getInt();
                    if (reductionsPerPage <= 0
                        || reductionsPerGroup <= 0) {
                        ffn.getOperation()->emitError(
                            "paged Down projection has invalid page geometry");
                        return mlir::failure();
                    }
                    const int64_t flatItem = outputWave
                        * reductionBlockCount + reduction;
                    page = flattenedDownPages
                        ? flatItem / reductionsPerPage
                        : outputWave * pagesPerOutputWave
                            + reduction / reductionsPerPage;
                    auto pagePlacement = resolve_page_placement(
                        placement, page);
                    if (mlir::failed(pagePlacement)) {
                        ffn.getOperation()->emitError(
                            "paged Down projection has invalid physical page placement")
                            << ": page=" << page;
                        return mlir::failure();
                    }
                    bank = pagePlacement->bank;
                    const int64_t reductionInPage = flattenedDownPages
                        ? flatItem % reductionsPerPage
                        : reduction % reductionsPerPage;
                    const int64_t sliceGroup =
                        pagePlacement->slice_group_base
                        + reductionInPage / reductionsPerGroup;
                    const int64_t localReduction =
                        reductionInPage % reductionsPerGroup;
                    const auto storage = placement
                        .getAs<mlir::ArrayAttr>("page_storage_slices");
                    const int64_t loadSliceCount =
                        static_cast<int64_t>(selectedWeightSlices.size());
                    const int64_t storageGroups =
                        static_cast<int64_t>(storage.size()) / loadSliceCount;
                    const bool splitDualMxmSlots = !singleMxm
                        && target.uses_dedicated_slice_roles()
                        && storageGroups >= 4
                        && pagePlacement->slice_group_base
                                + pagePlacement->slice_group_count
                            <= storageGroups / 2;
                    if (sliceGroup
                            >= pagePlacement->slice_group_base
                                + pagePlacement->slice_group_count) {
                        ffn.getOperation()->emitError(
                            "paged Down reduction exceeds its physical slice groups")
                            << ": page=" << page
                            << ", reduction=" << reduction;
                        return mlir::failure();
                    }
                    selectedWeightSlices.clear();
                    const int64_t physicalSliceGroup = sliceGroup
                        + (splitDualMxmSlots
                              ? logicalSlot * (storageGroups / 2) : 0);
                    for (int64_t index = 0; index < loadSliceCount; ++index)
                        selectedWeightSlices.push_back(
                            llvm::cast<mlir::IntegerAttr>(
                                storage[physicalSliceGroup * loadSliceCount + index])
                                .getInt());
                    if (denseSplitDown && !splitDualMxmSlots) {
                        ffn.getOperation()->emitError(
                            "dense split Down weights require disjoint MXM slice groups");
                        return mlir::failure();
                    }
                    base = bindingBase + pagePlacement->base_row
                        + localReduction * (denseSplitDown ? 1 : logicalSlotsPerHemisphere)
                            * weightLoadCycles
                        + (denseSplitDown ? 0 : logicalSlot * weightLoadCycles);
                }
                const auto rawType =
                    llvm::cast<mlir::RankedTensorType>(
                        context.down_raw.getInput().getType());
                const auto activationType =
                    llvm::cast<mlir::RankedTensorType>(
                        ffn.getActivation().getType());
                const auto dequantizedType =
                    mlir::RankedTensorType::get(rawType.getShape(),
                        activationType.getElementType());
                FfnLoopDomain weightDomain;
                if (serializedSlots) {
                    weightDomain.wave_count = weightRunCount;
                    weightDomain.wave_interval = weightRunInterval;
                    weightDomain.wave_address_stride = logicalSlotsPerHemisphere * weightLoadCycles;
                } else if (directSingleMxm) {
                    // The two logical slots execute consecutively on the
                    // same physical MXM.  Reuse its INT8 stream window and
                    // express slot selection as the outer MEM dimension.
                    weightDomain.wave_count = weightRunCount;
                    weightDomain.wave_interval = weightRunInterval;
                    weightDomain.wave_address_stride =
                        logicalSlotsPerHemisphere * weightLoadCycles;
                    weightDomain.group_count = logicalSlotsPerHemisphere;
                    weightDomain.group_interval =
                        weightRunCount * weightRunInterval;
                    weightDomain.group_address_stride = weightLoadCycles;
                } else if (singleMxm) {
                    weightDomain.wave_count =
                        logicalSlotsPerHemisphere;
                    weightDomain.wave_interval = tile;
                    weightDomain.wave_address_stride = weightLoadCycles;
                    weightDomain.group_count = weightRunCount;
                    weightDomain.group_interval = weightRunInterval;
                    weightDomain.group_address_stride =
                        logicalSlotsPerHemisphere * weightLoadCycles;
                } else {
                    weightDomain.wave_count = weightRunCount;
                    weightDomain.wave_interval = weightRunInterval;
                    weightDomain.wave_address_stride =
                        (denseSplitDown ? 1 : logicalSlotsPerHemisphere) * weightLoadCycles;
                }
                if (requestsRawMacroBarriers(ffn.getOperation(), target)
                    && target.icu_memory().common_transport_overlap_version == 1
                    && hemisphere == 0 && logicalSlot == 0 && page > 0
                    && reduction % reductionsPerWeightPage == 0) {
                    const auto binding = commonBarrierInputBinding(context.down_raw.getInput());
                    if (!binding) return mlir::failure();
                    int64_t firstRead = start;
                    for (std::size_t i=0;i<selectedWeightSlices.size();++i)
                        firstRead = std::min(firstRead, start - context.eastMxmLatency(selectedWeightSlices[i])
                            + (throughput.mxm_prefill_weight_streams == 1 ? static_cast<int64_t>(i) : 0));
                    const auto begin = firstRead - commonBarrierDrainCycles(target);
                    emitCommonBarrierCandidate(rewriter,ffn.getLoc(),*binding,page,begin,firstRead);
                    mlir::OperationState cost(ffn.getLoc(),TimelineOp::getOperationName());
                    cost.addAttributes({rewriter.getNamedAttr("name",rewriter.getStringAttr("common_barrier.drain_cost")),
                        rewriter.getNamedAttr("start",rewriter.getI64IntegerAttr(begin)),
                        rewriter.getNamedAttr("end",rewriter.getI64IntegerAttr(firstRead))});
                    rewriter.create(cost);
                }
                // Down projection keeps its per-window MXM control domains.
                emitFfnWeightTile(rewriter, ffn.getLoc(),
                    context.down_raw,
                    dequantizedType,
                    selectedWeightSlices, target,
                    ffn.getDownRhsScale().convertToFloat(), start,
                    base, hemisphere, logicalSlot, unit,
                    directSingleMxm
                        ? ((logicalSlot * directRunCount) % 2)
                        : (singleMxm ? logicalSlot : weightBuffer),
                    context.local_weight_dequant, bank, page,
                    logicalBase, context.down_weight_placement,
                    weightDomain,
                    serializedSlots ? "fixed" : directSingleMxm
                        ? (weightRunCount * logicalSlotsPerHemisphere > 1
                                ? "toggle_dim2" : "fixed")
                    : weightRunCount > 1 || singleMxm
                        ? "toggle_dim2" : "fixed",
                    std::nullopt, true, -1);
            }
        }

        for (const FfnDownTileSchedule& tileSchedule : block.tiles) {
            const int64_t mTile = tileSchedule.m_tile;
            const int64_t computeCycle = tileSchedule.compute_cycle;
            const int64_t down0ComputeCycle = directSingleMxm
                ? directSlotCycle(outputWave, reduction, 0) + mTile * tile
                : computeCycle;
            const int64_t down1ComputeCycle = directSingleMxm
                ? directSlotCycle(outputWave, reduction, 1) + mTile * tile
                : computeCycle
                    + (serializedSlots ? timeline->second_slot_offsets[outputWave]
                        : singleMxm ? projectionSlotInterval : 0);
            downEnd = std::max(downEnd,
                down1ComputeCycle
                    + target.mxm_first_result_latency() + tile);
            for (int64_t hemisphere = 0;
                 hemisphere < activeHemispheres; ++hemisphere) {
                const bool closedComputeDomain =
                    hasClosedComputeDomain(outputWave, hemisphere);
                const bool closedComputeLeader =
                    closedComputeDomain && reduction == 0;
                int64_t rowOffset = 0;
                for (const FfnStreamSegment& segment :
                    tileSchedule.segments) {
                    const int64_t segmentCycle =
                        down0ComputeCycle + rowOffset;
                    const int64_t down0Cycle = segmentCycle;
                    const int64_t down1Cycle =
                        down1ComputeCycle + rowOffset;
                    const auto emitHidden = [&](int64_t consumerCycle,
                                                bool includeSecondSlot) {
                        mlir::Value hiddenValue = swish.hidden;
                        if (directSingleMxm && mTileCount > 1 && mTile != 0)
                            return hiddenValue;
                        const int64_t reductionStep =
                            hiddenDistributed16 ? 1 : 2;
                        const auto [hiddenRunCount, hiddenRunInterval] =
                            hiddenReductionRun(outputWave, reduction,
                                mTile, reductionStep);
                        if (hiddenRunCount == 0) return hiddenValue;
                        FfnLoopDomain slotDomain;
                        if (directSingleMxm && mTileCount > 1) {
                            // A separate domain per logical output slot:
                            // slice rows, token tiles, reductions in this page.
                            // No domain spans a dynamic page-ready barrier.
                            slotDomain.wave_count = mTileCount;
                            slotDomain.wave_interval = tile;
                            slotDomain.wave_address_stride =
                                (intermediate / target.memory().bytes_per_word)
                                    * throughput.tile_rows;
                            slotDomain.group_count = hiddenRunCount;
                            slotDomain.group_interval = hiddenRunInterval;
                            slotDomain.group_address_stride =
                                reductionStep * throughput.tile_rows;
                        } else if (directSingleMxm) {
                            // affine domain iterates dimension 1 before dimension 2.
                            // Put the dense reduction run in dimension 1 and
                            // the two serialized logical output slots in the
                            // outer dimension so the ICU never has to jump
                            // backwards in time.
                            slotDomain.wave_count = hiddenRunCount;
                            slotDomain.wave_interval = hiddenRunInterval;
                            slotDomain.wave_address_stride =
                                hiddenDistributed16
                                ? reductionStep * throughput.tile_rows : m;
                            if (includeSecondSlot) {
                                slotDomain.group_count = 2;
                                slotDomain.group_interval =
                                    down1Cycle - down0Cycle;
                            }
                        } else {
                            if (includeSecondSlot) {
                                slotDomain.wave_count = 2;
                                slotDomain.wave_interval =
                                    down1Cycle - down0Cycle;
                            }
                            slotDomain.group_count = hiddenRunCount;
                            slotDomain.group_interval = hiddenRunInterval;
                            slotDomain.group_address_stride =
                                hiddenDistributed16
                                ? reductionStep * throughput.tile_rows : m;
                        }
                        if (hiddenDistributed16) {
                            const int64_t hiddenBlocks =
                                intermediate / target.memory().bytes_per_word;
                            const int64_t blockRows =
                                throughput.mxm_block_rows;
                            const int64_t segmentTokenBase =
                                mTile * tile + rowOffset;
                            for (int64_t tokenLane = 0;
                                 tokenLane < blockRows; ++tokenLane) {
                                const int64_t firstOffset =
                                    (tokenLane
                                        - segmentTokenBase % blockRows
                                        + blockRows)
                                    % blockRows;
                                if (firstOffset >= segment.rows) continue;
                                const int64_t occurrenceCount = 1
                                    + (segment.rows - 1 - firstOffset)
                                        / blockRows;
                                const int64_t token =
                                    segmentTokenBase + firstOffset;
                                const int64_t tokenWithinBlock = token % tile;
                                const int64_t tokenWave = tokenWithinBlock
                                    / blockRows;
                                const int64_t address = hiddenBaseRow
                                    + ((token / tile) * hiddenBlocks
                                          + reduction)
                                        * throughput.tile_rows
                                    + tokenWave;
                                for (int64_t byte = 0; byte < 2; ++byte) {
                                    const int64_t slice = context.hidden_slices[
                                        2 * tokenLane + byte];
                                    FfnLoopDomain domain = slotDomain;
                                    emitFfnMemTransferDomain(rewriter,
                                        ffn.getLoc(),
                                        consumerCycle + firstOffset
                                            - context.eastMxmLatency(slice),
                                        hemisphere, slice, "read", address,
                                        segment.stream_base + byte,
                                        occurrenceCount, blockRows, 1,
                                        ffn.getHidden0Placement()
                                            .getAs<mlir::IntegerAttr>("bank")
                                            .getInt(),
                                        domain);
                                }
                            }
                            return hiddenValue;
                        }
                        const int64_t hiddenPair = reduction % 2;
                        for (int64_t byte = 0; byte < 2; ++byte) {
                            const int64_t slice = context.hidden_slices[
                                2 * hiddenPair + byte];
                            emitFfnMemTransferDomain(rewriter,
                                ffn.getLoc(),
                                consumerCycle
                                    - context.eastMxmLatency(slice),
                                hemisphere, slice, "read",
                                hiddenBaseRow + (reduction / 2) * m
                                    + mTile * tile + rowOffset,
                                segment.stream_base + byte,
                                segment.rows, 1, 1,
                                ffn.getHidden0Placement()
                                    .getAs<mlir::IntegerAttr>("bank")
                                    .getInt(),
                                slotDomain);
                        }
                        return hiddenValue;
                    };
                    // Multi-token domains spend their middle axis on token
                    // tiles. Keep the logical output slots separate, leaving
                    // the outer axis for K within a weight page. The fallback
                    // also keeps short reads in their actual queue order.
                    mlir::Value hidden0 = emitHidden(
                        down0Cycle, singleMxm && mTileCount == 1 && !serializedSlots);
                    mlir::Value hidden1 = singleMxm && (mTileCount > 1 || serializedSlots)
                        ? emitHidden(down1Cycle, false) : hidden0;
                    const int64_t unitBase =
                        hemisphere * throughput.mxms_per_hemisphere;
                    if (directSingleMxm
                        && reduction == directRunBegin && mTile == 0) {
                        const bool finalRun =
                            directRunBegin + directRunCount
                            == reductionBlockCount;
                        FfnMxmDomain domain;
                        domain.repeat_count = segment.rows;
                        domain.repeat_accumulator_address_stride = 0;
                        domain.wave_count = mTileCount;
                        domain.wave_interval = tile;
                        domain.wave_accumulator_address_stride = tile;
                        domain.group_count = directRunCount;
                        domain.group_interval = projectionSlotInterval;
                        if (directRunCount > 1)
                            domain.weight_buffer_mode = "toggle_dim2";
                        if (finalRun && directRunCount > 1) {
                            domain.terminal_dimension = 2;
                            domain.terminal_accumulator_destination =
                                "stream";
                            domain.terminal_accumulator_clear = true;
                            domain.terminal_accumulator_output_format =
                                "bf16";
                        }
                        const bool finalOnly =
                            finalRun && directRunCount == 1;
                        emitFfnMxmIssueDomain(rewriter, ffn.getLoc(),
                            down0Cycle, unitBase, "compute", 0, 0,
                            segment.stream_base, 0,
                            context.down_accumulator_base + mTile * tile,
                            1, finalOnly ? "stream" : "sram", true,
                            dataFormat, finalOnly ? "bf16" : "fp32",
                            domain);
                        emitFfnMxmIssueDomain(rewriter, ffn.getLoc(),
                            down1Cycle, unitBase, "compute",
                            (directRunCount & 1), 0,
                            segment.stream_base,
                            throughput.mxm_result_streams,
                            context.down_accumulator_base + mTile * tile + m,
                            1, finalOnly ? "stream" : "sram", true,
                            dataFormat, finalOnly ? "bf16" : "fp32",
                            domain);
                    } else if (!directSingleMxm && closedComputeLeader) {
                        const int64_t blockBase =
                            outputWave * reductionBlockCount;
                        const int64_t groupInterval =
                            reductionBlockCount > 1
                            ? timeline->blocks[blockBase + 1]
                                  .tiles.front().compute_cycle
                                - computeCycle
                            : 1;
                        FfnMxmDomain domain;
                        domain.repeat_count = segment.rows;
                        domain.repeat_accumulator_address_stride = 0;
                        domain.group_count = reductionBlockCount;
                        domain.group_interval = groupInterval;
                        if (reductionBlockCount > 1
                            && throughput.mxm_weight_buffers == 2)
                            domain.weight_buffer_mode = "toggle_dim2";
                        if (reductionBlockCount > 1) {
                            domain.terminal_dimension = 2;
                            domain.terminal_accumulator_destination = "stream";
                            domain.terminal_accumulator_clear = true;
                            domain.terminal_accumulator_output_format =
                                "bf16";
                        }
                        const bool finalOnly = reductionBlockCount == 1;
                        emitFfnMxmIssueDomain(rewriter, ffn.getLoc(), down0Cycle,
                            unitBase, "compute", weightBuffer, 0,
                            segment.stream_base, 0,
                            context.down_accumulator_base + mTile * tile,
                            1, finalOnly ? "stream" : "sram", true,
                            dataFormat, finalOnly ? "bf16" : "fp32",
                            domain);
                        emitFfnMxmIssueDomain(rewriter, ffn.getLoc(), down1Cycle,
                            unitBase + 1, "compute", weightBuffer, 0,
                            segment.stream_base,
                            throughput.mxm_result_streams,
                            context.down_accumulator_base + mTile * tile,
                            1, finalOnly ? "stream" : "sram", true,
                            dataFormat, finalOnly ? "bf16" : "fp32",
                            domain);
                    } else if (!directSingleMxm
                        && !closedComputeDomain) {
                        FfnMxmDomain domain;
                        domain.repeat_count = segment.rows;
                        domain.repeat_accumulator_address_stride = 0;
                        emitFfnMxmIssueDomain(rewriter, ffn.getLoc(), down0Cycle,
                            unitBase, "compute",
                            singleMxm ? 0 : weightBuffer, 0,
                            segment.stream_base, 0,
                            context.down_accumulator_base + mTile * tile
                                + rowOffset,
                            1, block.final_reduction ? "stream" : "sram",
                            true, dataFormat,
                            block.final_reduction ? "bf16" : "fp32",
                            domain);
                        emitFfnMxmIssueDomain(rewriter, ffn.getLoc(), down1Cycle,
                            unitBase + (singleMxm ? 0 : 1), "compute",
                            singleMxm ? 1 : weightBuffer, 0,
                            segment.stream_base,
                            throughput.mxm_result_streams,
                            context.down_accumulator_base + mTile * tile
                                + rowOffset + (singleMxm && !serializedSlots ? m : 0),
                            1, block.final_reduction ? "stream" : "sram",
                            true, dataFormat,
                            block.final_reduction ? "bf16" : "fp32",
                            domain);
                    }
                    (void)hidden0;
                    (void)hidden1;
                    rowOffset += segment.rows;
                }

                if (!block.final_reduction) continue;

                // A ragged token tile only produces its live rows. Writing a
                // full hardware tile would exceed the allocated wave stride
                // (m), corrupting adjacent retained graph values in decode.
                const int64_t liveRows = std::min(tile, m - mTile * tile);

                for (int64_t byte = 0;
                     byte < throughput.mxm_result_streams; ++byte) {
                    const int64_t streamBase = byte < 2
                        ? 0 : throughput.mxm_result_streams;
                    const int64_t slice = context.result_slices[byte];
                    const auto latency = target.transport_latency(
                        target::StreamEndpoint::MxmResult,
                        target::StreamEndpoint::Mem,
                        target::StreamDirection::West, slice);
                    if (!latency) return mlir::failure();
                    auto placement = schedule_placement(rewriter,
                        {slice}, resultBaseRow + outputWave * m + mTile * tile,
                        liveRows, 1, context.hemisphereName(hemisphere),
                        "fp16_pair_planar", resultBank);
                    mlir::NamedAttrList attributes(placement);
                    llvm::SmallVector<mlir::Attribute> allSlices;
                    for (int64_t resultSlice : context.result_slices)
                        allSlices.push_back(
                            rewriter.getI64IntegerAttr(resultSlice));
                    attributes.set("binding_slices",
                        rewriter.getArrayAttr(allSlices));
                    attributes.set("binding_instruction_count",
                        rewriter.getI64IntegerAttr(
                            ffn.getM() * timeline->wave_count));
                    attributes.set("binding_placement",
                        schedule_placement(rewriter,
                            context.result_slices, resultBaseRow,
                            ffn.getM() * timeline->wave_count, 1,
                            "both", "fp16_pair_planar", resultBank));
                    const int64_t writeCycle =
                        (byte < 2 ? down0ComputeCycle : down1ComputeCycle)
                        + target.mxm_first_result_latency() + *latency;
                    pendingResultWrites[{hemisphere, slice, resultBank}]
                        .push_back(PendingResultWrite {
                            swish.hidden,
                            attributes.getDictionary(rewriter.getContext()),
                            writeCycle, outputWave, mTile, hemisphere,
                            slice, streamBase + byte % 2,
                            resultBaseRow + outputWave * m + mTile * tile});
                }
            }
        }
    }
    // Plan the whole Down output before emitting MEM instructions.  A result
    // queue that is independent of Down weights/hidden reads and has one
    // equally spaced tile per output wave needs only one non-preemptible ICU
    // write domain.  Keep the original per-tile path for other layouts/timelines.
    const auto resultSliceIsIndependent = [&](int64_t slice) {
        const auto contains = [&](llvm::ArrayRef<int64_t> slices) {
            return std::find(slices.begin(), slices.end(), slice)
                != slices.end();
        };
        if (contains(context.hidden_slices)
            || contains(context.down_weight_slices))
            return false;
        if (auto storage = downPlacement.getAs<mlir::ArrayAttr>(
                "page_storage_slices")) {
            for (mlir::Attribute entry : storage)
                if (llvm::cast<mlir::IntegerAttr>(entry).getInt() == slice)
                    return false;
        }
        return true;
    };
    for (auto& [resource, writes] : pendingResultWrites) {
        std::sort(writes.begin(), writes.end(),
            [](const PendingResultWrite& lhs,
               const PendingResultWrite& rhs) {
                return lhs.cycle < rhs.cycle;
            });
        const PendingResultWrite& first = writes.front();
        const int64_t waveCount = timeline->wave_count;
        const int64_t cycleStride = writes.size() > 1
            ? writes[1].cycle - first.cycle : 1;
        const int64_t addressStride = writes.size() > 1
            ? writes[1].address - first.address : 0;
        // Every paged Down output wave is produced after a distinct weight
        // residency barrier.  One write domain cannot remain decoded across that
        // runtime-dependent pause, so keep each wave as its own hardware ICU
        // instruction.  Resident weights retain the larger closed domain.
        bool closedDomain = reductionsPerWeightPage <= 0
            && mTileCount == 1 && waveCount > 1
            && static_cast<int64_t>(writes.size()) == waveCount
            && cycleStride >= tile && addressStride == m
            && resultSliceIsIndependent(first.slice);
        for (int64_t wave = 0;
             wave < static_cast<int64_t>(writes.size()) && closedDomain;
             ++wave) {
            const auto& write = writes[wave];
            closedDomain = write.outputWave == wave && write.mTile == 0
                && write.source == first.source
                && write.hemisphere == first.hemisphere
                && write.slice == first.slice
                && write.stream == first.stream
                && write.cycle == first.cycle + wave * cycleStride
                && write.address == first.address + wave * addressStride;
        }
        const auto emitWrite = [&](const PendingResultWrite& write) {
            const int64_t liveRows = std::min(tile, m - write.mTile * tile);
            return rewriter.create<MemWriteOp>(ffn.getLoc(), write.source,
                write.cycle, liveRows, write.stream, 1, 0,
                rewriter.getStringAttr("west"), ffn.getResultAddress(),
                write.placement, liveRows * tile);
        };
        if (closedDomain) {
            FfnLoopDomain domain;
            domain.wave_interval = cycleStride;
            domain.wave_address_stride = addressStride;
            // A paged placement is already split by wave. For resident
            // weights, keep each write domain inside its selected tile.
            for (int64_t firstWave = 0; firstWave < waveCount; firstWave += wavesPerTile) {
                auto write = emitWrite(writes[firstWave]);
                domain.wave_count = std::min(wavesPerTile, waveCount - firstWave);
                setFfnLoopDomain(write.getOperation(), rewriter, domain);
            }
        } else {
            for (const auto& write : writes)
                emitWrite(write);
        }
    }
    mlir::OperationState timelineState(
        ffn.getLoc(), TimelineOp::getOperationName());
    timelineState.addAttributes({
        rewriter.getNamedAttr(
            "name", rewriter.getStringAttr("ffn.down.vector")),
        rewriter.getNamedAttr(
            "start", rewriter.getI64IntegerAttr(timeline->phase_start)),
        rewriter.getNamedAttr(
            "end", rewriter.getI64IntegerAttr(downEnd)),
    });
    rewriter.create(timelineState);
    auto resultType = llvm::cast<mlir::RankedTensorType>(
        ffn.getResult().getType());
    mlir::OperationState bindingState(
        ffn.getLoc(), BindingOp::getOperationName());
    bindingState.addTypes(resultType);
    bindingState.addAttributes({
        context.rewriter.getNamedAttr("index",
            context.rewriter.getI64IntegerAttr(0)),
        context.rewriter.getNamedAttr("access",
            context.rewriter.getStringAttr("output")),
        context.rewriter.getNamedAttr("role",
            context.rewriter.getStringAttr("result")),
        context.rewriter.getNamedAttr("name",
            context.rewriter.getStringAttr("ffn.result")),
        context.rewriter.getNamedAttr("bytes",
            context.rewriter.getI64IntegerAttr(
                resultType.getNumElements() * 2)),
        context.rewriter.getNamedAttr(
            "placement", ffn.getResultPlacement()),
    });
    auto output = llvm::cast<BindingOp>(
        context.rewriter.create(bindingState));
    return output.getValue();
}

} // namespace ftlpu::compiler::schedule::ffn_detail
