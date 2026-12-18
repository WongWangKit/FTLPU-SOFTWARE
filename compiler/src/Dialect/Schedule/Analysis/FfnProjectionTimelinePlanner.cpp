#include "ftlpu/compiler/Dialect/Schedule/Analysis/ffn_projection_timeline.hpp"

#include <algorithm>

namespace ftlpu::compiler::schedule {

mlir::FailureOr<FfnProjectionTimeline> planFfnProjectionTimeline(
    FfnScheduleShape shape, llvm::ArrayRef<int64_t> weightSlices,
    const target::LPUTargetModel& target, bool localWeightDequant,
    bool replicateOutputBlocksAcrossHemispheres,
    FfnProjectionOrder projectionOrder)
{
    const auto& memory = target.memory();
    const auto& throughput = target.throughput();
    const int64_t tile = throughput.mxm_rows;
    const auto activationStream = localWeightDequant
        ? selectFfnActivationStream(target) : mlir::FailureOr<int64_t>(0);
    if (mlir::failed(activationStream)) return mlir::failure();
    if (!target.supports_w8a16_ffn_shape(
            shape.m, shape.k, shape.hidden, shape.n)
        || weightSlices.empty() || tile <= 0
        || throughput.lanes_per_tile <= 0)
        return mlir::failure();

    const auto legacyWeightLatency = [&](int64_t slice) {
        return slice / target.streams().mem_slices_per_register_group + 2;
    };
    const auto weightLatency = [&](int64_t slice) {
        if (!localWeightDequant) return legacyWeightLatency(slice);
        return target.transport_latency(target::StreamEndpoint::Mem,
                   target::StreamEndpoint::MxmWeight,
                   target::StreamDirection::East, slice)
            .value_or(legacyWeightLatency(slice));
    };
    int64_t maxWeightLatency = 0;
    for (int64_t slice : weightSlices)
        maxWeightLatency = std::max(maxWeightLatency, weightLatency(slice));

    FfnProjectionTimeline result;
    result.weight_load_cycles = tile / throughput.lanes_per_tile;
    result.pipelined_block_interval = target.mxm_block_issue_interval();
    result.m_tile_count = (shape.m + tile - 1) / tile;
    result.projection_slot_interval =
        result.m_tile_count * result.pipelined_block_interval;
    const bool singleMxm = throughput.mxms_per_hemisphere == 1;
    const bool serializedProjections = singleMxm
        && projectionOrder != FfnProjectionOrder::Interleaved;
    const bool supportsDensePairHandoff = serializedProjections
        && localWeightDequant
        && throughput.mxm_weight_buffers >= 2
        && throughput.mxm_weight_activation_overlap_enabled != 0;
    result.projection_order = serializedProjections
        ? projectionOrder : FfnProjectionOrder::Interleaved;
    result.initial_compute_cycle = maxWeightLatency + 1 + tile;
    result.pair_count = shape.hidden
        / ((replicateOutputBlocksAcrossHemispheres
                ? 1 : memory.hemispheres)
            * tile);
    // Gate and Up share the same physical MXM in a one-MXM hemisphere, so
    // their load/compute issue windows are two serial slots regardless of
    // whether output blocks are replicated across hemispheres.
    const int64_t projectionIssueSlots = singleMxm ? 2 : 1;
    result.weight_block_interval =
        result.projection_slot_interval * projectionIssueSlots;
    result.projection_block_interval = serializedProjections
        ? result.projection_slot_interval
        : result.weight_block_interval;
    result.second_projection_offset = 0;
    const int64_t reductionBlocks = shape.k / tile;
    const int64_t totalBlocks = result.pair_count * reductionBlocks;
    // Keep one affine load phase across every output pair. A pair-boundary
    // compute gap can make its first two buffers safe earlier, but using
    // that temporary slack changes the reduction-domain interval at every
    // pair, not just at program startup. The direct affine emitter needs the
    // steady-state phase for the whole resident domain.
    const int64_t dualMxmLoadDelay = localWeightDequant && !singleMxm
            && throughput.mxm_prefill_weight_streams != 1
        ? std::max<int64_t>(0, tile + target.mxm_first_result_latency()
              - (throughput.mxm_weight_buffers - 1)
                  * result.projection_slot_interval)
        : 0;

    for (int64_t pair = 0; pair < result.pair_count; ++pair) {
        for (int64_t reduction = 0; reduction < reductionBlocks;
             ++reduction) {
            FfnProjectionBlockSchedule block;
            block.index = static_cast<int64_t>(result.blocks.size());
            block.pair = pair;
            block.reduction_block = reduction;
            block.weight_compute_cycle = result.initial_compute_cycle
                + block.index * result.projection_block_interval
                + (supportsDensePairHandoff ? 0 : pair * tile);
            block.dequant_start =
                block.weight_compute_cycle - tile + dualMxmLoadDelay;
            block.weight_buffer = block.index
                % throughput.mxm_weight_buffers;
            // Ascending IWColumn follows the previous wave's column skew:
            // each column is overwritten only after its final old use. The
            // short supercell burst instead needs whole-buffer drain.
            if (localWeightDequant && throughput.mxm_prefill_weight_streams != 1
                && ((singleMxm && !result.blocks.empty())
                    || (!singleMxm
                        && block.index
                            >= throughput.mxm_weight_buffers))) {
                // A one-MXM hemisphere permanently assigns Gate and Up to
                // buffers 0 and 1, respectively. Therefore both buffers are
                // reused by the immediately following reduction block even
                // though the logical block weight_buffer field ping-pongs.
                // Move the short local load later instead of delaying the
                // next compute slot.
                const int64_t previousIndex = singleMxm
                    ? block.index
                        - (serializedProjections
                              ? throughput.mxm_weight_buffers : 1)
                    : block.index - throughput.mxm_weight_buffers;
                if (previousIndex >= 0) {
                    const auto& previous = result.blocks[
                        static_cast<std::size_t>(previousIndex)];
                    const int64_t previousLastCompute =
                        previous.tiles.back().compute_cycle;
                    int64_t bufferRelease = previousLastCompute
                        + target.mxm_result_window_cycles(tile);
                    if (singleMxm && !serializedProjections) {
                        // Up uses buffer 1 one projection slot after Gate.
                        // Its replacement load starts one tile after this
                        // block's dequant_start, so retain the slot offset
                        // and final MXM pipeline latency before reusing it.
                        bufferRelease = previousLastCompute
                            + result.projection_slot_interval
                            + target.mxm_first_result_latency();
                    }
                    block.dequant_start = std::max(
                        block.dequant_start, bufferRelease);
                }
            }
            block.final_reduction = reduction + 1 == reductionBlocks;
            const bool hasNextWeight = block.index + 1 < totalBlocks;

            for (int64_t mTile = 0; mTile < result.m_tile_count; ++mTile) {
                FfnProjectionTileSchedule tileSchedule;
                tileSchedule.m_tile = mTile;
                tileSchedule.compute_cycle = block.weight_compute_cycle
                    + mTile * result.pipelined_block_interval;
                tileSchedule.prefetch_next_weight = hasNextWeight
                    && !block.final_reduction
                    && mTile + 1 == result.m_tile_count;
                tileSchedule.hemisphere_segments.resize(
                    static_cast<std::size_t>(memory.hemispheres));

                for (int64_t hemisphere = 0;
                     hemisphere < memory.hemispheres; ++hemisphere) {
                    auto& segments = tileSchedule.hemisphere_segments[
                        static_cast<std::size_t>(hemisphere)];
                    if (localWeightDequant) {
                        segments.push_back(
                            {tile, *activationStream});
                        continue;
                    }
                    const int64_t nextWeightDistance =
                        tileSchedule.prefetch_next_weight
                        ? result.projection_block_interval
                            - mTile * result.pipelined_block_interval
                        : 2 * tile;
                    const int64_t switchRow = nextWeightDistance - tile
                        + throughput.vxm_weight_to_iw_latency
                        + hemisphere * throughput.mxms_per_hemisphere
                            * result.weight_load_cycles;
                    if (!tileSchedule.prefetch_next_weight
                        || switchRow >= tile) {
                        segments.push_back({tile, 0});
                        continue;
                    }
                    if (switchRow > 0)
                        segments.push_back({switchRow, 0});
                    const int64_t switchedRows =
                        std::min(result.weight_load_cycles, tile - switchRow);
                    segments.push_back(
                        {switchedRows,
                            throughput.mxm_load_streams_per_cycle});
                    if (switchRow + switchedRows < tile)
                        segments.push_back(
                            {tile - switchRow - switchedRows, 0});
                }
                block.tiles.push_back(std::move(tileSchedule));
            }
            result.blocks.push_back(std::move(block));
        }
    }

    if (result.blocks.empty()) return mlir::failure();
    result.accumulator_queue_release = std::max(
        throughput.mxm0_accumulator_latency + tile,
        throughput.mxm1_accumulator_latency + tile);
    const int64_t lastFirstProjectionCycle =
        result.blocks.back().tiles.back().compute_cycle;
    if (serializedProjections) {
        // The accumulator drains row-by-row, but an INT8 load for the second
        // projection must also wait for the last Gate rows to retire from
        // the reused weight buffer. Preserve that pipeline latency at the
        // Gate/Up boundary as well as at ordinary reduction boundaries.
        result.second_projection_offset =
            lastFirstProjectionCycle - result.initial_compute_cycle
            + result.projection_slot_interval
            + (localWeightDequant ? target.mxm_first_result_latency() : 0)
            // Single-stream ingress occupies the whole tile. Finish the
            // preceding MEM-to-MXM wave before the next projection's page
            // rendezvous, so SYNC never cuts across that live ingress wave.
            // This is fixed on-chip transport drain, not a DDR prediction.
            + (localWeightDequant && throughput.mxm_prefill_weight_streams == 1
                ? target.streams().system_register_columns : 0);
        result.final_projection_cycle = lastFirstProjectionCycle
            + result.second_projection_offset;
    } else {
        result.final_projection_cycle = lastFirstProjectionCycle
            + (projectionIssueSlots - 1)
                * result.projection_slot_interval;
    }
    return result;
}

} // namespace ftlpu::compiler::schedule
