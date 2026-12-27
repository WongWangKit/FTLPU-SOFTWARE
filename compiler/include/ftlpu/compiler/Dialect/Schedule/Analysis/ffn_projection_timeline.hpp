#pragma once

#include "ftlpu/compiler/Dialect/Schedule/Analysis/ffn_schedule_builders.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/software/runtime/c2c_packet_routes.hpp"

#include "llvm/ADT/ArrayRef.h"
#include "mlir/Support/LogicalResult.h"

#include <cstdint>
#include <vector>

namespace ftlpu::compiler::schedule {

enum class FfnProjectionOrder {
    Interleaved,
    GateThenUp,
    UpThenGate,
};

struct FfnStreamSegment {
    int64_t rows;
    int64_t stream_base;
};

struct FfnProjectionTileSchedule {
    int64_t m_tile;
    int64_t compute_cycle;
    bool prefetch_next_weight;
    std::vector<std::vector<FfnStreamSegment>> hemisphere_segments;
};

struct FfnProjectionBlockSchedule {
    int64_t index;
    int64_t pair;
    int64_t reduction_block;
    int64_t weight_compute_cycle;
    int64_t dequant_start;
    int64_t weight_buffer;
    bool final_reduction;
    std::vector<FfnProjectionTileSchedule> tiles;
};

struct FfnProjectionTimeline {
    int64_t weight_load_cycles;
    int64_t pipelined_block_interval;
    // Cycles from the first row of one logical projection to the first row
    // of the next projection sharing the same physical MXM. Result draining
    // is pipelined behind activation issue and does not extend this slot.
    int64_t projection_slot_interval;
    int64_t projection_block_interval;
    int64_t weight_block_interval;
    int64_t second_projection_offset;
    int64_t initial_compute_cycle;
    int64_t final_projection_cycle;
    int64_t accumulator_queue_release;
    int64_t pair_count;
    int64_t m_tile_count;
    FfnProjectionOrder projection_order;
    std::vector<FfnProjectionBlockSchedule> blocks;
};

struct FfnDownTileSchedule {
    int64_t m_tile;
    int64_t compute_cycle;
    bool prefetch_next_weight;
    std::vector<FfnStreamSegment> segments;
};

struct FfnDownBlockSchedule {
    int64_t index;
    int64_t output_wave;
    int64_t reduction_block;
    int64_t active_hemispheres;
    int64_t weight_compute_cycle;
    int64_t dequant_start;
    int64_t weight_buffer;
    bool final_reduction;
    std::vector<FfnDownTileSchedule> tiles;
};

struct FfnDownProjectionTimeline {
    int64_t phase_start;
    int64_t reduction_interval;
    int64_t pair_transition_interval;
    int64_t reduction_block_count;
    int64_t columns_per_wave;
    int64_t wave_count;
    int64_t output_stream_base;
    int64_t first_accumulator_stream;
    int64_t second_accumulator_stream;
    int64_t vxm_queues_per_hemisphere;
    bool serialized_slots{false};
    std::vector<int64_t> second_slot_offsets;
    std::vector<FfnDownBlockSchedule> blocks;
};

// Local-dequant FFN overlaps activation ingress with result draining and
// SwiGLU. Passive VXM forwarding crosses hemispheres, so an output W stream
// can occupy the peer's E fabric as well as its original output path.
inline mlir::FailureOr<int64_t> selectFfnActivationStream(
    const target::LPUTargetModel& target)
{
    const auto& t = target.throughput();
    const int64_t streams = target.streams().streams_per_direction;
    if (streams <= 0 || t.mxm_int8_load_streams_per_cycle <= 0)
        return mlir::failure();
    std::vector<bool> occupied(static_cast<std::size_t>(streams), false);
    const auto reserve = [&](int64_t first, int64_t count) {
        for (int64_t stream = first; stream < first + count; ++stream)
            if (stream >= 0 && stream < streams)
                occupied[static_cast<std::size_t>(stream)] = true;
    };
    // Both directions must be considered: passive forwarding carries an MXM
    // result into the peer hemisphere. These are the live BF16 byte pairs,
    // including Down's two output slots, SwiGLU and hidden-mirror traffic.
    reserve(0, 10);
    reserve(12, 10);
    const int64_t packedLoads = (t.mxm_load_streams_per_cycle
        + t.mxm_int8_load_streams_per_cycle - 1) / t.mxm_int8_load_streams_per_cycle;
    const int64_t partitions = t.mxms_per_hemisphere > packedLoads
        ? t.mxms_per_hemisphere : packedLoads;
    if (partitions <= 0) return mlir::failure();
    const int64_t width = streams / partitions;
    for (int64_t mxm = 0; mxm < t.mxms_per_hemisphere; ++mxm)
        reserve(mxm * width + width - t.mxm_int8_load_streams_per_cycle,
            t.mxm_int8_load_streams_per_cycle);
    for (int64_t stream = 0; stream < streams; ++stream)
        if (software::runtime::c2cDefaultStream(stream, streams, target.streams().c2c_streams_per_direction))
            reserve(stream, 1);
    for (int64_t first = 0; first + 1 < streams; first += 2)
        if (!occupied[static_cast<std::size_t>(first)]
            && !occupied[static_cast<std::size_t>(first + 1)])
            return first;
    return mlir::failure();
}

// A column load uses one independently selectable stream. The legacy weight
// partition starts at E8, which collides with a result W8 after it crosses to
// the peer fabric. Allocate column streams from the remaining live roles;
// full-width loads retain their existing partition and timing strategy.
inline mlir::FailureOr<int64_t> selectFfnWeightStream(
    const target::LPUTargetModel& target, int64_t localMxm)
{
    const auto& t = target.throughput();
    const int64_t streams = target.streams().streams_per_direction;
    if (localMxm < 0 || localMxm >= t.mxms_per_hemisphere)
        return mlir::failure();
    if (t.mxm_prefill_weight_streams != 1) {
        const int64_t packedLoads = (t.mxm_load_streams_per_cycle
            + t.mxm_int8_load_streams_per_cycle - 1) / t.mxm_int8_load_streams_per_cycle;
        const int64_t partitions = t.mxms_per_hemisphere > packedLoads
            ? t.mxms_per_hemisphere : packedLoads;
        if (partitions <= 0) return mlir::failure();
        const int64_t width = streams / partitions;
        return localMxm * width + width - t.mxm_int8_load_streams_per_cycle;
    }
    const auto activation = selectFfnActivationStream(target);
    if (mlir::failed(activation)) return mlir::failure();
    int64_t slot = 0;
    for (int64_t stream = 0; stream < streams; ++stream) {
        if (software::runtime::c2cDefaultStream(stream, streams, target.streams().c2c_streams_per_direction))
            continue;
        if (stream < 10 || (stream >= 12 && stream < 22)
            || (stream >= *activation && stream < *activation + 2))
            continue;
        if (slot++ == localMxm) return stream;
    }
    return mlir::failure();
}

mlir::FailureOr<FfnProjectionTimeline> planFfnProjectionTimeline(
    FfnScheduleShape shape, llvm::ArrayRef<int64_t> weightSlices,
    const target::LPUTargetModel& target,
    bool localWeightDequant = false,
    bool replicateOutputBlocksAcrossHemispheres = false,
    FfnProjectionOrder projectionOrder =
        FfnProjectionOrder::Interleaved);

mlir::FailureOr<FfnDownProjectionTimeline> planFfnDownProjectionTimeline(
    FfnScheduleShape shape, const FfnProjectionTimeline& projection,
    int64_t lastSwishCycle, llvm::ArrayRef<int64_t> weightSlices,
    llvm::ArrayRef<int64_t> hiddenSlices,
    llvm::ArrayRef<int64_t> resultSlices,
    const target::LPUTargetModel& target,
    int64_t reductionsPerWeightPage = 0, int64_t commonDrainCycles = 0);

} // namespace ftlpu::compiler::schedule
