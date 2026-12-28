#pragma once

#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/compiler/Native/native_matmul.hpp"
#include <algorithm>
#include <cstdint>

namespace ftlpu::compiler::target {

// One M tile on the local-dequant WS path. A K sweep starts on buffer
// zero, so an odd number of K tiles needs a longer last interval.
struct ProjectionWsTiming {
    bool columnLoad, pingPong;
    int64_t rowsPerLoad, loadIssues, loadLead, period, groupPeriod;

    static ProjectionWsTiming get(const LPUTargetModel &model, int64_t rows,
                                  int64_t kTiles, int64_t stripes, int64_t weightLatency) {
        const auto &h = model.throughput();
        const bool column = h.mxm_prefill_weight_streams < h.mxm_int8_load_streams_per_cycle;
        const int64_t loadRows = h.mxm_rows / stripes;
        const int64_t issues = column ? h.mxm_rows : loadRows;
        const int64_t lead = std::max(issues, h.mxm_local_load_to_compute_latency);
        const bool overlap = rows > 1 && model.supports_mxm_weight_activation_overlap()
            && h.mxm_weight_buffers == 2;
        const int64_t lifetime = lead + rows;
        const int64_t interval = overlap
            ? std::max({issues, rows, h.mxm0_accumulator_latency, int64_t{4}, (lifetime + 1) / 2})
            : std::max<int64_t>(64, weightLatency + lifetime);
        const int64_t last = overlap && kTiles % 2 ? std::max(interval, lifetime) : interval;
        return {column, overlap, loadRows, issues, lead, interval, (kTiles - 1) * interval + last};
    }

    // The compact WS issue path publishes an exclusive, drained end.
    int64_t drainedEnd(int64_t firstLoad, int64_t groups) const {
        return firstLoad + loadLead + groups * groupPeriod + 64;
    }
};

// Native WS starts with a scale parameter, then a shift-load of a complete
// physical tile. The backend and return SR route are part of every group
// that writes its result to MEM, not just the tail of the page.
struct NativeProjectionTiming {
    // Linked pages reserve the last issue through the graph's normal
    // issue guard. The allocator first tries the upper scratch range
    // when the input pair occupies the prototype's activation planes.
    static constexpr int64_t graphResultBase = 32;
    static constexpr int64_t graphIssueGuard = 32;
    static constexpr int64_t fabric = hw::kMemGroups + hw::kC2cToSxmStreamRegisterColumns;
    static constexpr int64_t launch = fabric + 1;
    static constexpr int64_t loadOffset = 1;

    static bool fits(const LPUTargetModel &model) {
        const auto &h = model.throughput();
        return h.mxm_rows == hw::kTileRows * hw::kLanesPerTile &&
               h.tile_rows == hw::kTileRows && h.lanes_per_tile == hw::kLanesPerTile;
    }

    // A rectangular WS panel loads one physical K x N tile. Its Compute
    // and Backend commands then advance through one contiguous ACC span.
    // Keep two independent spans available and four even row bands for
    // the native FP32 drain. Single-tile callers retain their own policy.
    static bool supportsLongSweep(const LPUTargetModel &model, int64_t rows) {
        const auto &h = model.throughput();
        const auto width = h.mxm_rows;
        return fits(model) && width == h.mxm_columns && width == model.memory().bytes_per_word &&
               rows > width && rows <= 2 * width && rows % 8 == 0 &&
               2 * rows <= h.mxm_accumulator_blocks * width &&
               h.mxms_per_hemisphere == 2 && h.mxm_weight_buffers == 2 &&
               model.supports_mxm_weight_activation_overlap() &&
               model.supports_mxm_local_dequant();
    }

    static int64_t hop(int64_t slice) {
        return fabric - slice / static_cast<int64_t>(hw::kMemSlicesPerGroup);
    }
    static int64_t computeOffset(int64_t tile) {
        return loadOffset + tile + rtl::Config::dequant_stages + 1;
    }
    static int64_t resultOffset() {
        return compiler::matmul::backend_offset() + rtl::Config::backend_latency;
    }
    static int64_t writeOffset(int64_t slice) { return hop(slice) + 1; }

    // A second weight buffer may overlap the preceding compute, but must
    // not overwrite that same buffer until all its rows have been consumed.
    static int64_t prefetchPeriod(int64_t tile, int64_t rows, int64_t period,
                                  int64_t lead, bool fp8Independent) {
        const int64_t accPeriod = rows + rtl::Config::read_to_write;
        if (!fp8Independent) return std::max({period, accPeriod, lead});
        const int64_t bankPeriod = (lead + rows + 1) / 2;
        return std::max({period, accPeriod, bankPeriod, tile});
    }

    // An ordinary FP8 projection writes one BF16 pair per hemisphere.
    // Keep the physical route as an argument: placement may move this pair
    // later, in which case the emitter uses the actual MEM slices.
    struct Page {
        int64_t end;              // exclusive, including the issue guard
        int64_t lastParameter;    // origin of the final K block
    };
    static Page fp8Page(const LPUTargetModel &model, const ProjectionWsTiming &ws,
                        int64_t kTiles, int64_t groups, int64_t resultSlice) {
        const int64_t tile = model.throughput().mxm_rows;
        const int64_t lead = computeOffset(tile);
        const int64_t tail = lead + resultOffset() + writeOffset(resultSlice) + tile;
        const auto step = [&](bool independent) {
            return ws.pingPong ? prefetchPeriod(tile, tile, ws.period, lead, independent)
                               : launch + lead + resultOffset() + tile;
        };
        // All but the last output group may have a different local MXM
        // available. The final K in each group always waits for writeback.
        const int64_t prior = launch + (kTiles - 1) * step(model.throughput().mxms_per_hemisphere == 1) + tail;
        const int64_t last = (groups - 1) * prior + launch + (kTiles - 1) * step(true);
        return {last + tail + graphIssueGuard - 1, last};
    }
};

} // namespace ftlpu::compiler::target
