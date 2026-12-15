#pragma once

#include "ftlpu/compiler/Target/lpu_target_model.hpp"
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

    // The serial emitter includes the complete result and SR drain in its
    // native timeline. An iMEM cut is legal at this exclusive end.
    int64_t drainedEnd(int64_t firstLoad, int64_t groups) const {
        return firstLoad + loadLead + groups * groupPeriod + 64;
    }
};

} // namespace ftlpu::compiler::target
