#pragma once

#include <array>

#include "ftlpu/software/runtime/c2c_weight_pager.hpp"
#include "ftlpu/software/runtime/c2c_packet_routes.hpp"
#include "ftlpu/software/runtime/weight_prefetch_plan.hpp"

namespace ftlpu::software::runtime {

// Only standalone, simultaneously live, single-plane pages. Grouping is
// local to one launch, never across a linked barrier or a reuse boundary.
inline bool can_pair_weight_preloads(const WeightPrefetchPlan& a, const C2cWeightPage& x,
                                     const WeightPrefetchPlan& b, const C2cWeightPage& y,
                                     std::size_t lanes) {
    const auto packets = x.segments.size() + y.segments.size();
    if (!AxiProfile::distributed || encodableC2cRoutes(lanes) < packets ||
        hw::kIcuC2cImemDepth < packets * C2cDmaIcuPacket::kWordCount + 1 ||
        !a.pre_execution || !b.pre_execution || a.runtime_prefetch || b.runtime_prefetch ||
        a.bank != b.bank || a.residency_page_index != b.residency_page_index ||
        a.page_index != b.page_index || a.ready_cycle != b.ready_cycle ||
        a.release_cycle != b.release_cycle || weight_prefetch_plans_overlap(a, b) ||
        x.layer != y.layer || x.bank != y.bank || x.fabric_stream_base || y.fabric_stream_base ||
        x.fabric_streams != y.fabric_streams ||
        (!x.fabric_streams.empty() && x.fabric_streams.size() < packets) ||
        x.segments.empty() || y.segments.empty())
        return false;
    std::array<bool, hw::kMemSliceColumns> used{};
    for (const auto* page : {&x, &y}) {
        for (const auto& s : page->segments) {
            if (s.hemisphere != x.segments.front().hemisphere || s.bank != x.bank ||
                s.row_index.row_limit || !s.vector_count || s.slice >= used.size() || used[s.slice])
                return false;
            used[s.slice] = true;
        }
    }
    return true;
}

} // namespace ftlpu::software::runtime
