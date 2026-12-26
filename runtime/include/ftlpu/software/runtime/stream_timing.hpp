#pragma once

#include "ftlpu/core/hardware_params.hpp"

namespace ftlpu::software::stream_timing {
// Defaults for the linear-SR executable ABI. Native MXM programs schedule
// the backend separately; this legacy compute-to-result field is not a
// native backend launch time.
inline constexpr auto &topology = hw::config::kStreamTopology;
constexpr std::size_t hops(std::size_t from, std::size_t to) {
    return from > to ? from - to : to - from;
}
constexpr std::size_t issue_latency(std::size_t from, std::size_t to) {
    return 1 + hops(from, to);
}
constexpr auto issue_distance(std::size_t a, std::size_t b) { return issue_latency(a,b); }
constexpr auto kMemToSxmLatency = hops(topology.mem_boundary_columns.front(),
                                       topology.sxm.forward_input.column);
constexpr auto kMemToMxmLatency = 1 + hops(topology.mem_boundary_columns.front(),
                                           topology.mxm.activation_input.column);
constexpr auto kVxmWeightToIwLatency = 1 + hops(topology.vxm.output.column,
                                                topology.mxm.weight_input.column);
constexpr auto kAccumulatorReadToVxmLatency = 1 + hops(topology.mxm.result_output.column,
                                                       topology.vxm.input.column);
constexpr auto kAccumulatorToVxmLatency = kAccumulatorReadToVxmLatency + hw::kTileRows - 1;
} // namespace ftlpu::software::stream_timing
