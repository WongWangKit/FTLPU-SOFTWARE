#pragma once

#include "ftlpu/core/hardware_params.hpp"

namespace ftlpu::software::stream_timing {

// The issuing consumer sees a value one cycle after it reaches its SR column.
constexpr std::size_t issue_distance(std::size_t source, std::size_t destination) {
    return (source > destination ? source - destination : destination - source) + 1;
}

inline constexpr auto& topology = hw::config::kStreamTopology;
inline constexpr auto kMemToSxmLatency = topology.sxm.forward_input.column;
inline constexpr auto kMemToMxmLatency = topology.mxm.activation_input.column + 1;
inline constexpr auto kVxmWeightToIwLatency =
    issue_distance(topology.vxm.output.column, topology.mxm.weight_input.column);
inline constexpr auto kAccumulatorReadToVxmLatency =
    issue_distance(topology.mxm.result_output.column, topology.vxm.input.column);
// This field describes the legacy WS schedule in the executable header.
// Native Backend and Compute launch edges are carried by the NMX2 program.
inline constexpr auto kAccumulatorToVxmLatency =
    hw::kTileRows - 1 + kAccumulatorReadToVxmLatency;

} // namespace ftlpu::software::stream_timing
