#pragma once

#include "ftlpu/core/hardware_params.hpp"
#include "ftlpu/sxm/config.hpp"
#include <cstdint>

namespace ftlpu::software::sxm_timing {

// Durations include the last output beat of the last superlane. Transport
// between MEM and SXM is accounted for separately by the target topology.
inline constexpr auto skew = (sxm_config::superlanes - 1) * sxm_config::instruction_superlane_skew;
inline constexpr auto transpose_cycles = sxm_config::transpose_latency + sxm_config::lanes + skew;
inline constexpr auto rotate_cycles = sxm_config::rotate_latency + 1 + skew;

namespace wide_tile = ::ftlpu::sxm_fifo;

} // namespace ftlpu::software::sxm_timing
