#pragma once

#include "ftlpu/core/hardware_params.hpp"
#include "ftlpu/sxm/fifo_timing.hpp"
#include <cstdint>

#if __has_include("ftlpu/sxm/config.hpp")
#include "ftlpu/sxm/config.hpp"
#include "ftlpu/sxm/wide_transpose.hpp"
#else
#include "ftlpu/sxm/fifo_timing.hpp"
#endif

namespace ftlpu::software::sxm_timing {

#if __has_include("ftlpu/sxm/config.hpp")
// Durations include the last output beat of the last superlane. Transport
// between MEM and SXM is accounted for separately by the target topology.
inline constexpr auto skew = (sxm_config::superlanes - 1) * sxm_config::instruction_superlane_skew;
inline constexpr auto transpose_cycles = sxm_config::transpose_latency + sxm_config::lanes + skew;
inline constexpr auto rotate_cycles = sxm_config::rotate_latency + 1 + skew;

// Existing wide_matrix Schedule IR describes CModel's WideStreaming reference
// engine. Scheduling a native full tile requires separate local transposes,
// diagonal MEM transfers and rotations, with no single hardware offset.
namespace wide_tile {
inline constexpr std::int64_t width = SxmWideTranspose::N;
inline constexpr std::int64_t output_offset = SxmWideTranspose::output_offset;
inline constexpr std::int64_t execution_cycles = SxmWideTranspose::execution_cycles;

// A compiler target overlay can have different geometry from the build.
constexpr std::int64_t first_output_cycle(std::int64_t bytes, std::int64_t rows) {
    return bytes + rows - 1;
}
static_assert(first_output_cycle(width, hw::kTileRows) == output_offset);
} // namespace wide_tile
#else
namespace wide_tile = ::ftlpu::sxm_fifo;
#endif

} // namespace ftlpu::software::sxm_timing
