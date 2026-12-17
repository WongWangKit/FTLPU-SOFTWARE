#pragma once
#include "ftlpu/core/hardware_params.hpp"
#include <algorithm>
#include <cstdint>

namespace ftlpu::compiler::native {

// The controller waits for all pending stages before launching another
// row. A shared LUT at the tail can accept the next row before it drains.
// Mirrored chains issue their first input on successive edges.
struct ResidentVectorTiming {
    int64_t input, latency, ii, frame;
};
inline constexpr ResidentVectorTiming resident_vector_timing(
    int64_t input, int64_t tiles, int64_t rows, int64_t length, bool wide,
    int64_t multiplies, int64_t special, bool tail_lut, int64_t mirror_skew = 0) {
    constexpr int64_t basic = hw::config::kVxmBasicCycles;
    constexpr int64_t multiply = hw::config::kVxmMultiplyCycles;
    constexpr int64_t lut = hw::config::kVxmSpecialCycles;
    const int64_t latency = (1 + basic) * length + wide
        + (multiply - basic) * multiplies + (lut - basic) * special;
    // execute_ready follows the last pending tail. A second chain with
    // staggered input holds that ready signal for its skew as well.
    const int64_t ii=(tail_lut?std::max<int64_t>(lut + 1, latency - (lut - basic) + 2):latency+1)+mirror_skew;
    return {input,latency,ii,input+(rows-1)*ii+latency+tiles+3};
}
} // namespace ftlpu::compiler::native
