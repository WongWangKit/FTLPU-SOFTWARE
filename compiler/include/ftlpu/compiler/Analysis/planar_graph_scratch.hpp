#pragma once

#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include <algorithm>
#include <stdexcept>

namespace ftlpu::compiler {

// A bounded default placement for standalone native outputs. This is only a
// preference: it does not reserve a region of the graph's SRAM. Compact graph
// transport buffers are requested separately from the physical allocator using
// each copy's live operands, retained values and prefetched-page queue leases.
// Keep the established standalone location when it fits the target.
inline int64_t planar_graph_scratch_slice(const target::LPUTargetModel& target)
{
    const auto slices = target.memory().slices_per_hemisphere;
    if (slices < 16)
        throw std::runtime_error("planar graph scratch requires at least 16 MEM slices");
    return std::min<int64_t>(48, slices - 4);
}

} // namespace ftlpu::compiler
