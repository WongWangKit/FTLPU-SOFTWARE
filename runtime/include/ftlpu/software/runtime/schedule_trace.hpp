#pragma once

#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/software/runtime/weight_prefetch_plan.hpp"

#include <filesystem>
#include <span>

namespace ftlpu::software::runtime {

// Serializes ICU queue timelines as pipeline-viewer CSV. Macro timing and
// address patterns stay compact until the viewer expands the visible window.
// Compiler-authored MEM_WRITE_SYNC occupies its reserved
// MEM ICU window; an ordinary SYNC is a one-cycle fetch marker because its
// actual drain time depends on runtime FU completion.
void write_schedule_trace_csv(
    const BinaryProgram& program, const std::filesystem::path& path);
void write_schedule_trace_csv(const BinaryProgram& program,
    const std::filesystem::path& path,
    std::span<const WeightPrefetchPlan> physical_prefetches);

} // namespace ftlpu::software::runtime
