#pragma once
#include "ftlpu/software/runtime/native_projection.hpp"
#include "ftlpu/compiler/Native/matmul_plan.hpp"
#include "ftlpu/compiler/Native/resident_matmul_ports.hpp"
#include "ftlpu/software/runtime/operator_map.hpp"

namespace ftlpu::compiler::native {
using software::runtime::BinaryProgram;
using software::runtime::OperatorContext;
using software::runtime::OperatorMap;

// One resident West MXM page. Inputs and outputs occupy consecutive byte
// planes, starting at the indicated slice, in a single bank per tensor.
struct ProjectionPlacement {
    std::uint32_t slice, bank, row;
};

struct NativeProjection {
    std::int64_t m, k, n;
    ProjectionPlacement activation{};
    ProjectionPlacement weight{0, 0, 0};
    ProjectionPlacement result{};
    bool bf16_output{false};
    bool rhs_transposed{false};
    bool int8_weight{false};
    bool ping_pong{false};
    float rhs_scale{1.0f};
    ProjectionPlacement scale{};
    ResidentMxmPorts streams{};
    // Zero preserves the ordinary panel-at-a-time traversal. A selected
    // Triton tile keeps separate FP32 partials for its live column panels.
    std::uint32_t n_panels = 0;
    std::uint32_t k_panels = 0;
    // Number of adjacent West slices reserved for a paged INT8 plane.
    std::uint32_t page_slices = 1;
    // Same bank, a separate group of MEM queues. One entry per odd page.
    std::optional<std::uint32_t> alternate_slice{};
    std::uint32_t dma_prefix_rows = 0;
};

// Embedded pages (e.g. CSA2) already have resident operands and own their IO.
BinaryProgram build_embedded_projection(const NativeProjection& spec, OperatorContext context = {});

// Tensor binding is complete before code generation. No topology or page
// choices are made while emitting ICU instructions.
struct ProjectionTask {
    NativeProjection spec;
    matmul::PhysicalPlan plan;
    std::uint32_t unit;
};
BinaryProgram emit_projection(const ProjectionTask& task, OperatorContext context = {});

} // namespace ftlpu::compiler::native
