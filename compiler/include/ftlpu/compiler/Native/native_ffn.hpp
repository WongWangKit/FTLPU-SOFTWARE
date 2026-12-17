#pragma once
#include "ftlpu/compiler/Native/native_projection.hpp"

namespace ftlpu::compiler::native {

// These allocations are shared by all stripes of the same Tensor graph.
struct SwiGLUPorts {
    ProjectionPlacement gate_result, up_result, hidden, product, west_zero, east_zero;
};

struct FfnTask {
    ProjectionTask gate, up, down;
    SwiGLUPorts ports;
    std::uint32_t scratch_rows, panel_batch;
    bool overlap_swiglu;
};
BinaryProgram emit_ffn(const FfnTask& task, OperatorMap *map = nullptr);

} // namespace ftlpu::compiler::native
