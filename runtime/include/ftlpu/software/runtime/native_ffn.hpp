#pragma once

#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/software/runtime/operator_map.hpp"
#include <array>

namespace ftlpu::software::runtime {

struct NativeFfn {
    std::int64_t m, k, hidden, n;
    std::uint32_t weight_bank;
    bool bf16_projection, bf16_output, fused;
    // Gate, Up, Down in logical argument order.
    std::array<bool, 3> int8_weight;
    std::array<float, 3> scale;
    std::array<bool, 3> transposed{};
};

// Four dense inputs (activation, Gate, Up, Down) and one dense result.
// Activations and the BF16 SwiGLU handoff remain resident. When weight,
// accumulator or NVX1 capacity requires multiple launches, native_blocks
// holds their execution order and ModelSession supplies the pages via C2C.
BinaryProgram build_native_ffn(const NativeFfn& spec, OperatorMap *map = nullptr);

} // namespace ftlpu::software::runtime
