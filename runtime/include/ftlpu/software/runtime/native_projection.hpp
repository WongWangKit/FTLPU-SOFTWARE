#pragma once

#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/software/runtime/operator_map.hpp"

namespace ftlpu::software::runtime {

// One resident West MXM page. Inputs and outputs occupy consecutive byte
// planes, starting at the indicated slice, in a single bank per tensor.
struct ProjectionPlacement {
    std::uint32_t slice, bank, row;
};

struct NativeProjection {
    std::int64_t m, k, n;
    ProjectionPlacement activation{50, 0, 0};
    ProjectionPlacement weight{0, 0, 0};
    ProjectionPlacement result{28, 0, 0};
    bool bf16_output{false};
    bool rhs_transposed{false};
    bool int8_weight{false};
    float rhs_scale{1.0f};
    ProjectionPlacement scale{2, 0, 0};
};

// Embedded pages (e.g. CSA2) already have resident operands and own their IO.
BinaryProgram build_native_projection(const NativeProjection& spec, bool bind_io = true,
                                      OperatorContext context = {});

inline bool is_nmx2_int8(BindingLayout layout)
{
    return layout == BindingLayout::Nmx2Int8WeightKN ||
           layout == BindingLayout::Nmx2Int8WeightNK;
}

inline bool is_nmx2_weight(BindingLayout layout)
{
    return is_nmx2_int8(layout) || layout == BindingLayout::Nmx2Bf16WeightKN ||
           layout == BindingLayout::Nmx2Bf16WeightNK;
}

BinaryBinding nmx2_weight_planes(const BinaryBinding& binding, std::size_t width);
std::vector<std::uint8_t> convert_nmx2_weights(const BinaryBinding& binding,
    std::span<const std::uint8_t> data, bool inverse);

} // namespace ftlpu::software::runtime
