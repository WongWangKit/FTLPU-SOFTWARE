#pragma once

#include "ftlpu/software/runtime/binary.hpp"

namespace ftlpu::software::runtime {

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
