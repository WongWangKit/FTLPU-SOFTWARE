#pragma once

#include "ftlpu/core/hardware_params.hpp"
#include "ftlpu/software/runtime/weight_page_builder.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

namespace ftlpu::software::runtime::detail {

// Direct enumeration is valid only when each output word has a unique
// address and its live lanes are a contiguous logical column interval.
// Validate the entire map before calling the visitor. Other layouts (e.g.
// a partition across MXMs), malformed descriptors and possible aliases
// use the general ImageWriter path, including its normal diagnostics.
template<class Visit>
bool visit_dense_planar_words(const BinaryBinding& b, const ExecutableHardwareConfig& hwc,
    Visit&& visit)
{
    constexpr std::size_t width = hw::kPhysicalVectorBytes;
    const bool split32 = b.layout == BindingLayout::Fp32HemispherePairPlanar;
    const bool split16 = b.layout == BindingLayout::Fp16HemispherePairPlanar;
    const bool split = split16 || split32;
    const bool fp32 = (b.layout == BindingLayout::Fp32QuadPlanar || split32) &&
        b.element_type == BindingElementType::F32;
    const bool fp16 = (b.layout == BindingLayout::Fp16PairPlanar || split16) &&
        (b.element_type == BindingElementType::BF16 || b.element_type == BindingElementType::F16);
    const unsigned bytes = fp32 ? 4 : 2;
    if ((!fp16 && !fp32) || !b.pieces.empty() || b.rope_rotary_dim ||
        b.paged_weight || b.slices.size() != bytes || b.shape.size() != 2 ||
        !b.shape[0] || !b.shape[1] || !b.hemisphere_mask || b.hemisphere_mask > 3 ||
        (split && b.hemisphere_mask != 3) ||
        hwc.hemispheres < (b.hemisphere_mask == 1 ? 1u : 2u) ||
        hwc.bytes_per_word != width || b.address_stride <= 0 || b.base_row < 0 ||
        std::uint64_t(b.base_row) >= hwc.sram_depth_rows ||
        b.byte_size > std::numeric_limits<std::uint32_t>::max() ||
        b.byte_size / bytes / b.shape[0] != b.shape[1] ||
        b.byte_size != b.shape[0] * b.shape[1] * bytes)
        return false;

    const std::size_t rows = b.shape[0], columns = b.shape[1];
    // The split layout assigns vector columns to alternating hemispheres.
    // Both start at base, and the east side has the extra word on odd widths.
    const auto blocks = 1 + (columns - 1) / width;
    const auto words_on_larger_side = rows * (split ? (blocks + 1) / 2 : blocks);
    const auto base = static_cast<std::uint32_t>(b.base_row);
    if (words_on_larger_side - 1 > (hwc.sram_depth_rows - 1 - base) / std::uint64_t(b.address_stride))
        return false;
    std::array<unsigned,4> order{0,1,2,3};
    for (unsigned i = 0; i < bytes; ++i) {
        if (b.slices[i] >= hwc.slices_per_hemisphere) return false;
        for (unsigned j = i; j > 0; --j) {
            const auto a = b.slices[order[j - 1]], c = b.slices[order[j]];
            if (a == c) return false;
            if (a < c) break;
            std::swap(order[j - 1], order[j]);
        }
    }

    // Match ImageWriter::finish ordering, even if the byte planes were
    // supplied in a different order. Offsets include padding and mirrors.
    std::size_t image_offset = 0;
    const auto copies = (!split && b.hemisphere_mask == 3) ? 2 : 1;
    const auto image_size = rows * blocks * bytes * copies * width;
    for (std::uint16_t side = 0; side < 2; ++side) {
        if (!(b.hemisphere_mask & (1u << side))) continue;
        for (unsigned i = 0; i < bytes; ++i) {
            const auto byte = order[i];
            const auto slice = static_cast<std::uint16_t>(b.slices[byte]);
            auto address = base;
            const auto first = split ? side * width : 0;
            for (std::size_t col = first; col < columns; col += split ? 2 * width : width) {
                const auto live = std::min(columns - col, width);
                for (std::size_t row = 0; row < rows; ++row) {
                    const auto offset = (row * columns + col) * bytes + byte;
                    visit(PackedWeightSegment{image_offset, side, slice, address, 1},
                          offset, live, bytes, image_size);
                    image_offset += width;
                    address += static_cast<std::uint32_t>(b.address_stride);
                }
            }
        }
    }
    return true;
}

} // namespace ftlpu::software::runtime::detail
