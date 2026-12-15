#pragma once

#include "ftlpu/software/runtime/binary.hpp"
#include <stdexcept>

namespace ftlpu::software::runtime {

template<class Visit>
void visit_hemisphere_pair_bytes(const BinaryBinding& binding, std::size_t rows,
    std::size_t columns, std::size_t width, Visit visit)
{
    const bool fp32 = binding.layout == BindingLayout::Fp32HemispherePairPlanar;
    const std::size_t bytes = fp32 ? 4 : 2;
    if (!width || binding.slices.size() != bytes || binding.hemisphere_mask != 3
        || (fp32 ? binding.element_type != BindingElementType::F32
                 : (binding.element_type != BindingElementType::BF16
                    && binding.element_type != BindingElementType::F16)))
        throw std::invalid_argument("invalid hemisphere-pair planar binding");
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t c = 0; c < columns; ++c) {
            const auto block = c / width;
            const auto address = binding.base_row + (block / 2 * rows + r) * binding.address_stride;
            for (std::size_t byte = 0; byte < bytes; ++byte)
                visit((r * columns + c) * bytes + byte, block % 2,
                    binding.slices[byte], address, c % width);
        }
}

} // namespace ftlpu::software::runtime
