#pragma once
#include "ftlpu/compiler/Dialect/Plan/Analysis/row_program.hpp"
#include <cstring>
#include <limits>

namespace ftlpu::compiler::plan {

// Staging at an external logical tensor ABI. There is no conversion,
// transpose instruction, reduction or arithmetic in this adapter. It can
// only copy validated contiguous row slices and does not claim DDR aliasing.
struct RowImage {
  using I = RowView::I;
  static I checkedBytes(I elements, I bytesPerElement) {
    if (elements <= 0 || bytesPerElement < 1 ||
        elements > std::numeric_limits<I>::max()/bytesPerElement)
      throw std::invalid_argument("invalid logical row size");
    return elements*bytesPerElement;
  }
  // The two buffers must be disjoint. Both are whole logical arguments.
  static void copy(const RowLink &link, I caller, I bytesPerElement,
                   const std::vector<char> &source, std::vector<char> &target) {
    if(link.producer<0 || link.producer>=caller || link.operand<0)
      throw std::invalid_argument("invalid logical row producer");
    ftlpu::row_stripe::copyRows(source,link.from,target,link.to,link.rows,link.columns,bytesPerElement);
  }
};

} // namespace ftlpu::compiler::plan
