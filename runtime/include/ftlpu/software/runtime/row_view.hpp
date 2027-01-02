#pragma once

#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <stdexcept>
#include <vector>

// Shared logical tensor boundary for independent stripes and attention
// head views. Pitches and offsets count elements, never bytes or MEM rows.
namespace ftlpu::row_stripe {

// Canonical form of a single sliceColumns operation. The flattened
// source index includes first. Keep the parent offset separate to
// distinguish contiguous row cuts from strided column cuts.
inline std::string columnView(std::uint64_t parent, std::uint64_t width,
                              std::uint64_t first, std::uint64_t count) {
    return "/columns@" + std::to_string(parent) + ":" + std::to_string(width) +
           "," + std::to_string(first) + "," + std::to_string(count);
}

struct RowView {
  using I = std::int64_t;
  I offset, pitch;
  bool contains(I rows, I width, I size) const {
    return offset >= 0 && rows > 0 && width > 0 && width <= pitch &&
           offset % pitch <= pitch-width && size >= width && offset <= size-width &&
           rows-1 <= (size-width-offset)/pitch;
  }
};
inline void copyRows(const std::vector<char> &src, RowView from, std::vector<char> &dst, RowView to,
                     RowView::I rows, RowView::I columns, RowView::I elementBytes) {
    using I=RowView::I;
    if (&src==&dst || elementBytes<=0 ||
        src.size()>std::size_t(std::numeric_limits<I>::max()) ||
        dst.size()>std::size_t(std::numeric_limits<I>::max()) ||
        src.size()%elementBytes || dst.size()%elementBytes ||
        !from.contains(rows,columns,I(src.size())/elementBytes) ||
        !to.contains(rows,columns,I(dst.size())/elementBytes))
        throw std::invalid_argument("invalid logical row image");
    for (I row=0;row<rows;++row)
        std::memcpy(dst.data()+(to.offset+row*to.pitch)*elementBytes,
                    src.data()+(from.offset+row*from.pitch)*elementBytes,
                    std::size_t(columns*elementBytes));
}

} // namespace ftlpu::row_stripe
