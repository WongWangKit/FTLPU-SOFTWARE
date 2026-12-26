#pragma once

#include "ftlpu/compiler/Native/native_matmul.hpp"
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ftlpu::compiler {

// Invert the ordinary eight-slice W8 page writer to place two independent
// four-slice MXM streams in each hemisphere. The physical binding remains
// [K, 2*word]. Assemble into a separate zero-filled payload, keeping unused
// slots zero and the original operands intact until all placements succeed.
struct CompactWeightStripe {
  using I = std::int64_t;
  static constexpr I stripes = 4;
  static constexpr I planes = 2 * stripes;

  // Read slice storage[4*unit+s] at load + first_beat - WS::hop(slice).
  // Consecutive rows on that slice carry successive groups of four columns.
  static auto sweep(I word, I s) {
    if (word <= 0 || word > UINT32_MAX || word % planes || s < 0 || s >= stripes)
      throw std::invalid_argument("invalid compact W8 sweep");
    return matmul::native_weight_sweep(static_cast<std::uint32_t>(word), stripes,
                                       static_cast<std::uint32_t>(s));
  }

  // srcK and srcColumn are element coordinates of the full square source
  // panel in a row-major [K,N] byte array. dstRow is a physical row relative
  // to this binding. A partial range is useful at a physical page boundary.
  template <typename Bytes, typename Source>
  static bool putRows(Bytes &dst, I side, I unit, I dstRow, const Source &src,
                      I srcWidth, I srcK, I srcColumn, I firstPulse, I count,
                      I word = matmul::tile) {
    static_assert(sizeof(*dst.data()) == 1 && sizeof(*src.data()) == 1);
    if (word <= 0 || word > UINT32_MAX || word % planes ||
        side < 0 || side >= 2 || unit < 0 || unit >= 2 || dstRow < 0 ||
        firstPulse < 0 || count <= 0 || firstPulse > word / stripes - count ||
        srcWidth < word || srcK < 0 || srcColumn < 0 || srcColumn > srcWidth - word ||
        src.size() % srcWidth || dst.size() % (2 * word) ||
        static_cast<const void *>(src.data()) == static_cast<const void *>(dst.data()))
      return false;
    const auto srcRows = src.size() / srcWidth;
    const auto dstRows = dst.size() / (2 * word);
    if (dstRows % word || srcRows < static_cast<std::uint64_t>(srcK) + word ||
        dstRows / planes < static_cast<std::uint64_t>(dstRow) + count)
      return false;

    const I ordinaryRows = word / planes;
    for (I i = 0; i < count; ++i) {
      const I row = dstRow + i;
      // The wire order is descending N. Invert the eight-way writer's
      // pulse and stripe, without changing the K-lane order in each word.
      const I from = srcColumn + word - (firstPulse + i + 1) * stripes;
      const I to = side * word + (ordinaryRows - 1 - row % ordinaryRows) * planes
                   + unit * stripes;
      const auto dstK = static_cast<std::size_t>(row / ordinaryRows) * word;
      for (I lane = 0; lane < word; ++lane)
        std::memcpy(dst.data() + (dstK + lane) * (2 * word) + to,
                    src.data() + (static_cast<std::size_t>(srcK) + lane) * srcWidth + from,
                    stripes);
    }
    return true;
  }

  template <typename Bytes, typename Source>
  static bool put(Bytes &dst, I side, I unit, I panel, const Source &src,
                  I srcWidth, I srcK, I srcColumn, I word = matmul::tile) {
    if (word <= 0 || word > UINT32_MAX || word % planes ||
        panel < 0 || panel > INT64_MAX / (word / stripes))
      return false;
    return putRows(dst, side, unit, panel * (word / stripes), src, srcWidth,
                   srcK, srcColumn, 0, word / stripes, word);
  }
};

} // namespace ftlpu::compiler
