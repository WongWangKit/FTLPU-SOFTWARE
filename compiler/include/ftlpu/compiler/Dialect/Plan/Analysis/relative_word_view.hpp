#pragma once

#include "ftlpu/compiler/Analysis/planar_access.hpp"
#include <algorithm>
#include <limits>
#include <map>
#include <tuple>
#include <string>

namespace ftlpu::compiler::plan {

// References identify logical elements of producer outputs. All addresses
// below are word offsets relative to one symbolic buffer.
template<class Refs>
std::optional<analysis::PlanarReadPlan> proveRelativeWordView(
    const Refs &refs, int64_t rows, int64_t width, int64_t sourceRows,
    int64_t sourceWidth, int64_t lanes, int64_t capacity,
    const std::optional<analysis::PlanarReadPlan> &sourceView,
    std::string &reason, const analysis::PlanarReadPlan *required = nullptr) {
  const auto fail = [&](const char *why) -> std::optional<analysis::PlanarReadPlan> {
    reason = why;
    return std::nullopt;
  };
  constexpr auto limit = std::numeric_limits<int64_t>::max();
  if (rows <= 0 || width <= 0 || rows > limit / width ||
      uint64_t(rows * width) != refs.size() || lanes <= 0 ||
      sourceRows <= 0 || sourceWidth <= 0 || sourceRows > limit / sourceWidth)
    return fail("no_matrix_view");
  const auto first = refs.front();
  const int64_t columns = 1 + (width - 1) / lanes;
  if (required && (required->rows != rows || required->columns != columns))
    return fail("different_logical_word_domain");
  std::vector<int64_t> offsets;
  if (!required) offsets.reserve(rows * columns);
  for (int64_t c = 0; c < columns; ++c) {
    const auto live = std::min(lanes, width - c * lanes);
    for (int64_t r = 0; r < rows; ++r) {
      const auto start = r * width + c * lanes;
      const auto base = refs[start];
      if (base.node != first.node || base.output != first.output)
        return fail("multiple_allocations");
      if (base.index < 0 || base.index > sourceRows * sourceWidth - live)
        return fail("partial_word_or_lane_change");
      const auto column = base.index % sourceWidth;
      if (column > sourceWidth - live || column % lanes)
        return fail("partial_word_or_lane_change");
      for (int64_t lane = 1; lane < live; ++lane) {
        const auto ref = refs[start + lane];
        if (ref.node != base.node || ref.output != base.output || ref.index != base.index + lane)
          return fail("lane_permutation");
      }
      const auto sr = base.index / sourceWidth, sc = column / lanes;
      const auto address = sourceView ? sourceView->address(sr, sc) : sc * sourceRows + sr;
      if (address < 0 || address >= capacity) return fail("view_exceeds_allocation");
      if (required) {
        if (required->address(r, c) != address) return fail("different_logical_word_address");
      } else {
        offsets.push_back(address);
      }
    }
  }
  if (required) return *required;
  auto read = analysis::planPlanarRead(rows, columns, offsets);
  return read ? read : fail("not_one_affine_3d_domain");
}

// Store the first occurrence of each distinct logical row. The physical
// binder can reconstruct the gather from the saved offsets and element runs.
template<class Refs>
std::optional<analysis::PlanarReadPlan> compactMxmRows(const Refs &refs) {
  constexpr int64_t rows=64, lanes=32;
  if (refs.size()!=rows*lanes) return {};
  using Lane=std::tuple<int64_t,int64_t,int64_t>;
  std::map<std::vector<Lane>,int64_t> unique;
  std::vector<int64_t> offsets;
  for (int64_t row=0;row<rows;++row) {
    std::vector<Lane> word;
    for (int64_t lane=0;lane<lanes;++lane) {
      const auto ref=refs[row*lanes+lane];
      word.emplace_back(ref.node,ref.output,ref.index);
    }
    auto position=unique.emplace(std::move(word),int64_t(unique.size())).first;
    offsets.push_back(position->second);
  }
  if (unique.size()==rows) return {};
  return analysis::planPlanarRead(rows,1,offsets);
}

// A packed producer word contains one scalar per head. Wide SXM can
// transpose one producer row into a reusable vector table. More general
// row-wise replication still needs an explicit gather.
struct ScalarBroadcastRows {
  int64_t sourceRow, headBase, repeat, stride;
  bool singleTable;
};

template<class Refs>
std::optional<ScalarBroadcastRows> scalarBroadcastRows(const Refs &refs, int64_t rows,
    int64_t width, int64_t sourceRows, int64_t heads, int64_t lanes) {
  if (rows<=0 || width<=0 || lanes<=0 || width%lanes || heads<=0 || heads>lanes ||
      sourceRows<=0 || uint64_t(rows)>refs.size()/uint64_t(width) ||
      uint64_t(rows)*uint64_t(width)!=refs.size()) return {};
  const auto first=refs.front();
  if (first.index<0 || first.index/heads>=sourceRows) return {};
  int64_t repeat=0;
  while (repeat<rows && refs[repeat*width].index==first.index) ++repeat;
  const int64_t stride=repeat<rows ? refs[repeat*width].index-first.index : 1;
  bool table=rows%repeat==0 && stride>0;
  for (int64_t row=0;row<rows;++row) {
    const auto base=refs[row*width];
    if (base.index<0 || base.index/heads>=sourceRows) return {};
    table=table && base.index/heads==first.index/heads &&
        (base.index-first.index)/stride==row/repeat && (base.index-first.index)%stride==0;
    for (int64_t lane=0;lane<width;++lane) {
      const auto r=refs[row*width+lane];
      if (r.node!=first.node || r.output!=first.output || r.index!=base.index) return {};
    }
  }
  return ScalarBroadcastRows{first.index/heads,first.index%heads,repeat,stride,table};
}

// The consumer can reuse the producer word only if every lane stays in place.
template<class Refs>
bool isAlignedChannelWord(const Refs &refs, int64_t at, int64_t lanes) {
  const auto first = refs[at];
  if (first.index < 0 || first.index % lanes) return false;
  for (int64_t lane = 1; lane < lanes; ++lane) {
    const auto r = refs[at + lane];
    if (r.node != first.node || r.output != first.output || r.index != first.index + lane) return false;
  }
  return true;
}

// Both fixed VXM ports read locally. A mirrored word (-1) can feed either
// side. A missing word, opposing owners or an unbalanced drain needs staging.
template<class WordOwner>
std::optional<std::vector<int64_t>> packedUpdateDrainSides(
    int64_t rows, int64_t width, int64_t lanes, bool scale, WordOwner owner) {
  if (rows <= 0 || rows % 2 || lanes <= 0 || width <= 0 || width % lanes) return {};
  std::vector<int64_t> sides(rows, -1);
  for (int64_t row = 0; row < rows; ++row) {
    for (int64_t col = 0; col < width; col += lanes) {
      const auto at = row * width + col;
      auto lhs = owner(0, at, false), rhs = owner(1, scale ? row : at, scale);
      if (!lhs || !rhs || (*lhs >= 0 && *rhs >= 0 && *lhs != *rhs)) return {};
      const auto side = std::max(*lhs, *rhs);
      if (side < 0 || side > 1 || (sides[row] >= 0 && sides[row] != 1 - side)) return {};
      sides[row] = 1 - side;
    }
  }
  if (std::count(sides.begin(), sides.end(), 0) != rows / 2) return {};
  return sides;
}

// The first half of the producer's rows is local to East, the second to
// West. Both half-matrices start at the same relative MEM row on their side.
template<class Refs>
std::optional<analysis::PlanarReadPlan> partitionedWeightColumns(
    const Refs &refs, int64_t k, int64_t lanes, int64_t rows, int64_t width, int64_t capacity) {
  if (lanes <= 0 || k <= 0 || k % lanes || rows <= 0 || rows % 2 || width <= 0 || width % lanes ||
      uint64_t(2 * lanes * k) != refs.size()) return {};
  const auto source = refs.front();
  const auto sideRows = rows / 2;
  std::vector<int64_t> addresses;
  for (int64_t word = 0; word < k / lanes; ++word) {
    for (int64_t row = 0; row < 2 * lanes; ++row) {
      const auto at = row * k + word * lanes;
      const auto r = refs[at];
      if (r.node != source.node || r.output != source.output || r.index / width / sideRows != row / lanes ||
          !isAlignedChannelWord(refs, at, lanes)) return {};
      const auto address = (r.index % width / lanes) * sideRows + (r.index / width) % sideRows;
      if (address >= capacity) return {};
      addresses.push_back(address);
    }
  }
  return analysis::planPlanarRead(2 * lanes, k / lanes, addresses);
}

} // namespace ftlpu::compiler::plan
