#pragma once

#include "ftlpu/software/runtime/routing_program.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <vector>

namespace ftlpu::software::runtime::top512 {

using U32 = std::uint32_t;
constexpr U32 k = 512, leaf = 16, half = 8;
static_assert(hw::kPhysicalVectorBytes >= leaf);

// Each physical row holds one sorted group in lanes 0..15. A block is
// a view of eight lanes, so splitting a sorted group costs no MEM copy.
struct Block { U32 row, lane; };
struct Arena { U32 score, id; };
constexpr Arena ping{0, 4}, pong{8, 12}, scratch{16, 20};
constexpr U32 sign_slice = 24, mask_slice = 25;

inline RoutingTensorView view(U32 slice, U32 row, U32 columns, U32 stride = 1) {
    RoutingTensorView v;
    v.element = RoutingElement::F32;
    v.rows = 1;
    v.columns = columns;
    v.feature_stride = stride;
    for (U32 b = 0; b < 4; ++b) v.planes[b] = {0, slice + b, 0, row};
    return v;
}

// SRAM stores the actual U32 IDs. Substituting the constant high byte BF
// presents -(0.5 + id * 2^-24) to the FP32 comparator, preserving all
// ID bits in the supported range. The raw payload view still transfers the original U32.
inline RoutingTensorView ascending_id(RoutingTensorView id) {
    id.planes[3].slice = sign_slice;
    return id;
}

inline RouteSelectDescriptor select(RoutingTensorView key, RoutingTensorView payload,
                                    RoutingTensorView dest, RoutingTensorView mask = {}) {
    RouteSelectDescriptor s;
    s.tokens = 1;
    s.experts = key.columns;
    s.k = dest.columns;
    s.choice_scores = key;
    s.raw_scores = payload;
    s.selected_scores = dest;
    s.eligibility = mask;
    return s;
}

inline U32 mask_row(U32 first_lane, U32 second_lane) {
    return 2 * (2 * (first_lane / half) + second_lane / half);
}

struct PairViews {
    RoutingTensorView score, id, mask;
};

inline PairViews pair_views(Arena src, Block a, Block b) {
    if (a.row == b.row) {
        if (a.lane == b.lane) throw std::logic_error("aliased merge blocks");
        return {view(src.score, a.row, leaf), view(src.id, a.row, leaf), {}};
    }
    if (a.row > b.row) std::swap(a, b);
    const U32 columns = hw::kPhysicalVectorBytes + b.lane + half;
    auto mask = view(mask_slice, mask_row(a.lane, b.lane), columns);
    mask.element = RoutingElement::U32;
    return {view(src.score, a.row, columns, b.row - a.row),
            view(src.id, a.row, columns, b.row - a.row), mask};
}

// All descriptors depend only on shape. Two stable native SELECTs on the
// same key export the associated score and ID without host permutation.
template<class Emit>
void split_pair(Arena src, Block a, Block b, Arena dst, U32 dest_row,
                bool by_position, Emit& emit) {
    auto [score, id, mask] = pair_views(src, a, b);
    auto out_id = view(dst.id, dest_row, leaf);
    if (by_position) {
        emit(select(ascending_id(id), id, out_id, mask));
        return;
    }
    // The local SELECT ties by input column. Sort the secondary key first,
    // then a stable score sort gives score descending, original ID ascending.
    auto tmp_score = view(scratch.score, 0, leaf);
    auto tmp_id = view(scratch.id, 0, leaf);
    emit(select(ascending_id(id), score, tmp_score, mask));
    emit(select(ascending_id(id), id, tmp_id, mask));
    emit(select(tmp_score, tmp_id, out_id));
    emit(select(tmp_score, tmp_score, view(dst.score, dest_row, leaf)));
}

struct Layout { Arena arena; std::vector<Block> blocks; };

// Merge two descending runs. Reverse the right run's block order to form
// a bitonic sequence. Each compare-split orders the union of two 8-item
// blocks; its two outputs are individually sorted. Once runs reach 512,
// discard the lower half after the first split, before its recursive merge.
template<class Emit>
Layout merge_runs(Layout data, U32 run_blocks, bool by_position, Emit& emit) {
    const U32 pairs = static_cast<U32>(data.blocks.size()) / (2 * run_blocks);
    U32 width = 2 * run_blocks;
    for (U32 r = 0; r < pairs; ++r) {
        auto first = data.blocks.begin() + r * width;
        std::reverse(first + run_blocks, first + width);
    }
    for (U32 stride = run_blocks; stride; stride /= 2) {
        const auto dst = data.arena.score == ping.score ? pong : ping;
        const bool truncate = stride == run_blocks && width * half > k;
        const auto next_width = truncate ? width / 2 : width;
        std::vector<Block> next(pairs * next_width);
        U32 out_row = 0;
        for (U32 r = 0; r < pairs; ++r) {
            for (U32 base = 0; base < width; base += 2 * stride) {
                for (U32 i = base; i < base + stride; ++i, ++out_row) {
                    split_pair(data.arena, data.blocks[r * width + i],
                               data.blocks[r * width + i + stride], dst, out_row,
                               by_position, emit);
                    next[r * next_width + i] = {out_row, 0};
                    if (!truncate) next[r * next_width + i + stride] = {out_row, half};
                }
            }
        }
        data = {dst, std::move(next)};
        width = next_width;
    }
    return data;
}

inline U32 capacity(U32 n) {
    if (!n || n > (1u << 20)) throw std::invalid_argument("expected 1..2^20 positions");
    const auto padded = std::bit_ceil(std::max(leaf, n));
    if (padded / leaf > hw::kSramDepthRows)
        throw std::invalid_argument("on-chip run storage exhausted; paging required");
    return padded;
}

inline Layout leaves(Arena arena, U32 groups) {
    Layout data{arena, {}};
    for (U32 i = 0; i < groups; ++i) {
        data.blocks.push_back({i, 0});
        data.blocks.push_back({i, half});
    }
    return data;
}

template<class Execute>
void sort_leaves(U32 groups, Execute&& execute) {
    for (U32 base = 0; base < groups; base += VxmRouteTopK::lanes) {
        const auto count = std::min<U32>(VxmRouteTopK::lanes, groups - base);
        auto scores = view(ping.score, base, leaf);
        auto ids = view(ping.id, base, leaf);
        auto out = view(pong.id, base, leaf);
        scores.rows = ids.rows = out.rows = count;
        auto s = select(scores, ids, out);
        s.tokens = count;
        BinaryProgram p;
        RoutingProgramBuilder builder(p);
        RouteVxmSelectSchedule pack;
        pack.bundle_interval = 2;
        pack.raw_offset = pack.workspace_blocks(leaf);
        for (U32 i = 0; i < pack.score_planes.size(); ++i)
            pack.score_planes[i] = {0, i, 1, 0};
        pack = builder.pack_vxm_scores(s, pack, 10);
        builder.select_vxm(s, pack, 1);
        // The routing payload carries global ID bits. Export the primary
        // scores in the same stable order with the existing SELECT engine.
        s.raw_scores = {};
        s.selected_scores = view(pong.score, base, leaf);
        s.selected_scores.rows = count;
        builder.select(s, 2);
        execute(p);
    }
}

template<class Emit, class FinishLevel>
Layout rank_runs(U32 padded, Emit& emit, FinishLevel&& finish_level) {
    auto data = leaves(pong, padded / leaf);
    for (U32 size = leaf; size < padded; size *= 2) {
        data = merge_runs(std::move(data), std::min(size, k) / half, false, emit);
        finish_level(2 * size);
    }
    return data;
}

template<class Emit>
Layout order_by_position(Layout data, Emit& emit) {
    const U32 selected_groups = static_cast<U32>(data.blocks.size()) / 2;
    const auto dst = data.arena.score == ping.score ? pong : ping;
    for (U32 g = 0; g < selected_groups; ++g) {
        split_pair(data.arena, data.blocks[2 * g], data.blocks[2 * g + 1], dst, g, true, emit);
    }
    data = leaves(dst, selected_groups);
    for (U32 size = leaf; size < selected_groups * leaf; size *= 2)
        data = merge_runs(std::move(data), size / half, true, emit);
    return data;
}

} // namespace ftlpu::software::runtime::top512
