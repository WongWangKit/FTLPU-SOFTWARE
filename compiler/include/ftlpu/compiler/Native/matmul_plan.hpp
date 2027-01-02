#pragma once
#include "ftlpu/compiler/Native/native_matmul.hpp"
#include "ftlpu/vxm/program_limits.hpp"

namespace ftlpu::compiler::matmul {

// Inputs describe physical resources that the caller can actually bind.
// A striped slot stores one N tile per participating hemisphere. A resident
// plane uses one hemisphere, even when more MXMs exist on the chip.
struct Resources {
    int64_t slot_rows, bank_rows, acc_rows;
    int64_t sides = 1, units_per_side = 1;
};

enum class Packing { FullPanels, Balanced, Striped };
struct Constraints {
    Packing packing = Packing::FullPanels;
    int64_t weight_streams = INT64_MAX;
    int64_t max_panels = INT64_MAX;    // iMEM, descriptor or explicit Plan limit
    int64_t consumer_rows = 0;         // live rows across simultaneous N panels
    int64_t max_rows = INT64_MAX;
    int64_t burst_rows = 0;            // original M before graph row striping
    bool staged_input = false;         // all K tiles share one activation bank
    bool segmented_input = false;      // a separate producer home per K tile
    bool parallel_columns = false;
    bool allow_bands = false;
    bool allow_short_acc = false;
    bool can_retain_acc = false;
    bool one_wave = false;
    bool rectangular_rows = false;   // complete segmented M-row sweep, one ACC span per unit
};

struct Traversal {
    int64_t row_tiles, pages;
    bool page_first;
    int64_t saved_weight_cycles, extra_activation_cycles;

    struct Index { int64_t row, page; };
    Index at(int64_t index) const {
        return page_first ? Index{index % row_tiles, index / row_tiles}
                          : Index{index / pages, index % pages};
    }
};

// A page span is in physical weight rows. Pages that split K can end in
// the middle of a different panel. The partials always use global K indices.
struct Page {
    int64_t begin, end, panel_rows, rows_per_tile;
    int64_t first_panel() const { return begin / panel_rows; }
    int64_t panel_end() const { return 1 + (end - 1) / panel_rows; }
    struct Range { int64_t begin, end; };
    Range k_tiles(int64_t panel) const {
        if (panel < first_panel() || panel >= panel_end())
            throw std::invalid_argument("MatMul panel outside weight page");
        const auto offset = panel * panel_rows;
        return {std::max<int64_t>(0, begin - offset) / rows_per_tile,
                std::min(panel_rows, end - offset) / rows_per_tile};
    }
};

struct PhysicalPlan {
    WeightLayout layout;
    int64_t local_units, columns_per_item, columns_per_page;
    int64_t page_rows, row_capacity, k_tiles_per_page, band_columns;
    bool paired, long_bands, split_k, keep_acc;
    Packing packing;

    int64_t row_tiles() const { return 1 + (layout.shape.m - 1) / row_capacity; }
    // For a column-striped full-K projection one item contributes a
    // complete word on each side. Each byte plane must fit independently
    // in a local bank. Preserve the K traversal and the live row count.
    int64_t planar_page_columns(int64_t bank_rows) const {
        if (packing!=Packing::Striped || split_k || bank_rows<=0 ||
            columns_per_item<=0 || columns_per_page<=0 || row_capacity<=0)
            throw std::invalid_argument("expected a full-K striped projection");
        const auto rows=std::min(layout.shape.m,row_capacity);
        if (rows<=0 || bank_rows<rows)
            throw std::invalid_argument("one projection output word exceeds a bank");
        return std::min(columns_per_page/columns_per_item,bank_rows/rows)*columns_per_item;
    }
    // Flat page offsets only exist for the contiguous resident ABI.
    // A striped graph visits bands of N first, then K slices of the band.
    int64_t page_count() const {
        if (packing == Packing::Striped)
            throw std::invalid_argument("striped MatMul needs band traversal");
        return 1 + (layout.weight_rows() - 1) / page_rows;
    }
    Page page(int64_t index) const {
        if (index < 0 || index >= page_count())
            throw std::invalid_argument("MatMul page index out of range");
        const auto begin = index * page_rows;
        return {begin, begin + std::min(page_rows, layout.weight_rows() - begin),
                layout.panel_rows(), layout.rows_per_tile};
    }
    Traversal traversal(int64_t pages, bool allow_reuse, int64_t weight_cycles) const {
        if (pages <= 0 || weight_cycles < 0) throw std::invalid_argument("invalid MatMul traversal");
        const auto rows = row_tiles();
        const auto saved = (rows - 1) * weight_cycles;
        const auto extra = (pages - 1) * 2 * layout.shape.m * layout.shape.k_tiles();
        // A K chain owns its ACC addresses until its last page retires.
        return {rows, pages, allow_reuse && !split_k && rows > 1 && saved > extra, saved, extra};
    }
};

inline PhysicalPlan plan(const WeightLayout& layout, Resources hw, Constraints limits = {})
{
    const auto& d = layout.shape;
    const auto slots = layout.slots(hw.slot_rows);
    if (slots <= 0 || hw.bank_rows <= 0 || hw.acc_rows <= 0 || hw.sides <= 0 ||
        hw.units_per_side <= 0 || limits.max_panels <= 0 || limits.consumer_rows < 0 ||
        limits.max_rows <= 0 || limits.burst_rows < 0)
        throw std::invalid_argument("invalid MatMul physical capacity");
    const bool striped = limits.packing == Packing::Striped;
    if (limits.rectangular_rows && (!striped || !limits.segmented_input ||
        limits.staged_input || d.m > hw.bank_rows || d.m > hw.acc_rows / hw.units_per_side ||
        d.m > limits.max_rows))
        throw std::invalid_argument("invalid rectangular MatMul sweep");
    if ((!striped && (hw.sides != 1 || hw.units_per_side != 1)) ||
        hw.sides > INT64_MAX / d.width)
        throw std::invalid_argument("invalid MatMul port binding");
    const auto units = d.local_units(hw.sides, hw.units_per_side, slots);
    const auto per_item = hw.sides * d.width;
    const auto burst = std::min(d.width, limits.burst_rows ? limits.burst_rows : d.m);
    const auto groups = 1 + (d.n_tiles() - 1) / hw.sides;
    auto capacity = layout.panel_capacity(hw.slot_rows, limits.max_panels);
    if (limits.consumer_rows)
        capacity = std::min(capacity, std::max<int64_t>(1, limits.consumer_rows / d.m));
    if (!striped && capacity) {
        capacity = std::min(capacity, groups);
        if (limits.packing == Packing::Balanced) {
            const auto pages = 1 + (groups - 1) / capacity;
            capacity = 1 + (groups - 1) / pages;
        }
    }
    const auto slot_k = slots / units;
    const bool pair = striped && limits.parallel_columns && units > 1 &&
                      units <= d.width / layout.rows_per_tile && units <= limits.weight_streams && capacity < units;
    const bool full_burst = pair && burst * units >= d.width;
    const bool short_acc = pair && limits.allow_short_acc && d.m < d.width &&
                           burst == d.m && slot_k <= hw.bank_rows / d.m;
    const bool bands = limits.allow_bands && (full_burst || short_acc);
    // Retaining one output group per unit across K pages can avoid
    // staging FP32 partials. Preserve the full-K fallback under pressure.
    auto k_tiles = slot_k;
    // In a rectangular sweep the segmented words remove the staging
    // constraint on M. Preserve the existing full-width K panel partition
    // so that a longer M never changes the FP32 reduction boundaries.
    if (bands && (!limits.segmented_input || limits.rectangular_rows))
        k_tiles = std::min(k_tiles, std::max<int64_t>(1, hw.bank_rows / burst));
    const bool split = !capacity || (pair && (!full_burst || bands) && k_tiles < d.k_tiles());
    if (!split) k_tiles = d.k_tiles();
    const bool keep = split && (!striped || (limits.can_retain_acc && bands &&
        (limits.rectangular_rows || d.m <= std::min(d.width, hw.acc_rows)) &&
        (limits.segmented_input || k_tiles <= hw.bank_rows / d.m)));
    auto band = d.n;
    if (bands && split) {
        const auto resident = std::min(slots / k_tiles, std::max(units, hw.bank_rows / d.m));
        const auto wave = keep || limits.one_wave ? units : resident / units * units;
        band = wave * per_item;
    }
    const auto page_rows = split ? k_tiles * layout.rows_per_tile * units
                                 : capacity * layout.panel_rows();
    auto rows = std::min(hw.acc_rows, limits.max_rows);
    if (limits.staged_input && !split)
        rows = std::min(rows, hw.bank_rows / d.k_tiles());
    if (limits.consumer_rows && !split)
        rows = std::min(rows, limits.consumer_rows / capacity);
    if (!rows) throw std::invalid_argument("one projection input row exceeds activation bank capacity");
    return {layout, units, per_item, capacity * per_item, page_rows, rows,
            k_tiles, band, pair, bands, split, keep, limits.packing};
}

// A physical word alternates between two heads. Decoding instead pairs
// the two halves of a page. In either case use a single permutation for
// weight columns, their scales, and the inverse view of the output.
struct ColumnOrder {
    int64_t tile, span;
    static ColumnOrder select(int64_t tile, int64_t n, int64_t page, int64_t rows,
                              int64_t paired_head, int64_t decode_head) {
        if (tile <= 0 || n <= 0 || page <= 0 || rows <= 0)
            throw std::invalid_argument("invalid MatMul column layout");
        const auto pairs = [&](int64_t head) {
            return head > 0 && n % 2 == 0 && page % 2 == 0 &&
                   (n / 2) % head == 0 && (page / 2) % head == 0;
        };
        if (rows == 1 && pairs(decode_head) && (page / 2) % tile == 0)
            return {tile, page / 2};
        return {tile, pairs(paired_head) && paired_head % tile == 0 ? paired_head : 0};
    }
    int64_t logical(int64_t c) const {
        if (!span) return c;
        const auto word = c / tile;
        return (word / 2 / (span / tile) * 2 + word % 2) * span
             + (word / 2 % (span / tile)) * tile + c % tile;
    }
    int64_t physical(int64_t c) const {
        if (!span) return c;
        const auto head = c / span;
        return ((head / 2 * (span / tile) + (c % span) / tile) * 2 + head % 2) * tile + c % tile;
    }
};

// Select the same physical owner throughout a K reduction. The unit stride
// belongs to the target, not to the number of active units in the last wave.
enum class Prefetch { Drain, NextK, NextUnit, PairedEgress };
struct UnitMap {
    int64_t units_per_side, active;
    int64_t local(int64_t group) const {
        if (group < 0 || active < 1 || active > units_per_side)
            throw std::invalid_argument("invalid MatMul MXM assignment");
        return group % active;
    }
    int64_t unit(int64_t side, int64_t group = 0) const {
        return side * units_per_side + local(group);
    }
    Prefetch successor(bool ping_pong, int64_t group, int64_t groups, bool more_k,
                       bool last_output, bool private_stripes) const {
        if (!ping_pong) return Prefetch::Drain;
        if (group + 1 < groups) {
            if (!last_output && active > 1) return Prefetch::NextUnit;
            if (last_output && private_stripes) return Prefetch::PairedEgress;
        }
        return more_k ? Prefetch::NextK : Prefetch::Drain;
    }
};

// Only disjoint MEM queues can overlap. Weight ingress can also
// reserve a slice across banks when the operand routes share an SR.
struct Planes {
    int64_t slice, bank, count = 1;
    bool conflicts(Planes other, bool shared_route = false) const {
        return (shared_route || bank == other.bank) &&
               slice < other.slice + other.count && other.slice < slice + count;
    }
};

// RCU validates a multi-row dynamic template at its maximum repeat count.
// Only the last panel needs the extra headroom for that validation.
struct Accumulator {
    int64_t rows, stride, repeat;
    bool fits(int64_t panels) const {
        return stride > 0 && repeat >= stride && rows >= repeat && panels > 0 &&
               panels - 1 <= (rows - repeat) / stride;
    }
    uint16_t address(int64_t panel) const {
        if (panel < 0 || !fits(panel + 1) || panel * stride > UINT16_MAX)
            throw std::invalid_argument("MatMul accumulator panel overflow");
        return static_cast<uint16_t>(panel * stride);
    }
};

// A static output_each frame consumes one activation and one cast
// command per group of up to 1023 rows. A fused producer can interrupt
// the batch after each column panel. Dynamic RCU tasks use one pair per
// template, since their run counts are scaled again at execution time.
inline constexpr unsigned vector_repeat = 1023;
inline constexpr unsigned swiglu_capacity(int64_t rows_per_panel) {
    return (kVxmProgramMaxRuns / 2) * std::min<int64_t>(rows_per_panel, vector_repeat);
}
inline constexpr unsigned swiglu_rows = swiglu_capacity(1);
inline constexpr UnitMap resident_units{hw::kMxmsPerHemisphere, 1};

} // namespace ftlpu::compiler::matmul
