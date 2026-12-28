#pragma once

#include "ftlpu/software/runtime/native_projection.hpp"
#include "ftlpu/core/hardware_params.hpp"
#include <algorithm>
#include <stdexcept>

namespace ftlpu::software::runtime {

// A page retains the NMX2 load order in DDR. Each slice gets a contiguous
// run of complete load tiles, with the extra tiles on the first slices.
class Nmx2Page {
    using U = std::uint32_t;
    static constexpr U tile = hw::kMxmRows;
    U tiles_, count_;
public:
    static constexpr U max_slices = 4;
    Nmx2Page(U rows, U slices) : tiles_(rows / tile), count_(std::min(tiles_, slices)) {
        if (!count_ || rows % tile || slices > max_slices || rows > hw::kSramDepthRows)
            throw std::invalid_argument("invalid NMX2 page tile partition");
    }
    U size() const { return count_; }
    U begin(U i) const {
        return (i * (tiles_ / count_) + std::min(i, tiles_ % count_)) * tile;
    }
    U rows(U i) const { return begin(i + 1) - begin(i); }
    U slice_for(U row) const {
        if (row % tile || row >= tiles_ * tile)
            throw std::invalid_argument("NMX2 load outside weight page");
        U i = 0;
        while (row >= begin(i + 1)) ++i;
        return i;
    }
};

inline bool striped_nmx2_page(const BinaryBinding& b, const BinaryWeightPagePlacement& p) {
    return is_nmx2_weight(b.layout) && (b.page_role_group_count > 1 ||
        p.slice_group_count > 1 || b.page_storage_slices.size() > b.slices.size());
}

inline Nmx2Page nmx2_page_partition(const BinaryBinding& b, const BinaryWeightPagePlacement& p) {
    const auto count = b.page_role_group_count;
    const Nmx2Page page(p.row_count, count);
    if (!is_nmx2_int8(b.layout) || b.slices.size() != 1 || b.hemisphere_mask != 2 ||
        b.page_storage_slices.size() != count || b.page_granularity != hw::kMxmRows ||
        b.page_items_per_slice_group != Nmx2Page(b.page_rows, count).rows(0) / hw::kMxmRows ||
        b.address_stride != 1 || p.slice_group_base || p.slice_group_count != page.size() ||
        p.bank != b.bank || p.base_row || b.base_row || b.page_banks.empty())
        throw std::invalid_argument("inconsistent striped NMX2 page binding");
    for (std::size_t i = 0; i < count; ++i)
        if (b.page_storage_slices[i] != b.slices.front() + i ||
            b.page_storage_slices[i] >= hw::kMemSliceColumns)
            throw std::invalid_argument("invalid striped NMX2 slice");
    return page;
}

} // namespace ftlpu::software::runtime
