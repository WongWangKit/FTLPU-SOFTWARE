#pragma once
#include "ftlpu/core/hardware_params.hpp"
#include <cstdint>

namespace ftlpu::software::runtime::csa2 {
constexpr std::uint32_t lanes = hw::kPhysicalVectorBytes;

struct IndexerShape {
    std::uint32_t candidates, heads, dimension;
};

// The serialized CSA2-1 tile sequence uses this fixed upper bound.
std::uint32_t indexer_page_groups(IndexerShape shape);
} // namespace ftlpu::software::runtime::csa2
