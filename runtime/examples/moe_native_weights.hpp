#pragma once

#include "ftlpu/software/runtime/moe_tile_program.hpp"
#include "ftlpu/system/c2c_dma_system.hpp"

namespace ftlpu::software::runtime {

// Source callback takes (output, input) in logical order. The load array
// shifts in column 31 first. Routers reside on the West hemisphere.
template <class Get>
void stage_native_router(C2cDmaSystem& system, Get get, unsigned hidden = kMoeTileWidth)
{
    auto& mem = system.chip().mem_array(Hemisphere::West);
    for (unsigned n = 0; n < kMoeTileWidth; ++n)
        for (unsigned k = 0; k < hidden; ++k) {
            const auto bits = get(n, k);
            for (unsigned b = 0; b < 2; ++b)
                mem.set_sram_byte(b, 1, 128 + (k / kMoeTileWidth + 1) * kMoeTileWidth - 1 - n,
                                  k % kMoeTileWidth,
                                  static_cast<std::uint8_t>(bits >> (8 * b)));
        }
}

// Segments 0..5 are Gate, Up, Down byte pairs. The mirrored VXM
// data path consumes four zero broadcasts in the remaining segments.
template <class Get>
void stage_native_expert_segment(C2cDmaSystem& system, const ExpertWeightSegment& segment,
                                 unsigned index, Get get, unsigned hidden = kMoeTileWidth)
{
    if (index >= kMoeTileSegments || !segment.vector_count ||
        (index < 6 ? segment.vector_count % kMoeTileWidth != 0 : segment.vector_count != 1))
        throw std::invalid_argument("invalid NMX2 expert DMA segment");
    for (unsigned row = 0; row < segment.vector_count; ++row) {
        C2cVector vector{};
        if (index < 6)
            for (unsigned k = 0; k < kMoeTileWidth; ++k) {
                // Each F panel contains an entire H stripe: K for Gate/Up,
                // N for Down. The optional final identity occupies one tile.
                const auto f = (row / hidden) * kMoeTileWidth;
                const auto h = row % hidden / kMoeTileWidth * kMoeTileWidth;
                const auto n = kMoeTileWidth - 1 - row % kMoeTileWidth;
                const auto bits = index < 4 ? get(index / 2, f + n, h + k)
                                            : get(2, h + n, f + k);
                vector.payload[k / hw::kLanesPerTile][k % hw::kLanesPerTile] =
                    static_cast<std::uint8_t>(bits >> (8 * (index % 2)));
            }
        system.ddr4().initialize_vector(segment.ddr_address + row * hw::kPhysicalVectorBytes, vector);
    }
}

} // namespace ftlpu::software::runtime
