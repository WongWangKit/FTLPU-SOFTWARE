#pragma once

#include <cstdint>

namespace ftlpu::compiler::plan {

// For contiguous FP32 [H,K,V] products reduced over K, the PyTorch CPU
// reference accumulates consecutive sets of 16 rows before adding their
// partials in order. Limit this two-level tree to complete groups within
// one cascade level and complete blocks of 32 value lanes. PyTorch uses
// a different path for a short tail. Upper-pair reloads retain their order.
struct RecurrentScanReduction {
    static constexpr int64_t group = 16;
    int64_t partials;
    constexpr RecurrentScanReduction(int64_t k, int64_t v, bool truncate)
        : partials(!truncate && k > group && k <= group*group &&
                   k % group == 0 && v % 32 == 0 ? k/group : 0) {}

    // Per token, head and value word. Both K retrieval and Q readout
    // require a final sum in addition to each partial dot product.
    constexpr int64_t frames() const { return 8 + 2*partials; }
};

} // namespace ftlpu::compiler::plan
