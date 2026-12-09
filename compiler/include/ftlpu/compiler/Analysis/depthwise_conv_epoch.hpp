#pragma once

#include <algorithm>
#include <cstdint>

namespace ftlpu::compiler {

// The fixed BF16 MAC chain splits after 128 token/feature-vector outputs
// so its accumulator configurations and queue setup fit in one VXM epoch.
inline int64_t depthwiseConvBlocksPerEpoch(int64_t tokens) {
    return std::max<int64_t>(1, 128 / tokens);
}

} // namespace ftlpu::compiler
