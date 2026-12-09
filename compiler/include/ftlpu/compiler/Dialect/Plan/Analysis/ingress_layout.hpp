#pragma once

#include <cstdint>

namespace ftlpu::compiler::plan {
// Geometry of a whole BF16 C2C word. Concrete read/write queues and row bases
// belong to allocation. Publicly retained feature pages can use both fabrics.
struct PlanarIngress {
    const char *layout;
    const char *hemisphere;
    int64_t wordGroups;
    int64_t rowsPerGroup;
};

inline PlanarIngress planBf16Ingress(int64_t rows, int64_t columns, int64_t lanes,
                                     int64_t depth, bool mirrored, bool east,
                                     bool partitionTokens, bool retained) {
    const int64_t blocks = columns / lanes;
    const int64_t words = rows * blocks;
    const bool stripe = !mirrored && blocks % 2 == 0 &&
        ((retained && rows >= lanes && blocks % 4 == 0) || words > depth / 2);
    const int64_t pairs = stripe ? 2 : 1;
    const bool split = stripe && blocks % 4 == 0 &&
        (retained || words / pairs > depth / 2);
    return {partitionTokens ? "token_partition_east_first_planar" : "fp16_pair_planar",
            mirrored || split ? "both" : (!stripe && east) ? "east" : "west",
            pairs, stripe ? words / (pairs * (split ? 2 : 1)) :
                partitionTokens ? (rows / 2) * blocks : words};
}
} // namespace ftlpu::compiler::plan
