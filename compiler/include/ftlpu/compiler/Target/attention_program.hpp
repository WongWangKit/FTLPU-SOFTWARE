#pragma once
#include "ftlpu/compiler/Native/native_ffn.hpp"

namespace ftlpu::compiler::native {
// Logical argument IDs survive graph fusion. The parent owns all bindings,
// including the scales and paged weights of the nested projection programs.
struct AttentionProgram {
    unsigned input, heads, kv_heads, dim;
    unsigned capacity=0, past=0;
    unsigned query_group=1, key_group=1;
    float theta, factor, score_scale;
    struct Norm { int gamma = -1; float epsilon = 0; };
    Norm pre, query, key, post;
    int bias[3] = {-1,-1,-1};
    struct Linear { unsigned weight; ProjectionTask task; };
    std::vector<Linear> projections; // Q, K, V, O, optional Gate, Up, Down
    unsigned scratch_rows = 0, panel_batch = 0;
    bool overlap = false;
};
BinaryProgram emit_attention(const AttentionProgram&, OperatorMap*);
} // namespace ftlpu::compiler::native
