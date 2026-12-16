#pragma once

#include <cstddef>
#include <vector>

namespace ftlpu::software::runtime {

// Sidecar only. A run index addresses the vector in one native program,
// not a PC in an ICU memory image. Starts are launch-relative cycles.
struct OperatorTile {
    unsigned m{}, n{}, k{};
    unsigned m_begin{}, n_begin{}, k_begin{}, rows{}, columns{}, depth{};
    const char *dtype{"BF16"};
};

struct OperatorRun {
    const char *scope;
    std::size_t block;
    const char *op;
    unsigned panel;
    const char *unit;
    const char *stream;
    std::size_t run;
    unsigned start, count, interval;
    bool per_token;
    OperatorTile tile{};
};

// The PC of a raw macro is its record index in the final physical queue.
// A routing descriptor is identified by descriptor index instead.
struct OperatorBinding {
    const char *scope;
    std::size_t block;
    const char *op;
    unsigned panel;
    const char *resource;
    std::size_t queue, record;
    const char *role;
    std::size_t start{};
    OperatorTile tile{};
    bool weight_bank{};
};
struct OperatorMap {
    std::vector<OperatorRun> runs;
    std::vector<OperatorBinding> bindings;
    void clear() { runs.clear(); bindings.clear(); }
};

struct OperatorContext {
    OperatorMap *map{};
    const char *scope{"block"};
    std::size_t block{};
};

} // namespace ftlpu::software::runtime
