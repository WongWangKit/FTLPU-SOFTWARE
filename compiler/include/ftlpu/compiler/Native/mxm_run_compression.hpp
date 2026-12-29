#pragma once

#include "ftlpu/mxm/program.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <vector>

namespace ftlpu::compiler::matmul {

// Preserve the exact issue calendar. A merged run must be the concatenation
// of consecutive runs on one stream, even when other streams issue in between.
// Prefer the compact 1-D form wherever the two progressions flatten.
inline bool concatenate_mxm_runs(MxmCommandRun& a, const MxmCommandRun& b,
                                 const rtl::Config& config) {
    if (a.outer_count != 1 || b.outer_count != 1 ||
        a.per_token || b.per_token || a.stream != b.stream ||
        a.task_weight_buffer != b.task_weight_buffer || b.start <= a.start ||
        std::uint64_t(a.count) + b.count > 1048576)
        return false;
    const auto interval = a.count == 1 ? b.start - a.start : a.interval;
    if (std::uint64_t(a.start) + std::uint64_t(a.count) * interval != b.start ||
        (b.count > 1 && b.interval != interval))
        return false;

    auto step = a.address_step;
    if (a.stream == MxmStream::Backend) {
        const auto x = rtl::BackendInstruction::decode(a.word, config);
        const auto y = rtl::BackendInstruction::decode(b.word, config);
        if (x.operation != y.operation || x.bf16 != y.bf16) return false;
        if (a.count == 1) step = int(y.address) - int(x.address);
        if (std::int64_t(x.address) + std::int64_t(a.count) * step != y.address ||
            (b.count > 1 && step != b.address_step))
            return false;
    } else if (a.word != b.word) {
        return false;
    }
    a.count += b.count;
    a.interval = interval;
    a.address_step = step;
    return true;
}

// All tiles must have the same inner shape. Compare every tile to the
// first, including buffer parity and address induction at tile boundaries.
inline bool append_mxm_tile(MxmCommandRun& a, const MxmCommandRun& b,
                            const rtl::Config& config) {
    if (a.stream != b.stream || a.per_token || b.per_token || b.outer_count != 1 ||
        a.task_weight_buffer != b.task_weight_buffer || a.start >= b.start ||
        a.count != b.count || a.interval != b.interval || a.address_step != b.address_step ||
        std::uint64_t(a.count) * (a.outer_count + 1) > 1048576)
        return false;
    const auto tile = a.outer_count;
    const auto period = tile == 1 ? b.start - a.start : a.outer_interval;
    if (std::uint64_t(a.start) + std::uint64_t(tile) * period != b.start)
        return false;
    auto step = a.outer_address_step;
    auto toggle = a.outer_buffer_toggle;
    if (a.stream == MxmStream::Backend) {
        const auto x = rtl::BackendInstruction::decode(a.word, config);
        const auto y = rtl::BackendInstruction::decode(b.word, config);
        if (x.operation != y.operation || x.bf16 != y.bf16) return false;
        if (tile == 1) step = int(y.address) - int(x.address);
        if (std::int64_t(x.address) + std::int64_t(tile) * step != y.address)
            return false;
    } else {
        const bool selectable = !a.task_weight_buffer &&
            (a.stream == MxmStream::Compute || a.stream == MxmStream::Load);
        if (tile == 1) toggle = selectable && a.word != b.word;
        const unsigned mask = a.stream == MxmStream::Load ? 2 : 1;
        if ((a.word ^ (toggle && (tile & 1) ? mask : 0u)) != b.word) return false;
    }
    ++a.outer_count;
    a.outer_interval = period;
    a.outer_address_step = step;
    a.outer_buffer_toggle = toggle;
    return true;
}

// The map preserves per-tile provenance when multiple logical tiles share
// a physical descriptor. Keep first-occurrence order for the encoded program.
inline std::vector<std::size_t> compress_mxm_runs(MxmProgram& program) {
    auto& runs = program.runs;
    const auto config = mxm_program_config(program);
    std::vector<std::size_t> owner(runs.size());
    std::iota(owner.begin(), owner.end(), 0);
    std::array<std::vector<std::size_t>, 5> streams;
    if (std::any_of(runs.begin(), runs.end(), [](const auto& r) {
            return r.outer_count != 1 || r.outer_interval || r.outer_address_step || r.outer_buffer_toggle;
        })) {
        // This is a replay of an already materialized program.
        validate_mxm_program(program, 1);
        return owner;
    }
    for (std::size_t i = 0; i < runs.size(); ++i) {
        const auto& r = runs[i];
        if (!r.start || !r.count || r.count > 1048576 || !r.interval ||
            std::uint64_t(r.start) + std::uint64_t(r.count - 1) * r.interval > UINT32_MAX ||
            (r.stream == MxmStream::Backend && r.task_weight_buffer))
            throw std::invalid_argument("invalid MXM run before compression");
        // Do not hide malformed fields by removing a singleton's unused step.
        mxm_run_word(r, 0, false, config);
        mxm_run_word(r, r.count - 1, false, config);
        streams.at(static_cast<unsigned>(r.stream)).push_back(i);
    }
    for (auto& order : streams) {
        std::sort(order.begin(), order.end(), [&](auto a, auto b) {
            return runs[a].start < runs[b].start;
        });
        auto head = runs.size();
        for (auto i : order) {
            auto& r = runs[i];
            if (!r.per_token && r.count == 1) {
                r.address_step = 0;
                r.interval = 1;
            }
            if (head != runs.size()) {
                const auto& prev = runs[head];
                if (prev.start + std::uint64_t(prev.count - 1) * prev.interval >= r.start)
                    throw std::invalid_argument("interleaved native MXM stream runs");
                if (concatenate_mxm_runs(runs[head], r, config)) {
                    owner[i] = head;
                    continue;
                }
            }
            head = i;
        }
    }
    // The two extra words of a 2-D header are paid once per group.
    // A nonzero outer address stride needs one more word. Even two tiles
    // then fit within the old size (singletons were flattened above).
    const auto flat = owner;
    for (const auto& order : streams) {
        auto head = runs.size();
        for (auto i : order) {
            if (flat[i] != i) continue;
            if (head != runs.size() && append_mxm_tile(runs[head], runs[i], config))
                owner[i] = head;
            else
                head = i;
        }
    }
    for (std::size_t i = 0; i < runs.size(); ++i) owner[i] = owner[flat[i]];
    std::vector<std::size_t> index(runs.size());
    std::size_t next = 0;
    for (std::size_t i = 0; i < runs.size(); ++i)
        if (owner[i] == i) {
            index[i] = next;
            runs[next++] = runs[i];
        }
    runs.resize(next);
    for (auto& i : owner) i = index[i];
    return owner;
}

} // namespace ftlpu::compiler::matmul
