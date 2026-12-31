#pragma once

#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/mxm/program.hpp"
#include "ftlpu/vxm/program.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ftlpu::software::runtime {

// Logical ticks are zero based. NMX2 admits a descriptor on edge cycle+1,
// NVX1 compares its command start directly to cycle. Keep the encoded last
// edge in the drain guard too. This is a minimum reservation, never proof
// that a resident controller or its SR propagation has finished.
template<class Visit>
void visit_native_issue_windows(const BinaryProgram& program, Visit visit)
{
    for (const auto& image : program.native_compute_images) {
        const auto reserve = [&](const char* name, std::uint64_t start, std::uint64_t count,
                                 std::uint64_t interval, unsigned edgeOffset) {
            if (start < edgeOffset || !count || !interval ||
                count - 1 > (std::numeric_limits<std::uint64_t>::max() - start) / interval)
                throw std::invalid_argument("invalid native run at common stop");
            visit(name, image.unit, start - edgeOffset, start + (count - 1) * interval);
        };
        switch (image.kind) {
        case NativeComputeImage::Kind::Mxm: {
            const auto mxm = decode_mxm_program_image(image.words);
            for (const auto& run : mxm.program.runs)
                for (unsigned j = 0; j < run.outer_count; ++j)
                    reserve("NMX2", run.start + std::uint64_t(j) * run.outer_interval,
                            mxm_inner_count(run, mxm.rows), run.interval, 1);
            break;
        }
        case NativeComputeImage::Kind::Vxm: {
            const auto [vxm, rows] = decode_vxm_program_image(image.words);
            for (const auto& run : vxm.runs) {
                const auto& cmd = run.command.resident;
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
                if (run.command.groups) {
                    const auto count = cmd.count * (run.per_token ? rows : 1u);
                    const auto &g = *run.command.groups;
                    visit(g.wave ? "NVX3" : "NVX3-broadcast", image.unit, std::uint64_t(run.start),
                          std::uint64_t(run.start) + VxmGroupTiming::last(g, count, cmd.interval));
                    continue;
                }
#endif
                if (run.command.columns) {
                    // The common drain guard already includes superlane skew.
                    // The final execute pulse may precede the last ALU by
                    // many hops. Reserve through the last result on SL0.
                    const auto count = cmd.count * (run.per_token ? rows : 1u);
                    const auto last = std::uint64_t(run.start) +
                        vxm_column_last_result(*run.command.columns, count, cmd.interval);
                    visit("NVX2", image.unit, std::uint64_t(run.start), last);
                    continue;
                }
#endif
                reserve("NVX1", run.start, std::uint64_t(cmd.count) * (run.per_token ? rows : 1),
                        cmd.interval, 0);
            }
            break;
        }
        default:
            throw std::invalid_argument("unknown native program at common stop");
        }
    }
}

inline std::uint64_t first_native_issue(const BinaryProgram& program)
{
    auto first = std::numeric_limits<std::uint64_t>::max();
    visit_native_issue_windows(program, [&](const char*, auto, auto begin, auto) {
        first = std::min(first, begin);
    });
    return first;
}

// Inter-invocation lookahead still requires a page before any native issue.
inline bool native_prefix_covers_pages(const BinaryProgram& program)
{
    const auto first = first_native_issue(program);
    return std::ranges::all_of(program.weight_page_uses, [&](const auto& use) {
        return use.ready_cycle <= first;
    });
}

inline std::uint64_t common_compute_drain_guard(const ExecutableHardwareConfig& h)
{
    return static_cast<std::uint64_t>(h.system_register_columns)
        + h.mem_boundary_register_columns + h.mxm_pipeline_rows + h.tile_rows
        + std::max({h.mem_to_sxm_latency, h.mem_to_mxm_latency,
            h.mxm0_accumulator_latency, h.mxm1_accumulator_latency,
            h.accumulator_to_vxm_latency, h.accumulator_read_to_vxm_latency,
            h.swiglu_write_latency, h.qk_iw_to_compute_latency,
            h.vxm_weight_to_iw_latency});
}

// Repeated uses of a binding may have different drained ingress windows.
// Resolve the same instance in the compiler, transport linker and loader.
inline const BinaryTimeline* common_page_window(const BinaryProgram& program,
                                                const BinaryWeightPageUse& use)
{
    const auto name = "c2c.window.binding:" + std::to_string(use.binding_index)
        + ".page:" + std::to_string(use.page_index);
    const BinaryTimeline* selected = nullptr;
    for (const auto& candidate : program.timelines)
        if (candidate.name == name && candidate.end_cycle <= use.ready_cycle &&
            (!selected || candidate.end_cycle > selected->end_cycle))
            selected = &candidate;
    return selected;
}

inline bool timed_vector_program(std::string_view kind)
{
    return kind == "NVX2" || kind == "NVX3";
}

// The one-edge window encodes a HOLD before the next logical issue, not
// a drained ingress. Recognize only a complete experimental page table.
// The compiler asks this question before setting transport_overlap_protocol.
inline bool frozen_page_program(const BinaryProgram& program)
{
#if defined(FTLPU_EXPERIMENTAL_PAGE_HOLD) && defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS)
    if (!program.common_barrier_protocol || program.weight_page_uses.empty())
        return false;
    for (const auto& w : program.timelines)
        if (w.name.starts_with("c2c.window.binding:") &&
            (w.end_cycle <= w.start_cycle || w.end_cycle - w.start_cycle != 1))
            return false;
    for (const auto& use : program.weight_page_uses)
        if (!use.runtime_prefetch || !common_page_window(program, use)) return false;
    bool mxm = false, timed = false, broadcast = false;
    visit_native_issue_windows(program, [&](std::string_view kind, auto, auto, auto) {
        mxm |= kind == "NMX2";
        timed |= timed_vector_program(kind);
        broadcast |= kind == "NVX3-broadcast";
    });
    return mxm && timed && !broadcast;
#else
    (void)program;
    return false;
#endif
}

// A stop inside a multi-page task must be a declared page rendezvous. Each
// NMX2 descriptor owns its entire admission-to-last-issue span, including
// repeat gaps. NVX1 backpressure has no such fixed end. A mixed task
// qualifies for this legacy proof only when every use precedes the first NVX1
// command. The MEM/SR calendar and actual drain checks still apply.
inline std::optional<std::set<std::uint64_t>> drained_mxm_page_stops(const BinaryProgram& program)
{
    if (!std::ranges::any_of(program.native_compute_images, [](const auto& image) {
            return image.kind == NativeComputeImage::Kind::Mxm;
        })) return std::nullopt;
    const auto guard = common_compute_drain_guard(program.hardware);
    std::set<std::uint64_t> stops;
    for (const auto& use : program.weight_page_uses) {
        const auto* window = common_page_window(program, use);
        if (!window || window->start_cycle >= window->end_cycle ||
            window->end_cycle - window->start_cycle < guard ||
            window->end_cycle >= program.max_cycle) return std::nullopt;
        stops.insert(window->end_cycle);
    }
    bool valid = true;
    auto first_vector = std::numeric_limits<std::uint64_t>::max();
    visit_native_issue_windows(program, [&](const char* kind, auto, auto begin, auto last) {
        if (std::string_view(kind) != "NMX2") {
            first_vector = std::min(first_vector, begin);
            return;
        }
        const auto stop = stops.upper_bound(begin);
        if (stop != stops.end() && last >= *stop - guard) valid = false;
    });
    if (!valid || std::ranges::any_of(program.weight_page_uses, [&](const auto& use) {
            return use.ready_cycle >= first_vector;
        })) return std::nullopt;
    return stops;
}

// The value is the earliest possible launch, before the MEM/SR lease.
// C -> C means a serial transfer. Only an actual, checked barrier may
// separate an untimed NVX1 domain from a later overlap interval.
using MixedPageFloors = std::map<std::uint64_t, std::uint64_t>;

inline MixedPageFloors mixed_page_floors(const BinaryProgram& program)
{
    if (!program.common_barrier_protocol || program.weight_page_uses.empty() ||
        program.max_cycle > std::numeric_limits<std::uint32_t>::max()) return {};
    const auto guard = common_compute_drain_guard(program.hardware);
    if (!guard) return {};
    const bool frozen = frozen_page_program(program);
    MixedPageFloors floors;
    for (const auto& use : program.weight_page_uses) {
        // A startup load is not an executed barrier. Do not infer a cut
        // for a use which the linker may move outside the compute image.
        if (!use.runtime_prefetch || use.ready_cycle >= program.max_cycle) return {};
        const auto* window = common_page_window(program, use);
        if (!window || window->start_cycle >= window->end_cycle ||
            (!frozen && window->end_cycle - window->start_cycle < guard)) return {};
        auto& ready = floors[window->end_cycle];
        ready = std::max(ready, use.ready_cycle);
    }
    if (floors.size() < 2 && !frozen) return {};
    bool valid = true, mxm = false;
    // NVX2 and independent NVX3 validate all slots and fixed issue times, including the
    // last result. It neither waits for data nor retries a failed read.
    // NVX1 can stall, so its presence still serializes the entire epoch.
    // Both kinds must respect the guard and stop-to-ready exclusion.
    std::set<std::uint64_t> vectors, untimed;
    bool timedColumns=false;
    visit_native_issue_windows(program, [&](const char* kind, auto, auto begin, auto last) {
        if (std::string_view(kind) == "NVX1" || std::string_view(kind) == "NVX3-broadcast") {
            vectors.insert(begin);
            untimed.insert(begin);
        } else if (timed_vector_program(kind)) {
            vectors.insert(begin);
            timedColumns=true;
        } else mxm = true;
        // Includes all repeats, even an apparently idle gap inside a run.
        const auto next = floors.upper_bound(begin);
        if (next == floors.end()) return;
        // Only deterministic NMX2 descriptors may straddle a held edge.
        // Keep the binary's all-superlane vector exclusion and the legacy
        // backpressure guard for NVX1, including very early first stops.
        if (frozen && std::string_view(kind) == "NMX2") return;
        const auto tail = frozen && timed_vector_program(kind)
            ? std::uint64_t(program.hardware.tile_rows) : guard;
        if (next->first <= tail || last >= next->first - tail) valid = false;
    });
    if (!valid || !mxm || vectors.empty()) return {};
    // A backpressured legacy vector run cannot be proven idle from its
    // issue count. It may only appear after the entire frozen domain.
    if (frozen && !untimed.empty() && *untimed.begin() <= floors.rbegin()->first)
        return {};
    std::uint64_t previous = 0;
    bool serial = false, early = false;
    for (auto& [stop, ready] : floors) {
        // An interior admission exactly at C, or between C and the final
        // same-C consumer, is not the legacy prefix equality case.
        const auto next = vectors.lower_bound(stop);
        if (next != vectors.end() && *next <= ready) return {};
        const auto first = untimed.lower_bound(previous);
        if (first != untimed.end() && *first < stop) {
            ready = stop;
            serial = true;
        } else {
            ready = previous ? previous + 1 : 0;
            early = true;
        }
        previous = stop;
    }
    return (frozen || (early && (serial || timedColumns))) ? floors : MixedPageFloors{};
}

inline bool native_page_overlap_supported(const BinaryProgram& program)
{
    if (frozen_page_program(program)) return !mixed_page_floors(program).empty();
    return native_prefix_covers_pages(program) || drained_mxm_page_stops(program).has_value()
        || !mixed_page_floors(program).empty();
}

} // namespace ftlpu::software::runtime
