#pragma once

#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/mxm/program.hpp"
#include "ftlpu/vxm/program.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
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
                reserve("NMX2", run.start, std::uint64_t(run.count) * (run.per_token ? mxm.rows : 1),
                        run.interval, 1);
            break;
        }
        case NativeComputeImage::Kind::Vxm: {
            const auto [vxm, rows] = decode_vxm_program_image(image.words);
            for (const auto& run : vxm.runs) {
                const auto& cmd = run.command.resident;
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

// A stop inside a multi-page task must be a declared page rendezvous. Each
// NMX2 descriptor owns its entire admission-to-last-issue span, including
// repeat gaps. NVX1 backpressure has no such fixed end. A mixed task
// qualifies for interior stops only when every use precedes the first NVX1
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
        if (std::string_view(kind) == "NVX1") {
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

inline bool native_page_overlap_supported(const BinaryProgram& program)
{
    return native_prefix_covers_pages(program) || drained_mxm_page_stops(program).has_value();
}

} // namespace ftlpu::software::runtime
