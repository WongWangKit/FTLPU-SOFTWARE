#pragma once

#include "ftlpu/software/runtime/c2c_weight_pager.hpp"
#include "ftlpu/software/runtime/c2c_packet_routes.hpp"
#include "ftlpu/software/runtime/weight_page_builder.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace ftlpu::software::runtime {

// Keep the next free address representable, even when the final vector
// itself would fit at the top of DDR. Check the entire image before writing.
inline std::uint64_t checked_c2c_image_end(
    std::uint64_t start, std::span<const PackedWeightSegment> segments)
{
    for (const auto& segment : segments) {
        const auto count = std::uint64_t(segment.vector_count);
        if (count > (std::numeric_limits<std::uint64_t>::max() - start) /
                        hw::kPhysicalVectorBytes)
            throw std::overflow_error("C2C staging address overflow");
        start += count * hw::kPhysicalVectorBytes;
    }
    return start;
}

// Standalone uploads may contain more MEM queues than encodable RX lanes.
// The pager assigns lanes again. Preserve the SR base of the configured
// fabric and let independent queues share only its encodable prefix.
inline std::size_t configure_host_input_routes(C2cWeightPage& page, std::size_t configured)
{
    if (!configured || configured > hw::kWestStreams ||
        configured > hw::kC2cStreamsPerDirection || !page.fabric_streams.empty())
        throw std::logic_error("invalid host input fabric");
    const auto count = encodableC2cRoutes(configured);
    if (!count) throw std::logic_error("no encodable C2C input lane");
    if (AxiProfile::distributed || count < configured)
        for (std::size_t lane = 0; lane < count; ++lane)
            page.fabric_streams.push_back(static_cast<std::uint16_t>(
                c2cDataStream(lane, hw::kWestStreams - configured + lane)));
    return count;
}

// Only the temporary DDR layout changes. Each span points into an existing
// packed host image, which must outlive submission. No SRAM padding is sent.
struct PlanarInputBatch {
    std::vector<C2cWeightPage> pages;
    std::vector<std::span<const std::uint8_t>> fragments;
    std::uint64_t bytes{};
};

// Each page drains at its slowest receiver. Within one validated immutable
// bank, fill lanes with long runs first. Leave DDR fragments and the address
// of each transfer untouched. Separate runs of one MEM queue stay on
// different pages, even when that leaves a shorter wave underfilled.
inline void balance_planar_input_waves(std::vector<C2cWeightPage>& pages,
                                       std::size_t lanes)
{
    if (pages.size() < 2 || !lanes) return;
    const auto cost = [](const auto& sequence) {
        std::uint64_t sum = 0;
        for (const auto& page : sequence) {
            std::uint32_t peak = 0;
            for (const auto& s : page.segments)
                peak = std::max(peak, s.vector_count);
            // A short queue already fits in the initial credits. Do not
            // perturb its DDR access order to save a few vectors.
            constexpr std::uint64_t depth = hw::config::kDmaFifoDepthVectors;
            static_assert(depth > 0);
            sum += (std::uint64_t(peak) + depth - 1) / depth;
        }
        return sum;
    };
    std::vector<C2cWeightSegment> work;
    for (const auto& page : pages) {
        if (page.bank != pages.front().bank || page.layer || page.fabric_stream_base ||
            !page.fabric_streams.empty()) return;
        work.insert(work.end(), page.segments.begin(), page.segments.end());
    }
    std::ranges::stable_sort(work, std::ranges::greater{}, &C2cWeightSegment::vector_count);
    std::vector<C2cWeightPage> candidate;
    for (auto& s : work) {
        auto p = std::ranges::find_if(candidate, [&](const auto& page) {
            std::size_t count = 0;
            for (const auto& other : page.segments) {
                if (other.hemisphere != s.hemisphere) continue;
                if (other.slice == s.slice || ++count >= lanes) return false;
            }
            return true;
        });
        if (p == candidate.end()) {
            if (candidate.size() == pages.size()) return;
            candidate.emplace_back().bank = s.bank;
            p = std::prev(candidate.end());
        }
        const auto count = std::ranges::count(p->segments, s.hemisphere, &C2cWeightSegment::hemisphere);
        s.stream = static_cast<std::uint16_t>(count);
        p->segments.push_back(s);
    }
    if (cost(candidate) < cost(pages)) pages = std::move(candidate);
}

// One descriptor per physical MEM queue per page. Adjacent row ranges share
// a descriptor, holes start another page. Refuse aliases before touching DDR.
inline std::optional<PlanarInputBatch> plan_planar_input_batch(
    std::span<const PackedWeightImage> images, std::uint16_t bank,
    const ExecutableHardwareConfig& hardware, std::uint64_t ddr, bool allowWaves = false,
    bool balance = false)
{
    const auto lanes = encodableC2cRoutes(hardware.c2c_streams_per_direction);
    if (images.size() < 2 || bank >= hardware.banks_per_slice || !lanes ||
        hardware.c2c_streams_per_direction > hw::kC2cStreamsPerDirection)
        return std::nullopt;
    struct Part {
        PackedWeightSegment segment;
        std::span<const std::uint8_t> bytes;
    };
    auto next = ddr;
    for (const auto& image : images)
        next = checked_c2c_image_end(next, image.segments);
    std::vector<Part> parts;
    for (const auto& image : images) {
        if (image.segments.empty()) return std::nullopt;
        for (const auto& s : image.segments) {
            const auto size = std::uint64_t(s.vector_count) * hw::kPhysicalVectorBytes;
            if (!size || s.hemisphere >= hardware.hemispheres || s.hemisphere >= hw::kHemispheres ||
                s.slice >= hardware.slices_per_hemisphere || s.slice >= hw::kMemSliceColumns ||
                std::uint64_t(s.base_row) + s.vector_count > hardware.sram_depth_rows ||
                s.byte_offset > image.data.size() || size > image.data.size() - s.byte_offset)
                return std::nullopt;
            parts.push_back({s, std::span<const std::uint8_t>(image.data).subspan(s.byte_offset, size)});
        }
    }
    std::ranges::sort(parts, {}, [](const Part& p) {
        return std::tuple{p.segment.hemisphere, p.segment.slice, p.segment.base_row};
    });
    PlanarInputBatch result;
    std::array<std::size_t, hw::kHemispheres> used{};
    // When all RX lanes of one side are occupied, start another
    // submitted page after its last hole. Never issue two MEM queues
    // on the same lane in a page. DDR fragments retain physical order.
    std::array<std::size_t, hw::kHemispheres> first{}, nextWave{};
    std::size_t wave = 0;
    const PackedWeightSegment* previous = nullptr;
    for (const auto& part : parts) {
        const auto& s = part.segment;
        const bool same = previous && previous->hemisphere == s.hemisphere && previous->slice == s.slice;
        const auto end = same ? previous->base_row + previous->vector_count : 0;
        if (s.base_row < end)
            return std::nullopt;
        if (same && s.base_row == end) {
            result.pages[wave].segments.back().vector_count += s.vector_count;
        } else {
            if (same) ++wave;
            else {
                const auto side = s.hemisphere;
                if (used[side] == lanes) {
                    if (!allowWaves) return std::nullopt;
                    first[side] = nextWave[side];
                    used[side] = 0;
                }
                wave = first[side];
                ++used[side];
            }
            nextWave[s.hemisphere] = std::max(nextWave[s.hemisphere], wave + 1);
            if (wave == result.pages.size()) {
                result.pages.emplace_back();
                result.pages.back().bank = bank;
            }
            result.pages[wave].segments.push_back({static_cast<Hemisphere>(s.hemisphere), s.slice,
                bank, s.base_row, static_cast<std::uint16_t>(used[s.hemisphere]-1), ddr, s.vector_count});
        }
        result.fragments.push_back(part.bytes);
        ddr += part.bytes.size();
        result.bytes += part.bytes.size();
        previous = &s;
    }
    if (allowWaves && balance) balance_planar_input_waves(result.pages, lanes);
    if (result.pages.size() >= images.size()) return std::nullopt;
    // Each active DMA queue ends with one completion SYNC. Each page
    // is submitted and drained separately, with at most one packet per RX.
    for (const auto& page : result.pages) {
        std::array<std::size_t, hw::kHemispheres> packets{};
        for (const auto& segment : page.segments) {
            const auto count = ++packets[static_cast<std::size_t>(segment.hemisphere)];
            if (count * C2cDmaIcuPacket::kWordCount + 1 > hw::kIcuC2cImemDepth)
                return std::nullopt;
        }
    }
    return result;
}

// Only immutable, unit-stride DMA addresses produced by resolve_ddr_input.
// Host fragments are already packed in a different DDR arena. Validate all
// destinations together before moving a single host transfer past a load.
struct ColumnLoad {
    std::uint32_t binding;
    PackedWeightSegment target;
    std::uint64_t address;
};

inline std::optional<std::vector<C2cWeightPage>> plan_column_loads(
    std::span<const ColumnLoad> loads, const PlanarInputBatch& host,
    std::uint16_t bank, const ExecutableHardwareConfig& hardware,
    std::uint64_t firstFree, std::size_t maxPages)
{
    if (loads.empty()) return std::vector<C2cWeightPage>{};
    const auto lanes = encodableC2cRoutes(hardware.c2c_streams_per_direction);
    if (!lanes || bank >= hardware.banks_per_slice ||
        hardware.c2c_streams_per_direction > hw::kC2cStreamsPerDirection)
        return std::nullopt;
    struct Span {
        std::size_t side, slice;
        std::uint64_t start, end;
    };
    std::vector<Span> targets;
    for (const auto& page : host.pages) {
        for (const auto& s : page.segments) {
            if (s.bank != bank || s.mem_row_stride != 1) return std::nullopt;
            targets.push_back({static_cast<std::size_t>(s.hemisphere), s.slice, s.base_row,
                               std::uint64_t(s.base_row) + s.vector_count});
        }
    }
    std::vector<C2cWeightPage> pages;
    for (const auto& load : loads) {
        const auto& s = load.target;
        if (s.hemisphere >= hw::kHemispheres || s.hemisphere >= hardware.hemispheres ||
            s.slice >= hw::kMemSliceColumns || s.slice >= hardware.slices_per_hemisphere ||
            !s.vector_count || std::uint64_t(s.base_row) + s.vector_count > hardware.sram_depth_rows ||
            load.address > firstFree ||
            s.vector_count > (firstFree - load.address) / hw::kPhysicalVectorBytes)
            return std::nullopt;
        targets.push_back({s.hemisphere, s.slice, s.base_row, std::uint64_t(s.base_row) + s.vector_count});
        const auto side = static_cast<Hemisphere>(s.hemisphere);
        // Use one descriptor per receiving MEM queue and one lane per
        // descriptor. Never interleave two contiguous macros on one queue.
        const auto fits = [&](const auto& page) {
            std::size_t n = 0;
            for (const auto& prior : page.segments) {
                if (prior.hemisphere != side) continue;
                if (prior.slice == s.slice) return false;
                ++n;
            }
            return n < lanes && (n + 1)*C2cDmaIcuPacket::kWordCount + 1 <= hw::kIcuC2cImemDepth;
        };
        auto p = std::ranges::find_if(pages, fits);
        if (p == pages.end()) {
            if (pages.size() >= maxPages) return std::nullopt;
            pages.emplace_back();
            p = std::prev(pages.end());
            p->bank = bank;
            configure_host_input_routes(*p, hardware.c2c_streams_per_direction);
            if (!fits(*p)) return std::nullopt;
        }
        const auto lane = std::ranges::count(p->segments, side, &C2cWeightSegment::hemisphere);
        p->segments.push_back({side, s.slice, bank, s.base_row, static_cast<std::uint16_t>(lane),
                               load.address, s.vector_count});
    }
    std::ranges::sort(targets, {}, [](const auto& t) { return std::tuple{t.side, t.slice, t.start}; });
    for (std::size_t i = 1; i < targets.size(); ++i) {
        const auto& a = targets[i-1];
        const auto& b = targets[i];
        if (a.side == b.side && a.slice == b.slice && a.end > b.start)
            return std::nullopt;
    }
    return pages;
}

} // namespace ftlpu::software::runtime
