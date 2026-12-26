#pragma once

#include "ftlpu/software/runtime/planar_input_batch.hpp"
#if __has_include("ftlpu/c2c/ddr_bank_timing.hpp")
#include "ftlpu/c2c/ddr_bank_timing.hpp"
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <vector>

namespace ftlpu::software::runtime {

// Placement only. The packed bytes, row stride, DMA order and target SRAM
// queues are identical to linear staging. Holes consume no DMA bandwidth.
struct WeightDdrLayout {
    std::vector<std::uint64_t> addresses;
    std::uint64_t end{};
};

template<class Config>
inline bool uses_banked_ddr(const Config& config) {
    if constexpr (requires { config.bank_timing; }) return config.bank_timing;
    return false;
}

enum class DdrWavePattern { Spread, Stagger, Compact };

template<class Segment>
inline std::optional<WeightDdrLayout> spread_ddr_wave(
    std::uint64_t start, std::span<const Segment> segments,
    std::size_t availableLanes, DdrWavePattern pattern = DdrWavePattern::Spread)
{
#if __has_include("ftlpu/c2c/ddr_bank_timing.hpp")
    using Timing = DdrBankTiming;
    constexpr std::uint64_t word = hw::kPhysicalVectorBytes;
    constexpr std::uint64_t stripe = Timing::stripe_bytes;
    constexpr std::uint64_t group = Timing::channels * Timing::row_bytes;
    constexpr auto banks = Timing::banks;
    constexpr auto lanes = banks / Timing::channels;
    static_assert(Timing::channels == hw::kHemispheres && banks % Timing::channels == 0);
    // Only an entire balanced wave with a distinct queue per lane. Keep
    // other word geometries and unaligned external arenas on the old path.
    if (word <= stripe || word > 2 * stripe || start % word ||
        availableLanes < lanes || segments.size() != banks ||
        !segments.front().vector_count) return std::nullopt;

    std::array<std::array<bool, hw::kMemSliceColumns>, hw::kHemispheres> seen{};
    std::array<std::size_t, hw::kHemispheres> count{};
    std::array<std::size_t, banks> byLane{};
    std::uint64_t payload = 0, longest = 0;
    for (std::size_t i = 0; i < segments.size(); ++i) {
        const auto& s = segments[i];
        const auto side = static_cast<std::size_t>(s.hemisphere);
        if (side >= seen.size() || s.slice >= hw::kMemSliceColumns || !s.vector_count ||
            seen[side][s.slice] || count[side] == lanes)
            return std::nullopt;
        seen[side][s.slice] = true;
        byLane[side * lanes + count[side]++] = i;
        payload += word * s.vector_count;
        longest = std::max(longest, word * s.vector_count);
    }

    const auto step = (longest + (Timing::channels - 1) * stripe + group - 1) / group;
    const auto period = banks / std::gcd(step, std::uint64_t(banks));
    constexpr auto pair = Timing::channels * stripe;
    const bool compact = pattern == DdrWavePattern::Compact;
    const bool stagger = pattern == DdrWavePattern::Stagger;
    if (compact && longest % pair) return std::nullopt;
    const auto alignTo = compact ? pair : group;
    const auto alignment = (alignTo - start % alignTo) % alignTo;
    WeightDdrLayout result;
    result.addresses.resize(banks);
    std::uint64_t span = 0;
    for (std::size_t i = 0; i < banks; ++i) {
        // Traverse one residue class at a time. An even step alone would
        // revisit a bank before all lanes have been placed.
        const auto slot = i * step + i / period;
        const auto rank = compact ? i : slot % banks;
        // Earlier DMA lanes can reach a row change while the later lanes
        // are still consuming the previous row. Stagger by whole channel
        // pairs so that the first stripe stays local to each hemisphere.
        const auto phase = stagger ? (lanes - 1 - rank % lanes) * Timing::channels * stripe : 0;
        const auto offset = alignment + (compact ? i * longest : slot * group)
            + (rank / lanes) * stripe + phase;
        if (offset < span) return std::nullopt;
        result.addresses[byLane[rank]] = offset;
        span = offset + word * segments[byLane[rank]].vector_count;
    }
    span += (word - span % word) % word;
    // Bound arena overhead to 1/8 of useful bytes. If the extra space
    // cannot be represented, the caller still checks the linear extent.
    if (span - payload > payload / 8 ||
        span > std::numeric_limits<std::uint64_t>::max() - start)
        return std::nullopt;
    for (auto& address : result.addresses) address += start;
    result.end = start + span;
    return result;
#else
    (void)start; (void)segments; (void)availableLanes; (void)pattern;
    return std::nullopt;
#endif
}

inline std::optional<WeightDdrLayout> spread_weight_segments(
    std::uint64_t start, std::span<const PackedWeightSegment> segments,
    std::size_t availableLanes)
{
    for (const auto& s : segments)
        if (s.vector_count != segments.front().vector_count) return std::nullopt;
    // On the shallow DMA FIFO, one equal-sized wave runs out of credits
    // before the first return. Start each lane at the same row offset in
    // its own bank, retaining the opposite channel phase on the other side.
    if constexpr (hw::config::kDmaFifoDepthVectors != 16) {
        if (auto p = spread_ddr_wave(start, segments, availableLanes, DdrWavePattern::Stagger))
            return p;
    }
    return spread_ddr_wave(start, segments, availableLanes);
}

// In a single planar input wave each RX packet covers one or more adjacent
// host fragments. Rebase them together, before staging any host bytes. With
// multiple waves the fragments need not be in packet order.
inline std::optional<WeightDdrLayout> spread_planar_input_wave(
    std::uint64_t start, PlanarInputBatch& batch, std::size_t availableLanes)
{
    constexpr std::uint64_t word = hw::kPhysicalVectorBytes;
    if (batch.pages.size() != 1 ||
        batch.bytes > std::numeric_limits<std::uint64_t>::max() - start)
        return std::nullopt;
    auto& page = batch.pages.front();
    const auto wave = spread_ddr_wave<C2cWeightSegment>(start, page.segments, availableLanes);
    if (!wave) return std::nullopt;

    WeightDdrLayout fragments;
    fragments.addresses.reserve(batch.fragments.size());
    fragments.end = wave->end;
    std::uint64_t consumed = 0;
    for (std::size_t i = 0; i < page.segments.size(); ++i) {
        const auto& s = page.segments[i];
        const auto bytes = word * s.vector_count;
        if (s.ddr4_address != start + consumed || bytes > batch.bytes - consumed ||
            s.bank != page.bank || s.mem_row_stride != 1 || s.ddr_vector_stride != word ||
            s.row_index.address || s.row_index.row_limit)
            return std::nullopt;
        for (std::uint64_t offset = 0; offset < bytes;) {
            const auto j = fragments.addresses.size();
            if (j == batch.fragments.size()) return std::nullopt;
            const auto size = batch.fragments[j].size();
            if (!size || size % word || size > bytes - offset) return std::nullopt;
            fragments.addresses.push_back(wave->addresses[i] + offset);
            offset += size;
        }
        consumed += bytes;
    }
    if (consumed != batch.bytes || fragments.addresses.size() != batch.fragments.size())
        return std::nullopt;
    for (std::size_t i = 0; i < page.segments.size(); ++i)
        page.segments[i].ddr4_address = wave->addresses[i];
    return fragments;
}

inline WeightDdrLayout plan_weight_ddr(std::uint64_t start,
    std::span<const PackedWeightSegment> segments, const BinaryBinding& binding,
    bool spread, std::size_t lanes)
{
    if (spread && binding.role == "weight" && binding.element_type == BindingElementType::I8) {
        if (auto layout = spread_weight_segments(start, segments, lanes))
            return std::move(*layout);
        if (!segments.empty() && std::ranges::all_of(segments, [&](const auto& s) {
                     return s.vector_count == segments.front().vector_count;
                 })) {
            // A short page can exceed the padding budget for 16 banks.
            // A single stripe between hemispheres still balances channels.
            if (auto p = spread_ddr_wave(start, segments, lanes, DdrWavePattern::Compact))
                return std::move(*p);
        }
    }
    WeightDdrLayout result;
    result.end = checked_c2c_image_end(start, segments);
    result.addresses.reserve(segments.size());
    for (const auto& segment : segments) {
        result.addresses.push_back(start);
        start += std::uint64_t(segment.vector_count) * hw::kPhysicalVectorBytes;
    }
    return result;
}

// Diagnostic downloads only. Pick independent queue heads for each drain
// batch, longest backlog first. The original segment index selects the
// unpack offset, and the batch number prevents a second read of one queue.
template<class QueueOf>
inline void balance_diagnostic_bursts(std::vector<std::size_t>& indices,
    std::span<std::size_t> rounds, std::size_t lanes, QueueOf queueOf)
{
    if (lanes < 2 || indices.size() <= lanes) return;
    struct Queue {
        std::vector<std::size_t> bursts;
        std::size_t head{};
        std::size_t remaining() const { return bursts.size() - head; }
    };
    std::map<std::size_t, Queue> queues;
    for (auto index : indices) queues[queueOf(index)].bursts.push_back(index);
    if (queues.size() <= lanes) return;
    std::vector<Queue*> order;
    for (auto& [id, queue] : queues) order.push_back(&queue);
    std::size_t out = 0;
    for (std::size_t round = 0; out < indices.size(); ++round) {
        std::stable_sort(order.begin(), order.end(), [](auto a, auto b) {
            return a->remaining() > b->remaining();
        });
        for (std::size_t lane = 0; lane < lanes && order[lane]->remaining(); ++lane) {
            auto& queue = *order[lane];
            const auto index = queue.bursts[queue.head++];
            indices[out++] = index;
            rounds[index] = round;
        }
    }
}

} // namespace ftlpu::software::runtime
