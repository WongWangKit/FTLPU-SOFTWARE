#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <tuple>

namespace ftlpu::compiler::schedule {

// One stage of a two-bank page pipeline. These estimates rank placements
// only. Neither a DMA start nor an RX lease is authorized by this clock.
struct HoldPageTraffic {
    using I = std::int64_t;
    I window;       // previous HOLD to this HOLD
    I service;      // transfer with the receiver available
    I refill;       // transfer still needed after the input FIFOs fill
    I drain;        // final on-chip flight
    // Bound new DMA lead to one credit window of complete wire cycles.
    static I prefill(I credits, I bytes, I clockMHz, I peakMBps) {
        return credits>0 && bytes>0 && clockMHz>0 && peakMBps>0
             ? credits*bytes*clockMHz/peakMBps : 0;
    }
    // Compare exposed service at a shared stop with that of two stops.
    // Crediting the entire old window also charges a split for a suffix
    // that could have moved behind the rendezvous (e.g. FIFO captures).
    // A cycle of that suffix can hide a transfer or shorten the schedule,
    // but cannot do both. Retain the shared stop on a tie.
    static I splitGain(I service, I window, I sharedWindow, I compaction) {
        if (service <= 0 || window < 0 || sharedWindow < 0 || compaction < 0)
            return 0;
        return std::min(service, window) - std::min(service, sharedWindow) - compaction;
    }
    static bool canAdvance(I width, I service, I followingWidth,
                           I followingService, I lead, I guard) {
        return lead > 0 && service > 0 && guard >= 0 &&
               width >= service + guard + lead && followingService > followingWidth;
    }
    // A staged request consumes FIFO credits per destination lane. Price
    // full service and the unbuffered suffix with the same DDR curve.
    template<class Transfer>
    static HoldPageTraffic striped(I window, I rows, I credits, I flight, Transfer cycles) {
        return {window, cycles(rows), rows > credits ? cycles(rows-credits) : 0, flight};
    }
    I exposed(I rx) const { return std::max<I>(0, lateness(rx)); }
    I ready(I rx) const {
        return std::max(service, rx + refill) + drain;
    }
    I lateness(I rx) const { return ready(rx) - window; }
};

// A physical receive wave shares reverse streams with native operations
// and MEM queues with reads/writes to either side of the destination.
// All edges are relative to the DMA opening, in exclusive cycles. This is
// a cost model, never a replacement for the decoded ICU overlap proof.
struct HoldPageResources {
    using I = HoldPageTraffic::I;
    using Mask = std::uint32_t;
    static constexpr unsigned capacity = 32;
    unsigned streams, lanes;
    Mask native = 0;
    I queues = 0;
    std::array<I, capacity> releases{};

    void use(Mask mask, I until) {
        for (unsigned i=0; i<capacity; ++i)
            if (mask & (Mask(1)<<i)) releases[i] = std::max(releases[i], until);
    }
    void usePort(I lastIssue, I tileRows, bool delay3) {
        queues = std::max(queues, lastIssue + 1 + (delay3 ? 3 : 1)*(tileRows-1));
    }
    std::optional<I> receipt() const {
        if (!lanes || streams > capacity || lanes > streams) return std::nullopt;
        std::array<I, capacity> free{};
        unsigned count = 0;
        for (unsigned i=0; i<streams; ++i)
            if (!(native & (Mask(1)<<i))) free[count++] = releases[i];
        if (count < lanes) return std::nullopt;
        std::nth_element(free.begin(), free.begin()+lanes-1, free.begin()+count);
        return std::max(queues, free[lanes-1]);
    }
};

struct HoldPagePair {
    HoldPageTraffic first, second;
    using I = HoldPageTraffic::I;
    // The independent window ends at the first train's retirement,
    // not at the old cut: later compaction can reclaim the remaining gap.
    std::optional<I> openingGain(const HoldPageResources& shared,
                                 const HoldPageResources& independent,
                                 I retirement, I guard, I compaction) const {
        const auto a = shared.receipt(), b = independent.receipt();
        if (!a || !b || retirement <= 0 || guard < 0 || compaction < 0 ||
            first.service <= 0 || second.service <= 0) return std::nullopt;
        const I slack = std::max<I>(0, first.window - *a -
                                     std::min(first.refill, second.refill));
        const I begin = std::max(*b, independent.queues + guard);
        const I usable = std::max<I>(0, std::min(second.window, retirement) - begin);
        return HoldPageTraffic::splitGain(second.service, usable, slack, compaction);
    }
    // Unhidden cycles are paid at each individual stop. Slack does not
    // carry across a stop. On ties retain margin against DDR phase jitter.
    auto score(I a, I b) const {
        const I x = first.lateness(a), y = second.lateness(b);
        return std::tuple{first.exposed(a) + second.exposed(b), std::max(x,y)};
    }
    bool improves(I oldA, I oldB, I newA, I newB) const {
        return first.lateness(oldA)>0 && second.lateness(oldB)<0 &&
               newA<oldA && newB>=oldB && second.lateness(newB)<=0 &&
               std::get<0>(score(newA,newB)) < std::get<0>(score(oldA,oldB));
    }
};

} // namespace ftlpu::compiler::schedule
