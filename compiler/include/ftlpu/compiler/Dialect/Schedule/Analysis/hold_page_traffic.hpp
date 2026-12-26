#pragma once

#include <algorithm>
#include <cstdint>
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
    static bool canAdvance(I width, I service, I followingWidth,
                           I followingService, I lead, I guard) {
        return lead > 0 && service > 0 && guard >= 0 &&
               width >= service + guard + lead && followingService > followingWidth;
    }
    I ready(I rx) const {
        return std::max(service, rx + refill) + drain;
    }
    I lateness(I rx) const { return ready(rx) - window; }
};

struct HoldPagePair {
    HoldPageTraffic first, second;
    using I = HoldPageTraffic::I;
    // Unhidden cycles are paid at each individual stop. Slack does not
    // carry across a stop. On ties retain margin against DDR phase jitter.
    auto score(I a, I b) const {
        const I x = first.lateness(a), y = second.lateness(b);
        return std::tuple{std::max<I>(0,x) + std::max<I>(0,y), std::max(x,y)};
    }
    bool improves(I oldA, I oldB, I newA, I newB) const {
        return first.lateness(oldA)>0 && second.lateness(oldB)<0 &&
               newA<oldA && newB>=oldB && second.lateness(newB)<=0 &&
               std::get<0>(score(newA,newB)) < std::get<0>(score(oldA,oldB));
    }
};

} // namespace ftlpu::compiler::schedule
