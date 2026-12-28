#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace ftlpu::compiler::plan {

// Costs are in device clocks. A row is an independent token, not an SRAM
// word. The caller supplies the live ACC context count and traversal limits
// proved for this region. A cost never grants a page or ICU reservation.
struct RowTileProblem {
    using I = std::int64_t;
    I rows, word, alignment, accRows, liveAcc, maxRows, units;
    I matrixTiles, weightBytes, ingressBytesPerRow, outputBytesPerRow;
    I clockMHz, peakMBps, efficiencyPercent, latency;

    static I ceilDiv(I n, I d) { return n / d + (n % d != 0); }
    I transfer(I bytes) const {
        return ceilDiv(bytes * clockMHz * 100, peakMBps * efficiencyPercent);
    }
    I rounds() const { return ceilDiv(matrixTiles,units); }
    I limit() const { return std::min(accRows/liveAcc,maxRows); }
    I saturationRows() const {
        return ceilDiv(transfer(units*word*word),alignment)*alignment;
    }
    void validate() const {
        if (rows<=0 || word<=0 || alignment<=0 || word%alignment || liveAcc<=0 ||
            units<=0 || matrixTiles<=0 || weightBytes<=0 || ingressBytesPerRow<=0 ||
            outputBytesPerRow<=0 || clockMHz<=0 || peakMBps<=0 ||
            efficiencyPercent<=0 || efficiencyPercent>100 || latency<0 || limit()<word)
            throw std::invalid_argument("invalid row tiling geometry");
        // Bound all products in both the sweep and aggregate metrics.
        constexpr I max=std::numeric_limits<I>::max();
        if (rows>(1LL<<31) || word>65536 || maxRows>65536 || units>256 ||
            clockMHz>100000 || peakMBps>max/100 || latency>1000000 ||
            weightBytes>max/clockMHz/100 || units*word*word>max/clockMHz/100 ||
            matrixTiles>max/maxRows ||
            std::max(ingressBytesPerRow,outputBytesPerRow)>max/maxRows/clockMHz/100)
            throw std::overflow_error("row tiling geometry out of range");
    }
};

struct RowTileChoice {
    using I = RowTileProblem::I;
    I main, tail, calls, liveTail, estimated;
    I padding() const { return tail-liveTail; }
    template<class Cost>
    I cost(Cost cycles) const {
        const auto a=cycles(main), b=cycles(tail);
        if (a<1 || b<1 || calls<1 || (calls-1)>(std::numeric_limits<I>::max()-b)/a)
            throw std::overflow_error("row tiling cost overflow");
        return (calls-1)*a+b;
    }
};

// All candidates use the same MXM array and compute the same number of
// matrix tiles per physical row. Compare exact clocks per physical row,
// including the padded rows, to avoid rounding a regression into a tie.
struct RowTileWork {
    using I = RowTileProblem::I;
    I physicalRows=0, computeSlots=0, staticCycles=0;

    void validate(const RowTileProblem &p) const {
        if (physicalRows<=0 || physicalRows>(1LL<<31)+65536 ||
            staticCycles<=0 || computeSlots<=0 ||
            computeSlots%physicalRows || computeSlots/physicalRows!=p.matrixTiles ||
            RowTileProblem::ceilDiv(computeSlots,p.units)>staticCycles)
            throw std::invalid_argument("inconsistent MXM row workload");
    }
    bool preserves(const RowTileProblem &p,const RowTileWork &base) const {
        validate(p);
        base.validate(p);
        const I a=staticCycles/physicalRows, b=base.staticCycles/base.physicalRows;
        if (a!=b) return a<b;
        return (staticCycles%physicalRows)*base.physicalRows <=
               (base.staticCycles%base.physicalRows)*physicalRows;
    }
    double mxmPercent(const RowTileProblem &p) const {
        validate(p);
        return 100.0*computeSlots/p.units/staticCycles;
    }
};

struct RowTileResult {
    using I = RowTileProblem::I;
    RowTileChoice choice{};
    RowTileWork work;
    I estimatedCycles=0;
    void consider(const RowTileResult &offer) {
        if (!choice.calls || std::tuple{offer.estimatedCycles,offer.choice.padding(),offer.choice.main} <
                             std::tuple{estimatedCycles,choice.padding(),choice.main})
            *this=offer;
    }
};

// Rank cold requests of one reusable program plus an optional short end.
// Padding is part of the charged work. Tie-break towards smaller main tiles
// to preserve storage headroom. The actual programs are compared separately.
inline std::vector<RowTileChoice> rankRowTiles(const RowTileProblem &p) {
    using I = RowTileProblem::I;
    p.validate();
    const auto price=[&](I m) {
        const auto compute=p.rounds()*m;
        const auto service=p.transfer(p.weightBytes);
        const auto input=p.transfer(m*p.ingressBytesPerRow), output=p.transfer(m*p.outputBytesPerRow);
        if (input>std::numeric_limits<I>::max()-output)
            throw std::overflow_error("row tiling I/O overflow");
        const auto io=input+output;
        if (std::max(compute,service)>std::numeric_limits<I>::max()-io-p.latency)
            throw std::overflow_error("row tiling service overflow");
        return std::max(compute,service)+io+p.latency;
    };
    std::vector<RowTileChoice> all;
    for (I m=p.word;m<=p.limit();m+=p.alignment) {
        const I calls=RowTileProblem::ceilDiv(p.rows,m);
        const I live=p.rows-(calls-1)*m;
        const I tail=std::max(p.word,RowTileProblem::ceilDiv(live,p.alignment)*p.alignment);
        if (calls==1 && tail!=m) break;
        RowTileChoice c{m,tail,calls,live,0};
        c.estimated=c.cost(price);
        all.push_back(c);
    }
    std::sort(all.begin(),all.end(),[](auto a,auto b) {
        return std::tuple{a.estimated,a.padding(),a.calls,a.main} <
               std::tuple{b.estimated,b.padding(),b.calls,b.main};
    });
    return all;
}
} // namespace ftlpu::compiler::plan
