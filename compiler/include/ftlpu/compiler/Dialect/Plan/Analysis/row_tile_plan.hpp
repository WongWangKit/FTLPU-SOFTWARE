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

// A synchronized download must finish before its MEM queue can be
// assigned to another TX lane. Count whole FIFO bursts, including the
// partial tail on each queue. The two sides run together, with a separate drain per bank.
// This is a lower bound: holes may force extra bursts and DDR may stall.
class RowOutputTraffic {
    using I = RowTileProblem::I;
    std::map<I,std::map<I,std::map<I,I>>> words;
    static void add(I &value,I n) {
        if (n>std::numeric_limits<I>::max()-value)
            throw std::overflow_error("row output traffic overflow");
        value+=n;
    }
public:
    void record(I bank,I side,I slice,I count) {
        if (bank<0 || side<0 || side>=2 || slice<0 || count<1)
            throw std::invalid_argument("invalid row output segment");
        add(words[bank][side][slice],count);
    }

    I batches(I lanes,I depth) const {
        if(lanes<=0 || depth<=0)
            throw std::invalid_argument("invalid row output fabric");
        I total=0;
        for(const auto &[bank,sides]:words) {
            I waves=0;
            for(const auto &[side,queues]:sides) {
                I bursts=0;
                for(const auto &[slice,count]:queues) {
                    const I n=RowTileProblem::ceilDiv(count,depth);
                    add(bursts,n);
                    waves=std::max(waves,n);
                }
                waves=std::max(waves,RowTileProblem::ceilDiv(bursts,lanes));
            }
            add(total,waves);
        }
        return total;
    }
};

// Every session starts cold. Only actual links inside the session can
// avoid a transfer, including a partial last group. The same calculation
// applies to planar bytes and to already-rounded service times.
struct RowSessionTraffic {
    using I = RowTileProblem::I;
    I repeat, tail;
    static RowSessionTraffic counts(I calls,I wave) {
        if (calls<1 || wave<1 || wave>calls)
            throw std::invalid_argument("invalid row session length");
        const I warm=calls-RowTileProblem::ceilDiv(calls,wave);
        const I last=(calls-1)%wave!=0;
        return {warm-last,last};
    }
    I charge(I cold,I repeatSaving,I tailSaving) const {
        if(cold<0 || repeat<0 || tail<0 || repeatSaving<0 || tailSaving<0 ||
           (repeat && repeatSaving>cold/repeat))
            throw std::invalid_argument("invalid row session charge");
        const I left=cold-repeat*repeatSaving;
        if(tail && tailSaving>left/tail)
            throw std::invalid_argument("invalid tail charge");
        return left-tail*tailSaving;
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
