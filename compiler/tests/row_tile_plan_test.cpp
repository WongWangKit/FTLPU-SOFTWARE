#include "ftlpu/compiler/Dialect/Plan/Analysis/row_tile_plan.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using ftlpu::compiler::plan::rankRowTiles;
using Problem = ftlpu::compiler::plan::RowTileProblem;
using Choice = ftlpu::compiler::plan::RowTileChoice;
using Work = ftlpu::compiler::plan::RowTileWork;
using Result = ftlpu::compiler::plan::RowTileResult;
using I = Problem::I;

void require(bool condition, const char *msg) {
    if (!condition) {
        std::cerr << msg << '\n';
        std::exit(EXIT_FAILURE);
    }
}

template<class Error, class Fn>
void rejects(Fn fn, const char *msg) {
    try {
        fn();
    } catch (const Error &) {
        return;
    }
    require(false, msg);
}

Choice best(Problem p, I rows) {
    p.rows = rows;
    const auto choices = rankRowTiles(p);
    require(!choices.empty(), "no legal row program");
    for (const auto &c : choices) {
        require(c.calls >= 1 && c.main >= p.word && c.main <= p.limit() &&
                c.tail >= p.word && c.tail <= c.main && c.main % p.alignment == 0 &&
                c.tail % p.alignment == 0, "physical extent out of range");
        require(c.liveTail > 0 && c.liveTail <= c.tail &&
                (c.calls - 1) * c.main + c.liveTail == rows, "row coverage");
        require(c.cost([](I m) { return m; }) == rows + c.padding(), "tail charged once");
    }
    return choices.front();
}
} // namespace

int main() {
    {
        using Clocks = ftlpu::compiler::plan::RowOutputTraffic;
        Clocks output;
        output.record(0,0,4,63);
        output.record(0,0,4,2);
        output.record(0,1,5,64);
        require(output.batches(8,32)==3,"a single queue cannot use three TX lanes");
        for(I slice=6;slice<=13;++slice)output.record(0,1,slice,1);
        require(output.batches(3,32)==4,"each nonempty lane tail needs one FIFO burst");
        output.record(1,0,4,33);
        require(output.batches(3,32)==6 && output.batches(1,32)==12,
                "disjoint sides, serial banks and narrow fabric");
        rejects<std::invalid_argument>([&]{output.batches(0,32);},"no TX lane");
        rejects<std::invalid_argument>([&]{output.batches(1,0);},"no FIFO");
        rejects<std::invalid_argument>([&]{output.record(0,2,4,1);},"third side");
        rejects<std::overflow_error>([&]{output.record(0,0,4,std::numeric_limits<I>::max());},
                                    "segment accumulation overflow");
    }
    using Traffic = ftlpu::compiler::plan::RowSessionTraffic;
    for (I calls=1;calls<=128;++calls) {
        for (I group=1;group<=std::min<I>(64,calls);++group) {
            const auto hits=Traffic::counts(calls,group);
            I cost=0;
            for (I i=0;i<calls;++i)
                cost+=i%group==0 ? 17 : i==calls-1 ? 7 : 4;
            require(hits.charge(17*calls,13,10)==cost,"warm cost at a session boundary");
        }
    }
    rejects<std::invalid_argument>([]{Traffic::counts(9,0);},"zero session");
    rejects<std::invalid_argument>([]{Traffic::counts(8,9);},"oversize session");
    rejects<std::invalid_argument>([]{Traffic::counts(8,4).charge(15,3,1);},"negative cost");
    rejects<std::invalid_argument>([]{Traffic::counts(4,4).charge(15,INT64_MAX,0);},"overflowed credit");

    // Padded H3 weights: 17 input words, 45 independently quantized words
    // per half, and the reverse projection. Two ACC contexts share 1280 rows.
    constexpr I tiles = 3 * 17 * 45;
    const Problem h3{14896, 320, 8, 1280, 2, 640, 4, tiles, tiles * 320 * 320,
                     5376 * 2, 5376 * 2, 1000, 1200000, 55, 100};
    const auto top = best(h3, h3.rows);
    require(h3.rounds() == 574 && h3.saturationRows() == 624, "MAX throughput model");
    require(top.main == 624 && top.tail == 544 && top.liveTail == 544 &&
            top.calls == 24 && top.padding() == 0, "H3 23 full sweeps plus a short sweep");
    // At 660 bytes/clock the full sweep is compute limited, the tail is
    // weight limited. Input and output are separate rounded transfers.
    require(top.estimated == 23 * (574 * 624 + 2 * 10166 + 100) +
                            (356073 + 2 * 8863 + 100), "cold service and I/O cost");
    const auto choices = rankRowTiles(h3);
    require(choices.size() == 41, "all admissible main extents");
    const auto fallback = std::find_if(choices.begin(), choices.end(),
                                       [](const Choice &c) { return c.main == 320; });
    require(fallback != choices.end() && fallback->calls == 47 && fallback->tail == 320 &&
            fallback->liveTail == 176 && fallback->padding() == 144, "single-word fallback");
    require(top.cost([](I m) -> I { return m == 624 ? 900 : 800; }) == 21500,
            "measured full and tail costs");

    // Physical MXM slot occupancy includes the last 144 padding rows on the
    // one-word schedule. A shorter wall time alone must not win the default.
    const Work base{15040,tiles*15040,47*187331};
    const Work longRows{14896,tiles*14896,9521569};
    const Work tiedBase{320,tiles*320,187331};
    require(base.preserves(h3,tiedBase) && tiedBase.preserves(h3,base) &&
            !longRows.preserves(h3,base),"padding or unequal call weights distorted MXM floor");
    require(base.mxmPercent(h3)>98 && base.mxmPercent(h3)<98.01 &&
            longRows.mxmPercent(h3)<90,"physical MXM percent");
    const I limit=14896LL*187331/320;
    Work exact{14896,tiles*14896,limit};
    require(exact.preserves(h3,base),"rejected the last qualifying clock");
    ++exact.staticCycles;
    require(!exact.preserves(h3,base),"one clock over the budget passed by rounding");
    Result fastest, qualified;
    for (const auto &offer:{Result{*fallback,base,12082800},Result{top,longRows,9937100}}) {
        fastest.consider(offer);
        if (offer.work.preserves(h3,base)) qualified.consider(offer);
    }
    require(fastest.choice.main==624 && qualified.choice.main==320,
            "constrained and exploratory choices");
    --exact.staticCycles;
    qualified.consider(Result{top,exact,9700000});
    require(qualified.choice.main==624,"qualifying faster sweep must be selectable");
    for (auto bad:{Work{320,tiles*320-1,187331},Work{320,(tiles+1)*320,187331},
                   Work{0,0,187331},Work{320,tiles*320,0},Work{320,tiles*320,183599}})
        rejects<std::invalid_argument>([&]{bad.preserves(h3,base);},
                                       "invalid physical workload passed floor");
    // Cross products of aggregate slots and clocks can overflow 64 bits.
    constexpr I many=I(1)<<31;
    require(Work{many,tiles*many,570LL*many+5*many}.preserves(h3,base),
            "large legal workload overflowed net comparison");

    for (I rows : {1, 319, 320, 321, 639, 640}) {
        const auto c = best(h3, rows);
        const I physical = rows <= 320 ? 320 : rows == 321 ? 328 : 640;
        require(c.calls == 1 && c.main == physical && c.tail == physical &&
                c.liveTail == rows && c.padding() == physical - rows, "single-sweep boundary");
    }
    const auto odd = best(h3, 14897);
    require(odd.main == 624 && odd.tail == 552 && odd.liveTail == 545 &&
            odd.padding() == 7, "last partial row group");
    const auto split = best(h3, 641);
    require(split.calls == 2 && split.padding() == 7, "split just beyond capacity");

    auto p = h3;
    p.peakMBps /= 2;
    require(p.saturationRows() == 1248 && best(p, p.rows).main == 632,
            "bandwidth changes ranking without extending capacity");
    p.peakMBps = 1024000;
    p.efficiencyPercent = 50;
    const auto tied = rankRowTiles(p);
    require(tied[0].main == 624 && tied[1].main == 632 &&
            tied[0].estimated == tied[1].estimated, "equal-cost smaller sweep wins");
    p = h3;
    p.maxRows = 607;
    require(best(p, p.rows).main == 600, "nonaligned traversal ceiling");
    p = h3;
    p.liveAcc = 4;
    require(rankRowTiles(p).size() == 1 && best(p, p.rows).estimated == fallback->estimated,
            "ACC pressure preserves single-word plan");
    p.accRows -= 1;
    rejects<std::invalid_argument>([&] { rankRowTiles(p); }, "infeasible ACC capacity");
    for (auto field : {&Problem::rows, &Problem::word, &Problem::alignment, &Problem::liveAcc,
                       &Problem::units, &Problem::peakMBps, &Problem::efficiencyPercent}) {
        p = h3;
        p.*field = 0;
        rejects<std::invalid_argument>([&] { rankRowTiles(p); }, "invalid row geometry");
    }
    p = h3;
    p.efficiencyPercent = 101;
    rejects<std::invalid_argument>([&] { rankRowTiles(p); }, "invalid efficiency");
    p = h3;
    p.alignment = 3;
    rejects<std::invalid_argument>([&] { rankRowTiles(p); }, "misaligned physical word");

    constexpr I max = std::numeric_limits<I>::max();
    for (auto field : {&Problem::rows, &Problem::matrixTiles, &Problem::weightBytes,
                       &Problem::ingressBytesPerRow, &Problem::outputBytesPerRow,
                       &Problem::clockMHz, &Problem::peakMBps}) {
        p = h3;
        p.*field = max;
        rejects<std::overflow_error>([&] { rankRowTiles(p); }, "unbounded row geometry");
    }
    p = h3;
    p.word = p.maxRows = 65536;
    p.accRows = p.liveAcc * p.word;
    p.units = 256;
    p.clockMHz = 100000;
    rejects<std::overflow_error>([&] { rankRowTiles(p); }, "saturation transfer overflow");
    p = h3;
    p.rows = p.maxRows = p.word;
    p.clockMHz = p.peakMBps = p.efficiencyPercent = 1;
    // Each transfer is 5e18 clocks. Each fits separately, their sum overflows.
    p.ingressBytesPerRow = p.outputBytesPerRow = 156250000000000LL;
    rejects<std::overflow_error>([&] { rankRowTiles(p); }, "combined transfer overflow");
    rejects<std::overflow_error>([&] { top.cost([&](I) { return max; }); },
                                 "aggregate invocation overflow");
    rejects<std::overflow_error>([&] { top.cost([](I) -> I { return 0; }); },
                                 "invalid measured invocation");
}
