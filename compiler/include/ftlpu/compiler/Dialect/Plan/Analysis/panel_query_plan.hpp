#pragma once
#include "ftlpu/compiler/Dialect/Plan/Analysis/row_tile_plan.hpp"
#include "ftlpu/vxm/program_limits.hpp"

namespace ftlpu::compiler::plan {

bool supportsPanelQueryWords();

// Queries can share a bound K/V set. Keys cannot be shortened or normalized
// per fragment. This is an admission bound for the single-head NVX2 candidate,
// not permission to bypass final allocation or the hardware issue calendar.
template<class Target>
inline std::int64_t panelQueryWords(const Target &target, std::int64_t keys, std::int64_t width,
                                    bool foldedFeedback=false) {
    using I=std::int64_t;
    const auto &m=target.memory();
    const auto &hw=target.throughput();
    const I w=m.bytes_per_word, depth=std::min(m.words_per_bank,m.sram_depth_rows);
    const I units=I(m.hemispheres)*hw.mxms_per_hemisphere;
    if (w<=0 || w>ftlpu::kVxmResidentMaxCount || hw.mxm_rows!=w || depth<w ||
        hw.vxm_alus!=16 || target.streams().streams_per_direction!=32 ||
        !target.icu_memory().common_barrier_capacity ||
        target.icu_memory().common_barrier_encoding_version!=1 ||
        keys<=w || width<=0 || width>w || units<2) return 1;
    const I capacity=I(m.slices_per_hemisphere)*m.banks_per_slice*depth;
    if (keys>capacity/8) return 1;
    const I panels=RowTileProblem::ceilDiv(keys,w);
    // Charge K and the transient score matrix plus the value words.
    // Keep a full input and output word per independent Q. Budget for
    // the unfused score/exp reductions and the per-panel vector frames.
    const I resident=6*keys+2*panels*width;
    const I byRows=(capacity-resident)/(2*w);
    const I byFrames=I(ftlpu::kVxmProgramMaxRuns)/(7*panels);
    const I oneWave=std::max<I>(1,std::min({units,byRows,byFrames}));
    // Sequential query waves share the same external K/V and the
    // feature-major V capture. Only the two neighboring score generations
    // overlap. Reserve Q and the visible context through their last uses.
    // Do not spend an extra wave on a short reduction or narrow target.
    if(panels<=units || units<4 || hw.mxm_weight_buffers<2 || width==w ||
       m.hemispheres!=2 || hw.mxms_per_hemisphere!=2 ||
       oneWave<units || target.icu_memory().sxm_imem_depth<=0)return oneWave;
    const I live=10*keys+2*panels*width+8*w;
    if(live>=capacity)return oneWave;
    const I withNeighbor=(capacity-live)/(4*w);
    const I captureBudget=I(target.icu_memory().sxm_imem_depth)/(panels+2);
    // Distinguish a wave of physical units from the amount of work that
    // can reuse its operands. Whole waves are the candidate horizon.
    const I residentWaves=std::min({byRows,byFrames,withNeighbor,captureBudget})/units;
    const I fallback=std::max<I>(oneWave,residentWaves*units);
    // For a folded, single-head column plan, the two generations are
    // different physical formats. K and QK occupy their producer's side
    // (2+4 byte planes, balanced by native waves). The full-width
    // intermediates are mirrored (4 more planes). Round the distributed
    // panels up by complete waves and reserve one more plane for tails,
    // fragmentation and the per-word scalar reductions. A formal replay
    // still has to bind every slot and fit every command queue.
    if(!foldedFeedback || panels>w || width>w/2 || panels<=4)return fallback;
    const I aligned=RowTileProblem::ceilDiv(panels,units)*units;
    const I retained=8*aligned*w+2*panels*width+8*w;
    if(retained>=capacity)return fallback;
    // No column pairing is assumed. One maximum, exponential sum and
    // normalized output per K panel, plus the global feedback and seed.
    const I folded=I(ftlpu::kVxmProgramMaxRuns)/(3*panels+12);
    const I horizon=std::min({byRows,folded,(capacity-retained)/(4*w),captureBudget});
    return std::max<I>(fallback,(horizon/units)*units);
}

// Coarse per-side working set for two simultaneous score generations.
// The final allocator still proves every concrete row and queue. Short
// queries retain the serial layout when the extra capture cannot amortize.
template<class Target>
inline bool canRetainScoreWord(const Target &target, std::int64_t keys,
                               std::int64_t width,std::int64_t queries,
                               bool foldedFeedback=false) {
    using I=std::int64_t;
    const auto &m=target.memory();
    const I w=m.bytes_per_word;
    if(w<=0 || width<=0 || width>=w || queries<=w || keys<=w ||
       panelQueryWords(target,keys,width)<2)return false;
    const I words=RowTileProblem::ceilDiv(keys,w);
    const I budget=I(m.slices_per_hemisphere)*m.banks_per_slice*
                   std::min(m.words_per_bank,m.sram_depth_rows);
    // K (2), live intermediates (4) and an extra score (up to 4).
    // Include the V panel pack, all Q/output captures and scalar slack.
    const I reserve=2*words*width+4*queries+8*w;
    const I units=I(target.throughput().mxms_per_hemisphere)*m.hemispheres;
    if(words<units || budget<=reserve)return false;
    if(keys<=(budget-reserve)/10)return true;
    return foldedFeedback && queries<=w*panelQueryWords(target,keys,width,true) &&
           words<=w && width<=w/2 && (RowTileProblem::ceilDiv(words,units)*units)*w*8<=budget-reserve;
}
} // namespace ftlpu::compiler::plan
