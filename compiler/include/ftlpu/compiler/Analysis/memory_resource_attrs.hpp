#pragma once

#include "ftlpu/compiler/Analysis/memory_resource_planner.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "mlir/IR/BuiltinAttributes.h"
#include <algorithm>

namespace ftlpu::compiler::analysis {
inline MemoryResourceLimits memoryResourceLimits(const target::LPUTargetModel& target)
{
    const auto& m=target.memory();
    return {m.slices_per_hemisphere,m.banks_per_slice,
        std::min(m.words_per_bank,m.sram_depth_rows),m.hemispheres};
}
inline unsigned memoryHemisphereMask(llvm::StringRef side)
{
    return side=="east"?1:side=="west"?2:side=="both"?3:0;
}

// Decode compiler placements only; no model names, shapes or numerical data.
// Queue-only constraints need not reserve an entire bank of fictitious rows.
inline bool addMemoryPlacementConstraint(MemoryResourcePlanner& planner,
    const target::LPUTargetModel& target, mlir::DictionaryAttr p,
    llvm::StringRef name, int64_t begin, int64_t end, bool queueOnly=false)
{
    if (!p) return false;
    // A segmented operand's top-level row count is logical. Only the
    // individual producers consume rows and occupy physical queues.
    for (const auto key : {"mxm_rhs_segments","flash_source_segments","projection_source_segments"}) {
        auto segments=p.getAs<mlir::ArrayAttr>(key);
        if (!segments) continue;
        if (segments.empty()) return false;
        for (auto item:segments)
            if (!addMemoryPlacementConstraint(planner,target,
                    llvm::dyn_cast<mlir::DictionaryAttr>(item),name,begin,end,queueOnly))
                return false;
        return true;
    }
    const auto ids=p.getAs<mlir::ArrayAttr>("slices");
    const auto bank=p.getAs<mlir::IntegerAttr>("bank");
    const auto row=p.getAs<mlir::IntegerAttr>("base_row");
    const auto rows=p.getAs<mlir::IntegerAttr>("instruction_count");
    const auto side=p.getAs<mlir::StringAttr>("hemisphere");
    if (!ids || !bank || !row || !rows) return false;
    MemoryResourceRegion r;
    r.name=name.str();r.banks={bank.getInt()};
    r.hemispheres=side?memoryHemisphereMask(side.getValue()):3;
    r.base_row=queueOnly?0:row.getInt();r.rows=queueOnly?0:rows.getInt();
    r.live_start=begin;r.live_end=end;r.storage=!queueOnly;r.reserve_queue=queueOnly;
    for (auto value:ids) {
        auto id=llvm::dyn_cast<mlir::IntegerAttr>(value);
        if (!id) return false;
        r.slices.push_back(id.getInt());
    }
    // Striped/aliased views may mention a physical queue more than once.
    // Constraints describe their union; a new allocation must still use
    // distinct physical planes (checked by MemoryResourcePlanner::reserve).
    std::sort(r.slices.begin(),r.slices.end());
    r.slices.erase(std::unique(r.slices.begin(),r.slices.end()),r.slices.end());
    if (auto tiled=p.getAs<mlir::IntegerAttr>("bank_tile_rows");tiled && tiled.getInt()) {
        r.banks.clear();
        for (int64_t b=0;b<target.memory().banks_per_slice;++b)r.banks.push_back(b);
    }
    return planner.addConstraint(std::move(r));
}
} // namespace ftlpu::compiler::analysis
