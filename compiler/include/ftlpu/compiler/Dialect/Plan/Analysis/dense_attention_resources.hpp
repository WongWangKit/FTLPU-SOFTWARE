#pragma once

#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "mlir/IR/Builders.h"

namespace ftlpu::compiler::plan {
inline bool lastUseBeforePv(llvm::StringRef role) {
    return role=="query" || role=="key" || role=="score" || role=="score_mxm1" ||
           role=="exp" || role=="exp_mxm1" || role=="causal_mask" ||
           role=="causal_mask_mxm1" || role=="probability_pack";
}
// Describe the conventional QK/softmax/PV workspace in logical port words.
mlir::DictionaryAttr denseAttentionResources(mlir::Builder &builder, mlir::DictionaryAttr config,
                                           const target::LPUTargetModel &target);
// Q and context may both be retained across head groups. Use the target's
// activation SRAM budget to select the compact graph policy before binding.
inline bool denseAttentionPrefersTightFit(mlir::RankedTensorType query,const target::LPUTargetModel &model) {
    if (!query.hasStaticShape() || !query.getElementType().isBF16()) return false;
    const auto &mem=model.memory();
    const int64_t bytesPerSide=int64_t(model.activation_storage_slices().size())*
        mem.sram_depth_rows*mem.banks_per_slice*mem.bytes_per_word;
    return query.getNumElements()>bytesPerSide/(2*sizeof(uint16_t));
}
} // namespace ftlpu::compiler::plan
