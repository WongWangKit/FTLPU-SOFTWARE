#pragma once
#include "llvm/ADT/StringRef.h"
#include <cstdint>

namespace ftlpu::compiler::native {

inline bool basicVxm(llvm::StringRef k) {
    return k=="add" || k=="subtract" || k=="multiply" || k=="max" || k=="negate";
}
inline bool lutSuffix(llvm::StringRef k) {
    return k=="exp" || k=="reciprocal" || k=="log";
}
inline bool headProduct(llvm::StringRef k) {
    return k=="weighted_gram" || k=="cross_gram" || k=="gram_row_scale" ||
        k=="head_mask" || k=="head_scale" || k=="unit_lower_solve" ||
        k=="unit_lower_solve_blocked" || k=="unit_lower_inverse" ||
        k=="head_matmul" || k=="head_last_row_scale_transpose" ||
        k=="head_cross_product";
}
inline bool scan(llvm::StringRef k) {
    return k=="cumsum_rows" || k=="causal_exp_difference";
}
inline bool pureConversion(llvm::StringRef k, float immediate) {
    return k=="cast" || (k=="multiply" && immediate==1.f);
}
inline constexpr int64_t maxResidentRows=1023;

} // namespace ftlpu::compiler::native
