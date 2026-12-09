#pragma once

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <cstdint>
#include <optional>
#include <utility>

namespace ftlpu::compiler::plan {

// Logical coordinates only. East and west own consecutive channel words.
struct PageSumRegion {
    std::pair<int64_t,int64_t> source;
    int64_t row, column, rows;
};

struct PageSumElement {
    std::pair<int64_t,int64_t> source;
    int64_t index;
};

// Prove the affine view against every contributing SSA element. A Tensor
// binder can use the same proof to validate a region read from another process.
inline bool matchesPageSumRegion(llvm::ArrayRef<int64_t> operand, llvm::ArrayRef<int64_t> producer,
        int64_t word, int64_t group, const PageSumRegion &region,
        llvm::function_ref<PageSumElement(int64_t)> element) {
    if (operand.size()!=2 || producer.size()!=2 || word<=0 || word>producer[1]/2 ||
        operand[0]<=0 || operand[1]<=0 || group<0 || region.rows!=operand[0] ||
        region.row<0 || region.rows>producer[0]-region.row) return false;
    const int64_t pair=2*word;
    if (operand[1]%pair || group>=operand[1]/pair || producer[1]%pair ||
        region.column<0 || region.column%pair || region.column>producer[1]-pair) return false;
    for (int64_t r=0;r<region.rows;++r) for (int64_t c=0;c<pair;++c) {
        const auto ref=element(r*operand[1]+group*pair+c);
        if (ref.source!=region.source || ref.index!=(region.row+r)*producer[1]+region.column+c)
            return false;
    }
    return true;
}

inline std::optional<PageSumRegion> planPageSumRegion(llvm::ArrayRef<int64_t> operand,
        llvm::ArrayRef<int64_t> producer, int64_t word, int64_t group, PageSumElement first,
        llvm::function_ref<PageSumElement(int64_t)> element) {
    if (operand.size()!=2 || producer.size()!=2 || producer[1]<=0 || first.index<0) return std::nullopt;
    PageSumRegion region{first.source,first.index/producer[1],first.index%producer[1],operand[0]};
    if (!matchesPageSumRegion(operand,producer,word,group,region,element)) return std::nullopt;
    return region;
}
} // namespace ftlpu::compiler::plan
