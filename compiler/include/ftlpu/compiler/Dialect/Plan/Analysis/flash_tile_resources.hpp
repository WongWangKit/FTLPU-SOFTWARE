#pragma once

#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "mlir/IR/Builders.h"
#include <cassert>

namespace ftlpu::compiler::plan {
struct FlashKvLayout {
    llvm::StringRef role, laneAxis, evenHeadSide;
};
inline FlashKvLayout flashKvLayout(int64_t port) {
    assert(port==1 || port==2);
    return port==1 ? FlashKvLayout{"flash_key","channel","east"}
                   : FlashKvLayout{"flash_value","token","west"};
}

// Both decisions use logical element coordinates. A MEM row or queue is
// never part of the test for equal K/V data or a lane-preserving query.
template<class Refs>
bool sameFlashKvView(const Refs &before,const Refs &after) {
    if (before.empty() || before.size()!=after.size()) return false;
    for (size_t i=0;i<before.size();++i) {
        const auto lhs=before[i],rhs=after[i];
        if (lhs.node!=rhs.node || lhs.output!=rhs.output || lhs.index!=rhs.index) return false;
    }
    return true;
}

template<class Refs,class HasNativeOwner>
llvm::StringRef planFlashQueryRead(const Refs &refs,int64_t width,HasNativeOwner nativeOwner) {
    if (width<=0 || refs.empty() || refs.size()%width) return {};
    for (const auto &source:refs.producers()) if (!nativeOwner(source)) return {};
    for (size_t start=0;start<refs.size();start+=width) {
        const auto first=refs[start];
        if (first.index<0 || first.index%width) return "gather_flash_query_tile";
        for (int64_t lane=1;lane<width;++lane) {
            const auto r=refs[start+lane];
            if (r.node!=first.node || r.output!=first.output || r.index<first.index || r.index-first.index!=lane)
                return "gather_flash_query_tile";
        }
    }
    return "read_flash_query_words";
}
// Layouts and simultaneous workspace sizes for one 32-key Flash tile family.
// Physical queue numbers, row bases and banks are assigned by the Tensor pass.
mlir::DictionaryAttr flashTileResources(mlir::Builder &builder, mlir::DictionaryAttr config,
                                        const target::LPUTargetModel &target);
} // namespace ftlpu::compiler::plan
