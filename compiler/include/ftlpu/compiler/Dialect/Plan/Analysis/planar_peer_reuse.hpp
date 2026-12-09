#pragma once

#include "ftlpu/compiler/Dialect/Plan/IR/plan_dialect.hpp"
#include "llvm/Support/MathExtras.h"
#include <set>

namespace ftlpu::compiler::plan {

// Compare a single filling of the peer hemisphere with staging separately
// for each affine reader. Costs are vector words transferred across sides.
struct PlanarPeerReuse {
    int64_t producerWords = 0;
    int64_t readerWords = 0;
    int64_t readers = 0;
    int64_t publicUses = 0;

    bool savesTransfers() const { return readers > 1 && readerWords > producerWords; }
};

inline PlanarPeerReuse analyzePlanarPeerReuse(PlanBufferOp buffer, int64_t wordLanes) {
    PlanarPeerReuse reuse;
    auto ty = buffer.getBuffer().getType();
    if (wordLanes <= 0 || ty.getRank() != 2 || ty.getDimSize(0) <= 0 || ty.getDimSize(1) <= 0)
        return reuse;
    if (llvm::MulOverflow(ty.getDimSize(0), 1 + (ty.getDimSize(1)-1)/wordLanes,
                          reuse.producerWords)) return {};
    std::set<int64_t> consumers;
    for (auto *user : buffer.getBuffer().getUsers()) {
        auto use = llvm::dyn_cast<PlanHandoffOp>(user);
        if (!use) continue;
        if (use.getKind() == "public_output") ++reuse.publicUses;
        auto view = use.getView();
        auto kind = view.getAs<mlir::StringAttr>("kind");
        auto port = use.getPorts().getAs<mlir::StringAttr>("contract");
        if (use.getKind()=="direct_read" && port && port.getValue()=="read_projection_words") {
            auto index=use->getAttrOfType<mlir::IntegerAttr>("consumer_index");
            if (!index || llvm::AddOverflow(reuse.readerWords,reuse.producerWords,reuse.readerWords)) return {};
            consumers.insert(index.getInt());
            continue;
        }
        if (use.getKind() != "direct_read" || !kind || kind.getValue() != "affine_word_view") continue;
        auto consumer = use->getAttrOfType<mlir::IntegerAttr>("consumer_index");
        auto rows = view.getAs<mlir::IntegerAttr>("rows"), cols = view.getAs<mlir::IntegerAttr>("columns");
        int64_t words, sum;
        if (!consumer || !rows || !cols || rows.getInt() <= 0 || cols.getInt() <= 0 ||
            llvm::MulOverflow(rows.getInt(),cols.getInt(),words) ||
            llvm::AddOverflow(reuse.readerWords,words,sum)) return {};
        consumers.insert(consumer.getInt());
        reuse.readerWords = sum;
    }
    reuse.readers = static_cast<int64_t>(consumers.size());
    return reuse;
}
} // namespace ftlpu::compiler::plan
