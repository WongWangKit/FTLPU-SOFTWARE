#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ftlpu::compiler {
// Both logical and bound tasks must expose the same submission ABI. Candidate
// scores can be returned, supplied by the caller, or read in place by radix.
template<class Score, class Select>
std::pair<Score, Select> csa2Tasks(mlir::func::FuncOp f) {
    Score score;
    Select select;
    if (!f.getBody().hasOneBlock())
        throw std::invalid_argument("CSA2 requires a single-block function");
    for (auto &op : f.front()) {
        if (auto s = llvm::dyn_cast<Score>(op); s && !score && !select) score = s;
        else if (auto t = llvm::dyn_cast<Select>(op); t && !select) select = t;
        else if (!llvm::isa<mlir::func::ReturnOp>(op))
            throw std::invalid_argument("expected an Indexer, a selector, or the connected CSA2 pair");
    }
    auto root = score ? score.getOperation() : select.getOperation();
    if (!root || (score && select && select.getScores() != score.getScores()))
        throw std::invalid_argument("CSA2 selector must consume the produced scores");
    auto ret = llvm::dyn_cast<mlir::func::ReturnOp>(f.front().getTerminator());
    auto result = select ? mlir::Value(select.getIndices()) : mlir::Value(score.getScores());
    if (!ret || ret.getNumOperands() != 1 || ret.getOperand(0) != result ||
        root->getNumOperands() != f.getNumArguments() ||
        !std::equal(root->operand_begin(), root->operand_end(), f.front().args_begin()))
        throw std::invalid_argument("CSA2 function operands or public output conflict with the submission ABI");
    return {score, select};
}
} // namespace ftlpu::compiler
