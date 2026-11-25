#pragma once

#include "llvm/ADT/SmallBitVector.h"
#include "mlir/IR/BuiltinAttributes.h"

namespace ftlpu::compiler {

// Shared by Schedule and Command so malformed one-stream maps never reach packing.
template <typename Op>
mlir::LogicalResult verifyVectorPermute(Op op, int64_t width, int64_t rows, int64_t streams)
{
    const bool bank = op.getSourceStreams().empty();
    if (bank && (!op.getInputRow() || *op.getInputRow() < 0 || *op.getInputRow() >= 2 * (width / rows)))
        return op.emitOpError("bank vector permute requires input_row = 2 * row + byte plane");
    if ((!bank && op.getInputRow()) || op.getOutputRow() || op.getOutputTile())
        return op.emitOpError("invalid selector for vector permute");
    if (op.getPermuteMap().size() != width)
        return op.emitOpError("vector permute needs one source lane per output lane");
    llvm::SmallBitVector seen(width);
    for (auto attr : op.getPermuteMap()) {
        const auto lane = llvm::dyn_cast<mlir::IntegerAttr>(attr);
        if (!lane || lane.getInt() < 0 || lane.getInt() >= width || seen.test(lane.getInt()))
            return op.emitOpError("vector permute map must be a bijection over the physical lanes");
        seen.set(lane.getInt());
    }
    for (auto list : {op.getSourceStreams(), op.getDestinationStreams()}) for (auto attr : list) {
        const auto id = llvm::dyn_cast<mlir::IntegerAttr>(attr);
        if (!id || id.getInt() < 0 || id.getInt() >= streams)
            return op.emitOpError("vector permute stream outside the encoded range");
    }
    if (op.getRepeatCount().value_or(1) > 1 && op.getRepeatInterval().value_or(1) < rows)
        return op.emitOpError("vector permute repeat interval is shorter than its capture stage");
    return mlir::success();
}
} // namespace ftlpu::compiler
