#pragma once

#include "ftlpu/compiler/Dialect/Stream/Analysis/stream_allocator.hpp"
#include "ftlpu/compiler/Dialect/Stream/IR/stream_dialect.hpp"
#include "ftlpu/compiler/Dialect/Tensor/IR/tensor_dialect.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"

#include "mlir/IR/PatternMatch.h"

namespace ftlpu::compiler::stream_lowering {

inline mlir::FailureOr<int64_t> get_mem_slice(mlir::DictionaryAttr address)
{
    const auto slice = address.getAs<mlir::IntegerAttr>("slice");
    if (!slice) return mlir::failure();
    return slice.getInt();
}

struct LoweringContext {
    const target::LPUTargetModel& target;
    stream::StreamAllocator& allocator;
    mlir::IRRewriter& rewriter;
    int64_t& stage;
};

mlir::LogicalResult lower_matmul(
    tensor::MatmulOp op, LoweringContext& context);

} // namespace ftlpu::compiler::stream_lowering
