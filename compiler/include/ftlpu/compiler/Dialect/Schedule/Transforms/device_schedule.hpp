#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace ftlpu::compiler::device {
mlir::LogicalResult schedule(mlir::func::FuncOp);
mlir::LogicalResult verify(mlir::func::FuncOp);
mlir::LogicalResult lower(mlir::func::FuncOp);
} // namespace ftlpu::compiler::device
