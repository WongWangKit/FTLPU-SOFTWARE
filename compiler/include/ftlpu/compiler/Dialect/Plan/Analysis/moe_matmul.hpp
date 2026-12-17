#pragma once

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"

namespace ftlpu::compiler::plan {
inline constexpr llvm::StringLiteral moe_plan_key = "ftlpu.plan.moe_matmuls";

mlir::DictionaryAttr planMoeMatmuls(mlir::func::FuncOp f);
mlir::LogicalResult verifyMoeMatmuls(mlir::ModuleOp module);
void checkMoeKernel(mlir::Operation *op, mlir::DictionaryAttr selected);
} // namespace ftlpu::compiler::plan
