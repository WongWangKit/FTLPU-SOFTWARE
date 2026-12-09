#pragma once

#include "ftlpu/compiler/Dialect/Kernel/IR/kernel_dialect.hpp"
#include "llvm/ADT/STLExtras.h"

namespace ftlpu::compiler::kernel {
inline bool isNativeMatmulAdd(VectorAluOp product,VectorAluOp sum) {
  if(!product || !sum || product.getKind()!="head_matmul" || sum.getKind()!="add")return false;
  const auto precision=product->getAttrOfType<mlir::StringAttr>("mxm_precision");
  return precision && precision.getValue()=="bf16" && product.getResult().hasOneUse() &&
      !sum.getUseImmediate() && !sum.getReduce() && sum.getLhs()==product.getResult() &&
      sum.getRhs().getType()==product.getResult().getType() && sum.getResult().getType()==product.getResult().getType() &&
      sum.getResult().getType().getElementType().isF32();
}
inline bool isNativeMatmulCast(VectorAluOp sum,VectorAluOp cast) {
  return sum && cast && cast.getKind()=="multiply" && cast.getUseImmediate() && !cast.getReduce() &&
      cast.getImmediate().convertToFloat()==1.f && cast.getLhs()==sum.getResult() &&
      cast.getResult().getType().getElementType().isBF16() &&
      cast.getResult().getType().getShape()==sum.getResult().getType().getShape() &&
      llvm::all_of(sum.getResult().getUsers(),[&](mlir::Operation *user){return user==cast.getOperation();});
}
} // namespace ftlpu::compiler::kernel
