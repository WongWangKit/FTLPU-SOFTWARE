#pragma once

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"

#include "ftlpu/compiler/Dialect/Plan/IR/PlanOpsDialect.h.inc"

#define GET_OP_CLASSES
#include "ftlpu/compiler/Dialect/Plan/IR/PlanOps.h.inc"

namespace ftlpu::compiler::plan {
// Kernel operands and Plan storage describe logical regions until placement.
bool containsPhysicalPlacement(mlir::NamedAttribute field);
mlir::DictionaryAttr peerRelayContract(mlir::Builder &builder);
mlir::LogicalResult verifySymbolicPlan(mlir::ModuleOp module);
mlir::LogicalResult verifyResolvedHandoffs(mlir::ModuleOp module);
}
