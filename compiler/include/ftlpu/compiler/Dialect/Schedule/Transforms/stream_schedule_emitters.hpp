#pragma once

#include "ftlpu/compiler/Dialect/Schedule/Analysis/resource_scheduler.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Analysis/stream_fabric_scheduler.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/compiler/Transforms/passes.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"

namespace ftlpu::compiler::schedule {

mlir::LogicalResult lowerMatmulSchedules(mlir::IRRewriter& rewriter,
    mlir::func::FuncOp function, const target::LPUTargetModel& target,
    ResourceScheduler& scheduler, StreamFabricScheduler& stream_scheduler);

mlir::LogicalResult lowerLinearProjectionSchedules(
    mlir::IRRewriter& rewriter, mlir::func::FuncOp function,
    const target::LPUTargetModel& target);

mlir::LogicalResult lowerVectorAluSchedules(
    mlir::IRRewriter& rewriter, mlir::func::FuncOp function,
    const target::LPUTargetModel& target);

// Assign native VXM graph storage before emitting any hardware domains. A
// containing graph may request provisional roles and must finalize all of
// them through its lifetime planner before schedule emission.
mlir::LogicalResult planVectorAluMemory(
    mlir::func::FuncOp function, const target::LPUTargetModel& target,
    bool graphPrototypes = false);

} // namespace ftlpu::compiler::schedule
