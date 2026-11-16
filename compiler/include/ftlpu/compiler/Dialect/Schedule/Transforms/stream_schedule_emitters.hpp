#pragma once

#include "ftlpu/compiler/Dialect/Schedule/Analysis/resource_scheduler.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Analysis/stream_fabric_scheduler.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/compiler/Transforms/passes.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"

namespace ftlpu::compiler::schedule {

mlir::LogicalResult lowerSwigluSchedules(mlir::IRRewriter& rewriter,
    mlir::func::FuncOp function, const target::LPUTargetModel& target,
    ResourceScheduler& scheduler, StreamFabricScheduler& stream_scheduler);

mlir::LogicalResult lowerMatmulSchedules(mlir::IRRewriter& rewriter,
    mlir::func::FuncOp function, const target::LPUTargetModel& target,
    ResourceScheduler& scheduler, StreamFabricScheduler& stream_scheduler);

mlir::LogicalResult lowerLinearProjectionSchedules(
    mlir::IRRewriter& rewriter, mlir::func::FuncOp function,
    const target::LPUTargetModel& target);

mlir::LogicalResult lowerL2NormSchedules(mlir::IRRewriter& rewriter,
    mlir::func::FuncOp function, const target::LPUTargetModel& target);

mlir::LogicalResult lowerRmsNormSchedules(mlir::IRRewriter& rewriter,
    mlir::func::FuncOp function, const target::LPUTargetModel& target);

// A mirrored 32-row planar tile goes through wide SXM and the fixed VXM
// reduction chain. Replay owns width + 1 rows on two independent MEM queues;
// input/result each own width rows. Returns the actual final drain cycle.
int64_t emitStreamingPlanarNorm(mlir::IRRewriter& rewriter,
    mlir::Location location, mlir::Value inputValue, mlir::Value weightValue,
    mlir::RankedTensorType type, const target::LPUTargetModel& target,
    mlir::DictionaryAttr input, mlir::DictionaryAttr weight,
    mlir::DictionaryAttr replay, mlir::DictionaryAttr result,
    double epsilon, bool l2Norm, float outputScale, int64_t start);

// Emit the VXM feedback implementation used by fused operations that already
// own their input, gamma, and scratch placements.
int64_t emitVxmFeedbackRmsNorm(mlir::IRRewriter& rewriter,
    mlir::Location location, mlir::Value input, mlir::Value weight,
    mlir::RankedTensorType inputType, double epsilon,
    const target::LPUTargetModel& target,
    mlir::DictionaryAttr inputPlacement,
    mlir::DictionaryAttr weightPlacement,
    mlir::DictionaryAttr outputPlacement, int64_t start);

mlir::LogicalResult lowerElementwiseSchedules(mlir::IRRewriter& rewriter,
    mlir::func::FuncOp function, const target::LPUTargetModel& target);

mlir::LogicalResult lowerDepthwiseConv1DSchedules(
    mlir::IRRewriter& rewriter, mlir::func::FuncOp function,
    const target::LPUTargetModel& target);

mlir::LogicalResult lowerGatedDeltaRuleSchedules(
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
