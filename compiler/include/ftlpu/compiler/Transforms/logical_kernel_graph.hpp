#pragma once

#include <filesystem>
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace ftlpu::compiler {
void prepare_window_cache_abi(mlir::ModuleOp kernel, mlir::func::FuncOp function,
    int64_t tile, const std::filesystem::path &artifactDirectory);
// Verify the symbolic Kernel SSA handoffs against the source function. Tile
// source-word maps are additionally checked when the Plan is physically bound.
mlir::LogicalResult verify_kernel_normalization_plan(mlir::ModuleOp plan, mlir::ModuleOp kernel);
// Compile a model-independent graph of Kernel IR regions and logical tensor
// views to one resident, paged Schedule module. Checkpoint input tiles are
// materialized in inputsDirectory alongside the generated inputs.txt.
void compile_logical_kernel_graph(const std::filesystem::path &input,
                                  const std::filesystem::path &output,
                                  const std::filesystem::path &targetConfig,
                                  const std::filesystem::path &inputsDirectory,
                                  const std::filesystem::path &inputPlan = {}, bool requireResolved = false);

// Import semantic regions/views as a single SSA function. No hardware lowering
// is performed by this entry; the result can be inspected and compiled through
// the ordinary --input-stage kernel CLI.
void import_logical_kernel_graph(const std::filesystem::path &input,
                                const std::filesystem::path &output);
void plan_logical_kernel_graph(const std::filesystem::path &input,
                               const std::filesystem::path &output,
                               const std::filesystem::path &targetConfig, bool requireResolved = false);
mlir::LogicalResult expand_kernel_vector_semantics(mlir::func::FuncOp function);
mlir::OwningOpRef<mlir::ModuleOp> plan_connected_kernel(
    mlir::ModuleOp kernel, const std::filesystem::path &planOutput, bool requireResolved = false);
mlir::OwningOpRef<mlir::ModuleOp> allocate_connected_plan(
    mlir::ModuleOp kernel, mlir::ModuleOp plan, const std::filesystem::path &directory,
    bool returnToPlannerOnConflict, bool requireResolved = false);
mlir::OwningOpRef<mlir::ModuleOp> schedule_bound_tensor(
    mlir::func::FuncOp tensor, mlir::ModuleOp sourceKernel, mlir::ModuleOp selectedPlan,
    const std::filesystem::path &directory);
} // namespace ftlpu::compiler
