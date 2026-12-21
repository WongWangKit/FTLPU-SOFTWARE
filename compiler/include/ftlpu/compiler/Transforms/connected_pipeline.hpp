#pragma once

#include "ftlpu/compiler/Transforms/passes.hpp"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include <filesystem>

namespace ftlpu::compiler {
// The two passes may run under separate pass managers. Only this pair
// shares the one-shot resource proof. A standalone Tensor uses replay.
struct ConnectedTensorPasses {
    std::unique_ptr<mlir::Pass> allocate;
    std::unique_ptr<mlir::Pass> schedule;
};
ConnectedTensorPasses create_connected_tensor_passes(
    std::string inputPlan, int64_t weightBank, PlanPassOptions options);

class PreparedSchedule {
public:
    virtual ~PreparedSchedule() = default;
    virtual mlir::OwningOpRef<mlir::ModuleOp> emit(mlir::func::FuncOp tensor) = 0;
};
mlir::OwningOpRef<mlir::ModuleOp> prepare_connected_plan(
    mlir::ModuleOp kernel, mlir::ModuleOp plan, const std::filesystem::path &directory,
    bool allowReplanning, std::unique_ptr<PreparedSchedule> &prepared);
} // namespace ftlpu::compiler
