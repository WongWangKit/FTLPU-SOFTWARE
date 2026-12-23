#pragma once
#include <filesystem>
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"
namespace ftlpu::compiler {
mlir::LogicalResult routeBoundTiles(mlir::func::FuncOp fn);
mlir::OwningOpRef<mlir::ModuleOp> schedule_bound_stream(mlir::func::FuncOp flow,
                                                        const std::filesystem::path &directory);
mlir::LogicalResult scheduleStreamGraph(mlir::func::FuncOp fn);
mlir::LogicalResult verifyStreamGraph(mlir::func::FuncOp fn);
}
