#pragma once
#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/software/runtime/operator_map.hpp"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include <optional>

namespace ftlpu::compiler::target {
class LPUTargetModel;
software::runtime::ExecutableHardwareConfig residentHardware(const LPUTargetModel& model);
std::optional<software::runtime::BinaryProgram>
emit_bound_matmuls(mlir::ModuleOp module, software::runtime::OperatorMap *map);
} // namespace ftlpu::compiler::target
