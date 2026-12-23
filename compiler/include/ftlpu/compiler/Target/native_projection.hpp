#pragma once
#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/software/runtime/operator_map.hpp"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include <optional>

namespace ftlpu::compiler { struct PlanPassOptions; }
namespace ftlpu::compiler::target {
inline constexpr llvm::StringLiteral attention_plan_key = "ftlpu.plan.nmx2_attention";
bool has_resident_attention(mlir::func::FuncOp);
mlir::ArrayAttr plan_attention(mlir::func::FuncOp, const PlanPassOptions&);
class LPUTargetModel;
software::runtime::ExecutableHardwareConfig residentHardware(const LPUTargetModel& model);
std::optional<software::runtime::BinaryProgram>
instantiate_resident_tasks(mlir::ModuleOp module, software::runtime::OperatorMap *map);
} // namespace ftlpu::compiler::target
