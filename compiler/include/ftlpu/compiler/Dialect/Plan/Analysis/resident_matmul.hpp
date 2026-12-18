#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include <stdexcept>

namespace ftlpu::compiler { struct PlanPassOptions; }
namespace ftlpu::compiler::native { struct ResidentMxmPorts; }
namespace ftlpu::compiler::plan {
inline constexpr llvm::StringLiteral resident_plan_key = "ftlpu.plan.resident_matmuls";
bool hasResidentWeightInputs(mlir::func::FuncOp function);
mlir::DictionaryAttr planResidentMatmuls(mlir::func::FuncOp function, const PlanPassOptions& options);
mlir::LogicalResult verifyResidentMatmuls(mlir::ModuleOp module, mlir::Attribute attr);
void checkResidentKernel(mlir::func::FuncOp function, mlir::DictionaryAttr selected,
                         const PlanPassOptions& options);
namespace resident {
native::ResidentMxmPorts streams(mlir::DictionaryAttr record);
inline int64_t number(mlir::DictionaryAttr dict, llvm::StringRef key) {
    auto field=dict.getAs<mlir::IntegerAttr>(key);
    if (!field) throw std::invalid_argument("missing MatMul field "+key.str());
    return field.getInt();
}
inline bool flag(mlir::DictionaryAttr dict, llvm::StringRef key) {
    auto value=dict.getAs<mlir::BoolAttr>(key);
    if (!value) throw std::invalid_argument("missing MatMul flag "+key.str());
    return value.getValue();
}
} // namespace resident
} // namespace ftlpu::compiler::plan

namespace ftlpu::compiler::tensor {
void bindResidentMatmuls(mlir::func::FuncOp function, mlir::DictionaryAttr selected, int64_t weightBank);
} // namespace ftlpu::compiler::tensor
