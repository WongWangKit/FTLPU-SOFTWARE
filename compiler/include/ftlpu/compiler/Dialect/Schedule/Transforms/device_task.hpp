#pragma once
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

namespace ftlpu::compiler::device {
// These SSA tasks share the fixed port contract across the timed and
// encoded stages. A task is one member of a device invocation, not an
// independently launchable Kernel. The invocation owns a local calendar.
template <bool Encoded>
class Task final : public mlir::Op<Task<Encoded>, mlir::OpTrait::VariadicOperands,
                                   mlir::OpTrait::VariadicResults, mlir::OpTrait::ZeroRegions> {
public:
  using Base = mlir::Op<Task<Encoded>, mlir::OpTrait::VariadicOperands,
                        mlir::OpTrait::VariadicResults, mlir::OpTrait::ZeroRegions>;
  using Base::Base;
  static llvm::StringRef getOperationName() {
    return Encoded ? "ftlpu.command.device_task" : "ftlpu.schedule.device_task";
  }
  static llvm::ArrayRef<llvm::StringRef> getAttributeNames() { return {}; }
  mlir::LogicalResult verify() {
    auto *op = this->getOperation();
    if (!op->template getAttrOfType<mlir::StringAttr>("implementation") ||
        !op->template getAttrOfType<mlir::DictionaryAttr>("config") ||
        !op->template getAttrOfType<mlir::ArrayAttr>("input_ports") ||
        !op->template getAttrOfType<mlir::ArrayAttr>("output_ports") ||
        !op->template getAttrOfType<mlir::ArrayAttr>("routes") ||
        !op->template getAttrOfType<mlir::IntegerAttr>("ordinal"))
      return this->emitOpError("incomplete device task");
    return mlir::success();
  }
};
using ScheduleTask = Task<false>;
using CommandTask = Task<true>;

// A read-only view of both typed tasks for the fixed ABI template builders.
class TaskView : public mlir::OpState {
public:
  TaskView() : OpState(nullptr) {}
  TaskView(mlir::Operation *op) : OpState(op) {}
  static bool classof(mlir::Operation *op) { return llvm::isa<ScheduleTask, CommandTask>(op); }
  llvm::StringRef getImplementation() {
    return (*this)->getAttrOfType<mlir::StringAttr>("implementation").getValue();
  }
  mlir::ArrayAttr getInputPorts() { return (*this)->getAttrOfType<mlir::ArrayAttr>("input_ports"); }
  mlir::ArrayAttr getOutputPorts() {
    return (*this)->getAttrOfType<mlir::ArrayAttr>("output_ports");
  }
  mlir::ArrayAttr getRoutes() { return (*this)->getAttrOfType<mlir::ArrayAttr>("routes"); }
  auto getOperands() { return (*this)->getOperands(); }
  auto getOperand(unsigned index) { return (*this)->getOperand(index); }
  auto getResult(unsigned index) { return (*this)->getResult(index); }
  auto getNumOperands() { return (*this)->getNumOperands(); }
  auto getNumResults() { return (*this)->getNumResults(); }
};
} // namespace ftlpu::compiler::device
