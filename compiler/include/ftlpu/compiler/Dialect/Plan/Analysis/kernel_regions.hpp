#pragma once
#include "ftlpu/compiler/Dialect/Kernel/Analysis/decoder_graph.hpp"
#include "ftlpu/compiler/Dialect/Plan/IR/plan_dialect.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <map>

namespace ftlpu::compiler::schedule {
// Target issue constraints for one VXM chain; independent of concrete MEM ports.
llvm::SmallVector<int64_t> vectorIssueColumns(llvm::ArrayRef<kernel::VectorAluOp> ops,bool packed);
}

namespace ftlpu::compiler::plan {
using KernelRegions = std::map<int64_t, llvm::SmallVector<mlir::Operation *>>;
KernelRegions chooseConnectedRegions(mlir::func::FuncOp function, kernel::DecoderGraph &graph,
    const target::LPUTargetModel &model, bool columnStreams,
    llvm::function_ref<bool(kernel::AttentionGraph &)> canFuseAttention);
void saveConnectedRegions(mlir::ModuleOp plan, mlir::func::FuncOp kernel, const KernelRegions &groups,
                          const target::LPUTargetModel &model, int64_t slotRows);
KernelRegions readConnectedRegions(mlir::ModuleOp plan, mlir::func::FuncOp kernel);
mlir::DictionaryAttr linearProjectionConfig(kernel::MatmulOp op, int64_t mxmRows, bool replicated);
mlir::OwningOpRef<mlir::ModuleOp> planNativeFunction(mlir::func::FuncOp f);
mlir::OwningOpRef<mlir::ModuleOp> planNativeFunction(mlir::func::FuncOp f, mlir::DictionaryAttr resident);
mlir::LogicalResult allocateNativeFunction(mlir::func::FuncOp f, mlir::ModuleOp plan, int64_t weightBank);
bool isW8A16Ffn(kernel::FfnGraph& graph, const target::LPUTargetModel& target);
struct NativeBinding {
    llvm::DenseMap<mlir::Operation *, mlir::DictionaryAttr> ffnInterfaces;
    kernel::DecoderGraph graph;
    llvm::DenseMap<mlir::Value, int64_t> lastUses;
    llvm::SmallVector<bool> weightInputs;
    llvm::SmallVector<mlir::ArrayAttr> inputPorts;
};
mlir::LogicalResult verifyPlanSource(mlir::ModuleOp plan, mlir::ModuleOp kernel);
NativeBinding bindNativeFunction(mlir::ModuleOp plan, mlir::func::FuncOp f);
NativeBinding bindNativeFunction(mlir::ModuleOp plan, mlir::func::FuncOp f, mlir::DictionaryAttr resident);
} // namespace ftlpu::compiler::plan
