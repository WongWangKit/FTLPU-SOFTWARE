#pragma once

#include "ftlpu/compiler/Dialect/Kernel/IR/kernel_dialect.hpp"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/Support/JSON.h"
#include <map>
#include <set>
#include <vector>
#include <optional>
#include <stdexcept>

namespace ftlpu::compiler::plan {
struct NormalizationHandoff {
  std::vector<int64_t> physicalToLogical, logicalToPhysical;
  std::set<mlir::Operation *> consumers;
  // Channel offsets and reduction widths are relative to the symbolic
  // producer result. Keep the descriptor compact across projection pages.
  std::map<int64_t,int64_t> pairedReductions;
  std::map<mlir::Operation*,std::set<int64_t>> readerGroups;
  std::map<mlir::Operation*,std::string> mirroredReaders;

  void bindChannelOrder(int64_t width);
};

int64_t depthwiseChannelTile(int64_t channels, int64_t tokens, int64_t taps, int64_t wordsPerBank);
std::optional<NormalizationHandoff> chooseNormalizationHandoff(kernel::DepthwiseConv1DOp conv,
    int64_t wordsPerBank, llvm::StringRef retainNative, llvm::json::Array &report);
// Kernel SSA IDs refer to operations in the original single-block function.
// The tile plan uses its own indices after decomposition. Keep these scopes
// explicit so independent plans survive serialization and parsing.
struct KernelPlanIds {
  std::string prefix;
  std::map<mlir::Operation*,int64_t> indices;
  std::vector<mlir::Operation*> ops;
  explicit KernelPlanIds(mlir::func::FuncOp f):prefix("kernel."+f.getSymName().str()+".op") {
    for(auto &op:f.front()){indices[&op]=ops.size();ops.push_back(&op);}
  }
  std::string id(mlir::Operation *op) const {
    return prefix+std::to_string(indices.at(op));
  }
  mlir::Operation *resolve(int64_t index,llvm::StringRef stableId) const {
    if(index<0 || index>=int64_t(ops.size()) || stableId!=id(ops[index]))
      throw std::runtime_error("normalization plan has a stale kernel operation ID");
    return ops[index];
  }
};


void emitNormalizationPlan(mlir::ModuleOp module, const KernelPlanIds &ids,
    kernel::DepthwiseConv1DOp conv, const NormalizationHandoff &selected);
void readNormalizationPlan(mlir::ModuleOp module, const KernelPlanIds &ids,
    std::map<mlir::Operation*,NormalizationHandoff> &plans,
    std::map<mlir::Operation*,mlir::Operation*> &producers, std::set<mlir::Operation*> &norms);
} // namespace ftlpu::compiler::plan
