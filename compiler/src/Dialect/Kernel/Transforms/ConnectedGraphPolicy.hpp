#pragma once

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "ftlpu/compiler/Transforms/connected_pipeline.hpp"
#include <filesystem>
#include <iterator>
#include <stdexcept>
#include <string>

namespace ftlpu::connected {
namespace fs = std::filesystem;
using I = int64_t;

// Serialized dimensions and counts are signless i64. Reject other types
// before reading the value, including oversized integers in supplied Plans.
inline I planCount(mlir::DictionaryAttr attrs, llvm::StringRef key) {
  auto attr=attrs.getAs<mlir::IntegerAttr>(key);
  return attr && attr.getType().isSignlessInteger(64) ? attr.getInt() : -1;
}

inline mlir::func::FuncOp graphEntry(mlir::ModuleOp module) {
  auto functions=module.getOps<mlir::func::FuncOp>();
  if (std::distance(functions.begin(),functions.end())!=1 ||
      !(*functions.begin()).getBody().hasOneBlock())
    throw std::runtime_error("connected decoder requires one single-block function");
  return *functions.begin();
}

class GraphSramAllocationFailure : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};
enum class DelayedRowMode { None, Whole, WholeAndSplit };
class DelayedRowPlacementRetry : public GraphSramAllocationFailure {
public:
  DelayedRowPlacementRetry(const char *reason, DelayedRowMode mode)
      : GraphSramAllocationFailure(reason), next(mode) {}
  DelayedRowMode next;
};
class ProjectionBandRetry : public GraphSramAllocationFailure {
public:
  ProjectionBandRetry(const char *reason,bool first)
      : GraphSramAllocationFailure(reason), firstAdd(first) {}
  bool firstAdd;
};
class TerminalBandRetry : public GraphSramAllocationFailure {
  using GraphSramAllocationFailure::GraphSramAllocationFailure;
};
class GraphOutputPlacementRetry : public GraphSramAllocationFailure {
  using GraphSramAllocationFailure::GraphSramAllocationFailure;
};
class GraphLocalRowSumRetry : public GraphSramAllocationFailure {
  using GraphSramAllocationFailure::GraphSramAllocationFailure;
};
class IndependentTailRetry : public GraphSramAllocationFailure {
  using GraphSramAllocationFailure::GraphSramAllocationFailure;
};
class GraphPairedSumRetry : public GraphSramAllocationFailure {
  using GraphSramAllocationFailure::GraphSramAllocationFailure;
};
enum class PageSumPlacement { Band, WaveColumnPairs, ColumnPairs, Independent };
struct NormalizationHandoffRetry : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct PlacementFeedback;
struct RetryLimits {
  I alignment;
  I minimumPageRows;
  bool resizePages;
};

// Decisions affecting logical tile identities. A replay restores these
// before matching the graph. Only a fresh Plan can change them.
struct GraphPolicy {
  bool retainNativeRhs=true, useIndependentOutputRows=true;
  bool allowConvOverlap=true, allowVectorOverlap=true;
  bool tightFitMemory=false, allowPageFirst=true, tryIndependentTails=true;
  I scaledMatvecHeadLimit=32, weightPageRowLimit=0;
  PageSumPlacement pageSumPlacement=PageSumPlacement::Band;
  std::string vectorFallbackReason, normFallbackReason;
  void restore(mlir::ModuleOp plan);
  void save(mlir::ModuleOp plan) const;
  bool retry(const IndependentTailRetry &);
  bool retry(const NormalizationHandoffRetry &);
  bool retry(const GraphLocalRowSumRetry &);
  bool retry(const GraphPairedSumRetry &);
  bool retry(const GraphOutputPlacementRetry &);
  bool retry(const GraphSramAllocationFailure &, const PlacementFeedback &,
             const RetryLimits &);
};

// Local retries keep the symbolic graph fixed. A supplied physical
// binding must never be replaced by one of these alternatives.
struct PlacementChoices {
  DelayedRowMode rowMode=DelayedRowMode::WholeAndSplit;
  bool tryTerminalBands=true, tryProjectionBands=true, tryFirstAddBands=true;
  bool downgrade(const ProjectionBandRetry &error);
  bool downgrade(const TerminalBandRetry &);
  bool downgrade(const DelayedRowPlacementRetry &error);
};

struct PlacementFeedback {
  I nativeRhsReuses=0, maxScaledMatvecHeadsUsed=0, effectiveWeightPageRows=0;
  bool usedPageFirst=false, plannedConvOverlap=false, plannedVectorOverlap=false;
};

struct GraphStage {
  mlir::ModuleOp module;
  fs::path directory, planOnlyOutput;
  mlir::ModuleOp suppliedPlan;
  bool tensorOnly;
  mlir::func::FuncOp boundTensor;
  std::unique_ptr<ftlpu::compiler::PreparedSchedule> *prepared = nullptr;
};
const char *pageSumPlacementName(PageSumPlacement);
mlir::OwningOpRef<mlir::ModuleOp> lowerConnectedGraph(
    const GraphStage &stage, const GraphPolicy &policy,
    const PlacementChoices &placement, PlacementFeedback &feedback);
} // namespace ftlpu::connected
