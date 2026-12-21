#include "ConnectedGraphPolicy.hpp"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/Builders.h"
#include <algorithm>
#include <cstdlib>
#include <type_traits>

namespace ftlpu::connected {
const char *pageSumPlacementName(PageSumPlacement placement) {
  switch (placement) {
  case PageSumPlacement::Band: return "band";
  case PageSumPlacement::WaveColumnPairs: return "wave_column_pairs";
  case PageSumPlacement::ColumnPairs: return "column_pairs";
  case PageSumPlacement::Independent: return "independent";
  }
  llvm_unreachable("invalid partial-sum placement");
}
// A single attribute list defines both serialization and replay.
template <typename Policy, typename Visit>
static void visitTiling(Policy &p, Visit visit) {
  visit("retain_native_rhs",p.retainNativeRhs);
  visit("independent_output_rows",p.useIndependentOutputRows);
  visit("conv_overlap",p.allowConvOverlap);
  visit("vector_overlap",p.allowVectorOverlap);
  visit("heads_per_tile",p.scaledMatvecHeadLimit);
  visit("tight_fit",p.tightFitMemory);
  visit("page_row_limit",p.weightPageRowLimit);
  visit("page_first",p.allowPageFirst);
}

void GraphPolicy::save(mlir::ModuleOp plan) const {
  mlir::Builder b(plan.getContext());
  mlir::NamedAttrList attrs;
  visitTiling(*this,[&](llvm::StringRef key,auto value) {
    if constexpr(std::is_same_v<decltype(value),bool>) attrs.set(key,b.getBoolAttr(value));
    else attrs.set(key,b.getI64IntegerAttr(value));
  });
  attrs.set("partial_sums",b.getStringAttr(pageSumPlacementName(pageSumPlacement)));
  plan->setAttr("ftlpu.plan.tiling",attrs.getDictionary(plan.getContext()));
}

void GraphPolicy::restore(mlir::ModuleOp plan) {
  auto attrs=plan->getAttrOfType<mlir::DictionaryAttr>("ftlpu.plan.tiling");
  if(!attrs)throw std::runtime_error("incomplete Plan: missing tiling policy");
  visitTiling(*this,[&](llvm::StringRef key,auto &value) {
    if constexpr(std::is_same_v<decltype(value),bool &>) {
      auto a=attrs.getAs<mlir::BoolAttr>(key);
      if(!a)throw std::runtime_error("missing Plan tiling policy "+key.str());
      value=a.getValue();
    } else {
      value=planCount(attrs,key);
    }
  });
  auto mode=attrs.getAs<mlir::StringAttr>("partial_sums");
  if(scaledMatvecHeadLimit<1 || scaledMatvecHeadLimit>32 || weightPageRowLimit<0 || !mode)
    throw std::runtime_error("invalid Plan tile dimensions or partial-sum policy");
  if(auto reason=plan->getAttrOfType<mlir::StringAttr>("ftlpu.plan.normalization_fallback"))
    normFallbackReason=reason.getValue().str();
  tryIndependentTails=plan->hasAttr("ftlpu.plan.independent_activation_sides");
  for(auto v:{PageSumPlacement::Band,PageSumPlacement::WaveColumnPairs,
              PageSumPlacement::ColumnPairs,PageSumPlacement::Independent}) {
    if(mode.getValue()==pageSumPlacementName(v)) { pageSumPlacement=v; return; }
  }
  throw std::runtime_error("unknown partial-sum tiling policy");
}

// Never retry an unchanged policy. Explicitly pinned bindings are
// rejected by the stage driver before any of these decisions are made.
bool GraphPolicy::retry(const IndependentTailRetry &error) {
  if (!tryIndependentTails) return false;
  tryIndependentTails=false;
  llvm::errs()<<"graph: retrying separate N tails: "<<error.what()<<"\n";
  return true;
}
bool GraphPolicy::retry(const NormalizationHandoffRetry &error) {
  if (!normFallbackReason.empty()) return false;
  normFallbackReason=error.what();
  llvm::errs()<<"graph: retrying native channel order: "<<normFallbackReason<<"\n";
  return true;
}
bool GraphPolicy::retry(const GraphLocalRowSumRetry &error) {
  if (pageSumPlacement==PageSumPlacement::Independent) return false;
  pageSumPlacement=PageSumPlacement::Independent;
  llvm::errs()<<"graph: retrying resident sums with staged inputs: "<<error.what()<<"\n";
  return true;
}
bool GraphPolicy::retry(const GraphPairedSumRetry &error) {
  switch (pageSumPlacement) {
  case PageSumPlacement::Band: pageSumPlacement=PageSumPlacement::WaveColumnPairs; break;
  case PageSumPlacement::WaveColumnPairs: pageSumPlacement=PageSumPlacement::ColumnPairs; break;
  case PageSumPlacement::ColumnPairs: pageSumPlacement=PageSumPlacement::Independent; break;
  case PageSumPlacement::Independent: return false;
  }
  llvm::errs()<<"graph: retrying with partial-sum placement "<<pageSumPlacementName(pageSumPlacement)
              <<": "<<error.what()<<"\n";
  return true;
}
bool GraphPolicy::retry(const GraphOutputPlacementRetry &error) {
  if (!useIndependentOutputRows) return false;
  useIndependentOutputRows=false;
  llvm::errs()<<"graph: retrying with the original SRAM output rows: "<<error.what()<<"\n";
  return true;
}
bool GraphPolicy::retry(const GraphSramAllocationFailure &error,
                        const PlacementFeedback &feedback, const RetryLimits &limits) {
  if (feedback.usedPageFirst && allowPageFirst) {
    allowPageFirst=false;
    llvm::errs()<<"graph: retrying token-row-first placement: "<<error.what()<<"\n";
    return true;
  }
  // Tight-fit is the last attempt at the current page height. Never split
  // a single projection item, or change an explicitly requested height.
  if (tightFitMemory) {
    if (!limits.resizePages || feedback.effectiveWeightPageRows<=limits.minimumPageRows)
      return false;
    const I smaller=std::max(limits.minimumPageRows,
        (feedback.effectiveWeightPageRows/2/limits.alignment)*limits.alignment);
    if (weightPageRowLimit && smaller>=weightPageRowLimit) return false;
    weightPageRowLimit=smaller;
    tightFitMemory=false;
    llvm::errs()<<"graph: SRAM pressure; retry complete lowering with "
                <<weightPageRowLimit<<" rows per weight page: "<<error.what()<<"\n";
    return true;
  }
  // Shorten the lifetime of values before shrinking independent head
  // groups. All choices apply to SSA, before any device instructions exist.
  if (allowVectorOverlap && feedback.plannedVectorOverlap) {
    allowVectorOverlap=false;
    vectorFallbackReason=error.what();
  } else if (allowConvOverlap && feedback.plannedConvOverlap) {
    allowConvOverlap=false;
  } else if (retainNativeRhs && feedback.nativeRhsReuses) {
    retainNativeRhs=false;
  } else if (feedback.maxScaledMatvecHeadsUsed>1 &&
             (feedback.maxScaledMatvecHeadsUsed+1)/2<scaledMatvecHeadLimit) {
    scaledMatvecHeadLimit=(feedback.maxScaledMatvecHeadsUsed+1)/2;
    if (std::getenv("FTLPU_GRAPH_PROGRESS"))
      llvm::errs()<<"graph: SRAM pressure; retry scaled_matvec with at most "
                  <<scaledMatvecHeadLimit<<" heads per tile: "<<error.what()<<"\n";
  } else {
    tightFitMemory=true;
    llvm::errs()<<"graph: SRAM pressure; retry complete placement with tight-fit rows: "
                <<error.what()<<"\n";
  }
  return true;
}

bool PlacementChoices::downgrade(const ProjectionBandRetry &error) {
  if(!tryProjectionBands)return false;
  if(tryFirstAddBands && error.firstAdd)tryFirstAddBands=false;
  else tryProjectionBands=false;
  return true;
}
bool PlacementChoices::downgrade(const TerminalBandRetry &) {
  if(!tryTerminalBands)return false;
  tryTerminalBands=false;
  return true;
}
bool PlacementChoices::downgrade(const DelayedRowPlacementRetry &error) {
  if(error.next>=rowMode)return false;
  rowMode=error.next;
  return true;
}
} // namespace ftlpu::connected
