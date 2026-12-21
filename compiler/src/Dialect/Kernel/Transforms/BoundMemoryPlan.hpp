#pragma once

#include "ftlpu/compiler/Analysis/memory_resource_planner.hpp"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include <limits>
#include <stdexcept>

namespace ftlpu::connected {

// One ordered decision per allocation attempt, including optional misses.
// Requests are derived from the verified graph. A file may supply a chosen
// home, but never change a lifetime, queue interval or legal route.
class BoundMemoryPlan {
  using Request = compiler::analysis::MemoryResourceRequest;
  using Region = compiler::analysis::MemoryResourceRegion;
  using Resources = compiler::analysis::MemoryResourcePlanner;
  using Stats = compiler::analysis::MemoryResourceSearchStats;
  using Home = std::optional<Region>;

  static constexpr const char *versionKey = "ftlpu.bound_memory_version";
  static constexpr const char *recordsKey = "ftlpu.bound_output_allocations";
  llvm::SmallVector<mlir::Attribute> decisions;
  mlir::ArrayAttr supplied;
  size_t cursor = 0;
  bool recording = false;
  bool legacy = false;

  static mlir::DictionaryAttr describe(mlir::Builder &b, const Request &r,
                                       const Home &home, int64_t pairs,
                                       const Stats &stats, bool independent, bool old) {
    mlir::NamedAttrList a;
    a.set("name", b.getStringAttr(r.name));
    if (home) {
      a.set("slices", b.getDenseI64ArrayAttr(home->slices));
      a.set("banks", b.getDenseI64ArrayAttr(home->banks));
      a.set("hemispheres", b.getI64IntegerAttr(home->hemispheres));
      a.set("base_row", b.getI64IntegerAttr(home->base_row));
      a.set("search_counts", b.getDenseI64ArrayAttr(
          {stats.candidates, stats.storage_rejections, stats.queue_rejections}));
      a.set("independent_rows", b.getBoolAttr(independent));
    }
    if (!old) {
      llvm::SmallVector<int64_t> windows;
      for (const auto &access : r.queue_accesses) {
        windows.push_back(access.begin);
        windows.push_back(access.end);
      }
      a.set("lifetime", b.getDenseI64ArrayAttr({r.live_start, r.live_end}));
      a.set("queue_accesses", b.getDenseI64ArrayAttr(windows));
      a.set("reserve_queue", b.getBoolAttr(r.reserve_queue));
      a.set("requested_rows", b.getI64IntegerAttr(r.rows));
      a.set("reserved_rows", b.getI64IntegerAttr(home ? home->rows : 0));
      a.set("slice_pairs", b.getI64IntegerAttr(pairs));
    }
    return a.getDictionary(b.getContext());
  }

  static void extend(Home &home, Resources *probe) {
    if (!probe || !home || home->banks.size()!=1 || home->slices.size()!=4 ||
        home->rows > std::numeric_limits<int64_t>::max()/2) return;
    auto extended = *home;
    extended.rows *= 2;
    if (probe->reserve(extended)) home->rows = extended.rows;
  }

public:
  bool replaying() const { return bool(supplied); }
  void beginRecording() { recording = true; }
  void publish(mlir::Builder &b, mlir::func::FuncOp f) {
    f->setAttr(versionKey, b.getI64IntegerAttr(1));
    f->setAttr(recordsKey, b.getArrayAttr(decisions));
    recording = false;
  }

  void beginReplay(mlir::Builder &b, mlir::func::FuncOp f) {
    auto version = f->getAttr(versionKey);
    legacy = !version;
    if (!legacy && version != b.getI64IntegerAttr(1))
      throw std::runtime_error("unsupported bound Tensor memory version");
    supplied = f->getAttrOfType<mlir::ArrayAttr>(recordsKey);
    if (!supplied)
      throw std::runtime_error("missing Tensor output allocations; regenerate physical Tensor from the saved Plan");
  }
  mlir::DictionaryAttr peek() const {
    if (!supplied || cursor >= supplied.size()) return {};
    return llvm::dyn_cast<mlir::DictionaryAttr>(supplied[cursor]);
  }
  void finishReplay() {
    if (!supplied || cursor != supplied.size())
      throw std::runtime_error("unused bound Tensor output allocations");
    supplied = {};
  }

  template<class Select>
  Home bind(mlir::Builder &b, Resources &resources, const Request &r, int64_t allowedPairs,
            bool allowExtension, Stats &stats, bool &independent, Select select) {
    std::optional<Resources> probe;
    if (allowExtension) probe.emplace(resources);
    if (!supplied) {
      auto chosen = select();
      stats = resources.lastSearch();
      extend(chosen, probe ? &*probe : nullptr);
      int64_t pairs = 0;
      if (!chosen && allowedPairs && (chosen = resources.allocateSlicePairs(r, allowedPairs)))
        pairs = allowedPairs;
      if (recording) decisions.push_back(describe(b, r, chosen, pairs, stats, independent, false));
      return chosen;
    }

    const auto invalid = [&] {
      return std::runtime_error("invalid bound Tensor output allocation for " + r.name);
    };
    auto record = peek();
    if (!record || record.get("name") != b.getStringAttr(r.name)) throw invalid();
    ++cursor;
    if (!record.get("base_row")) {
      if (record != describe(b, r, {}, 0, stats, independent, legacy)) throw invalid();
      // Older snapshots recorded only the failed contiguous attempt.
      if (legacy && allowedPairs) return resources.allocateSlicePairs(r, allowedPairs);
      return {};
    }

    const auto integer = [&](llvm::StringRef key) {
      auto v = record.getAs<mlir::IntegerAttr>(key);
      if (!v || !v.getType().isSignlessInteger(64)) throw invalid();
      return v.getInt();
    };
    auto sp = record.getAs<mlir::DenseI64ArrayAttr>("slices");
    auto banks = record.getAs<mlir::DenseI64ArrayAttr>("banks");
    auto counts = record.getAs<mlir::DenseI64ArrayAttr>("search_counts");
    auto separate = record.getAs<mlir::BoolAttr>("independent_rows");
    const auto side = integer("hemispheres");
    const auto pairs = legacy ? 0 : integer("slice_pairs");
    if (!sp || !banks || side < 1 || side > 3 || !counts || counts.size()!=3 ||
        counts[0]<0 || counts[1]<0 || counts[2]<0 || !separate ||
        (pairs && pairs != allowedPairs)) throw invalid();

    Home chosen = Region{r.name, sp.asArrayRef().vec(), banks.asArrayRef().vec(),
                         static_cast<unsigned>(side), integer("base_row"), r.rows,
                         r.live_start, r.live_end, true, r.reserve_queue, r.queue_accesses};
    if (!resources.reserveBinding(r, *chosen, pairs)) throw invalid();
    if (!pairs) extend(chosen, probe ? &*probe : nullptr);
    stats.candidates = counts[0];
    stats.storage_rejections = counts[1];
    stats.queue_rejections = counts[2];
    independent = separate.getValue();
    if (record != describe(b, r, chosen, pairs, stats, independent, legacy)) throw invalid();
    return chosen;
  }
};
} // namespace ftlpu::connected
