#include "../src/Dialect/Kernel/Transforms/BoundMemoryPlan.hpp"
#include "mlir/IR/OwningOpRef.h"

using namespace ftlpu::compiler::analysis;
using ftlpu::connected::BoundMemoryPlan;

static void require(bool ok) {
  if (!ok) throw std::runtime_error("bound memory contract failed");
}

int main() {
  mlir::MLIRContext context;
  context.loadDialect<mlir::func::FuncDialect>();
  mlir::Builder b(&context);
  mlir::OwningOpRef<mlir::func::FuncOp> fn(
      mlir::func::FuncOp::create(b.getUnknownLoc(), "split", b.getFunctionType({}, {})));

  MemoryResourceRequest r{"value", 80, 1, 5, true};
  r.queue_accesses = {{1, 2}, {4, 5}};
  r.candidates = {{{0, 1, 2, 3}, {0}, 3, 0}, {{4, 5, 6, 7}, {0}, 3, 8}};
  MemoryResourcePlanner base({12, 2, 128, 2});
  require(base.addConstraint({"blocked", {2, 3, 4, 5}, {0}, 3, 0, 128, 0, 6}));
  require(base.addConstraint({"gap", {6}, {0}, 1, 0, 0, 2, 4, false, true}));
  auto resources = base;
  BoundMemoryPlan writer;
  writer.beginRecording();
  MemoryResourceSearchStats stats;
  bool independent = false;
  const auto home = writer.bind(b, resources, r, 2, false, stats, independent, [&] {
    return resources.allocate(r);
  });
  require(home && home->slices == std::vector<int64_t>{0, 1, 6, 7} && home->base_row == 8);
  writer.publish(b, *fn);

  // Make a second contiguous home available. Replaying the record must
  // neither search for a better route nor recompute the pair fallback.
  MemoryResourcePlanner replay({12, 2, 128, 2});
  BoundMemoryPlan reader;
  reader.beginReplay(b, *fn);
  const auto copy = reader.bind(b, replay, r, 2, false, stats, independent,
      []() -> std::optional<MemoryResourceRegion> {
        throw std::runtime_error("unexpected placement search");
      });
  reader.finishReplay();
  require(copy && copy->slices == home->slices && copy->base_row == home->base_row);
  require(replay.regions().size() == 1);
  require(!replay.reserveBinding(r, *home, 2));

  const auto reject = [&](auto mutate) {
    auto bad = *home;
    mutate(bad);
    require(!base.reserveBinding(r, bad, 2));
    require(base.regions().size() == 2);
  };
  reject([](auto &v) { v.banks = {1}; });
  reject([](auto &v) { v.hemispheres = 1; });
  reject([](auto &v) { v.slices = {6, 7, 0, 1}; });
  reject([](auto &v) { v.slices = {0, 1, 2, 3}; });
  reject([](auto &v) { v.slices = {0, 1, 8, 9}; });
  reject([](auto &v) { v.slices = {0, 1, 0, 1}; });
  reject([](auto &v) { v.base_row = 7; });
  reject([](auto &v) { v.base_row = std::numeric_limits<int64_t>::max(); });
  reject([](auto &v) { ++v.live_end; });
  reject([](auto &v) { v.queue_accesses.clear(); });
  require(!base.reserveBinding(r, *home));
  auto busy = base;
  require(busy.addConstraint({"busy", {0}, {0}, 2, 0, 0, 4, 5, false, true}));
  require(!busy.reserveBinding(r, *home, 2));
  require(base.reserveBinding(r, *home, 2));
}
