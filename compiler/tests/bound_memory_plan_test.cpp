#include "ftlpu/compiler/Analysis/memory_resource_planner.hpp"
#include <limits>
#include <stdexcept>

using namespace ftlpu::compiler::analysis;

static void require(bool ok) {
  if (!ok) throw std::runtime_error("bound memory contract failed");
}

int main() {
  MemoryResourceRequest r{"value", 80, 1, 5, true};
  r.queue_accesses = {{1, 2}, {4, 5}};
  r.candidates = {{{0, 1, 2, 3}, {0}, 3, 0}, {{4, 5, 6, 7}, {0}, 3, 8}};
  MemoryResourcePlanner base({12, 2, 128, 2});
  require(base.addConstraint({"blocked", {2, 3, 4, 5}, {0}, 3, 0, 128, 0, 6}));
  require(base.addConstraint({"gap", {6}, {0}, 1, 0, 0, 2, 4, false, true}));
  auto resources = base;
  require(!resources.allocate(r));
  const auto home = resources.allocateSlicePairs(r, 2);
  require(home && home->slices == std::vector<int64_t>{0, 1, 6, 7} && home->base_row == 8);
  // A fresh search could choose a contiguous home. Reserving a fixed
  // route must preserve both pairs and the original row instead.
  MemoryResourcePlanner replay({12, 2, 128, 2});
  auto fresh = replay;
  const auto contiguous = fresh.allocate(r);
  require(contiguous && contiguous->slices == r.candidates.front().slices);
  require(replay.reserveBinding(r, *home, 2));
  require(replay.regions().size() == 1);
  const auto &copy = replay.regions().front();
  require(copy.slices == home->slices && copy.base_row == home->base_row);
  require(replay.lastSearch().candidates == 0);
  require(!replay.reserveBinding(r, *home, 2));
  MemoryResourcePlanner fixed({12, 2, 128, 2});
  require(fixed.reserveBinding(r, *contiguous));
  require(!fixed.reserveBinding(r, *contiguous));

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
  reject([](auto &v) { --v.rows; });
  reject([](auto &v) { ++v.live_start; });
  reject([](auto &v) { ++v.live_end; });
  reject([](auto &v) { v.reserve_queue = false; });
  reject([](auto &v) { ++v.queue_accesses.front().end; });
  reject([](auto &v) { v.queue_accesses.clear(); });
  require(!base.reserveBinding(r, *home));
  auto busy = base;
  require(busy.addConstraint({"busy", {0}, {0}, 2, 0, 0, 4, 5, false, true}));
  require(!busy.reserveBinding(r, *home, 2));
  require(base.reserveBinding(r, *home, 2));
}
