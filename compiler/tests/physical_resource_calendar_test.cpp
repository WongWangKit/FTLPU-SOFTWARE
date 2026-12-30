#include "../src/Dialect/Kernel/Transforms/PhysicalResourceCalendar.hpp"
#include <cstdlib>

namespace {
using Calendar = ftlpu::compiler::analysis::PhysicalResourceCalendar;
using Region = Calendar::Region;
using Cycle = Calendar::Cycle;

void check(bool valid) {
  if (!valid)
    std::abort();
}

Region region(Cycle start, Cycle end, bool closed = true) {
  Region out;
  out.first = start;
  out.end = end;
  out.closed = closed;
  return out;
}

Cycle placed(const Calendar &c, const Region &r, Cycle floor = 0) {
  std::string reason;
  auto delta = c.place(r, floor, reason);
  check(!reason.empty() && delta <= 0);
  return r.first + delta;
}

void streams() {
  Calendar c;
  auto producer = region(50, 100);
  producer.reserveStream(18, 50, 60);
  producer.reserveStream(18, 90, 100);
  c.commit(producer, -10);
  check(c.usesStream(18) && !c.usesStream(50));
  check(!c.streamReady(18, 89) && c.streamReady(18, 90));
  auto capture = region(120, 150);
  capture.reserveStream(18, 120, 150);
  check(placed(c, capture, 40) == 50); // exactly fits the hole
  check(placed(c, capture, 51) == 90);
  capture.closed = false;
  check(placed(c, capture) == 90);
  capture.closed = true;
  auto peer = region(52, 66);
  peer.reserveStream(19, 52, 66);
  c.commit(peer, 0);
  capture.reserveStream(19, 120, 150);
  check(placed(c, capture, 40) == 90); // SR19 shifts SR18 into second interval
  c.reset(20);
  check(placed(c, capture) == 20 && !c.usesStream(18));
  producer.closed = false;
  c.commit(producer, 0);
  check(placed(c, capture) == 100);
}

void memory() {
  Calendar c;
  constexpr Region::MemoryTiming limits{12, 38, 2048, 20, true};
  auto write = region(50, 80);
  write.reserveMemory(limits, 0, 4, 0, 50, 80, 0, 19, false, true, false,
                      false);
  c.commit(write, 0);
  check(write.usesSlice(4) && !write.usesSlice(40));
  auto read = [&](Cycle side, Cycle bank, Cycle row) {
    auto r = region(150, 160);
    r.reserveMemory(limits, side, 4, bank, 150, 160, row, row, true, false,
                    false, false);
    return r;
  };
  check(placed(c, read(0, 0, 19)) == 92); // RAW plus ICU refill
  check(placed(c, read(0, 0, -1)) == 92); // unresolved row
  check(placed(c, read(0, 0, 20)) == 0);  // disjoint, closed
  check(placed(c, read(0, 0, 20), 81) == 92);
  check(placed(c, read(0, 1, 0), 50) == 80); // port shared across banks
  check(placed(c, read(1, 0, 0), 50) == 50); // opposite side
  Calendar queued;
  queued.commit(read(0, 0, 12), -50);
  auto later = region(220, 250);
  later.reserveMemory(limits, 0, 4, 0, 220, 250, 12, 17, false, true, false,
                      false);
  check(placed(queued, later) == 122); // WAR
  queued.commit(later, -98);
  check(placed(queued, later) == 164); // WAW
  Calendar delayed;
  auto w = region(60, 90);
  w.reserveMemory(limits, 0, 4, 0, 60, 90, 0, 19, true, false, false, true);
  delayed.commit(w, 0);
  check(placed(delayed, read(0, 1, 40), 90) == 128); // delay3 on shared port
  Calendar separate(Calendar::MemoryPorts::IndependentBanks);
  separate.commit(write, 0);
  check(placed(separate, read(0, 1, 0), 50) == 50);
  check(placed(separate, read(0, 0, 40), 50) == 92);
  check(placed(separate, read(0, 0, 0), 50) == 92);
  separate.reset(20);
  separate.commit(w, 0);
  check(placed(separate, read(0, 0, 40), 90) == 128);
  check(placed(separate, read(0, 1, 40), 90) == 90);
  auto busy = read(0, 1, 40);
  busy.reserveStream(6, 150, 160);
  auto sender = region(90, 127);
  sender.reserveStream(6, 90, 127);
  separate.commit(sender, 0);
  check(placed(separate, busy, 90) == 127);
  Calendar paired;
  auto train = region(5, 90);
  train.reserveMemory(limits, 0, 4, 0, 5, 90, 0, 19, true, false, true, false);
  paired.commit(train, 0);
  check(placed(paired, read(0, 0, 40), 90) == 128);
  check(placed(paired, read(0, 1, 40), 90) == 90);
}

void adjacentRanges() {
  constexpr auto step = Calendar::rowStep(20, 0, 128);
  static_assert(step == 4 && Calendar::rowStep(20, 0) == 20 &&
                Calendar::rowStep(20, 64, 80) == 4 &&
                Calendar::rowStep(20, 0, 127) == 1);
  constexpr Region::MemoryTiming geometry{12, 38, 2048, step, false};
  Calendar c;
  auto transfer = [&](Cycle first, Cycle last, Cycle when, bool read,
                      Region::MemoryTiming grid) {
    auto r = region(when, when + 320);
    r.reserveMemory(grid, 0, 16, 1, when, when + 320, first, last,
                    read, !read, false, read);
    return r;
  };
  c.commit(transfer(816, 1135, 0, false, geometry), 0);
  c.commit(transfer(1136, 1455, 800, false, geometry), 0);
  auto candidate = transfer(816, 1135, 1500, true, geometry);
  // A full reverse read fits before the next write. Late issue must
  // still pay all superlanes and respect both the bank and its refill.
  check(placed(c, candidate) == 332);
  check(placed(c, candidate, 442) == 442);
  check(placed(c, candidate, 443) == 1132);
  check(placed(c, transfer(817, 1136, 1500, true, geometry)) == 1132);
  check(placed(c, transfer(-1, 1135, 1500, true, geometry)) == 1132);
  Region::MemoryTiming old = geometry;
  old.bucket = 20;
  auto stale = transfer(816, 1135, 1500, true, old);
  for (bool commit : {false, true}) {
    bool rejected = false;
    try {
      if (commit) c.commit(stale, 0);
      else (void)placed(c, stale);
    } catch (const std::invalid_argument &) { rejected = true; }
    check(rejected);
  }
  c.reset(1132);
  check(placed(c, stale) == 1132);
}

void burstHandoffs() {
  using Ports = Calendar::MemoryPorts;
  for (Cycle a : {-1, 0, 1, 2}) {
    for (Cycle b : {-1, 0, 1, 2}) {
      check(!Calendar::independentQueues(Ports::SharedSlice, 2, a, b));
      check(!Calendar::independentQueues(Ports::IndependentBanks, 1, a, b));
      check(Calendar::independentQueues(Ports::IndependentBanks, 2, a, b) ==
            ((a == 0 && b == 1) || (a == 1 && b == 0)));
    }
  }
  const auto fits = [](Cycle dst, Cycle at, Cycle refill, Cycle flight) {
    return Calendar::drainedRowHandoff(2048, 320, 640, dst, 8, at, refill, flight);
  };
  check(fits(640, 348, 12, 20));
  check(!fits(640, 347, 12, 20)); // last superlane
  check(fits(320, 366, 38, 20));
  check(!fits(320, 365, 38, 20)); // ICU refill
  check(fits(960, 348, 12, 20));
  for (Cycle dst : {-1, 321, 639, 641, 959, 1729})
    check(!fits(dst, 4096, 12, 20));
  check(fits(1728, 348, 20, 20));
  check(!Calendar::drainedRowHandoff(100, 20, 0, 0, -1, 42, 2, 2));
  check(!Calendar::drainedRowHandoff(100, 0, 0, 0, 0, 42, 2, 2));
  check(!Calendar::drainedRowHandoff(100, 20, 90, 0, 0, 42, 2, 2));
  check(!Calendar::drainedRowHandoff(100, 20, 20, 0, 43, 42, 2, 2));
}

void state() {
  Calendar c;
  auto vxm = region(150, 160);
  vxm.reserveVxm(150, 172);
  c.commit(vxm, -50);
  check(placed(c, vxm) == 0);
  vxm.usesVxmState = true;
  check(placed(c, vxm) == 122);
  c.commit(vxm, -28);
  vxm.usesVxmState = false;
  check(placed(c, vxm) == 144);
  auto other = region(200, 210);
  other.reserveUnit("mxm.0", 200, 210);
  c.commit(other, -30);
  check(placed(c, other) == 180);
  other.fenceReason = "synchronization";
  check(placed(c, other) == 200);
  c.commit(other, 0);
  check(c.fenceCycle() == 210);
}
} // namespace

int main() {
  streams();
  memory();
  adjacentRanges();
  burstHandoffs();
  state();
}
