#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <set>
#include <string>
#include <utility>

namespace ftlpu::compiler::analysis {

// Resource keys are the names emitted in the schedule report. Ordering is
// attached at reservation time, never inferred by parsing those names.
class PhysicalResourceCalendar {
public:
  using Cycle = std::int64_t;
  using Window = std::pair<Cycle, Cycle>;

  // A calendar covers one unbroken physical domain. Select the port model
  // once so a committed access and a candidate cannot disagree on sharing.
  enum class MemoryPorts { SharedSlice, IndependentBanks };
  // A negative bank means the reservation covers the entire slice. Only
  // explicitly mapped accesses may use the target's independent bank ports.
  static constexpr bool independentQueues(MemoryPorts policy, Cycle banks,
                                          Cycle left, Cycle right) {
    return policy == MemoryPorts::IndependentBanks && left >= 0 &&
           left < banks && right >= 0 && right < banks && left != right;
  }

  // Prove a handoff within a rigid region before placing the region.
  // Both commands must already describe one ascending unit-stride burst on
  // the same queue. Drop partial overlaps even if the queue would be free:
  // an in-place handoff must transfer the entire original row range.
  static constexpr bool drainedRowHandoff(Cycle depth, Cycle rows,
                                          Cycle source, Cycle destination,
                                          Cycle read, Cycle write,
                                          Cycle refill, Cycle flight) {
    if (rows <= 0 || rows > depth || source < 0 || destination < 0 ||
        source > depth - rows || destination > depth - rows || read < 0 ||
        write < read || refill < 0 || flight < 0 || write - read < rows)
      return false;
    return write - read - rows >= std::max(refill, flight) &&
           (source == destination || source + rows <= destination ||
            destination + rows <= source);
  }

  // Keep adjacent stripes distinct, including partial dot products.
  // Zero strides do not constrain the partition. This affects address
  // hazards only, never the hardware port, issue rate or drain time.
  static constexpr Cycle rowStep(Cycle tileRows, Cycle fifoRows,
                                 Cycle productRows = 0) {
    return std::max<Cycle>(1, std::gcd(tileRows, std::gcd(fifoRows, productRows)));
  }
  PhysicalResourceCalendar() = default;
  explicit PhysicalResourceCalendar(MemoryPorts ports) : memoryPorts(ports) {}

private:
  using Intervals = std::map<Cycle, Cycle>;
  static void insert(Intervals &intervals, Cycle begin, Cycle end) {
    auto it = intervals.lower_bound(begin);
    if (it != intervals.begin() && std::prev(it)->second >= begin)
      it = std::prev(it);
    while (it != intervals.end() && it->first <= end) {
      begin = std::min(begin, it->first);
      end = std::max(end, it->second);
      it = intervals.erase(it);
    }
    intervals.emplace_hint(it, begin, end);
  }

  static std::string sr(Cycle id) { return "sr." + std::to_string(id); }
  enum class Ordering { Fixed, Memory, SharedPort, Stream, Vxm };
  struct Reservation {
    Ordering order;
    Window envelope;
    Intervals uses;

    // An open region may carry a live SR value across apparent holes.
    // For a closed stream every event already includes its flight.
    template <class Visitor> void visit(bool closed, Visitor visit) const {
      if (closed && order == Ordering::Stream) {
        for (const auto &[start, end] : uses)
          visit(start, end);
      } else
        visit(envelope.first, envelope.second);
    }
  };
  using Bucket = std::pair<std::string, Cycle>;
  struct Touches {
    std::optional<Window> reads, writes;
    static void include(std::optional<Window> &w, Cycle first, Cycle end) {
      if (!w)
        w = Window{first, end};
      else {
        w->first = std::min(w->first, first);
        w->second = std::max(w->second, end);
      }
    }
  };

public:
  // A region translates as one rigid body. All times and reservations
  // are half-open. lastRow in reserveMemory is an inclusive address.
  class Region {
    friend class PhysicalResourceCalendar;
    std::map<std::string, Reservation> windows;
    std::map<Bucket, Touches> rows;
    std::optional<Window> partition;
    std::set<Cycle> memorySlices;

    void reserve(const std::string &key, Cycle from, Cycle until,
                 Ordering order) {
      auto [it, added] =
          windows.try_emplace(key, Reservation{order, {from, until}, {}});
      auto &held = it->second;
      if (!added) {
        held.envelope.first = std::min(held.envelope.first, from);
        held.envelope.second = std::max(held.envelope.second, until);
      }
      if (order == Ordering::Stream)
        insert(held.uses, from, until);
    }

    bool ordered(const Reservation &r) const {
      return !closed || r.order == Ordering::Fixed ||
             (r.order == Ordering::Vxm && usesVxmState);
    }

  public:
    Cycle first = std::numeric_limits<Cycle>::max(), end = 0;
    std::string fenceReason;
    bool closed = false;
    bool usesVxmState = false;
    bool empty() const { return windows.empty(); }
    bool usesStream(Cycle id) const { return windows.count(sr(id)); }
    bool usesSlice(Cycle id) const { return memorySlices.count(id); }
    void reserveUnit(const std::string &unit, Cycle begin, Cycle until) {
      reserve(unit, begin, until, Ordering::Fixed);
    }
    void reserveVxm(Cycle begin, Cycle until) {
      reserve("vxm.chain", begin, until, Ordering::Vxm);
    }
    void reserveStream(Cycle id, Cycle begin, Cycle until) {
      reserve(sr(id), begin, until, Ordering::Stream);
    }
    struct MemoryTiming {
      Cycle refill, skew, depth, bucket;
      bool paired;
    };
    void reserveMemory(const MemoryTiming &timing, Cycle side, Cycle slice,
                       Cycle bank, Cycle begin, Cycle until, Cycle firstRow,
                       Cycle lastRow, bool reading, bool writing,
                       bool prefetched, bool delayed) {
      const Window grid{timing.depth, timing.bucket};
      if (timing.bucket < 1 || timing.depth < 1 || (partition && *partition != grid))
        throw std::invalid_argument("inconsistent SRAM partition in region");
      partition = grid;
      const auto port =
          "mem." + std::to_string(side) + "." + std::to_string(slice);
      const auto queue = port + ".bank" + std::to_string(bank);
      memorySlices.insert(slice);
      // Bank ICUs refill independently. Delay3 may still be crossing the
      // last superlane while a short instruction starts on the same port.
      const auto release = delayed ? until + timing.skew : until;
      reserve(queue, begin,
              std::max(release, prefetched ? until : until + timing.refill),
              Ordering::Memory);
      reserve(port + ".port", begin, release, Ordering::SharedPort);
      if (timing.paired && timing.skew > 0)
        reserve(queue + ".drain", prefetched ? until : begin,
                prefetched ? until + timing.skew : until, Ordering::Memory);

      // Unknown or relocated address domains conservatively touch the
      // whole bank. Bucketing never shortens port or queue reservations.
      if (firstRow < 0 || lastRow >= timing.depth || lastRow < firstRow) {
        firstRow = 0;
        lastRow = timing.depth - 1;
      }
      for (Cycle i = firstRow / timing.bucket; i <= lastRow / timing.bucket;
           ++i) {
        auto &t = rows[{queue, i}];
        if (reading)
          Touches::include(t.reads, begin, until);
        if (writing)
          Touches::include(t.writes, begin, until);
      }
    }
  };

  Cycle fenceCycle() const { return fence; }
  bool usesStream(Cycle id) const { return calendar.count(sr(id)); }
  bool streamReady(Cycle id, Cycle ready) const {
    auto prior = calendar.find(sr(id));
    return prior == calendar.end() || prior->second.release <= ready;
  }
  void reset(Cycle end) {
    fence = std::max(fence, end);
    calendar.clear();
    rowRelease.clear();
    partition.reset();
  }

  // Placement is side-effect free. Only a chosen translation is committed.
  Cycle place(const Region &region, Cycle floor, std::string &limiter) const {
    if (!region.fenceReason.empty() || region.empty()) {
      limiter = region.fenceReason.empty() ? "empty" : region.fenceReason;
      return 0;
    }
    checkPartition(region);
    Cycle delta = std::max(floor, fence) - region.first;
    limiter = "region_floor";
    const auto require = [&](Cycle after, const std::string &reason) {
      if (after > delta) {
        delta = after;
        limiter = reason;
      }
    };
    for (const auto &[key, touch] : region.rows) {
      const auto prior = rowRelease.find(key);
      if (prior == rowRelease.end())
        continue;
      const auto [lastRead, lastWrite] = prior->second;
      if (touch.reads)
        require(lastWrite - touch.reads->first, key.first + ".RAW");
      if (touch.writes)
        require(std::max(lastWrite, lastRead) - touch.writes->first,
                key.first + ".WAR_WAW");
    }
    for (const auto &[key, r] : region.windows) {
      auto it = calendar.find(key);
      if (it == calendar.end())
        continue;
      const auto &prior = it->second;
      if (region.ordered(r))
        require(prior.release - r.envelope.first, key);
      else if (prior.ordered)
        require(*prior.ordered - r.envelope.first, key);
    }
    if (region.closed) {
      // A shift to avoid one resource may collide with another. Raise
      // delta until the complete region fits or no advance is possible.
      Cycle previous;
      do {
        previous = delta;
        for (const auto &[key, r] : region.windows) {
          auto found = calendar.find(key);
          if (found == calendar.end())
            continue;
          const auto &intervals = found->second.busy;
          r.visit(region.closed, [&](Cycle first, Cycle last) {
            const Cycle begin = first + delta, end = last + delta;
            auto it = intervals.lower_bound(begin);
            if (it != intervals.begin() && std::prev(it)->second > begin)
              --it;
            if (it != intervals.end() && it->first < end)
              require(it->second - first, key);
          });
        }
      } while (delta != previous && delta < 0);
    }
    // Envelopes can overestimate holds in an already verified program.
    return std::min<Cycle>(0, delta);
  }

  void commit(const Region &region, Cycle delta) {
    if (!region.fenceReason.empty()) {
      reset(region.end + delta);
      return;
    }
    checkPartition(region);
    if (region.partition)
      partition = region.partition;
    for (const auto &[key, r] : region.windows) {
      // The queue already holds this bank through its last use, delay
      // and refill. Keep the additional slice interlock unless every
      // instruction in this calendar targets a dedicated bank ICU.
      if (r.order == Ordering::SharedPort &&
          memoryPorts == MemoryPorts::IndependentBanks)
        continue;
      auto &prior = calendar[key];
      const Cycle end = r.envelope.second + delta;
      prior.release = std::max(prior.release, end);
      if (region.ordered(r))
        prior.ordered = std::max(prior.ordered.value_or(0), end);
      r.visit(region.closed, [&](Cycle first, Cycle last) {
        insert(prior.busy, first + delta, last + delta);
      });
    }
    for (const auto &[key, touch] : region.rows) {
      auto &release = rowRelease[key];
      if (touch.reads)
        release.first = std::max(release.first, touch.reads->second + delta);
      if (touch.writes)
        release.second = std::max(release.second, touch.writes->second + delta);
    }
  }

private:
  struct History {
    Cycle release = 0;
    std::optional<Cycle> ordered;
    Intervals busy;
  };
  std::map<std::string, History> calendar;
  std::map<Bucket, Window> rowRelease;
  std::optional<Window> partition;
  void checkPartition(const Region &region) const {
    if (region.partition && partition && *partition != *region.partition)
      throw std::invalid_argument("inconsistent SRAM partition in calendar");
  }
  MemoryPorts memoryPorts = MemoryPorts::SharedSlice;
  Cycle fence = 0;
};
} // namespace ftlpu::compiler::analysis
