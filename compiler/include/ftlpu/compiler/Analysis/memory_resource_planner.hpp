#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ftlpu::compiler::analysis {

// Model-independent physical resources. Lifetimes are half-open compiler
// stages, not estimates of DDR completion cycles. A MEM ICU belongs to one
// (hemisphere, slice, bank); storage residency and active queue use differ.
struct MemoryResourceLimits {
    int64_t slices;
    int64_t banks;
    int64_t rows;
    int64_t hemispheres = 2;
};

struct MemoryAccessInterval {
    int64_t begin;
    int64_t end;
};

struct MemoryResourceRegion {
    std::string name;
    std::vector<int64_t> slices;
    std::vector<int64_t> banks;
    unsigned hemispheres = 3; // bit 0 east, bit 1 west
    int64_t base_row = 0;
    int64_t rows = 0;
    int64_t live_start = 0;
    int64_t live_end = 1;
    bool storage = true;
    bool reserve_queue = false;
    // Empty preserves the conservative whole-residency queue reservation.
    // Nonempty intervals cover complete non-preemptible instruction domains.
    std::vector<MemoryAccessInterval> queue_accesses;
};

// A lowering supplies ordered, legal layout/route candidates, never an
// unchecked address. The planner owns row search and all resource checks.
// Multiple banks/hemispheres in one candidate are allocated atomically.
struct MemoryResourceCandidate {
    std::vector<int64_t> slices;
    std::vector<int64_t> banks;
    unsigned hemispheres = 3;
    int64_t min_row = 0;
};

struct MemoryResourceRequest {
    std::string name;
    int64_t rows = 0;
    int64_t live_start = 0;
    int64_t live_end = 1;
    bool reserve_queue = false;
    std::vector<MemoryResourceCandidate> candidates;
    bool search_rows = false;
    std::vector<int64_t> row_candidates;
    // Short-lived transport buffers prefer low rows across all routes;
    // retained tensors normally prefer their producer/consumer route first.
    bool prefer_low_rows = false;
    std::vector<MemoryAccessInterval> queue_accesses;
    // Used by a bounded restart from SSA, never to relocate committed homes.
    bool prefer_tight_fit = false;
};

struct MemoryResourceSearchStats {
    int64_t candidates = 0;
    int64_t capacity_rejections = 0;
    int64_t storage_rejections = 0;
    int64_t queue_rejections = 0;
    std::string blocking_region;
};

class MemoryResourcePlanner {
public:
    explicit MemoryResourcePlanner(MemoryResourceLimits limits) : limits_(limits) {}

    // A snapshot can contain overlapping aliases or workspace descriptions.
    // Import their union without treating them as new allocations. Every
    // region must still be physically valid. New allocations use reserve().
    bool addConstraint(MemoryResourceRegion region);
    bool reserve(MemoryResourceRegion region);
    std::optional<MemoryResourceRegion> allocate(const MemoryResourceRequest& request);
    const MemoryResourceSearchStats& lastSearch() const { return stats_; }
    const std::vector<MemoryResourceRegion>& regions() const { return regions_; }
    std::string failureDescription() const;

private:
    bool valid(const MemoryResourceRegion& region) const;
    bool conflicts(const MemoryResourceRegion& region);
    MemoryResourceLimits limits_;
    std::vector<MemoryResourceRegion> regions_;
    MemoryResourceSearchStats stats_;
};

} // namespace ftlpu::compiler::analysis
