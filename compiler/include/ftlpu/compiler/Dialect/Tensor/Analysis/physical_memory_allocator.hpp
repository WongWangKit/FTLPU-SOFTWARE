#pragma once

#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/compiler/Analysis/memory_resource_planner.hpp"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Support/LogicalResult.h"

#include <cstdint>
#include <string>

namespace ftlpu::compiler::tensor {

struct PhysicalAllocation {
    std::string name;
    llvm::SmallVector<int64_t, 16> slices;
    int64_t base_row;
    int64_t rows;
    int64_t live_start;
    int64_t live_end;
    bool reserve_slice_port = true;
    int64_t bank = 0;
};

struct PhysicalAllocationRequest {
    std::string name;
    int64_t slice_count;
    int64_t base_row;
    int64_t rows;
    int64_t live_start;
    int64_t live_end;
    llvm::ArrayRef<int64_t> candidate_slices;
    bool reserve_slice_port = true;
    llvm::ArrayRef<int64_t> candidate_banks;
    // Slices which are storage-compatible but unavailable to this request
    // because a concurrently accessed buffer already owns their MEM ICU.
    llvm::ArrayRef<int64_t> excluded_slices;
    // Search legal row intervals at/above base_row as well as candidate
    // slices. Queue exclusivity and lifetimes still apply at every candidate.
    bool allow_row_search = false;
};

// Allocates byte planes with interval reuse. Lifetimes are half-open and are
// compiler stages rather than cycles; cycle-level queue conflicts are handled
// by the Schedule verifier.
class PhysicalMemoryAllocator {
public:
    explicit PhysicalMemoryAllocator(const target::LPUTargetModel& target)
        : resources_({target.memory().slices_per_hemisphere,
              target.memory().banks_per_slice, target.memory().words_per_bank}) {}

    mlir::LogicalResult reserve(PhysicalAllocation allocation);
    mlir::FailureOr<PhysicalAllocation> allocate(
        const PhysicalAllocationRequest& request);

    llvm::ArrayRef<PhysicalAllocation> allocations() const {
        return allocations_;
    }

private:
    analysis::MemoryResourcePlanner resources_;
    llvm::SmallVector<PhysicalAllocation, 32> allocations_;
};

} // namespace ftlpu::compiler::tensor
