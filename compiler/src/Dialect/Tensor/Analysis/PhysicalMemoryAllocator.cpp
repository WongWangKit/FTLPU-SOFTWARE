#include "ftlpu/compiler/Dialect/Tensor/Analysis/physical_memory_allocator.hpp"
#include "llvm/ADT/STLExtras.h"

namespace ftlpu::compiler::tensor {

// Compatibility adapter for Tensor layouts. All physical validation and
// address/queue/lifetime decisions live in the common resource planner.
mlir::LogicalResult PhysicalMemoryAllocator::reserve(PhysicalAllocation allocation)
{
    if (!resources_.reserve({allocation.name,
            {allocation.slices.begin(),allocation.slices.end()}, {allocation.bank},3,
            allocation.base_row,allocation.rows,allocation.live_start,
            allocation.live_end,true,allocation.reserve_slice_port}))
        return mlir::failure();
    allocations_.push_back(std::move(allocation));
    return mlir::success();
}

mlir::FailureOr<PhysicalAllocation> PhysicalMemoryAllocator::allocate(
    const PhysicalAllocationRequest& request)
{
    if (request.slice_count<=0 || request.slice_count>int64_t(request.candidate_slices.size()))
        return mlir::failure();
    analysis::MemoryResourceRequest resource;
    resource.name=request.name;
    resource.rows=request.rows;
    resource.live_start=request.live_start;
    resource.live_end=request.live_end;
    resource.reserve_queue=request.reserve_slice_port;
    resource.search_rows=request.allow_row_search;
    const int64_t defaultBank=0;
    const auto banks=request.candidate_banks.empty()
        ? llvm::ArrayRef<int64_t>(defaultBank):request.candidate_banks;
    for (int64_t bank:banks)
        for (size_t first=0;first+request.slice_count<=request.candidate_slices.size();++first) {
            const auto slices=request.candidate_slices.slice(first,request.slice_count);
            bool legal=true;
            for (size_t i=0;i<slices.size();++i)
                if ((i && slices[i]!=slices[i-1]+1)
                    || llvm::is_contained(request.excluded_slices,slices[i])) legal=false;
            if (legal) resource.candidates.push_back({{slices.begin(),slices.end()},
                {bank},3,request.base_row});
        }
    const auto result=resources_.allocate(resource);
    if (!result) return mlir::failure();
    PhysicalAllocation allocation{result->name,
        llvm::SmallVector<int64_t,16>(result->slices.begin(),result->slices.end()),
        result->base_row,result->rows,result->live_start,result->live_end,
        result->reserve_queue,result->banks.front()};
    allocations_.push_back(allocation);
    return allocation;
}
} // namespace ftlpu::compiler::tensor
