#pragma once

#include "ftlpu/compiler/Dialect/Tensor/Analysis/physical_memory_allocator.hpp"
#include <vector>

namespace ftlpu::compiler::analysis {

// The current native chunkwise implementation owns a mirrored bank-0 arena
// from ingress until its output/state copies drain. These are its physical
// ABI requirements, shared by strategy selection and Tensor memory planning.
// In particular, the transposed incoming state survives KS through QS in
// rows 5000..5511 of the coefficient/copy pair. It cannot alias graph values
// or an asynchronously prefetched weight page during that interval.
inline std::vector<tensor::PhysicalAllocation> native_gdn_workspace() {
    constexpr int64_t stateTransposePair = 50;
    std::vector<tensor::PhysicalAllocation> result;
    for (int64_t pair = 0; pair <= stateTransposePair; pair += 2)
        result.push_back({"native_gdn.arena." + std::to_string(pair),
            {pair, pair + 1}, 0, pair == stateTransposePair ? 6144 : 4096,
            0, 1, true, 0});
    return result;
}

inline bool native_gdn_workspace_fits(const target::LPUTargetModel& target,
                                      std::string& reason) {
    tensor::PhysicalMemoryAllocator allocator(target);
    for (const auto& request : native_gdn_workspace())
        if (mlir::failed(allocator.reserve(request))) {
            reason = request.name + " requires mirrored bank " +
                std::to_string(request.bank) + ", slices " +
                std::to_string(request.slices.front()) + ".." +
                std::to_string(request.slices.back()) + ", rows [0," +
                std::to_string(request.rows) + ") with exclusive MEM queues";
            return false;
        }
    // This native schedule still uses the compiled SXM edge and MEM grouping
    // to time its short transpose domains. A different transport geometry
    // must use target-aware public emitters, even if the arena has enough RAM.
    if (target.memory().bytes_per_word != 32 || target.throughput().mxm_rows != 32 ||
        target.streams().mem_slices_per_register_group != hw::kMemSlicesPerGroup ||
        target.streams().system_register_columns != hw::kSystemStreamRegisterColumns) {
        reason = "native GDN transpose/compute transport geometry differs from its fixed native ABI";
        return false;
    }
    reason.clear();
    return true;
}

} // namespace ftlpu::compiler::analysis
