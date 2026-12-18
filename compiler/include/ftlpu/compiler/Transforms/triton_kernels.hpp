#pragma once

#include "llvm/ADT/StringRef.h"
#include "mlir/Pass/Pass.h"

#include <cstdint>
#include <memory>
#include <string>

namespace ftlpu::compiler {

struct TritonKernelOptions {
    std::string manifest;
    std::string tuning_table;
    std::string target_config;
    std::int64_t block_n = 0;
    std::string loop_order;
    bool reuse_weights = false;
    std::int64_t weight_bank = -1;
    std::string attention_schedule;
    std::string attention_projections;
};

inline bool is_triton_attention_projection_set(llvm::StringRef projections)
{
    return projections == "q" || projections == "k" || projections == "v" || projections == "qkv" || projections == "qkvo";
}

inline bool is_triton_loop_order(llvm::StringRef order)
{
    return order.size() == 3 && order.contains('m')
        && order.contains('n') && order.contains('k');
}

// Loops inside K retain their outputs across the K reduction. Loops outside K
// can reuse the accumulator once the preceding iteration finishes its output.
inline std::int64_t triton_linear_accumulator_rows(llvm::StringRef order,
    std::int64_t block_m, std::int64_t block_n)
{
    const auto reduction = order.find('k');
    const auto m_tiles = order.find('m') > reduction ? block_m / 32 : 1;
    const auto n_tiles = order.find('n') > reduction ? block_n / 64 : 1;
    return 32 * m_tiles * n_tiles;
}

std::unique_ptr<mlir::Pass> create_select_triton_kernels_pass(
    TritonKernelOptions options);

} // namespace ftlpu::compiler
