#pragma once
#include "ftlpu/software/runtime/c2c_weight_pager.hpp"
#include <span>

namespace ftlpu::software::runtime {

// Immutable DDR table: one row stores all low BF16 bytes, then all high bytes.
// Conversion/byte-plane packing is an offline weight-import operation.
struct RowTableInput {
    std::uint64_t ddr_base{};
    std::uint64_t table_rows{};
    std::uint64_t row_elements{};
    std::uint64_t row_stride_bytes{};
    std::vector<std::uint64_t> indices;
    // When linked ahead of execution, these descriptors already contain the
    // DDR sources and the physical destination for this exact consumer binding.
    std::vector<C2cWeightPage> linked_pages{};
    // Device-resident little-endian u32 index array, populated by its producer.
    std::optional<std::uint64_t> index_ddr_base{};
    std::size_t device_index_count{};
};

// Resolve external addresses into the compiler-selected binding. Never reads
// or gathers table payload on the host; only address metadata is processed.
std::vector<C2cWeightPage> plan_row_table_ingress(
    const BinaryBinding&, const RowTableInput&, const ExecutableHardwareConfig&);

// Decode a DEVICE-produced numeric FP32 index row after C2C readback. This
// processes address metadata only, never scores or table payloads. Valid
// indices must be strictly increasing followed by optional -1 padding.
// [lower, upper) can restrict the causal portion of an external table.
std::vector<std::uint64_t> resolve_fp32_table_indices(
    std::span<const std::uint8_t> bytes, std::uint64_t lower,
    std::uint64_t upper, std::size_t expected_valid);

} // namespace ftlpu::software::runtime
