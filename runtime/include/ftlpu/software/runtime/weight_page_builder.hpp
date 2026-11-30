#pragma once

#include "ftlpu/software/runtime/model_package.hpp"

#include <cstdint>
#include <map>
#include <span>
#include <vector>

namespace ftlpu::software::runtime {

// Compile-selected Q/K feature permutation: rotary low/high halves precede
// unchanged tail halves in the existing full-head VXM pair layout.
std::vector<std::uint8_t> pack_rope_projection_data(
    const BinaryBinding& binding, std::span<const std::uint8_t> data);

struct PackedWeightSegment {
    std::uint64_t byte_offset{0};
    std::uint16_t hemisphere{0};
    std::uint16_t slice{0};
    std::uint32_t base_row{0};
    std::uint32_t vector_count{0};
};

struct PackedWeightImage {
    std::vector<std::uint8_t> data{};
    std::vector<PackedWeightSegment> segments{};
};

struct StripedWeightPosition {
    std::size_t hemisphere, stripe, row, lane;
};

// Eight SRAM slices store successive output columns. Each MXM consumes
// their physical rows in reverse order, one complete K tile at a time.
inline StripedWeightPosition striped_weight_position(std::size_t k,
    std::size_t n, std::size_t tile, std::size_t k_tiles, bool wave)
{
    const auto stripes = std::size_t{8};
    const auto slot_rows = tile / stripes;
    const auto slots = wave ? 2u : 1u;
    const auto block = n / tile;
    const auto group = block / (2 * slots);
    const auto pulse = slot_rows - 1 - (n % tile) / stripes;
    return {block / slots % 2, n % stripes,
        ((group * k_tiles + k / tile) * slots + block % slots) * slot_rows + pulse,
        k % tile};
}

// Converts a logical runtime tensor to/from its exact bank-local SRAM image.
// The image is transport-neutral: ModelSession moves it only through the C2C
// DMA path, while offline weight-page construction stores the same image in a
// model package.
std::vector<std::uint8_t> rotate_planar_binding_words(const BinaryBinding& binding,
    std::span<const std::uint8_t> data, std::size_t width, bool inverse);

PackedWeightImage pack_binding_image(
    const BinaryBinding& binding, std::span<const std::uint8_t> logical_data,
    const ExecutableHardwareConfig& hardware);

std::vector<std::uint8_t> unpack_binding_image(
    const BinaryBinding& binding, const PackedWeightImage& image,
    const ExecutableHardwareConfig& hardware);

// Validate coverage and physical aliases of native output pieces in each
// bank. A bank-local PackedWeightImage cannot combine different banks.
void validate_native_output_pieces(const BinaryBinding& binding,
    const ExecutableHardwareConfig& hardware);
// Each group preserves logical piece order within its physical MEM bank.
std::map<std::uint16_t, BinaryBinding> validated_native_output_banks(
    const BinaryBinding& binding, const ExecutableHardwareConfig& hardware);

// Converts one logical runtime tensor into the target's exact SRAM rows
// consumed by its executable binding. This is the offline counterpart of a
// host upload and is the only representation accepted by C2C weight pages.
PackedWeightImage pack_weight_binding(
    const BinaryBinding& binding, std::span<const std::uint8_t> logical_data,
    const ExecutableHardwareConfig& hardware);

// Packs one intra-executable FFN page into its compiler-selected bank-local
// slice groups. The returned segments contain only the requested page.
PackedWeightImage pack_weight_binding_page(const BinaryBinding& binding,
    std::uint32_t page_index,
    std::span<const std::uint8_t> logical_data,
    const ExecutableHardwareConfig& hardware);

// Address of a byte in a 512-byte-stripe catalog of canonical packed pages.
std::uint64_t indexed_weight_address(std::uint64_t base, std::uint64_t offset,
    std::uint32_t rows, std::uint32_t row);

struct WeightPageBuildOptions {
    std::uint16_t first_bank{0};
    bool remove_logical_weights{true};
};

// Rewrites weight inputs to target-packed tensors, creates one alternating
// bank page per invocation, and rejects physical overlap between page-resident
// weights. Executables must already target the selected bank.
void build_weight_pages(ModelPackage& package,
    const WeightPageBuildOptions& options = {});

} // namespace ftlpu::software::runtime
