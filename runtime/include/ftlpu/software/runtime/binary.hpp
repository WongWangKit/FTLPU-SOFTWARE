#pragma once

#include "ftlpu/software/runtime/icu_program.hpp"
#include "ftlpu/software/runtime/target_abi.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <span>
#include <string>
#include <vector>

namespace ftlpu::software::runtime {

inline constexpr std::uint32_t kBinaryFormatVersion = 44;
inline constexpr std::uint32_t kBinaryCommonBarrierMaxCompletionInstances = 65535;

enum class BindingAccess : std::uint16_t {
    Input = 0,
    Output = 1,
    Internal = 2,
};

enum class BindingElementType : std::uint16_t {
    I8 = 1,
    I32 = 2,
    F16 = 3,
    F32 = 4,
    BF16 = 5,
};

enum class BindingLayout : std::uint16_t {
    Vector = 1,
    MxmWeightStriped = 2,
    Int32BytePlanar = 3,
    Fp16BytePlanar = 4,
    Fp16MxmActivationPlanar = 5,
    W8A16MxmWeightStriped = 6,
    Fp16PairPlanar = 7,
    W8A16AttentionWeightStriped = 8,
    W8A16MxmWeightWaveStriped = 9,
    Fp32CausalMaskTile = 10,
    Fp16SxmDistributed16 = 11,
    Fp16VxmDistributed16 = 12,
    Fp16MxmDistributed16 = 13,
    Fp16RopeTable = 14,
    W8A16Block8WeightWaveStriped = 15,
    Fp16MxmBlock8Distributed16 = 16,
    Fp16VxmRowParallel8 = 17,
    W8A16MxmWeightReplicated = 18,
    Fp16CausalMaskTile = 19,
    Fp16ProbabilityX16 = 20,
    Fp16ProbabilityDiagonal = 21,
    Fp16VxmGammaBroadcast = 22,
    Fp16ValueX16 = 23,
    Fp16HeadPlanar = 24,
    Fp16HeadBlockPacked = 25,
    Fp16ProjectionBiasX4 = 26,
    W8A16Native4Weight = 27,
    Fp16RopeTableDecodeCompact = 28,
    Fp16DepthwiseKernel4 = 29,
    // Dense row-major FP32 values split byte-wise over four MEM slices.
    // Column c is stored in lane c%32 at row
    // base_row + (c/32)*rows + r, matching Fp16PairPlanar while retaining
    // all four bytes needed by recurrent state.
    Fp32QuadPlanar = 30,
    // Each logical 16-bit scalar occupies one SRAM row and is replicated to
    // all 32 lanes.  This is a generic producer/consumer layout for vector
    // operations that broadcast a scalar across one hardware tile.
    Fp16ScalarBroadcastPlanar = 31,
    // FP32 counterpart of Fp16ScalarBroadcastPlanar, split over four byte
    // planes so the VXM consumes it through an ordinary stream_f32 operand.
    Fp32ScalarBroadcastPlanar = 32,
    // Alternating 32-feature blocks on East/West, one byte-plane pair each.
    Fp16HemispherePairPlanar = 33,
    // Packed byte planes; first ceil(rows/2) tokens on West, remainder East.
    // Both halves share bank/slices/base, with ceil(rows/2) physical row stride.
    TokenPartitionPlanar = 34,
    // Paged dual-MXM Down weights: output slots use disjoint slice groups,
    // and reduction tiles occupy consecutive rows within each group.
    W8A16MxmWeightWaveSplitDense = 35,
    // Split columns into two contiguous halves: first half East, second West.
    // Each half uses ordinary packed byte planes [column_block, row].
    ColumnPartitionPlanar = 36,
    // Native opposite orientation: first token half East, second West.
    TokenPartitionEastFirstPlanar = 37,
    // Four consecutive 32-column blocks alternate West/East; global row addresses.
    Fp16MxmBlock4PartitionDistributed16 = 38,
    // Four-word groups alternate East/West, with compact local column addresses.
    Fp16MxmCompactBlock4PartitionDistributed16 = 39,
    // As Block4Partition, with alternating D32 tiles in bank XOR (tile % 2).
    Fp16MxmBankStripedBlock4PartitionDistributed16 = 40,
    // FP32 counterpart of Fp16HemispherePairPlanar: alternating N32 blocks
    // on East/West, four byte planes per hemisphere. This is binding metadata
    // only; existing binary layout values and hardware instructions are unchanged.
    Fp32HemispherePairPlanar = 41,
    PackedE2m1SxmColumns = 42,
    Ue8m0SxmColumns = 43,
    Fp16RotatedWordPlanar = 44,
    // Paged W8: two N tiles per hemisphere, four private stripes per tile.
    W8A16MxmWeightPaired = 49,
    // Logical BF16 weights, packed as [N tile, K tile, reversed N, K lane].
    Nmx2Bf16WeightKN = 45,
    Nmx2Bf16WeightNK = 46,
    Nmx2Int8WeightKN = 47,
    Nmx2Int8WeightNK = 48,
};

enum class BindingInitializer : std::uint16_t {
    None = 0,
    Zero = 1,
    CausalMask = 2,
    RopeTable = 3,
    F32Splat = 4,
};

struct BinaryBinding {
    std::uint32_t index{0};
    BindingAccess access{BindingAccess::Input};
    BindingElementType element_type{BindingElementType::I8};
    BindingLayout layout{BindingLayout::Vector};
    std::uint16_t word_lane_rotation{0};
    float scalar_f32{0}; // Serialized only for F32Splat internal bindings.
    std::uint64_t byte_size{0};
    std::int64_t base_row{0};
    std::int64_t instruction_count{0};
    std::int64_t address_stride{0};
    std::vector<std::uint64_t> shape{};
    std::vector<std::uint16_t> slices{};
    // Stable semantic identity and the first cycle at which consumers may
    // observe the complete binding contents.
    std::string role{};
    std::string name{};
    std::uint64_t ready_cycle{0};
    // Bit 0 selects east and bit 1 selects west. Inputs may be replicated to both.
    std::uint16_t hemisphere_mask{1};
    // Physical SRAM bank shared by every (hemisphere, slice) placement in a
    // leaf binding. Native output pieces carry their own banks. Bank-local
    // addresses remain in base_row.
    std::uint16_t bank{0};
    BindingInitializer initializer{BindingInitializer::None};
    float rope_theta{0.0f};
    std::uint32_t rope_head_dim{0};
    // Zero retains the legacy full-head layout. Partial Q/K projection
    // bindings pack rotary pairs ahead of unchanged tail pairs.
    std::uint32_t rope_rotary_dim{0};
    float rope_attention_factor{1.0f};
    // Explicit frequencies from the model graph (YaRN, LongRoPE, Llama3).
    // Empty retains the legacy geometric theta-based table.
    std::vector<float> rope_inverse_frequencies{};
    // Intra-executable paging metadata. A paged binding contains the logical
    // tensor; independently ready pages may share a bank when their exact
    // slice-group and row regions are disjoint.
    bool paged_weight{false};
    std::uint32_t page_count{0};
    std::uint32_t page_rows{0};
    std::uint32_t page_granularity{0};
    std::uint32_t page_role_group_base{0};
    std::uint32_t page_role_group_count{0};
    std::uint32_t page_items_per_slice_group{0};
    std::uint32_t page_bank_count{0};
    std::vector<std::uint16_t> page_storage_slices{};
    // Exact physical residency of each independently ready page. Empty
    // vectors retain the legacy alternating-bank/full-role-group policy.
    std::vector<std::uint16_t> page_banks{};
    std::vector<std::uint16_t> page_slice_group_bases{};
    std::vector<std::uint16_t> page_slice_group_counts{};
    // Row offsets are relative to the binding-level base_row.
    std::vector<std::uint32_t> page_base_rows{};
    std::vector<std::uint32_t> page_row_counts{};
    // Ordered, complete logical pieces of a native output. Pieces share the
    // parent's element type, can reside in different banks, and cannot nest.
    std::vector<BinaryBinding> pieces{};
};

struct BinaryWeightPagePlacement {
    std::uint16_t bank{0};
    std::uint16_t slice_group_base{0};
    std::uint16_t slice_group_count{1};
    std::uint32_t base_row{0};
    std::uint32_t row_count{1};
};

BinaryWeightPagePlacement resolve_weight_page_placement(
    const BinaryBinding& binding, std::uint32_t page_index);

struct BinaryWeightPageUse {
    std::uint32_t binding_index{0};
    std::uint32_t page_index{0};
    std::uint16_t bank{0};
    std::uint64_t ready_cycle{0};
    std::uint64_t release_cycle{0};
    // Keep this page on the executable timeline even when its SRAM region is
    // disjoint from every startup page. This is used for the next ping-pong
    // epoch so its C2C transfer overlaps current-epoch compute.
    bool runtime_prefetch{false};
    // Zero in compiler candidates and pre-execution loads. A final runtime
    // transport instance binds the DMA/RX launch WAIT to its common stop.
    std::uint32_t transport_launch_event_id{0};
    std::uint32_t transport_launch_cycle{0}; // v38: logical earliest launch, independent of C.
};

enum class VxmImmediateOperand : std::uint16_t {
    Lhs = 0,
    Rhs = 1,
};

struct BinaryScaleRelocation {
    std::uint32_t binding_index{0};
    std::uint32_t scale_index{0};
    QueueKind queue_kind{QueueKind::Vxm};
    std::uint16_t queue_index{0};
    std::uint32_t command_index{0};
    VxmImmediateOperand operand{VxmImmediateOperand::Rhs};
};

struct BinaryAddressRelocation {
    std::uint32_t binding_index{0};
    BindingAccess binding_access{BindingAccess::Input};
    QueueKind queue_kind{QueueKind::Mem};
    std::uint16_t queue_index{0};
    std::uint32_t command_index{0};
    // ReadWrite has a second independently relocatable SRAM address.
    bool write_port{false};
    bool transport_queue{false};
};

struct BinaryTimeline {
    std::string name{};
    std::uint64_t start_cycle{0};
    std::uint64_t end_cycle{0};
};

struct BinaryMemoryFloor {
    std::uint16_t hemisphere{0};
    std::uint16_t slice{0};
    std::uint32_t first_free_row{0};
    std::uint16_t bank{0};
};

// One table per task/chip, in common computation logical cycles. A stop at
// C is checked before any Native or Macro computation can issue at C.
struct BinaryBarrier {
    std::uint32_t stop_cycle{0};
    std::uint32_t event_id{0};
};

struct BinaryBarrierEvent {
    std::uint32_t event_id{0};
    // All-of completion dependencies. Each index identifies one concrete
    // weight_page_uses record, including repeated loads of the same page.
    // Completion means the entire instance is committed to visible SRAM.
    std::vector<std::uint32_t> page_use_indices{};
};

// The order in a partition is semantic, including equal local coordinates.
struct BinaryQueueControl {
    std::uint32_t local_cycle{0};
    IcuControlOpcode opcode{IcuControlOpcode::WaitEvent};
    bool native_binding{false};
    std::uint32_t operand{0};
    std::uint32_t source_command{0};
    std::uint32_t release_group{0};
    std::uint32_t phase_offset{0};
    bool activation_producer{false};
};
struct BinaryQueueControlPartition {
    QueueKind kind{QueueKind::Mem};
    std::uint16_t index{0};
    std::vector<BinaryQueueControl> entries{};
    std::uint32_t end_cycle{0}; // Includes original trailing NOPs, excludes control slots.
};
enum class QueueEventSource : std::uint16_t { External = 1, PageCommit = 2, Routing = 3 };
struct BinaryQueueControlEvent {
    std::uint32_t event_id{0};
    QueueEventSource source{QueueEventSource::External};
    std::vector<std::uint32_t> page_use_indices{};
};
struct QueueSyncPlan {
    std::vector<BinaryQueueControlPartition> partitions{};
    std::vector<BinaryQueueControlEvent> events{};
};

// Compact pre-link FU domains and Native controls. This is a linker recipe,
// not expanded per-cycle computation and never an executable fallback image.
struct BinaryQueueLinkSource {
    bool required{false};
    std::vector<QueueProgram> queues{};
    std::vector<BinaryAddressRelocation> address_relocations{};
    std::vector<BinaryScaleRelocation> scale_relocations{};
};

// A complete physical NMX2 or NVX1 program. MEM and SXM use QueueProgram.
struct NativeComputeImage {
    enum class Kind : std::uint32_t { Mxm = 1, Vxm = 2 };
    Kind kind;
    std::uint32_t unit;
    std::vector<std::uint32_t> words;
};

struct BinaryProgram {
    std::vector<RoutingDescriptor> routing_descriptors{};
    std::string target_name{std::string(kLpu32StreamTargetName)};
    std::uint64_t target_abi{kLpu32StreamTargetAbi};
    ExecutableHardwareConfig hardware{};
    std::size_t max_cycle{0};
    std::vector<QueueProgram> queues{};
    // Physically independent finite Native MEM control queues. They continue
    // advancing on physical time while computation is held.
    std::vector<QueueProgram> transport_queues{};
    bool queue_control_protocol{false};
    QueueSyncPlan queue_sync_plan{};
    BinaryQueueLinkSource queue_link_source{};
    bool common_barrier_protocol{false};
    bool transport_overlap_protocol{false};
    std::vector<BinaryBarrier> barriers{};
    std::vector<BinaryBarrierEvent> barrier_events{};
    std::vector<BinaryBinding> bindings{};
    std::vector<BinaryTimeline> timelines{};
    // Per-physical-slice upper bounds for statically addressed command
    // scratch. Resident allocations start at or above these rows.
    std::vector<BinaryMemoryFloor> memory_floors{};
    std::vector<BinaryScaleRelocation> scale_relocations{};
    std::vector<BinaryAddressRelocation> address_relocations{};
    std::vector<BinaryWeightPageUse> weight_page_uses{};
    // Earliest cycle at which each packed ordinary SR is no longer used by
    // this executable. East entries precede West entries, matching the
    // hardware stream encoding. Runtime C2C lookahead borrows a contiguous
    // range from the inbound West direction after its release point.
    std::vector<std::uint64_t> stream_release_cycles{};
    std::vector<NativeComputeImage> native_compute_images{};
    // v44: ordered launches sharing the parent's bindings and SRAM. Each
    // block has a local timeline, native images and startup page uses.
    std::vector<BinaryProgram> native_blocks{};
};

// Checked conversion for linker arithmetic; never truncate a logical cycle.
BinaryBarrier make_binary_barrier(std::uint64_t stop_cycle, std::uint32_t event_id);
void validate_binary_barriers(const BinaryProgram& program);
void validate_native_blocks(const BinaryProgram& program);
void validate_native_compute_images(const BinaryProgram& program);
void validate_routing_program(const BinaryProgram& program, bool validate_commands = true);
void validate_queue_sync_plan(const BinaryProgram& program, bool validate_bindings = true);

void write_binary_program(const BinaryProgram& program, const std::filesystem::path& path);
BinaryProgram read_binary_program(const std::filesystem::path& path);
void write_binary_program(const BinaryProgram& program, std::ostream& stream);
BinaryProgram read_binary_program(std::istream& stream);
BinaryProgram read_binary_program(std::span<const std::uint8_t> data);
BinaryProgram read_binary_program_metadata(std::istream& stream);
BinaryProgram read_binary_program_metadata(
    std::span<const std::uint8_t> data);

} // namespace ftlpu::software::runtime
