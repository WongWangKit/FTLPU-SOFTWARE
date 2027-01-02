#pragma once

#include "ftlpu/software/runtime/cmodel_runtime.hpp"
#include "ftlpu/software/runtime/c2c_weight_pager.hpp"
#include "ftlpu/software/runtime/model_package.hpp"
#include "ftlpu/software/runtime/session_memory_planner.hpp"
#include "ftlpu/software/runtime/weight_prefetch_plan.hpp"
#include "ftlpu/software/runtime/row_table_input.hpp"
#include "ftlpu/software/runtime/resident_column_map.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <memory>
#include <map>
#include <iosfwd>
#include <tuple>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ftlpu::software::runtime {

// The addresses refer to vectors committed by DMA.Store on this C2C system.
// Each key identifies one physical producer (bank, hemisphere, slice, row).
struct StoredDdrBinding {
    BinaryBinding binding;
    ExecutableHardwareConfig hardware;
    const C2cDmaSystem* system{};
    using Word = std::tuple<std::uint16_t, std::uint16_t, std::uint16_t, std::uint32_t>;
    std::map<Word, std::uint64_t> words;
};

// Each 512-byte stripe is laid out as [table row][512 bytes] in DDR.
struct IndexedWeightSource {
    std::uint64_t index_address{};
    std::uint32_t table_rows{};
    std::vector<std::uint64_t> page_bases;
};

struct OnlinePerformance {
    ComputeCounters compute{};
    std::uint64_t mxm_units{}, vxm_units{}, launches{}, invocation_cycles{};
    std::optional<std::uint64_t> start;
    std::uint64_t ready{}, end{}, retained_cycles{};
    void mark_input(std::uint64_t cycle) {
        if (!start) start = cycle;
    }
    void add_launch(std::uint64_t begin, std::uint64_t cycles, const ComputeCounters& counts,
                    const ExecutableHardwareConfig& hardware);
    std::uint64_t total_cycles() const { return ready - start.value(); }
    std::uint64_t net_cycles() const { return invocation_cycles - compute.idle_page_wait; }
};

struct ModelSessionStats {
    OnlinePerformance online{};
    std::size_t moe_groups{}, moe_operand_bytes{}, moe_c2c_bytes{}, moe_weight_hits{};
    std::size_t table_input_rows{0}, table_input_cycles{0}, table_input_physical_bytes{0};
    std::size_t table_address_plan_us{0};
    std::size_t resident_uploads{0};
    std::size_t resident_upload_bytes{0};
    std::size_t state_initializations{0};
    std::size_t state_initialization_bytes{0};
    std::size_t state_page_ins{0};
    std::size_t state_page_in_bytes{0};
    std::size_t state_page_in_cycles{0};
    std::size_t state_page_outs{0};
    std::size_t state_page_out_bytes{0};
    std::size_t state_page_out_cycles{0};
    std::size_t host_uploads{0};
    std::size_t host_downloads{0};
    std::size_t prefetched_input_hits{0};
    std::size_t c2c_ingress_bytes{0};
    std::size_t c2c_ingress_cycles{0};
    std::size_t c2c_egress_bytes{0};
    std::size_t c2c_egress_cycles{0};
    std::size_t device_aliases{0};
    std::size_t device_copies{0};
    std::size_t device_copy_bytes{0};
    std::size_t host_operations{0};
    std::size_t weight_page_prefetches{0};
    std::size_t weight_page_prefetch_bytes{0};
    std::size_t weight_page_wait_cycles{0};
    std::size_t weight_page_initial_wait_cycles{0};
    std::size_t weight_page_boundary_wait_cycles{0};
    std::size_t weight_page_hidden_prefetches{0};
    std::size_t weight_page_deferred_prefetches{0};
    std::size_t weight_page_runtime_wait_cycles{0};
    // Number of statically linked execution epochs. Epoch 0 contains all
    // pre-execution resources (including KV/state page-in); every later epoch
    // begins at a page-ready WAIT_EVENT boundary in the ICU programs.
    std::size_t execution_epochs{0};
    // Actual FU writes issued by executable MEM_WRITE_SYNC packets. The
    // value is captured before output/state C2C transfers reset ICU state.
    std::size_t weight_page_synchronized_writes{0};
    std::size_t main_logical_cycles{0}, main_physical_cycles{0}, instruction_prime_cycles{0};
    // Physical subintervals of the main launch, measured from loader acceptance.
    // Startup includes image commits, frontend priming and the start dependency gate.
    std::size_t instruction_load_count{}, instruction_dma_bytes{};
    std::size_t instruction_load_cycles{}, instruction_startup_cycles{};
    std::size_t imem_reload_cycles{0}, imem_reload_count{0};
    std::size_t qctl_prime_reads{0},qctl_run_reads{0},qctl_max_arbitration_wait{0},qctl_peak_pending{0},qctl_peak_cached{0};
    std::size_t compute_dma_overlap_cycles{0}, compute_rx_overlap_cycles{0}, compute_commit_overlap_cycles{0};
    std::size_t transport_commit_segments{0};
    std::vector<QueueExecutionProgress> queue_progress{};
};

struct MoeTileObserver;

class ModelSession {
public:
    explicit ModelSession(TspSliceSystem& system);
    explicit ModelSession(C2cDmaSystem& system);
    std::vector<std::uint8_t> read_resident_binding(const BinaryBinding& binding,
        const ExecutableHardwareConfig& hardware) {
        return download_binding_through_c2c(binding,hardware);
    }

    void load(ModelPackage package);
    // Reserve all external allocations below this aligned address. Timed
    // launches use temporary space past the live data and release it on drain.
    void load(ModelPackage package, std::uint64_t first_free_ddr_address);
    std::uint64_t first_free_ddr_address() const { return executable_ddr4_address_; }
    void retain_output_in_ddr(const std::string& name);
    // A handle belongs to this drained chip session. A subsequent load
    // may consume a rectangular column view only at the original address.
    // Publish a specified physical copy of an immutable external input
    // to later invocations after this program has drained.
    void retain_resident_input(const std::string& name,const std::string& id,unsigned mask);
    void retain_resident_output(const std::string& name, const std::string& id);
    void bind_resident_columns(const std::string& name,const std::string& id,
                               std::size_t row,std::size_t column,bool last);
    bool has_resident_columns() const { return !resident_columns_.empty(); }

    // An offline check can carry descriptors between packages. Its result
    // cannot be imported into the runtime's live set.
    struct ResidentExport { std::uint64_t abi; ResidentMatrix value; };
    using ResidentDescriptors = std::map<std::string, ResidentExport>;
    void verify_resident_placement(ResidentDescriptors& preview);
    // Opt in only for a linked invocation chain with immutable column views.
    void enable_column_transfer_batching(bool enabled) noexcept { batch_columns_ = enabled; }
    std::shared_ptr<const StoredDdrBinding> stored_output(const std::string& name) const;
    // Pass the producer's first_free_ddr_address() to load() before
    // binding its outputs. The reservation covers the complete snapshot.
    void bind_ddr_input(const std::string& name, std::shared_ptr<const StoredDdrBinding> source,
                        std::uint64_t logical_byte_offset);
    // Bind an immutable, whole-word column slice of a prior matrix result.
    // The only data path is DMA.Store -> DDR -> DMA.Load on the same chip.
    void bind_ddr_columns(const std::string& name, std::shared_ptr<const StoredDdrBinding> source,
                          std::uint64_t first_column);
    // Connect external state values between successive run() calls. All
    // declared edges advance together after the last successful invocation.
    void bind_recurrent_io(const std::string& input, const std::string& output);
    // Each input consumes the next contiguous group of complete rows.
    // Together they must cover the output exactly, in logical row order.
    void bind_recurrent_io(std::span<const std::string> inputs, const std::string& output);
    const auto& ddr_input_segments() const { return ddr_input_segments_; }
    void trace_ddr_store_imem(std::ostream& output);
    void load_file(const std::filesystem::path& path);
    void set_input(std::string name, std::span<const std::uint8_t> data);
    // Execute a linked MEM_READ_SYNC/TX/DMA store and wait for committed DDR writes.
    std::size_t run_ddr_store(const BinaryProgram& program);
    // Bind a file-backed BF16 expert bank after load(). Input 0 of the
    // invocation supplies the activation, overriding the file's X prefix.
    void set_moe_operands(std::size_t invocation, std::filesystem::path file);
    void set_moe_observer(std::shared_ptr<const MoeTileObserver> observer);
    void set_indexed_weight(std::string name, IndexedWeightSource source);
    void set_table_input(std::string name, RowTableInput table);
    void run(std::size_t drain_cycles = 64);
    void run_invocation(std::size_t index, std::size_t drain_cycles = 64);
    // Return outputs once the ICU, functional units, and transport are drained.
    void run_invocation_to_completion(std::size_t index);
    // Select before load(). Counts follow the session's launch sequence,
    // independently of CSV capture or its optional diagnostic window.
    void enable_online_stats(bool enabled = true);
    void enable_execution_trace(bool enabled = true) noexcept;
    void enable_instruction_details(bool enabled = true) {
        runtime_.enable_instruction_details(enabled);
    }
    void set_execution_trace_window(std::int64_t begin, std::int64_t end) {
        runtime_.set_execution_trace_window(begin, end);
    }
    void write_execution_trace_csv(const std::filesystem::path& path) const;
    void enable_mem_execution_trace(bool enabled = true) noexcept;
    void stream_mem_execution_trace_csv(const std::filesystem::path& path);
    void write_mem_execution_trace_csv(
        const std::filesystem::path& path) const;
    void set_ddr_peak_bandwidth_mbytes_per_second(
        std::uint32_t bandwidth);

    // Changes only the external DDR response timing, before load().
    void set_ddr_latency_perturbation(std::uint32_t extra_read_cycles, std::uint32_t seed);
    const ModelPackage& package() const;
    const std::vector<std::uint8_t>& value(const std::string& name) const;
    void set_state(std::string name, std::span<const std::uint8_t> data);
    std::vector<std::uint8_t> read_state(const std::string& name);
    void reset_states();
    const SessionMemoryPlan& memory_plan() const;
    const ModelSessionStats& stats() const;
    std::vector<WeightPrefetchPlan> executable_weight_prefetch_plans() const;
    const BinaryProgram& last_linked_program() const;
    void write_last_linked_program(const std::filesystem::path& path) const;
    void write_pre_execution_icu_programs(
        const std::filesystem::path& directory) const;

private:
    std::uint64_t instruction_image_base(const BinaryProgram& program) const;
    void resolve_outputs(std::size_t index, const BinaryProgram& program);
    void execute_invocation(std::size_t index, std::size_t drain_cycles, bool await_quiescence);
    enum class LaunchKind { Standalone, IntermediateBlock, FinalBlock };
    void execute_launch(std::size_t index, BinaryProgram program, LaunchKind kind,
                        std::size_t drain_cycles, bool await_quiescence, bool finalQueueEncoding,
                        BinaryProgram* linkedBlock = nullptr, const BinaryProgram* nextBlock = nullptr);
    void prepare_block_lookahead(std::size_t index, const BinaryProgram& current,
                                 const BinaryProgram& next);
    struct DeviceValue {
        BinaryBinding binding{};
        std::uint64_t target_abi{0};
    };

    struct ExecutableWeightTransfer {
        WeightPrefetchPlan plan{};
        C2cWeightPage page{};
        C2cWeightPageFence fence{};
        std::vector<BinaryWeightPageUse> uses{};
        std::size_t launch_event_tag{0};
        std::size_t page_ready_event_tag{0};
        std::optional<std::int64_t> actual_start_cycle{};
        std::optional<std::int64_t> first_dma_cycle{};
        std::optional<std::uint64_t> first_dma_logical{};
        std::array<std::optional<std::int64_t>, hw::kHemispheres> first_rx_cycle{};
        std::optional<std::int64_t> actual_transport_ready_cycle{};
        std::optional<std::int64_t> actual_ready_cycle{};
        std::size_t pre_execution_cycles{0};
        bool launch_released{false};
        bool trace_recorded{false};
        bool ready_before_execution{false};
        bool inter_invocation_lookahead{false};
        bool block_lookahead{false};
        std::optional<std::uint32_t> model_page_index{};
    };

    struct ExecutionEpoch {
        std::size_t start_cycle{0};
        std::size_t event_tag{0};
        std::vector<std::size_t> transfer_indices{};
        std::vector<C2cWeightPager::PageReadyRelease> releases{};
        std::size_t next_release{0};
        std::optional<std::int64_t> actual_ready_cycle{};
        std::optional<std::int64_t> release_origin_cycle{};
        bool released{false};
    };

    const std::vector<std::uint8_t>& resolve_value(const std::string& name) const;
    const ModelValue* find_value_metadata(const std::string& name) const;
    void run_embedding_lookups();
    void run_host_lm_heads();
    void prepare_weight_pages();
    void ensure_weight_page(std::uint32_t page_index);
    void start_weight_page(std::uint32_t page_index);
    void observe_weight_page_tick();
    void release_due_executable_weight_pages();
    void observe_executable_weight_page_tick();
    void record_weight_page_trace(ExecutableWeightTransfer& transfer);
    std::size_t wait_for_standalone_weight_page(std::size_t max_cycles, bool trace_indices=false,
        const char* read_resource="C2C.IndexedKVRead");
    std::vector<ExecutableWeightTransfer> build_executable_weight_pages(
        const BinaryProgram& program, const ModelInvocation& invocation);
    void prepare_executable_weight_pages(
        BinaryProgram& program, const ModelInvocation& invocation,
        std::size_t invocation_index);
    void execute_executable_weight_preloads(const BinaryProgram& program);
    void prepare_executable_weight_lookahead(
        std::size_t invocation_index, const BinaryProgram& program);
    void schedule_executable_weight_pages(BinaryProgram& program);
    std::size_t settle_executable_weight_lookahead();
    void configure_external_transport(
        const ExecutableHardwareConfig& hardware);
    ExecutableHardwareConfig effective_external_transport(
        const ExecutableHardwareConfig& hardware) const;
    void submit_input_page(const C2cWeightPage&, const std::string& resource, std::string detail);
    bool try_batch_planar_inputs(const BinaryProgram&, const SessionInvocationPlan&);
    struct ResidentImport { std::string id; std::size_t row,first; bool last; };
    std::map<std::string,ResidentImport> resident_imports_;
    std::map<std::string,std::string> resident_exports_;
    ResidentDescriptors resident_columns_;
    struct RetainedInput { std::string id; unsigned mask; };
    std::map<std::string,RetainedInput> retained_inputs_;
    ResidentDescriptors checked_inputs_;
    ResidentDescriptors check_resident_columns(const BinaryProgram&, const SessionInvocationPlan&,
                                const ResidentDescriptors&);
    void upload_binding_through_c2c(
        const BinaryBinding& binding, std::span<const std::uint8_t> data,
        const ExecutableHardwareConfig& hardware,
        std::string trace_resource, std::string trace_detail,
        const StoredDdrBinding* source = nullptr, std::uint64_t logical_byte_offset = 0,
        std::optional<std::uint64_t> first_column = std::nullopt);
    void upload_table_input(const BinaryBinding&, const RowTableInput&,
                            const ExecutableHardwareConfig&);
    std::vector<std::uint8_t> download_binding_through_c2c(
        const BinaryBinding& binding,
        const ExecutableHardwareConfig& hardware,
        const BinaryProgram* compiler_program = nullptr, StoredDdrBinding* retained = nullptr);

    CModelRuntime runtime_;
    bool collect_stats_{};
    C2cDmaSystem* c2c_system_{nullptr};
    std::unique_ptr<C2cWeightPager> weight_pager_{};
    std::vector<C2cWeightPage> c2c_pages_{};
    std::optional<std::uint32_t> ready_weight_page_{};
    std::optional<std::uint32_t> inflight_weight_page_{};
    std::vector<ExecutableWeightTransfer> executable_weight_transfers_{};
    std::vector<ExecutionEpoch> execution_epochs_{};
    std::vector<ExecutableWeightTransfer>
        lookahead_executable_weight_transfers_{};
    std::optional<ExecutableWeightTransfer>
        lookahead_model_weight_transfer_{};
    std::optional<std::size_t> lookahead_invocation_index_{};
    std::uint64_t executable_cycle_{0};
    std::uint64_t external_ddr_end_{0};
    std::uint64_t executable_ddr4_address_{0};
    std::unordered_map<std::string, std::shared_ptr<StoredDdrBinding>> ddr_outputs_;
    struct DdrInput {
        std::shared_ptr<const StoredDdrBinding> source;
        std::uint64_t byte_offset;
        std::optional<std::uint64_t> first_column{};
    };
    std::unordered_map<std::string, DdrInput> ddr_inputs_;
    struct RecurrentSource { std::string output; std::uint64_t byte_offset; };
    std::map<std::string,RecurrentSource> recurrent_io_;
    std::vector<std::pair<std::uint32_t,C2cWeightSegment>> ddr_input_segments_;
    std::size_t c2c_bytes_per_stream_per_cycle_{0};
    std::optional<std::uint32_t>
        ddr_peak_bandwidth_mbytes_per_second_override_{};
    bool executable_clock_active_{false};
    bool batch_columns_{false};
    bool execution_trace_enabled_{false};
    bool mem_execution_trace_enabled_{false};
    bool execution_trace_has_segment_{false};
    std::int64_t execution_trace_cycle_cursor_{0};
    ModelPackage package_{};
    SessionMemoryPlan memory_plan_{};
    ModelSessionStats stats_{};
    ModelSessionStats load_stats_{};
    std::optional<std::pair<std::uint32_t,std::uint32_t>> ddr_latency_perturbation_{};
    std::optional<BinaryProgram> last_linked_program_{};
    std::vector<BinaryProgram> pre_execution_icu_programs_{};
    bool loaded_{false};
    bool completed_invocation_{false};
    std::unordered_map<std::string, std::vector<std::uint8_t>> values_{};
    std::unordered_set<std::string> host_input_overrides_{};
    std::unordered_map<std::size_t, std::filesystem::path> moe_operands_;
    std::shared_ptr<const MoeTileObserver> moe_observer_;
    std::unordered_map<std::string, IndexedWeightSource> indexed_weights_;
    std::unordered_map<std::string, RowTableInput> table_inputs_{};
    std::unordered_map<std::string, DeviceValue> device_values_{};
    std::unordered_map<std::string, DeviceValue> prefetched_inputs_{};
    std::optional<std::size_t> prefetched_input_consumer_{};
    // Logical persistent states live in DDR-facing session storage. Each
    // invocation pages its executable-sized window through C2C into SRAM.
    std::unordered_map<std::string, std::vector<std::uint8_t>> state_backing_{};
    std::ostream* ddr_store_imem_trace_{nullptr};
};

} // namespace ftlpu::software::runtime
