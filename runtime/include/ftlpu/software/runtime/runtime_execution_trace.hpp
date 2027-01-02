#pragma once

#include "ftlpu/software/runtime/binary.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace ftlpu {
class TspSliceSystem;
}

namespace ftlpu::software::runtime {

// Additive counts for one physical launch. Each slot contributes at most
// once per edge, even when multiple queues report the same page stall.
struct ComputeCounters {
    std::uint64_t mxm_slots{}, vxm_slots{}, page_wait{}, idle_page_wait{};
    void add_edge(unsigned mxm, unsigned vxm, bool waiting) noexcept {
        mxm_slots += mxm;
        vxm_slots += vxm;
        page_wait += waiting;
        idle_page_wait += waiting && !mxm && !vxm;
    }
};

// Records instructions that were actually issued by the modeled ICUs. This
// is deliberately separate from the static binary schedule trace: runtime
// stalls, DDR jitter, and event releases are represented in physical cycles.
class RuntimeExecutionTrace {
public:
    struct NativeIssue {
        std::string resource, stage, opcode, detail;
    };
    // Global physical cycles, end exclusive. The window survives segment loads.
    // Enable before program loading. Summary traces keep the original CSV schema.
    void enable_instruction_details(bool enabled = true);
    void set_window(std::int64_t begin, std::int64_t end);
    bool in_window(std::int64_t local_cycle) const noexcept {
        const auto cycle = cycle_offset_ + local_cycle;
        return cycle >= window_begin_ && cycle < window_end_;
    }
    // Include one guard edge on either side for backend and NVX1 handshakes.
    bool sample_native_at(std::int64_t local_cycle) const noexcept {
        const auto cycle = cycle_offset_ + local_cycle;
        return cycle >= window_begin_ - 1 && cycle <= window_end_;
    }
    std::ostringstream& vxm_log() noexcept { return vxm_log_; }
    const std::vector<NativeIssue>& native_issues() const noexcept { return native_issues_; }
    void reset(const BinaryProgram& program);
    void count_edge(TspSliceSystem& system, bool enabled, ComputeCounters& counts) const;
    void begin_segment(const BinaryProgram& program,
        std::int64_t cycle_offset, bool append);
    void sample(TspSliceSystem& system, std::uint64_t physical_cycle,
        bool program_issue_enabled,
        const BinaryWeightPageUse* waiting_page = nullptr);
    void record_interval(std::int64_t start_cycle, std::int64_t end_cycle,
        std::string resource, std::string detail,
        std::size_t issue_count = 1, bool merge_overlaps = true,
        std::string issue_data = {});
    void write_csv(const std::filesystem::path& path) const;
    bool empty() const noexcept { return events_.empty(); }

private:
    // One instance per trace. Only immutable display fields are reused.
    struct NativeLabels;
    std::shared_ptr<NativeLabels> native_labels_;
    struct InstructionDetails;
    std::shared_ptr<InstructionDetails> details_;
    struct QueueRef {
        QueueKind kind{QueueKind::Mem};
        std::size_t index{0};
        std::size_t label{0};
    };

    // Keys are interned lazily, after window clipping. Several labels may
    // describe the same resource. All share one latest event in the segment.
    static constexpr auto unset = std::numeric_limits<std::size_t>::max();
    struct MergeKey {
        std::string name;
        mutable std::size_t slot{unset};
    };
    // Raw parameters and actual timestamps are sampled on every issued edge.
    struct MemLabel {
        std::optional<std::uint64_t> pc;
        std::size_t stream{}, map_stream{};
        unsigned opcode{};
        bool tap{}, synchronized{};
        std::string resource, detail;
        MergeKey key;
    };
    std::vector<MemLabel> mem_labels_;
    void record_labeled(std::int64_t start, std::int64_t end,
        const std::string& resource, const std::string& detail,
        std::size_t count, bool merge, const std::string& data, const MergeKey& key);

    struct Event {
        std::int64_t start_cycle{0};
        std::int64_t end_cycle{0};
        std::string resource{};
        std::string detail{};
        std::size_t issue_count{0};
        std::size_t repeat_count{1};
        std::int64_t repeat_interval{0};
        std::size_t outer_count{1};
        std::int64_t outer_interval{0};
        std::size_t sequence{0};
    };

    bool native_vxm_{};
    bool has_page_events_{};
    unsigned arithmetic_mask(TspSliceSystem& system) const;
    bool waiting_for_page(TspSliceSystem& system, bool enabled) const;
    void sample_native(TspSliceSystem& system, std::int64_t cycle);
    std::int64_t window_begin_{0};
    std::int64_t window_end_{std::numeric_limits<std::int64_t>::max()};
    std::ostringstream vxm_log_{};
    std::vector<NativeIssue> native_issues_{};
    std::vector<QueueRef> queues_{};
    // Only explicit PageCommit dependencies count as external page waits.
    struct WaitSource {
        std::uint32_t tag;
        QueueEventSource source;
    };
    template<class Queue>
    const WaitSource* wait_source(const Queue& queue) const {
        for (const auto& event : wait_sources_)
            if (queue.blocked_on_event(event.tag)) return &event;
        return nullptr;
    }
    std::vector<WaitSource> wait_sources_{};
    std::vector<Event> events_{};
    std::unordered_map<std::string, std::size_t> slots_{};
    std::vector<std::size_t> last_event_{};
    std::size_t mxms_per_hemisphere_{1};
    std::size_t sequence_{0};
    std::int64_t cycle_offset_{0};
};

// Sparse, cycle-accurate MEM trace. Idle queues are implicit; every ICU state
// transition, active pipeline tile and completed SRAM transfer is retained.
// Keeping the CSV sparse makes full decoder-layer traces practical while the
// viewer can still label each operation as a read or write at every selected
// cycle.
class MemExecutionTrace {
public:
    void begin_segment(std::int64_t cycle_offset, bool append);
    // Stream events directly to disk for traces too large to retain in RAM.
    // Event order is already cycle-major because sample() is called once per
    // physical cycle.
    void stream_csv(const std::filesystem::path& path);
    void sample(TspSliceSystem& system, std::uint64_t physical_cycle,
        bool program_issue_enabled);
    void write_csv(const std::filesystem::path& path) const;
    bool empty() const noexcept { return events_.empty(); }

private:
    struct Event {
        std::int64_t cycle{0};
        std::uint16_t hemisphere{0};
        std::uint16_t slice{0};
        std::uint16_t bank{0};
        std::uint16_t port{0};
        std::int16_t tile{-1};
        std::string stage{};
        std::string action{};
        std::string opcode{};
        std::int64_t address{-1};
        std::string stream_direction{};
        std::int32_t stream_index{-1};
        std::int64_t sr_column{-1};
        std::uint64_t vector_tag{0};
        bool has_vector_tag{false};
        std::string data_hex{};
        std::string source{};
        std::int64_t pc{-1};
        std::size_t iq_before{0};
        std::size_t iq_after{0};
    };

    static void write_header(std::ostream& output);
    static void write_event(std::ostream& output, const Event& event);
    void record(Event event);

    std::vector<Event> events_{};
    std::int64_t cycle_offset_{0};
    std::vector<char> stream_buffer_{};
    mutable std::ofstream stream_output_{};
    std::filesystem::path stream_path_{};
};

} // namespace ftlpu::software::runtime
