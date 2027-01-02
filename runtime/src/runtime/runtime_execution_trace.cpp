#include "ftlpu/software/runtime/runtime_execution_trace.hpp"
#include "ftlpu/software/runtime/dma_row_index.hpp"
#include "ftlpu/software/runtime/sxm_timing.hpp"

#include "ftlpu/system/tsp_slice_system.hpp"

#include "ftlpu/sxm/native_packet.hpp"
#include <algorithm>
#include <bit>
#include <string_view>
#include <fstream>
#include <iomanip>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace ftlpu::software::runtime {
namespace {

// Escape field contents directly into the output stream. Do not build a
// second string for each field, particularly for long instruction details.
struct CsvField { std::string_view text; };
CsvField csv_field(std::string_view text) { return {text}; }
std::ostream& operator<<(std::ostream& out, CsvField field)
{
    out.put('"');
    auto text = field.text;
    for (;;) {
        const auto pos = text.find('"');
        const auto part = text.substr(0, pos);
        if (!part.empty()) out.write(part.data(), static_cast<std::streamsize>(part.size()));
        if (pos == std::string_view::npos) break;
        out.write("\"\"", 2);
        text.remove_prefix(pos + 1);
    }
    return out.put('"');
}

bool issued(IcuQueueAction action)
{
    switch (action) {
    case IcuQueueAction::FunctionalIssue:
    case IcuQueueAction::RepeatIssue:
    case IcuQueueAction::MacroIssue:
    case IcuQueueAction::SynchronizedIssue:
        return true;
    default:
        return false;
    }
}

std::string stream_name(StreamId stream)
{
    return std::string(stream.direction() == StreamDirection::East ? "E" : "W")
        + std::to_string(stream.index());
}

const char* mem_opcode_name(const MemInstruction& instruction)
{
    if (instruction.preserve_stream) return "WriteTap";
    switch (instruction.opcode) {
    case MemOpcode::Read: return "Read";
    case MemOpcode::Write: return "Write";
    case MemOpcode::Gather: return "Gather";
    case MemOpcode::Scatter: return "Scatter";
    case MemOpcode::DiagonalRead: return "DiagonalRead";
    case MemOpcode::DiagonalWrite: return "DiagonalWrite";
    }
    return "Unknown";
}

const char* icu_action_name(IcuQueueAction action)
{
    switch (action) {
    case IcuQueueAction::Idle: return "idle";
    case IcuQueueAction::WaitingForStart: return "waiting_for_start";
    case IcuQueueAction::PrefetchOnly: return "prefetch";
    case IcuQueueAction::FunctionalIssue: return "issue";
    case IcuQueueAction::Nop: return "nop";
    case IcuQueueAction::NopWait: return "nop_wait";
    case IcuQueueAction::RepeatIssue: return "repeat_issue";
    case IcuQueueAction::RepeatWait: return "repeat_wait";
    case IcuQueueAction::MacroIssue: return "macro_issue";
    case IcuQueueAction::MacroWait: return "macro_wait";
    case IcuQueueAction::PacketDecodeWait: return "packet_decode_wait";
    case IcuQueueAction::SynchronizedWait: return "sync_data_wait";
    case IcuQueueAction::SynchronizedDelay: return "sync_transport_delay";
    case IcuQueueAction::SynchronizedIssue: return "sync_issue";
    case IcuQueueAction::SyncWait: return "barrier_wait";
    case IcuQueueAction::SyncRelease: return "barrier_release";
    case IcuQueueAction::EventWait: return "event_wait";
    case IcuQueueAction::EventRelease: return "event_release";
    case IcuQueueAction::Notify: return "notify";
    case IcuQueueAction::Underflow: return "underflow";
    }
    return "unknown";
}

std::string transfer_bytes_hex(
    const MemArrayModel::MemTransfer& transfer)
{
    std::ostringstream output;
    output << std::hex << std::setfill('0');
    for (const auto byte : transfer.bytes)
        output << std::setw(2) << static_cast<unsigned>(byte);
    return output.str();
}

std::pair<std::string, std::string> describe_mem(
    std::size_t queue, const MemInstruction& instruction,
    IcuQueueAction action)
{
    const bool east =
        queue < InstructionControlUnit::kMemQueuesPerHemisphere;
    const std::size_t local =
        queue % InstructionControlUnit::kMemQueuesPerHemisphere;
    const std::size_t slice = local / hw::kMemBanksPerSlice;
    const std::size_t bank = local % hw::kMemBanksPerSlice;
    const bool write = instruction.opcode == MemOpcode::Write
        || instruction.opcode == MemOpcode::Scatter || instruction.opcode == MemOpcode::DiagonalWrite;
    std::ostringstream detail;
    detail << "slice=" << slice << " bank=" << bank
           << " operation=" << (write ? "write" : "read")
           << " stream=" << stream_name(instruction.stream_id());
    if (instruction.opcode == MemOpcode::Gather || instruction.opcode == MemOpcode::Scatter)
        detail << " map_stream=" << stream_name(instruction.map_stream_id());
    std::string opcode = mem_opcode_name(instruction);
    if (action == IcuQueueAction::SynchronizedIssue)
        opcode += "Sync";
    return {std::string("MEM.") + (east ? "E." : "W.")
            + opcode, detail.str()};
}

template <typename Queue>
const typename Queue::FunctionalInstruction* last_issued(const Queue& queue)
{
    if (!issued(queue.last_trace().action)
        || !queue.last_dispatched().has_value())
        return nullptr;
    return &*queue.last_dispatched();
}

template <typename Queue>
std::string with_issue_pc(std::string detail, const Queue& queue)
{
    if (queue.last_trace().issue_pc.has_value())
        detail += " pc=" + std::to_string(*queue.last_trace().issue_pc);
    return detail;
}

} // namespace

// Details are collected separately so changing addresses and queue occupancy
// never split the original runs. The CSV orders issues outer/inner/beat.
struct RuntimeExecutionTrace::InstructionDetails {
    std::unordered_map<std::size_t, std::string> records;
    std::unordered_map<std::size_t, std::vector<QueueCommand>> mem;
    std::optional<VxmProgram> vxm, expert_vxm;
    std::optional<RoutingElement> combine_format;
    unsigned vxm_rows{1};
    std::unordered_map<unsigned, unsigned> mxm_rows;
    std::uint64_t enabled_edges{};

    // Keep even long DMA/MEM streams below standard CSV readers' field
    // limits. Split only between issues and preserve original timestamps.
    static constexpr std::size_t max_field = 64 * 1024;
    std::size_t bytes(std::size_t id) const {
        const auto it = records.find(id);
        return it == records.end() ? 0 : it->second.size();
    }
    void append(std::size_t sequence, const std::string& text) {
        if (text.empty()) return;
        auto& data = records[sequence];
        if (!data.empty()) data += '|';
        data += text;
    }
    void begin(const BinaryProgram& program, bool append) {
        if (!append) records.clear();
        mem.clear();
        for (const auto& q : program.queues)
            if (q.kind == QueueKind::Mem) mem.emplace(q.index, q.commands);
        enabled_edges = 0;
        vxm.reset();
        expert_vxm.reset();
        combine_format.reset();
        for (const auto& d : program.routing_descriptors) {
            if (d.opcode != RoutingOpcode::Combine) continue;
            if (combine_format) { combine_format.reset(); break; }
            combine_format = d.combine.source.element;
        }
        mxm_rows.clear();
        for (const auto& image : program.native_compute_images) {
            if (image.kind == NativeComputeImage::Kind::Vxm) {
                auto [p, rows] = decode_vxm_program_image(image.words);
                vxm = std::move(p);
                vxm_rows = rows;
            } else if (image.kind == NativeComputeImage::Kind::Mxm) {
                mxm_rows[image.unit] = decode_mxm_program_image(image.words).rows;
            }
        }
        for (const auto& d : program.routing_descriptors) {
            if (!d.expert_template.vxm_program) continue;
            if (expert_vxm) { expert_vxm.reset(); break; } // Ambiguous template.
            expert_vxm = d.expert_template.vxm_program;
        }
    }

    template<class Queue>
    static std::string queue_fields(const Queue& q) {
        const auto& trace = q.last_trace();
        return std::string("action=") + icu_action_name(trace.action)
            + " iq_before=" + std::to_string(trace.iq_before)
            + " iq_after=" + std::to_string(trace.iq_after);
    }
    template<class Queue>
    std::string memory(const Queue& q, std::size_t index, const MemInstruction& ins) const {
        std::ostringstream out;
        out << queue_fields(q) << " queue_index=" << index
            << " opcode=" << mem_opcode_name(ins) << " addr=" << ins.address
            << " preserve=" << ins.preserve_stream << " delay3=" << ins.delay3
            << " word=" << std::uint64_t(isa::encode_mem_instruction(ins));
        if (ins.expert_task_id) out << " task=" << ins.expert_task_id;
        const auto pc = q.last_trace().issue_pc;
        const auto it = mem.find(index);
        // Declared loop bounds can be overridden by RCU task bindings.
        if (pc && q.last_trace().action == IcuQueueAction::MacroIssue && it != mem.end()
            && *pc < it->second.size() && is_macro_schedule_command(it->second[*pc])) {
            const auto m = decode_macro_schedule_command(it->second[*pc]);
            out << " template_start=" << m.start_cycle
                << " template_inner=" << m.inner_count << " template_interval=" << m.inner_interval
                << " template_stride=" << m.inner_stride << " template_outer=" << m.outer_count
                << " template_period=" << m.outer_interval << " template_outer_stride=" << m.outer_stride;
        }
        return out.str();
    }
    // Only attach template fields at a corresponding launch/accept edge.
    // Expert launches restart at the RCU task epoch, not the page epoch.
    static const ExpertMacroTaskTrace* task(TspSliceSystem& system) {
        const auto& log = system.expert_macros().trace();
        if (log.empty() || log.back().finish_cycle || log.back().start_cycle >= system.cycle())
            return nullptr;
        return &log.back();
    }

    std::string backend(TspSliceSystem& system, unsigned unit) const {
        const auto& program = system.icu().native_mxm_iq(unit).program();
        const auto* t = task(system);
        const auto edge = t ? system.cycle() - 1 - t->start_cycle : enabled_edges;
        const auto rows = t ? t->task.valid_rows : (mxm_rows.contains(unit) ? mxm_rows.at(unit) : 1);
        for (std::size_t i = 0; i < program.runs.size(); ++i) {
            const auto& r = program.runs[i];
            std::uint32_t n;
            if (r.stream != MxmStream::Backend || !mxm_issue_index(r, edge, rows, n)) continue;
            const auto config = mxm_program_config(program);
            const auto word = mxm_run_word(r, n, false, config, rows);
            const auto b = rtl::BackendInstruction::decode(word, config);
            constexpr const char* ops[] = {"DirectOut", "Store", "AccStore", "AccOut"};
            std::ostringstream out;
            out << "params=template run=" << i << " iteration=" << n << " word=" << word
                << " op=" << ops[unsigned(b.operation)] << " acc=" << b.address << " bf16=" << b.bf16
                << " result_stream=" << stream_name(StreamId::from_packed(program.result_stream))
                << " run_count=" << mxm_issue_count(r, rows)
                << " run_interval=" << r.interval << " acc_step=" << r.address_step
                << " outer_count=" << r.outer_count << " outer_interval=" << r.outer_interval
                << " outer_acc_step=" << r.outer_address_step;
            return out.str();
        }
        return "params=unmatched";
    }
    std::string vector_command(TspSliceSystem& system) const {
        const auto* t = task(system);
        const auto& p = t ? expert_vxm : vxm;
        const auto now = t ? system.cycle() - 1 - t->start_cycle : enabled_edges;
        // Combine bypasses the resident program. Its fixed two-stage
        // operation is derived from the controller, not a sampled packet.
        const auto& combine = system.routing_combine().last_cycle_trace();
        if (!t && combine_format && combine.valid && !system.routing_combine().idle()
            && std::string_view(combine.step) == "Feed") {
            std::ostringstream info;
            info << "params=combine chain=2 compute=FP32 lhs="
                 << (*combine_format == RoutingElement::BF16 ? "BF16" : "FP16")
                 << " token=" << combine.token << " slot=" << combine.slot
                 << " assignment=" << combine.assignment << " feature=" << combine.feature
                 << " imm0=" << combine.weight_bits
                 << " alu0=Multiply,Stream,Immediate,35 alu1=Add,Previous,Accumulator,25"
                 << " input_ports=0,1,16,17 phase_accumulate=1";
            return info.str();
        }
        if (!p || !now) return "params=unmatched";
        const auto edge = now - 1; // SL0 loads one edge after acceptance.
        const auto run = std::ranges::lower_bound(p->runs, edge, {}, &VxmCommandRun::start);
        if (run == p->runs.end() || run->start != edge) return "params=unmatched";
        const auto& c = run->command;
        const auto& r = c.resident;
        const auto& g = r.config.global;
        constexpr const char* fmt[] = {"FP16", "BF16", "FP32"};
        constexpr const char* ops[] = {"Bypass","Add","Subtract","Multiply","Negate",
                                       "Max","Special0","Special1","Log"};
        constexpr const char* src[] = {"Stream","Immediate","Feedback","Previous",
                                       "Original","Auxiliary","Accumulator"};
        std::ostringstream out;
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
        if (c.columns) {
            const auto& p2 = *c.columns;
            const auto count = r.count * (run->per_token ? (t ? t->task.valid_rows : vxm_rows) : 1);
            out << "params=template run=" << (run - p->runs.begin())
                << " isa=NVX2 first_column=" << p2.first_column << " compute=FP32 repeat="
                << count << " interval=" << r.interval << " last_result_offset="
                << vxm_column_last_result(p2, count, r.interval);
            for (unsigned i = 0; i < p2.columns.size(); ++i) {
                const auto& col = p2.columns[i];
                if (!col.active) continue;
                const char* name = ops[unsigned(col.op)];
#ifdef FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL
                constexpr const char* special[] = {"Exp","Reciprocal","Rsqrt","Log"};
                if (col.special_function != VxmColumn::implicit_function)
                    name = special[col.special_function];
#endif
                out << " column" << i << '=' << name << ',' << col.issue
                    << ',' << vxm_column_result(col) << ',' << fmt[unsigned(col.output)];
                if (col.emit) out << " emit_pair" << i << '=' << col.output_pair;
            }
            return out.str();
        }
#endif
        out << "params=template run=" << (run - p->runs.begin())
            << " global_word=" << g.encode() << " chain=" << (2u << g.chain)
            << " compute=" << fmt[unsigned(g.compute)] << " lhs=" << fmt[unsigned(g.lhs)]
            << " rhs=" << fmt[unsigned(g.rhs)] << " accumulate=" << r.accumulate
            << " output=" << r.output << " repeat=" << r.count * (run->per_token
                ? (t ? t->task.valid_rows : vxm_rows) : 1) << " interval=" << r.interval;
        if (c.phase) out << " first=" << c.phase->first << " last=" << c.phase->last
            << " phase_output=" << c.phase->output << " phase_accumulate=" << c.phase->accumulate;
        for (unsigned i = 0; i < 8; ++i) {
            if (!r.config.active[i]) continue;
            const auto word = r.config.words[i];
            const auto local = rtl::VxmLocal::decode(i, g.chain, word);
            const auto* op = ops[unsigned(local.operation)];
            if (local.operation == rtl::VxmOperation::Special0 && i % 4 == 1) op = "Exp";
            if (local.operation == rtl::VxmOperation::Special0 && i % 4 == 3) op = "Reciprocal";
            if (local.operation == rtl::VxmOperation::Special1 && i % 4 == 3) op = "Rsqrt";
            out << " alu" << i << '=' << op << ','
                << src[unsigned(local.lhs)] << ',' << src[unsigned(local.rhs)] << ',' << unsigned(word);
            if (c.immediate[i]) out << " imm" << i << '=' << *c.immediate[i];
        }
        // The two mirrored chains share eight local configuration words.
        // Port selectors describe routing, not actual per-tile handshakes.
        std::string inputs, outputs;
        const auto pair = [](std::string& list, unsigned first) {
            if (!list.empty()) list += ',';
            list += std::to_string(first) + "," + std::to_string(first + 1);
        };
        for (unsigned i = 0; i < 16; ++i) {
            if (!r.config.active[i % 8]) continue;
            const auto local = rtl::VxmLocal::decode(i, g.chain, r.config.words[i % 8]);
            if (local.head && local.lhs == rtl::OperandSource::Stream) pair(inputs, 4 * (i / 2));
            if (local.head && local.rhs == rtl::OperandSource::Stream) pair(inputs, 4 * (i / 2) + 2);
            if (local.tail) pair(outputs, 2 * (i / 2));
        }
        if (!inputs.empty()) out << " input_ports=" << inputs;
        if (!outputs.empty()) out << " output_ports=" << outputs;
        return out.str();
    }
};

void RuntimeExecutionTrace::enable_instruction_details(bool enabled)
{
    details_ = enabled ? std::make_shared<InstructionDetails>() : nullptr;
}

void RuntimeExecutionTrace::set_window(std::int64_t begin, std::int64_t end)
{
    if (begin < 0 || end <= begin)
        throw std::invalid_argument("invalid physical trace window [begin,end)");
    window_begin_ = begin;
    window_end_ = end;
}

void RuntimeExecutionTrace::reset(const BinaryProgram& program)
{
    begin_segment(program, 0, false);
}

void RuntimeExecutionTrace::begin_segment(const BinaryProgram& program,
    std::int64_t cycleOffset, bool append)
{
    if (details_) details_->begin(program, append);
    queues_.clear();
    wait_sources_.clear();
    for (const auto& event : program.queue_sync_plan.events)
        wait_sources_.push_back({event.event_id, event.source});
    has_page_events_ = std::ranges::any_of(wait_sources_, [](const auto& e) {
        return e.source == QueueEventSource::PageCommit;
    });
    native_issues_.clear();
    vxm_log_.str({});
    vxm_log_.clear();
    // No slot survives a segment boundary, including appended traces.
    mem_labels_.clear();
    native_labels_.reset();
    slots_.clear();
    last_event_.clear();
    if (!append) {
        events_.clear();
        sequence_ = 0;
    }
    cycle_offset_ = cycleOffset;
    native_vxm_ = std::ranges::any_of(program.native_compute_images, [](const auto& image) {
        return image.kind == NativeComputeImage::Kind::Vxm;
    });
    // The RCU installs its compiled VXM template when a task is dispatched.
    // This image is not one of the static launch's native_compute_images.
    native_vxm_ |= std::ranges::any_of(program.routing_descriptors, [](const auto &d) {
        return d.opcode == RoutingOpcode::ExpertTemplate && d.expert_template.vxm_program.has_value();
    });
    mxms_per_hemisphere_ = std::max<std::size_t>(
        1, program.hardware.mxms_per_hemisphere);
    for (const QueueProgram& queue : program.queues) {
        queues_.push_back({queue.kind, queue.index, mem_labels_.size()});
        if (queue.kind == QueueKind::Mem) mem_labels_.emplace_back();
    }
}

void RuntimeExecutionTrace::record_interval(std::int64_t startCycle,
    std::int64_t endCycle, std::string resource, std::string detail,
    std::size_t issueCount, bool mergeOverlaps, std::string issueData)
{
    record_labeled(startCycle, endCycle, resource, detail, issueCount, mergeOverlaps,
        issueData, MergeKey{resource + '\0' + detail});
}

void RuntimeExecutionTrace::record_labeled(std::int64_t startCycle, std::int64_t endCycle,
    const std::string& resource, const std::string& detail, std::size_t issueCount,
    bool mergeOverlaps, const std::string& issueData, const MergeKey& mergeKey)
{
    startCycle += cycle_offset_;
    endCycle += cycle_offset_;
    startCycle = std::max(startCycle, window_begin_);
    endCycle = std::min(endCycle, window_end_);
    if (endCycle <= startCycle) return;
    // One display resource can contain many independently issuing queues.
    // Keep a separate run for each instruction detail so repeated MEM
    // slice/bank issues collapse into actual continuous intervals.
    if (mergeKey.slot == unset) {
        auto [it, inserted] = slots_.try_emplace(mergeKey.name, last_event_.size());
        if (inserted) last_event_.push_back(unset);
        mergeKey.slot = it->second;
    }
    auto& previous = last_event_[mergeKey.slot];
    if (previous != unset &&
        (!details_ || issueData.empty() ||
         details_->bytes(events_[previous].sequence) + 1 + issueData.size()
             <= InstructionDetails::max_field)) {
        Event& event = events_[previous];
        if (mergeOverlaps && event.repeat_count == 1 && startCycle <= event.end_cycle) {
            event.end_cycle = std::max(event.end_cycle, endCycle);
            if (details_) details_->append(event.sequence, issueData);
            event.issue_count += issueCount;
            return;
        }
        const std::int64_t duration = event.end_cycle - event.start_cycle;
        const std::int64_t lastStart = event.start_cycle
            + static_cast<std::int64_t>(event.repeat_count - 1)
                * event.repeat_interval;
        const std::int64_t interval = startCycle - lastStart;
        if (interval > 0 && endCycle - startCycle == duration
            && (event.repeat_count == 1
                || interval == event.repeat_interval)) {
            if (event.repeat_count == 1)
                event.repeat_interval = interval;
            ++event.repeat_count;
            if (details_) details_->append(event.sequence, issueData);
            event.issue_count += issueCount;
            return;
        }
    }
    if (details_) details_->append(sequence_, issueData);
    previous = events_.size();
    events_.push_back(Event {startCycle, endCycle, resource,
        detail, issueCount, 1, 0, 1, 0, sequence_++});
}

// Reuse frequent labels and their exact merge keys. A hit must never skip
// sampling a cycle, collecting parameters, or reporting a native launch.
struct RuntimeExecutionTrace::NativeLabels {
    struct Label {
        std::string resource, detail;
        MergeKey key;

        Label() = default;
        Label(std::string name, std::string value)
            : resource(std::move(name)), detail(std::move(value)), key{resource + '\0' + detail} {}
    };
    struct Launch {
        std::optional<std::pair<std::uint64_t,bool>> state;
        NativeIssue event;
        Label label;
    };
    struct Unit {
        std::string prefix;
        Label busy, weight, result;
        std::vector<Label> mac;
        Launch compute, load, parameter, dequant;
    };
    using Page = std::tuple<decltype(BinaryWeightPageUse::binding_index),
        decltype(BinaryWeightPageUse::page_index), decltype(BinaryWeightPageUse::bank),
        decltype(BinaryWeightPageUse::ready_cycle)>;
    std::optional<Page> page;
    Label page_wait;
    Label sampled;
    Label hold{"ICU.ComputeHold","evidence=observed"};
    Label frozen{"ICU.ComputeFrozen","evidence=observed"};
    Label vxm_busy{"VXM.CommandBusy","native command port unavailable after tick"};
    std::array<Unit, hw::kMxmCount> units;
    std::array<Label, hw::kVxmAluCount> lanes;
    std::array<std::array<Label,VxmSlice::kTileCount+1>,4> tiles;
    std::size_t per_side;

    explicit NativeLabels(std::size_t side) : per_side(side) {
        const rtl::Config geometry;
        sampled = Label("Trace.Sampled", "mxms_per_side=" + std::to_string(side)
            + " rows=" + std::to_string(geometry.rows)
            + " columns=" + std::to_string(geometry.columns)
            + " terms=" + std::to_string(geometry.terms)
            + " outputs=" + std::to_string(geometry.outputs)
            + " vxm_tiles=" + std::to_string(VxmSlice::kTileCount));
        for (std::size_t i=0; i<units.size(); ++i) {
            auto& unit = units[i];
            unit.prefix = std::string(i < hw::kMxmsPerHemisphere ? "MXM.E" : "MXM.W")
                + std::to_string(i % hw::kMxmsPerHemisphere) + ".";
            unit.busy = Label(unit.prefix + "Busy", "evidence=observed");
            unit.weight = Label(unit.prefix + "WeightIngress", "evidence=observed");
            unit.result = Label(unit.prefix + "Result", "evidence=observed");
        }
        for (std::size_t i=0; i<lanes.size(); ++i)
            lanes[i] = Label("VXM.C"+std::to_string(i), "native arithmetic SL0");
    }
};

void RuntimeExecutionTrace::sample_native(TspSliceSystem& system, std::int64_t cycle)
{
    // Read post-edge SL0, once per launch. Other rows are propagation of
    // the same instruction. Native expert programs bypass program.queues.
    // Reuse the destination strings on consecutive pulses. Keep the
    // public vector limited to launches on this edge, even on a hold or
    // early return. Keep no references to mutable label cache entries.
    struct LaunchFrame {
        std::vector<NativeIssue>& issues;
        std::size_t count{};
        void append(const NativeIssue& issue) {
            if (count == issues.size()) issues.push_back(issue);
            else issues[count] = issue;
            ++count;
        }
        ~LaunchFrame() { issues.resize(count); }
    } frame{native_issues_};
    const auto emit = [&](std::string resource, std::string stage,
                          std::string opcode, std::string detail, std::string fields = {}) {
        record_interval(cycle, cycle + 1, resource,
            opcode + " stage=" + stage + " " + detail, 1, true, std::move(fields));
        frame.append({std::move(resource), std::move(stage),
            std::move(opcode), std::move(detail)});
    };
    // Keep occupancy separate from launch counts. A program may have no
    // launches on an enabled unit, so report the denominator explicitly.
    const rtl::Config geometry;
    const auto perSide = system.hardware_configuration().mxms_per_hemisphere;
    const bool capture = in_window(cycle);
    if (!native_labels_ || native_labels_->per_side != perSide)
        native_labels_ = std::make_shared<NativeLabels>(perSide);
    auto& labels = *native_labels_;
    const auto one = [&](const NativeLabels::Label& label, const std::string& fields = {}) {
        record_labeled(cycle, cycle+1, label.resource, label.detail, 1, true, fields, label.key);
    };
    const auto observe = [&](std::string resource, std::string detail) {
        record_interval(cycle, cycle + 1, std::move(resource), std::move(detail));
    };
    if (capture) {
        one(labels.sampled);
        if (!system.icu().compute_enabled() && !system.icu().program_loading())
            one(labels.hold);
        const auto& dispatch = system.expert_tasks();
        const auto& weights = system.expert_weights();
        if (!dispatch.idle()) {
            observe("MoE.Dispatch", "evidence=observed controller=task");
            // A lease can stay alive after DMA completes. Match the active
            // task before querying ready(), excluding next-expert prefetch.
            const auto id = dispatch.task().identity;
            if (id.task_id && !system.expert_macros().idle() && !weights.idle()
                && weights.loading_task().identity == id && !weights.ready(id))
                observe("MoE.WeightPending", "evidence=observed task="
                    + std::to_string(id.task_id));
        }
        if (!system.routing_combine().idle())
            observe("MoE.CombineActive", "evidence=observed");
    }
#ifdef FTLPU_EXPERIMENTAL_PAGE_HOLD
    // A held latch retains its valid bit but produces no new edge.
    if (system.compute_frozen()) {
        if (capture) one(labels.frozen);
        return;
    }
#endif
    for (std::size_t i = 0; i < hw::kMxmCount; ++i) {
        const auto local = i % hw::kMxmsPerHemisphere;
        if (local >= perSide) continue;
        const auto& core = system.mxm_unit(i).core();
        // Older cores need the full scan. Instruction details also
        // consult the backend program independently of visible pulses.
        if (!details_ && [](const auto& unit) {
                if constexpr (requires { unit.quiet(); }) return unit.quiet();
                return false;
            }(core)) continue;
        const auto& out = core.output();
        auto& unit = labels.units[i];
        const auto& name = unit.prefix;
        // Each post-edge row pulse enters column zero on the next edge
        // and propagates one column per cycle (native_core.hpp). Preserve
        // overlapping waves so the analyzer can sum active supercells.
        const auto rows = std::ranges::count_if(out.compute, [](const auto& c) { return bool(c); });
        if (rows) {
            const auto count = static_cast<std::size_t>(rows);
            if (unit.mac.size() <= count) unit.mac.resize(count+1);
            auto& label = unit.mac[count];
            if (label.key.name.empty())
                label = NativeLabels::Label(name + "MAC", "evidence=derived active_rows=" + std::to_string(rows));
            record_labeled(cycle+1, cycle+1+geometry.columns, label.resource, label.detail,
                           1, false, {}, label.key);
        }
        if (capture && !core.idle()) {
            one(unit.busy);
            if (std::ranges::any_of(out.weight_consume, [](const auto& streams) {
                    return std::ranges::any_of(streams, [](auto mask) { return mask != 0; });
                }))
                one(unit.weight);
            if (std::ranges::any_of(out.result, [](const auto& r) { return bool(r.values); }))
                one(unit.result);
        }
        // SL0 shows the commands entering the four row pipelines on this edge.
        // The backend is not exposed on the core output. Mark its decoded
        // program events separately, never as observed queue pops.
        const auto launch = [&](NativeLabels::Launch& last, const char* queue,
                                const char* opcode, const auto& command,
                                const char* port, bool buffer) {
            std::string fields;
            if (details_ && capture) {
                const auto& p = system.icu().native_mxm_iq(i).program();
                std::ostringstream os;
                os << "unit=" << i;
                if constexpr (requires { command.activation_stream; })
                    os << " activation_stream=" << stream_name(StreamId::from_packed(command.activation_stream));
                else if constexpr (requires { command.column; })
                    os << " column=" << command.column << " weight_stream=" << p.weight_q_stream;
                else if constexpr (requires { command.scale_mode; }) {
                    constexpr const char* scales[] = {"BF16","FP32","UE8M0","NVFP4"};
                    os << " scale=" << scales[unsigned(command.scale_mode)] << " zero_mode=" << unsigned(command.zero_mode)
                       << " parameter_streams=";
                    for (std::size_t j = 0; j < p.parameter_streams.size(); ++j)
                        os << (j ? "," : "") << p.parameter_streams[j];
                } else if constexpr (requires { command.format; }) {
                    constexpr const char* formats[] = {"INT8","FP4E2M1","FP8E4M3Fn","BF16Direct"};
                    os << " format=" << formats[unsigned(command.format)];
                }
                fields = os.str();
            }
            const auto word = command.encode();
            const auto state = std::pair<std::uint64_t,bool>{word,buffer};
            if (!last.state || *last.state != state) {
                last.event = {name + queue, "launch", opcode, "evidence=observed sl=0 word="
                    + std::to_string(word) + " " + port + "=" + std::to_string(buffer)};
                last.label = NativeLabels::Label(last.event.resource,
                    last.event.opcode + " stage=launch " + last.event.detail);
                last.state = state;
            }
            one(last.label, fields);
            frame.append(last.event);
        };
        if (const auto& c = out.compute.front(); c)
            launch(unit.compute, "Compute", "NMX2_COMPUTE", *c, "buffer", c->weight_buffer);
        if (const auto& c = out.load.front(); c)
            launch(unit.load, "Load", "NMX2_LOAD", *c, "buffer", c->weight_buffer);
        if (const auto& c = out.parameter.front(); c)
            launch(unit.parameter, "Parameter", "NMX2_PARAMETER", *c, "parameter_buffer", c->parameter_buffer);
        if (const auto& c = out.dequant.front(); c)
            launch(unit.dequant, "Dequant", "NMX2_DEQUANT", *c, "parameter_buffer", c->parameter_buffer);
        if (details_ && capture && system.icu().compute_enabled()) {
            auto fields = details_->backend(system, unsigned(i));
            if (fields != "params=unmatched")
                emit(name + "Backend", "scheduled", "NMX2_BACKEND",
                    "evidence=program sl=0", std::move(fields));
        }
    }

    const auto& vxm = system.vxm_unit();
    if (capture && vxm.topk().active()) {
        observe("VXM.TopKActive", "evidence=observed");
    } else if (capture && ![](const auto& slice) {
            if constexpr (requires { slice.tile_trace_quiet(); }) return slice.tile_trace_quiet();
            return false;
        }(vxm)) {
        unsigned busy = 0, waiting = 0, consumed = 0, results = 0;
        for (std::size_t t = 0; t < VxmSlice::kTileCount; ++t) {
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
            const auto& out = vxm.tile_output(t);
            busy += !vxm.tile_idle(t);
#else
            const auto& tile = vxm.native_tile(t);
            const auto& out = tile.output();
            busy += !tile.idle();
#endif
            consumed += std::ranges::any_of(out.consume, [](bool v) { return v; });
            results += std::ranges::any_of(out.valid, [](bool v) { return v; });
            // Required is the pre-edge request. Consume is the actual
            // handshake for this beat, including each half of FP32.
            if (const auto& required = vxm.required_streams_at(t))
                for (std::size_t s = 0; s < required->size(); ++s)
                    if ((*required)[s] && !out.consume[s]) {
                        ++waiting;
                        break;
                    }
        }
        const auto tiles = [&](unsigned kind, const char* resource, unsigned count) {
            if (!count) return;
            auto& label = labels.tiles[kind][count];
            if (label.key.name.empty())
                label = NativeLabels::Label(resource, "evidence=observed tiles=" + std::to_string(count));
            one(label);
        };
        tiles(0, "VXM.TileBusy", busy);
        tiles(1, "VXM.InputWait", waiting);
        tiles(2, "VXM.Input", consumed);
        tiles(3, "VXM.Result", results);
    }

    // VxmSlice logs the accepted tile inputs after controller handshaking.
    // SL0 loads one tick after command acceptance, even for RCU-owned
    // commands. A resident repeat produces one execute pulse per iteration.
    const auto log = vxm_log_.view();
    const auto start = log.find(" SL=0 load=");
    if (start != std::string_view::npos) {
        const auto edge = log.substr(start, log.find('\n', start) - start);
        const bool columns = edge.find(" columns=1") != std::string_view::npos;
        if (edge.find("load=1") != std::string_view::npos) {
            if (cycle > 0)
                record_interval(cycle - 1, cycle, "VXM.Command",
                    columns ? "NVX2_COMMAND stage=accept evidence=derived rule=sl0_load_minus_one"
                            : "NVX1_COMMAND stage=accept evidence=derived rule=sl0_load_minus_one", 1, true,
                    details_ ? details_->vector_command(system) : std::string{});
            emit("VXM.Configure", "configure", columns ? "NVX2_CONFIGURE" : "NVX1_CONFIGURE", "evidence=observed sl=0");
        }
        if (edge.find("execute=1") != std::string_view::npos)
            emit("VXM.Execute", "execute", columns ? "NVX2_EXECUTE" : "NVX1_EXECUTE", "evidence=observed sl=0");
        if (edge.find("done=1") != std::string_view::npos)
            emit("VXM.Done", "done", columns ? "NVX2_DONE" : "NVX1_DONE", "evidence=observed sl=0");
    }
    if (!log.empty()) vxm_log_.str({});
}

unsigned RuntimeExecutionTrace::arithmetic_mask(TspSliceSystem& system) const
{
    return native_vxm_ && !system.compute_frozen()
        ? system.vxm_unit().arithmetic_stages(0) : 0;
}

bool RuntimeExecutionTrace::waiting_for_page(TspSliceSystem& system, bool enabled) const
{
    auto& icu = system.icu();
    if (!enabled) return !icu.program_loading();
    if (!has_page_events_) return false;
    const auto waiting = [&](const auto& queue) {
        if (queue.last_trace().action != IcuQueueAction::EventWait) return false;
        const auto* event = wait_source(queue);
        return event && event->source == QueueEventSource::PageCommit;
    };
    for (const auto& ref : queues_) {
        const auto side = static_cast<Hemisphere>(ref.index);
        switch (ref.kind) {
        case QueueKind::Mem:
            if (waiting(static_cast<const InstructionControlUnit&>(icu).mem_iq(ref.index))) return true;
            break;
        case QueueKind::Vxm: if (waiting(icu.vxm_iq(ref.index))) return true; break;
        case QueueKind::SxmTranspose: if (waiting(icu.sxm_transpose_iq(side))) return true; break;
        case QueueKind::SxmPermute: if (waiting(icu.sxm_permute_iq(side))) return true; break;
        case QueueKind::Routing: if (waiting(icu.routing_iq())) return true; break;
        default: break;
        }
    }
    return false;
}

void RuntimeExecutionTrace::count_edge(TspSliceSystem& system, bool enabled,
                                       ComputeCounters& counts) const
{
    unsigned mxm = 0;
    if (!system.compute_frozen()) {
        for (std::size_t side = 0; side < hw::kHemispheres; ++side)
            for (std::size_t local = 0; local < mxms_per_hemisphere_; ++local) {
                const auto unit = side * hw::kMxmsPerHemisphere + local;
                mxm += bool(system.mxm_unit(unit).core().output().compute.front());
            }
    }
    counts.add_edge(mxm, std::popcount(arithmetic_mask(system)), waiting_for_page(system, enabled));
}

void RuntimeExecutionTrace::sample(TspSliceSystem& system,
    std::uint64_t physicalCycle, bool programIssueEnabled,
    const BinaryWeightPageUse* waitingPage)
{
    // Include MAC waves that enter the window from earlier row pulses.
    const auto global = cycle_offset_ + static_cast<std::int64_t>(physicalCycle);
    if (global >= window_begin_ - static_cast<std::int64_t>(rtl::Config{}.columns)
        && global <= window_end_)
        sample_native(system, physicalCycle);
    else
        native_issues_.clear();
    if (details_ && system.icu().compute_enabled()) ++details_->enabled_edges;
    // Long SXM and legacy VXM intervals may start before the window.
    if (cycle_offset_ + static_cast<std::int64_t>(physicalCycle) >= window_end_) return;
    auto& icu = system.icu();
    const auto record = [&](std::string resource, std::string detail,
                            std::size_t duration = 1, std::string data = {}) {
        record_interval(static_cast<std::int64_t>(physicalCycle),
            static_cast<std::int64_t>(physicalCycle + duration),
            std::move(resource), std::move(detail), 1, true, std::move(data));
    };
    // Keep main's SL0 arithmetic lanes separate from instruction launches.
    if (native_vxm_
#ifdef FTLPU_EXPERIMENTAL_PAGE_HOLD
        && !system.compute_frozen()
#endif
    ) {
        const auto active = [&](const NativeLabels::Label& label) {
            record_labeled(physicalCycle, physicalCycle+1, label.resource, label.detail,
                           1, true, {}, label.key);
        };
        // A pre-window sample may not yet have initialized the cache.
        if (!native_labels_)
            native_labels_ = std::make_shared<NativeLabels>(
                system.hardware_configuration().mxms_per_hemisphere);
        if (!system.vxm_unit().command_ready()) active(native_labels_->vxm_busy);
        const auto arithmetic = arithmetic_mask(system);
        for (unsigned stage = 0; stage < hw::kVxmAluCount; ++stage)
            if (arithmetic & (1u << stage))
                active(native_labels_->lanes[stage]);
    }
    const auto recordEventWait = [&](const auto& queue,
                                     const char* kind, std::size_t index) {
        const auto action = queue.last_trace().action;
        if (action != IcuQueueAction::EventWait &&
            !(details_ && in_window(physicalCycle) &&
              (action == IcuQueueAction::SyncWait || action == IcuQueueAction::SynchronizedWait ||
               action == IcuQueueAction::SynchronizedDelay || action == IcuQueueAction::SyncRelease ||
               action == IcuQueueAction::EventRelease || action == IcuQueueAction::Notify ||
               action == IcuQueueAction::Nop))) return false;
        std::string location = std::string("queue=") + kind + " index=" + std::to_string(index);
        if (action != IcuQueueAction::EventWait) {
            // Wait samples are state, not repeated instruction launches.
            if (action == IcuQueueAction::SyncWait || action == IcuQueueAction::SynchronizedWait
                || action == IcuQueueAction::SynchronizedDelay) {
                record("ICU.ControlWait", with_issue_pc(location + " action=" + icu_action_name(action), queue));
            } else {
                record("ICU.Control", with_issue_pc(std::string(icu_action_name(action)) + " " + location, queue),
                       1, details_->queue_fields(queue));
            }
            return false;
        }
        if (queue.last_trace().issue_pc.has_value())
            location += " pc="
                + std::to_string(*queue.last_trace().issue_pc);
        // A WAIT_EVENT can also join an on-chip routing task. Unknown
        // events must not make an otherwise idle cycle disappear from
        // the compute window. A global page hold is recorded separately.
        const char* resource = "ICU.EventWait";
        if (const auto* event = wait_source(queue)) {
            location += " event=" + std::to_string(event->tag);
            if (event->source == QueueEventSource::Routing)
                resource = "ICU.RoutingWait";
            else if (event->source == QueueEventSource::PageCommit)
                resource = "ICU.PageReadyWait";
        }
        record(resource, std::move(location));
        return true;
    };

    if (!programIssueEnabled) {
        if (icu.program_loading()) {
            // Every queue is frozen while physical iMEM is written/primed.
            // Its previous last_trace is not another FU or transport issue.
            record("ICU.ImemLoadWait", "wait=instruction_image_load_or_prime");
            return;
        }
        if (!native_labels_)
            native_labels_ = std::make_shared<NativeLabels>(
                system.hardware_configuration().mxms_per_hemisphere);
        auto& labels = *native_labels_;
        std::optional<NativeLabels::Page> page;
        if (waitingPage)
            page.emplace(waitingPage->binding_index, waitingPage->page_index,
                         waitingPage->bank, waitingPage->ready_cycle);
        if (labels.page_wait.key.name.empty() || labels.page != page) {
            std::ostringstream detail;
            detail << "wait=page_ready";
            if (waitingPage)
                detail << " binding=" << waitingPage->binding_index
                       << " page=" << waitingPage->page_index
                       << " bank=" << waitingPage->bank
                       << " consumer_cycle=" << waitingPage->ready_cycle;
            labels.page_wait = NativeLabels::Label("ICU.PageReadyWait", detail.str());
            labels.page = page;
        }
        const auto& wait = labels.page_wait;
        record_labeled(physicalCycle, physicalCycle + 1, wait.resource, wait.detail,
                       1, true, {}, wait.key);
    }

    const bool capturing = in_window(physicalCycle);
    for (const QueueRef& ref : queues_) {
        if (!capturing && ref.kind != QueueKind::Vxm
            && ref.kind != QueueKind::SxmTranspose && ref.kind != QueueKind::SxmPermute)
            continue;
        // During a page-ready hold, all ordinary queues retain their previous
        // trace state because they are not ticked. MEM queues are different:
        // transport-only mode ticks them so an in-order MEM_WRITE_SYNC can
        // keep draining the arriving page. Sample only those MEM queues while
        // the ordinary program is paused; otherwise stale MXM/VXM/SXM state
        // would look like repeated FU issues.
        if (!programIssueEnabled && ref.kind != QueueKind::Mem)
            continue;
        {
            switch (ref.kind) {
            case QueueKind::Mem: {
                const auto& queue = icu.mem_iq(ref.index);
                if (recordEventWait(queue, "mem", ref.index))
                    break;
                const auto* instruction = last_issued(queue);
                if (instruction == nullptr) break;
                auto& label = mem_labels_[ref.label];
                const auto& trace = queue.last_trace();
                const bool sync = trace.action == IcuQueueAction::SynchronizedIssue;
                if (label.key.name.empty() || label.pc != trace.issue_pc ||
                    label.opcode != unsigned(instruction->opcode) ||
                    label.tap != instruction->preserve_stream || label.synchronized != sync ||
                    label.stream != instruction->stream || label.map_stream != instruction->map_stream) {
                    auto [resource, detail] = describe_mem(ref.index, *instruction, trace.action);
                    label.resource = std::move(resource);
                    label.detail = with_issue_pc(std::move(detail), queue);
                    label.key = MergeKey{label.resource + '\0' + label.detail};
                    label.pc = trace.issue_pc;
                    label.opcode = unsigned(instruction->opcode);
                    label.tap = instruction->preserve_stream;
                    label.synchronized = sync;
                    label.stream = instruction->stream;
                    label.map_stream = instruction->map_stream;
                }
                record_labeled(physicalCycle, physicalCycle + 1, label.resource, label.detail, 1, true,
                    details_ ? details_->memory(queue, ref.index, *instruction) : std::string{}, label.key);
                break;
            }
            case QueueKind::MxmLoad:
        case QueueKind::MxmCompute:
        case QueueKind::MxmDequant:
            throw std::logic_error("MXM trace requires a native image");
            case QueueKind::Vxm: {
                const auto& queue = icu.vxm_iq(ref.index);
                if (recordEventWait(queue, "vxm", ref.index))
                    break;
                const auto* packet = last_issued(queue);
                if (packet == nullptr) break;
            const auto& instruction = *packet;
                    std::ostringstream detail;
                    detail << "rows=" << instruction.rows << " columns=" << instruction.columns
                           << " k=" << instruction.k << " mask=" << instruction.has_mask;
                    record("VXM.TOPK", with_issue_pc(detail.str(), queue));
                    break;
            }
            case QueueKind::SxmTranspose:
            case QueueKind::SxmPermute: {
                const auto side = static_cast<Hemisphere>(ref.index);
                const auto recordSxm = [&](const auto& queue,
                                           const char* queueName,
                                           const char* unitName) {
                    if (recordEventWait(queue, queueName, ref.index))
                        return;
                    const auto* issued = last_issued(queue);
                    if (issued == nullptr) return;
                    const bool transpose = ref.kind == QueueKind::SxmTranspose;
                const auto duration = issued->opcode == SxmOpcode::FifoTranspose
                    ? sxm_fifo::execution_cycles : transpose ? sxm_timing::transpose_cycles
                                                    : sxm_timing::rotate_cycles;
                    std::string fields;
                    if (details_) {
                        std::ostringstream os;
                        os << details_->queue_fields(queue)
                           << " issue_cycle=" << cycle_offset_ + physicalCycle << " duration=" << duration;
                        const auto streams = [&](const char* key, const auto& ports) {
                            os << " " << key << '=';
                            for (std::size_t j = 0; j < ports.size(); ++j)
                                os << (j ? "," : "") << stream_name(StreamId::from_packed(ports[j].stream));
                        };
                        streams("src", issued->src_streams);
                        streams("dst", issued->dst_streams);
                        if (issued->opcode == SxmOpcode::VectorRotate)
                            os << " rotation=" << issued->shift_distance;
                        os << " packet=";
                        bool first = true;
                        for (const auto& word : isa::encode_sxm_packet(*issued))
                            for (auto lane : word.lanes) {
                                os << (first ? "" : ",") << lane;
                                first = false;
                            }
                        fields = os.str();
                    }
                    record_interval(physicalCycle, physicalCycle + duration,
                        std::string("SXM.") + (side == Hemisphere::East ? "E." : "W.") + unitName,
                        with_issue_pc(transpose ? "LocalTranspose" : "VectorRotate", queue), 1, false, std::move(fields));
                };
                if (ref.kind == QueueKind::SxmTranspose)
                    recordSxm(icu.sxm_transpose_iq(side),
                        "sxm_transpose", "Transpose");
                else
                    recordSxm(icu.sxm_permute_iq(side),
                        "sxm_permute", "Permute");
                break;
            }
            case QueueKind::Routing: {
                const auto& queue=icu.routing_iq();
                if(recordEventWait(queue, "routing", 0))break;
                if(const auto* instruction=last_issued(queue))
                    record("RCU.Command",with_issue_pc(std::string(routing_opcode_name(instruction->opcode))+" descriptor="+std::to_string(instruction->descriptor)+" instance="+std::to_string(instruction->completion),queue),
                        1, details_ ? details_->queue_fields(queue) : std::string{});
                if(system.routing().busy() && !system.routing().trace().empty()) {
                    const auto& execution=system.routing().trace().back();
                    record("RCU.Execute",std::string(routing_opcode_name(execution.opcode))+" instance="+std::to_string(execution.instance));
                }
                break;
            }
            case QueueKind::C2cDma:
            case QueueKind::C2cTx:
            case QueueKind::C2cRx:
                // Sampled once below, independent of the program hold.
                break;
            }
        }
    }

    if (!capturing) return;
    for (std::size_t side = 0; side < hw::kHemispheres; ++side) {
        const auto hemisphere = static_cast<Hemisphere>(side);
        const char* sideName = side == 0 ? "E" : "W";
        const auto& dmaQueue = icu.c2c_dma_iq(hemisphere);
        if (const auto* instruction = last_issued(dmaQueue)) {
            std::ostringstream detail;
            detail << "stream=" << instruction->stream_index
                   << " vectors=" << instruction->vector_count
                   << " ddr4=" << instruction->ddr4_address;
            const auto index = dma_row_index(*instruction);
            if (index.row_limit)
                detail << " index_ddr=" << index.address
                       << " row_bytes=512 rows=" << index.row_limit;
            record(std::string("C2C.") + sideName + ".DMA",
                with_issue_pc(detail.str(), dmaQueue), 1, details_ ? details_->queue_fields(dmaQueue)
                    + " direction=" + (instruction->direction == C2cDmaDirection::Ddr4ToC2c ? "DDR4_to_C2C" : "C2C_to_DDR4")
                    + " stride_bytes=" + std::to_string(instruction->address_stride_bytes)
                    + " sync_tag=" + std::to_string(instruction->sync_tag) : std::string{});
        }
        if (details_) {
            const auto& tx = icu.c2c_tx_iq(hemisphere);
            if (const auto* ins = last_issued(tx)) {
                record(std::string("C2C.") + sideName + ".TX",
                    with_issue_pc("stream=" + std::to_string(ins->stream_index)
                        + " vectors=" + std::to_string(ins->vector_count), tx), 1,
                    details_->queue_fields(tx) + " fabric_stream=" + std::to_string(ins->fabric_stream_index)
                        + " sync_tag=" + std::to_string(ins->sync_tag));
            }
        }
        const auto& rxQueue = icu.c2c_rx_iq(hemisphere);
        if (const auto* instruction = last_issued(rxQueue)) {
            std::ostringstream detail;
            detail << "stream=" << instruction->stream_index
                   << " vectors=" << instruction->vector_count
                   << " target_slice=" << instruction->consumer.mem_slice
                   << " bank=" << instruction->consumer.mem_bank;
            record(std::string("C2C.") + sideName + ".RX",
                with_issue_pc(detail.str(), rxQueue), 1, details_ ? details_->queue_fields(rxQueue)
                    + " fabric_stream=" + std::to_string(instruction->fabric_stream_index)
                    + " sync_tag=" + std::to_string(instruction->sync_tag)
                    + " base_row=" + std::to_string(instruction->consumer.base_row)
                    + " row_stride=" + std::to_string(instruction->consumer.row_stride) : std::string{});
        }
    }
}

void RuntimeExecutionTrace::write_csv(
    const std::filesystem::path& path) const
{
    std::ofstream output(path, std::ios::trunc);
    if (!output)
        throw std::runtime_error(
            "cannot open runtime execution trace: " + path.string());
    output << "start,end,resource,detail,pattern,inner_count,inner_interval,"
              "inner_stride,outer_count,outer_interval,outer_stride,skip_first,"
              "induction,base_delta" << (details_ ? ",issue_data" : "") << '\n';
    std::unordered_map<std::size_t, std::vector<std::size_t>> outer_records;
    std::unordered_map<std::size_t, std::size_t> merged_bytes;
    auto events = events_;
#ifdef FTLPU_EXPERIMENTAL_PAGE_HOLD
    // MAC is a derived wave, issued before a later HOLD is known. Slice
    // the wave in physical time, counting only enabled propagation edges.
    std::vector<std::pair<std::int64_t, std::int64_t>> frozen;
    for (const auto& e : events)
        if (e.resource == "ICU.ComputeFrozen")
            for (std::size_t i = 0; i < e.repeat_count; ++i) {
                auto offset = static_cast<std::int64_t>(i) * e.repeat_interval;
                frozen.emplace_back(e.start_cycle + offset, e.end_cycle + offset);
            }
    if (!frozen.empty()) {
        std::ranges::sort(frozen);
        std::vector<Event> split;
        std::erase_if(events, [&](const Event& e) {
            if (!e.resource.ends_with(".MAC")) return false;
            auto stop = std::ranges::lower_bound(frozen, e.start_cycle,
                {}, [](auto interval) { return interval.second; });
            if (stop == frozen.end() || stop->first >= e.end_cycle +
                static_cast<std::int64_t>(e.repeat_count - 1) * e.repeat_interval) return false;
            auto emit = [&](std::int64_t begin, std::int64_t end, std::size_t n) {
                if (begin >= end || !n) return;
                auto& part = split.emplace_back(e);
                part.start_cycle = begin;
                part.end_cycle = std::min(end, window_end_);
                part.repeat_count = part.issue_count = n;
                if (n == 1) part.repeat_interval = 0;
            };
            std::size_t clean = 0;
            for (std::size_t i = 0; i < e.repeat_count; ++i) {
                auto start = e.start_cycle + static_cast<std::int64_t>(i) * e.repeat_interval;
                auto end = start + (e.end_cycle - e.start_cycle);
                while (stop != frozen.end() && stop->second <= start) ++stop;
                if (stop == frozen.end() || end <= stop->first) continue;
                auto shift = static_cast<std::int64_t>(clean) * e.repeat_interval;
                emit(e.start_cycle + shift, e.end_cycle + shift, i - clean);
                for (auto it = stop; it != frozen.end() && it->first < end; ++it) {
                    emit(start, it->first, 1);
                    end += it->second - std::max(it->first, start);
                    start = it->second;
                }
                if (start < window_end_) emit(start, end, 1);
                clean = i + 1;
            }
            auto shift = static_cast<std::int64_t>(clean) * e.repeat_interval;
            emit(e.start_cycle + shift, e.end_cycle + shift, e.repeat_count - clean);
            return true;
        });
        events.insert(events.end(), split.begin(), split.end());
    }
#endif
    std::ranges::sort(events, [](const Event& left, const Event& right) {
        if (left.start_cycle != right.start_cycle)
            return left.start_cycle < right.start_cycle;
        if (left.resource != right.resource)
            return left.resource < right.resource;
        return left.sequence < right.sequence;
    });
    std::vector<Event> compacted;
    compacted.reserve(events.size());
    std::unordered_map<std::string, std::size_t> lastPattern;
    std::string key;
    for (Event& event : events) {
        const std::int64_t duration = event.end_cycle - event.start_cycle;
        key.assign(event.resource).append(1, '\0').append(event.detail).append(1, '\0')
            .append(std::to_string(duration)).append(1, ':')
            .append(std::to_string(event.repeat_count)).append(1, ':')
            .append(std::to_string(event.repeat_interval));
        const auto previous = lastPattern.find(key);
        if (previous != lastPattern.end()) {
            Event& pattern = compacted[previous->second];
            const std::int64_t lastOuterStart = pattern.start_cycle
                + static_cast<std::int64_t>(pattern.outer_count - 1)
                    * pattern.outer_interval;
            const std::int64_t interval = event.start_cycle - lastOuterStart;
            const auto extra = details_ ? details_->bytes(event.sequence) : 0;
            const bool fits = !extra || details_->bytes(pattern.sequence)
                + merged_bytes[pattern.sequence] + 1 + extra <= InstructionDetails::max_field;
            if (fits && interval > 0
                && (pattern.outer_count == 1
                    || interval == pattern.outer_interval)) {
                if (pattern.outer_count == 1)
                    pattern.outer_interval = interval;
                if (extra) {
                    merged_bytes[pattern.sequence] += extra + 1;
                    outer_records[pattern.sequence].push_back(event.sequence);
                }
                ++pattern.outer_count;
                pattern.issue_count += event.issue_count;
                continue;
            }
        }
        lastPattern[key] = compacted.size();
        compacted.push_back(std::move(event));
    }
    std::ranges::sort(compacted, [](const Event& left, const Event& right) {
        if (left.start_cycle != right.start_cycle)
            return left.start_cycle < right.start_cycle;
        if (left.resource != right.resource)
            return left.resource < right.resource;
        return left.sequence < right.sequence;
    });
    for (const Event& event : compacted) {
        std::ostringstream detail;
        detail << event.detail << " source=runtime issues="
               << event.issue_count;
        output << event.start_cycle << ',' << event.end_cycle << ','
               << csv_field(event.resource) << ','
               << csv_field(detail.str())
               << ',' << csv_field(event.outer_count > 1
                        ? "repeat2d"
                        : event.repeat_count > 1 ? "repeat" : "single")
               << ',' << event.repeat_count << ','
               << event.repeat_interval
               << ",0," << event.outer_count << ','
               << event.outer_interval << ",0,0,\"none\",0";
        if (details_) {
            std::string data;
            const auto append = [&](std::size_t id) {
                const auto it = details_->records.find(id);
                if (it == details_->records.end()) return;
                if (!data.empty()) data += '|';
                data += it->second;
            };
            append(event.sequence);
            if (auto it = outer_records.find(event.sequence); it != outer_records.end())
                for (auto id : it->second) append(id);
            output << ',' << csv_field(data);
        }
        output << '\n';
    }
}

void MemExecutionTrace::begin_segment(
    std::int64_t cycleOffset, bool append)
{
    if (!append) events_.clear();
    cycle_offset_ = cycleOffset;
}

void MemExecutionTrace::write_header(std::ostream& output)
{
    output << "cycle,hemisphere,slice,bank,port,tile,stage,action,opcode,"
              "address,stream_direction,stream_index,sr_column,vector_tag,"
              "data_hex,source,pc,iq_before,iq_after\n";
}

void MemExecutionTrace::write_event(
    std::ostream& output, const Event& event)
{
    output << event.cycle << ','
           << (event.hemisphere == 0 ? "E" : "W") << ','
           << event.slice << ',' << event.bank << ','
           << (event.port == 0 ? "read" : "write") << ',';
    if (event.tile >= 0) output << event.tile;
    output << ',' << csv_field(event.stage)
           << ',' << csv_field(event.action)
           << ',' << csv_field(event.opcode) << ',';
    if (event.address >= 0) output << event.address;
    output << ',' << event.stream_direction << ',';
    if (event.stream_index >= 0) output << event.stream_index;
    output << ',';
    if (event.sr_column >= 0) output << event.sr_column;
    output << ',';
    if (event.has_vector_tag) output << event.vector_tag;
    output << ',' << csv_field(event.data_hex)
           << ',' << csv_field(event.source) << ',';
    if (event.pc >= 0) output << event.pc;
    output << ',' << event.iq_before << ',' << event.iq_after << '\n';
}

void MemExecutionTrace::stream_csv(const std::filesystem::path& path)
{
    if (stream_output_.is_open()) stream_output_.close();
    stream_output_.clear();
    stream_buffer_.resize(8 * 1024 * 1024);
    stream_output_.rdbuf()->pubsetbuf(
        stream_buffer_.data(),
        static_cast<std::streamsize>(stream_buffer_.size()));
    stream_output_.open(path, std::ios::trunc);
    if (!stream_output_)
        throw std::runtime_error(
            "cannot open streaming MEM execution trace: " + path.string());
    stream_path_ = path;
    events_.clear();
    write_header(stream_output_);
}

void MemExecutionTrace::record(Event event)
{
    if (stream_output_.is_open())
        write_event(stream_output_, event);
    else
        events_.push_back(std::move(event));
}

void MemExecutionTrace::sample(TspSliceSystem& system,
    std::uint64_t physicalCycle, bool programIssueEnabled)
{
    const auto cycle = cycle_offset_
        + static_cast<std::int64_t>(physicalCycle);
    auto& icu = system.icu();
    const auto addIcu = [&](std::size_t queueIndex,
                            const auto& queue,
                            const char* source,
                            bool gated) {
        const auto side = queueIndex
            / InstructionControlUnit::kMemQueuesPerHemisphere;
        const auto local = queueIndex
            % InstructionControlUnit::kMemQueuesPerHemisphere;
        const auto slice = local / hw::kMemBanksPerSlice;
        const auto bank = local % hw::kMemBanksPerSlice;
        const auto& trace = queue.last_trace();
        const bool pending = !queue.done();
        if (gated && !pending) return;
        if (!gated && trace.action == IcuQueueAction::Idle) return;

        Event event;
        event.cycle = cycle;
        event.hemisphere = static_cast<std::uint16_t>(side);
        event.slice = static_cast<std::uint16_t>(slice);
        event.bank = static_cast<std::uint16_t>(bank);
        event.port = 0;
        event.stage = "icu";
        event.action = gated ? "program_gated"
                             : icu_action_name(trace.action);
        event.source = source;
        event.pc = trace.issue_pc.has_value()
            ? static_cast<std::int64_t>(*trace.issue_pc) : -1;
        event.iq_before = trace.iq_before;
        event.iq_after = trace.iq_after;
        if (!gated) {
            if (const auto* instruction = last_issued(queue)) {
                event.opcode = mem_opcode_name(*instruction);
                event.port = static_cast<std::uint16_t>(
                    instruction->opcode == MemOpcode::Write
                    || instruction->opcode == MemOpcode::Scatter);
                event.address = static_cast<std::int64_t>(
                    instruction->address);
                event.stream_direction =
                    instruction->stream_id().direction()
                            == StreamDirection::East ? "E" : "W";
                event.stream_index = static_cast<std::int32_t>(
                    instruction->stream_id().index());
            }
        }
        record(std::move(event));
    };

    for (std::size_t queue = 0;
         queue < InstructionControlUnit::kMemQueues; ++queue) {
        const auto& memQueue = icu.mem_iq(queue);
        const bool gated = !programIssueEnabled
            && memQueue.last_trace().action
                == IcuQueueAction::ProgramPaused;
        addIcu(queue, memQueue, "program", gated);
    }

    for (std::size_t side = 0; side < hw::kHemispheres; ++side) {
        const auto hemisphere = static_cast<Hemisphere>(side);
        const auto& mem = system.mem_array(hemisphere);
        for (const auto& trace : mem.executed_instructions()) {
            Event event;
            event.cycle = cycle;
            event.hemisphere = static_cast<std::uint16_t>(side);
            event.slice = static_cast<std::uint16_t>(trace.mem_slice);
            event.bank = static_cast<std::uint16_t>(trace.bank);
            event.port = static_cast<std::uint16_t>(
                trace.instruction.opcode == MemOpcode::Write
                    || trace.instruction.opcode == MemOpcode::Scatter);
            event.tile = static_cast<std::int16_t>(trace.tile);
            event.stage = "pipeline";
            event.action = "execute";
            event.opcode = mem_opcode_name(trace.instruction);
            event.address = static_cast<std::int64_t>(
                trace.instruction.address);
            event.stream_direction =
                trace.instruction.stream_id().direction()
                        == StreamDirection::East ? "E" : "W";
            event.stream_index = static_cast<std::int32_t>(
                trace.instruction.stream_id().index());
            event.source = "mem_fu";
            record(std::move(event));
        }
        for (const auto& transfer : mem.executed_transfers()) {
            Event event;
            event.cycle = cycle;
            event.hemisphere = static_cast<std::uint16_t>(side);
            event.slice = static_cast<std::uint16_t>(transfer.mem_slice);
            event.bank = static_cast<std::uint16_t>(transfer.bank);
            event.port = static_cast<std::uint16_t>(
                transfer.kind
                    == MemArrayModel::MemTransfer::Kind::StoreStreamToSram);
            event.tile = static_cast<std::int16_t>(transfer.tile);
            event.stage = "sram";
            event.action = transfer.kind
                    == MemArrayModel::MemTransfer::Kind::StoreStreamToSram
                ? "write_commit" : "read_to_sr";
            event.opcode = transfer.kind
                    == MemArrayModel::MemTransfer::Kind::StoreStreamToSram
                ? "Write" : "Read";
            event.address = static_cast<std::int64_t>(transfer.address);
            event.stream_direction =
                transfer.stream.direction() == StreamDirection::East
                    ? "E" : "W";
            event.stream_index = static_cast<std::int32_t>(
                transfer.stream.index());
            event.sr_column = static_cast<std::int64_t>(
                transfer.sr_column);
            event.vector_tag = transfer.vector_tag;
            event.has_vector_tag = true;
            event.data_hex = transfer_bytes_hex(transfer);
            event.source = "mem_fu";
            record(std::move(event));
        }
    }
}

void MemExecutionTrace::write_csv(
    const std::filesystem::path& path) const
{
    if (stream_output_.is_open()) {
        if (std::filesystem::absolute(path).lexically_normal()
            != std::filesystem::absolute(stream_path_).lexically_normal())
            throw std::logic_error(
                "streaming MEM execution trace was opened at a different path");
        stream_output_.flush();
        if (!stream_output_)
            throw std::runtime_error(
                "failed to flush MEM execution trace: " + path.string());
        return;
    }
    std::ofstream output(path, std::ios::trunc);
    if (!output)
        throw std::runtime_error(
            "cannot open MEM execution trace: " + path.string());
    write_header(output);
    auto events = events_;
    std::ranges::sort(events, [](const Event& left, const Event& right) {
        return std::tie(left.cycle, left.hemisphere, left.slice, left.bank,
                   left.port, left.tile, left.stage)
            < std::tie(right.cycle, right.hemisphere, right.slice, right.bank,
                   right.port, right.tile, right.stage);
    });
    for (const auto& event : events) {
        write_event(output, event);
    }
}

} // namespace ftlpu::software::runtime
