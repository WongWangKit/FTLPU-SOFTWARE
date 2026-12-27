#include "ftlpu/software/runtime/schedule_trace.hpp"

#include "ftlpu/software/runtime/c2c_packet_routes.hpp"
#include "ftlpu/software/runtime/weight_prefetch_plan.hpp"

#include "ftlpu/core/instruction_codec.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <deque>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ftlpu::software::runtime {
namespace {

std::string csv_field(const std::string& value)
{
    std::string result = "\"";
    for (const char ch : value) {
        if (ch == '"') result += '"';
        result += ch;
    }
    return result + '"';
}

std::string stream_name(std::size_t packed)
{
    const auto stream = StreamId::from_packed(packed);
    return std::string(stream.direction() == StreamDirection::East ? "E" : "W")
        + std::to_string(stream.index());
}

const char* mem_opcode_name(MemOpcode opcode)
{
    switch (opcode) {
    case MemOpcode::Read: return "Read";
    case MemOpcode::Write: return "Write";
    case MemOpcode::Gather: return "Gather";
    case MemOpcode::Scatter: return "Scatter";
    case MemOpcode::DiagonalRead: return "DiagonalRead";
    case MemOpcode::DiagonalWrite: return "DiagonalWrite";
    }
    return "Unknown";
}

struct EventDescription {
    std::string resource;
    std::string detail;
};

MemInstruction decode_mem_instruction_for_target(
    isa::EncodedMemInstruction word, std::size_t sram_depth_rows)
{
    if (sram_depth_rows == 0 || sram_depth_rows > (1u << 16)
        || (sram_depth_rows & (sram_depth_rows - 1)) != 0)
        throw std::logic_error(
            "runtime trace requires a power-of-two target SRAM depth");
    const auto opcode = static_cast<MemOpcode>(word & 0x7);
    const auto stream = static_cast<std::size_t>((word >> 3) & 0x3f);
    const auto map_stream = static_cast<std::size_t>((word >> 9) & 0x3f);
    const auto address_mask = static_cast<std::uint64_t>(sram_depth_rows - 1);
    const auto address = static_cast<std::size_t>((word >> 15) & address_mask);
    const bool preserve_stream = ((word >> 31) & 0x1) != 0;
    auto used_mask = 0x80007fffull | (address_mask << 15);
    used_mask |= 1ull << 30;
    if ((word & ~used_mask) != 0)
        throw std::logic_error(
            "encoded MEM instruction exceeds target SRAM address width");
    if (preserve_stream && opcode != MemOpcode::Write)
        throw std::logic_error(
            "only encoded MEM Write can preserve its input stream");
    switch (opcode) {
    case MemOpcode::Read: return MemInstruction::Read(address, stream);
    case MemOpcode::Write:
        return preserve_stream
            ? MemInstruction::WriteTap(address, stream)
            : MemInstruction::Write(address, stream);
    case MemOpcode::Gather: return MemInstruction::Gather(stream, map_stream);
    case MemOpcode::Scatter: return MemInstruction::Scatter(stream, map_stream);
    case MemOpcode::DiagonalRead: return MemInstruction::DiagonalRead(address, StreamId::from_packed(stream));
    case MemOpcode::DiagonalWrite: return MemInstruction::DiagonalWrite(address, StreamId::from_packed(stream));
    }
    throw std::logic_error("unknown encoded MEM opcode");
}

EventDescription describe(const QueueProgram& queue, const QueueCommand& command,
    std::int64_t address_delta, std::size_t mxms_per_hemisphere,
    std::size_t sram_depth_rows,
    IcuInductionTarget induction_target = IcuInductionTarget::None)
{
    const auto east = queue.index < InstructionControlUnit::kMemQueuesPerHemisphere;
    switch (queue.kind) {
    case QueueKind::Routing: {
        const auto instruction=decode_routing_instruction({{command.words[0],command.words[1],command.words[2]}});
        return {"RCU.Command",std::string(routing_opcode_name(instruction.opcode))+" descriptor="+std::to_string(instruction.descriptor)+" instance="+std::to_string(instruction.completion)};
    }
    case QueueKind::Mem: {
        if (induction_target != IcuInductionTarget::None
            && induction_target != IcuInductionTarget::MemAddress)
            throw std::logic_error(
                "runtime trace has a non-MEM induction target on a MEM queue");
        const std::size_t localQueue =
            queue.index % InstructionControlUnit::kMemQueuesPerHemisphere;
        const std::size_t slice = localQueue / hw::kMemBanksPerSlice;
        const std::size_t bank = localQueue % hw::kMemBanksPerSlice;
        const auto encoded = static_cast<isa::EncodedMemInstruction>(command.words[0])
            | (static_cast<isa::EncodedMemInstruction>(command.words[1]) << 32);
        auto instruction = decode_mem_instruction_for_target(
            encoded, sram_depth_rows);
        instruction.delay3 = ((encoded >> 30) & 1u) != 0;
        const auto address =
            static_cast<std::int64_t>(instruction.address) + address_delta;
        if (address < 0)
            throw std::logic_error(
                "runtime trace MEM induction underflows the address");
        std::ostringstream detail;
        detail << "slice=" << slice << " bank=" << bank
               << " operation="
               << ((instruction.opcode == MemOpcode::Read || instruction.opcode == MemOpcode::Gather ||
                    instruction.opcode == MemOpcode::DiagonalRead) ? "read" : "write")
               << " addr=" << address << " stream=" << stream_name(instruction.stream);
        if (instruction.delay3) detail << " delay3=1";
        const char* opcodeName = instruction.preserve_stream
            ? "WriteTap"
            : mem_opcode_name(instruction.opcode);
        return {std::string("MEM.") + (east ? "E." : "W.")
                + opcodeName, detail.str()};
    }
    case QueueKind::MxmLoad:
    case QueueKind::MxmCompute:
    case QueueKind::MxmDequant:
        throw std::invalid_argument("expected NMX2 program storage");
    case QueueKind::Vxm: {
        if (induction_target != IcuInductionTarget::None
            || address_delta != 0)
            throw std::logic_error(
                "runtime trace cannot induct a VXM instruction");
        if (is_vxm_topk_command(command)) {
            const auto instruction = decode_vxm_topk_command(command);
            std::ostringstream detail;
            detail << "rows=" << instruction.rows << " columns=" << instruction.columns
                   << " k=" << instruction.k << " mask=" << instruction.has_mask;
            return {"VXM.TOPK", detail.str()};
        }
        throw std::invalid_argument("expected NVX1 program storage");
    }
    case QueueKind::SxmTranspose:
        if (induction_target != IcuInductionTarget::None
            || address_delta != 0)
            throw std::logic_error(
                "runtime trace cannot induct an SXM transpose instruction");
        return {std::string("SXM.") + (queue.index == 0 ? "E.Transpose" : "W.Transpose"),
            "transpose"};
    case QueueKind::SxmPermute:
        if (induction_target != IcuInductionTarget::None
            || address_delta != 0)
            throw std::logic_error(
                "runtime trace cannot induct an SXM permute instruction");
        return {std::string("SXM.") + (queue.index == 0 ? "E.Permute" : "W.Permute"),
            "permute"};
    }
    throw std::logic_error("unknown ICU queue kind in schedule trace");
}

struct EventPattern {
    std::string_view kind{"single"};
    std::size_t inner_count{1};
    std::size_t inner_interval{0};
    std::int64_t inner_stride{0};
    std::size_t outer_count{1};
    std::size_t outer_interval{0};
    std::int64_t outer_stride{0};
    bool skip_first{false};
    IcuInductionTarget induction_target{IcuInductionTarget::None};
    std::int64_t base_delta{0};
};

std::string mxm_resource(const QueueProgram& queue,
    std::size_t mxmsPerHemisphere, std::string_view suffix)
{
    if (mxmsPerHemisphere == 0)
        throw std::logic_error(
            "schedule trace requires at least one MXM per hemisphere");
    const auto side = queue.index < mxmsPerHemisphere ? "E" : "W";
    const auto local = queue.index % mxmsPerHemisphere;
    return "MXM." + std::string(side) + std::to_string(local)
        + "." + std::string(suffix);
}

std::size_t event_duration(
    const QueueProgram& queue, const QueueCommand& command)
{
    return 1; // Native compute runs are recorded separately from ICU issues.
}

IcuInductionTarget resolve_induction_target(const QueueProgram& queue,
    const QueueCommand& command, IcuInductionTarget requested,
    const EventPattern& pattern)
{
    if (requested != IcuInductionTarget::None) return requested;
    if (pattern.base_delta == 0 && pattern.inner_stride == 0
        && pattern.outer_stride == 0)
        return IcuInductionTarget::None;
    if (queue.kind == QueueKind::Mem)
        return IcuInductionTarget::MemAddress;
    return IcuInductionTarget::None;
}

std::string_view induction_name(IcuInductionTarget target)
{
    switch (target) {
    case IcuInductionTarget::None: return "none";
    case IcuInductionTarget::MemAddress: return "mem_address";
    }
    throw std::logic_error("unknown ICU induction target in schedule trace");
}

void write_event(std::ostream& output, std::int64_t start, std::int64_t end,
    const EventDescription& event, const EventPattern& pattern = {})
{
    output << start << ',' << end << ',' << csv_field(event.resource) << ','
           << csv_field(event.detail) << ',' << csv_field(std::string(pattern.kind))
           << ',' << pattern.inner_count << ',' << pattern.inner_interval
           << ',' << pattern.inner_stride << ',' << pattern.outer_count
           << ',' << pattern.outer_interval << ',' << pattern.outer_stride
           << ',' << (pattern.skip_first ? 1 : 0) << ','
           << csv_field(std::string(induction_name(pattern.induction_target)))
           << ',' << pattern.base_delta << '\n';
}

void write_pattern(std::ostream& output, const QueueProgram& queue,
    const QueueCommand& command, std::int64_t start,
    std::size_t mxms_per_hemisphere, std::size_t sram_depth_rows,
    EventPattern pattern)
{
    pattern.induction_target = resolve_induction_target(
        queue, command, pattern.induction_target, pattern);
    const auto event = describe(queue, command, 0, mxms_per_hemisphere,
        sram_depth_rows, pattern.induction_target);
    write_event(output, start,
        start + static_cast<std::int64_t>(event_duration(queue, command)),
        event, pattern);
}

const BinaryBinding& find_paged_weight(
    const BinaryProgram& program, std::uint32_t index)
{
    const auto found = std::ranges::find_if(program.bindings,
        [index](const BinaryBinding& binding) {
            return binding.access == BindingAccess::Input
                && binding.index == index && binding.paged_weight;
        });
    if (found == program.bindings.end())
        throw std::logic_error(
            "weight-page trace references a missing paged binding");
    return *found;
}

void write_weight_prefetches(
    std::ostream& output, const BinaryProgram& program,
    std::span<const WeightPrefetchPlan> physicalPrefetches)
{
    if (program.weight_page_uses.empty()) return;
    const std::uint64_t lanes =
        program.hardware.c2c_streams_per_direction;
    const std::uint64_t bytesPerLane =
        program.hardware.c2c_bytes_per_stream_per_cycle;
    if (lanes == 0 || bytesPerLane == 0)
        throw std::logic_error(
            "paged weight trace requires non-zero C2C bandwidth");

    std::vector<WeightPrefetchPlan> computedPrefetches;
    if (physicalPrefetches.empty())
        computedPrefetches = plan_weight_prefetches(program);
    const std::span<const WeightPrefetchPlan> prefetches =
        physicalPrefetches.empty()
        ? std::span<const WeightPrefetchPlan>(computedPrefetches)
        : physicalPrefetches;
    std::int64_t preExecutionCursor = 0;
    for (const auto& prefetch : prefetches)
        if (prefetch.pre_execution)
            preExecutionCursor -= static_cast<std::int64_t>(
                prefetch.transfer_end_cycle - prefetch.start_cycle);
    for (const auto& prefetch : prefetches) {
        const auto activeLanes = AxiProfile::distributed && !prefetch.fabric_streams.empty()
            ? prefetch.fabric_streams.size() : lanes;
        const auto bandwidth = activeLanes * bytesPerLane;
        std::vector<std::string> bindings;
        for (const std::size_t useIndex : prefetch.use_indices) {
            const auto& use = program.weight_page_uses[useIndex];
            const auto& binding =
                find_paged_weight(program, use.binding_index);
            bindings.push_back(binding.name.empty()
                ? std::to_string(binding.index) : binding.name);
        }
        for (std::size_t side = 0; side < prefetch.bytes.size(); ++side) {
            if (prefetch.bytes[side] == 0) continue;
            std::ostringstream detail;
            detail << "page=" << prefetch.page_index
                   << " residency_page=" << prefetch.residency_page_index
                   << " bank=" << prefetch.bank << " bindings=";
            for (std::size_t index = 0; index < bindings.size(); ++index) {
                if (index != 0) detail << '+';
                detail << bindings[index];
            }
            detail << " bytes=" << prefetch.bytes[side]
                   << " lanes=" << activeLanes
                   << " bandwidth=" << bandwidth
                   << "B/cycle consumer_cycle=" << prefetch.ready_cycle
                   << " phase="
                   << (prefetch.pre_execution ? "pre_execution" : "overlap")
                   << " scheduled=true";
            const auto duration = static_cast<std::int64_t>(
                prefetch.transfer_end_cycle - prefetch.start_cycle);
            const auto start = prefetch.pre_execution
                ? preExecutionCursor
                : static_cast<std::int64_t>(prefetch.start_cycle);
            const auto end = prefetch.pre_execution
                ? preExecutionCursor + duration
                : static_cast<std::int64_t>(
                    prefetch.transfer_end_cycle);
            write_event(output,
                start, end,
                {std::string("C2C.") + (side == 0 ? "E" : "W")
                        + ".Prefetch",
                    detail.str()});
            const auto sideName = side == 0 ? "E" : "W";
            std::ostringstream pathDetail;
            pathDetail << "page=" << prefetch.page_index
                       << " residency_page="
                       << prefetch.residency_page_index
                       << " bank=" << prefetch.bank << " streams=";
            if constexpr (AxiProfile::distributed) {
                for (std::size_t i = 0; i < activeLanes; ++i)
                    pathDetail << (i ? "/W" : "W") << (prefetch.fabric_streams.empty()
                        ? c2cDataStream(i, 0) : prefetch.fabric_streams[i]);
            } else {
                pathDetail << "W" << (hw::kWestStreams - lanes)
                           << "..W" << (hw::kWestStreams - 1);
            }
            pathDetail << " sync=target_mem+stream_tag"
                       << " timing=per_vector_notification";
            write_event(output, start, end,
                {std::string("SR.") + sideName + ".C2C.Shared",
                    pathDetail.str()});
            write_event(output, start, end,
                {std::string("MEM.") + sideName + ".C2CWrite",
                    pathDetail.str()});
        }
        if (prefetch.pre_execution)
            preExecutionCursor += static_cast<std::int64_t>(
                prefetch.transfer_end_cycle - prefetch.start_cycle);
    }
}

} // namespace

void write_schedule_trace_csv(const BinaryProgram& program,
    const std::filesystem::path& path,
    std::span<const WeightPrefetchPlan> physicalPrefetches)
{
    std::ofstream output(path, std::ios::trunc);
    if (!output) throw std::runtime_error("cannot open runtime schedule trace: " + path.string());
    output << "start,end,resource,detail,pattern,inner_count,inner_interval,"
              "inner_stride,outer_count,outer_interval,outer_stride,skip_first,"
              "induction,base_delta\n";
    write_weight_prefetches(output, program, physicalPrefetches);

    for (const auto& queue : program.queues) {
        std::size_t cursor = 0;
        std::size_t previous_cycle = 0;
        const QueueCommand* previous = nullptr;
        std::deque<std::pair<const QueueCommand*, std::size_t>> history;
        for (std::size_t commandIndex = 0;
             commandIndex < queue.commands.size(); ++commandIndex) {
            const auto& command = queue.commands[commandIndex];
            if (is_mem_synchronized_raw_packet_header(command)) {
                if (queue.kind != QueueKind::Mem)
                    throw std::logic_error(
                        "synchronized MEM packet is outside a MEM queue");
                const auto packet = decode_mem_synchronized_icu_packet(
                    queue, commandIndex);
                const auto& header = packet[0].lanes;
                const auto& native = packet[1].lanes;
                const std::size_t reservation =
                    (header[2] & 0x00ffffffU) + 1;
                const std::size_t vectors =
                    ((header[0] >> 2) & 0xffffU) + 1;
                const std::size_t tag =
                    ((header[0] >> 18) | (header[1] << 14)) & 0xffffU;
                const std::size_t localQueue = queue.index
                    % InstructionControlUnit::kMemQueuesPerHemisphere;
                const auto side = queue.index
                        < InstructionControlUnit::kMemQueuesPerHemisphere
                    ? "E" : "W";
                const auto encoded =
                    (static_cast<isa::EncodedMemInstruction>(native[0])
                     | (static_cast<isa::EncodedMemInstruction>(native[1])
                        << 32)) >> 2
                    | (static_cast<isa::EncodedMemInstruction>(native[2])
                       << 62);
                const auto transfer = decode_mem_instruction_for_target(
                    encoded, program.hardware.sram_depth_rows);
                const bool readSync = transfer.opcode == MemOpcode::Read;
                std::ostringstream detail;
                detail << "opcode="
                       << (readSync ? "MEM_READ_SYNC" : "MEM_WRITE_SYNC")
                       << " slice="
                       << localQueue / hw::kMemBanksPerSlice
                       << " bank=" << localQueue % hw::kMemBanksPerSlice
                       << " pc=" << commandIndex
                       << " sync_tag=" << tag
                       << " vectors=" << vectors
                       << " reservation_cycles=" << reservation
                       << " addr=" << transfer.address
                       << " stream=" << stream_name(
                              transfer.stream_id().packed());
                write_event(output, cursor, cursor + reservation,
                    {std::string("MEM.") + side
                         + (readSync ? ".ReadSync" : ".WriteSync"),
                     detail.str()});
                cursor += reservation;
                commandIndex += InstructionControlUnit::MemIcu::
                    synchronized_packet_word_count - 1;
                previous = nullptr;
                history.clear();
                continue;
            }
            if (is_icu_control_raw_word_command(command)) {
                const auto control = decode_icu_control_raw_word(command);
                if (control.opcode == IcuControlOpcode::Nop) {
                    cursor += control.count;
                    previous = nullptr;
                    history.clear();
                    continue;
                }
                if (control.opcode == IcuControlOpcode::Sync) {
                    const auto side = queue.kind == QueueKind::Mem
                        ? (queue.index
                                < InstructionControlUnit::
                                    kMemQueuesPerHemisphere ? "E" : "W")
                        : (queue.index == 0 ? "E" : "W");
                    const auto resource = queue.kind == QueueKind::Mem
                        ? std::string("MEM.") + side + ".Sync"
                        : std::string("C2C.") + side + ".Sync";
                    std::ostringstream detail;
                    detail << "opcode=SYNC queue="
                           << queue_kind_name(queue.kind)
                           << " index=" << queue.index
                           << " pc=" << commandIndex
                           << " actual_wait=runtime_dependent";
                    write_event(output, cursor, cursor + 1,
                        {resource, detail.str()});
                    ++cursor;
                    previous = nullptr;
                    history.clear();
                    continue;
                }
                if (control.opcode == IcuControlOpcode::WaitEvent
                    || control.opcode == IcuControlOpcode::Notify) {
                    const auto side = queue.kind == QueueKind::Mem
                        ? (queue.index
                                < InstructionControlUnit::
                                    kMemQueuesPerHemisphere ? "E" : "W")
                        : (queue.index < program.hardware.mxms_per_hemisphere
                                ? "E" : "W");
                    std::ostringstream detail;
                    detail << "opcode="
                           << (control.opcode == IcuControlOpcode::WaitEvent
                                   ? "WAIT_EVENT" : "NOTIFY")
                           << " queue=" << queue_kind_name(queue.kind)
                           << " index=" << queue.index
                           << " pc=" << commandIndex
                           << " event_tag=" << control.event_tag
                           << (control.opcode == IcuControlOpcode::WaitEvent
                                   ? " actual_wait=runtime_dependent" : "");
                    write_event(output, cursor, cursor + 1,
                        {std::string("ICU.") + side
                             + (control.opcode
                                        == IcuControlOpcode::WaitEvent
                                    ? ".PageReadyWait" : ".Notify"),
                         detail.str()});
                    ++cursor;
                    previous = nullptr;
                    history.clear();
                    continue;
                }
            }
            if (queue.kind == QueueKind::C2cDma
                && command.instruction_kind == InstructionKind::C2cDma) {
                const auto packet = decode_c2c_dma_icu_packet(
                    queue, commandIndex);
                const auto instruction = C2cIcuPacketCodec::decode_dma(packet);
                std::ostringstream detail;
                detail << (instruction.direction
                                   == C2cDmaDirection::Ddr4ToC2c
                               ? "load" : "store")
                       << " lane=" << instruction.lane
                       << " vectors=" << instruction.vector_count
                       << " stride=" << instruction.address_stride_bytes
                       << " sync=" << instruction.sync_tag;
                const auto side = queue.index == 0 ? "E" : "W";
                write_event(output, cursor,
                    cursor + static_cast<std::int64_t>(
                        instruction.vector_count),
                    {std::string("C2C.") + side + ".DMA",
                        detail.str()});
                commandIndex += C2cDmaIcuPacket::kWordCount - 1;
                ++cursor;
                previous = nullptr;
                history.clear();
                continue;
            }
            if ((queue.kind == QueueKind::C2cTx
                    || queue.kind == QueueKind::C2cRx)
                && command.instruction_kind
                    == InstructionKind::C2cEndpoint) {
                const auto packet = decode_c2c_raw_word(
                    command, InstructionKind::C2cEndpoint);
                const auto rx = queue.kind == QueueKind::C2cRx;
                std::size_t lane = 0;
                std::size_t fabricStream = 0;
                std::size_t vectorCount = 0;
                std::uint32_t syncTag = 0;
                if (rx) {
                    const auto instruction =
                        C2cIcuPacketCodec::decode_rx(packet);
                    lane = instruction.lane;
                    fabricStream = instruction.fabric_stream;
                    vectorCount = instruction.vector_count;
                    syncTag = instruction.sync_tag;
                } else {
                    const auto instruction =
                        C2cIcuPacketCodec::decode_tx(packet);
                    lane = instruction.lane;
                    fabricStream = instruction.fabric_stream;
                    vectorCount = instruction.vector_count;
                    syncTag = instruction.sync_tag;
                }
                std::ostringstream detail;
                detail << "lane=" << lane
                       << " sr=" << fabricStream
                       << " vectors=" << vectorCount
                       << " sync=" << syncTag;
                const auto side = queue.index == 0 ? "E" : "W";
                write_event(output, cursor,
                    cursor + static_cast<std::int64_t>(
                        vectorCount),
                    {std::string("C2C.") + side
                            + (rx ? ".RX" : ".TX"),
                        detail.str()});
                ++cursor;
                previous = nullptr;
                history.clear();
                continue;
            }
            if (is_macro_schedule_command(command)) {
                const auto macro = decode_macro_schedule_command(command);
                write_pattern(output, queue, command, macro.start_cycle,
                    program.hardware.mxms_per_hemisphere,
                    program.hardware.sram_depth_rows,
                    {macro.outer_count > 1 ? "repeat2d"
                            : macro.inner_count > 1 ? "repeat" : "single",
                        macro.inner_count, macro.inner_interval,
                        macro.inner_stride, macro.outer_count,
                        macro.outer_interval, macro.outer_stride, false,
                        macro.induction_target, 0});
                cursor = std::max(cursor, macro.start_cycle
                    + (macro.outer_count - 1) * macro.outer_interval
                    + (macro.inner_count - 1) * macro.inner_interval + 1);
                continue;
            }

            const auto opcode = isa::decode_icu_command_opcode(command.command);
            if (opcode == isa::IcuCommandOpcode::Nop) {
                cursor += isa::decode_icu_nop_cycles(command.command);
                continue;
            }
            if (opcode == isa::IcuCommandOpcode::Repeat) {
                if (!previous) throw std::logic_error("runtime trace found Repeat without instruction");
                const auto repeat = isa::decode_icu_repeat(command.command);
                if (repeat.count != 0) {
                    const auto first = previous_cycle + repeat.interval;
                    const auto last = previous_cycle + repeat.count * repeat.interval;
                    write_pattern(output, queue, *previous, first,
                        program.hardware.mxms_per_hemisphere,
                        program.hardware.sram_depth_rows,
                        {"repeat", repeat.count, repeat.interval,
                            repeat.address_stride, 1, 0, 0, false,
                            IcuInductionTarget::None,
                            repeat.address_stride});
                    cursor = last + 1;
                }
                continue;
            }
            if (opcode != isa::IcuCommandOpcode::Instruction)
                throw std::logic_error("runtime trace found unsupported ICU command");
            const auto event = describe(
                queue, command, 0, program.hardware.mxms_per_hemisphere,
                program.hardware.sram_depth_rows);
            write_event(output, cursor,
                cursor + static_cast<std::int64_t>(
                    event_duration(queue, command)),
                event);
            previous = &command;
            previous_cycle = cursor;
            history.emplace_back(&command, cursor);
            if (history.size() > 63) history.pop_front();
            ++cursor;
        }
    }
}

void write_schedule_trace_csv(
    const BinaryProgram& program, const std::filesystem::path& path)
{
    write_schedule_trace_csv(program, path, {});
}

} // namespace ftlpu::software::runtime
