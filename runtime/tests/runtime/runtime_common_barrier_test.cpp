#include "native_program_fixture.hpp"
#include "ftlpu/software/runtime/fast_compatibility.hpp"
#include "ftlpu/software/runtime/c2c_weight_pager.hpp"
#include "ftlpu/software/runtime/cmodel_runtime.hpp"
#include "ftlpu/software/runtime/common_overlap.hpp"
#include "ftlpu/software/runtime/common_transport_validation.hpp"
#include "ftlpu/software/runtime/weight_page_builder.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using namespace ftlpu;
using namespace ftlpu::software::runtime;
void require(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}
template <typename Function>
void rejects(Function&& function, const char* message)
{
    try { function(); } catch (const std::exception&) { return; }
    throw std::runtime_error(message);
}
BinaryBinding binding(std::size_t waves = 1)
{
    // Keep the attention fixture for narrow profiles. The MAX weight
    // packer uses dense stripes, with one word per hemisphere on eight
    // physical slices. Both fixtures exercise the same 16 DMA lanes.
    constexpr auto width = hw::kPhysicalVectorBytes;
    constexpr bool attention = width == 16 || width == 32 || width == 64;
    const auto columns = width * (attention ? 4 : 2) * waves;
    const auto rows = width / (attention ? 4 : 8) * waves;
    BinaryBinding value;
    value.index = 0;
    value.access = BindingAccess::Input;
    value.element_type = BindingElementType::I8;
    value.layout = attention ? BindingLayout::W8A16AttentionWeightStriped
                             : BindingLayout::W8A16MxmWeightStriped;
    value.byte_size = width * columns;
    value.base_row = 0;
    value.instruction_count = rows;
    value.address_stride = 1;
    value.shape = {width, columns};
    value.slices = {20, 21, 22, 23, 24, 25, 26, 27};
    value.role = "weight";
    value.name = "q_proj.weight";
    value.hemisphere_mask = 3;
    value.bank = 1;
    value.paged_weight = true;
    value.page_count = 1;
    value.page_rows = rows;
    value.page_granularity = waves;
    value.page_role_group_count = 1;
    value.page_items_per_slice_group = waves;
    value.page_bank_count = 2;
    value.page_storage_slices = value.slices;
    return value;
}
// Keep the original logical computation trace. On a larger target allow
// the complete target drain after the last Native issue in each epoch.
const std::uint32_t kGuard = common_compute_drain_guard(ExecutableHardwareConfig{});
const std::uint32_t kStop = std::max(128u, 33u + kGuard);
const std::uint32_t kSecondStop = std::max(384u, 320u + kGuard);
const std::uint32_t kFutureStop = std::max(590u, 520u + kGuard);
constexpr std::size_t kBudget = 516;
constexpr std::uint64_t kDdrBase = 0x10000;
constexpr std::size_t macro_queue()
{
    return InstructionControlUnit::mem_queue(Hemisphere::East, 0, 0);
}
PackedWeightImage image(std::size_t waves = 1)
{
    std::vector<std::uint8_t> values(binding(waves).byte_size);
    for (std::size_t index = 0; index < values.size(); ++index)
        values[index] = static_cast<std::uint8_t>(index * 13 + 19);
    return pack_weight_binding_page(binding(waves), 0, values, ExecutableHardwareConfig{});
}
BinaryProgram linked_program(C2cDmaSystem& system, const PackedWeightImage& packed,
                             bool overlap = false, std::size_t proofBudget = 8'000'000,
                             bool singleLane = false)
{
    BinaryProgram program;
    program.common_barrier_protocol = true;
    program.transport_overlap_protocol = overlap;
    program.max_cycle = kBudget;
    program.bindings = {binding(packed.data.size() / binding().byte_size)};
    program.weight_page_uses = {{0, 0, 1, kStop, kBudget, true}};
    program.timelines = {{"c2c.window.binding:0.page:0", 32, kStop}};
    const auto encoded = isa::encode_mem_instruction(MemInstruction::Read(600, StreamId::East(0)));
    QueueCommand read;
    read.command = static_cast<isa::EncodedIcuCommand>(isa::IcuCommandOpcode::Instruction);
    read.instruction_kind = InstructionKind::Mem;
    read.word_count = 2;
    read.words[0] = static_cast<std::uint32_t>(encoded);
    read.words[1] = static_cast<std::uint32_t>(encoded >> 32);
    program.queues.push_back({QueueKind::Mem, macro_queue(),
        {encode_macro_schedule_command(read,
            IcuMacroSchedule {0, 1, 1, 0, 3, 256, 1, IcuInductionTarget::MemAddress})}});
    program.queues.back().requires_raw_macro = true;
    // A Native computation queue must retain its NOP execution state through
    // the same wait and keep the original logical phase.
    const auto nativeRead = [&](std::size_t address) {
        auto command = read;
        const auto bits = isa::encode_mem_instruction(MemInstruction::Read(address, StreamId::East(1)));
        command.words[0] = static_cast<std::uint32_t>(bits);
        command.words[1] = static_cast<std::uint32_t>(bits >> 32);
        return command;
    };
    program.queues.push_back({QueueKind::Mem,
        InstructionControlUnit::mem_queue(Hemisphere::East, 1, 0),
        {encode_icu_control_raw_word(IcuControlInstruction::Nop(32)), nativeRead(700),
         encode_icu_control_raw_word(IcuControlInstruction::Nop(223)), nativeRead(701),
         encode_icu_control_raw_word(IcuControlInstruction::Nop(256)), nativeRead(702)}});
    if constexpr (AxiProfile::distributed) {
        // With the real DDR service rate, the original single read is already
        // drained when the first tile commits. Exercise a separate MEM port
        // across the page's receive interval, with the same work in every run.
        const auto bits = isa::encode_mem_instruction(MemInstruction::Read(608, StreamId::East(3)));
        auto independent = read;
        independent.words[0] = static_cast<std::uint32_t>(bits);
        independent.words[1] = static_cast<std::uint32_t>(bits >> 32);
        program.queues.push_back({QueueKind::Mem,
            InstructionControlUnit::mem_queue(Hemisphere::East, 6, 0),
            {encode_macro_schedule_command(independent,
                IcuMacroSchedule {48, 8, 1, 1, 1, 1, 0, IcuInductionTarget::MemAddress})}});
        program.queues.back().requires_raw_macro = true;
    }
    C2cWeightPage page;
    page.bank = 1;
    if (singleLane) page.fabric_streams = {static_cast<std::uint16_t>(c2cDataStream(6, 0))};
    for (const auto& segment : packed.segments)
        page.segments.push_back({static_cast<Hemisphere>(segment.hemisphere),
            segment.slice, 1, segment.base_row, 0,
            kDdrBase + segment.byte_offset, segment.vector_count});
    C2cWeightPager pager(system);
    pager.begin_schedule(program, proofBudget);
    const std::array<std::size_t, 1> instances {0};
    static_cast<void>(pager.schedule(program, page, 32, 48, kStop,
        0x10000, 0x30000, 32, instances));
    pager.finalize_schedule(program);
    // Execute the actual linked container, including launch mapping and the
    // independent MEM control area, after a full writer/reader round trip.
    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    write_binary_program(program, stream);
    stream.seekg(0);
    return read_binary_program(stream);
}
void initialize_ddr(C2cDmaSystem& system, const PackedWeightImage& packed, std::uint64_t base = kDdrBase)
{
    for (std::size_t offset = 0; offset < packed.data.size(); offset += hw::kPhysicalVectorBytes) {
        C2cVector vector;
        for (std::size_t tile = 0; tile < hw::kTileRows; ++tile)
            for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane)
                vector.payload[tile][lane] = packed.data[offset + tile * hw::kLanesPerTile + lane];
        system.ddr4().initialize_vector(base + offset, vector);
    }
}
void verify_commit(C2cDmaSystem& system, const PackedWeightImage& packed)
{
    for (const auto& segment : packed.segments)
        for (std::size_t row = 0; row < segment.vector_count; ++row)
            for (std::size_t tile = 0; tile < hw::kTileRows; ++tile)
                for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
                    const auto actual = system.chip().read_mem_sram_lane_byte(
                        static_cast<Hemisphere>(segment.hemisphere), segment.slice,
                        1, tile, segment.base_row + row, lane);
                    const auto expected = packed.data[segment.byte_offset
                        + row * hw::kPhysicalVectorBytes + tile * hw::kLanesPerTile + lane];
                    require(actual == expected, "computation resumed before the page committed to visible SRAM");
                }
}
void reject_corrupt_transport(CModelRuntime& runtime, const BinaryProgram& program)
{
    // These fields remain individually legal packet encodings. The loader
    // must reject their broken DMA -> RX -> MEM -> page-instance association.
    for (unsigned mutation = 0; mutation < 10; ++mutation) {
        auto bad = program;
        if (mutation < 4) {
            auto& queue = bad.transport_queues.front();
            const auto packet = decode_mem_synchronized_icu_packet(queue, 0);
            const auto& header = packet[0].lanes;
            const auto& native = packet[1].lanes;
            const auto count = ((header[0] >> 2) & 0xffffU) + 1;
            auto tag = ((header[0] >> 18) | (header[1] << 14)) & 0xffffU;
            const auto delay = (header[1] >> 2) & 0xffffU;
            const auto reservation = (header[2] & 0xffffffU) + 1;
            const auto bits = ((static_cast<isa::EncodedMemInstruction>(native[0])
                | (static_cast<isa::EncodedMemInstruction>(native[1]) << 32)) >> 2)
                | (static_cast<isa::EncodedMemInstruction>(native[2]) << 62);
            auto instruction = isa::decode_mem_instruction(bits);
            auto stride = std::int64_t{1};
            if (mutation == 0) stride = 0;
            if (mutation == 1) ++tag;
            if (mutation == 2) instruction.stream = StreamId::East(0).packed();
            if (mutation == 3) instruction.preserve_stream = true;
            const auto changed = encode_mem_synchronized_icu_packet(
                InstructionControlUnit::MemIcu::encode_synchronized_raw_packet(
                    count, tag, delay, stride, instruction, reservation));
            for (std::size_t word = 0; word < changed.size(); ++word)
                queue.commands[word] = changed[word];
        } else if (mutation < 7) {
            auto queue = std::find_if(bad.queues.begin(), bad.queues.end(),
                [](const auto& value) { return value.kind == QueueKind::C2cDma; });
            require(queue != bad.queues.end(), "test has no real DMA control queue");
            auto dma = C2cIcuPacketCodec::decode_dma(decode_c2c_dma_icu_packet(*queue, 1));
            if (mutation == 4) dma.address_stride_bytes *= 2;
            if (mutation == 5) ++dma.vector_count;
            if (mutation == 6) dma.sync_tag += 100;
            const auto changed = encode_c2c_dma_icu_packet(C2cIcuPacketCodec::encode(dma));
            for (std::size_t word = 0; word < changed.size(); ++word)
                queue->commands[1 + word] = changed[word];
        } else {
            auto queue = std::find_if(bad.queues.begin(), bad.queues.end(),
                [](const auto& value) { return value.kind == QueueKind::C2cRx; });
            require(queue != bad.queues.end(), "test has no real RX control queue");
            if (mutation == 9) {
                queue->commands[0] = encode_icu_control_raw_word(IcuControlInstruction::WaitEvent(0x10001));
            } else {
                auto rx = C2cIcuPacketCodec::decode_rx(decode_c2c_raw_word(queue->commands[1], InstructionKind::C2cEndpoint));
                if (mutation == 7) rx.notify.mem_slice = (rx.notify.mem_slice + 1) % hw::kMemSliceColumns;
                if (mutation == 8) rx.sync_tag += 100;
                queue->commands[1] = encode_c2c_endpoint_icu_packet(C2cIcuPacketCodec::encode(rx));
            }
        }
        rejects([&] { runtime.load(bad); }, "loader accepted a corrupt physical page completion chain");
    }
}
struct Result {
    std::size_t logical{}, physical{};
    std::vector<std::pair<std::size_t, std::size_t>> issues{}, native_issues{};
};
Result run(std::size_t latency, bool cycleZero = false, bool overlap = false,
           bool backpressure = false, bool proofBudgetFallback = false)
{
    Ddr4Config config;
    config.read_latency_cycles = latency;
    config.read_latency_jitter_cycles = 0;
    config.write_latency_jitter_cycles = 0;
    // Exercise the physical AXI FIFO with an oversized page instead of
    // reducing the configured FIFO depth in the integrated model.
    const auto legacyDepth = backpressure && !AxiProfile::distributed ? 2u : hw::config::kDmaFifoDepthVectors;
    auto system = std::make_unique<C2cDmaSystem>(config, legacyDepth);
    const auto depth = system->dma(Hemisphere::East).fifo_depth_vectors();
    // Two RX capacities per D lane, with eight 32-byte rows per wave.
    const auto waves = backpressure && AxiProfile::distributed ? 2 * depth / binding().page_rows : 1;
    const auto packed = image(waves);
    require(packed.data.size() == binding().byte_size * waves,
            "stress page did not include every logical wave");
    auto program = linked_program(*system, packed, overlap,
        proofBudgetFallback ? 0 : 8'000'000);
    if (proofBudgetFallback) {
        require(!program.transport_overlap_protocol,
            "analysis-bound fallback retained an overlap protocol in the linked binary");
        require(std::ranges::any_of(program.timelines, [](const auto& timeline) {
            return timeline.name == "c2c.serial_fallback.proof_work_bound";
        }), "analysis-bound fallback lost its reason through binary serialization");
        for (const auto& use : program.weight_page_uses)
            require(use.transport_launch_cycle == 0,
                "serial fallback retained an early-launch cycle");
        overlap = false;
    }
    if (backpressure)
        for (auto& queue : program.transport_queues)
            queue.commands.insert(queue.commands.begin(),encode_icu_control_raw_word(IcuControlInstruction::Nop(AxiProfile::distributed ? 1024 : 256)));
    if (cycleZero) program.barriers.front().stop_cycle = 0;
    if (overlap && latency == 3) {
        CModelRuntime preflight(*system,[&](auto sinks){system->tick(sinks);});
        const auto makeRead = [](std::size_t stream) {
            QueueCommand command;
            command.command=static_cast<isa::EncodedIcuCommand>(isa::IcuCommandOpcode::Instruction);
            command.instruction_kind=InstructionKind::Mem; command.word_count=2;
            const auto bits=isa::encode_mem_instruction(MemInstruction::Read(600,StreamId::from_packed(stream)));
            command.words[0]=static_cast<std::uint32_t>(bits);command.words[1]=static_cast<std::uint32_t>(bits>>32);
            return encode_macro_schedule_command(command,{64,1,1,0,1,1,0,IcuInductionTarget::MemAddress});
        };
        auto srConflict=program;
        const auto selectedSr = c2cDataStream(5, 31); // highest available data SR
        srConflict.queues.push_back({QueueKind::Mem,InstructionControlUnit::mem_queue(Hemisphere::East,2,0),{makeRead(StreamId::West(selectedSr).packed())}});
        srConflict.queues.back().requires_raw_macro=true;
        rejects([&]{preflight.load(srConflict);},"loader accepted an SR propagation lease conflict");
        auto portConflict=program;
        portConflict.queues.push_back({QueueKind::Mem,InstructionControlUnit::mem_queue(Hemisphere::East,20,1),{makeRead(StreamId::East(2).packed())}});
        portConflict.queues.back().requires_raw_macro=true;
        rejects([&]{preflight.load(portConflict);},"loader accepted a computation/transport MEM port conflict");
        auto unsafe=program;unsafe.barriers[0].stop_cycle=64;
        rejects([&]{preflight.load(unsafe);},"loader accepted a non-drained overlap stop");
    }
    if (latency == 3 && !cycleZero)
        if (const char* output = std::getenv("FTLPU_COMMON_TEST_LINKED_PROGRAM"))
            write_binary_program(program, std::filesystem::path(output));
    Result result;
    CModelRuntime* current = nullptr;
    bool checked_resumption = false;
    std::size_t peakRx = 0;
    std::size_t observedPageWait = 0;
    CModelRuntime runtime(*system, [&](TspSliceSystem::LogSinks sinks) {
        system->tick(sinks);
        auto& icu = system->chip().icu();
        observedPageWait += !icu.compute_enabled() && !icu.program_loading();
        for (std::size_t lane = 0; lane < hw::kC2cStreamsPerDirection; ++lane)
            peakRx = std::max(peakRx, system->dma(Hemisphere::East).receive_queue_size(lane));
        if (icu.compute_enabled() && current->logical_cycles() >= (cycleZero ? 0 : kStop) && !checked_resumption) {
            verify_commit(*system, packed);
            checked_resumption = true;
        }
        auto& queue = icu.mem_iq(macro_queue());
        if (icu.compute_enabled() && queue.last_trace().action == IcuQueueAction::MacroIssue) {
            require(queue.last_dispatched().has_value(), "Macro trace lost its dispatched instruction");
            result.issues.emplace_back(current->logical_cycles(), queue.last_dispatched()->address);
        }
        auto& native = icu.mem_iq(InstructionControlUnit::mem_queue(Hemisphere::East, 1, 0));
        if (icu.compute_enabled() && native.last_trace().action == IcuQueueAction::FunctionalIssue) {
            require(native.last_dispatched().has_value(), "Native trace lost its dispatched instruction");
            result.native_issues.emplace_back(current->logical_cycles(), native.last_dispatched()->address);
        }
    });
    current = &runtime;
    runtime.enable_online_stats();
    // Loading advances the generation. An unfinished task cannot be replaced,
    // and a stale completion must not release the current task's event.
    const auto old_generation = runtime.execution_generation();
    if (cycleZero && AxiProfile::distributed) {
        runtime.load_timed(program);
        runtime.upload_input(0, packed.data);
    } else {
        runtime.load(program);
    }
    require(runtime.execution_generation() != old_generation, "reload reused execution generation");
    rejects([&] { runtime.load(program); }, "loader replaced an unfinished task");
    runtime.notify_common_page_commit(old_generation, 0);
    initialize_ddr(*system, packed);
    runtime.run_cycles(kBudget);
    if (backpressure) {
#if FTLPU_DETAILED_DMA
        // AR reserves the whole burst. Returned and still-reordering vectors
        // share the FIFO with the readable head, so inspect all credits.
        const auto& counters = system->dma(Hemisphere::East).counters();
        if (!peakRx || peakRx > depth || counters.peak_rx != depth || !counters.rx_wait)
            throw std::runtime_error("missing RX backpressure: readable=" + std::to_string(peakRx)
                + " reserved=" + std::to_string(counters.peak_rx)
                + " waits=" + std::to_string(counters.rx_wait));
#else
        require(peakRx == depth, "delayed MEM admission did not fill the legacy RX FIFO");
#endif
    }
    require(checked_resumption, "test never resumed computation after its common stop");
    // This transport fixture uses no arithmetic. Every page hold is idle,
    // while instruction loading must remain in the invocation denominator.
    const auto& counts = runtime.compute_counters();
    require(counts.page_wait == observedPageWait && counts.idle_page_wait == observedPageWait
            && !counts.mxm_slots && !counts.vxm_slots, "online page-wait classification differs");
    require(runtime.logical_cycles() == kBudget, "physical waiting consumed the requested logical budget");
    if (!overlap || latency >= 128) require(runtime.physical_cycles() > runtime.logical_cycles(), "stale completion released the new task or real transport never waited");
    require(system->chip().icu().mem_iq(macro_queue()).done(), "Macro context did not finish across the stop");
    if (overlap && latency == 3 && !backpressure)
        require(runtime.paging_overlap_statistics().compute_commit > 0,
            "RUN idle or DDR-only prefetch was counted as complete-path overlap");
    result.logical = runtime.logical_cycles();
    result.physical = runtime.physical_cycles();
    verify_commit(*system, packed);
    auto missing = program;
    missing.barriers.clear();
    missing.barrier_events.clear();
    rejects([&] { runtime.load(missing); }, "loader accepted a paging candidate without a final common table");
    auto no_transport = program;
    no_transport.transport_queues.clear();
    rejects([&] { runtime.load(no_transport); }, "loader accepted barrier events without their actual MEM commits");
    if (latency == 3 && !cycleZero && !overlap) {
        // Each preflight checks a candidate on an idle device. A successfully
        // loaded candidate must not mask later validation with the busy guard.
        const auto preflightLoad = [&](const BinaryProgram& candidate) {
            auto candidateSystem = std::make_unique<C2cDmaSystem>(config);
            CModelRuntime candidateRuntime(*candidateSystem);
            candidateRuntime.load(candidate);
        };
        auto validationSystem = std::make_unique<C2cDmaSystem>(config);
        CModelRuntime validationRuntime(*validationSystem);
        reject_corrupt_transport(validationRuntime, program);
        // Swap complete DMA descriptors after WAIT. Tags, counts, addresses
        // and RX/MEM packets stay intact. Only one lane imposes FIFO order.
        const auto swapLoads = [](BinaryProgram& candidate, bool sameLane) {
            auto dma = std::ranges::find_if(candidate.queues,
                [](const auto& q) { return q.kind == QueueKind::C2cDma && q.index == 0; });
            require(dma != candidate.queues.end(), "missing DMA order fixture");
            constexpr auto words = C2cDmaIcuPacket::kWordCount;
            const auto a = C2cIcuPacketCodec::decode_dma(decode_c2c_dma_icu_packet(*dma, 1));
            const auto b = C2cIcuPacketCodec::decode_dma(decode_c2c_dma_icu_packet(*dma, 1 + words));
            require((a.lane == b.lane) == sameLane && a.sync_tag != b.sync_tag,
                "unexpected lanes or tags in DMA order fixture");
            auto first = dma->commands.begin() + 1;
            std::swap_ranges(first, first + words, first + words);
        };
        auto independent = program;
        swapLoads(independent, false);
        preflightLoad(independent);
        auto ordered = linked_program(*validationSystem, packed, false, 8'000'000, true);
        preflightLoad(ordered);
        swapLoads(ordered, true);
        try {
            preflightLoad(ordered);
            throw std::runtime_error("loader accepted reordered DMA packets on the same lane");
        } catch (const std::invalid_argument& error) {
            require(std::string_view(error.what()).find("DMA/RX packet order") != std::string_view::npos,
                "reordered DMA packets rejected for an unrelated reason");
        }
        // All transient resources can drain while a stable SRAM operand is
        // still live. A page may not overwrite it merely because C is idle.
        auto alias = program;
        const auto& segment = packed.segments.front();
        const auto aliasQueue = InstructionControlUnit::mem_queue(
            static_cast<Hemisphere>(segment.hemisphere), segment.slice, 1);
        const auto bits = isa::encode_mem_instruction(MemInstruction::Read(segment.base_row, StreamId::East(2)));
        QueueCommand read;
        read.command = static_cast<isa::EncodedIcuCommand>(isa::IcuCommandOpcode::Instruction);
        read.instruction_kind = InstructionKind::Mem;
        read.word_count = 2;
        read.words[0] = static_cast<std::uint32_t>(bits);
        read.words[1] = static_cast<std::uint32_t>(bits >> 32);
        alias.queues.push_back({QueueKind::Mem, aliasQueue,
            {encode_macro_schedule_command(read, IcuMacroSchedule{256, 1, 1, 0, 1, 1, 0, IcuInductionTarget::MemAddress})}});
        alias.queues.back().requires_raw_macro = true;
        rejects([&] { preflightLoad(alias); }, "page write overwrote a stable operand needed after resume");
        alias.address_relocations.push_back({0, BindingAccess::Internal, QueueKind::Mem,
            static_cast<std::uint16_t>(aliasQueue), 0});
        rejects([&] { preflightLoad(alias); }, "internal SRAM read was mistaken for the incoming weight page");
        alias.address_relocations.back().binding_access = BindingAccess::Input;
        preflightLoad(alias); // The incoming page's own linked read is legal.
        {
            auto multiple = alias;
            const auto relocation = multiple.address_relocations.back();
            multiple.address_relocations.push_back(relocation);
            const std::array<std::uint32_t,1> owners{0};
            auto check = [&](std::uint32_t stop) {
                CommonPageStorageValidator proof(multiple);
                proof.validate(stop, aliasQueue, segment.base_row, 1, owners, 257);
            };
            check(256);
            // Only an input for this exact PC and read port participates.
            auto other = relocation;
            other.binding_index = 1;
            other.command_index = std::numeric_limits<std::uint32_t>::max();
            multiple.address_relocations.push_back(other);
            check(256);
            auto& extra = multiple.address_relocations.back();
            extra.command_index = 0;
            extra.write_port = true;
            check(256);
            extra.write_port = false;
            extra.transport_queue = true;
            check(256);
            extra.transport_queue = false;
            check(257);
            try {
                check(256);
                throw std::logic_error("accepted ambiguous input at an overlapping PC");
            } catch (const std::invalid_argument& error) {
                require(std::string_view(error.what()).find("ambiguous input relocation") != std::string_view::npos,
                    "common page proof rejected duplicate inputs for the wrong reason");
            }
        }
        // A mixed queue can take the Native compatibility loader. Its first
        // Macro runs at L256, so a following Native read really runs after the
        // page-in; the proof must not mistake it for cursor zero and skip it.
        for (const auto& native : {read,
                encode_icu_control_raw_word(IcuControlInstruction::Nop(1))}) {
            auto mixed = alias;
            mixed.queues.back().requires_raw_macro = false;
            mixed.queues.back().commands.push_back(native);
            rejects([&] { preflightLoad(mixed); },
                "loader accepted mixed Macro/Native MEM timing in its common storage proof");
        }
        auto earlyWrite = alias;
        auto write = read;
        const auto writeBits = isa::encode_mem_instruction(MemInstruction::Write(segment.base_row, StreamId::West(2)));
        write.words[0] = static_cast<std::uint32_t>(writeBits);
        write.words[1] = static_cast<std::uint32_t>(writeBits >> 32);
        earlyWrite.queues.back().commands.push_back(encode_macro_schedule_command(write,
            {300, 1, 1, 0, 1, 1, 0, IcuInductionTarget::MemAddress}));
        rejects([&] { preflightLoad(earlyWrite); }, "computation overwrote a weight page before its declared release");
        auto replaced = program;
        replaced.max_cycle = 700;
        replaced.queues.push_back({QueueKind::Mem, aliasQueue, {
            encode_macro_schedule_command(write, {530, 1, 1, 0, 1, 1, 0, IcuInductionTarget::MemAddress}),
            encode_macro_schedule_command(read, {600, 1, 1, 0, 1, 1, 0, IcuInductionTarget::MemAddress})}});
        replaced.queues.back().requires_raw_macro = true;
        preflightLoad(replaced); // Released storage was completely replaced before its new reader.
        auto holes = replaced;
        const auto holeRead = isa::encode_mem_instruction(MemInstruction::Read(segment.base_row + 1, StreamId::East(2)));
        auto readHole = read;
        readHole.words[0] = static_cast<std::uint32_t>(holeRead);
        readHole.words[1] = static_cast<std::uint32_t>(holeRead >> 32);
        holes.queues.back().commands = {
            encode_macro_schedule_command(write, {530, 2, 1, 2, 1, 1, 0, IcuInductionTarget::MemAddress}),
            encode_macro_schedule_command(readHole, {600, 1, 1, 0, 1, 1, 0, IcuInductionTarget::MemAddress})};
        rejects([&] { preflightLoad(holes); }, "a hole in the future write domain was mistaken for complete SRAM replacement");
        auto unionWrites = holes;
        auto oddWrite = write;
        const auto oddBits = isa::encode_mem_instruction(MemInstruction::Write(segment.base_row+1, StreamId::West(2)));
        oddWrite.words[0]=static_cast<std::uint32_t>(oddBits);
        oddWrite.words[1]=static_cast<std::uint32_t>(oddBits>>32);
        unionWrites.queues.back().commands = {
            encode_macro_schedule_command(write,{530,2,1,2,1,1,0,IcuInductionTarget::MemAddress}),
            encode_macro_schedule_command(oddWrite,{540,2,1,2,1,1,0,IcuInductionTarget::MemAddress}),
            encode_macro_schedule_command(read,{600,4,1,1,1,1,0,IcuInductionTarget::MemAddress})};
        preflightLoad(unionWrites);
        unionWrites.queues.back().commands.erase(unionWrites.queues.back().commands.begin()+1);
        rejects([&]{preflightLoad(unionWrites);},"incomplete sparse write union released the whole read range");
        auto overlap = program;
        auto secondBinding = overlap.bindings.front();
        secondBinding.index = 1;
        overlap.bindings.push_back(secondBinding);
        auto secondUse = overlap.weight_page_uses.front();
        secondUse.binding_index = 1;
        secondUse.ready_cycle = 256;
        ++secondUse.transport_launch_event_id;
        overlap.weight_page_uses.push_back(secondUse);
        overlap.barriers.push_back({kStop + 1, 0x30001});
        overlap.barrier_events.push_back({0x30001, {1}});
        bool rejectedReuse = false;
        try { preflightLoad(overlap); }
        catch (const std::invalid_argument& error) {
            rejectedReuse = std::string(error.what()).find("SRAM reuse") != std::string::npos;
        }
        require(rejectedReuse, "final table accepted a second overlapping page before the first page's release");
        // The same rows may instead receive a later, fully linked weight
        // instance after release. Its own barrier proves a visible MEM commit.
        auto futurePage = program;
        futurePage.max_cycle = 700;
        futurePage.bindings.push_back(secondBinding);
        secondUse.ready_cycle = kFutureStop + 10;
        secondUse.release_cycle = 700;
        futurePage.weight_page_uses.push_back(secondUse);
        futurePage.timelines.push_back({"c2c.window.binding:1.page:0", 520, kFutureStop});
        futurePage.queues.push_back({QueueKind::Mem, aliasQueue, {
            encode_macro_schedule_command(read, {kFutureStop+10, 1, 1, 0, 1, 1, 0, IcuInductionTarget::MemAddress})}});
        futurePage.queues.back().requires_raw_macro = true;
        futurePage.address_relocations.push_back({1, BindingAccess::Input, QueueKind::Mem,
            static_cast<std::uint16_t>(aliasQueue), 0});
        C2cWeightPage physicalPage;
        physicalPage.bank = 1;
        for (const auto& item : packed.segments)
            physicalPage.segments.push_back({static_cast<Hemisphere>(item.hemisphere), item.slice, 1,
                item.base_row, 0, kDdrBase + item.byte_offset, item.vector_count});
        C2cWeightPager futurePager(*system);
        futurePager.begin_schedule(futurePage);
        const std::array<std::size_t, 1> firstUse {0}, nextUse {1};
        static_cast<void>(futurePager.schedule(futurePage, physicalPage, 32, 48, kStop,
            0x10000, 0x30000, 32, firstUse));
        static_cast<void>(futurePager.schedule(futurePage, physicalPage, 520, 540, kFutureStop+10,
            0x10001, 0x30001, 516, nextUse));
        futurePager.finalize_schedule(futurePage);
        preflightLoad(futurePage);
        {
            // The two PCs read the same two rows with different ownership
            // windows. Neither the previous interval nor its coverage is a
            // proof for the next PC, even when the executable is reused.
            BinaryProgram proofImage;
            proofImage.hardware = program.hardware;
            proofImage.queues.push_back({QueueKind::Mem, aliasQueue, {}});
            proofImage.queues.back().requires_raw_macro = true;
            auto& commands = proofImage.queues.back().commands;
            commands = {
                encode_macro_schedule_command(read, {300, 2, 1, 1, 1, 1, 0, IcuInductionTarget::MemAddress}),
                encode_macro_schedule_command(read, {400, 2, 1, 1, 1, 1, 0, IcuInductionTarget::MemAddress})};
            for (unsigned pc = 0; pc < 2; ++pc)
                proofImage.address_relocations.push_back({1 + pc, BindingAccess::Input,
                    QueueKind::Mem, static_cast<std::uint16_t>(aliasQueue), pc});
            const std::array<std::uint32_t, 1> owners{0};
            CommonPageStorageValidator proof(proofImage);
            std::array<CommonPageLoadRange, 4> loads{};
            for (std::size_t i = 0; i < loads.size(); ++i) {
                auto& load = loads[i];
                load.queue = aliasQueue;
                load.binding_index = 1 + i / 2;
                load.row_begin = segment.base_row + 1 - i % 2;
                load.row_count = 1;
                load.launch = 260 + 100 * (i / 2);
                load.stop = load.launch + 20;
                load.ready = load.launch + 40;
                load.release = load.ready + 2;
            }
            auto verify = [&] {
                proof.validate(128, aliasQueue, segment.base_row, 2, owners, 260, loads);
            };
            verify();
            ++loads.back().queue;
            rejects(verify, "a different MEM queue covered a missing row");
            --loads.back().queue;
            ++loads.back().ready;
            rejects(verify, "a late page reused a previous PC's coverage");
            --loads.back().ready;
            --loads.back().release;
            rejects(verify, "a page released on the final issue was treated as live");
            ++loads.back().release;
            --loads.front().launch;
            rejects(verify, "a replacement before release was accepted");
            ++loads.front().launch;
            verify();
        }
        auto unrelated = futurePage;
        unrelated.address_relocations.back().binding_index = 2;
        rejects([&] { preflightLoad(unrelated); }, "a future page for another binding released an unrelated stable operand");
    }
    return result;
}

// Execute just the two-page prefix. The following native images identify
// a real HOLD program, but no arithmetic is needed to observe either cut.
bool staged_dma_before_mem_commit()
{
#if defined(FTLPU_EXPERIMENTAL_PAGE_HOLD) && defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS)
    if constexpr (hw::kPhysicalVectorBytes != 320) return false;
    constexpr std::uint32_t cut = 32, lease = 96, nextCut = 128;
    constexpr std::uint32_t firstTag = 0x10000, nextTag = firstTag + 1;
    constexpr auto nextBase = kDdrBase + 0x100000;
    Ddr4Config config;
    config.read_latency_cycles = 53;
    config.read_latency_jitter_cycles = 0;
    auto system = std::make_unique<C2cDmaSystem>(config);
    BinaryProgram program;
    program.common_barrier_protocol = program.transport_overlap_protocol = true;
    program.max_cycle = kBudget;
    program.bindings = {binding(), binding()};
    program.bindings[1].index = 1;
    // Both owners use exactly the same SRAM. A response for the second
    // owner can wait in the DMA FIFO but cannot consume the first lease.
    program.weight_page_uses = {{0, 0, 1, cut, lease, true}, {1, 0, 1, nextCut, kBudget, true}};
    program.timelines = {{"c2c.window.binding:0.page:0", cut - 1, cut},
                         {"c2c.window.binding:1.page:0", nextCut - 1, nextCut}};
    program.native_compute_images.push_back(ftlpu::test::parameter_image(0, 256));
    VxmCommand command;
    command.resident.output_each = true;
    command.resident.count = 1;
    command.resident.interval = 8;
    command.columns.emplace().columns[2] = {true, rtl::VxmOperation::Negate,
        {VxmColumnSource::Stream, 15, rtl::Format::Bf16}, {}, rtl::Format::Fp32, true, 17, 0};
    VxmProgram vxm;
    vxm.runs.push_back({320, command, false});
    program.native_compute_images.push_back({NativeComputeImage::Kind::Vxm, 0,
                                            encode_vxm_program_image(vxm, 1)});
    const auto first = image();
    const std::vector<std::uint8_t> values(first.data.size(), 0x5a);
    const auto second = pack_weight_binding_page(program.bindings[1], 0, values, program.hardware);
    C2cWeightPager pager(*system);
    pager.begin_schedule(program);
    const auto link = [&](const PackedWeightImage& packed, std::uint64_t base,
                          std::size_t index, unsigned start, unsigned stop) {
        C2cWeightPage page;
        page.bank = 1;
        for (const auto& s : packed.segments)
            page.segments.push_back({static_cast<Hemisphere>(s.hemisphere), s.slice,
                1, s.base_row, 0, base + s.byte_offset, s.vector_count});
        const std::array<std::size_t, 1> use{index};
        return pager.schedule(program, page, start, start + 16, stop,
                              firstTag + index, 0x30000 + index, start, use);
    };
    const auto firstFence = link(first, kDdrBase, 0, 4, cut);
    const auto nextFence = link(second, nextBase, 1, lease, nextCut);
    pager.finalize_schedule(program);
    require(frozen_page_program(program) && program.barriers.size() == 2 &&
            program.weight_page_uses[1].transport_launch_cycle == lease,
            "dual-side HOLD lost its independent RX lease");
    auto tooSoon = program;
    --tooSoon.weight_page_uses[1].transport_launch_cycle;
    rejects([&] { CModelRuntime(*system).load(tooSoon); },
            "DMA staging authorized RX before the previous SRAM release");

    CModelRuntime* current = nullptr;
    bool bothReady = false, verifiedFirst = false;
    unsigned earlyReads = 0, released = 0;
    CModelRuntime runtime(*system, [&](auto sinks) {
        system->tick(sinks);
        auto& icu = system->chip().icu();
        const auto logical = current->logical_cycles();
        const bool committed = current->common_transport_committed(firstTag);
        const bool staged = current->common_transport_launched(nextTag);
        // The runtime samples both queues immediately after this callback.
        // Save that edge, since the notification itself clears blocked_on_event.
        if (!staged) {
            const auto ready = [&](Hemisphere h) {
                return icu.c2c_dma_iq(h).blocked_on_event(nextTag) && system->dma(h).idle();
            };
            bothReady = ready(Hemisphere::East) && ready(Hemisphere::West);
        } else {
            require(bothReady, "staged a read without two retired DMA queues at the next WAIT");
        }
        for (auto h : {Hemisphere::East, Hemisphere::West}) {
            const auto side = static_cast<std::size_t>(h);
            const auto& rx = icu.c2c_rx_iq(h);
            const auto addr = system->dma(h).last_read_request();
            if (addr && *addr >= nextBase && *addr < nextBase + second.data.size()) {
                require(staged, "second DDR request preceded its launch");
                if (!committed && logical <= cut) earlyReads |= 1u << side;
            }
            if (staged && (!committed || logical < lease))
                require(rx.blocked_on_event(nextTag) && rx.issued_count() == firstFence.dma_issues_end[side],
                        "RX consumed a staged page before commit or lease");
            if (rx.issued_count() > firstFence.dma_issues_end[side]) {
                require(committed && logical >= lease, "RX bypassed its common-page dependency");
                if (rx.issued_count() == nextFence.dma_issues_end[side]) released |= 1u << side;
            }
        }
        if (committed && !verifiedFirst) {
            require(logical < lease, "test did not separate first commit from second lease");
            verify_commit(*system, first);
            verifiedFirst = true;
        }
    });
    current = &runtime;
    runtime.load(program);
    initialize_ddr(*system, first);
    initialize_ddr(*system, second, nextBase);
    runtime.run_cycles(nextCut + 1);
    require(earlyReads == 3 && verifiedFirst && released == 3 && runtime.common_transport_committed(nextTag),
            "missing dual-side DDR requests before commit or RX after the lease");
    verify_commit(*system, second);
    return true;
#else
    return false;
#endif
}

void repeated_load_and_all_of()
{
    Ddr4Config config;config.read_latency_cycles=53;config.read_latency_jitter_cycles=0;
    auto system=std::make_unique<C2cDmaSystem>(config);
    const auto first=image();
    auto program=linked_program(*system,first,true);
    program.weight_page_uses[0].release_cycle=300;
    auto secondBinding=binding();secondBinding.index=1;
    auto thirdBinding=binding();thirdBinding.index=2;thirdBinding.base_row=128;
    program.bindings.push_back(secondBinding);program.bindings.push_back(thirdBinding);
    std::vector<std::uint8_t> values(first.data.size(),0x5a),other(first.data.size(),0xa7);
    const auto second=pack_weight_binding_page(secondBinding,0,values,program.hardware);
    const auto third=pack_weight_binding_page(thirdBinding,0,other,program.hardware);
    program.weight_page_uses.push_back({1,0,1,kSecondStop,kBudget,true});
    program.weight_page_uses.push_back({2,0,1,kSecondStop,kBudget,true});
    program.timelines.push_back({"c2c.window.binding:1.page:0",320,kSecondStop});
    program.timelines.push_back({"c2c.window.binding:2.page:0",320,kSecondStop});
    C2cWeightPager pager(*system);pager.begin_schedule(program);
    const auto link=[&](const auto& packed,std::uint64_t base,std::size_t instance,std::size_t stop,std::size_t earliest) {
        C2cWeightPage page;page.bank=1;
        for(const auto& s:packed.segments)page.segments.push_back({static_cast<Hemisphere>(s.hemisphere),s.slice,1,s.base_row,0,base+s.byte_offset,s.vector_count});
        const std::array<std::size_t,1> use{instance};
        (void)pager.schedule(program,page,earliest,earliest+16,stop,0x10000+instance,
            instance?0x30001:0x30000,earliest,use);
    };
    link(first,kDdrBase,0,kStop,32);
    link(second,kDdrBase+0x100000,1,kSecondStop,300);
    link(third,kDdrBase+0x200000,2,kSecondStop,300);
    pager.finalize_schedule(program);
    require(program.barriers.size()==2 && program.barrier_events[1].page_use_indices.size()==2,
        "same-C dependencies were not aggregated");
    CModelRuntime* current=nullptr;bool sawFirst=false,sawSecond=false,duplicated=false;
    CModelRuntime runtime(*system,[&](auto sinks){
        system->tick(sinks);
        if (!current->common_transport_committed(0x10001))
            require(!current->common_transport_launched(0x10002),
                    "a same-stop all-of page bypassed the preceding commit");
        if(current->common_transport_committed(0x10001) && !duplicated){
            current->notify_common_page_commit(current->execution_generation(),1);
            duplicated=true;
        }
        if(system->chip().icu().compute_enabled()){
            if(current->logical_cycles()>=kStop && !sawFirst){verify_commit(*system,first);sawFirst=true;}
            if(current->logical_cycles()>=kSecondStop && !sawSecond){
                verify_commit(*system,second);verify_commit(*system,third);sawSecond=true;
            }
        }
    });current=&runtime;
    runtime.load(program);
    initialize_ddr(*system,first);initialize_ddr(*system,second,kDdrBase+0x100000);
    initialize_ddr(*system,third,kDdrBase+0x200000);
    runtime.run_cycles(kBudget);
    require(sawFirst && sawSecond && duplicated,"repeated page/all-of run did not observe all completions");
    require(runtime.logical_cycles()==kBudget,"repeated load consumed logical waiting budget");
}

void mem_macro_calendar_matches_pointwise()
{
    BinaryProgram image;
    image.max_cycle = 512;
    const auto mem = [](const MemInstruction& op) {
        const auto bits = isa::encode_mem_instruction(op);
        return QueueCommand{
            static_cast<isa::EncodedIcuCommand>(isa::IcuCommandOpcode::Instruction),
            InstructionKind::Mem, 2,
            {static_cast<std::uint32_t>(bits), static_cast<std::uint32_t>(bits >> 32), 0, 0}};
    };
    constexpr std::uint16_t map = c2cDataStream(0, 8);
    constexpr std::uint16_t data = c2cDataStream(7, 31);
    constexpr std::uint16_t idle = c2cDataStream(6, 2);
    const auto read = mem(MemInstruction::Read(64, StreamId::West(data)));
    const auto write = mem(MemInstruction::Write(48, StreamId::East(idle)));
    const IcuMacroSchedule rows {12, 8, 1, -1, 3, 80, 3, IcuInductionTarget::MemAddress};
    const IcuMacroSchedule sparse {216, 4, 3, 1, 1, 1, 0, IcuInductionTarget::MemAddress};
    const IcuMacroSchedule regular {232, 2, 39, 1, 3, 78, 2, IcuInductionTarget::MemAddress};
    image.queues.push_back({QueueKind::Mem, macro_queue(), {
        encode_macro_schedule_command(write, regular), encode_macro_schedule_command(write, sparse),
        encode_macro_schedule_command(read, rows)}});

    // Build the independent pointwise calendar from the ordinary inspector,
    // using Native instructions/NOPs so it cannot take the interval path.
    const auto expanded = inspect_logical_issues(image);
    require(expanded.functional_issues == 34, "unexpected pointwise MEM count");
    auto native = image;
    auto& commands = native.queues.front().commands;
    commands.clear();
    std::size_t next = 0;
    for (const auto& issue : expanded.queues.front().issues) {
        if (next < issue.cycle)
            commands.push_back(encode_icu_control_raw_word(IcuControlInstruction::Nop(issue.cycle - next)));
        commands.push_back(issue.instruction);
        next = issue.cycle + 1;
    }
    const CommonOverlapCalendar pointwise(native), compact(image, 8);
    const std::array<std::size_t, 1> queues {macro_queue()};
    const auto selection = [&](const CommonOverlapCalendar& calendar, std::uint32_t stop,
                               std::span<const std::size_t> ports) -> std::optional<CommonOverlapCalendar::Selection> {
        try { return calendar.select(stop, 0, ports); }
        catch (const std::invalid_argument&) { return {}; }
    };
    const auto accepts = [&](const CommonOverlapCalendar& calendar, std::uint32_t launch,
                             std::uint32_t stop, std::uint16_t stream) {
        try { calendar.validate(launch, stop, queues, {&stream, 1}); return true; }
        catch (const std::invalid_argument&) { return false; }
    };
    for (std::uint32_t stop = 0; stop <= image.max_cycle; ++stop) {
        for (const auto ports : {std::span<const std::size_t>{}, std::span<const std::size_t>{queues}}) {
            const auto a = selection(pointwise, stop, ports), b = selection(compact, stop, ports);
            require(a.has_value() == b.has_value()
                    && (!a || (a->launch == b->launch && a->streams == b->streams)),
                "MEM row compression altered a safe launch or SR selection");
        }
        for (const std::uint16_t stream : {idle, data})
            for (const auto launch : {0U, stop / 2, stop})
                require(accepts(pointwise, launch, stop, stream) == accepts(compact, launch, stop, stream),
                    "MEM row compression altered lease validation");
    }

    // A Gather reads its map SR even when the destination stream or a DMA
    // page uses a different MEM queue. Exercise both calendar inspectors.
    const auto gather = mem(MemInstruction::Gather(StreamId::West(data),StreamId::East(map)));
    for (bool macro : {false,true}) {
        auto indirect = image;
        auto& program = indirect.queues.front().commands;
        if (macro)
            program = {encode_macro_schedule_command(gather,
                IcuMacroSchedule{12,2,1,0,1,1,0,IcuInductionTarget::None})};
        else
            program = {encode_icu_control_raw_word(IcuControlInstruction::Nop(12)),gather,gather};
        CommonOverlapCalendar calendar(indirect);
        calendar.validate(0,512,{}, {&idle,1});
        rejects([&]{calendar.validate(0,512,{}, {&map,1});},"Gather map SR accepted a competing lease");
        rejects([&]{calendar.validate(0,512,{}, {&data,1});},"Gather result SR accepted a competing lease");
        rejects([&]{calendar.validate(0,512,queues, {&idle,1});},"Gather MEM port accepted a competing lease");
    }
    bool bounded = false;
    try { CommonOverlapCalendar over_budget(image, 7); }
    catch (const LogicalIssueAnalysisLimit&) { bounded = true; }
    require(bounded, "MEM row proof ignored its work budget");
    auto collision = image;
    collision.queues[0].commands.push_back(encode_macro_schedule_command(write,
        IcuMacroSchedule {14, 1, 1, 0, 1, 1, 0, IcuInductionTarget::None}));
    rejects([&] { CommonOverlapCalendar invalid(collision); }, "overlapping MEM rows were accepted");
    auto interleaved = image;
    auto shifted = regular;
    ++shifted.start_cycle;
    interleaved.queues[0].commands.push_back(encode_macro_schedule_command(write, shifted));
    const CommonOverlapCalendar legal_interleave(interleaved);
    interleaved.queues[0].commands.push_back(encode_macro_schedule_command(write, regular));
    rejects([&]{ CommonOverlapCalendar invalid(interleaved); }, "duplicate sparse issue accepted");
    auto out_of_range = image;
    auto underflow = rows;
    underflow.inner_stride = -12;
    out_of_range.queues[0].commands = {encode_macro_schedule_command(read, underflow)};
    rejects([&] { CommonOverlapCalendar invalid(out_of_range); }, "MEM address underflow was accepted");
    image.max_cycle = 200;
    rejects([&] { CommonOverlapCalendar invalid(image); }, "MEM row beyond the horizon was accepted");
}

void reject_distributed_compute()
{
    for (auto kind : {QueueKind::MxmLoad, QueueKind::MxmCompute, QueueKind::MxmDequant, QueueKind::Vxm}) {
        BinaryProgram program;
        program.queues.push_back({kind, 0, {{0, InstructionKind::Mxm, 1, {}}}});
        rejects([&] { (void)prepare_program_images(program, 0); },
                "distributed compute queue passed the loader");
    }
}
}
int main(int argc,char** argv)
try {
    const bool calendarsOnly=argc==2 && std::string_view(argv[1])=="--calendars-only";
    if (argc == 2 && std::string_view(argv[1]) == "--staged-dma-only") {
        require(staged_dma_before_mem_commit(), "staged DMA requires MAX with PAGE_HOLD and VXM_COLUMNS");
        std::cout << "dual-side early DMA and ordered RX lease passed\n";
        return 0;
    }
    if(argc!=1 && !calendarsOnly)throw std::invalid_argument("expected [--calendars-only|--staged-dma-only]");
    BinaryProgram fixed;
    require_fast_compatible(fixed);
    auto bad = fixed;
    bad.queue_link_source.queues.push_back({QueueKind::Vxm, 0});
    rejects([&] { require_fast_compatible(bad); }, "relink TopK accepted");
    bad = fixed;
    bad.transport_queues.push_back({QueueKind::Routing, 0});
    rejects([&] { require_fast_compatible(bad); }, "routing transport accepted");
    bad = fixed;
    bad.queue_sync_plan.events.push_back({1, QueueEventSource::Routing});
    rejects([&] { require_fast_compatible(bad); }, "routing event accepted");
    auto paged = fixed;
    paged.native_blocks.push_back(bad);
    rejects([&] { require_fast_compatible(paged); }, "dynamic block accepted");
    ModelPackage mixed;
    mixed.executables = {{"static", fixed}, {"dynamic", paged}};
    rejects([&] { require_fast_compatible(mixed); }, "dynamic package accepted");
    mixed.executables.pop_back();
    mixed.host_lm_heads.emplace_back();
    rejects([&] { require_fast_compatible(mixed); }, "host LM head accepted");
    bad = fixed;
    bad.target_abi ^= 1;
    rejects([&] { require_fast_compatible(bad); }, "incompatible target accepted");
    mem_macro_calendar_matches_pointwise();
    reject_distributed_compute();
    if(calendarsOnly) {
        std::cout << "MEM overlap calendar and native image validation passed\n";
        return 0;
    }
    (void)staged_dma_before_mem_commit();
    repeated_load_and_all_of();
    const auto overlapped = run(3,false,true);
    const auto overlappedLate = run(200,false,true);
    const auto pressured = run(3,false,true,true);
    const auto early = run(3);
    const auto bounded = run(3,false,true,false,true);
    const auto late = run(53);
    const auto atZero = run(3, true);
    require(bounded.issues == early.issues && bounded.native_issues == early.native_issues
            && bounded.logical == early.logical && bounded.physical == early.physical,
        "bounded proof fallback did not preserve real serialized execution");
    require(atZero.issues == early.issues && atZero.native_issues == early.native_issues
            && atZero.logical == early.logical,
        "cycle-zero launch lost its event or changed computation");
    require(early.logical == late.logical && early.issues == late.issues
            && early.native_issues == late.native_issues,
        "DDR latency changed the logical Macro issue content or sequence");
    require(early.issues == std::vector<std::pair<std::size_t, std::size_t>>({{0, 600}, {256, 601}, {512, 602}}),
        "Macro had repeated or omitted computation across the common stop");
    require(early.native_issues == std::vector<std::pair<std::size_t, std::size_t>>({{32, 700}, {256, 701}, {513, 702}}),
        "Native phase shifted or an instruction repeated/disappeared across the common stop");
    require(pressured.issues == early.issues && pressured.native_issues == early.native_issues
        && pressured.physical > overlapped.physical,"finite FIFO backpressure changed computation or failed to wait");
    require(overlapped.issues == early.issues && overlappedLate.issues == early.issues
        && overlapped.native_issues == early.native_issues && overlappedLate.native_issues == early.native_issues,
        "overlap changed mixed Native/Macro logical phases");
    require(overlapped.physical < early.physical && overlappedLate.physical > overlapped.physical,
        "overlap did not hide transport or late transport did not HOLD");
    require(late.physical > early.physical, "the second transport latency did not add physical waiting");
    std::cout << "runtime_common_barrier_test passed logical=" << early.logical
              << " early_physical=" << early.physical << " late_physical=" << late.physical
              << " overlap_physical=" << overlapped.physical << " overlap_late_physical=" << overlappedLate.physical
              << " finite_fifo_physical=" << pressured.physical
              << " bounded_fallback_physical=" << bounded.physical
              << " all_of=verified repeated_load=verified resource_conflicts=rejected"
              << " issues=" << early.issues.size() << " native_issues=" << early.native_issues.size() << " generation=isolated real_mem_commit=verified corrupt_transport_cases=11 cycle_zero=verified stable_sram=protected\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "runtime_common_barrier_test failed: " << error.what() << '\n';
    return 1;
}
