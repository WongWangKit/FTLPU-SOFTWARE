#include "ftlpu/software/runtime/c2c_weight_pager.hpp"
#include "ftlpu/software/runtime/cmodel_runtime.hpp"
#include "ftlpu/software/runtime/common_overlap.hpp"
#include "ftlpu/software/runtime/weight_page_builder.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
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
BinaryBinding binding()
{
    BinaryBinding value;
    value.index = 0;
    value.access = BindingAccess::Input;
    value.element_type = BindingElementType::I8;
    value.layout = BindingLayout::W8A16AttentionWeightStriped;
    value.byte_size = 32 * 128;
    value.base_row = 0;
    value.instruction_count = 8;
    value.address_stride = 1;
    value.shape = {32, 128};
    value.slices = {20, 21, 22, 23, 24, 25, 26, 27};
    value.role = "weight";
    value.name = "q_proj.weight";
    value.hemisphere_mask = 3;
    value.bank = 1;
    value.paged_weight = true;
    value.page_count = 1;
    value.page_rows = 8;
    value.page_granularity = 1;
    value.page_role_group_count = 1;
    value.page_items_per_slice_group = 1;
    value.page_bank_count = 2;
    value.page_storage_slices = value.slices;
    return value;
}
constexpr std::size_t kStop = 128;
constexpr std::size_t kBudget = 516;
constexpr std::uint64_t kDdrBase = 0x10000;
constexpr std::size_t macro_queue()
{
    return InstructionControlUnit::mem_queue(Hemisphere::East, 0, 0);
}
PackedWeightImage image()
{
    std::vector<std::uint8_t> values(binding().byte_size);
    for (std::size_t index = 0; index < values.size(); ++index)
        values[index] = static_cast<std::uint8_t>(index * 13 + 19);
    return pack_weight_binding_page(binding(), 0, values, ExecutableHardwareConfig{});
}
BinaryProgram linked_program(C2cDmaSystem& system, const PackedWeightImage& packed,
                             bool overlap = false, std::size_t proofBudget = 8'000'000)
{
    BinaryProgram program;
    program.common_barrier_protocol = true;
    program.transport_overlap_protocol = overlap;
    program.max_cycle = kBudget;
    program.bindings = {binding()};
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
    C2cWeightPage page;
    page.bank = 1;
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
    auto system = std::make_unique<C2cDmaSystem>(config, backpressure ? 2 : 16);
    const auto packed = image();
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
            queue.commands.insert(queue.commands.begin(),encode_icu_control_raw_word(IcuControlInstruction::Nop(256)));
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
        srConflict.queues.push_back({QueueKind::Mem,InstructionControlUnit::mem_queue(Hemisphere::East,2,0),{makeRead(StreamId::West(31).packed())}});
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
    bool checked_resumption = false, sawFullFifo = false;
    CModelRuntime runtime(*system, [&](TspSliceSystem::LogSinks sinks) {
        system->tick(sinks);
        auto& icu = system->chip().icu();
        sawFullFifo |= system->dma(Hemisphere::East).receive_queue_size(0) == 2;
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
    // Loading advances the generation. An unfinished task cannot be replaced,
    // and a stale completion must not release the current task's event.
    const auto old_generation = runtime.execution_generation();
    runtime.load(program);
    require(runtime.execution_generation() != old_generation, "reload reused execution generation");
    rejects([&] { runtime.load(program); }, "loader replaced an unfinished task");
    runtime.notify_common_page_commit(old_generation, 0);
    initialize_ddr(*system, packed);
    runtime.run_cycles(kBudget);
    if (backpressure) require(sawFullFifo,"delayed MEM admission never exercised the finite two-vector RX FIFO");
    require(checked_resumption, "test never resumed computation after its common stop");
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
        overlap.barriers.push_back({129, 0x30001});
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
        secondUse.ready_cycle = 600;
        secondUse.release_cycle = 700;
        futurePage.weight_page_uses.push_back(secondUse);
        futurePage.timelines.push_back({"c2c.window.binding:1.page:0", 520, 590});
        futurePage.queues.push_back({QueueKind::Mem, aliasQueue, {
            encode_macro_schedule_command(read, {600, 1, 1, 0, 1, 1, 0, IcuInductionTarget::MemAddress})}});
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
        static_cast<void>(futurePager.schedule(futurePage, physicalPage, 520, 540, 600,
            0x10001, 0x30001, 516, nextUse));
        futurePager.finalize_schedule(futurePage);
        preflightLoad(futurePage);
        auto unrelated = futurePage;
        unrelated.address_relocations.back().binding_index = 2;
        rejects([&] { preflightLoad(unrelated); }, "a future page for another binding released an unrelated stable operand");
    }
    return result;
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
    program.weight_page_uses.push_back({1,0,1,384,kBudget,true});
    program.weight_page_uses.push_back({2,0,1,384,kBudget,true});
    program.timelines.push_back({"c2c.window.binding:1.page:0",320,384});
    program.timelines.push_back({"c2c.window.binding:2.page:0",320,384});
    C2cWeightPager pager(*system);pager.begin_schedule(program);
    const auto link=[&](const auto& packed,std::uint64_t base,std::size_t instance,std::size_t stop,std::size_t earliest) {
        C2cWeightPage page;page.bank=1;
        for(const auto& s:packed.segments)page.segments.push_back({static_cast<Hemisphere>(s.hemisphere),s.slice,1,s.base_row,0,base+s.byte_offset,s.vector_count});
        const std::array<std::size_t,1> use{instance};
        (void)pager.schedule(program,page,earliest,earliest+16,stop,0x10000+instance,
            instance?0x30001:0x30000,earliest,use);
    };
    link(first,kDdrBase,0,kStop,32);
    link(second,kDdrBase+0x100000,1,384,300);
    link(third,kDdrBase+0x200000,2,384,300);
    pager.finalize_schedule(program);
    require(program.barriers.size()==2 && program.barrier_events[1].page_use_indices.size()==2,
        "same-C dependencies were not aggregated");
    CModelRuntime* current=nullptr;bool sawFirst=false,sawSecond=false,duplicated=false;
    CModelRuntime runtime(*system,[&](auto sinks){
        system->tick(sinks);
        if(current->common_transport_committed(0x10001) && !duplicated){
            current->notify_common_page_commit(current->execution_generation(),1);
            duplicated=true;
        }
        if(system->chip().icu().compute_enabled()){
            if(current->logical_cycles()>=128 && !sawFirst){verify_commit(*system,first);sawFirst=true;}
            if(current->logical_cycles()>=384 && !sawSecond){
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
    const auto read = mem(MemInstruction::Read(64, StreamId::West(31)));
    const auto write = mem(MemInstruction::Write(48, StreamId::East(2)));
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
        for (const std::uint16_t stream : {2, 31})
            for (const auto launch : {0U, stop / 2, stop})
                require(accepts(pointwise, launch, stop, stream) == accepts(compact, launch, stop, stream),
                    "MEM row compression altered lease validation");
    }

    // A Gather reads its map SR even when the destination stream or a DMA
    // page uses a different MEM queue. Exercise both calendar inspectors.
    const auto gather = mem(MemInstruction::Gather(StreamId::West(31),StreamId::East(8)));
    const std::uint16_t map = 8, data = 31, idle = 2;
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

void mixed_macro_calendar_matches_pointwise()
{
    BinaryProgram image; image.max_cycle=512;
    const auto mxm=[](const MxmControlInstruction& op,const IcuMacroSchedule& schedule) {
        const auto bits=isa::encode_mxm_instruction(op);
        return encode_macro_schedule_command({0,InstructionKind::Mxm,2,
            {static_cast<std::uint32_t>(bits),static_cast<std::uint32_t>(bits>>32),0,0}},schedule);
    };
    const auto dq=[](const IcuMacroSchedule& schedule) {
        return encode_macro_schedule_command({0,InstructionKind::MxmDequant,1,
            {isa::encode_mxm_dequant_instruction(MxmDequantInstruction::ScaleBits(0x3f80)),0,0,0}},schedule);
    };
    const auto mem=isa::encode_mem_instruction(MemInstruction::Read(64,StreamId::West(31)));
    image.queues.push_back({QueueKind::Mem,macro_queue(),{encode_macro_schedule_command(
        {0,InstructionKind::Mem,2,{static_cast<std::uint32_t>(mem),static_cast<std::uint32_t>(mem>>32),0,0}},
        {4,3,12,8,4,1,1,IcuInductionTarget::MemAddress})}});
    image.queues.push_back({QueueKind::MxmLoad,0,{mxm(MxmControlInstruction::IWColumn(0,1,0),
        {8,4,1,1,3,64,0,IcuInductionTarget::MxmWeightColumn})}});
    image.queues.push_back({QueueKind::MxmCompute,0,{
        mxm(MxmControlInstruction::Compute(0,0,0,64),
            {20,4,1,-1,3,64,8,IcuInductionTarget::MxmAccumulatorAddress}),
        mxm(MxmControlInstruction::AccumulatorRead(24,4),
            {232,3,3,1,1,1,0,IcuInductionTarget::MxmAccumulatorAddress}),
        mxm(MxmControlInstruction::Compute(0,0,0,32,1,MxmAccumulatorDestination::Sram),
            {200,8,1,1,1,1,0,IcuInductionTarget::MxmAccumulatorAddress})}});
    image.queues.push_back({QueueKind::MxmDequant,0,{dq({2,3,16,0,4,1,0,IcuInductionTarget::None})}});
    // A genuinely independent oracle: ordinary per-cycle Native instructions
    // and NOPs, so neither MEM nor MXM can use the compact Macro analyzer.
    auto native=image; native.queues.clear();
    const auto expanded=inspect_logical_issues(image);
    require(expanded.functional_issues==59,"unexpected mixed FU issue count");
    for(const auto& q:expanded.queues) {
        QueueProgram out{q.kind,q.index,{}};std::size_t next=0;
        for(const auto& issue:q.issues) {
            if(next<issue.cycle)out.commands.push_back(encode_icu_control_raw_word(IcuControlInstruction::Nop(issue.cycle-next)));
            out.commands.push_back(issue.instruction);next=issue.cycle+1;
        }
        native.queues.push_back(std::move(out));
    }
    const CommonOverlapCalendar oracle(native),compact(image,16);
    const std::array<std::size_t,1> mems{macro_queue()};
    for(std::uint32_t stop=0;stop<=image.max_cycle;++stop) {
        const auto select=[&](const CommonOverlapCalendar& calendar) -> std::optional<CommonOverlapCalendar::Selection> {
            try{return calendar.select(stop,0,mems);}catch(const std::invalid_argument&){return {};}
        };
        const auto a=select(oracle),b=select(compact);
        require(a.has_value()==b.has_value() && (!a || (a->launch==b->launch && a->streams==b->streams)),
            "compact mixed Macro analysis changed launch or SR selection");
        for(std::uint16_t stream=0;stream<image.hardware.streams_per_direction;++stream)
            for(const auto launch:{0U,stop/2,stop}) {
                const auto accepts=[&](const CommonOverlapCalendar& calendar) {
                    try{calendar.validate(launch,stop,mems,{&stream,1});return true;}catch(const std::invalid_argument&){return false;}
                };
                require(accepts(oracle)==accepts(compact),"compact mixed Macro analysis changed port/SR/drain safety");
            }
    }
    bool bounded=false;
    try{CommonOverlapCalendar over_budget(image,15);}catch(const LogicalIssueAnalysisLimit&){bounded=true;}
    require(bounded,"mixed Macro proof ignored its work budget");
    auto bad=image;
    bad.queues[2].commands.push_back(mxm(MxmControlInstruction::Compute(),{21,1,1,0,1,1,0,IcuInductionTarget::None}));
    rejects([&]{CommonOverlapCalendar invalid(bad);},"overlapping MXM intervals were accepted");
    bad=image;bad.queues[2].commands[0]=mxm(MxmControlInstruction::Compute(0,0,0,64),
        {20,4,1,-32,3,64,0,IcuInductionTarget::MxmAccumulatorAddress});
    rejects([&]{CommonOverlapCalendar invalid(bad);},"MXM accumulator underflow was accepted");
    bad=image;bad.queues[1].commands[0]=mxm(MxmControlInstruction::IWColumn(0,1,0),
        {8,4,1,1,3,64,static_cast<std::int64_t>(hw::kMxmColumns),IcuInductionTarget::MxmWeightColumn});
    rejects([&]{CommonOverlapCalendar invalid(bad);},"MXM weight-column overflow was accepted");
    bad=image;bad.max_cycle=220;
    rejects([&]{CommonOverlapCalendar invalid(bad);},"MXM interval beyond horizon was accepted");
    bad=image;bad.queues.push_back(image.queues[1]);
    rejects([&]{CommonOverlapCalendar invalid(bad);},"duplicate compact MXM queue was accepted");
    // The work bound applies to exact intervals, never to an unbounded FU
    // expansion. This train contains more issues than the production budget.
    BinaryProgram large;large.max_cycle=10'000'008;
    large.queues.push_back({QueueKind::MxmDequant,0,{dq({8,10'000'000,1,0,1,1,0,IcuInductionTarget::None})}});
    CommonOverlapCalendar large_compact(large,1);
}
}
int main(int argc,char** argv)
try {
    const bool calendarsOnly=argc==2 && std::string_view(argv[1])=="--calendars-only";
    if(argc!=1 && !calendarsOnly)throw std::invalid_argument("expected [--calendars-only]");
    mem_macro_calendar_matches_pointwise();
    mixed_macro_calendar_matches_pointwise();
    if(calendarsOnly) {
        std::cout<<"MEM and MXM overlap calendars passed against expanded instructions\n";
        return 0;
    }
    BinaryProgram chainProgram;
    VxmLaneAluInstruction chain;
    chain.lhs = VxmLaneOperand::StreamBFloat16();
    chain.repeat_count = 64;
    const auto packet = VxmCompactInstructionCodec::encode(0, VxmChainDepth::Eight, chain);
    chainProgram.queues.push_back({QueueKind::Vxm, 0, {{
        static_cast<isa::EncodedIcuCommand>(isa::IcuCommandOpcode::Instruction),
        InstructionKind::Vxm, 3, {static_cast<std::uint32_t>(packet.control),
            static_cast<std::uint32_t>(packet.control >> 32), packet.immediate_bits, 0}}}});
    CommonOverlapCalendar chainCalendar(chainProgram);
    const std::vector<std::size_t> noMem;
    const std::vector<std::uint16_t> captured{0}, freeRoute{31};
    chainCalendar.validate(0,512,noMem,freeRoute);
    rejects([&] { chainCalendar.validate(0,512,noMem,captured); },
        "overlap proof leased a chain head's captured SR bundle");
    rejects([&] { chainCalendar.validate(32,512,noMem,captured); },
        "overlap proof ignored the VXM configuration vector train");
    const std::vector<std::uint16_t> mirroredCaptured{17};
    rejects([&] { chainCalendar.validate(32,512,noMem,mirroredCaptured); },
        "overlap proof ignored the mirrored BF16 input vector train");
    bool boundedAnalysis = false;
    try {
        inspect_logical_issues(chainProgram, 0);
    } catch (const LogicalIssueAnalysisLimit&) {
        boundedAnalysis = true;
    }
    require(boundedAnalysis,"finite issue budget did not report the typed analysis limit");
    // FP32 consumes four ordinary byte streams, including bytes 2 and 3.
    chain.lhs=VxmLaneOperand::StreamFloat32();
    const auto fp32=VxmCompactInstructionCodec::encode(0,VxmChainDepth::Eight,chain);
    chainProgram.queues.front().commands.front().words={
        static_cast<std::uint32_t>(fp32.control),
        static_cast<std::uint32_t>(fp32.control>>32),fp32.immediate_bits,0};
    CommonOverlapCalendar fp32Calendar(chainProgram);
    const std::vector<std::uint16_t> highByte{3};
    rejects([&] { fp32Calendar.validate(0,512,noMem,highByte); },
        "overlap proof ignored FP32 high byte streams");
    const std::vector<std::uint16_t> mirroredHighByte{19};
    rejects([&] { fp32Calendar.validate(0,512,noMem,mirroredHighByte); },
        "overlap proof ignored the mirrored physical ALU's FP32 input");
    rejects([&] { fp32Calendar.validate(32,512,noMem,mirroredHighByte); },
        "overlap proof ignored the mirrored input's repeated vector train");
    VxmLaneAluInstruction tail;
    tail.output_stream=6; tail.output_type=VxmCastTarget::Float32;
    tail.repeat_count=64;
    const auto result=VxmCompactInstructionCodec::encode(7,VxmChainDepth::Eight,tail);
    chainProgram.queues.push_back({QueueKind::Vxm,7,{{
        static_cast<isa::EncodedIcuCommand>(isa::IcuCommandOpcode::Instruction),
        InstructionKind::Vxm,3,{static_cast<std::uint32_t>(result.control),
            static_cast<std::uint32_t>(result.control>>32),result.immediate_bits,0}}}});
    CommonOverlapCalendar resultCalendar(chainProgram);
    const std::vector<std::uint16_t> outputHighByte{9};
    rejects([&] { resultCalendar.validate(0,512,noMem,outputHighByte); },
        "overlap proof ignored FP32 chain output streams");
    // Isolate the output so an earlier FP32 input on streams 16..19 cannot
    // accidentally satisfy this regression's rejection condition.
    BinaryProgram outputOnlyProgram;
    outputOnlyProgram.queues.push_back(chainProgram.queues.back());
    CommonOverlapCalendar outputOnlyCalendar(outputOnlyProgram);
    const std::vector<std::uint16_t> mirroredOutputHighByte{17};
    rejects([&] { outputOnlyCalendar.validate(0,512,noMem,mirroredOutputHighByte); },
        "overlap proof ignored the mirrored physical ALU's FP32 output");
    outputOnlyCalendar.validate(256,512,noMem,mirroredOutputHighByte);
    chain.repeat_count=1024;
    const auto longTrain=VxmCompactInstructionCodec::encode(0,VxmChainDepth::Eight,chain);
    chainProgram.queues.front().commands.front().words={
        static_cast<std::uint32_t>(longTrain.control),
        static_cast<std::uint32_t>(longTrain.control>>32),longTrain.immediate_bits,0};
    CommonOverlapCalendar crossingCalendar(chainProgram);
    rejects([&] { crossingCalendar.validate(0,512,noMem,freeRoute); },
        "overlap proof accepted a consumer stop inside an active vector train");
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
              << " issues=" << early.issues.size() << " native_issues=" << early.native_issues.size() << " generation=isolated real_mem_commit=verified corrupt_transport_cases=10 cycle_zero=verified stable_sram=protected\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "runtime_common_barrier_test failed: " << error.what() << '\n';
    return 1;
}
