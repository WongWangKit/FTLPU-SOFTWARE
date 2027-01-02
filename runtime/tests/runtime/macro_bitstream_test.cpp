#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/software/runtime/icu_program.hpp"
#include "ftlpu/software/runtime/imem_capacity.hpp"
#include "ftlpu/software/runtime/macro_bitstream.hpp"

#include "ftlpu/software/runtime/physical_mem_image.hpp"
#include "ftlpu/software/runtime/sxm_run_compression.hpp"
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rt = ftlpu::software::runtime;

namespace {

rt::QueueCommand macro(ftlpu::MemInstruction instruction,
                       const ftlpu::IcuMacroSchedule& schedule)
{
    const auto encoded = ftlpu::isa::encode_mem_instruction(instruction);
    rt::QueueCommand command{
        static_cast<ftlpu::isa::EncodedIcuCommand>(
            ftlpu::isa::IcuCommandOpcode::Instruction),
        rt::InstructionKind::Mem,
        static_cast<std::uint16_t>((encoded >> 32) == 0 ? 1 : 2),
        {static_cast<std::uint32_t>(encoded),
         static_cast<std::uint32_t>(encoded >> 32), 0, 0},
    };
    return rt::encode_macro_schedule_command(std::move(command), schedule);
}

void expect(bool value, const char* message)
{
    if (!value)
        throw std::runtime_error(message);
}

template <typename RawWord>
std::vector<RawWord> raw_words(const rt::PackedMacroImemImage& image)
{
    expect(image.word_bits == RawWord::bit_count,
           "packed image has the wrong raw i-MEM width");
    const auto wordBytes = RawWord::bit_count / 8;
    expect(image.bytes.size() % wordBytes == 0,
           "packed image is not raw-word aligned");
    std::vector<RawWord> result(image.bytes.size() / wordBytes);
    for (std::size_t address = 0; address < result.size(); ++address) {
        for (std::size_t lane = 0; lane < RawWord::lane_count; ++lane) {
            const auto offset = address * wordBytes
                + lane * sizeof(std::uint32_t);
            result[address].lanes[lane] =
                static_cast<std::uint32_t>(image.bytes[offset])
                | (static_cast<std::uint32_t>(image.bytes[offset + 1]) << 8)
                | (static_cast<std::uint32_t>(image.bytes[offset + 2]) << 16)
                | (static_cast<std::uint32_t>(image.bytes[offset + 3]) << 24);
        }
    }
    return result;
}

template <typename Fn>
void expect_throw(Fn&& function, const char* message)
{
    try {
        function();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(message);
}

void compare_schedule(const rt::QueueCommand& expected,
                      const rt::QueueCommand& actual)
{
    const auto expectedSchedule = rt::decode_macro_schedule_command(expected);
    const auto actualSchedule = rt::decode_macro_schedule_command(actual);
    expect(expectedSchedule.start_cycle == actualSchedule.start_cycle,
           "start cycle changed");
    expect(expectedSchedule.inner_count == actualSchedule.inner_count,
           "inner count changed");
    expect(expectedSchedule.outer_count == actualSchedule.outer_count,
           "outer count changed");
    if (expectedSchedule.inner_count != 1) {
        expect(expectedSchedule.inner_interval == actualSchedule.inner_interval,
               "inner interval changed");
        expect(expectedSchedule.inner_stride == actualSchedule.inner_stride,
               "inner stride changed");
    }
    if (expectedSchedule.outer_count != 1) {
        expect(expectedSchedule.outer_interval == actualSchedule.outer_interval,
               "outer interval changed");
        expect(expectedSchedule.outer_stride == actualSchedule.outer_stride,
               "outer stride changed");
    }
    expect(expectedSchedule.induction_target == actualSchedule.induction_target,
           "induction target changed");
}

void compare(const rt::QueueCommand& expected, const rt::QueueCommand& actual)
{
    compare_schedule(expected, actual);
    const auto expectedInstruction = ftlpu::isa::decode_mem_instruction(
        expected.words[0] |
        (static_cast<std::uint64_t>(expected.words[1]) << 32));
    const auto actualInstruction = ftlpu::isa::decode_mem_instruction(
        actual.words[0] | (static_cast<std::uint64_t>(actual.words[1]) << 32));
    expect(expectedInstruction.opcode == actualInstruction.opcode,
           "MEM opcode changed");
    expect(expectedInstruction.delay3 == actualInstruction.delay3, "MEM propagation delay changed");
    expect(expectedInstruction.address == actualInstruction.address,
           "MEM address changed");
    expect(expectedInstruction.stream == actualInstruction.stream,
           "MEM stream changed");
    expect(expectedInstruction.preserve_stream ==
               actualInstruction.preserve_stream,
           "MEM preserve-stream changed");
}

std::string serialize(const rt::BinaryProgram& program)
{
    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    rt::write_binary_program(program, stream);
    return stream.str();
}

std::span<const std::uint8_t> bytes(const std::string& storage)
{
    return {reinterpret_cast<const std::uint8_t*>(storage.data()),
            storage.size()};
}

std::uint32_t low_u32(const std::vector<std::uint8_t>& storage)
{
    expect(storage.size() >= 4, "physical i-MEM image has no control word");
    return static_cast<std::uint32_t>(storage[0]) |
           (static_cast<std::uint32_t>(storage[1]) << 8) |
           (static_cast<std::uint32_t>(storage[2]) << 16) |
           (static_cast<std::uint32_t>(storage[3]) << 24);
}

std::uint64_t packed_bits(const std::vector<std::uint8_t>& storage,
                          std::uint64_t offset,
                          unsigned width)
{
    std::uint64_t result = 0;
    for (unsigned bit = 0; bit < width; ++bit) {
        const auto position = offset + bit;
        expect(position < storage.size() * 8,
               "physical i-MEM bit read is out of range");
        result |= static_cast<std::uint64_t>(
                      (storage[position / 8] >> (position & 7u)) & 1u)
                  << bit;
    }
    return result;
}

struct CmodelMemRun {
    ftlpu::IcuFrontendStatistics frontend{};
    std::vector<std::pair<std::size_t, ftlpu::isa::EncodedMemInstruction>>
        issues;
};

CmodelMemRun run_compiled_mem_program(const rt::BinaryProgram& program)
{
    const rt::QueueProgram* memQueue = nullptr;
    for (const auto& queue : program.queues) {
        if (queue.commands.empty())
            continue;
        expect(queue.kind == rt::QueueKind::Mem && memQueue == nullptr,
               "Macro CModel A/B fixture must contain one MEM queue");
        memQueue = &queue;
    }
    expect(memQueue != nullptr, "Macro CModel A/B fixture has no MEM queue");

    auto icuStorage = std::make_unique<ftlpu::InstructionControlUnit>();
    auto& icu = *icuStorage;
    rt::load_queue_programs_into_icu(program.queues, icu,
                                     program.hardware.mxms_per_hemisphere);
    CmodelMemRun result;
    auto& queue = icu.mem_iq(memQueue->index);
    for (std::size_t cycle = 0; cycle <= program.max_cycle + 64; ++cycle) {
        if (const auto issued = queue.tick())
            result.issues.emplace_back(
                cycle, ftlpu::isa::encode_mem_instruction(*issued));
        if (queue.done())
            break;
    }
    expect(queue.done(), "Macro CModel A/B queue did not complete");
    result.frontend = icu.frontend_statistics();
    return result;
}

} // namespace

int main(int argc, char** argv)
try {
    if (argc > 2)
        throw std::runtime_error("usage: macro_bitstream_test [program.ftlpu]");
    rt::QueueProgram queue{rt::QueueKind::Mem, 3, {}};
    queue.commands.push_back(
        macro(ftlpu::MemInstruction::Read(100, 2),
              {10, 1, 1, 0, 4, 7, 3, ftlpu::IcuInductionTarget::MemAddress}));
    queue.commands.push_back(
        macro(ftlpu::MemInstruction::Read(112, 2),
              {42, 1, 1, 0, 4, 7, 3, ftlpu::IcuInductionTarget::MemAddress}));
    queue.commands.push_back(
        macro(ftlpu::MemInstruction::Read(124, 2),
              {74, 1, 1, 0, 4, 7, 3, ftlpu::IcuInductionTarget::MemAddress}));
    queue.commands.push_back(macro(
        ftlpu::MemInstruction::WriteTap(88, 5),
        {106, 8, 2, -1, 3, 23, 4, ftlpu::IcuInductionTarget::MemAddress}));
    // Forces both the wide delta escape and the extended template path.
    queue.commands.push_back(macro(
        ftlpu::MemInstruction::Write(90, 6),
        {5000000, 4097, 3, 0, 1, 1, 0, ftlpu::IcuInductionTarget::MemAddress}));

    // Native MXM inputs propagate by three SL clocks. This flag must
    // start a distinct run even when the payload has compact geometry.
    queue.commands.push_back(macro(ftlpu::MemInstruction::Read(100, 2),
        {5020000, 1, 1, 0, 1, 1, 0, ftlpu::IcuInductionTarget::MemAddress}));
    queue.commands.push_back(macro(ftlpu::MemInstruction::Read(100, 2).with_delay3(),
        {5020064, 1, 1, 0, 1, 1, 0, ftlpu::IcuInductionTarget::MemAddress}));

    const auto image = rt::encode_mem_macro_bitstream(queue);
    const auto decoded = rt::decode_mem_macro_bitstream(image, queue.index);
    expect(decoded.commands.size() == queue.commands.size(),
           "command count changed");
    for (std::size_t i = 0; i < queue.commands.size(); ++i)
        compare(queue.commands[i], decoded.commands[i]);
    expect(image.stats.compact_template_runs != 0,
           "compact template was not exercised");
    expect(image.stats.extended_template_runs != 0,
           "extended template was not exercised");
    expect(image.stats.wide_escaped_transitions != 0,
           "wide delta escape was not exercised");

    rt::QueueProgram diagonals{rt::QueueKind::Mem,0};
    diagonals.commands.push_back(macro(ftlpu::MemInstruction::DiagonalRead(3,ftlpu::StreamId::East(2)),
        {16,3,1,-1,1,1,0,ftlpu::IcuInductionTarget::MemAddress}));
    diagonals.commands.push_back(macro(ftlpu::MemInstruction::DiagonalWrite(0,ftlpu::StreamId::West(5)).with_delay3(),
        {50,4,1,1,1,1,0,ftlpu::IcuInductionTarget::MemAddress}));
    auto compact = rt::encode_mem_macro_bitstream(diagonals);
    expect(compact.stats.compact_template_runs == 2, "diagonal compact codec missing");
    auto restored = rt::decode_mem_macro_bitstream(compact,0);
    for (unsigned i=0;i<2;++i) compare(diagonals.commands[i],restored.commands[i]);
    expect_throw([]{(void)ftlpu::isa::decode_mem_compact_header(0x8085);},"illegal diagonal tap");
    rt::QueueProgram repeated{rt::QueueKind::Mem,0};
    for (unsigned i=0;i<96;++i)
        repeated.commands.push_back(macro(ftlpu::MemInstruction::Read(32*(i%48),2),
            {64+i*32,32,1,1,1,1,0,ftlpu::IcuInductionTarget::MemAddress}));
    expect(rt::physical_mem_image(repeated,true).command_count == 96,
        "runtime binding indices changed");
    auto folded = rt::physical_mem_image(repeated);
    expect(folded.command_count == 1 && rt::pack_mem_macro_imem(folded).word_count()==3,
        "MEM two-dimensional folding missing");
    using namespace ftlpu;
    const auto rotation = SxmInstruction::VectorRotate({0},{32},0);
    auto run = isa::encode_sxm_loop(rotation,{4,1,8,37,4,3});
    expect(isa::decode_sxm_loop(run).second.outer==8,"SXM outer loop");
    expect_throw([&]{(void)isa::encode_sxm_loop(rotation,{4,1,8,3,4,3});},"overlapping SXM groups");
    expect_throw([&]{(void)isa::encode_sxm_loop(rotation,{4,1,8,37,4,4});},"invalid SXM rotation");
    rt::QueueProgram oversizedContext{rt::QueueKind::Mem, 0, {}};
    oversizedContext.commands.push_back(macro(
        ftlpu::MemInstruction::Read(0, 0),
        {0, 65537, 1, 0, 1, 1, 0,
         ftlpu::IcuInductionTarget::MemAddress}));
    expect_throw(
        [&]() { (void)rt::encode_mem_macro_bitstream(oversizedContext); },
        "bitstream encoder accepted a count outside the Active Context");

    rt::QueueProgram invalidOperandContext{rt::QueueKind::Mem, 0, {}};
    invalidOperandContext.commands.push_back(macro(
        ftlpu::MemInstruction::Read(0, 0),
        {0, 2, 1, -1, 1, 1, 0,
         ftlpu::IcuInductionTarget::MemAddress}));
    expect_throw(
        [&]() { (void)rt::encode_mem_macro_bitstream(
                    invalidOperandContext); },
        "bitstream encoder accepted an out-of-range Active Context operand");

    rt::QueueProgram topAddressQueue{rt::QueueKind::Mem, 0, {}};
    topAddressQueue.commands.push_back(macro(
        ftlpu::MemInstruction::Read(ftlpu::hw::kSramDepthRows - 1, 0),
        {0, 1, 1, 0, 1, 1, 0,
         ftlpu::IcuInductionTarget::MemAddress}));
    const auto topAddressImage =
        rt::encode_mem_macro_bitstream(topAddressQueue);
    const auto topAddressDecoded = rt::decode_mem_macro_bitstream(
        topAddressImage, topAddressQueue.index);
    compare(topAddressQueue.commands.front(),
            topAddressDecoded.commands.front());

    const auto packedMem = rt::pack_mem_macro_imem(image);
    const auto memControl =
        rt::decode_icu_queue_control(low_u32(packedMem.bytes));
    expect(memControl.valid && memControl.enable,
           "MEM physical control word did not enable a valid queue");
    expect(memControl.mode == rt::IcuQueueMode::Macro,
           "MEM physical control word did not select Macro mode");
    expect(memControl.command_count == queue.commands.size(),
           "MEM physical control word has the wrong command count");
    expect(packedMem.word_bits == rt::kMemIcuImemWordBits,
           "MEM physical image has the wrong word width");
    expect(packedMem.software_valid_bit_length ==
               rt::kMemIcuImemWordBits + image.stats.physical_bits(),
           "MEM software valid bit length changed");
    expect(packedMem.word_count() ==
               1 + (image.stats.physical_bits() +
                    rt::kMemIcuImemWordBits - 1) /
                       rt::kMemIcuImemWordBits,
           "MEM physical image did not reserve word 0");
    expect(packed_bits(packedMem.bytes, rt::kMemIcuImemWordBits, 3) ==
               image.delta_count,
           "MEM dictionary count is not the first payload field");
    const auto decodedPackedMem =
        rt::decode_mem_macro_imem(packedMem, queue.index);
    expect(decodedPackedMem.commands.size() == queue.commands.size(),
           "MEM physical i-MEM command count changed");
    for (std::size_t i = 0; i < queue.commands.size(); ++i)
        compare(queue.commands[i], decodedPackedMem.commands[i]);

    expect_throw(
        []() {
            (void)rt::encode_icu_queue_control(
                {true,
                 true,
                 rt::IcuQueueMode::Macro,
                 rt::kIcuQueueControlMaxCommandCount + 1});
        },
        "oversized physical command count was accepted");
    auto invalidPackedMem = rt::pack_mem_macro_imem(image, true, false);
    expect_throw(
        [&]() { (void)rt::decode_mem_macro_imem(invalidPackedMem, queue.index); },
        "invalid MEM physical queue was decoded");

    // NMX2 and NVX3 use native program storage. Only MEM and FIFO SXM
    // use this packed decoder (see sxm_macro_bitstream_test).
    for (auto kind : {rt::QueueKind::MxmLoad, rt::QueueKind::MxmCompute, rt::QueueKind::MxmDequant}) {
        expect_throw([&] { (void)rt::encode_sxm_macro_bitstream({kind, 0, {}}); },
                     "retired split MXM queue accepted by the macro encoder");
    }
    rt::BinaryProgram executionProgram;
    executionProgram.max_cycle = 23;
    executionProgram.queues.push_back(rt::QueueProgram{
        rt::QueueKind::Mem,
        0,
        {
            macro(ftlpu::MemInstruction::Read(100, 0),
                  {2, 3, 4, 1, 1, 1, 0, ftlpu::IcuInductionTarget::MemAddress}),
            macro(ftlpu::MemInstruction::Read(200, 1),
                  {15, 3, 4, 1, 1, 1, 0, ftlpu::IcuInductionTarget::MemAddress}),
        }});
    auto overlapping = executionProgram;
    overlapping.queues[0].commands[1] = macro(ftlpu::MemInstruction::Read(200,1),
        {3,3,4,1,1,1,0,ftlpu::IcuInductionTarget::MemAddress});
    expect_throw([&]{(void)rt::analyze_physical_imem(overlapping);},
        "capacity validator accepted interleaving Macros on one ICU");
    std::stringstream binary(std::ios::in | std::ios::out | std::ios::binary);
    rt::write_binary_program(executionProgram, binary);
    binary.seekg(0);
    const auto restoredProgram = rt::read_binary_program(binary);
    for (const auto& restoredQueue : restoredProgram.queues) {
        expect(restoredQueue.requires_raw_macro,
               "packed binary lost its required physical Macro queue mode");
        expect(restoredQueue.packed_macro_imem.has_value(),
               "binary reader did not retain the packed Macro i-MEM image");
        expect(restoredQueue.packed_macro_imem->word_bits ==
               rt::kMemIcuImemWordBits,
               "retained Macro image has the wrong physical word width");
        for (const auto& command : restoredQueue.commands) {
            expect(rt::is_macro_schedule_command(command),
                   "2-D Macro changed representation during binary round-trip");
        }
    }

    auto icuStorage = std::make_unique<ftlpu::InstructionControlUnit>();
    auto& icu = *icuStorage;
    const auto prefillCycles =
        rt::load_queue_programs_into_icu(restoredProgram.queues, icu);
    expect(prefillCycles != 0,
           "runtime did not schedule the finite-bandwidth Macro decoder");
    expect(icu.mem_iq(0).raw_macro_mode(),
           "runtime bypassed the CModel raw Macro frontend");
    std::vector<std::pair<std::size_t, std::size_t>> memIssues;
    for (std::size_t cycle = 0; cycle <= executionProgram.max_cycle; ++cycle) {
        if (const auto issued = icu.mem_iq(0).tick())
            memIssues.emplace_back(cycle, issued->address);
    }
    expect(
        memIssues ==
            std::vector<std::pair<std::size_t, std::size_t>>{
                {2, 100}, {6, 101}, {10, 102}, {15, 200}, {19, 201}, {23, 202}},
        "runtime/CModel MEM Macro emitted incorrect cycles or addresses");
    expect(icu.mem_iq(0).peak_active_macros() <= ftlpu::hw::kIcuMemMacroContextDepth,
           "runtime/CModel exceeded its bounded prefetched Macro contexts");
    expect(icu.mem_iq(0).macro_decoder_statistics().decoded_contexts == 2,
           "MEM Macro decoder lost a context");
    expect(icu.mem_iq(0).done(),
           "runtime/CModel Macro queues did not complete");

    // A 32-record physical run exercises decode-ahead, finite DDB pressure,
    // lazy one-context expansion, late admission, and Active RAM credits. The
    // first contexts are four cycles apart while lookahead is eight cycles,
    // so a one-entry Active RAM must backpressure admission without stalling
    // or corrupting the parser state. Later unequal gaps also force compact
    // escape deltas, keeping enough payload behind a full reservoir.
    rt::QueueProgram lazyRun{rt::QueueKind::Mem, 0, {}};
    constexpr std::size_t lazyContextCount = 32;
    constexpr std::size_t lazyFirstCycle = 100;
    const auto lazyStartCycle = [](std::size_t index) {
        return lazyFirstCycle + 4 * index
            + index * (index - 1) / 2;
    };
    for (std::size_t index = 0; index < lazyContextCount; ++index) {
        lazyRun.commands.push_back(macro(
            ftlpu::MemInstruction::Read(300 + index, 2),
            {lazyStartCycle(index),
             1, 1, 0, 1, 1, 0,
             ftlpu::IcuInductionTarget::MemAddress}));
    }
    const auto lazyPacked =
        rt::pack_mem_macro_imem(rt::encode_mem_macro_bitstream(lazyRun));
    using LazyQueue = ftlpu::DistributedIcuQueue<
        ftlpu::MemInstruction, 96, 64, 4, 1,
        1, ftlpu::IcuQueueRole::Mem, 3, 32, 2, 8, 4>;
    LazyQueue lazyQueue;
    lazyQueue.load_raw_macro(
        ftlpu::IcuMacroQueueKind::Mem,
        raw_words<LazyQueue::RawImemWord>(lazyPacked));
    std::size_t lazyPrimeCycles = 0;
    while (!lazyQueue.raw_macro_ready()) {
        lazyQueue.prefetch_raw_macro();
        expect(++lazyPrimeCycles < 256,
               "finite DDB frontend did not reach a decode-ahead boundary");
    }
    expect(lazyQueue.peak_active_macros() == 0,
           "far-future contexts occupied Active RAM during decode ahead");
    expect(lazyQueue.macro_decoder_statistics().peak_ddb_occupancy == 2,
           "finite DDB did not fill to its configured depth");
    expect(lazyQueue.macro_decoder_statistics().reservoir_full_cycles != 0
               && lazyQueue.macro_decoder_statistics().fetched_words
                   < lazyPacked.word_count(),
           "DDB pressure did not propagate through reservoir to IMEM fetch");

    std::vector<std::pair<std::size_t, std::size_t>> lazyIssues;
    const auto lazyLastCycle = lazyStartCycle(lazyContextCount - 1);
    for (std::size_t cycle = 0; cycle <= lazyLastCycle; ++cycle)
        if (const auto issued = lazyQueue.tick())
            lazyIssues.emplace_back(cycle, issued->address);
    expect(lazyIssues.size() == lazyContextCount,
           "lazy expander did not generate every run context");
    for (std::size_t index = 0; index < lazyIssues.size(); ++index) {
        expect(lazyIssues[index].first
                       == lazyStartCycle(index)
                   && lazyIssues[index].second == 300 + index,
               "lazy run expansion changed issue timing or operand deltas");
    }
    const auto& lazyStats = lazyQueue.macro_decoder_statistics();
    expect(lazyQueue.done() && lazyQueue.peak_active_macros() == 1,
           "late admission exceeded the one-entry Active Context RAM");
    expect(lazyStats.descriptor_count == 1
               && lazyStats.ddb_entries_committed >= 8
               && lazyStats.decoder_ddb_stall_cycles != 0
               && lazyStats.ddb_full_cycles != 0,
           "DDB capacity did not propagate parser backpressure");
    expect(lazyStats.timing_window_block_cycles != 0
               && lazyStats.active_ram_full_cycles != 0
               && lazyStats.admission_count == lazyContextCount,
           "late-admission timing/credit gates were not exercised");
    expect(lazyStats.contexts_generated == lazyContextCount
               && lazyStats.peak_reservoir_bits <= 3 * 96
               && lazyStats.fetched_words == lazyPacked.word_count(),
           "frontend violated expansion width or reservoir capacity");
    expect(lazyStats.max_context_active_lifetime_cycles <= 9,
           "late admission retained a context longer than lookahead permits");

    // Packed-v1 is globally start-time monotonic. Rejecting this sequence is
    // the compiler/codec contract that prevents FIFO DDB head-of-line blocking
    // (A0=100, A1=10000 would otherwise hide B0=150 behind A1).
    rt::QueueProgram holRun{rt::QueueKind::Mem, 0, {}};
    holRun.commands.push_back(macro(
        ftlpu::MemInstruction::Read(1, 0),
        {100, 1, 1, 0, 1, 1, 0,
         ftlpu::IcuInductionTarget::MemAddress}));
    holRun.commands.push_back(macro(
        ftlpu::MemInstruction::Read(2, 0),
        {10000, 1, 1, 0, 1, 1, 0,
         ftlpu::IcuInductionTarget::MemAddress}));
    holRun.commands.push_back(macro(
        ftlpu::MemInstruction::Read(3, 1),
        {150, 1, 1, 0, 1, 1, 0,
         ftlpu::IcuInductionTarget::MemAddress}));
    expect_throw(
        [&]() { (void)rt::encode_mem_macro_bitstream(holRun); },
        "codec accepted a descriptor order that causes FIFO DDB HOL blocking");

    // Invalid cached images must be rejected even when semantic relocation
    // requires regeneration before the actual CModel hardware load.
    auto corruptProgram = restoredProgram;
    corruptProgram.queues.front().packed_macro_imem->bytes[3] |= 0x80u;
    auto corruptIcuStorage = std::make_unique<ftlpu::InstructionControlUnit>();
    auto& corruptIcu = *corruptIcuStorage;
    expect_throw(
        [&]() {
            (void)rt::load_queue_programs_into_icu(
                corruptProgram.queues, corruptIcu);
        },
        "runtime accepted an invalid retained raw Macro image");

    // A later native linker must fail instead of silently bypassing raw mode.
    auto mixedProgram = restoredProgram;
    rt::QueueCommand linkedNop{};
    linkedNop.command = ftlpu::isa::encode_icu_nop(1);
    mixedProgram.queues.front().commands.push_back(linkedNop);
    expect_throw([&]() { (void)serialize(mixedProgram); },
        "writer silently downgraded a required Macro queue to native controls");
    expect_throw([&]() {
        (void)rt::load_queue_programs_into_icu(mixedProgram.queues, corruptIcu);
    }, "runtime silently downgraded a required Macro queue to FU packets");

    std::cout << "macro_bitstream_test passed: bits="
              << image.stats.physical_bits() << '\n';
    if (argc == 2) {
        const auto program = rt::read_binary_program(argv[1]);
        std::size_t memQueues = 0;
        std::size_t memCommands = 0;
        std::uint64_t memBits = 0;
        std::size_t memWords = 0;
        for (const auto& source : program.queues) {
            if (source.commands.empty())
                continue;
            const bool allMacro =
                std::all_of(source.commands.begin(), source.commands.end(),
                            [](const rt::QueueCommand& command) {
                                return rt::is_macro_schedule_command(command);
                            });
            if (!allMacro)
                continue;
            if (source.kind == rt::QueueKind::Mem) {
                const auto encoded = rt::encode_mem_macro_bitstream(source);
                const auto packed = rt::pack_mem_macro_imem(encoded);
                const auto restored =
                    rt::decode_mem_macro_imem(packed, source.index);
                expect(restored.commands.size() == source.commands.size(),
                       "Qwen MEM roundtrip command count changed");
                for (std::size_t i = 0; i < source.commands.size(); ++i)
                    compare(source.commands[i], restored.commands[i]);
                ++memQueues;
                memCommands += source.commands.size();
                memBits += encoded.stats.physical_bits();
                memWords += packed.word_count();
                continue;
            }
        }
        std::cout << "macro_bitstream_qwen_roundtrip passed: mem_queues="
                  << memQueues << " mem_commands=" << memCommands
                  << " mem_payload_bits=" << memBits
                  << " mem_physical_words=" << memWords
                  << '\n';
    }
    // Relocation may change semantic commands after the reader cached an
    // encoded image. The actual hardware load must use the relocated address.
    {
        rt::BinaryProgram relocated;
        relocated.max_cycle = 24;
        const ftlpu::IcuMacroSchedule schedule {
            20, 2, 2, 1, 1, 1, 0, ftlpu::IcuInductionTarget::MemAddress};
        relocated.queues.push_back(rt::QueueProgram {rt::QueueKind::Mem, 0,
            {macro(ftlpu::MemInstruction::Read(100, 2), schedule)}});
        std::stringstream saved;
        rt::write_binary_program(relocated, saved);
        auto reloaded = rt::read_binary_program(saved);
        expect(reloaded.queues.front().packed_macro_imem.has_value(),
            "serialized Macro fixture has no cached image");
        reloaded.queues.front().commands.front() =
            macro(ftlpu::MemInstruction::Read(777, 2), schedule);
        const auto actual = run_compiled_mem_program(reloaded);
        expect(actual.issues.size() == 2
                && actual.issues.front().second == ftlpu::isa::encode_mem_instruction(
                    ftlpu::MemInstruction::Read(777, 2)),
            "hardware loader used a stale Macro image after relocation");
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << "macro_bitstream_test failed: " << error.what() << '\n';
    return 1;
}
