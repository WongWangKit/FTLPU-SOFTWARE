#include "ftlpu/software/runtime/common_overlap.hpp"
#include "ftlpu/icu/instruction.hpp"
#include "native_program_fixture.hpp"

#ifndef FTLPU_EXPERIMENTAL_VXM_COLUMNS
#error "nvx2_overlap_test requires FTLPU_EXPERIMENTAL_VXM_COLUMNS"
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

using namespace ftlpu;
using namespace ftlpu::software::runtime;

void require(bool pass, const char* message)
{
    if (!pass) throw std::runtime_error(message);
}

template<class F>
void rejects(F action, const char* message)
{
    try { action(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error(message);
}

constexpr std::uint32_t first = 512, stop = 1536, start = 960;
constexpr unsigned rows = 3, repeats = 2, interval = 8, issue = 37;

VxmCommand columns()
{
    using F = rtl::Format;
    using O = rtl::VxmOperation;
    using S = VxmColumnSource;
    VxmCommand c;
    c.resident.output_each = true;
    c.resident.interval = interval;
    c.resident.count = repeats;
    auto& p = c.columns.emplace();
    // Both operand selectors use non-MXM westbound pairs. The second
    // stream is delayed, and an internal hop precedes the final result.
    p.columns[2] = {true, O::Negate, {S::Stream, 15, F::Bf16},
                    {}, F::Fp32, false, 17};
    p.columns[4] = {true, O::Multiply, {S::Column, 2},
                    {S::Stream, 12, F::Bf16, 0, 8}, F::Bf16, true, issue, 7};
    return c;
}

// Only exercise the production calendar and the binary ISA. The compute
// images are independent resource probes, not an executable device task.
BinaryProgram candidate(bool with_legacy, std::uint32_t second = start)
{
    BinaryProgram p;
    p.common_barrier_protocol = true;
    p.max_cycle = 2048;
    p.weight_page_uses = {{0, 0, 0, first + 8, 1024, true},
                          {0, 1, 1, stop + 8, 2048, true}};
    p.timelines = {{"c2c.window.binding:0.page:0", 256, first},
                   {"c2c.window.binding:0.page:1", 1280, stop}};
    p.native_compute_images.push_back(ftlpu::test::parameter_image(0, 64));
    VxmProgram v;
    if (with_legacy)
        v = decode_vxm_program_image(ftlpu::test::vector_image({96}).words).first;
    v.runs.push_back({240, columns(), false});
    v.runs.push_back({second, columns(), true});
    p.native_compute_images.push_back({NativeComputeImage::Kind::Vxm, 0,
                                       encode_vxm_program_image(v, rows)});
    return p;
}

void test_epochs()
{
    const auto p = candidate(false);
    const auto cuts = mixed_page_floors(p);
    require(native_page_overlap_supported(p) && cuts.size() == 2 &&
            cuts.at(first) == 0 && cuts.at(stop) == first + 1,
            "timed-only NVX2 intervals must retain both ordinary early cuts");

    const auto mixed = candidate(true);
    const auto floors = mixed_page_floors(mixed);
    require(floors.size() == 2 && floors.at(first) == first &&
            floors.at(stop) == first + 1, "NVX2 erased the earlier NVX1 fence");
    const CommonOverlapCalendar calendar(mixed);
    const std::array<std::size_t, 1> q{InstructionControlUnit::mem_queue(Hemisphere::West, 0, 0)};
    const auto serial = calendar.select(first, 0, q);
    require(serial.launch == first, "backpressured NVX1 interval launched early");
    calendar.validate(first, first, q, serial.streams);
    rejects([&] { calendar.validate(first - 1, first, q, serial.streams); },
            "loader accepted forged NVX1 early transfer");
    const auto early = calendar.select(stop, 0, q);
    require(early.launch == first + 1 && !early.streams.empty(),
            "NVX2 did not resume after the actual stop");
    calendar.validate(early.launch, stop, q, early.streams);
    rejects([&] { calendar.validate(first, stop, q, early.streams); },
            "next lease started before the previous stop retired");
    for (std::uint16_t s : {30, 31, 24, 25, 14, 15}) {
        const std::array<std::uint16_t, 1> forged{s};
        require(std::ranges::find(early.streams, s) == early.streams.end(),
                "planner chose a column SR");
        rejects([&] { calendar.validate(stop - 1, stop, q, forged); },
                "loader accepted a reserved column byte stream");
    }
}

void test_fp32_lease()
{
    auto p = candidate(false);
    auto& image = p.native_compute_images.back();
    auto [program, tokens] = decode_vxm_program_image(image.words);
    for (auto& run : program.runs) {
        auto& cols = run.command.columns->columns;
        cols[2].lhs = {VxmColumnSource::Stream, 0, rtl::Format::Fp32};
        cols[4].output = rtl::Format::Fp32;
        cols[4].output_pair = 4;
    }
    image.words = encode_vxm_program_image(program, tokens);
    const CommonOverlapCalendar calendar(p);
    const std::array<std::size_t, 1> q{InstructionControlUnit::mem_queue(Hemisphere::West, 0, 0)};
    const auto early = calendar.select(stop, 0, q);
    require(early.launch < stop, "FP32 column stream serialized unrelated ports");
    calendar.validate(early.launch, stop, q, early.streams);
    for (std::uint16_t s : {0, 1, 2, 3, 8, 9, 10, 11}) {
        const std::array<std::uint16_t, 1> forged{s};
        rejects([&] { calendar.validate(early.launch, stop, q, forged); },
                "early DMA was granted an FP32 byte plane");
    }
}

void test_tail()
{
    const auto p = candidate(false);
    const auto guard = common_compute_drain_guard(p.hardware);
    const auto result = issue + rtl::vxm_operation_cycles(rtl::VxmOperation::Multiply) - 1;
    const auto last = result + (rows * repeats - 1) * interval;
    bool seen = false;
    visit_native_issue_windows(p, [&](const char* kind, auto, auto begin, auto end) {
        if (begin != start) return;
        require(std::string_view(kind) == "NVX2" && end == start + last,
                "NVX2 capacity or per-token result latency omitted");
        seen = true;
    });
    require(seen, "no timed NVX2 reservation in the second epoch");
    const auto unsafe = static_cast<std::uint32_t>(stop - guard - last);
    require(native_page_overlap_supported(candidate(false, unsafe - 1)),
            "last legal NVX2 result was rejected");
    require(!native_page_overlap_supported(candidate(false, unsafe)),
            "NVX2 result touched the drain guard");
    require(!native_page_overlap_supported(candidate(false, stop)),
            "NVX2 command issued on a page stop");
    require(!native_page_overlap_supported(candidate(false, stop + 8)),
            "NVX2 command issued on a same-stop consumer");
    auto preload = p;
    preload.weight_page_uses.front().runtime_prefetch = false;
    require(!native_page_overlap_supported(preload), "startup load used as actual cut");
}

void test_terminal_ports()
{
    auto p = candidate(false);
    auto& image = p.native_compute_images.back();
    auto v = decode_vxm_program_image(image.words).first;
    auto tail = columns();
    // W20/21 occurs exclusively in the suffix. W30/31 is also used in
    // the paged prefix and must remain excluded from an early lease.
    tail.columns->columns[4].rhs.index = 10;
    v.runs.push_back({stop + 128, tail, false});
    image.words = encode_vxm_program_image(v, rows);
    require(mixed_page_floors(p).size() == 2, "missing terminal stop proof");
    const std::array<std::size_t, 1> q{InstructionControlUnit::mem_queue(Hemisphere::West, 0, 0)};
    const std::array<std::uint16_t, 2> suffix{20,21}, shared{30,31};
    const CommonOverlapCalendar calendar(p);
    calendar.validate(first + 1, stop, q, suffix);
    rejects([&] { calendar.validate(first + 1, stop, q, shared); },
            "terminal use erased the prefix reservation");
    v.runs.back().start = stop - 256;
    image.words = encode_vxm_program_image(v, rows);
    const CommonOverlapCalendar interior(p);
    rejects([&] { interior.validate(first + 1, stop, q, suffix); },
            "interior column treated as a terminal use");
}

void test_mem_lease()
{
    // Real repeated raw MEM instructions on two physical queues. A free
    // bank can start early, but the selected west SR still needs its guard.
    for (const auto side : {Hemisphere::East, Hemisphere::West}) {
        auto p = candidate(false);
        const auto port = InstructionControlUnit::mem_queue(side, 1, 0);
        const auto raw = isa::encode_mem_instruction(MemInstruction::Read(4, StreamId::West(29)));
        QueueCommand read;
        read.command = static_cast<isa::EncodedIcuCommand>(isa::IcuCommandOpcode::Instruction);
        read.instruction_kind = InstructionKind::Mem;
        read.word_count = 2;
        read.words[0] = static_cast<std::uint32_t>(raw);
        read.words[1] = static_cast<std::uint32_t>(raw >> 32);
        QueueProgram queue{QueueKind::Mem, port, {encode_macro_schedule_command(read,
            IcuMacroSchedule{1024, 1, 1, 0, 3, 8, 1, IcuInductionTarget::MemAddress})}};
        queue.requires_raw_macro = true;
        p.queues.push_back(queue);
        const CommonOverlapCalendar calendar(p);
        const std::array<std::size_t, 1> same{port};
        const std::array<std::size_t, 1> other{InstructionControlUnit::mem_queue(side, 1, 1)};
        const auto delayed = calendar.select(stop, 0, same);
        const auto available = calendar.select(stop, 0, other);
        constexpr unsigned last_read = 1024 + 2 * 8;
        require(delayed.launch == last_read + p.hardware.tile_rows &&
                available.launch == first + 1, "MEM bank or final repeated read lost");
        calendar.validate(delayed.launch, stop, same, delayed.streams);
        rejects([&] { calendar.validate(delayed.launch - 1, stop, same, delayed.streams); },
                "loader ignored last-SL MEM drain");
        const std::array<std::uint16_t, 1> west{29};
        const auto free = static_cast<std::uint32_t>(last_read + common_compute_drain_guard(p.hardware));
        rejects([&] { calendar.validate(free - 1, stop, other, west); },
                "loader overlooked westbound propagation");
        calendar.validate(free, stop, other, west);
    }
}

void test_frozen_leases()
{
    auto p = candidate(false);
    p.transport_overlap_protocol = true;
    p.timelines[0] = {"c2c.window.binding:0.page:0", 0, 1};
    p.timelines[1].start_cycle = stop - 1;
    p.weight_page_uses[0].ready_cycle = 8;
    // A running NMX2 descriptor and an unrelated MEM train straddle C.
    auto mxm = decode_mxm_program_image(p.native_compute_images.front().words);
    mxm.program.runs.front().start = stop - 1;
    mxm.program.runs.front().count = 4;
    p.native_compute_images.front().words = encode_mxm_program_image(mxm);
#ifndef FTLPU_EXPERIMENTAL_PAGE_HOLD
    require(!frozen_page_program(p) && !native_page_overlap_supported(p),
            "the default target accepted a HOLD-only program");
#else
    require(frozen_page_program(p) && native_page_overlap_supported(p),
            "the first one-edge window or straddling MXM run was rejected");
    auto malformed = p;
    --malformed.timelines[1].start_cycle;
    require(!frozen_page_program(malformed) && !native_page_overlap_supported(malformed),
            "partially shortened windows enabled HOLD");
    malformed = p;
    malformed.transport_overlap_protocol = false;
    rejects([&] { (void)CommonOverlapCalendar(malformed); },
            "frozen cut accepted without a lease");
    malformed = p;
    malformed.native_compute_images.back() = ftlpu::test::vector_image({240});
    require(!frozen_page_program(malformed), "NVX1-only task enabled HOLD");
    malformed = p;
    malformed.native_compute_images.back() = candidate(false, stop - 1).native_compute_images.back();
    require(!native_page_overlap_supported(malformed), "NVX2 crossed a frozen cut");

    const auto add = [&](unsigned slice, unsigned cycle, bool delay3) {
        const auto q = InstructionControlUnit::mem_queue(Hemisphere::East, slice, 0);
        const auto bits = isa::encode_mem_instruction(
            MemInstruction::Read(4, StreamId::West(29)).with_delay3(delay3));
        QueueCommand read;
        read.command = static_cast<isa::EncodedIcuCommand>(isa::IcuCommandOpcode::Instruction);
        read.instruction_kind = InstructionKind::Mem;
        read.word_count = 2;
        read.words[0] = static_cast<std::uint32_t>(bits);
        read.words[1] = static_cast<std::uint32_t>(bits >> 32);
        QueueProgram queue{QueueKind::Mem, q, {encode_macro_schedule_command(read,
            IcuMacroSchedule{cycle, 1, 1, 0, 3, 8, 1, IcuInductionTarget::MemAddress})}};
        queue.requires_raw_macro = true;
        p.queues.push_back(queue);
        return std::array<std::size_t,1>{q};
    };
    const auto crossing = add(1, stop - 8, false);
    const auto delayed = add(2, 1100, true);
    const std::array<std::size_t,1> other{InstructionControlUnit::mem_queue(Hemisphere::East, 1, 1)};
    const CommonOverlapCalendar calendar(p);
    const auto firstLease = calendar.select(1, 0, other);
    require(firstLease.launch == 0, "first page cannot launch on edge zero");
    const auto lease = calendar.select(stop, 0, other);
    require(lease.launch == 2, "unrelated bank did not retain its overlap");
    calendar.validate(lease.launch, stop, other, lease.streams);
    rejects([&] { (void)calendar.select(stop, 0, crossing); },
            "reused an occupied bank at a frozen cut");
    rejects([&] { calendar.validate(stop, stop, crossing, lease.streams); },
            "a serial transfer ignored an in-flight MEM access");
    for (const std::uint16_t stream : {29, 30}) {
        const std::array<std::uint16_t,1> busy{stream};
        rejects([&] { calendar.validate(stop, stop, other, busy); },
                "frozen transfer stole a pending MEM or native SR");
    }
    const auto ready = 1100 + 2 * 8 + 3 * (p.hardware.tile_rows - 1) + 1;
    const auto late = calendar.select(stop, 0, delayed);
    require(late.launch == ready, "lost delay3 or final repeated read");
    calendar.validate(ready, stop, delayed, late.streams);
    rejects([&] { calendar.validate(ready - 1, stop, delayed, late.streams); },
            "delay3 final superlane was still reading");
#endif
}

} // namespace

int main() try {
    test_epochs();
    test_fp32_lease();
    test_tail();
    test_terminal_ports();
    test_mem_lease();
    test_frozen_leases();
    std::cout << "NVX2 mixed overlap proof passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
