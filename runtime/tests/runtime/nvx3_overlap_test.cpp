#include "ftlpu/software/runtime/common_overlap.hpp"
#include "ftlpu/software/runtime/weight_prefetch_plan.hpp"
#include "ftlpu/icu/instruction.hpp"
#include "native_program_fixture.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <set>
#include <span>
#include <utility>
#include <vector>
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

VxmCommand wave_command()
{
    VxmCommand c;
    c.resident.interval = interval;
    c.resident.count = repeats;
    auto &w = c.groups.emplace().wave.emplace();
    w.slots[2] = {true, 4, issue-1-rtl::vxm_operation_cycles(rtl::VxmOperation::Negate),
                  {WaveSource::Bf16,15}};
    w.slots[4] = {true, 3, issue, {WaveSource::Result,2}, {WaveSource::Bf16,12}, true,true,7};
    return c;
}

// Only exercise the production calendar and the binary ISA. The compute
// images are independent resource probes, not an executable device task.
BinaryProgram candidate(bool with_local, std::uint32_t second = start)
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
    if (with_local)
        v = decode_vxm_program_image(ftlpu::test::vector_image({96}).words).first;
    v.runs.push_back({240, wave_command(), false});
    v.runs.push_back({second, wave_command(), true});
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
            "timed-only NVX3 intervals must retain both ordinary early cuts");

    rejects([] { candidate(true); }, "mixed local and wave store accepted");
    auto local = p;
    local.native_compute_images.back() = ftlpu::test::vector_image({96});
    const CommonOverlapCalendar blocked(local);
    const std::array<std::size_t, 1> q{InstructionControlUnit::mem_queue(Hemisphere::West, 0, 0)};
    const auto serial = blocked.select(first, 0, q);
    require(serial.launch == first, "backpressured NVX3 local interval launched early");
    blocked.validate(first, first, q, serial.streams);
    rejects([&] { blocked.validate(first - 1, first, q, serial.streams); },
            "loader accepted forged local early transfer");
    const CommonOverlapCalendar calendar(p);
    const auto early = calendar.select(stop, 0, q);
    require(early.launch == first + 1 && !early.streams.empty(),
            "NVX3 did not resume after the actual stop");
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
        auto& cols = run.command.groups->wave->slots;
        cols[2].lhs = {WaveSource::Fp32, 0};
        cols[4].bf16 = false;
        cols[4].destination = 4;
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
    const auto result = wave_command().groups->wave->last(1, interval);
    const auto last = result + (rows * repeats - 1) * interval;
    bool seen = false;
    visit_native_issue_windows(p, [&](const char* kind, auto, auto begin, auto end) {
        if (begin != start) return;
        require(std::string_view(kind) == "NVX3" && end == start + last,
                "NVX3 capacity or per-token result latency omitted");
        seen = true;
    });
    require(seen, "no timed NVX3 reservation in the second epoch");
    const auto unsafe = static_cast<std::uint32_t>(stop - guard - last);
    require(native_page_overlap_supported(candidate(false, unsafe - 1)),
            "last legal NVX3 result was rejected");
    require(!native_page_overlap_supported(candidate(false, unsafe)),
            "NVX3 result touched the drain guard");
    require(!native_page_overlap_supported(candidate(false, stop)),
            "NVX3 command issued on a page stop");
    require(!native_page_overlap_supported(candidate(false, stop + 8)),
            "NVX3 command issued on a same-stop consumer");
    auto preload = p;
    preload.weight_page_uses.front().runtime_prefetch = false;
    require(!native_page_overlap_supported(preload), "startup load used as actual cut");
}

void test_terminal_ports()
{
    auto p = candidate(false);
    auto& image = p.native_compute_images.back();
    auto v = decode_vxm_program_image(image.words).first;
    auto tail = wave_command();
    // W26/27 occurs exclusively in the suffix. W24/25 is also used in
    // the paged prefix and must remain excluded from an early lease.
    // Both pairs are D-port routes on distributed AXI as well as MAX.
    tail.groups->wave->slots[2].lhs.index = 13;
    v.runs.push_back({stop + 128, tail, false});
    image.words = encode_vxm_program_image(v, rows);
    require(mixed_page_floors(p).size() == 2, "missing terminal stop proof");
    const std::array<std::size_t, 1> q{InstructionControlUnit::mem_queue(Hemisphere::West, 0, 0)};
    const std::array<std::uint16_t, 2> suffix{26,27}, shared{24,25};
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

// Isolate one constraint at a time in the immutable calendar. A validation
// without MEM destinations is a lower bound, never a transport certificate.
struct LeaseLimits {
    std::uint32_t firstRoute;
    std::uint32_t routeSet;
    std::uint32_t portsWithFirstRoute;
};

LeaseLimits lease_limits(const CommonOverlapCalendar& calendar, std::uint32_t cut,
                         std::uint32_t epoch, std::size_t streamCount,
                         std::span<const std::size_t> queues,
                         const CommonOverlapCalendar::Selection& selected)
{
    using Entry = std::pair<std::uint32_t, std::uint16_t>;
    const auto firstUse = [&](std::span<const std::size_t> ports, std::uint16_t stream) {
        const std::array<std::uint16_t, 1> one{stream};
        auto available = [&](std::uint32_t at) {
            try {
                calendar.validate(at, cut, ports, one);
                return true;
            } catch (const std::invalid_argument&) {
                return false;
            }
        };
        require(available(cut), "calendar probe has no legal upper endpoint");
        auto lo = epoch, hi = cut;
        while (lo < hi) {
            const auto mid = lo + (hi - lo) / 2;
            if (available(mid)) hi = mid;
            else lo = mid + 1;
        }
        require(available(lo) && (lo == epoch || !available(lo - 1)),
                "calendar release boundary is not exact");
        return lo;
    };
    require(epoch <= cut && streamCount <= std::numeric_limits<std::uint16_t>::max(),
            "bad release probe domain");
    std::vector<Entry> releases;
    for (std::uint16_t stream = 0; stream < streamCount; ++stream) {
        const std::array<std::uint16_t, 1> one{stream};
        try {
            calendar.validate(cut, cut, {}, one);
        } catch (const std::invalid_argument&) {
            continue;
        }
        releases.emplace_back(firstUse({}, stream), stream);
    }
    const auto width = selected.streams.size();
    require(width && releases.size() >= width, "fewer usable routes than selected");
    std::ranges::sort(releases);
    return {releases.front().first, releases[width - 1].first,
            firstUse(queues, releases.front().second)};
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
        const auto limits = lease_limits(calendar, stop, first + 1,
                                         p.hardware.streams_per_direction, same, delayed);
        require(limits.firstRoute == first + 1 && limits.routeSet == first + 1 &&
                limits.portsWithFirstRoute == delayed.launch, "MEM tail attributed to SR");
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
#ifdef FTLPU_EXPERIMENTAL_VXM_GROUPS
    {
        auto grouped=p;
        VxmCommand frame;
        auto &wave=frame.groups.emplace().wave.emplace();
        wave.slots[0]={true,4,12,{WaveSource::Fp32,16},{},false,true,8};
        frame.resident.count=23;
        const unsigned span=wave.last(23,1)+hw::kTileRows+1;
        auto &words=grouped.native_compute_images.back().words;
        words=encode_vxm_program_image({{{stop-span,frame,false}}});
        require(frozen_page_program(grouped) && native_page_overlap_supported(grouped),
                "drained independent NVX3 frame cannot use HOLD");
        const CommonOverlapCalendar calendar(grouped);
        words=encode_vxm_program_image({{{stop-span+1,frame,false}}});
        require(!native_page_overlap_supported(grouped),"NVX3 guard did not cover last SL");
        frame.groups.emplace();
        words=encode_vxm_program_image({{{start,frame,false}}});
        require(!frozen_page_program(grouped),"unexpected HOLD for broadcast NVX3");
    }
#endif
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
    require(!frozen_page_program(malformed), "NVX3 local-only task enabled HOLD");
    malformed = p;
    malformed.native_compute_images.back() = candidate(false, stop - 1).native_compute_images.back();
    require(!native_page_overlap_supported(malformed), "NVX3 crossed a frozen cut");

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

void test_frozen_fifo()
{
#ifdef FTLPU_EXPERIMENTAL_PAGE_HOLD
    if constexpr (!hw::config::kSxmUseFifo || hw::kPhysicalVectorBytes != 320) return;
    constexpr unsigned boundary = hw::kC2cSxmBoundaryStreamRegisterColumn;
    constexpr unsigned launch = stop - sxm_fifo::execution_cycles - 2 * hw::kTileRows;
    const auto build = [&](unsigned at, unsigned width, bool remote) {
        auto p = candidate(false);
        p.transport_overlap_protocol = true;
        for (auto& w : p.timelines) w.start_cycle = w.end_cycle - 1;
        const auto fifo = SxmInstruction::FifoTranspose({14}, {hw::kWestStreams + 20});
        p.queues.push_back({QueueKind::SxmTranspose, 0, {
            encode_macro_schedule_command(encode_sxm_command(fifo),
                {at, 1, sxm_fifo::width, 0, 1, 1, 0, IcuInductionTarget::None})}});
        const auto add = [&](Hemisphere side, unsigned slice, unsigned cycle,
                             unsigned count, const MemInstruction& instruction) {
            const auto bits = isa::encode_mem_instruction(instruction);
            QueueCommand command;
            command.command = static_cast<isa::EncodedIcuCommand>(isa::IcuCommandOpcode::Instruction);
            command.instruction_kind = InstructionKind::Mem;
            command.word_count = 2;
            command.words[0] = static_cast<std::uint32_t>(bits);
            command.words[1] = static_cast<std::uint32_t>(bits >> 32);
            p.queues.push_back({QueueKind::Mem, InstructionControlUnit::mem_queue(side, slice, 0),
                {encode_macro_schedule_command(command, {cycle, count, 1, 1, 1, 1, 0,
                    IcuInductionTarget::MemAddress})}});
        };
        for (unsigned b = 0; b < 2; ++b) {
            add(Hemisphere::East, b, at - boundary, sxm_fifo::width,
                MemInstruction::Read(0, StreamId::East(14+b)));
            const auto sr = StreamId::West(20+b);
            add(Hemisphere::East, 2+b, at + sxm_fifo::output_offset + boundary, width,
                remote ? MemInstruction::WriteTap(0, sr) : MemInstruction::Write(0, sr));
            if (remote)
                add(Hemisphere::West, b, at + sxm_fifo::output_offset + boundary + 2, width,
                    MemInstruction::Write(0, StreamId::East(20+b)));
        }
        return p;
    };
    const auto full = build(launch, sxm_fifo::width, false);
    const CommonOverlapCalendar calendar(full);
    const std::array<std::size_t,1> q{InstructionControlUnit::mem_queue(Hemisphere::East, 0, 1)};
    const auto lease = calendar.select(stop, 0, q);
    calendar.validate(lease.launch, stop, q, lease.streams);
    const std::array<std::uint16_t,2> destination{20, 21};
    rejects([&] { calendar.validate(stop, stop, q, destination); },
            "HOLD lost final FIFO stream propagation");
    const auto partial = build(launch, 128, true);
    (void)CommonOverlapCalendar(partial);
    rejects([&] { (void)CommonOverlapCalendar(build(launch + 1, 128, true)); },
            "a short sink hid the last FIFO output at HOLD");
    auto bad = partial;
    bad.queues.pop_back();
    rejects([&] { (void)CommonOverlapCalendar(bad); }, "unconsumed FIFO tap was accepted");
    bad = full;
    bad.queues.erase(bad.queues.begin() + 1);
    rejects([&] { (void)CommonOverlapCalendar(bad); }, "missing FIFO byte was accepted");
    bad = full;
    ++bad.queues.back().commands.front().extension_words[1];
    rejects([&] { (void)CommonOverlapCalendar(bad); }, "late FIFO write was accepted");
    bad = full;
    bad.queues.front().index = 1;
    rejects([&] { (void)CommonOverlapCalendar(bad); }, "wrong FIFO hemisphere was accepted");
    // The valid HOLD timeline contains a full FIFO round trip. These
    // resource probes place separate return descriptors on that timeline.
    using B = rtl::BackendOperation;
    const auto withBackend = [&](unsigned index, B op, unsigned t, bool narrow = false) {
        auto p = full;
        auto& image = p.native_compute_images.front();
        auto decoded = decode_mxm_program_image(image.words);
        auto& m = decoded.program;
        decoded.rows = rows;
        m.result_stream = hw::kWestStreams + index;
        const auto word = rtl::BackendInstruction{op, 0, narrow}.encode(mxm_program_config(m));
        m.runs.push_back({MxmStream::Backend, t, repeats, 5, word, 1, true, false});
        image.words = encode_mxm_program_image(decoded);
        return p;
    };
    const std::array<std::uint16_t,4> port{8, 9, 10, 11};
    const auto emit = 840u;
    const auto tail = (rtl::Config{}.columns - 1) * rtl::Config::result_hop +
                      rtl::Config::backend_latency;
    const auto released = emit + (rows * repeats - 1) * 5 + tail + common_compute_drain_guard(full.hardware);
    for (auto op : {B::DirectOut, B::AccOut}) {
        for (bool narrow : {false, true}) {
            const CommonOverlapCalendar writes(withBackend(8, op, emit, narrow));
            writes.validate(0, first, q, port);
            writes.validate(released, stop, q, port);
            for (auto sr : port) {
                const std::array<std::uint16_t,1> one{sr};
                rejects([&] { writes.validate(released - 1, stop, q, one); },
                        "lost last MXM backend repeat, column, byte or propagation guard");
            }
        }
        for (auto t : {stop - 2, stop, stop - static_cast<unsigned>(tail)}) {
            const CommonOverlapCalendar busy(withBackend(8, op, t));
            rejects([&] { busy.validate(stop, stop, q, port); }, "result in flight at HOLD");
        }
        // Enqueue on the first edge after the cut cannot run until resume.
        CommonOverlapCalendar(withBackend(8, op, stop + 1)).validate(first + 1, stop, q, port);
    }
    for (auto op : {B::Store, B::AccStore})
        CommonOverlapCalendar(withBackend(8, op, stop - 2)).validate(first + 1, stop, q, port);
    // A later column use of a different byte does not replace the MXM
    // calendar, and an earlier local store never frees a live VXM operand.
    const std::array<std::uint16_t,1> vx{30};
    const CommonOverlapCalendar vxUse(withBackend(28, B::Store, stop - 2));
    rejects([&] { vxUse.validate(start, stop, q, vx); }, "erased NVX3 use of result SR");
    // The column result is forward on the certified FIFO path. Its
    // numerical SRs remain unavailable if a reverse input or a real
    // MXM return needs either of them.
    const std::array<std::uint16_t, 2> forward{14, 15};
    calendar.validate(first + 1, stop, q, forward);
    for (const bool shared : {false, true}) {
        auto p = full;
        auto& image = p.native_compute_images.back();
        auto [v, n] = decode_vxm_program_image(image.words);
        auto& cols = v.runs.back().command.groups->wave->slots;
        cols[4].bf16 = false;
        cols[4].destination = 4;
        if (shared) cols[2].lhs = {WaveSource::Fp32, 4};
        image.words = encode_vxm_program_image(v, n);
        const CommonOverlapCalendar test(p);
        if (!shared) {
            test.validate(first + 1, stop, q, port);
            continue;
        }
        const auto last = start + v.runs.back().command.groups->wave->last(
            rows * repeats, interval) + common_compute_drain_guard(p.hardware);
        test.validate(last, stop, q, port);
        for (const auto sr : port) {
            const std::array<std::uint16_t, 1> lane{sr};
            rejects([&] { test.validate(last - 1, stop, q, lane); },
                    "a forward FP32 result freed a live reverse operand");
        }
    }
    auto withSharedReturn = withBackend(12, B::DirectOut, stop - 2);
    rejects([&] { CommonOverlapCalendar(withSharedReturn).validate(stop, stop, q, forward); },
            "forward BF16 result freed a live reverse MXM return");
    const CommonOverlapCalendar both(withBackend(28, B::DirectOut, stop - 2));
    rejects([&] { both.validate(stop, stop, q, vx); }, "erased backend use of NVX3 SR");
#endif
}

void test_reverse_routes_at_fixed_launch()
{
    if constexpr (hw::kPhysicalVectorBytes != 320 || !hw::config::kSxmUseFifo) return;
    auto p = candidate(false);
    p.transport_overlap_protocol = true;
    const auto width = encodableC2cRoutes(p.hardware.c2c_streams_per_direction);
    if (width != 8 || p.hardware.streams_per_direction != 32) return;
    auto& image = p.native_compute_images.back();
    auto [program, tokens] = decode_vxm_program_image(image.words);
    for (auto& run : program.runs) {
        auto& graph = run.command.groups.emplace().wave.emplace();
        constexpr unsigned rhs[] = {7, 10, 11, 12};
        for (unsigned i = 0; i < 4; ++i)
            graph.slots[2*i] = {true, 1, issue,
                {WaveSource::Bf16, 3 + i}, {WaveSource::Bf16, rhs[i]}, true, true, 3 + i};
    }
    image.words = encode_vxm_program_image(program, tokens);
    const CommonOverlapCalendar calendar(p);
    std::vector<std::size_t> queues;
    for (unsigned i = 0; i < width; ++i)
        for (auto h : {Hemisphere::East, Hemisphere::West})
            queues.push_back(InstructionControlUnit::mem_queue(h, i, 0));
    const auto wave = calendar.select(stop, 0, queues);
    require(wave.streams.size() == width && wave.launch == first + 1,
            "opposite-direction weight IDs did not complete a receive wave");
    calendar.validate(wave.launch, stop, queues, wave.streams);
    const auto six = std::span(queues).first(12);
    const auto prior = calendar.select(stop, 0, six);
    require(prior.launch == wave.launch && prior.streams.size() == 6 &&
            std::equal(prior.streams.begin(), prior.streams.end(), wave.streams.begin()),
            "changed original six routes or their issue time");
    calendar.validate(prior.launch, stop, queues, prior.streams);
    auto invalid = wave.streams;
    invalid.pop_back();
    rejects([&]{ calendar.validate(wave.launch, stop, queues, invalid); },
            "unnecessary partial extension of an old lease");
    invalid = wave.streams;
    invalid.back() = invalid.front();
    rejects([&]{ calendar.validate(wave.launch, stop, queues, invalid); },
            "duplicate endpoint in an extended lease");
    invalid = wave.streams;
    invalid.back() = 6;
    rejects([&]{ calendar.validate(wave.launch, stop, queues, invalid); },
            "dual-use vector and weight ID was recycled");
    invalid.back() = 16;
    rejects([&]{ calendar.validate(wave.launch, stop, queues, invalid); },
            "recycled a result port");
    // Any reverse user excludes this ID even in an earlier epoch. Moving
    // the transfer into an apparent issue gap is outside this proof.
    const auto conflict = wave.streams.back();
    const auto bits = isa::encode_mem_instruction(MemInstruction::Read(4, StreamId::West(conflict)));
    QueueCommand read;
    read.command = static_cast<isa::EncodedIcuCommand>(isa::IcuCommandOpcode::Instruction);
    read.instruction_kind = InstructionKind::Mem;
    read.word_count = 2;
    read.words[0] = static_cast<std::uint32_t>(bits);
    read.words[1] = static_cast<std::uint32_t>(bits >> 32);
    p.queues.push_back({QueueKind::Mem, queues.front(), {encode_macro_schedule_command(read,
        IcuMacroSchedule{128, 1, 1, 0, 1, 1, 0, IcuInductionTarget::None})}});
    const CommonOverlapCalendar competing(p);
    auto other = competing.select(stop, 0, queues);
    require(other.launch == wave.launch && other.streams.size() == width &&
            std::ranges::find(other.streams, conflict) == other.streams.end(),
            "stale reverse route or changed opening");
    competing.validate(other.launch, stop, queues, other.streams);
    rejects([&]{ competing.validate(wave.launch, stop, queues, wave.streams); },
            "accepted route assigned to another physical reader");
}

void test_timed_drained_leases()
{
    auto p = candidate(false);
    auto& image = p.native_compute_images.back();
    auto [program, tokens] = decode_vxm_program_image(image.words);
    auto& graph = program.runs.back().command.groups.emplace().wave.emplace();
    for (unsigned i = 0; i < 4; ++i)
        graph.slots[2*i] = {true, 1, issue,
            {WaveSource::Fp32, 4 * i}, {WaveSource::Fp32, 4 * i + 2},
            true, true, i};
    image.words = encode_vxm_program_image(program, tokens);
    const auto release = start + graph.last(rows * repeats, interval)
                       + common_compute_drain_guard(p.hardware);
    std::vector<std::size_t> queues;
    for (auto h : {Hemisphere::East, Hemisphere::West})
        for (unsigned i = 0; i < 9; ++i)
            queues.push_back(InstructionControlUnit::mem_queue(h, i, 0));
    if constexpr (AxiProfile::distributed) {
        // D6 and D7 are pinned to W18/19, inside the default W16..19
        // result range. A full eight-lane wave must wait for the stop.
        const CommonOverlapCalendar blocked(p);
        const auto serial=blocked.select(first,0,queues);
        require(serial.launch==first, "distributed RX borrowed a live result port");
        blocked.validate(first,first,queues,serial.streams);
        const std::array<std::uint16_t,1> live{18};
        rejects([&]{ blocked.validate(first-1,first,queues,live); },
                "distributed RX ignored permanent result reservation");
        // Move just this synthetic result range off the eight DMA pins
        // to exercise the independent, fully timed NVX3 drain below.
        auto &mxmImage=p.native_compute_images.front();
        auto decoded=decode_mxm_program_image(mxmImage.words);
        decoded.program.result_stream=hw::kWestStreams+12;
        mxmImage.words=encode_mxm_program_image(decoded);
    }
    const CommonOverlapCalendar calendar(p);
    const auto before = calendar.select(first, 0, queues);
    require(before.launch < first, "suffix occupied a previous epoch");
    const auto after = calendar.select(stop, 0, queues);
    require(after.launch == release &&
            after.streams.size() == encodableC2cRoutes(p.hardware.c2c_streams_per_direction),
            "drained frame lost its tail or an encodable lane");
    calendar.validate(after.launch, stop, queues, after.streams);
    require(calendar.dma_start(first, after.launch, stop, 100) == after.launch - 100 &&
            calendar.dma_start(first, after.launch, stop, UINT32_MAX) == first + 1 &&
            calendar.dma_start(first, after.launch, stop, 0) == after.launch &&
            calendar.dma_start(0, after.launch, stop, 100) == after.launch &&
            calendar.dma_start(stop, after.launch, stop, 100) == after.launch &&
            calendar.dma_start(first, stop, stop, 100) == stop,
            "DMA staging moved a serial, startup or same-stop transfer");
    rejects([&] { calendar.validate(calendar.dma_start(first, after.launch, stop, 100),
                                   stop, queues, after.streams); },
            "early DDR request incorrectly authorized an early RX");
    for (auto s : after.streams) {
        const std::array<std::uint16_t,1> lane{s};
        rejects([&] { calendar.validate(after.launch - 1, stop, queues, lane); },
                "timed frame lost a byte of a live vector");
    }
    const auto mxm = decode_mxm_program_image(p.native_compute_images.front().words).program;
    const std::array<std::uint16_t,1> reserved{static_cast<std::uint16_t>(
        mxm.result_stream - p.hardware.streams_per_direction)};
    rejects([&] { calendar.validate(after.launch, stop, queues, reserved); },
            "recycled a permanent MXM port");
    if constexpr (hw::config::kSxmUseFifo && hw::kPhysicalVectorBytes == 320) {
        const std::array<std::uint16_t,1> opposite{static_cast<std::uint16_t>(mxm.weight_q_stream)};
        calendar.validate(after.launch, stop, queues, opposite);
        const auto guard = common_compute_drain_guard(p.hardware);
        const auto tail = stop - guard - 1;
        const auto sxmStart = static_cast<std::uint32_t>(tail + 1 - sxm_fifo::execution_cycles);
        auto withFifo = p;
        const auto bytes = p.hardware.streams_per_direction;
        const auto fifo = SxmInstruction::FifoTranspose({2}, {bytes + 28u});
        withFifo.queues.push_back({QueueKind::SxmTranspose, 0, {
            encode_macro_schedule_command(encode_sxm_command(fifo),
                {sxmStart, 1, hw::kPhysicalVectorBytes, 0, 1, 1, 0, IcuInductionTarget::None})}});
        const CommonOverlapCalendar delayed(withFifo);
        const std::array<std::uint16_t,2> dst{28, 29};
        rejects([&] { delayed.validate(tail + guard - 1, stop, queues, dst); },
                "released FIFO output before the final SL and propagation guard");
        delayed.validate(tail + guard, stop, queues, dst);
        delayed.validate(after.launch, stop, queues, opposite);
    }
    auto local = p;
    local.native_compute_images.back() = ftlpu::test::vector_image({96, start});
    require(!native_page_overlap_supported(local), "two local epochs enabled overlap");
    local.native_compute_images.back() = ftlpu::test::vector_image({start});
    require(CommonOverlapCalendar(local).select(stop, 0, queues).launch == stop,
            "NVX3 local stall treated as a fixed latency");

    const auto last = stop - common_compute_drain_guard(p.hardware) - 1;
    const auto bits = isa::encode_mem_instruction(
        MemInstruction::Read(4, StreamId::West(29)).with_delay3(true));
    QueueCommand read;
    read.command = static_cast<isa::EncodedIcuCommand>(isa::IcuCommandOpcode::Instruction);
    read.instruction_kind = InstructionKind::Mem;
    read.word_count = 2;
    read.words[0] = static_cast<std::uint32_t>(bits);
    read.words[1] = static_cast<std::uint32_t>(bits >> 32);
    QueueProgram q{QueueKind::Mem, queues.front(), {encode_macro_schedule_command(read,
        IcuMacroSchedule{static_cast<std::uint32_t>(last - 16), 1, 1, 0, 3, 8, 1,
                         IcuInductionTarget::MemAddress})}};
    q.requires_raw_macro = true;
    p.queues.push_back(q);
    const CommonOverlapCalendar skewed(p);
    // W29 is a fixed RX pin on distributed AXI. In a full wave its
    // propagation guard is longer than the delay3 MEM queue lease.
    if constexpr (AxiProfile::distributed) {
        const auto full = skewed.select(stop, 0, queues);
        require(full.launch == last + common_compute_drain_guard(p.hardware),
                "full wave ignored the fixed W29 propagation guard");
        skewed.validate(full.launch, stop, queues, full.streams);
        rejects([&] { skewed.validate(full.launch - 1, stop, queues, full.streams); },
                "full wave reused W29 before the propagation guard");
    }
    // A single destination can use a different SR. Its only lower
    // bound here is the last delay3 superlane on the same MEM queue.
    const auto one = std::span<const std::size_t>(queues).first(1);
    const auto lease = skewed.select(stop, 0, one);
    require(lease.launch == last + 3 * (p.hardware.tile_rows - 1) + 1,
            "timed lease ignored the last delay3 superlane");
    skewed.validate(lease.launch, stop, one, lease.streams);
    rejects([&] { skewed.validate(lease.launch - 1, stop, one, lease.streams); },
            "loader accepted an in-flight delay3 read");
}

void test_full_width_frozen_lease()
{
#ifdef FTLPU_EXPERIMENTAL_PAGE_HOLD
    auto p = candidate(false);
    p.transport_overlap_protocol = true;
    p.timelines[0].start_cycle = first - 1;
    p.timelines[1].start_cycle = stop - 1;
    auto& image = p.native_compute_images.back();
    auto [program, tokens] = decode_vxm_program_image(image.words);
    auto& frame = program.runs.back().command;
    auto& graph = frame.groups.emplace().wave.emplace();
    for (unsigned i = 0; i < 4; ++i)
        graph.slots[2*i] = {true, 1, issue,
            {WaveSource::Fp32, 4 * i}, {WaveSource::Fp32, 4 * i + 2},
            true, true, i};
    image.words = encode_vxm_program_image(program, tokens);
    const auto release = start + graph.last(rows * repeats, interval)
                       + common_compute_drain_guard(p.hardware);
    const CommonOverlapCalendar calendar(p);
    const std::array<std::size_t, 1> port{InstructionControlUnit::mem_queue(Hemisphere::West, 0, 0)};
    auto prior = calendar.select(first, 0, port);
    require(prior.launch == 0, "later full-width reduction blocked an earlier page");
    auto lease = calendar.select(stop, 0, port);
    require(lease.launch == release && !lease.streams.empty(), "wrong full-width NVX3 release");
    const auto bounds = lease_limits(calendar, stop, first + 1,
                                     p.hardware.streams_per_direction, port, lease);
    require(bounds.firstRoute == release && bounds.routeSet == release &&
            bounds.portsWithFirstRoute == release, "full-width route release not reproduced");
    calendar.validate(lease.launch, stop, port, lease.streams);
    rejects([&] { calendar.validate(lease.launch - 1, stop, port, lease.streams); },
            "full-width frame lost the final propagation guard");
    const std::array<std::uint16_t, 1> reserved{30};
    rejects([&] { calendar.validate(lease.launch, stop, port, reserved); },
            "late full-width frame erased the independent narrow-frame reservation");
#endif
}

// Probe an unlinked paged image without creating a chip, running a session,
// reading the weights or estimating a DDR completion time. The queue set
// comes from the same resolved regions as the runtime prefetch planner.
void inspect_page_leases(const std::filesystem::path& path, bool explain = false)
{
    const auto p = read_binary_program(path);
    require(p.common_barrier_protocol && p.transport_overlap_protocol &&
            !p.weight_page_uses.empty() && native_page_overlap_supported(p),
            "expected a paged native task with a certified transport overlap protocol");
    const auto plans = plan_weight_prefetches(p);
    const auto floors = mixed_page_floors(p);
    const CommonOverlapCalendar calendar(p);
    std::set<std::size_t> seen;
    std::size_t failedSelections = 0;
    std::cout << "plan,use,binding,page,bank,rows,queues,previous_release,mem_floor,"
                 "epoch_floor,launch,stop,available,ready,release,lanes,streams";
    if (explain) std::cout << ",first_route,route_set,ports_with_first_route";
    std::cout << '\n';
    for (std::size_t i = 0; i < plans.size(); ++i) {
        const auto& plan = plans[i];
        require(!plan.pre_execution && plan.runtime_prefetch && !plan.use_indices.empty(),
                "expected in-program weight page uses");
        std::set<std::size_t> destinations;
        for (const auto& region : plan.regions) {
            require(!region.wildcard_slice && region.hemisphere_mask &&
                    !(region.hemisphere_mask & ~3u) && region.row_begin < region.row_end,
                    "incomplete weight page region");
            for (auto side : {Hemisphere::East, Hemisphere::West}) {
                if (!(region.hemisphere_mask & (side == Hemisphere::East ? 1u : 2u))) continue;
                destinations.insert(InstructionControlUnit::mem_queue(side, region.slice, region.bank));
            }
        }
        const std::vector<std::size_t> queues(destinations.begin(), destinations.end());
        require(!queues.empty(), "weight page has no destination");
        std::uint64_t prior = 0;
        for (std::size_t j = 0; j < i; ++j)
            if (weight_prefetch_plans_overlap(plans[j], plan))
                prior = std::max(prior, plans[j].release_cycle);
        const auto earliest = std::max(plan.start_cycle, plan.earliest_mem_cycle);
        require(earliest >= prior, "page would overwrite an old resident before release");
        auto stop64 = plan.ready_cycle;
        for (auto index : plan.use_indices) {
            const auto* window = common_page_window(p, p.weight_page_uses.at(index));
            require(window && window->start_cycle < window->end_cycle, "missing compiler ingress");
            stop64 = std::min(stop64, window->end_cycle);
        }
        require(earliest <= stop64 && stop64 <= std::numeric_limits<std::uint32_t>::max(),
                "late SRAM release or unencodable transport stop");
        const auto cut = static_cast<std::uint32_t>(stop64);
        CommonOverlapCalendar::Selection lease;
        try {
            lease = calendar.select(cut, earliest, queues);
        } catch (const std::invalid_argument& error) {
            ++failedSelections;
            std::cerr << "Rejected lease " << i << " at " << cut << ": "
                      << error.what() << ", individually free SRs";
            for (std::uint16_t sr = 0; sr < p.hardware.streams_per_direction; ++sr) {
                try {
                    const std::array<std::uint16_t, 1> one{sr};
                    calendar.validate(cut, cut, queues, one);
                    std::cerr << ' ' << sr;
                } catch (const std::invalid_argument&) {}
            }
            std::cerr << '\n';
            continue;
        }
        calendar.validate(lease.launch, cut, queues, lease.streams);
        LeaseLimits bounds{};
        if (explain) {
            const auto epoch = floors.empty() ? 0 : floors.at(cut);
            require(epoch <= cut, "epoch after stop");
            bounds = lease_limits(calendar, cut, static_cast<std::uint32_t>(epoch),
                                  p.hardware.streams_per_direction, queues, lease);
            const auto combined = std::max<std::uint64_t>(
                {earliest, bounds.routeSet, bounds.portsWithFirstRoute});
            require(combined == lease.launch, "route and MEM bounds disagree with selection");
        }
        if (lease.launch > earliest)
            rejects([&] { calendar.validate(lease.launch - 1, cut, queues, lease.streams); },
                    "calendar accepted an earlier use of the selected ports");
        for (auto index : plan.use_indices) {
            require(seen.insert(index).second, "page use occurs in multiple transfers");
            const auto& use = p.weight_page_uses.at(index);
            const auto binding = std::ranges::find_if(p.bindings, [&](const auto& b) {
                return b.access == BindingAccess::Input && b.paged_weight && b.index == use.binding_index;
            });
            require(binding != p.bindings.end(), "missing physical weight binding");
            const auto home = resolve_weight_page_placement(*binding, use.page_index);
            require(home.bank == use.bank && home.bank == plan.bank && home.row_count &&
                    cut <= use.ready_cycle && use.ready_cycle <= use.release_cycle,
                    "inconsistent weight page placement or lifetime");
            std::cout << i << ',' << index << ',' << use.binding_index << ',' << use.page_index
                      << ',' << use.bank << ',' << home.row_count << ',' << queues.size()
                      << ',' << prior << ',' << earliest << ',' << (floors.empty() ? 0 : floors.at(cut))
                      << ',' << lease.launch << ',' << cut << ',' << cut - lease.launch
                      << ',' << use.ready_cycle << ',' << use.release_cycle << ',' << lease.streams.size() << ',';
            for (std::size_t k = 0; k < lease.streams.size(); ++k)
                std::cout << (k ? "|" : "") << lease.streams[k];
            if (explain)
                std::cout << ',' << bounds.firstRoute << ',' << bounds.routeSet << ','
                          << bounds.portsWithFirstRoute;
            std::cout << '\n';
        }
    }
    require(!failedSelections, "one or more physical page leases failed");
    require(seen.size() == p.weight_page_uses.size(), "missing checked page use");
    std::cerr << "Static leases verified for " << seen.size() << " uses across "
              << plans.size() << " transfers\n";
}

} // namespace

int main(int argc, char** argv) try {
    if (argc == 2) {
        inspect_page_leases(argv[1]);
        return 0;
    }
    if (argc == 3 && std::string_view(argv[1]) == "--explain") {
        inspect_page_leases(argv[2], true);
        return 0;
    }
    require(argc == 1, "usage: nvx3_overlap_test [[--explain] task0.ftlpu]");
    test_epochs();
    test_fp32_lease();
    test_tail();
    test_terminal_ports();
    test_mem_lease();
    test_frozen_leases();
    test_frozen_fifo();
    test_timed_drained_leases();
    test_reverse_routes_at_fixed_launch();
    test_full_width_frozen_lease();
    std::cout << "NVX3 mixed overlap proof passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
