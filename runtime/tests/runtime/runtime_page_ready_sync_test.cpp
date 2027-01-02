#include "ftlpu/software/runtime/cmodel_runtime.hpp"
#include "ftlpu/software/runtime/model_session.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ftlpu;
using namespace ftlpu::software::runtime;

#if FTLPU_DETAILED_DMA
void check_execution_gap()
{
    // A real native command with no SR producer. The jump must stop at
    // enqueue, then preserve launch and the fault on the sampling edge.
    auto run = [](bool fast) {
        auto machine = std::make_unique<C2cDmaSystem>();
        auto& chip = machine->chip();
        if (fast) chip.enable_fast_timing();
        machine->program_loader().begin_direct_program(0);
        MxmProgram program;
        program.unit = 0;
        program.runs = {{MxmStream::Parameter, 80, 1, 1, rtl::ParamLoadInstruction{}.encode()}};
        chip.icu().install_mxm_program(program);
        chip.icu().launch_mxm_program(0);
        chip.start_unit_activity();
        machine->tick();
        if (fast) {
            if (machine->fast_forward_execution(9) != 9 ||
                machine->fast_forward_execution(100) != 69 ||
                machine->fast_forward_execution(100) != 0)
                throw std::runtime_error("Fast crossed a native enqueue deadline");
        } else {
            while (machine->cycle() < 79) machine->tick();
        }
        if (machine->cycle() != 79 || chip.cycle() != 79)
            throw std::runtime_error("inconsistent clocks after execution gap");
        machine->tick();
        if (machine->fast_forward_execution(10))
            throw std::runtime_error("skipped pending native launch");
        machine->tick();
        chip.mark_output_ready();
        const auto activity = chip.ready_activity();
        if (activity.ticks != 81 || activity.mxm[0].cycles != 2)
            throw std::runtime_error("execution gap counted as MXM busy");
        try { machine->tick(); }
        catch (const std::logic_error& e) {
            if (std::string(e.what()).find("native MXM timing/data/backend fault") != std::string::npos)
                return;
            throw;
        }
        throw std::runtime_error("missing MXM parameter did not fault");
    };
    run(false);
    run(true);
}
#endif

void check_ddr_events()
{
    Ddr4Config config;
    if (!config.bank_timing) return;
    Ddr4Model fast(config), full(config);
    const auto gap = 2 * config.refresh_interval + 37;
    for (std::size_t remaining = gap; remaining;) {
        const auto n = fast.quiet_edges(remaining);
        if (!n) throw std::runtime_error("idle DDR refused to advance");
        fast.advance_quiet(n);
        for (std::size_t i=0; i<n; ++i) full.tick();
        remaining -= n;
        if (fast.refresh_counts() != full.refresh_counts())
            throw std::runtime_error("skipped a DDR refresh");
    }
    const auto a = full.request_read(0), b = fast.request_read(0);
    if (fast.quiet_edges(100)) throw std::runtime_error("skipped DDR command arbitration");
    for (unsigned i = 0; i < 4096; ++i) {
        full.tick();
        fast.tick_events();
        if (full.read_completion_ready(a) != fast.read_completion_ready(b))
            throw std::runtime_error("changed DDR read return cycle");
        if (full.read_completion_ready(a)) return;
    }
    throw std::runtime_error("DDR event read timeout");
}

void check_segment_events(bool fast)
{
    StreamRegisterFabric fabric(3);
    if (fast) fabric.enable_segment_events();
    StreamRegisterFabric::Destinations routes(3);
    routes[2][1] = {0, 1};
    const auto sr = StreamId::West(1);
    fabric.begin_cycle();
    for (unsigned lane = 0; lane < hw::kLanesPerTile; ++lane)
        fabric.stage_write(2, 0, lane, sr, StreamCell::Valid(7, true, 42), "test", lane == 1);
    fabric.commit_cycle();
    fabric.begin_cycle();
    fabric.consume(2, 0, 0, sr);
    fabric.consume(2, 0, 0, sr); // same byte broadcast to another reader
    fabric.stage_live_links(routes);
    fabric.stage_write(0, 0, 0, sr, StreamCell::Valid(3));
    bool conflict = false;
    try { fabric.stage_write(1, 0, 1, sr, StreamCell::Valid(2)); }
    catch (const std::logic_error&) { conflict = true; }
    if (!conflict) throw std::runtime_error("lost SR lane conflict");
    fabric.commit_cycle();
    const auto& forwarded = fabric.cell(1, 0, 1, sr);
    if (!fabric.segment_valid(0, 0, sr) || fabric.segment_valid(1, 0, sr) ||
        fabric.cell(0, 0, 0, sr).data != 3 || !forwarded.valid ||
        !forwarded.transport || !forwarded.last || forwarded.vector_tag != 42 || forwarded.data != 7)
        throw std::runtime_error("incorrect SR fan-out or partial consumption");
    fabric.begin_cycle();
    fabric.hold_compute_cells();
    fabric.commit_cycle();
    if (!fabric.transport_empty() || fabric.compute_empty())
        throw std::runtime_error("SR hold mixed compute and transport");
    fabric.begin_cycle();
    fabric.commit_cycle();
    if (!fabric.empty()) throw std::runtime_error("stale SR event");

    // Both destinations borrow the same complete payload in Fast. Consuming
    // one destination must not invalidate the other or mutate its cells.
    StreamPayloadTileSegment bytes{};
    bytes.fill(119);
    fabric.begin_cycle();
    fabric.stage_payload_segment(2, 0, sr, bytes, 864);
    fabric.commit_cycle();
    fabric.begin_cycle();
    fabric.stage_live_links(routes);
    fabric.commit_cycle();
    fabric.begin_cycle();
    fabric.consume_segment(0, 0, sr);
    routes[1][1] = {0};
    fabric.stage_live_links(routes);
    fabric.stage_write(2, 0, 0, sr, StreamCell::Valid(42));
    fabric.commit_cycle();
    const auto& tail = fabric.cell(0, 0, hw::kLanesPerTile - 1, sr);
    if (!fabric.segment_valid(0, 0, sr) || !tail.last || tail.vector_tag != 864 ||
        tail.data != 119 || fabric.cell(2, 0, 1, sr).valid)
        throw std::runtime_error("aliased SR payload or stale recycled lane");
}

void check_workspace()
{
    TspSliceSystem::StreamWorkspace pool;
    const auto sr = StreamId::East(0);
    for (unsigned i = 0; i < 6; ++i) {
        const bool fast = i % 2 == 0;
        auto chip = std::make_unique<TspSliceSystem>(SystemHardwareConfiguration{}, fast, &pool);
        auto& fabric = chip->stream_fabric(Hemisphere::East);
        if (pool.hits(fast) != i / 2 || chip->fast_timing() != fast || chip->cycle() ||
            fabric.cycle() || fabric.cycle_open() || !fabric.empty() ||
            fabric.last_cycle_activity().staged_writes || fabric.cell(0,0,0,sr).valid ||
            fabric.last_segment_cycles(0,0,sr).find_first_of("0123456789") != std::string::npos ||
            chip->mem_array(Hemisphere::East).sram_lane_byte(0,0,0,1,0))
            throw std::runtime_error("workspace recycled live state or used the wrong storage mode");
        chip->mem_array(Hemisphere::East).set_sram_lane_byte(0,0,0,1,0,77);
        fabric.begin_cycle();
        fabric.stage_write(0,0,0,sr,StreamCell::Valid(91,true,400));
        fabric.commit_cycle();
        std::move(*chip).recycle_streams(pool);
    }
}

BinaryBinding make_weight_binding()
{
    BinaryBinding binding;
    binding.index = 0;
    binding.access = BindingAccess::Input;
    binding.element_type = BindingElementType::I8;
    // Keep the original attention page on narrow arrays. Wide MXMs use
    // one dense page with two output pairs and the same ready/release edges.
    constexpr auto width = hw::kPhysicalVectorBytes;
    constexpr bool dense = width > 64;
    binding.layout = dense ? BindingLayout::W8A16MxmWeightStriped
                           : BindingLayout::W8A16AttentionWeightStriped;
    binding.byte_size = width * 4 * width;
    binding.base_row = 0;
    binding.instruction_count = width / 4;
    binding.address_stride = 1;
    binding.shape = {width, 4 * width};
    binding.slices = {20, 21, 22, 23, 24, 25, 26, 27};
    binding.role = "weight";
    binding.name = "q_proj.weight";
    binding.hemisphere_mask = 3;
    binding.bank = 0;
    binding.paged_weight = true;
    binding.page_count = 1;
    binding.page_rows = binding.instruction_count;
    binding.page_granularity = dense ? 2 : 1;
    binding.page_role_group_count = 1;
    binding.page_items_per_slice_group = binding.page_granularity;
    binding.page_bank_count = 2;
    binding.page_storage_slices = binding.slices;
    return binding;
}

} // namespace

int main()
try {
#if FTLPU_DETAILED_DMA
    check_execution_gap();
#endif
    check_ddr_events();
    check_segment_events(false);
    check_segment_events(true);
    check_workspace();
    BusyIntervals busy;
    busy.add(2, 6);
    busy.add(2, 6); // two notifications from the same unit
    busy.add(3, 5); // nested
    busy.add(4, 8); // overlapping
    busy.add(8, 9); // adjacent
    busy.add(10, 10);
    busy.add(12, 14);
    if (busy.cycles != 9 || busy.intervals != 2)
        throw std::runtime_error("busy interval union double counted an overlap");
    bool misordered = false;
    try { busy.add(7, 10); }
    catch (const std::logic_error&) { misordered = true; }
    if (!misordered) throw std::runtime_error("accepted nonmonotonic activity");

    // Exercise the event path independently of successful numerical runs.
    const rtl::Config config{};
    rtl::MxmTiming wave(config);
    wave.ingress(config, 0, false, false);
    bool missing = false;
    try { wave.advance(config); }
    catch (const std::logic_error&) { missing = true; }
    if (!missing) throw std::runtime_error("Fast accepted a missing weight");
    wave.reset();
    for (std::size_t i=0; i<config.outputs; ++i) {
        wave.ingress(config, 0, false, true);
        wave.advance(config);
    }
    wave.ingress(config, 0, false, false);
    wave.ingress(config, 0, false, true);
    bool collision = false;
    try { wave.advance(config); }
    catch (const std::logic_error&) { collision = true; }
    if (!collision) throw std::runtime_error("Fast accepted same-buffer read/write");
    wave.reset();
    wave.launch(config, 31);
    wave.advance(config);
    wave.launch(config, 32);
    std::vector<unsigned> returns(config.columns);
    for (unsigned t=0; t<1024 && !wave.idle(); ++t) {
        for (std::size_t c=0; c<config.columns; ++c) {
            if (const auto tag=wave.capture(c); tag && *tag != 31 + returns[c]++)
                throw std::runtime_error("Fast lost return order");
        }
        wave.advance(config);
    }
    for (auto n : returns) if (n != 2)
        throw std::runtime_error("Fast lost overlapping launches");

    ComputeCounters edges;
    edges.add_edge(0, 0, true);
    edges.add_edge(1, 0, true);
    edges.add_edge(0, 1, true);
    edges.add_edge(1, 2, false);
    OnlinePerformance totals;
    totals.mark_input(12);
    const ExecutableHardwareConfig hardware{};
    totals.add_launch(17, 4, edges, hardware);
    totals.add_launch(25, 4, edges, hardware);
    if (totals.total_cycles() != 17 || totals.net_cycles() != 6 ||
        totals.compute.page_wait != 6 || totals.compute.mxm_slots != 4 ||
        totals.compute.vxm_slots != 6)
        throw std::runtime_error("online overlapping activity or launch gaps miscounted");
    bool rejected = false;
    try { totals.add_launch(28, 4, edges, hardware); }
    catch (const std::logic_error&) { rejected = true; }
    if (!rejected) throw std::runtime_error("online counters accepted duplicate cycles");

    BinaryProgram program;
    program.bindings.push_back(make_weight_binding());
    program.weight_page_uses.push_back({0, 0, 0, 2, 3});
    program.max_cycle = 3;

    const auto device = std::make_unique<TspSliceSystem>();
    auto &system = *device;
    std::size_t physicalTicks = 0;
    bool issueWasAlwaysEnabled = true;
    CModelRuntime runtime(system,
        [&](TspSliceSystem::LogSinks sinks) {
            issueWasAlwaysEnabled = issueWasAlwaysEnabled
                && system.icu().program_issue_enabled();
            system.tick(sinks);
            ++physicalTicks;
        });
    runtime.enable_execution_trace();
    runtime.load(program);
    std::vector<std::uint8_t> logical(program.bindings[0].byte_size);
    for (std::size_t index = 0; index < logical.size(); ++index)
        logical[index] = static_cast<std::uint8_t>(index * 17 + 3);
    runtime.upload_input(0, logical);
    runtime.run_cycles(4);

    if (runtime.logical_cycles() != 4 || runtime.physical_cycles() != 4
        || physicalTicks != 4 || !issueWasAlwaysEnabled)
        throw std::runtime_error(
            "runtime changed global ICU issue state for a page boundary");
    if (!system.icu().program_issue_enabled())
        throw std::runtime_error(
            "runtime left the compute ICUs held after page release");

    const auto path = std::filesystem::temp_directory_path()
        / "ftlpu_runtime_page_ready_sync.csv";
    runtime.write_execution_trace_csv(path);
    std::ifstream input(path);
    const std::string trace {
        std::istreambuf_iterator<char>(input),
        std::istreambuf_iterator<char>()};
    if (trace.find("ICU.PageReadyWait") != std::string::npos)
        throw std::runtime_error(
            "runtime trace still contains the removed global page gate");
    input.close();

    RuntimeExecutionTrace segmented;
    segmented.begin_segment(program, 100, false);
    segmented.record_interval(0, 1, "Session.Invocation", "index=0");
    segmented.begin_segment(program, 200, true);
    segmented.record_interval(0, 1, "Session.Invocation", "index=1");
    segmented.write_csv(path);
    std::ifstream segmentedInput(path);
    const std::string segmentedTrace {
        std::istreambuf_iterator<char>(segmentedInput),
        std::istreambuf_iterator<char>()};
    if (segmentedTrace.find("100,101,\"Session.Invocation\"")
            == std::string::npos
        || segmentedTrace.find("200,201,\"Session.Invocation\"")
            == std::string::npos)
        throw std::runtime_error(
            "runtime trace did not append cycle-offset segments");
    segmentedInput.close();

    RuntimeExecutionTrace repeated;
    repeated.record_interval(10, 11, "MEM.E.Read", "slice=0 bank=0");
    repeated.record_interval(18, 19, "MEM.E.Read", "slice=0 bank=0");
    repeated.record_interval(26, 27, "MEM.E.Read", "slice=0 bank=0");
    repeated.record_interval(50, 51, "MEM.E.Read", "slice=0 bank=0");
    repeated.record_interval(58, 59, "MEM.E.Read", "slice=0 bank=0");
    repeated.record_interval(66, 67, "MEM.E.Read", "slice=0 bank=0");
    repeated.write_csv(path);
    std::ifstream repeatedInput(path);
    const std::string repeatedTrace {
        std::istreambuf_iterator<char>(repeatedInput),
        std::istreambuf_iterator<char>()};
    if (repeatedTrace.find("\"repeat2d\",3,8,0,2,40")
            == std::string::npos
        || repeatedTrace.find("source=runtime issues=6")
            == std::string::npos)
        throw std::runtime_error(
            "runtime trace did not compact observed periodic issues");
    repeatedInput.close();
    std::filesystem::remove(path);

    std::cout << "runtime_page_ready_sync_test passed logical=4 physical=4 "
                 "global_gate=off\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "runtime_page_ready_sync_test failed: "
              << error.what() << '\n';
    return 1;
}
