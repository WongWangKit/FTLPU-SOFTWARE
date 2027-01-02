#include "../../src/runtime/weight_preload.hpp"
#include "ftlpu/software/runtime/c2c_weight_pager.hpp"
#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/software/runtime/nmx2_page.hpp"
#include "ftlpu/software/runtime/weight_page_builder.hpp"
#include "ftlpu/software/runtime/common_overlap.hpp"
#include "ftlpu/software/runtime/planar_input_batch.hpp"

#include "ftlpu/icu/instruction.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ftlpu;
using namespace ftlpu::software::runtime;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

C2cVector make_vector(std::uint8_t base)
{
    C2cVector vector;
    for (std::size_t tile = 0; tile < hw::kTileRows; ++tile)
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane)
            vector.payload[tile][lane] = static_cast<std::uint8_t>(
                base + tile * hw::kLanesPerTile + lane);
    return vector;
}

constexpr auto kTimingHemisphere = Hemisphere::West;
constexpr std::size_t kTimingSlice = hw::kMemSliceColumns - 1;
constexpr std::size_t kTimingBank = 1;
constexpr std::size_t kTimingWindowBegin = 3;
constexpr std::size_t kTimingVectorCount = 2;
constexpr std::size_t kTimingTransferEnd =
    kTimingWindowBegin + kTimingVectorCount;
constexpr std::size_t kTimingTrailingRow = 777;
constexpr std::uint64_t kTimingDdr4Address = 0x4000;
constexpr std::size_t kTimingLaunchEvent = 0x5a5a;
constexpr std::size_t kTimingSyncTag = 1;

std::size_t timing_mem_queue()
{
    return InstructionControlUnit::mem_queue(
        kTimingHemisphere, kTimingSlice, kTimingBank);
}

C2cWeightPage timing_page()
{
    return C2cWeightPage {
        7,
        kTimingBank,
        {C2cWeightSegment {kTimingHemisphere, kTimingSlice, kTimingBank,
            200, 0, kTimingDdr4Address, kTimingVectorCount}},
    };
}

void test_weight_page_partition()
{
    // Seven tiles with a five-tile page. Check the 2+1+1+1 split and
    // the two-tile tail against the existing single-plane byte order.
    BinaryBinding b;
    b.layout = BindingLayout::Nmx2Int8WeightKN;
    b.element_type = BindingElementType::I8;
    b.hemisphere_mask = 2;
    b.slices = {2};
    b.shape = {32, 7 * 32};
    b.byte_size = 7 * 1024;
    b.bank = b.address_stride = 1;
    b.paged_weight = true;
    b.page_count = 2;
    b.instruction_count = b.page_rows = 160;
    b.page_granularity = 32;
    b.page_bank_count = b.page_role_group_count = 1;
    b.page_items_per_slice_group = 5;
    b.page_storage_slices = b.slices;
    b.page_banks = {1, 1};
    b.page_slice_group_bases = {0, 0};
    b.page_base_rows = {0, 0};
    b.page_slice_group_counts = {1, 1};
    b.page_row_counts = {160, 64};
    auto striped = b;
    striped.page_storage_slices = {2, 3, 4, 5};
    striped.page_role_group_count = 4;
    striped.page_items_per_slice_group = 2;
    striped.page_slice_group_counts = {4, 2};
    std::vector<std::uint8_t> data(b.byte_size);
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<std::uint8_t>(i * 17 + i / 1024);
    for (unsigned p : {0u, 1u}) {
        const auto flat = pack_weight_binding_page(b, p, data, {});
        const auto image = pack_weight_binding_page(striped, p, data, {});
        const Nmx2Page page(b.page_row_counts[p], 4);
        require(flat.data == image.data && image.segments.size() == (p ? 2 : 4), "changed payload");
        unsigned row = 0;
        for (unsigned i = 0; i < image.segments.size(); ++i) {
            const auto& s = image.segments[i];
            require(s.slice == 2 + i && s.hemisphere == 1 && !s.base_row && s.byte_offset == row * 32 &&
                    s.vector_count == (!p && !i ? 64 : 32), "wrong split");
            for (unsigned j = 0; j < s.vector_count; j += 32)
                require(page.slice_for(row + j) == i && page.begin(i) == row, "wrong MEM read");
            row += s.vector_count;
        }
        require(row * 32 == image.data.size(), "incomplete page");
    }
    const auto rejects = [&](BinaryBinding malformed) {
        try { (void)pack_weight_binding_page(malformed, 0, data, {}); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    auto bad = striped;
    bad.page_storage_slices.back() = 2;
    require(rejects(bad), "aliased stripe accepted");
    bad = striped;
    bad.page_slice_group_counts[0] = 3;
    require(rejects(bad), "missing stripe accepted");
    bad = striped;
    bad.page_row_counts[0] -= 1;
    require(rejects(bad), "misaligned tile accepted");
    // Split the first logical page into independently consumable windows.
    // The short tail reuses A, after B has consumed the remaining tiles.
    auto ping = striped;
    ping.page_storage_slices = {2,3,4,5,6,7,8,9};
    ping.page_count = 3;
    ping.page_banks = {1,1,1};
    ping.page_base_rows = {0,0,0};
    ping.page_row_counts = {64,96,64};
    ping.page_slice_group_bases = {0,4,0};
    ping.page_slice_group_counts = {2,3,2};
    std::vector<std::uint8_t> packed;
    for (unsigned i = 0; i < 3; ++i) {
        auto part = pack_weight_binding_page(ping, i, data, {});
        require(part.segments.front().slice == (i == 1 ? 6 : 2), "wrong ping-pong slice");
        packed.insert(packed.end(), part.data.begin(), part.data.end());
    }
    auto reference = pack_weight_binding_page(b, 0, data, {}).data;
    auto tail = pack_weight_binding_page(b, 1, data, {}).data;
    reference.insert(reference.end(), tail.begin(), tail.end());
    require(packed == reference, "cold prefix changed the packed bytes");
    bad = ping;
    bad.page_slice_group_bases[1] = 0;
    require(rejects(bad), "missing buffer rotation");
    bad = ping;
    bad.page_storage_slices[4] = 3;
    require(rejects(bad), "overlapping ping-pong groups");
}

void test_parallel_weight_preloads()
{
    if (!AxiProfile::distributed || !hw::config::kDdrBankTiming ||
        hw::kPhysicalVectorBytes != 32 || hw::kC2cStreamsPerDirection != 8 ||
        hw::kMemSliceColumns < 10 || hw::kSramDepthRows < 8192)
        return;

    test_weight_page_partition();
    // Target and lifetime guards, independent of any model or binding name.
    WeightPrefetchPlan a, b;
    a.pre_execution = b.pre_execution = true;
    auto x = timing_page(), y = x;
    auto pairable = [&] { return can_pair_weight_preloads(a, x, b, y, 8); };
    y.segments[0].base_row += 32;
    require(!pairable(), "same MEM queue must stay ordered even for disjoint rows");
    --y.segments[0].slice;
    require(pairable(), "independent preloads cannot share one image");
    require(!can_pair_weight_preloads(a, x, b, y, 1), "one port accepted two lanes");
    ++b.release_cycle;
    require(!pairable(), "different consumer lifetimes paired");
    --b.release_cycle;
    b.pre_execution = false;
    require(!pairable(), "in-program page entered standalone DMA");
    b.pre_execution = true;
    y.segments[0].row_index.row_limit = 1;
    require(!pairable(), "indexed load entered paired DMA");
    x.segments.assign(4, timing_page().segments.front());
    y = x;
    for (unsigned i = 0; i < 4; ++i) {
        x.segments[i].slice = static_cast<std::uint16_t>(i);
        y.segments[i].slice = static_cast<std::uint16_t>(4 + i);
    }
    require(pairable() && !can_pair_weight_preloads(a, x, b, y, 7), "wrong striped lane budget");
    y.segments.back().slice = 1;
    require(!pairable(), "non-leading queue alias accepted");

    BinaryProgram program;
    a.regions.push_back({1, 2, 3, 0, 7680, false});
    a.bytes[1] = 7680 * hw::kPhysicalVectorBytes;
    std::vector<WeightPrefetchPlan> plans{a};
    schedule_weight_prefetches(program, plans);
    require(plans.front().pre_execution && plans.front().transfer_end_cycle ==
                7680 + hw::kMemEastBoundaryStreamRegisterColumn + hw::kTileRows + 1,
            "single target was costed at full fabric width");

    // Same total payload for all lane counts. Include the first descriptor,
    // every MEM commit and the final drain, with no host SRAM initialization.
    constexpr std::size_t total = 7680;
    constexpr auto side = Hemisphere::West;
    constexpr auto bytes = total * hw::kPhysicalVectorBytes;
    for (std::size_t lanes : {1, 2, 3, 4, 8}) {
        const auto rows = total / lanes;
        auto system = std::make_unique<C2cDmaSystem>();
        auto& ddr = system->ddr4();
        C2cWeightPager pager(*system);
        C2cWeightPage page{0, 1};
        const auto payload = [](std::size_t i) {
            auto result = make_vector(static_cast<std::uint8_t>(i * 19));
            result.payload[0][0] = static_cast<std::uint8_t>(i >> 8);
            return result;
        };
        for (std::size_t lane = 0; lane < lanes; ++lane) {
            const auto base = lane * rows * hw::kPhysicalVectorBytes;
            page.segments.push_back({side, static_cast<std::uint16_t>(lane), 1, 0,
                static_cast<std::uint16_t>(lane), base, static_cast<std::uint32_t>(rows)});
            for (std::size_t r = 0; r < rows; ++r)
                ddr.initialize_vector(base + r * hw::kPhysicalVectorBytes, payload(lane * rows + r));
        }
        pager.enqueue(page);
        const auto& streams = pager.stats().rx_streams[hemisphere_index(side)];
        require(streams.size() == lanes, "wrong active D port count");
        std::size_t ticks = 0, concurrent = 0, peak = 0;
        std::array<std::size_t, 8> writes{}, first{}, last{};
        std::size_t tight = 0;
        while (!pager.ready() || !system->can_load_program()) {
            require(++ticks < 16 * total, "parallel load timed out");
            pager.tick();
#if FTLPU_DETAILED_DMA
            tight += ddr.available() < AxiProfile::burst;
#endif
            std::size_t issued = 0;
            for (std::size_t lane = 0; lane < lanes; ++lane) {
                const auto q = InstructionControlUnit::mem_queue(side, lane, 1);
                const auto count = system->chip().icu().mem_iq(q).synchronized_issued_count();
                require(count == writes[lane] || count == writes[lane] + 1, "MEM write rate");
                if (count != writes[lane]) {
                    if (!writes[lane]) first[lane] = ticks;
                    last[lane] = ticks;
                }
                issued += count - writes[lane];
                writes[lane] = count;
            }
            concurrent += issued > 1;
            peak = std::max(peak, issued);
        }
        require(ddr.read_bytes_transferred() == bytes && pager.stats().bytes == bytes,
                "DDR payload size mismatch");
        require(lanes == 1 || concurrent > 0, "independent MEM writes serialized");
        for (std::size_t lane = 0; lane < lanes; ++lane) {
            require(streams[lane] == AxiProfile::data_sr(lane) && writes[lane] == rows,
                    "bad route or MEM count");
            for (std::size_t r = 0; r < rows; ++r) {
                const auto expected = payload(lane * rows + r);
                for (std::size_t t = 0; t < hw::kTileRows; ++t)
                    for (std::size_t j = 0; j < hw::kLanesPerTile; ++j)
                        require(system->chip().read_mem_sram_lane_byte(side, lane, 1, t, r, j)
                                    == expected.payload[t][j], "bad data in destination SRAM");
            }
        }
        const double rate = double(bytes) * ddr.config().lpu_clock_hz / ticks;
        std::cout << "West lanes=" << lanes << " bytes=" << bytes << " cycles=" << ticks
                  << " GB/s=" << rate / 1e9 << " DDR%=" << 100 * rate / ddr.config().peak_bandwidth_bytes_per_second
                  << " concurrent_writes_cycles=" << concurrent << " peak_writes=" << peak
                  << " below_burst_capacity=" << tight << " first-last=";
        for (std::size_t lane = 0; lane < lanes; ++lane)
            std::cout << (lane ? "," : "") << first[lane] << '-' << last[lane];
        std::cout << '\n';
        pager.retire();
    }
}

BinaryProgram common_paging_program()
{
    BinaryProgram program;
    program.common_barrier_protocol = true;
    program.max_cycle = 2048;
    BinaryBinding binding;
    binding.index = 0;
    binding.paged_weight = true;
    binding.page_count = 2;
    binding.bank = kTimingBank;
    binding.page_banks = {kTimingBank, kTimingBank};
    binding.page_slice_group_bases = {0, 0};
    binding.page_slice_group_counts = {1, 1};
    binding.page_base_rows = {0, 16};
    binding.page_row_counts = {16, 16};
    program.bindings.push_back(binding);
    program.weight_page_uses = {
        {0, 0, kTimingBank, 512, 1024, true},
        {0, 1, kTimingBank, 512, 1024, true},
        {0, 0, kTimingBank, 1536, 2048, true}};
    program.timelines = {
        {"c2c.window.binding:0.page:0", 100, 512},
        {"c2c.window.binding:0.page:1", 100, 512},
        {"c2c.window.binding:0.page:0", 1100, 1536}};
    const auto encoded = isa::encode_mem_instruction(
        MemInstruction::Read(200, StreamId::East(0)));
    QueueCommand read;
    read.command = static_cast<isa::EncodedIcuCommand>(isa::IcuCommandOpcode::Instruction);
    read.instruction_kind = InstructionKind::Mem;
    read.word_count = 2;
    read.words[0] = static_cast<std::uint32_t>(encoded);
    read.words[1] = static_cast<std::uint32_t>(encoded >> 32);
    QueueProgram macro {QueueKind::Mem, timing_mem_queue(),
        {encode_macro_schedule_command(read,
            IcuMacroSchedule {0, 1, 1, 0, 3, 1024, 1,
                IcuInductionTarget::MemAddress})}};
    macro.requires_raw_macro = true;
    program.queues.push_back(std::move(macro));
    program.address_relocations.push_back({0, BindingAccess::Input, QueueKind::Mem,
        static_cast<std::uint16_t>(timing_mem_queue()), 0});
    const auto nativeQueue = InstructionControlUnit::mem_queue(Hemisphere::East, 0, 0);
    IcuProgram extra;
    extra.emit_mem(544,0,MemInstruction::Read(50,StreamId::East(1)));
    // A second physical queue is unrelated to the paged-weight region.
    auto extraQueues=extra.encode_queues();
    for(auto& q:extraQueues) if(!q.commands.empty()) program.queues.push_back(std::move(q));
    return program;
}

void test_planar_input_batch()
{
    ExecutableHardwareConfig hardware;
    constexpr auto bytes = hw::kPhysicalVectorBytes;
    const auto image = [](std::uint16_t side, std::uint16_t slice, std::uint32_t row,
                          std::uint8_t value) {
        PackedWeightImage data;
        data.data.assign(hw::kPhysicalVectorBytes, value);
        data.segments.push_back({0, side, slice, row, 1});
        return data;
    };
    const auto routes = encodableC2cRoutes(hw::kC2cStreamsPerDirection);
    require(routes && !encodableC2cRoutes(0) && encodableC2cRoutes(1)==1,
            "endpoint route count ignored configured width");
    if (routes < hardware.slices_per_hemisphere && routes < hardware.c2c_streams_per_direction) {
        std::vector<PackedWeightImage> wide;
        for (std::size_t i=0; i<=routes; ++i)
            wide.push_back(image(0, static_cast<std::uint16_t>(i), 0, 1));
        require(!plan_planar_input_batch(wide, 0, hardware, 0),
                "batch assigned an unencodable C2C endpoint");
        const auto waves = plan_planar_input_batch(wide, 0, hardware, 0, true);
        require(waves && waves->pages.size()==2 && waves->pages[0].segments.size()==routes &&
                waves->pages[1].segments.size()==1 && waves->fragments.size()==wide.size(),
                "excess input did not start a fresh RX page");
        auto gaps = wide;
        gaps.push_back(image(0,0,3,1));
        gaps.push_back(image(1,0,0,1));
        const auto holes = plan_planar_input_batch(gaps, 0, hardware, 0, true);
        require(holes && holes->pages.size()==3 && holes->pages[0].segments.size()==routes+1 &&
                holes->pages[1].segments.size()==1 && holes->pages[2].segments.size()==1,
                "next RX wave collided with a sparse queue");
        gaps.push_back(image(0,0,3,1));
        require(!plan_planar_input_batch(gaps,0,hardware,0,true), "waves accepted aliasing rows");
        C2cWeightPage single;
        single.bank = 0;
        require(configure_host_input_routes(single, hardware.c2c_streams_per_direction) == routes,
                "standalone input route count changed");
        for (std::size_t i = 0; i <= routes; ++i)
            single.segments.push_back({Hemisphere::East, static_cast<std::uint16_t>(i),
                0, 0, 0, i * bytes, 1});
        const auto lowered = lower_c2c_weight_page_to_icu(single, SystemHardwareConfiguration{});
        require(lowered.segments.size() == routes + 1, "standalone input dropped a queue");
        std::array<bool, hw::kC2cStreamsPerDirection> seen{};
        for (const auto& segment : lowered.segments) {
            const auto rx = C2cIcuPacketCodec::decode_rx(segment.rx);
            require(rx.lane < routes && rx.fabric_stream ==
                        hw::kWestStreams - hardware.c2c_streams_per_direction + rx.lane,
                    "standalone input assigned invalid RX lane or moved the SR base");
            seen[rx.lane] = true;
        }
        require(std::count(seen.begin(), seen.end(), true) == routes,
                "standalone input lost usable RX lanes");
        wide.pop_back();
        const auto full = plan_planar_input_batch(wide, 0, hardware, 0);
        require(full && full->pages.size()==1 && full->pages.front().segments.size()==routes,
                "last encodable endpoint should be usable");
    }
    constexpr std::uint32_t longRun = hw::config::kDmaFifoDepthVectors + 1;
    if (routes > 1 && routes < hardware.slices_per_hemisphere &&
        hardware.sram_depth_rows >= std::max(5u, longRun) && hardware.hemispheres == 2) {
        // A short, sparse queue precedes the last long transfer. No bytes
        // or SRAM rows may move when the long endpoints now run together.
        std::vector<PackedWeightImage> skewed;
        for (std::uint16_t side = 0; side < 2; ++side) {
            skewed.push_back(image(side, 0, 0, 1));
            skewed.push_back(image(side, 0, 4, 2));
            for (std::uint16_t i = 1; i <= routes; ++i) {
                auto data = image(side, i, 0, 3);
                data.data.resize(longRun * bytes, 3);
                data.segments.front().vector_count = longRun;
                skewed.push_back(std::move(data));
            }
        }
        const auto initial = plan_planar_input_batch(skewed, 0, hardware, bytes, true);
        const auto packed = plan_planar_input_batch(skewed, 0, hardware, bytes, true, true);
        require(initial && packed && initial->pages.size() == 3 && packed->pages.size() == 3 &&
                packed->bytes == initial->bytes && packed->fragments.size() == skewed.size(),
                "input packing changed the DDR payload");
        for (std::size_t i = 0; i < skewed.size(); ++i)
            require(packed->fragments[i].data() == initial->fragments[i].data() &&
                    packed->fragments[i].size() == initial->fragments[i].size(),
                    "input packing reordered DDR");
        require(packed->pages[0].segments.size() == 2 * routes &&
                packed->pages[1].segments.size() == 2 && packed->pages[2].segments.size() == 2,
                "long input queues did not share the first wave");
        for (std::size_t w = 0; w < packed->pages.size(); ++w) {
            std::array<std::size_t, hw::kHemispheres> nextLane{};
            for (const auto& s : packed->pages[w].segments) {
                const auto side = static_cast<std::size_t>(s.hemisphere);
                const auto lane = nextLane[side]++;
                const auto offset = w == 0 ? 2 + longRun * lane : w - 1;
                require(s.stream == lane && s.slice == (w == 0 ? lane + 1 : 0) && !s.bank &&
                        s.base_row == (w == 2 ? 4u : 0u) && s.vector_count == (w == 0 ? longRun : 1u) &&
                        s.ddr4_address == bytes * (1 + side * (2 + longRun * routes) + offset),
                        "packed input lane, queue or address changed");
            }
        }
        if (longRun > 2) {
            auto shortRuns = skewed;
            for (auto& item : shortRuns)
                if (item.segments.front().vector_count > 1) item.segments.front().vector_count = 2;
            const auto shortBatch = plan_planar_input_batch(shortRuns, 0, hardware, bytes, true, true);
            require(shortBatch && !shortBatch->pages.front().segments.front().slice,
                    "an equal number of credit rounds reordered short transfers");
        }
        skewed.push_back(image(0, 0, 4, 0));
        require(!plan_planar_input_batch(skewed, 0, hardware, bytes, true, true),
                "balanced waves accepted a conflicting target");
    }
    // Out of row order, two hemispheres and a hole that must not be written.
    std::vector inputs{image(0, 0, 11, 1), image(1, 0, 10, 2),
                       image(0, 0, 10, 3), image(0, 0, 14, 4), image(0, 1, 11, 5)};
    const auto batch = plan_planar_input_batch(inputs, 0, hardware, 4*bytes);
    require(batch && batch->pages.size() == 2 && batch->bytes == 5*bytes,
            "input batching changed the number of physical bytes");
    const auto& main = batch->pages.front().segments;
    require(main.size() == 3 && main.front().base_row == 10 &&
            main.front().vector_count == 2 && main.front().ddr4_address == 4*bytes &&
            batch->fragments[0][0] == 3 && batch->fragments[1][0] == 1 &&
            main[1].ddr4_address == 7*bytes && main[2].hemisphere == Hemisphere::West,
            "input batching lost payload order or physical destinations");
    const auto& tail = batch->pages.back().segments;
    require(tail.size() == 1 && tail.front().base_row == 14 && tail.front().vector_count == 1 &&
            tail.front().ddr4_address == 6*bytes, "batch filled a hole in live SRAM");
    const auto limit = std::numeric_limits<std::uint64_t>::max();
    bool rejected = false;
    try {
        (void)plan_planar_input_batch(inputs, 0, hardware, limit - (5 * bytes - 1));
    } catch (const std::overflow_error&) { rejected = true; }
    require(rejected, "overflow in batch must not silently select the standalone path");
    rejected = false;
    try {
        (void)checked_c2c_image_end(limit - (bytes - 1), inputs.front().segments);
    } catch (const std::overflow_error&) { rejected = true; }
    require(rejected && checked_c2c_image_end(limit - bytes, inputs.front().segments) == limit,
            "standalone next free address wrapped or legal range rejected");
    hardware.c2c_streams_per_direction = 1;
    require(!plan_planar_input_batch(inputs, 0, hardware, 0), "batch exceeded C2C lane count");
    hardware.c2c_streams_per_direction = hw::kC2cStreamsPerDirection;
    inputs.push_back(image(0, 0, 10, 6));
    require(!plan_planar_input_batch(inputs, 0, hardware, 0), "batch reordered aliasing writes");
}

void test_distributed_data_routes()
{
    if constexpr (!AxiProfile::distributed) return;
    auto page = timing_page();
    const SystemHardwareConfiguration hardware{};
    // A single lease on a noncontiguous SR must use its real port even
    // when it is the only entry (slot zero) in the selected lease.
    for (std::size_t lane = 0; lane < hardware.c2c_streams_per_direction; ++lane) {
        const auto sr = AxiProfile::data_sr(lane);
        page.fabric_streams = {static_cast<std::uint16_t>(sr)};
        const auto linked = lower_c2c_weight_page_to_icu(page, hardware);
        const auto &segment = linked.segments.at(0);
        const auto rx = C2cIcuPacketCodec::decode_rx(segment.rx);
        const auto dma = C2cIcuPacketCodec::decode_dma(segment.dma);
        require(rx.fabric_stream == sr && rx.lane == lane && dma.lane == lane,
                "sparse West SR lease was renumbered as a DMA lane");
    }
    const auto rejected = [&](const C2cWeightPage& bad) {
        try { (void)lower_c2c_weight_page_to_icu(bad, hardware); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    page.fabric_streams = {static_cast<std::uint16_t>(AxiProfile::peer_sr(0))};
    require(rejected(page), "DDR page borrowed a dedicated Peer route");
    page.fabric_streams.clear();
    page.segments.front().ddr4_address++;
    require(rejected(page), "misaligned D address reached the DMA queue");
    page.segments.front().ddr4_address--;
    page.segments.front().ddr_vector_stride++;
    require(rejected(page), "misaligned D stride reached the DMA queue");
}

void test_native_overlap_prefix()
{
    auto program = common_paging_program();
    MxmProgramImage image;
    image.rows = 2;
    image.program.runs.push_back({MxmStream::Compute, 513, 1, 400, 0, 0, true, false});
    program.native_compute_images.push_back({NativeComputeImage::Kind::Mxm, 0,
        encode_mxm_program_image(image)});
    require(first_native_issue(program) == 512, "NMX2 first edge is one based");
    require(!native_prefix_covers_pages(program), "late repeated page enabled program-wide overlap");
    program.weight_page_uses.pop_back();
    require(native_prefix_covers_pages(program), "safe native prefix not selected");
    const CommonOverlapCalendar calendar(program);
    const std::array<std::size_t, 1> queues{timing_mem_queue()};
    const auto lease = calendar.select(512, 0, queues);
    require(lease.launch > 0 && lease.launch < 512, "native prefix lost MEM port reservation");
    calendar.validate(lease.launch, 512, queues, lease.streams);
    const auto rejects = [](auto action) {
        try { action(); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    require(rejects([&]{ calendar.validate(0, 512, queues, lease.streams); }),
        "native prefix accepted MEM contention");
    require(rejects([&]{ (void)calendar.select(513, 0, queues); }),
        "overlap planner crossed first NMX2 admission");
    require(rejects([&]{ calendar.validate(513, 513, queues, lease.streams); }),
        "loader accepted forged native stop even with launch equal to stop");

    // A terminal fence after the final MXM run may borrow only routes
    // that are disjoint from the full native phase (result W16..W19).
    auto producer = program;
    producer.queues.clear();
    producer.address_relocations.clear();
    const CommonOverlapCalendar terminal(producer);
    const auto end = static_cast<std::uint32_t>(producer.max_cycle - 1);
    const auto spare = terminal.select(end, 0, queues);
    require(spare.launch == 0, "terminal MXM lease lost unused SR routes");
    terminal.validate(0, end, queues, spare.streams);
    const std::array<std::uint16_t,1> result{AxiProfile::distributed ? 18u : 16u};
    require(rejects([&]{ terminal.validate(0, end, queues, result); }),
        "terminal transport overwrote an MXM result");
    require(rejects([&]{ terminal.validate(0, end - 1, queues, spare.streams); }),
        "early stop was mistaken for a terminal fence");

    auto multi = common_paging_program();
    auto later = image;
    later.program.runs.push_back({MxmStream::Compute, 1601, 1, 1, 0});
    multi.native_compute_images.push_back({NativeComputeImage::Kind::Mxm, 0,
        encode_mxm_program_image(later)});
    require(!native_prefix_covers_pages(multi) && native_page_overlap_supported(multi),
        "drained multi-page NMX2 program did not qualify");
    const CommonOverlapCalendar interior(multi);
    const auto refill = interior.select(1536, 1024, queues);
    require(refill.launch >= 1024 && refill.launch < 1536,
        "internal page ignored previous use or serialized the whole transfer");
    interior.validate(refill.launch, 1536, queues, refill.streams);
    require(rejects([&]{ interior.validate(refill.launch, 1536, queues, result); }),
        "internal page borrowed an active result stream");
    require(rejects([&]{ (void)interior.select(1535, 1024, queues); }),
        "accepted an undeclared stop between MXM panels");
    auto crossed = multi;
    crossed.timelines.back().start_cycle = 520;
    crossed.timelines.back().end_cycle = 800;
    require(!native_page_overlap_supported(crossed),
        "a gap inside a repeated NMX2 descriptor was treated as drained");
    require(rejects([&]{ (void)CommonOverlapCalendar(crossed).select(800, 0, queues); }),
        "loader trusted a forged stop in an NMX2 repeat gap");
    auto shortGuard = multi;
    shortGuard.timelines.back().start_cycle = 1535;
    require(!native_page_overlap_supported(shortGuard), "short ingress guard accepted");

    VxmCommand command;
    command.resident.config.active[0] = command.resident.config.active[1] = true;
    command.resident.config.words[0] = (1u << 3) | (1u << 5);
    command.resident.config.words[1] = 1u | (3u << 3);
    command.immediate[0] = 0x3c00;
    command.resident.count = 2;
    command.resident.interval = 4;
    program.native_compute_images.push_back({NativeComputeImage::Kind::Vxm, 0,
        encode_vxm_program_image(VxmProgram{{{320, command, true}}}, 3)});
    require(first_native_issue(program) == 320 && !native_prefix_covers_pages(program),
        "earlier zero-based NVX3 admission did not constrain the mixed program");
    require(!native_page_overlap_supported(program), "mixed program borrowed an unproved NVX3 tail");
    std::uint64_t vxmLast = 0;
    visit_native_issue_windows(program, [&](const char* name, auto, auto, auto last) {
        if (std::string(name) == "NVX3-local") vxmLast = last;
    });
    require(vxmLast == 340, "NVX3 per-token repeat interval lost");
    const CommonOverlapCalendar mixed(program);
    mixed.validate(lease.launch, 320, queues, lease.streams);
    require(rejects([&]{ mixed.validate(lease.launch, 512, queues, lease.streams); }),
        "an encoded repeat interval does not prove resident drain");

    // Both MXM panels precede this vector suffix. Repeated page 0 must
    // still use the later ingress window and keep the result SR reserved.
    auto suffix = multi;
    suffix.native_compute_images.push_back({NativeComputeImage::Kind::Vxm, 0,
        encode_vxm_program_image(VxmProgram{{{1728, command, true}}}, 3)});
    require(!native_prefix_covers_pages(suffix) && native_page_overlap_supported(suffix),
        "a later NVX3 command prevented a drained NMX2 page lease");
    const CommonOverlapCalendar prefix(suffix);
    const auto mixed_refill = prefix.select(1536, 1024, queues);
    require(mixed_refill.launch == refill.launch && mixed_refill.streams == refill.streams,
        "a later NVX3 command changed the prefix lease");
    prefix.validate(mixed_refill.launch, 1536, queues, mixed_refill.streams);
    require(rejects([&]{ prefix.validate(mixed_refill.launch, 1536, queues, result); }),
        "mixed prefix transport borrowed an MXM result");
    require(rejects([&]{ (void)prefix.select(end, 0, queues); }),
        "inferred a terminal fence from a backpressured NVX3 tail");
    // Preserve the original inclusive boundary for a page that is ready
    // before *any* native instruction is issued. Only new interior stops
    // require the stricter pre-NVX3 proof.
    auto boundary = program;
    boundary.native_compute_images.back().words =
        encode_vxm_program_image(VxmProgram{{{512, command, true}}}, 3);
    require(native_prefix_covers_pages(boundary) && native_page_overlap_supported(boundary),
        "native admission boundary changed for a prefix-only transfer");
    auto at_stop = suffix;
    at_stop.native_compute_images.back().words =
        encode_vxm_program_image(VxmProgram{{{1536, command, true}}}, 3);
    require(!native_page_overlap_supported(at_stop),
        "NVX3 admission coincident with the final rendezvous was accepted");
    require(rejects([&]{ (void)CommonOverlapCalendar(at_stop).select(1536, 1024, queues); }),
        "mixed calendar ignored the first NVX3 command");
    // Same-C uses on both hemispheres. The first interval contains an
    // untimed vector epoch. The second may borrow only non-MXM ports.
    auto alternating = suffix;
    alternating.native_compute_images.back().words =
        encode_vxm_program_image(VxmProgram{{{320, command, true}}}, 3);
    const auto cuts = mixed_page_floors(alternating);
    require(native_page_overlap_supported(alternating) && cuts.size() == 2 &&
            cuts.at(512) == 512 && cuts.at(1536) == 513,
            "mixed page floors lost the serial epoch or the actual restart");
    const std::array<std::size_t, 2> both{
        InstructionControlUnit::mem_queue(Hemisphere::East, 0, 0),
        InstructionControlUnit::mem_queue(Hemisphere::West, 0, 0)};
    const CommonOverlapCalendar alternatingCalendar(alternating);
    const auto serial = alternatingCalendar.select(512, 0, both);
    require(serial.launch == 512, "untimed NVX3 borrowed a stream before C");
    alternatingCalendar.validate(512, 512, both, serial.streams);
    require(rejects([&]{ alternatingCalendar.validate(511, 512, both, serial.streams); }),
        "loader admitted a forged early launch across NVX3");
    const auto resumed = alternatingCalendar.select(1536, 0, both);
    require(resumed.launch > 512 && resumed.launch < 1536, "did not resume after the serial stop");
    alternatingCalendar.validate(resumed.launch, 1536, both, resumed.streams);
    require(rejects([&]{ alternatingCalendar.validate(512, 1536, both, resumed.streams); }),
        "transport launched before the preceding stop retired");
    require(rejects([&]{ alternatingCalendar.validate(resumed.launch, 1536, both, result); }),
        "resumed transport reused a reserved NMX2 result");
    require(rejects([&]{ alternatingCalendar.validate(1535, 1535, both, serial.streams); }),
        "serial fallback used an undeclared stop");
    // Retain the real macro read at tick 1024 on each physical side.
    // An otherwise valid resumed lease must still wait for the last tile.
    auto bilateral = alternating;
    auto eastRead = bilateral.queues.front();
    eastRead.index = static_cast<decltype(eastRead.index)>(
        InstructionControlUnit::mem_queue(Hemisphere::East, kTimingSlice, kTimingBank));
    bilateral.queues.push_back(eastRead);
    const CommonOverlapCalendar sides(bilateral);
    for (const auto side : {Hemisphere::East, Hemisphere::West}) {
        const std::array<std::size_t,1> port{
            InstructionControlUnit::mem_queue(side, kTimingSlice, kTimingBank)};
        const auto afterRead = sides.select(1536, 0, port);
        require(afterRead.launch > 1024 && afterRead.launch < 1536,
                "resumed mixed launch missed a physical MEM queue");
        require(rejects([&]{ sides.validate(1024, 1536, port, afterRead.streams); }),
                "mixed launch overwrote an east or west computation read");
    }
    auto gap = alternating;
    gap.timelines.back().end_cycle = 800;
    gap.timelines.back().start_cycle = 520;
    require(!native_page_overlap_supported(gap), "mixed lease split a repeated MXM descriptor");
    auto vxgap = alternating;
    vxgap.native_compute_images.back().words =
        encode_vxm_program_image(VxmProgram{{{500, command, true}}}, 3);
    require(!native_page_overlap_supported(vxgap), "serial stop split a repeated NVX3 descriptor");
    auto preload = alternating;
    preload.weight_page_uses[0].runtime_prefetch = false;
    require(!native_page_overlap_supported(preload), "startup load was mistaken for an executed barrier");
    auto late_use = suffix;
    late_use.weight_page_uses.back().ready_cycle = 1730;
    require(!native_page_overlap_supported(late_use),
        "consumer beyond NVX3 admission reused an earlier ingress window");
    crossed.native_compute_images.push_back(suffix.native_compute_images.back());
    require(!native_page_overlap_supported(crossed),
        "NVX3 suffix masked an NMX2 descriptor crossing the stop");
}

void test_common_paging_linker()
{
    auto system = std::make_unique<C2cDmaSystem>();
    auto program = common_paging_program();
    C2cWeightPager pager(*system);
    pager.begin_schedule(program);
    const std::array<std::size_t, 1> first {0}, second {1}, repeat {2};
    const auto firstFence = pager.schedule(program, timing_page(), 100, 200, 512,
        0x11000, 0x31000, 100, first);
    auto otherPage = timing_page();
    otherPage.segments.front().base_row += 16;
    static_cast<void>(pager.schedule(program, otherPage, 100, 200, 512,
        0x11001, 0x31001, 100, second));
    static_cast<void>(pager.schedule(program, timing_page(), 1100, 1200, 1536,
        0x11002, 0x31002, 1100, repeat));
    const auto aliases = pager.coalesce_page_ready_events();
    pager.finalize_schedule(program);
    require(firstFence.transport_queue && firstFence.scheduled_start_cycle == 512
            && firstFence.scheduled_end_cycle == 512,
        "common paging consumed logical computation time for its transport");
    require(program.barriers.size() == 2 && program.barriers[0].stop_cycle == 512
            && program.barriers[1].stop_cycle == 1536,
        "common pager lost logical stops or repeated page instances");
    require(program.barrier_events.size() == 2
            && program.barrier_events[0].page_use_indices == std::vector<std::uint32_t>({0, 1})
            && program.barrier_events[1].page_use_indices == std::vector<std::uint32_t>({2}),
        "same-cycle dependencies were not merged as exact all-of instances");
    require(std::ranges::find(aliases, std::pair<std::size_t, std::size_t> {0x31001, 0x31000}) != aliases.end(),
        "same-cycle event alias was not exported to the runtime");
    require(program.queues.front().requires_raw_macro
            && program.queues.front().commands.size() == 1
            && decode_macro_schedule_command(program.queues.front().commands.front()).outer_count == 3,
        "common paging split or converted a Macro crossing multiple stops");
    require(program.transport_queues.size() == 1
            && program.transport_queues.front().commands.size() == 6
            && pager.page_ready_releases(0x31000).empty(),
        "common paging did not use independent MEM control or retained queue phase offsets");

    const auto rejected = [&](BinaryProgram bad, std::size_t earliest, const char* message) {
        C2cWeightPager invalid(*system);
        invalid.begin_schedule(bad);
        bool failed = false;
        try {
            static_cast<void>(invalid.schedule(bad, timing_page(), 100, 200, 512,
                0x11000, 0x31000, earliest, first));
            invalid.finalize_schedule(bad);
        } catch (const std::logic_error&) { failed = true; }
        require(failed, message);
    };
    auto relinked = program;
    C2cWeightPager relinker(*system);
    relinker.begin_schedule(relinked);
    require(relinked.barriers.empty() && relinked.barrier_events.empty()
            && relinked.transport_queues.empty()
            && std::ranges::all_of(relinked.weight_page_uses, [](const auto& use) {
                return use.transport_launch_event_id == 0;
            }), "common relink retained stale barriers or transport instances");
    // Exercise the actual common linker on both target geometries. The
    // weight page is eligible before admission, even at the exact boundary.
    auto prefix = common_paging_program();
    prefix.weight_page_uses.resize(1);
    MxmProgramImage prefixImage;
    prefixImage.program.runs.push_back({MxmStream::Compute, 513, 1, 1, 0});
    prefix.native_compute_images.push_back({NativeComputeImage::Kind::Mxm, 0,
        encode_mxm_program_image(prefixImage)});
    prefix.transport_overlap_protocol = native_prefix_covers_pages(prefix);
    C2cWeightPager early(*system);
    early.begin_schedule(prefix);
    static_cast<void>(early.schedule(prefix, timing_page(), 100, 200, 512,
        0x11000, 0x31000, 100, first));
    early.finalize_schedule(prefix);
    require(prefix.transport_overlap_protocol && prefix.barriers.size() == 1
            && prefix.barriers.front().stop_cycle == 512
            && prefix.weight_page_uses.front().transport_launch_cycle == 100,
        "native prefix link lost the early transfer or moved the consumer fence");

    // Exercise the real linker, including repeated binding/page resolution
    // and the release floor on the second use. NVX3 starts after both stops.
    auto paired = common_paging_program();
    auto panels = prefixImage;
    panels.program.runs.push_back({MxmStream::Compute, 1601, 1, 1, 0});
    paired.native_compute_images.push_back({NativeComputeImage::Kind::Mxm, 0,
        encode_mxm_program_image(panels)});
    VxmCommand tail;
    tail.resident.config.active[0] = tail.resident.config.active[1] = true;
    tail.resident.config.words[0] = (1u << 3) | (1u << 5);
    tail.resident.config.words[1] = 1u | (3u << 3);
    tail.immediate[0] = 0x3c00;
    tail.resident.count = 2;
    tail.resident.interval = 4;
    paired.native_compute_images.push_back({NativeComputeImage::Kind::Vxm, 0,
        encode_vxm_program_image(VxmProgram{{{1728, tail, true}}}, 3)});
    paired.transport_overlap_protocol = native_page_overlap_supported(paired);
    require(paired.transport_overlap_protocol, "mixed prefix overlap not selected");
    C2cWeightPager mixed_linker(*system);
    mixed_linker.begin_schedule(paired);
    static_cast<void>(mixed_linker.schedule(paired, timing_page(), 100, 200, 512,
        0x11000, 0x31000, 100, first));
    static_cast<void>(mixed_linker.schedule(paired, otherPage, 100, 200, 512,
        0x11001, 0x31001, 100, second));
    static_cast<void>(mixed_linker.schedule(paired, timing_page(), 1100, 1200, 1536,
        0x11002, 0x31002, 1100, repeat));
    static_cast<void>(mixed_linker.coalesce_page_ready_events());
    mixed_linker.finalize_schedule(paired);
    const auto launch = paired.weight_page_uses[2].transport_launch_cycle;
    require(paired.barriers.size() == 2 && paired.barriers[0].stop_cycle == 512
            && paired.barriers[1].stop_cycle == 1536 && launch >= 1100 && launch < 1536,
        "mixed page link lost the release boundary or serialized the second lease");

    auto alternated = common_paging_program();
    alternated.native_compute_images.push_back(paired.native_compute_images.front());
    alternated.native_compute_images.push_back({NativeComputeImage::Kind::Vxm, 0,
        encode_vxm_program_image(VxmProgram{{{320, tail, true}}}, 3)});
    alternated.transport_overlap_protocol = native_page_overlap_supported(alternated);
    C2cWeightPager alternating_linker(*system);
    alternating_linker.begin_schedule(alternated);
    static_cast<void>(alternating_linker.schedule(alternated, timing_page(), 100, 200, 512,
        0x11000, 0x31000, 100, first));
    static_cast<void>(alternating_linker.schedule(alternated, otherPage, 100, 200, 512,
        0x11001, 0x31001, 100, second));
    static_cast<void>(alternating_linker.schedule(alternated, timing_page(), 1100, 1200, 1536,
        0x11002, 0x31002, 1100, repeat));
    static_cast<void>(alternating_linker.coalesce_page_ready_events());
    alternating_linker.finalize_schedule(alternated);
    require(alternated.transport_overlap_protocol && alternated.barriers.size() == 2 &&
            alternated.weight_page_uses[0].transport_launch_cycle == 512 &&
            alternated.weight_page_uses[1].transport_launch_cycle == 512 &&
            alternated.weight_page_uses[2].transport_launch_cycle >= 1100 &&
            alternated.weight_page_uses[2].transport_launch_cycle < 1536,
            "mixed real linker failed to restart after same-C completion");
    const CommonOverlapCalendar linkedCalendar(alternated);
    auto rejectBinding = [&](BinaryProgram bad) {
        try { linkedCalendar.validate_mixed_bindings(bad); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    auto badCut = alternated;
    badCut.barriers.front().stop_cycle--;
    require(rejectBinding(badCut), "shifted mixed ingress accepted");
    auto missingCut = alternated;
    missingCut.barriers.erase(missingCut.barriers.begin());
    missingCut.barrier_events.erase(missingCut.barrier_events.begin());
    require(rejectBinding(missingCut), "uncertified restart without the previous barrier");
    auto badUse = alternated;
    std::swap(badUse.barrier_events.front().page_use_indices.front(),
              badUse.barrier_events.back().page_use_indices.front());
    require(rejectBinding(badUse), "swapped repeated page instances accepted");

    auto missing = common_paging_program();
    missing.timelines.clear();
    rejected(std::move(missing), 100, "common paging accepted an unproved ingress candidate");
    auto active = common_paging_program();
    auto schedule = decode_macro_schedule_command(active.queues.front().commands.front());
    schedule.start_cycle = 500;
    auto instruction = active.queues.front().commands.front();
    instruction.command = static_cast<isa::EncodedIcuCommand>(isa::IcuCommandOpcode::Instruction);
    instruction.extension_words.clear();
    active.queues.front().commands.front() = encode_macro_schedule_command(instruction, schedule);
    rejected(std::move(active), 100, "common paging accepted an in-flight producer in the drain window");
    // The second token issues at 500 even though the run starts well
    // before the guard. The native image has no legacy MXM queue PCs.
    auto native = common_paging_program();
    MxmProgramImage image;
    image.rows = 2;
    image.program.runs.push_back({MxmStream::Compute, 100, 1, 400, 0, 0, true, false});
    native.native_compute_images.push_back({NativeComputeImage::Kind::Mxm, 0, encode_mxm_program_image(image)});
    rejected(std::move(native), 100, "common paging missed a native per-token issue before the stop");
    auto liveStorage = common_paging_program();
    liveStorage.address_relocations.front().binding_access = BindingAccess::Internal;
    rejected(std::move(liveStorage), 100,
        "common paging overwrote stable SRAM still required by future computation");
    rejected(common_paging_program(), 513,
        "common paging accepted a launch dependent on frozen future logical time");
}

} // namespace
int main() try {
    test_parallel_weight_preloads();
    test_planar_input_batch();
    test_distributed_data_routes();
    test_native_overlap_prefix();
    test_common_paging_linker();
    std::cout<<"c2c_weight_ping_pong_test passed: all-of, repeated pages, relink, SRAM protection, Macro preservation\n";
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
