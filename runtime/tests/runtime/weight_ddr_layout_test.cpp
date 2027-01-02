// Address and packet checks only. No system, session, DMA or DDR ticks.
#include "../../src/runtime/weight_ddr_layout.hpp"
#include "ftlpu/software/runtime/weight_prefetch_plan.hpp"
#include "ftlpu/software/runtime/c2c_packet_routes.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>

using namespace ftlpu;
using namespace ftlpu::software::runtime;

namespace {
constexpr auto word = hw::kPhysicalVectorBytes;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

void boundaries() {
    const auto lanes=encodableC2cRoutes(hw::kC2cStreamsPerDirection);
    constexpr auto demand=1000ULL*100*word;
    check(lanes>0 && lanes<=hw::kC2cStreamsPerDirection &&
          c2cOutputLanes(lanes,demand-1,1000,word)==1 &&
          c2cOutputLanes(lanes,demand,1000,word)==lanes &&
          c2cOutputLanes(0,demand-1,1000,word)==0, "TX route threshold");
    std::vector<PackedWeightSegment> seg;
    for (unsigned i = 0; i < 16; ++i)
        seg.push_back({i * 480ull * word, std::uint16_t(i / 8),
                       std::uint16_t(i % 8), 0, 480});
    BinaryBinding binding;
    binding.role = "weight";
    binding.element_type = BindingElementType::I8;
    const auto linear = plan_weight_ddr(word, seg, binding, false, 8);
    check(linear.end == word * (1 + 480 * 16), "linear size changed");
    for (unsigned i = 0; i < 16; ++i)
        check(linear.addresses[i] == word * (1 + i * 480), "linear address changed");
    binding.role = "prefetch.input";
    check(plan_weight_ddr(word, seg, binding, true, 8).addresses == linear.addresses,
          "input placement changed");
    check(!spread_weight_segments(1, seg, 8), "unaligned arena");
    check(!spread_weight_segments(word, seg, 7), "insufficient lanes");
    seg[1].slice = 0;
    check(!spread_weight_segments(word, seg, 8), "duplicate target");
    seg[1].slice = 1;
    ++seg[1].vector_count;
    check(!spread_weight_segments(word, seg, 8), "uneven segments");
    --seg[1].vector_count;
    const auto last = UINT64_MAX - UINT64_MAX % word;
    binding.role = "weight";
    const auto base = last - 16 * 480 * word;
    check(plan_weight_ddr(base, seg, binding, true, 8).end == last,
          "lost valid compact allocation");
    bool rejected = false;
    try { (void)plan_weight_ddr(base + word, seg, binding, true, 8); }
    catch (const std::overflow_error&) { rejected = true; }
    check(rejected, "wrapped allocation");
#if __has_include("ftlpu/c2c/ddr_bank_timing.hpp")
    if (word == 320) {
        for (const unsigned count : {240u, 400u, 480u, 640u}) {
            for (auto& s : seg) s.vector_count = count;
            const auto p = spread_weight_segments(word, seg, 8);
            check(p && p->end % word == 0, "missing spread");
            std::set<unsigned> banks;
            auto addresses = p->addresses;
            std::ranges::sort(addresses);
            for (unsigned i = 0; i < seg.size(); ++i) {
                auto a = DdrBankTiming::decode(p->addresses[i]);
                check(a.channel == seg[i].hemisphere && banks.insert(a.bank).second,
                      "bank or phase collision");
                check(addresses[i] >= word && addresses[i] + word * count <=
                      (i + 1 == addresses.size() ? p->end : addresses[i+1]),
                      "stagger overlaps next DMA segment");
                constexpr auto pair = DdrBankTiming::stripe_bytes * DdrBankTiming::channels;
                if (count == 480 || count == 400)
                    check(p->addresses[i] % (DdrBankTiming::channels * DdrBankTiming::row_bytes)
                          == pair * (hw::config::kDmaFifoDepthVectors == 16 ? 0 : 7 - i % 8)
                              + DdrBankTiming::stripe_bytes * (i / 8),
                          "lost weight start phase");
            }
        }
        for (auto& s : seg) s.vector_count = 40;
        check(!spread_weight_segments(word, seg, 8), "excessive padding");
        const auto tail = plan_weight_ddr(word, seg, binding, true, 8);
        check(tail.end <= word + 16 * word * 40 * 9 / 8, "excessive tail padding");
        for (unsigned i = 0; i < 16; ++i) {
            check(DdrBankTiming::decode(tail.addresses[i]).channel == i/8 &&
                  tail.addresses[i] >= (i ? tail.addresses[i-1] + 40*word : word) &&
                  tail.addresses[i] + 40*word <= tail.end, "incorrect tail layout");
        }
    } else if (word <= 256) {
        check(!spread_weight_segments(word, seg, 8), "small vector geometry");
    }
#endif
}

void column_loads() {
    const ExecutableHardwareConfig hw{};
    const std::uint64_t base = 64 * word;
    PlanarInputBatch host;
    auto& input = host.pages.emplace_back();
    input.bank = 1;
    input.segments.push_back({Hemisphere::East, 0, 1, 0, 0, base, 8});
    std::vector<ColumnLoad> loads{
        {5, {0, 0, 0,  8, 8}, 0}, {6, {0, 0, 1, 0, 8}, 8*word},
        {7, {0, 1, 0,  0, 8}, 0}, {8, {0, 0, 0, 16, 8}, 16*word}};
    auto plan = [&]() { return plan_column_loads(loads, host, 1, hw, base, 2); };
    const auto p = plan();
    check(p && p->size() == 2 && p->front().segments.size() == 3 &&
          p->back().segments.size() == 1 && p->back().segments.front().ddr4_address == 16*word,
          "independent column loads or immutable fanout");
    check(!plan_column_loads(loads, host, 1, hw, base, 1), "duplicate receive queue");
    loads[3].target.base_row = 15;
    check(!plan(), "stored columns overlap");
    loads[3].target.base_row = 16;
    loads[0].target.base_row = 7;
    check(!plan(), "host and stored columns overlap");
    loads[0].target.base_row = 8;
    loads[0].address = 57*word;
    check(!plan(), "column source reaches new host arena");
    loads[0].address = 0;
    loads[0].target.base_row = hw.sram_depth_rows - 7;
    check(!plan(), "column destination crosses bank");
}

void diagnostic_batches() {
    constexpr unsigned lanes = 8;
    std::vector<std::size_t> ids, queues;
    for (unsigned q = 0; q < 22; ++q) {
        for (unsigned k = 0; k < (q < 8 ? 16u : 4u); ++k) {
            ids.push_back(ids.size());
            queues.push_back(q);
        }
    }
    std::vector<std::size_t> rounds(ids.size());
    balance_planar_bursts(ids, rounds, lanes, [&](auto i) { return queues.at(i); });
    std::set<std::size_t> seen;
    std::set<std::pair<std::size_t,std::size_t>> visits;
    std::vector<std::size_t> next(22);
    for (std::size_t k = 0; k < ids.size(); ++k) {
        const auto i = ids[k], q = queues.at(i);
        check(rounds.at(i) == k / lanes && visits.emplace(k / lanes, q).second &&
              seen.insert(i).second && next[q] <= i, "invalid diagnostic queue schedule");
        next[q] = i+1;
    }
    check(seen.size() == 184, "lost diagnostic bursts");
}

#if __has_include("ftlpu/c2c/ddr_bank_timing.hpp")
void planar_input_wave() {
    if (word != 320) return;
    // Uneven packet lengths from a complete MAX ingress wave. Supply each
    // queue as two out-of-order images so the host and DMA views differ.
    constexpr unsigned rows[] = {2045,2045,2045,2045,2044,2044,1614,1614,
                                 2040,2040,2040,2040,2044,2044,1614,1614};
    std::vector<PackedWeightImage> inputs;
    for (unsigned i = 0; i < 16; ++i) {
        for (const unsigned first : {129u, 0u}) {
            const auto count = first ? rows[i] - first : 129u;
            auto& image = inputs.emplace_back();
            image.segments.push_back({0, std::uint16_t(i/8), std::uint16_t(i%8), first, count});
            image.data.resize(count * word);
            for (unsigned r = 0; r < count; ++r)
                std::fill_n(image.data.data() + r*word, word, std::uint8_t(i*37 + first + r));
        }
    }
    const auto original = plan_planar_input_batch(inputs, 0, ExecutableHardwareConfig{}, 0);
    check(original && original->pages.size() == 1 && original->fragments.size() == 32 &&
          original->bytes == 9911040, "input batching changed");
    auto batch = *original;
    const auto layout = spread_planar_input_wave(0, batch, 8);
    check(layout && layout->end == 10462080 && layout->addresses.size() == 32,
          "unexpected planar input arena");
    std::vector<std::uint8_t> arena(layout->end);
    for (std::size_t j = 0; j < batch.fragments.size(); ++j) {
        const auto fragment = batch.fragments[j];
        check(layout->addresses[j] <= layout->end - fragment.size(), "fragment outside arena");
        std::copy(fragment.begin(), fragment.end(), arena.data() + layout->addresses[j]);
    }
    const auto old = lower_c2c_weight_page_to_icu(original->pages.front(), SystemHardwareConfiguration{});
    const auto now = lower_c2c_weight_page_to_icu(batch.pages.front(), SystemHardwareConfiguration{});
    check(old.segments.size() == 16 && now.segments.size() == 16, "changed input packet count");
    std::set<unsigned> banks;
    for (unsigned i = 0; i < 16; ++i) {
        const auto& a = old.segments[i];
        const auto& z = now.segments[i];
        const auto dma = C2cIcuPacketCodec::decode_dma(z.dma);
        const auto decoded = DdrBankTiming::decode(dma.ddr4_address);
        check(decoded.channel == i/8 && banks.insert(decoded.bank).second &&
              dma.ddr4_address % 128 == 0 && dma.address_stride_bytes == word &&
              dma.vector_count == rows[i], "wrong bank, alignment, count or stride");
        auto expected = C2cIcuPacketCodec::decode_dma(a.dma);
        expected.ddr4_address = dma.ddr4_address;
        const auto patched = C2cIcuPacketCodec::encode(expected);
        check(!std::memcmp(&patched, &z.dma, sizeof(patched)) &&
              a.rx.lanes == z.rx.lanes && a.mem_queue == z.mem_queue &&
              !std::memcmp(&a.mem_write_sync, &z.mem_write_sync, sizeof(a.mem_write_sync)),
              "input non-address packet change");
        for (unsigned r = 0; r < rows[i]; ++r) {
            const auto at = dma.vector_address(r);
            const auto& data = inputs[2*i + (r < 129)].data;
            check(at <= layout->end - word &&
                  !std::memcmp(arena.data()+at, data.data()+(r < 129 ? r : r-129)*word, word),
                  "packed input payload changed");
        }
    }

    auto bad = *original;
    bad.pages.emplace_back();
    check(!spread_planar_input_wave(0, bad, 8), "accepted multiple input waves");
    bad = *original;
    bad.fragments.back() = bad.fragments.back().first(word);
    check(!spread_planar_input_wave(0, bad, 8), "accepted truncated input");
    for (unsigned i = 0; i < 16; ++i)
        check(bad.pages.front().segments[i].ddr4_address ==
              original->pages.front().segments[i].ddr4_address, "partial input rewrite");
    bad = *original;
    ++bad.pages.front().segments.back().ddr_vector_stride;
    check(!spread_planar_input_wave(0, bad, 8), "accepted strided input");
    bad = *original;
    --bad.pages.front().segments.back().vector_count;
    check(!spread_planar_input_wave(0, bad, 8), "accepted a fragment spanning packets");
}

// A dense, single-invocation, packaged W8 graph can be audited offline.
// The starting byte address is the end of the existing input arena.
void audit(const ModelPackage& pkg, std::uint64_t cursor) {
    check(pkg.invocations.size() == 1, "expected one invocation");
    const auto& inv = pkg.invocations.front();
    const auto& program = pkg.executables.at(inv.executable_index).program;
    const auto plans = plan_weight_prefetches(program, program.hardware);
    check(!plans.empty(), "no weight pages");
    auto oldCursor = cursor;
    SystemHardwareConfiguration hwConfig;
    hwConfig.c2c_streams_per_direction = program.hardware.c2c_streams_per_direction;
    const auto lanes = encodableC2cRoutes(hwConfig.c2c_streams_per_direction);
    std::cout << "binding,rows,segments,bytes,span,old_start,new_start,old_banks,new_banks,east_first,west_first,duplicate_commands\n";
    for (const auto& plan : plans) {
        check(plan.use_indices.size() == 1, "expected a single packed image per page");
        const auto& u = program.weight_page_uses.at(plan.use_indices.front());
        auto b = std::ranges::find_if(program.bindings, [&](const auto& v) {
            return v.access == BindingAccess::Input && v.index == u.binding_index;
        });
        auto ref = std::ranges::find(inv.inputs, u.binding_index, &ModelBindingRef::binding_index);
        check(b != program.bindings.end() && ref != inv.inputs.end(), "missing binding");
        auto tensor = std::ranges::find(pkg.tensors, ref->value, &ModelTensor::name);
        check(tensor != pkg.tensors.end(), "missing tensor");
        const auto image = pack_weight_binding_page(*b, u.page_index, tensor->data, program.hardware);
        const auto& segments = image.segments;
        const auto linear = plan_weight_ddr(oldCursor, segments, *b, false, lanes);
        const auto placed = plan_weight_ddr(cursor, segments, *b, true, lanes);
        auto lower = [&](const WeightDdrLayout& layout) {
            C2cWeightPage page;
            page.bank = u.bank;
            page.fabric_streams = plan.fabric_streams;
            for (std::size_t i = 0; i < segments.size(); ++i) {
                const auto& s = segments[i];
                page.segments.push_back({static_cast<Hemisphere>(s.hemisphere), s.slice, u.bank,
                    s.base_row, 0, layout.addresses.at(i), s.vector_count});
            }
            return lower_c2c_weight_page_to_icu(page, hwConfig);
        };
        auto old = lower(linear), now = lower(placed);
        check(old.segments.size() == segments.size() && now.segments.size() == segments.size(),
              "segment count changed");
        auto sorted = placed.addresses;
        std::ranges::sort(sorted);
        std::vector<std::uint8_t> arena(placed.end - cursor);
        auto rows = segments.at(0).vector_count;
        const auto size = std::uint64_t(rows) * word;
        std::set<unsigned> before, after;
        unsigned channels[2]{};
        for (std::size_t i = 0; i < segments.size(); ++i) {
            auto& a = old.segments[i];
            const auto& z = now.segments[i];
            const auto& s = segments[i];
            check(rows == s.vector_count && sorted[i] >= cursor &&
                  sorted[i] + size <= (i + 1 < sorted.size() ? sorted[i+1] : placed.end),
                  "overlapping DDR ranges");
            auto dma = C2cIcuPacketCodec::decode_dma(a.dma);
            check(dma.ddr4_address == linear.addresses[i] && dma.vector_count == rows &&
                  dma.address_stride_bytes == word, "bad linear DMA");
            dma.ddr4_address = placed.addresses[i];
            const auto patched = C2cIcuPacketCodec::encode(dma);
            check(!std::memcmp(&patched, &z.dma, sizeof(patched)) &&
                  a.rx.lanes == z.rx.lanes && a.mem_queue == z.mem_queue &&
                  !std::memcmp(&a.mem_write_sync, &z.mem_write_sync, sizeof(a.mem_write_sync)),
                  "non-address packet change");
            const auto addr = DdrBankTiming::decode(dma.ddr4_address);
            before.insert(DdrBankTiming::decode(linear.addresses[i]).bank);
            after.insert(addr.bank);
            ++channels[addr.channel];
            check(s.byte_offset + size <= image.data.size(), "source range");
            std::copy_n(image.data.data() + s.byte_offset, size, arena.data() + (placed.addresses[i] - cursor));
        }
        std::size_t duplicates = 0;
        for (unsigned j = 0; j < rows; ++j) {
            std::set<std::size_t> keys;
            for (std::size_t i = 0; i < segments.size(); ++i) {
                const auto dma = C2cIcuPacketCodec::decode_dma(now.segments[i].dma);
                auto at = dma.vector_address(j);
                check(!std::memcmp(image.data.data()+segments[i].byte_offset+j*word,
                                   arena.data()+(at-cursor), word), "payload changed");
                for (auto end = at + word; at < end;) {
                    const auto a = DdrBankTiming::decode(at);
                    duplicates += !keys.insert(a.key()).second;
                    at += a.remaining;
                }
            }
        }
        std::cout << b->index << ',' << rows << ',' << segments.size() << ',' << size*segments.size()
                  << ',' << placed.end-cursor << ',' << oldCursor << ',' << cursor << ','
                  << before.size() << ',' << after.size() << ',' << channels[0] << ','
                  << channels[1] << ',' << duplicates << '\n';
        oldCursor = linear.end;
        cursor = placed.end;
    }
}
#endif
} // namespace

int main(int argc, char** argv) {
    boundaries();
    diagnostic_batches();
    column_loads();
#if __has_include("ftlpu/c2c/ddr_bank_timing.hpp")
    planar_input_wave();
#endif
    if (argc == 1) return 0;
#if __has_include("ftlpu/c2c/ddr_bank_timing.hpp")
    if (argc == 3) {
        audit(read_model_package(argv[1]), std::stoull(argv[2]));
        return 0;
    }
#endif
    throw std::invalid_argument("expected [model.ftlpum first_free_ddr_address]");
}
