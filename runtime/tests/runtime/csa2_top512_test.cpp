#include "ftlpu/software/runtime/cmodel_runtime.hpp"
#include "ftlpu/software/runtime/routing_program.hpp"
#include "ftlpu/software/runtime/top512_program.hpp"

#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>

using namespace ftlpu;
namespace rt = ftlpu::software::runtime;
namespace top = rt::top512;
using top::U32;

namespace {
class Device {
public:
    Device() : system_(std::make_unique<TspSliceSystem>(hardware())), runtime_(*system_) {}

    // Leaves always execute through ICU/MEM/SXM/VXM. For long merge runs
    // optionally clock just the SELECT controller and its real SRAM port.
    // Transfer ownership of the drained MEM models, not their tensor data.
    void isolate_merge() {
        if (!system_->can_load_program()) throw std::logic_error("leaf program still active");
        isolated_ = std::make_unique<Isolated>();
        for (U32 h = 0; h < hw::kHemispheres; ++h)
            isolated_->mem[h] = std::move(system_->mem_array(static_cast<Hemisphere>(h)));
        isolated_->rcu.configure(hardware().routing);
    }
    void put(const RoutingTensorView& v, U32 column, U32 bits) {
        for (U32 p = 0; p < 4; ++p) {
            const auto& plane = v.planes[p];
            system_->mem_array(static_cast<Hemisphere>(plane.hemisphere)).set_sram_byte(
                plane.slice, plane.bank, v.row(0, column, p), column % hw::kPhysicalVectorBytes,
                static_cast<std::uint8_t>(bits >> (p * 8)));
        }
    }
    void fill_sign(U32 row) {
        for (U32 c = 0; c < hw::kPhysicalVectorBytes; ++c)
            system_->mem_array(Hemisphere::East).set_sram_byte(top::sign_slice, 0, row, c, 0xbf);
    }
    U32 get(const RoutingTensorView& v, U32 column) const {
        U32 bits = 0;
        for (U32 p = 0; p < 4; ++p) {
            const auto& plane = v.planes[p];
            const auto& mem = isolated_ ? isolated_->mem[plane.hemisphere]
                                        : system_->mem_array(static_cast<Hemisphere>(plane.hemisphere));
            bits |= U32(mem.sram_byte(
                plane.slice, plane.bank, v.row(0, column, p), column % hw::kPhysicalVectorBytes)) << (p * 8);
        }
        return bits;
    }
    void execute(rt::BinaryProgram& program) {
        if (program.queues.empty()) return;
        runtime_.load(program);
        const auto before = system_->cycle();
        if (!runtime_.run_until_complete(20'000'000))
            throw std::runtime_error("Top-512 instruction queues failed to drain");
        cycles += system_->cycle() - before;
        controller_cycles += system_->routing().statistics().cycles;
        ++pages;
        program = {};
    }
    void select(const RouteSelectDescriptor& s) {
        if (isolated_) {
            RoutingDescriptor d;
            d.select = s;
            auto& rig = *isolated_;
            rig.rcu.start({RoutingOpcode::Select, 0, 1}, d, 1);
            const auto start = cycles;
            do {
                rig.rcu.tick(rig.mem, rig.sr);
                // All merge views are in the east hemisphere.
                rig.sr[0].begin_cycle();
                rig.mem[0].evaluate(rig.sr[0]);
                rig.sr[0].commit_cycle();
                if (++cycles - start > 100'000) throw std::runtime_error("isolated SELECT stalled");
            } while (!rig.rcu.take_completion());
            controller_cycles += cycles - start;
            return;
        }
        if (pending_.routing_descriptors.size() == RoutingConfig::descriptor_depth) flush();
        rt::RoutingProgramBuilder builder(pending_);
        builder.select(s, static_cast<U32>(pending_.routing_descriptors.size()) + 1);
    }
    void flush() { execute(pending_); }

    std::uint64_t cycles{}, controller_cycles{}, pages{};
private:
    struct Isolated {
        std::array<MemArrayModel, hw::kHemispheres> mem;
        std::array<StreamRegisterFabric, hw::kHemispheres> sr{
            StreamRegisterFabric(hw::kMemBoundaryStreamRegisterColumns),
            StreamRegisterFabric(hw::kMemBoundaryStreamRegisterColumns)};
        RoutingControlUnit rcu;
    };
    static SystemHardwareConfiguration hardware() {
        SystemHardwareConfiguration h;
        h.routing.enabled = true;
        return h;
    }
    std::unique_ptr<TspSliceSystem> system_;
    rt::CModelRuntime runtime_;
    rt::BinaryProgram pending_;
    std::unique_ptr<Isolated> isolated_;
};

std::vector<float> fixture(U32 n, const std::string& name) {
    std::mt19937 rng(51219);
    std::vector<float> s(n);
    for (U32 i = 0; i < n; ++i) {
        if (name == "ties") s[i] = static_cast<float>(int(rng() % 9) - 4);
        else if (name == "cluster") s[i] = i < std::min(n, top::k) ? 1.f : -2.f;
        else if (name == "random") {
            const U32 bits = static_cast<U32>(rng());
            s[i] = std::bit_cast<float>(bits);
            if (std::isnan(s[i])) s[i] = 0;
        } else if (name == "negative-infinity") s[i] = -std::numeric_limits<float>::infinity();
        else throw std::invalid_argument("unknown score fixture");
    }
    if (name == "random" && n >= 6) {
        s[0] = 0.f; s[1] = -0.f; s[2] = std::numeric_limits<float>::infinity();
        s[3] = -s[2]; s[4] = s[5] = std::numeric_limits<float>::denorm_min();
    }
    return s;
}
}

int main(int argc, char** argv) try {
    const auto count = argc > 1 ? std::stoull(argv[1]) : 513ull;
    if (count > std::numeric_limits<U32>::max()) throw std::invalid_argument("input count exceeds U32");
    const U32 n = static_cast<U32>(count);
    const std::string name = argc > 2 ? argv[2] : "ties";
    bool isolated = false, dump_ids = false;
    for (int i = 3; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--isolated-merge") isolated = true;
        else if (option == "--dump-ids") dump_ids = true;
        else throw std::invalid_argument("unknown option: " + option);
    }
    const U32 padded = top::capacity(n), groups = padded / top::leaf;
    const auto scores = fixture(n, name);
    Device device;
    for (U32 i = 0; i < padded; ++i) {
        const auto row = i / top::leaf, lane = i % top::leaf;
        const auto value = i < n ? scores[i] : -std::numeric_limits<float>::infinity();
        device.put(top::view(top::ping.score, row, top::leaf), lane, std::bit_cast<U32>(value));
        device.put(top::view(top::ping.id, row, top::leaf), lane, i);
        if (!lane) device.fill_sign(row);
    }
    for (U32 a : {0u, top::half}) for (U32 b : {0u, top::half}) {
        const auto v = top::view(top::mask_slice, top::mask_row(a, b), 2 * hw::kPhysicalVectorBytes);
        for (U32 i = 0; i < v.columns; ++i) {
            const U32 start = i < hw::kPhysicalVectorBytes ? a : b + hw::kPhysicalVectorBytes;
            device.put(v, i, i >= start && i < start + top::half);
        }
    }
    top::sort_leaves(groups, [&](rt::BinaryProgram& page) { device.execute(page); });
    const auto leaf_cycles = device.cycles;
    const auto leaf_controller_cycles = device.controller_cycles;
    if (isolated) device.isolate_merge();
    std::uint64_t selects{};
    auto emit = [&](const RouteSelectDescriptor& s) {
        ++selects;
        device.select(s);
    };
    auto data = top::rank_runs(padded, emit, [&](U32 size) {
        device.flush();
        std::cerr << "merged run " << size << " cycles=" << device.cycles << '\n';
    });
    const auto merge_selects = selects;
    const auto score_end = device.cycles;
    const auto merge_core_cycles = device.controller_cycles - leaf_controller_cycles;
    const auto valid = std::min(n, top::k);
    std::vector<U32> reference(n);
    std::iota(reference.begin(), reference.end(), 0u);
    std::sort(reference.begin(), reference.end(), [&](U32 a, U32 b) {
        return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
    });
    reference.resize(valid);
    std::vector<U32> observed(valid);
    const auto check = [&](const top::Layout& result) {
        for (U32 i = 0; i < valid; ++i) {
            auto block = result.blocks.at(i / top::half);
            auto id = device.get(top::view(result.arena.id, block.row, top::leaf), block.lane + i % top::half);
            observed[i] = id;
            if (id != reference[i]) throw std::runtime_error("wrong index at " + std::to_string(i) +
                ": actual=" + std::to_string(id) + ", expected=" + std::to_string(reference[i]));
        }
    };
    check(data);
    // The official indexer returns the selected IDs in position order.
    data = top::order_by_position(std::move(data), emit);
    device.flush();
    std::sort(reference.begin(), reference.end());
    check(data);
    const auto row_bytes = hw::kPhysicalVectorBytes;
    // Two score+ID arenas, one constant sign plane, the 16-record scratch
    // (8 planes), and four 2-row mask variants (4 planes each).
    const auto merge_bytes = (17 * groups + 8 + 4 * 2 * 4) * row_bytes;
    const auto leaf_bytes = (16 * groups + 32 * 2 * RouteVxmSelectSchedule::workspace_blocks(16)) * row_bytes;
    std::cout << "{\"n\":" << n << ",\"fixture\":\"" << name << "\",\"checked_ids\":" << valid
              << ",\"merge_timing\":\"" << (isolated ? "rcu_mem" : "system") << "\""
              << ",\"leaf_cycles\":" << leaf_cycles << ",\"merge_cycles\":" << score_end - leaf_cycles
              << ",\"merge_controller_cycles\":" << merge_core_cycles
              << ",\"position_order_cycles\":" << device.cycles - score_end
              << ",\"merge_data_sram_bytes\":" << merge_bytes << ",\"leaf_data_sram_bytes\":" << leaf_bytes
              << ",\"allocated_data_sram_bytes\":" << merge_bytes + 32*2*RouteVxmSelectSchedule::workspace_blocks(16)*row_bytes
              << ",\"merge_selects\":" << merge_selects
              << ",\"position_order_selects\":" << selects - merge_selects
              << ",\"system_program_pages\":" << device.pages;
    if (dump_ids) {
        std::cout << ",\"indexes\":[";
        for (U32 i = 0; i < valid; ++i) std::cout << (i ? "," : "") << observed[i];
        std::cout << "]";
    }
    std::cout << "}\n";
} catch (const std::exception& e) {
    std::cerr << "csa2_top512_test: " << e.what() << '\n';
    return 1;
}
