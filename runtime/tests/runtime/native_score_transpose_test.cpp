#include "ftlpu/software/runtime/routing_program.hpp"
#include "ftlpu/software/runtime/cmodel_runtime.hpp"
#include "ftlpu/system/c2c_dma_system.hpp"

#include <iostream>
#include <sstream>

using namespace ftlpu;
namespace {
std::uint32_t score(unsigned token, unsigned expert) {
    return (token * 2654435761u) ^ (expert * 2246822519u);
}

void check(unsigned tokens, unsigned experts, Hemisphere side) {
    constexpr auto S = hw::kTileRows, K = hw::kLanesPerTile, W = S*K;
    auto system = std::make_unique<TspSliceSystem>();

    auto& icu = system->icu();
    const auto hemi = static_cast<unsigned>(side);
    RoutingTensorView source;
    source.rows = tokens;
    source.columns = experts;
    source.feature_stride = tokens;
    RouteVxmSelectSchedule schedule;
    for (unsigned p=0; p<4; ++p) {
        source.planes[p] = {hemi, 40+p, 0, 500};
        for (unsigned t=0; t<tokens; ++t)
            for (unsigned e=0; e<experts; ++e)
                system->initialize_mem_sram_lane_byte(side,40+p,0,(e%W)/K,
                    source.row(t,e,p),e%K,static_cast<std::uint8_t>(score(t,e)>>(8*p)));
    }
    for (unsigned i=0; i<schedule.streams; ++i)
        schedule.score_planes[i] = {hemi,16+i,1,800};

    // Exercise software lowering, binary serialization, physical image generation
    // and a fresh device ICU. Only the expected SRAM layout is computed here.
    RouteSelectDescriptor select;
    select.tokens = tokens;
    select.experts = experts;
    select.k = 1;
    select.choice_scores = source;
    software::runtime::BinaryProgram program;
    const auto end = software::runtime::RoutingProgramBuilder(program)
        .pack_vxm_scores(select, schedule, 80).first_bundle_cycle;
    program.max_cycle = end;
    std::stringstream bytes(std::ios::in | std::ios::out | std::ios::binary);
    software::runtime::write_binary_program(program, bytes);
    bytes.seekg(0);
    const auto decoded = software::runtime::read_binary_program(bytes);
    const auto images = software::runtime::prepare_program_images(decoded, 0x10000, true);
    for (const auto& image : images) {
        const auto& descriptor = image.descriptor;
        icu.validate_program_image(descriptor);
        for (std::size_t word = 0; word < descriptor.word_count(); ++word)
            icu.write_program_word(descriptor, word, image.bytes.data() + word * descriptor.word_bytes());
        icu.seal_program_image(descriptor);
    }
    software::runtime::prime_program_frontends(icu);
    for (std::size_t t=0;t<end+2*W;++t) system->tick(TspSliceSystem::LogSinks{});
    if (!icu.program_queues_done() || !system->program_resources_drained())
        throw std::runtime_error("score transpose failed to drain");
    for (unsigned t=0;t<tokens;++t) for (unsigned e=0;e<experts;++e) {
        for (unsigned p=0;p<4;++p) {
            const auto& d=schedule.score_planes[(e%K)*4+p];
            auto row=d.base_row+(t/W)*schedule.workspace_blocks(experts)+e/K;
            auto got=system->read_mem_sram_lane_byte(side,d.slice,d.bank,(t%W)/K,row,t%K);
            if (got != static_cast<std::uint8_t>(score(t,e)>>(8*p)))
                throw std::runtime_error("score transpose mismatch at token "+std::to_string(t)+
                                         ", expert "+std::to_string(e)+", plane "+std::to_string(p));
        }
    }
    std::cout << tokens << " x " << experts << " scores verified\n";
}

void check_router_top8() {
    constexpr unsigned tokens = 32, experts = 128, k = 8;
    SystemHardwareConfiguration config;
    config.routing.enabled = true;
    auto device = std::make_unique<C2cDmaSystem>(Ddr4Config{}, hw::config::kDmaFifoDepthVectors, config);
    auto& chip = device->chip();
    RouteSelectDescriptor select;
    select.tokens = tokens;
    select.experts = experts;
    select.k = k;
    auto& src = select.choice_scores;
    src.rows = tokens;
    src.columns = experts;
    src.feature_stride = tokens;
    constexpr auto side = Hemisphere::West;
    RouteVxmSelectSchedule schedule;
    schedule.bundle_interval = 4;
    for (unsigned i = 0; i < schedule.streams; ++i)
        schedule.score_planes[i] = {static_cast<unsigned>(side), i, 1, 800};
    for (unsigned p = 0; p < 4; ++p) {
        src.planes[p] = {static_cast<unsigned>(side), 40+p, 0, 400};
        for (unsigned t = 0; t < tokens; ++t) {
            for (unsigned e = 0; e < experts; ++e) {
                const auto bits = std::bit_cast<std::uint32_t>(float((e + t) % experts) - 64.f);
                const auto lane = e % hw::kPhysicalVectorBytes;
                chip.initialize_mem_sram_lane_byte(side, 40+p, 0, lane/hw::kLanesPerTile,
                    src.row(t,e,p), lane%hw::kLanesPerTile, static_cast<std::uint8_t>(bits >> (8*p)));
            }
        }
    }
    software::runtime::BinaryProgram program;
    software::runtime::RoutingProgramBuilder builder(program);
    schedule = builder.pack_vxm_scores(select, schedule, 20);
    builder.select_vxm(select, schedule, 1);
    software::runtime::CModelRuntime runtime(*device);
    runtime.load_timed(program);
    if (!runtime.run_until_complete(100000)) throw std::runtime_error("native router did not drain");
    for (unsigned t = 0; t < tokens; ++t) {
        for (unsigned r = 0; r < k; ++r) {
            const auto id = (2 * experts - 1 - r - t) % experts;
            const auto bits = std::bit_cast<std::uint32_t>(float(experts - 1 - r) - 64.f);
            if (chip.routing().selected_experts().at(t*k+r) != id ||
                chip.routing().selected_score_bits().at(t*k+r) != bits)
                throw std::runtime_error("native router top-8 mismatch");
        }
    }
    std::cout << "32 x 128 top-8 IDs and FP32 scores verified\n";
}
}

int main() try {
    check(32,8,Hemisphere::West);
    check(32,128,Hemisphere::West);
    check(35,37,Hemisphere::East);
    check_router_top8();
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
