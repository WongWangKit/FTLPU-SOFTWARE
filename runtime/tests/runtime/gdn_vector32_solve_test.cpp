#include "ftlpu/compiler/Target/vector32_triangular_solve.hpp"
#include "ftlpu/vxm/native_tile.hpp"
#include "ftlpu/core/bf16.hpp"

#include <cmath>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ftlpu;
constexpr std::size_t rows = 32, width = 128;
float bf16(float x) {
    return Bf16::from_float(x).to_float();
}
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void put(rtl::VxmTile::Input& in, unsigned lane, unsigned stream, float value) {
    const auto bits = Bf16::from_float(value).bits();
    in.stream[stream][lane] = std::uint8_t(bits);
    in.stream[stream+1][lane] = std::uint8_t(bits >> 8);
}
double error(const std::vector<float>& a, const std::vector<float>& b) {
    double diff=0, norm=0;
    for (std::size_t i=0; i<a.size(); ++i) {
        diff += double(a[i]-b[i])*(a[i]-b[i]); norm += double(b[i])*b[i];
    }
    return std::sqrt(diff / std::max(norm, 1e-30));
}
} // namespace

// A native FU microtest, not an end-to-end ICU/MEM/C2C run. The harness feeds
// prepacked words at the VXM boundary and models SRAM as a vector. Only the
// hardware model performs the solve arithmetic. No model operation is added
// to CModel. Trace timestamps exclude memory access and coefficient packing.
int main(int argc, char** argv) try {
    using namespace ftlpu;
    static_assert(hw::kTileRows * rtl::VxmTile::kLanes == 32,
        "this mapping uses 32 lanes across all tiles");
    const auto out = std::filesystem::path(argc > 1 ? argv[1] : "gdn_vector32_solve");
    std::filesystem::create_directories(out);
    std::ofstream trace(out / "vxm_fu.pipeline.csv");
    trace << "start,end,resource,detail\n";
    std::mt19937 rng(2364);
    std::normal_distribution<float> normal(0, 1);
    const auto plan = compiler::plan_vector32_triangular_solve(rows, width);
    std::size_t cycle=0, packets=0, words_read=0, words_written=0;
    double worst=0;
    // Ordinary, identity, and strongly cancelling lower-triangular cases.
    for (int test=0; test<3; ++test) {
        std::vector<float> lower(rows*rows), rhs(rows*width), actual(rows*width),
            expected(rows*width), ideal(rows*width);
        for (std::size_t i=0; i<rows; ++i) {
            for (std::size_t j=0; j<i; ++j)
                lower[i*rows+j] = bf16(test == 1 ? 0 : normal(rng)*(test == 2 ? .15f : .025f));
            for (std::size_t c=0; c<width; ++c) {
                rhs[i*width+c] = bf16(normal(rng)*.2f);
                float sum=0, full=0;
                for (std::size_t j=0; j<i; ++j) {
                    sum += -lower[i*rows+j]*expected[j*width+c];
                    full += -lower[i*rows+j]*ideal[j*width+c];
                }
                expected[i*width+c] = bf16(sum + rhs[i*width+c]);
                ideal[i*width+c] = full + rhs[i*width+c];
            }
        }
        // Expanded coefficients are explicit input storage, not free lane
        // broadcasts or compiler-generated immediates dependent on data.
        std::vector<float> coefficients(rows*(rows-1)/2*32);
        for (std::size_t i=1; i<rows; ++i)
            for (std::size_t j=0; j<i; ++j)
                for (std::size_t lane=0; lane<32; ++lane)
                    coefficients[(i*(i-1)/2+j)*32+lane] = -lower[i*rows+j];
        for (const auto& task : plan) {
            using Tile = rtl::VxmTile;
            std::array<Tile, hw::kTileRows> units;
            Tile::Configuration config;
            config.global.lhs = config.global.rhs = rtl::Format::Bf16;
            config.global.compute = rtl::Format::Fp32;
            config.active[0] = config.active[1] = true;
            config.words[0] = unsigned(rtl::VxmOperation::Multiply);
            config.words[1] = unsigned(rtl::VxmOperation::Add) | (3u << 3);
            Tile::Input setup;
            setup.configure = config;
            for (auto& unit : units) unit.tick(setup);
            ++cycle;
            ++packets;
            std::array<std::array<std::uint32_t,64>,hw::kTileRows> result{};
            unsigned beats = 0;
            for (unsigned j = 0; j <= task.row; ++j) {
                bool done = false;
                for (unsigned tick = 0; tick < 128; ++tick) {
                    for (unsigned tile=0; tile<units.size(); ++tile) {
                        Tile::Input in;
                        in.execute = tick == 0;
                        in.phase = {j == 0, j == task.row, true, true};
                        if (tick == 1) for (unsigned half=0; half<2; ++half) {
                            for (unsigned lane=0; lane<Tile::kLanes; ++lane) {
                                const auto c = tile * Tile::kLanes + lane;
                                put(in, lane, half*16, j < task.row
                                    ? actual[(task.solved_word(j)+half)*32+c]
                                    : rhs[(task.output_word()+half)*32+c]);
                                put(in, lane, half*16+2, j < task.row
                                    ? coefficients[task.coefficient_word(j)*32+c] : 1.f);
                            }
                        }
                        const auto& o = units[tile].tick(in);
                        require(!o.fault, "native tile fault");
                        if (o.arithmetic_stages && !tile)
                            trace << cycle << ',' << cycle+1 << ",VXM," << o.arithmetic_stages << '\n';
                        if (o.valid[0]) {
                            require(j == task.row && beats < 2 && o.valid[8], "unexpected solve output");
                            for (unsigned half=0; half<2; ++half)
                                for (unsigned lane=0; lane<Tile::kLanes; ++lane) {
                                    const unsigned base = 8 * half;
                                    const unsigned bits = o.bytes[base][lane] | (o.bytes[base+1][lane] << 8);
                                    result[tile][half*32+lane] |= bits << (16*beats);
                                }
                            if (tile+1 == units.size()) ++beats;
                        }
                    }
                    ++cycle;
                    if (units.front().idle()) { done = true; break; }
                }
                require(done, "VXM solve did not drain");
                words_read += j < task.row ? 4 : 2;
            }
            require(beats == 2, "expected one mirrored FP32 result");
            for (unsigned tile=0; tile<units.size(); ++tile)
                for (unsigned half=0; half<2; ++half)
                    for (unsigned lane=0; lane<Tile::kLanes; ++lane)
                        actual[(task.output_word()+half)*32+tile*Tile::kLanes+lane] =
                            bf16(std::bit_cast<float>(result[tile][half*32+lane]));
            words_written += 2;
        }
        require(actual == expected, "native VXM differs from BF16 storage / FP32 accumulate reference");
        const auto relative = error(actual,ideal);
        require(relative < .01, "BF16 solve error exceeded 1% for test fixture");
        worst = std::max(worst,relative);
        std::cout << "case=" << test << " nrmse=" << relative << '\n';
    }
    std::ofstream summary(out / "summary.json");
    summary << "{\n  \"status\": \"passed\",\n"
        << "  \"backend\": \"native VXM tile; host-fed streams, no MEM/ICU\",\n"
        << "  \"chunk_size\": 32, \"value_dim\": 128, \"cases\": 3,\n"
        << "  \"operand_storage\": \"BF16\", \"accumulator\": \"FP32\",\n"
        << "  \"coefficient_expansion_bytes_per_case\": 31744,\n"
        << "  \"fu_only_cycles_all_cases\": " << cycle << ",\n"
        << "  \"tile_configurations_all_cases\": " << packets << ",\n"
        << "  \"modeled_word_reads_all_cases\": " << words_read << ",\n"
        << "  \"modeled_word_writes_all_cases\": " << words_written << ",\n"
        << "  \"worst_nrmse_vs_unrounded_solve\": " << worst << "\n}\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
}
