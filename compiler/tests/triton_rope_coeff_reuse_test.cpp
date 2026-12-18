#include "ftlpu/core/bf16.hpp"
#include "ftlpu/vxm/native_tile.hpp"

#include <iostream>
#include <stdexcept>

using namespace ftlpu;

int main() try {
    // Bind the two coefficients to separate resident chain heads. They
    // remain unchanged as the input vectors advance.
    using Tile = rtl::VxmTile;
    Tile tile;
    Tile::Input input;
    Tile::Configuration cfg;
    cfg.global.compute = cfg.global.lhs = cfg.global.rhs = rtl::Format::Bf16;
    for (unsigned q : {0u, 4u}) {
        cfg.active[q] = cfg.active[q + 1] = true;
        cfg.words[q] = unsigned(rtl::VxmOperation::Multiply) | (1u << 5);
        cfg.words[q + 1] = unsigned(rtl::VxmOperation::Bypass);
    }
    input.configure = cfg;
    input.immediate[0] = Bf16::from_float(.75f).bits();
    input.immediate[4] = Bf16::from_float(-.5f).bits();
    tile.tick(input);
    input.configure.reset();
    for (const auto values : {std::array{4.f, 2.f}, std::array{8.f, -6.f}}) {
        unsigned outputs = 0;
        for (unsigned cycle=0; cycle<64; ++cycle) {
            input.execute = cycle==0;
            input.stream = {};
            if (cycle==1) {
                for (unsigned group : {0u, 1u, 2u, 3u}) {
                    const auto bits = Bf16::from_float(values[group%2]).bits();
                    input.stream[8*group].fill(std::uint8_t(bits));
                    input.stream[8*group+1].fill(std::uint8_t(bits>>8));
                }
            }
            const auto& result = tile.tick(input);
            if (result.fault) throw std::runtime_error("native VXM fault");
            for (unsigned group=0; group<4; ++group) {
                const auto base = group*4;
                if (!result.valid[base]) continue;
                for (unsigned lane=0; lane<Tile::kLanes; ++lane) {
                    const auto bits = result.bytes[base][lane] | (result.bytes[base+1][lane]<<8);
                    const auto expected = values[group%2]*(group%2 ? -.5f : .75f);
                    if (Bf16::from_bits(bits).to_float() != expected)
                        throw std::runtime_error("incorrect coefficient product");
                }
                ++outputs;
            }
            if (tile.idle()) break;
        }
        if (!tile.idle() || outputs!=4) throw std::runtime_error("mirrored product missing");
    }
    std::cout << "NVX1 reused both scalar coefficients across two inputs\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
