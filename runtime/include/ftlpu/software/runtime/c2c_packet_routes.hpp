#pragma once

#include "ftlpu/c2c/icu_instruction.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ftlpu::software::runtime {

// The DMA may expose more lanes than the endpoint ICU packet can name.
// The configured width still determines SR reservations and stream bases.
// Probe the actual packet codecs once, without changing the hardware ABI.
inline std::size_t encodableC2cRoutes(std::size_t configured) {
    static const std::size_t limit = [] {
        for (std::size_t lane = 0; lane < hw::kC2cStreamsPerDirection; ++lane) {
            try {
                (void)C2cIcuPacketCodec::encode(C2cRxIcuInstruction::Receive(Hemisphere::East, lane, 0));
                (void)C2cIcuPacketCodec::encode(C2cTxIcuInstruction::Send(Hemisphere::East, lane, 0));
            } catch (const std::out_of_range&) {
                return lane;
            }
        }
        return std::size_t(hw::kC2cStreamsPerDirection);
    }();
    return std::min(configured, limit);
}

// A synchronized MEM reader cannot stall its SR output. Below one
// physical vector per cycle only one TX lane per side is safe. Pass
// peak MB/s times the target efficiency percentage (before division).
inline constexpr std::size_t c2cOutputLanes(std::size_t encoded, std::uint64_t bandwidth,
                                            std::uint64_t clockMHz, std::uint64_t bytesPerWord) {
    return bandwidth < clockMHz * 100 * bytesPerWord ? std::min<std::size_t>(encoded,1) : encoded;
}

} // namespace ftlpu::software::runtime
