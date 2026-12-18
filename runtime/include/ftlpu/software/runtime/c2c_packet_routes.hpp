#pragma once

#include "ftlpu/c2c/icu_instruction.hpp"
#include <algorithm>
#include <cstddef>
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

} // namespace ftlpu::software::runtime
