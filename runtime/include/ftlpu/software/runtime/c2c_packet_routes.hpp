#pragma once

#include "ftlpu/c2c/axi_profile.hpp"
#include "ftlpu/c2c/icu_instruction.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ftlpu::software::runtime {

// A distributed D port has the same fixed SR index for West RX and East TX.
// Older targets let the planner choose any free SR independently of the lane.
inline constexpr std::size_t c2cDataStream(std::size_t lane, std::size_t legacyStream) {
    return AxiProfile::distributed ? AxiProfile::data_sr(lane) : legacyStream;
}

inline constexpr bool c2cDataRoute(std::size_t lane, std::size_t stream) {
    return !AxiProfile::distributed ||
        (lane < AxiProfile::data_ports && AxiProfile::data_sr(lane) == stream);
}

inline constexpr std::size_t c2cFindDataLane(std::size_t stream, std::size_t lanes) {
    for (std::size_t lane = 0; lane < lanes; ++lane)
        if (c2cDataRoute(lane, stream)) return lane;
    return lanes;
}

inline constexpr bool c2cCanUseDataStream(std::size_t stream, std::size_t lanes) {
    return !AxiProfile::distributed || c2cFindDataLane(stream, lanes) < lanes;
}

// Before linking a page, reserve its complete default route set. A legacy
// page uses the high SR range unless an explicit lease is proved later.
inline constexpr bool c2cDefaultStream(std::size_t stream, std::size_t streams, std::size_t lanes) {
    return stream < streams && (AxiProfile::distributed ? c2cCanUseDataStream(stream, lanes)
                                                        : stream + lanes >= streams);
}

// A lease can be sparse or reordered. Its ordinal is not a physical port.
inline constexpr std::size_t c2cDataLane(
    std::size_t stream, std::size_t lanes, std::size_t legacyLane) {
    const auto lane = AxiProfile::distributed ? c2cFindDataLane(stream, lanes) : legacyLane;
    if (lane < lanes) return lane;
    throw std::invalid_argument("C2C data stream is not connected to an active DMA port");
}

// The DMA may expose more lanes than the endpoint ICU packet can name.
// The configured width still determines SR reservations and stream bases.
// Probe the actual packet codecs once, without changing the hardware ABI.
inline std::size_t encodableC2cRoutes(std::size_t configured) {
    static const std::size_t limit = [] {
        for (std::size_t lane = 0; lane < hw::kC2cStreamsPerDirection; ++lane) {
            try {
                const auto stream = c2cDataStream(lane, 0);
                (void)C2cIcuPacketCodec::encode(C2cRxIcuInstruction::Receive(Hemisphere::East, lane, stream));
                (void)C2cIcuPacketCodec::encode(C2cTxIcuInstruction::Send(Hemisphere::East, lane, stream));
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
