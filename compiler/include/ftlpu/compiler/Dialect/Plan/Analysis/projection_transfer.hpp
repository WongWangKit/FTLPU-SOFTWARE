#pragma once

#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/c2c/dma.hpp"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <vector>

namespace ftlpu::compiler::plan {
namespace projection_transfer {

inline int64_t dataRxDepth(const target::ExternalMemoryModel &ddr) {
    return static_cast<int64_t>(AxiProfile::data_rx_depth(ddr.dma_fifo_depth_vectors));
}

// Each striped weight slice has one destination MEM queue. Extra transport
// lanes cannot increase the number of simultaneous writes to those queues.
inline int64_t lanesPerSide(const target::LPUTargetModel &model) {
    return std::min(model.streams().c2c_streams_per_direction,
                    model.memory().w8a16_weight_slice_count);
}

// Estimate both the fixed cost of filling/draining a page and its marginal
// cost per vector. The two probes have byte counts S and 3*S. Accumulate
// over several aligned base addresses before rounding the interpolated time.
struct ReadCurve {
    static constexpr int64_t trials = 3;
    int64_t shortBytes = 0;
    int64_t shortCycles = 0;
    int64_t longCycles = 0;

    int64_t cycles(int64_t bytes) const {
        const int64_t span = 2 * shortBytes;
        const int64_t numerator = shortCycles * span + (bytes - shortBytes) * (longCycles - shortCycles);
        return (numerator + span * trials / 2) / (span * trials);
    }
};

// Use the runtime DDR arbiter and in-order DMA FIFOs. Before placement,
// assume balanced stripes with a free RX port per lane. Actual SR availability
// and the final MEM commit are separate physical scheduling constraints.
inline ReadCurve sampleReadCurve(const target::LPUTargetModel &model) {
    const auto &ddr = model.external_memory();
    const auto &mem = model.memory();
    const auto lanes = lanesPerSide(model);
    const auto channels = lanes * mem.hemispheres;
    const auto credits = std::min(ddr.ddr_request_queue_depth, channels * dataRxDepth(ddr));
    // Sample the first and third quartiles of the native upper-half weight
    // arena. Cap footprint and total work even for much larger targets or
    // very slow DDR. A partial or unrepresentative curve is never cached.
    constexpr int64_t maxVectorsPerLane = 2048;
    constexpr int64_t maxOutstanding = AxiProfile::distributed
        ? AxiProfile::data_ports * hw::kHemispheres * AxiProfile::data_rx_beats : 1024;
    int64_t remainingCycles = 131072;
    const int64_t shortVectors = std::min(mem.sram_depth_rows / 2, maxVectorsPerLane) / 4;
    if (mem.bytes_per_word != hw::kPhysicalVectorBytes ||
        mem.hemispheres > int64_t(hw::kHemispheres) || lanes > int64_t(hw::kC2cStreamsPerDirection) ||
        credits > maxOutstanding || shortVectors == 0 ||
        ddr.ddr_read_latency_cycles >= remainingCycles / (2 * ReadCurve::trials))
        return {};

    Ddr4Config config;
    config.beat_bytes = model.streams().c2c_bytes_per_stream_per_cycle;
    if constexpr (!AxiProfile::distributed)
        config.transfer_channels = channels;
    config.lpu_clock_hz = ddr.lpu_clock_mhz * 1'000'000ULL;
    config.peak_bandwidth_bytes_per_second = ddr.ddr_peak_bandwidth_mbytes_per_second * 1'000'000ULL;
    config.request_queue_depth = ddr.ddr_request_queue_depth;
    config.read_latency_cycles = ddr.ddr_read_latency_cycles;
    config.read_latency_jitter_cycles = ddr.ddr_read_latency_jitter_cycles;
    config.latency_random_seed = ddr.ddr_latency_random_seed;
    auto timePage = [&](int64_t vectors, int64_t trial) -> int64_t {
        Ddr4Model memory(config);
        std::vector<C2cDmaEngine> engines;
        engines.reserve(mem.hemispheres);
        for (int64_t side = 0; side < mem.hemispheres; ++side)
            engines.emplace_back(memory, dataRxDepth(ddr), lanes,
                                 side * hw::kC2cStreamsPerDirection);
        int64_t pending = channels * vectors;
        for (int64_t cycle = 0; remainingCycles > 0; ++cycle) {
            --remainingCycles;
            for (int64_t side = 0; side < mem.hemispheres; ++side) {
                auto &engine = engines[side];
                // Each hemisphere's DMA ICU issues one stripe per cycle.
                if (cycle < lanes) {
                    const auto stripe = trial * channels + side * lanes + cycle;
                    const auto base = stripe * vectors * mem.bytes_per_word;
                    engine.issue(C2cDmaInstruction::Load(base, vectors, mem.bytes_per_word, 0, cycle));
                }
                for (int64_t lane = 0; lane < lanes; ++lane) {
                    if (!engine.receive_ready(lane)) continue;
                    engine.pop_received(lane);
                    --pending;
                }
                engine.tick();
            }
            memory.tick();
            if (pending == 0) return cycle + 1;
        }
        return 0;
    };
    ReadCurve curve;
    curve.shortBytes = shortVectors * channels * mem.bytes_per_word;
    for (int64_t trial = 0; trial < ReadCurve::trials; ++trial) {
        const auto first = timePage(shortVectors, trial);
        const auto last = timePage(3 * shortVectors, trial);
        if (!first || !last) return {};
        curve.shortCycles += first;
        curve.longCycles += last;
    }
    return curve.longCycles > curve.shortCycles ? curve : ReadCurve{};
}

inline ReadCurve readCurve(const target::LPUTargetModel &model) {
    const auto &ddr = model.external_memory();
    const auto key = std::make_tuple(
        AxiProfile::abi(),
        model.memory().hemispheres, model.memory().bytes_per_word,
        model.memory().sram_depth_rows, lanesPerSide(model),
        model.streams().c2c_bytes_per_stream_per_cycle, ddr.lpu_clock_mhz,
        ddr.ddr_peak_bandwidth_mbytes_per_second, ddr.ddr_request_queue_depth,
        dataRxDepth(ddr), ddr.ddr_read_latency_cycles,
        ddr.ddr_read_latency_jitter_cycles, ddr.ddr_latency_random_seed);
    // A compiler worker generally processes one target at a time. Keep just
    // the last one so a process compiling many targets has bounded storage.
    static thread_local auto cached = std::make_pair(key, sampleReadCurve(model));
    if (cached.first != key) cached = std::make_pair(key, sampleReadCurve(model));
    return cached.second;
}
} // namespace projection_transfer

inline int64_t projectionTransferLowerBound(const target::LPUTargetModel &model, int64_t bytes) {
    if (bytes <= 0) return 0;
    const auto &ddr = model.external_memory();
    const auto vectorBytes = model.memory().bytes_per_word;
    const int64_t vectors = llvm::divideCeil(bytes, vectorBytes);
    const int64_t beats = llvm::divideCeil(vectorBytes, model.streams().c2c_bytes_per_stream_per_cycle);
    const auto channels = model.memory().hemispheres * projection_transfer::lanesPerSide(model);
    const auto credits = std::min(ddr.ddr_request_queue_depth, channels * projection_transfer::dataRxDepth(ddr));
    const int64_t wire = llvm::divideCeil(vectors * vectorBytes * ddr.lpu_clock_mhz,
                                          ddr.ddr_peak_bandwidth_mbytes_per_second);
    const int64_t fabric = llvm::divideCeil(vectors * beats, channels);
    const int64_t waves = llvm::divideCeil(vectors, credits);
    return std::max(ddr.ddr_read_latency_cycles + std::max(wire, fabric),
                    waves * (ddr.ddr_read_latency_cycles + beats));
}

inline int64_t estimateProjectionTransferCycles(const target::LPUTargetModel &model, int64_t bytes) {
    if (bytes <= 0) return 0;
    const auto floor = projectionTransferLowerBound(model, bytes);
    const auto curve = projection_transfer::readCurve(model);
    if (!curve.shortBytes) return std::max(floor, model.external_read_transfer_cycles(bytes));
    return std::max(floor, curve.cycles(bytes));
}

// Keep the target's scheduling allowance separate from the measured service
// rate. The CModel DDR arbiter itself receives the physical peak bandwidth.
inline int64_t projectionTransferGuardCycles(const target::LPUTargetModel &model, int64_t bytes) {
    return std::max(estimateProjectionTransferCycles(model, bytes),
                    model.external_read_transfer_cycles(bytes));
}
} // namespace ftlpu::compiler::plan
