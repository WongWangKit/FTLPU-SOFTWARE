#pragma once
#include "ftlpu/compiler/Native/matmul_plan.hpp"
#include "ftlpu/compiler/Native/resident_vector_timing.hpp"

namespace ftlpu::compiler::native {

// Both the cost model and emission use the same controller timing. The
// estimator runs before the allocator, so it cannot assume a local MEM port.
struct SwiGLUFrame {
    static constexpr unsigned input = hw::kSystemStreamRegisterColumns + hw::kTileRows + 2;
    ResidentVectorTiming activation, cast;

    SwiGLUFrame(unsigned rows, bool bf16)
        : activation(resident_vector_timing(input, hw::kTileRows, rows, 8, !bf16, 2, 2, false, 1)),
          cast(resident_vector_timing(input, hw::kTileRows, rows, 2, true, 0, 0, false, 1)) {}
};

struct SwiGLURelease {
    uint64_t input_queues = 0, raw_weight_port = 0;

    uint64_t next_projection(uint64_t ready, unsigned first_write, bool raw) const {
        if (input_queues > first_write)
            ready = std::max(ready, input_queues - first_write);
        if (raw) ready = std::max(ready, raw_weight_port);
        return ready;
    }
};

// One contiguous K chain on the resident input and weight ports. A row
// here is a vector at the configured physical width. No cycle is exported
// as a wait for an external transfer.
struct ResidentGateUp {
    unsigned rows, k_tiles, groups;
    bool gate_w8, up_w8, bf16, ping_pong, overlap;

    static unsigned first_write(unsigned k, bool quantized, unsigned return_hops = 0) {
        const auto format = quantized ? rtl::WeightFormat::Int8 : rtl::WeightFormat::Bf16Direct;
        return k - matmul::tile + matmul::panel_lead(format) + matmul::backend_offset()
            + matmul::result_latency + return_hops;
    }

    unsigned duration(unsigned panels, bool quantized) const {
        matmul::ResidentTimeline timeline{0};
        timeline.ping_pong = ping_pong;
        const auto format = quantized ? rtl::WeightFormat::Int8 : rtl::WeightFormat::Bf16Direct;
        unsigned compute = 0;
        for (unsigned panel = 0; panel < panels; ++panel)
            for (unsigned k = 0; k < k_tiles; ++k)
                compute = timeline.next(rows, format, matmul::Reduction{true,true}.part(k,k_tiles),
                                        bf16).compute_cycle;
        return compute + matmul::backend_offset() + rows + matmul::result_latency + matmul::distance;
    }

    uint64_t estimate(unsigned batch) const {
        uint64_t mxm = 0, vector = 0;
        SwiGLURelease release;
        const auto write = first_write(k_tiles * matmul::tile, gate_w8);
        for (unsigned i = 0; i < groups; i += batch) {
            const auto panels = std::min(groups - i, batch);
            mxm = overlap ? release.next_projection(mxm, write, !gate_w8 || !up_w8) : vector;
            mxm += duration(panels, gate_w8) + duration(panels, up_w8);
            vector = std::max(mxm, vector);
            for (unsigned r = 0; r < panels * rows; r += matmul::vector_repeat) {
                const auto count = std::min(matmul::vector_repeat, panels * rows - r);
                const SwiGLUFrame frame(count, bf16);
                release.input_queues = vector + frame.input + 2 + unsigned(!bf16)
                    + (count - 1) * frame.activation.ii;
                vector += frame.activation.frame;
                release.raw_weight_port = vector + hw::kSystemStreamRegisterColumns;
                vector += frame.cast.frame;
            }
        }
        return vector;
    }

    // Grouping panels amortizes the instruction setup, but delays VXM.
    // Ties favor the larger batch as it uses fewer commands and MEM runs.
    unsigned choose_batch() const {
        if (!groups || !rows || !k_tiles) throw std::invalid_argument("empty Gate/Up region");
        unsigned best = groups;
        auto cycles = estimate(best);
        for (unsigned b = 1; b < groups; ++b) {
            const auto candidate = estimate(b);
            if (candidate < cycles || (candidate == cycles && b > best)) {
                cycles = candidate;
                best = b;
            }
        }
        return best;
    }
};

} // namespace ftlpu::compiler::native
