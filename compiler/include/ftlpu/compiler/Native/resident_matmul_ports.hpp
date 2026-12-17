#pragma once
#include <array>
#include <stdexcept>
#include "ftlpu/core/stream.hpp"
#include "ftlpu/mxm/program.hpp"

namespace ftlpu::compiler::native {

// Contiguous planar byte groups on one West resident route. MEM has to
// use the same stream indices as the MXM instruction and program header.
struct ResidentMxmPorts {
    unsigned activation = 8;
    unsigned weight = 0;
    unsigned parameters = 1;
    unsigned result = 16;

    static constexpr unsigned overlap_streams = 24;
    static ResidentMxmPorts choose(bool overlap) {
        // E0..7 and W16..19 are live on the mirrored vector path. Raw
        // BF16 E6/E7 are fixed and reuse that path after its last beat.
        return overlap ? ResidentMxmPorts{8, 10, 11, 20} : ResidentMxmPorts{};
    }

    void bind(MxmProgram& program) const {
        program.weight_q_stream = weight;
        for (unsigned i = 0; i < program.parameter_streams.size(); ++i)
            program.parameter_streams[i] = parameters + i;
        program.result_stream = static_cast<unsigned>(StreamId::West(result).packed());
    }

    void verify(unsigned streams, bool overlap) const {
        MxmProgram program;
        bind(program);
        (void)mxm_program_config(program);
        if (streams > hw::kStreamsPerDirection || result + 4 > streams ||
            (overlap && result < 20 && result + 4 > 16))
            throw std::invalid_argument("resident MatMul result stream conflicts with target or SwiGLU");
        std::array<bool, hw::kStreamsPerDirection> used{};
        if (overlap)
            for (unsigned i = 0; i < 8; ++i) used[i] = true;
        // Operand precision may vary within one device program. Preserve
        // the physical raw weight pair for every stage.
        used[rtl::Config::raw_weight_lo] = used[rtl::Config::raw_weight_hi] = true;
        auto reserve = [&](unsigned stream) {
            if (stream >= streams || used[stream])
                throw std::invalid_argument("resident MatMul ingress stream collision or out of range");
            used[stream] = true;
        };
        reserve(activation);
        reserve(activation + 1);
        reserve(weight);
        for (auto stream : program.parameter_streams) reserve(stream);
    }
};
} // namespace ftlpu::compiler::native
