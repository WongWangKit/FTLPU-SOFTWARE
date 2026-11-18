#include "ftlpu/mem/slice.hpp"
#include "ftlpu/vxm/lane.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>

using namespace ftlpu;

static void put(VxmLane::StreamBytes& streams, std::size_t offset, std::uint16_t bits)
{
    streams[offset] = static_cast<std::uint8_t>(bits);
    streams[offset + 1] = static_cast<std::uint8_t>(bits >> 8);
}

int main()
{
    VxmLane lane;
    lane.set_chain_depth(VxmChainDepth::Four);
    VxmLane::Configs capture{}, multiply{};
    for (std::size_t base : {0, 4}) {
        const VxmLaneAluInstruction head{VxmAluOpcode::Bypass,
            VxmLaneOperand::StreamBFloat16(), VxmLaneOperand::Imm(0),
            VxmAluPrecision::Float32};
        const VxmLaneAluInstruction pass{VxmAluOpcode::Bypass,
            VxmLaneOperand::Previous(), VxmLaneOperand::Imm(0),
            VxmAluPrecision::Float32};
        capture[base] = multiply[base] = head;
        capture[base + 1] = multiply[base + 1] = pass;
        capture[base + 2] = multiply[base + 2] = pass;
        auto tail = pass;
        tail.local_scalar_write = true;
        capture[base + 3] = tail;
        tail.local_scalar_write = false;
        tail.operation = VxmAluOpcode::Multiply;
        tail.rhs = VxmLaneOperand::Acc();
        tail.output_type = VxmCastTarget::BFloat16;
        tail.output_stream = lane.fixed_output_stream_for_stage(base + 3);
        multiply[base + 3] = tail;
        for (std::size_t stage = base; stage < base + 4; ++stage) {
            lane.validate_broadcast_instruction(stage, *capture[stage]);
            lane.validate_broadcast_instruction(stage, *multiply[stage]);
        }
    }
    // One position and frequency. Both heads execute on the same VXM half;
    // cos and sin are delivered to its own C3 scalar registers.
    using Format = VxmDataFormat;
    MemSlice<std::uint16_t> cos({Format::float_to_bf16_bits(0.75f)}, 1);
    MemSlice<std::uint16_t> sin({Format::float_to_bf16_bits(-0.5f)}, 1);
    cos.issue(MemInstruction::Read(0, 0));
    sin.issue(MemInstruction::Read(0, 8));
    cos.tick();
    sin.tick();
    VxmLane::StreamBytes coefficients{};
    put(coefficients, 0, cos.output().value().word.data);
    put(coefficients, 8, sin.output().value().word.data);
    lane.set_stream_inputs(coefficients);
    for (int tick = 0; tick < 12; ++tick) lane.tick(capture);
    if (lane.local_scalar(3) != 0.75f || lane.local_scalar(7) != -0.5f)
        throw std::runtime_error("the coefficient reads did not reach the local scalar registers");

    for (auto values : {std::array{4.0f, 2.0f}, std::array{8.0f, -6.0f}}) {
        VxmLane::StreamBytes activation{};
        put(activation, 0, Format::float_to_bf16_bits(values[0]));
        put(activation, 8, Format::float_to_bf16_bits(values[1]));
        lane.set_stream_inputs(activation);
        std::array<float, 2> actual{};
        std::size_t products = 0;
        for (int tick = 0; tick < 12; ++tick) {
            lane.tick(multiply);
            for (const auto& output : lane.outputs()) {
                const auto bits = static_cast<std::uint16_t>(output.bytes[0] | (output.bytes[1] << 8));
                actual[output.stream == lane.fixed_output_stream_for_stage(3) ? 0 : 1]
                    = Format::bf16_bits_to_float(bits);
                ++products;
            }
        }
        if (products != 2 || actual != std::array{values[0] * 0.75f, values[1] * -0.5f})
            throw std::runtime_error("the second head did not consume the cached coefficients");
    }
    std::cout << "same-half CModel: 2 coefficient reads, 2 heads, 4 correct products\n";
}
