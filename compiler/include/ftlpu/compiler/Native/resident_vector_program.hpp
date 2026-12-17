#pragma once
#include "ftlpu/compiler/Native/resident_vector_timing.hpp"
#include "ftlpu/software/runtime/stream_timing.hpp"
#include "ftlpu/software/runtime/vxm_top512_program.hpp"
#include "ftlpu/system/tsp_slice_system.hpp"
#include "ftlpu/vxm/program.hpp"
#include <array>
#include <bit>
#include <stdexcept>

namespace ftlpu::compiler::native {
namespace vector_layout = software::runtime::vxm512;

// FP32 input consists of a stream pair, low then high half. Each input
// may advance per term, per output or per group of output vectors.
struct VectorRead {
    vector_layout::Planes planes;
    unsigned term_stride = 1, output_stride = 0;
    unsigned group_size = 0, group_stride = 0;
};

enum class VectorOperandKind { Immediate, Auxiliary, Accumulator, Original, StreamFloat32 };
struct VectorOperand {
    VectorOperandKind kind;
    float immediate = 0;
    static constexpr VectorOperand Imm(float value) { return {VectorOperandKind::Immediate, value}; }
    static constexpr VectorOperand Aux() { return {VectorOperandKind::Auxiliary}; }
    static constexpr VectorOperand Acc() { return {VectorOperandKind::Accumulator}; }
    static constexpr VectorOperand Original() { return {VectorOperandKind::Original}; }
    static constexpr VectorOperand StreamFloat32() { return {VectorOperandKind::StreamFloat32}; }
};

struct VectorStage {
    rtl::VxmOperation operation;
    VectorOperand rhs = VectorOperand::Imm(0);
};

template<std::size_t Length>
void emit_fp32_vector(software::runtime::BinaryProgram &page,
                      const std::array<VectorStage, Length> &stages,
                      VectorRead lhs, VectorRead rhs, vector_layout::Planes dest,
                      unsigned terms, unsigned outputs, bool accumulate) {
    using namespace software::runtime;
    using S = VectorOperandKind;
    using Op = rtl::VxmOperation;
    static_assert(Length == 2 || Length == 4 || Length == 8);
    if (!terms || terms > 1023 || !outputs || outputs > kVxmProgramMaxRuns)
        throw std::invalid_argument("FP32 vector dimensions exceed native VXM command capacity");
    VxmCommand command;
    command.resident.accumulate = accumulate;
    command.resident.output_each = !accumulate;
    command.resident.count = terms;
    auto &config = command.resident.config;
    config.global.chain = std::countr_zero(unsigned(Length)) - 1;
    config.global.lhs = config.global.rhs = config.global.compute = rtl::Format::Fp32;
    config.global.lhs_bits = config.global.rhs_bits = 1;
    unsigned multiplies = 0;
    for (unsigned q = 0; q < Length; ++q) {
        const auto &stage = stages[q];
        const auto op = stage.operation;
        if (op == Op::Multiply) ++multiplies;
        unsigned rc = 0;
        if (stage.rhs.kind == S::Immediate) {
            rc = q ? 2 : 1;
            command.immediate[q] = std::bit_cast<uint32_t>(stage.rhs.immediate);
        } else if (q && stage.rhs.kind == S::Auxiliary) rc = 1;
        else if (q && stage.rhs.kind == S::Accumulator && accumulate && q + 1 == Length) rc = 3;
        else if (stage.rhs.kind != (q ? S::Original : S::StreamFloat32))
            throw std::invalid_argument("unroutable resident FP32 operand");
        config.active[q] = true;
        config.words[q] = unsigned(op) | (rc << (q % 2 ? 3 : 5));
    }
    validate_vxm_command(command);

    constexpr unsigned arrival = hw::kSystemStreamRegisterColumns + hw::kTileRows + 2;
    const auto timing = resident_vector_timing(arrival, hw::kTileRows, terms, Length, true,
                                               multiplies, 0, false, 1);
    const auto period = unsigned(timing.frame), interval = unsigned(timing.ii);
    // The stream fabric carries no operand tags. Opening the input at
    // fragment start can capture a preceding FIFO sweep on the same SR.
    // Native SL0 configures at issue+1, executes at +3 and samples at +4.
    // The other tiles inherit the same skew as the MEM read wave.
    constexpr unsigned command_to_input = 4;
    static_assert(arrival >= command_to_input);
    VxmProgram program;
    for (unsigned i = 0; i < outputs; ++i)
        program.runs.push_back({i * period + arrival - command_to_input, command, false});
    page.native_compute_images.push_back({NativeComputeImage::Kind::Vxm, 0,
                                          encode_vxm_program_image(program)});
    const auto topology = make_configured_stream_layout();
    for (unsigned b = 0; b < 4; ++b) {
        const auto read = [&](RoutingPlane src, unsigned mirror, unsigned arg, unsigned first,
                              unsigned count, unsigned term_stride, unsigned output_stride) {
            const auto delay = ftlpu::software::stream_timing::issue_distance(
                topology.mem_ports.output_column(src.slice, StreamDirection::West), topology.vxm_input.column);
            IcuMacroSchedule s;
            s.start_cycle = first * period + arrival + mirror + b / 2 - delay;
            s.inner_count = terms;
            s.inner_interval = interval;
            s.inner_stride = term_stride;
            s.outer_count = count;
            s.outer_interval = period;
            s.outer_stride = output_stride;
            s.induction_target = IcuInductionTarget::MemAddress;
            const auto queue = InstructionControlUnit::mem_queue(static_cast<Hemisphere>(src.hemisphere),
                                                                 src.slice, src.bank);
            vector_layout::emit(page, QueueKind::Mem, queue, vector_layout::mem_cmd(
                MemInstruction::Read(src.base_row, StreamId::West(16 * mirror + 2 * arg + b % 2))), s);
        };
        for (unsigned arg = 0; arg < 2; ++arg) {
            const auto &operand = arg ? rhs : lhs;
            const auto group = operand.group_size ? operand.group_size : outputs;
            for (unsigned first = 0; first < outputs; first += group) {
                auto src = operand.planes[b];
                src.base_row += (first / group) * operand.group_stride;
                read(src, 0, arg, first, std::min(group, outputs - first),
                     operand.term_stride, operand.output_stride);
            }
            // The mirrored chain accepts a complete bundle one edge later.
            read({0, 4 * arg + b, 0, 0}, 1, arg, 0, outputs, 0, 0);
        }
        const auto dst = dest[b];
        const auto delay = ftlpu::software::stream_timing::issue_distance(topology.vxm_output.column,
            topology.mem_ports.input_column(dst.slice, StreamDirection::East));
        IcuMacroSchedule s;
        s.start_cycle = (accumulate ? (terms - 1) * interval : 0) + arrival + timing.latency + delay + b / 2;
        s.inner_count = accumulate ? 1 : terms;
        s.inner_interval = interval;
        s.inner_stride = 1;
        s.outer_count = outputs;
        s.outer_interval = period;
        s.outer_stride = s.inner_count;
        s.induction_target = IcuInductionTarget::MemAddress;
        vector_layout::emit(page, QueueKind::Mem, vector_layout::queue(dst),
            vector_layout::mem_cmd(MemInstruction::Write(dst.base_row, StreamId::East(Length - 2 + b % 2))), s);
        page.max_cycle = std::max<std::size_t>(page.max_cycle, s.start_cycle + (outputs - 1) * period
                                             + (s.inner_count - 1) * interval + hw::kTileRows);
    }
    page.max_cycle = std::max<std::size_t>(page.max_cycle, outputs * period);
}
} // namespace ftlpu::compiler::native
