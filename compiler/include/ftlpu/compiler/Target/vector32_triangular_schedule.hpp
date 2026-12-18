#pragma once
#include "ftlpu/compiler/Target/vector32_triangular_solve.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Analysis/affine_domains.hpp"
#include "ftlpu/sxm/instruction.hpp"
#include "ftlpu/compiler/Native/resident_vector_timing.hpp"
#include "ftlpu/software/runtime/stream_timing.hpp"
#include "ftlpu/software/runtime/sxm_timing.hpp"
#include "ftlpu/system/stream_topology_builder.hpp"
#include "ftlpu/vxm/program.hpp"

namespace ftlpu::compiler {
struct Vector32SolveMemIssue {
    std::size_t side, slice, cycle;
    MemAddressDomain instruction;
};
struct Vector32SolveVxmIssue {
    std::size_t queue, cycle;
    SolveStage instruction;
};
struct Vector32SolveSxmIssue {
    std::size_t side, cycle, count, interval;
    SxmInstruction instruction;
};
struct Vector32SolveSchedule {
    std::vector<Vector32SolveMemIssue> mem;
    std::vector<Vector32SolveVxmIssue> vxm;
    std::vector<Vector32SolveSxmIssue> sxm;
    VxmProgram resident;
    std::size_t end_cycle = 0;
};

// Resident chunk32 solve. Two hemispheres own alternating 32-value blocks.
// Slice pairs: D=0/1, B=2/3, expanded -L=4/5, one=6/7. Each pair stores
// low/high BF16 bytes. Slices 8/9 hold optional packed coefficients.
// Scratch 10..13 keeps both FP32 beats until the native BF16 conversion.
inline Vector32SolveSchedule schedule_vector32_triangular_solve(
    std::size_t width, bool packed_coefficients=false) {
    if (hw::kPhysicalVectorBytes != 32 || width % 64)
        throw std::invalid_argument("mirrored resident solve requires pairs of 32-value blocks");
    using software::stream_timing::issue_distance;
    namespace fifo = software::sxm_timing::wide_tile;
    Vector32SolveSchedule result;
    const auto layout = make_configured_stream_layout();
    const auto blocks = width / 64;
    constexpr std::size_t lead = hw::kSystemStreamRegisterColumns + hw::kTileRows + 2;
    std::size_t start = lead;
    auto memory = [&](std::size_t side, std::size_t slice, std::size_t cycle,
                      std::size_t count, std::size_t interval, std::size_t address,
                      std::int64_t stride, StreamId stream, bool write) {
        AffineLoopDomain loop{0,{count,1,1},{interval,1,1}};
        const auto rows = MemAddressPattern::Affine(address,{stride,0,0});
        result.mem.push_back({side,slice,cycle,write
            ? MemAddressDomain::Write(loop,rows,stream)
            : MemAddressDomain::Read(loop,rows,stream)});
    };
    if (packed_coefficients) {
        if (!hw::config::kSxmUseFifo)
            throw std::invalid_argument("packed solve coefficients require FIFO transpose");
        // Repeat row i across a complete input tile. Only the first i
        // transposed words belong to the strict lower triangle.
        constexpr auto edge = hw::kMemGroups + hw::kC2cToSxmStreamRegisterColumns;
        for (unsigned i=1; i<32; ++i, start+=32) {
            for (unsigned side=0; side<2; ++side) {
                result.sxm.push_back({side,start,1,32,SxmInstruction::FifoTranspose({16},{32})});
                for (unsigned b=0; b<2; ++b) {
                    memory(side,8+b,start-edge+(8+b)/hw::kMemSlicesPerGroup,
                           32,1,i,0,StreamId::East(16+b),false);
                    memory(side,4+b,start+fifo::output_offset+edge-(4+b)/hw::kMemSlicesPerGroup,
                           i,1,i*(i-1)/2,1,StreamId::West(b),true);
                }
            }
        }
        start += fifo::execution_cycles + edge + lead;
    }
    for (const auto& task : plan_vector32_triangular_solve(32,width)) {
        const auto dot = native::resident_vector_timing(lead, hw::kTileRows, task.terms(), 2, false, 1, 0, false);
        const auto cast = native::resident_vector_timing(lead, hw::kTileRows, 1, 2, true, 0, 0, false);
        const auto last = start + task.row*dot.ii;
        const auto cast_input = start + dot.frame;
        const auto row = task.row*blocks + task.block/2;
        VxmCommand mac;
        auto& m = mac.resident.config;
        m.active[0] = m.active[1] = true;
        m.global.compute = rtl::Format::Fp32;
        m.global.lhs = m.global.rhs = rtl::Format::Bf16;
        m.words[0] = unsigned(rtl::VxmOperation::Multiply);
        m.words[1] = unsigned(rtl::VxmOperation::Add) | (3u << 3);
        mac.resident.accumulate = true;
        mac.resident.count = task.terms();
        mac.resident.interval = dot.ii;
        VxmCommand narrow;
        auto& c = narrow.resident.config;
        c.active[0] = c.active[1] = true;
        c.global.compute = c.global.rhs = rtl::Format::Bf16;
        c.global.lhs = rtl::Format::Fp32;
        c.global.lhs_bits = 1;
        c.words[0] = 1u << 5;
        narrow.immediate[0] = 0;
        // SL0 accepts the first input four edges after the resident launch.
        result.resident.runs.push_back({std::uint32_t(start-4),mac,false});
        result.resident.runs.push_back({std::uint32_t(cast_input-4),narrow,false});
        for (unsigned side=0; side<2; ++side) {
            auto read = [&](unsigned slice, std::size_t arrival, std::size_t count,
                            std::size_t address, std::int64_t stride, unsigned stream) {
                const auto delay = issue_distance(layout.mem_ports.output_column(slice,StreamDirection::West),
                                                  layout.vxm_input.column);
                memory(side,slice,arrival-delay,count,dot.ii,address,stride,StreamId::West(side*16+stream),false);
            };
            auto write = [&](unsigned slice, std::size_t ready, std::size_t address, unsigned stream) {
                const auto delay = issue_distance(layout.vxm_output.column,
                                                  layout.mem_ports.input_column(slice,StreamDirection::East));
                memory(side,slice,ready+delay,1,1,address,0,StreamId::East(side*8+stream),true);
            };
            for (unsigned b=0; b<2; ++b) {
                if (task.row) {
                    read(b,start,task.row,task.block/2,blocks,b);
                    read(4+b,start,task.row,task.coefficient_word(0),1,2+b);
                }
                read(2+b,last,1,row,0,b);
                read(6+b,last,1,0,0,2+b);
                for (unsigned beat=0; beat<2; ++beat) {
                    const auto scratch = 10+beat*2+b;
                    write(scratch,last+dot.latency+beat,0,b);
                    read(scratch,cast_input+beat,1,0,0,b);
                }
                write(b,cast_input+cast.latency,row,b);
            }
        }
        start = cast_input + cast.frame;
    }
    result.end_cycle = start;
    return result;
}
} // namespace ftlpu::compiler
