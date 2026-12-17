#pragma once
#include "ftlpu/compiler/Target/vector32_triangular_solve.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Analysis/affine_domains.hpp"
#include "ftlpu/sxm/instruction.hpp"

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
    std::size_t end_cycle = 0;
};

// Resident chunk32 solve. Two hemispheres own alternating 32-value blocks.
// Slice pairs: D=0/1, B=2/3, expanded -L=4/5, one=6/7. Each pair stores
// low/high BF16 bytes; lane coordinates stay unchanged throughout the solve.
// All operands arrive via MEM, including coefficients. No SXM is required.
// Conservative task spacing is intentional until correctness is established.
inline Vector32SolveSchedule schedule_vector32_triangular_solve(
    std::size_t width, bool packed_coefficients=false) {
    if (width % 64) throw std::invalid_argument("mirrored resident solve requires pairs of 32-value blocks");
    Vector32SolveSchedule result;
    const auto blocks_per_side = width / 64;
    std::size_t start = 32;
    if (packed_coefficients) {
        throw std::invalid_argument("packed solve coefficients require SXM row broadcast");
    }
    for (const auto& task : plan_vector32_triangular_solve(32, width)) {
        std::size_t queue_cursor[2] = {start-1,start-1};
        for (const auto& packet : task.packets())
            result.vxm.push_back({packet.queue,queue_cursor[packet.queue]++,packet.instruction});
        for (std::size_t side=0; side<2; ++side)
            for (std::size_t byte=0; byte<2; ++byte) {
                auto memory = [&](std::size_t slice, std::size_t cycle,
                                  std::size_t count, std::size_t address,
                                  std::int64_t stride, std::size_t stream, bool write=false) {
                    AffineLoopDomain loop{0,{count,1,1},{1,1,1}};
                    const auto addr=MemAddressPattern::Affine(address,{stride,0,0});
                    // Callers express the group-0 issue time. Other groups
                    // need earlier reads so both operand bundles coincide.
                    const auto hop = slice / hw::kMemSlicesPerGroup;
                    result.mem.push_back({side,slice,write ? cycle+hop : cycle-hop,write
                        ? MemAddressDomain::Write(loop,addr,StreamId::East(stream))
                        : MemAddressDomain::Read(loop,addr,StreamId::West(stream))});
                };
                const auto block=task.block/2;
                if (task.row) {
                    memory(byte,start-1,task.row,block,blocks_per_side,side*16+byte);
                    memory(4+byte,start-1,task.row,packed_coefficients?task.row*32:task.row*(task.row-1)/2,1,side*16+2+byte);
                }
                memory(2+byte,start+task.row-1,1,task.row*blocks_per_side+block,0,side*16+byte);
                memory(6+byte,start+task.row-1,1,0,0,side*16+2+byte);
                // The registered multiply, accumulator and BF16 output reach
                // group-0 MEM's read boundary three cycles after input issue.
                memory(byte,start+task.row+3,1,task.row*blocks_per_side+block,0,side*8+byte,true);
            }
        start += 80;
    }
    result.end_cycle = start;
    return result;
}
} // namespace ftlpu::compiler
