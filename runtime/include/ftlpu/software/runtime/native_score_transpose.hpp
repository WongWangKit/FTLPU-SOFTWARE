#pragma once

#include "ftlpu/routing/instruction.hpp"
#include "ftlpu/software/runtime/stream_timing.hpp"
#include "ftlpu/sxm/config.hpp"
#include "ftlpu/system/tsp_slice_system.hpp"
#include <algorithm>

namespace ftlpu::software::runtime {

// Pack two byte planes of [token, expert] into the RCU's chain-major score
// workspace. One output vector holds the same expert for every token lane.
template<class EmitMem, class EmitSxm>
std::size_t pack_native_score_pair(const RoutingTensorView& source,
    const RouteVxmSelectSchedule& schedule, std::size_t offset, std::size_t plane,
    std::size_t cycle, EmitMem&& mem, EmitSxm&& sxm) {
    constexpr auto S = sxm_config::superlanes, K = sxm_config::lanes, W = S*K;
    // Both MEM input streams below are contiguous, one vector per beat.
    static_assert(sxm_config::transpose_issue_interval == K);
    static_assert(sxm_config::rotate_issue_interval == 1);
    const auto side = static_cast<Hemisphere>(source.planes[plane].hemisphere);
    const auto layout = make_configured_stream_layout();
    const auto east = StreamDirection::East, west = StreamDirection::West;
    const auto read_delay = [&](const RoutingPlane& p) {
        return stream_timing::issue_distance(layout.mem_ports.output_column(p.slice, east),
            layout.sxm_ports.input_column(east));
    };
    const auto write_delay = [&](const RoutingPlane& p) {
        return stream_timing::issue_distance(layout.sxm_ports.output_column(west),
            layout.mem_ports.input_column(p.slice, west));
    };
    const auto pitch = schedule.workspace_blocks(source.columns);
    const auto guard = 2 * hw::kSystemStreamRegisterColumns + S + 2;
    for (std::size_t t = 0; t < source.rows; t += W) {
        for (std::size_t e = 0; e < source.columns; e += W) {
            const auto base = offset + (t / W) * pitch + e / K;
            // First transpose K input rows in each superlane. Store each
            // transposed column j directly in the SRAM owned by its chain.
            const auto first = cycle;
            for (std::size_t block = 0; block < S; ++block) {
                sxm(side, cycle, SxmInstruction::LocalTranspose(
                    {StreamId::East(0).packed()}, {StreamId::West(2).packed()}));
                cycle += sxm_config::transpose_issue_interval;
            }
            for (std::size_t byte = 0; byte < 2; ++byte) {
                const auto& src = source.planes[plane+byte];
                const auto live = std::min<std::size_t>(source.rows-t, W);
                mem(src, first-read_delay(src), MemInstruction::Read(
                    source.row(t,e,plane+byte), StreamId::East(byte)),live,1,source.token_stride);
                if (live < W)
                    mem(src, first+live-read_delay(src), MemInstruction::Read(
                        source.row(source.rows-1,e,plane+byte), StreamId::East(byte)),W-live,1,0);
                for (std::size_t j=0;j<K;++j) {
                    const auto& dst = schedule.score_planes[j*4+plane+byte];
                    if ((dst.base_row + base) % S)
                        throw std::invalid_argument("native score workspace requires an aligned diagonal row group");
                    mem(dst, first+sxm_config::transpose_latency+j+write_delay(dst), MemInstruction::Write(
                        dst.base_row+base, StreamId::West(2+byte)),S,K,1);
                }
            }
            cycle += guard + sxm_config::transpose_latency;
            // Transpose the S-by-S matrix of superlane blocks in place. All
            // S diagonal reads reach the switch before writeback of that chain.
            for (std::size_t j = 0; j < K; ++j) {
                for (std::size_t h = 0; h < S; ++h) {
                    const auto shift = (S-h)%S;
                    sxm(side, cycle+h, SxmInstruction::VectorRotate(
                        {StreamId::East(20).packed()}, {StreamId::West(6).packed()}, shift));
                }
                for (std::size_t byte=0;byte<2;++byte) {
                    const auto& dst=schedule.score_planes[j*4+plane+byte];
                    const auto row=dst.base_row+base;
                    const auto load=cycle-read_delay(dst);
                    mem(dst,load,MemInstruction::DiagonalRead(row,StreamId::East(20+byte)),1,1,0);
                    mem(dst,load+1,MemInstruction::DiagonalRead(row+S-1,StreamId::East(20+byte)),S-1,1,-1);
                    mem(dst,cycle+sxm_config::rotate_latency+write_delay(dst),MemInstruction::DiagonalWrite(row,StreamId::West(6+byte)),S,1,1);
                }
                cycle += S;
            }
            cycle += guard;
        }
    }
    return cycle;
}
} // namespace ftlpu::software::runtime
