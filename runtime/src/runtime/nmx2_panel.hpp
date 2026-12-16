#pragma once
#include "ftlpu/mxm/program.hpp"
#include <algorithm>

namespace ftlpu::software::runtime::nmx2 {

constexpr unsigned tile = hw::kMxmColumns;
constexpr unsigned distance = hw::kMemGroups + hw::kC2cToSxmStreamRegisterColumns;
constexpr unsigned result_latency = 7;

constexpr unsigned swiglu_rows = 4096 / 2; // activation and cast per vector

// Split on whole output panels before striping M. A K reduction larger
// than SRAM instead spans successive pages of the same accumulator.
inline unsigned weight_page_rows(unsigned rows, unsigned k, unsigned swiglu_m = 0)
{
    constexpr unsigned depth = hw::kSramDepthRows;
    if (k > depth) return depth;
    unsigned groups = depth / k;
    if (swiglu_m)
        groups = std::min(groups, std::max(1u, swiglu_rows / swiglu_m));
    return std::min(rows, groups * k);
}

struct PanelTiming {
    unsigned load, compute, backend;
};

// Static matrices use explicit counts. Expert tasks multiply a single row by
// valid_rows and select their weight buffer when the routing engine launches.
inline PanelTiming append_panel(MxmProgram& mxm, unsigned load, unsigned rows,
                                unsigned interval, rtl::WeightFormat format,
                                rtl::BackendOperation op, bool bf16, bool task = false,
                                std::uint16_t accumulator = 0)
{
    const unsigned compute = load + tile + 16;
    const unsigned backend = compute + 4 * hw::kTileRows + 7;
    mxm.runs.push_back({MxmStream::Load, load, 1, 1,
                        rtl::LoadInstruction{}.encode(), 0, false, task});
    mxm.runs.push_back({MxmStream::Dequant, load, tile, 1,
                        rtl::DequantInstruction{format, false}.encode()});
    mxm.runs.push_back({MxmStream::Compute, compute, rows, interval,
                        rtl::ComputeInstruction{8, false}.encode(), 0, task, task});
    mxm.runs.push_back({MxmStream::Backend, backend, rows, interval,
                        rtl::BackendInstruction{op, accumulator, bf16}.encode({}),
                        op == rtl::BackendOperation::DirectOut ? 0 : 1, task});
    return {load, compute, backend};
}

} // namespace ftlpu::software::runtime::nmx2
