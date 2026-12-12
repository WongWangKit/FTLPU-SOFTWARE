#pragma once
#include "ftlpu/mxm/program.hpp"

namespace ftlpu::software::runtime::nmx2 {

constexpr unsigned tile = 32;
constexpr unsigned distance = hw::kMemGroups + hw::kC2cToSxmStreamRegisterColumns;
constexpr unsigned result_latency = 7;

struct PanelTiming {
    unsigned load, compute, backend;
};

// Static matrices use explicit counts. Expert tasks multiply a single row by
// valid_rows and select their weight buffer when the routing engine launches.
inline PanelTiming append_panel(MxmProgram& mxm, unsigned load, unsigned rows,
                                unsigned interval, rtl::WeightFormat format,
                                rtl::BackendOperation op, bool bf16, bool task = false)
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
                        rtl::BackendInstruction{op, 0, bf16}.encode({}),
                        op == rtl::BackendOperation::DirectOut ? 0 : 1, task});
    return {load, compute, backend};
}

} // namespace ftlpu::software::runtime::nmx2
