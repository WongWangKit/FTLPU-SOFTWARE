#pragma once
#include "ftlpu/software/runtime/stream_timing.hpp"
#include "ftlpu/system/icu.hpp"
#include "ftlpu/core/port_config.hpp"
#include "ftlpu/software/runtime/sxm_timing.hpp"
#include "ftlpu/sxm/config.hpp"
#include <algorithm>
#include <array>
#include <ostream>

namespace ftlpu::compiler::target {
// LPU32 WS output page. The FIFO transposes two byte planes together:
// one UE8M0 word fans out to all K lanes, once per output column.
// Runtime binding packing preserves every checkpoint byte and its precision.
struct PackedFp4Port {
    std::size_t firstSlice, bank, row;
};
struct PackedFp4Placement {
    Hemisphere side = Hemisphere::East;
    PackedFp4Port input{2,0,0};
    PackedFp4Port output{10,0,0};
    static constexpr unsigned weightSlice=4, scaleSlice=8;
};
inline std::size_t emitPackedFp4Page(std::ostream& ir, std::size_t blocks, bool compact, bool bindings=false,
        bool bf16=false, const PackedFp4Placement* region=nullptr) {
    throw std::invalid_argument("packed FP4 projection requires native MXM quantization lowering");
}

} // namespace ftlpu::compiler::target
