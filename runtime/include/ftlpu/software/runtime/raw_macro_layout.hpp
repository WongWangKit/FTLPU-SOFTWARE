#pragma once
#include "ftlpu/core/hardware_params.hpp"
#include <cstdint>

namespace ftlpu::software::runtime {
// The bitstream container keeps its own format version. Operand widths in
// the packed words follow the executable's target-specific ICU layout.
constexpr bool supports_raw_macro_layout(std::uint32_t version) {
    return version == hw::kIcuIsaLayoutVersion && (version == 1 || version == 3);
}
}
