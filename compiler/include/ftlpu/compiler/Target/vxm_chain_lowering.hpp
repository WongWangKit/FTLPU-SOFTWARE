#pragma once

#include "llvm/ADT/StringRef.h"
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ftlpu::compiler::target {

template <typename Op>
inline void validateVxmChainControls(Op op)
{
    if (op.getLhsStreamTap().value_or(false) || op.getRhsStreamTap().value_or(false)
        || op.getAccumulatorResetFirst().value_or(false)
        || op.getAccumulatorEmitLast().value_or(false))
        throw std::runtime_error("explicit-SR tap/terminal controls are not encoded by chain VXM; split or re-lower the operation");
}

} // namespace ftlpu::compiler::target
