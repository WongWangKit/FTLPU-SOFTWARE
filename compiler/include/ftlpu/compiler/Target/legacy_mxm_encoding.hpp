#pragma once

#include "ftlpu/mxm/weight_dequantizer.hpp"
#include <stdexcept>

namespace ftlpu::compiler {
// Only the legacy MXM packet has a weight-input-mode field. Older CModel
// revisions included UE8M0 here. Native MXM describes it on its Parameter IQ.
template<class Mode = MxmWeightInputMode>
Mode legacy_mxm_fp4_mode()
{
    if constexpr (requires { Mode::PackedFp4Ue8m0; })
        return Mode::PackedFp4Ue8m0;
    throw std::invalid_argument("packed FP4/UE8M0 requires native MXM Parameter and Dequant queues");
}

template<class Mode>
bool legacy_mxm_is_fp4(Mode mode)
{
    if constexpr (requires { Mode::PackedFp4Ue8m0; })
        return mode == Mode::PackedFp4Ue8m0;
    return false;
}

template<class Instruction = MxmDequantInstruction>
Instruction legacy_scale_command(bool load, std::size_t stream = 0)
{
    if constexpr (requires { Instruction::LoadScale(stream); Instruction::UseScale(); })
        return load ? Instruction::LoadScale(stream) : Instruction::UseScale();
    throw std::invalid_argument("resident W8 scale requires a native W8 projection schedule");
}
}
