#pragma once

#include "ftlpu/mxm/weight_dequantizer.hpp"
#include "llvm/ADT/StringRef.h"
#include <stdexcept>

namespace ftlpu::compiler {

inline MxmWeightInputMode mxm_weight_input_mode(llvm::StringRef value)
{
    if (value == "fp8_dequant_bf16") return MxmWeightInputMode::Fp8DequantBf16;
    if (value == "packed_fp4_ue8m0") {
#if __has_include("ftlpu/core/port_config.hpp")
        throw std::invalid_argument("packed FP4 projection requires native MXM quantization lowering");
#else
        return MxmWeightInputMode::PackedFp4Ue8m0;
#endif
    }
    return value == "int8_dequant_bf16"
        ? MxmWeightInputMode::Int8DequantBf16
        : MxmWeightInputMode::Direct16;
}

} // namespace ftlpu::compiler
