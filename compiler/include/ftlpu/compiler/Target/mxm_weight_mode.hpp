#pragma once


#include "llvm/ADT/StringRef.h"
#include <stdexcept>

namespace ftlpu::compiler {
enum class MxmWeightInputMode { Direct16, Int8DequantBf16, Fp8DequantBf16 };

inline MxmWeightInputMode mxm_weight_input_mode(llvm::StringRef value)
{
    if (value == "fp8_dequant_bf16") return MxmWeightInputMode::Fp8DequantBf16;
    if (value == "packed_fp4_ue8m0") {
        throw std::invalid_argument("packed FP4 projection requires native MXM quantization lowering");
    }
    return value == "int8_dequant_bf16"
        ? MxmWeightInputMode::Int8DequantBf16
        : MxmWeightInputMode::Direct16;
}

} // namespace ftlpu::compiler
