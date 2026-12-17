#pragma once

#include "ftlpu/compiler/Dialect/Schedule/IR/schedule_dialect.hpp"
#include "ftlpu/compiler/Native/native_matmul.hpp"
#include "mlir/IR/Builders.h"
#include <array>

namespace ftlpu::compiler::schedule {

// Preserve the existing Schedule IR spelling, including the implicit INT8
// default. Only this adapter knows the string representation of a backend.
inline constexpr std::pair<rtl::BackendOperation, llvm::StringLiteral> backendNames[] = {
    {rtl::BackendOperation::DirectOut, "direct_out"}, {rtl::BackendOperation::Store, "store"},
    {rtl::BackendOperation::AccStore, "acc_store"}, {rtl::BackendOperation::AccOut, "acc_out"}};

inline rtl::BackendOperation parseBackend(llvm::StringRef name)
{
    for (const auto& [op, spelling] : backendNames)
        if (name == spelling) return op;
    throw std::invalid_argument("unknown native MXM backend operation");
}

struct MatmulPorts {
    int64_t unit, weight, activation, result;
    std::array<int32_t, 5> parameters;
};

inline void emitMatmulTile(mlir::OpBuilder& builder, mlir::Location loc,
                           const MatmulPorts& ports, int64_t cycle, int64_t load,
                           int64_t compute, int64_t tokens, bool buffer,
                           rtl::WeightFormat format, compiler::matmul::Reduction reduction,
                           int64_t accumulator, bool bf16)
{
    mlir::OperationState state(loc, NativeW8TileOp::getOperationName());
    const auto field = [&](llvm::StringRef name, int64_t value) {
        state.addAttribute(name, builder.getI64IntegerAttr(value));
    };
    field("cycle", cycle);
    field("load_offset", load - cycle);
    field("compute_offset", compute - cycle);
    field("unit_id", ports.unit);
    field("tokens", tokens);
    field("weight_stream", ports.weight);
    field("activation_stream", ports.activation);
    field("result_stream", ports.result);
    field("accumulator_row", accumulator);
    state.addAttribute("parameter_streams", builder.getDenseI32ArrayAttr(ports.parameters));
    state.addAttribute("buffer", builder.getBoolAttr(buffer));
    state.addAttribute("bf16_output", builder.getBoolAttr(bf16 && reduction.last));
    for (const auto& [op, spelling] : backendNames)
        if (op == reduction.backend()) state.addAttribute("backend", builder.getStringAttr(spelling));
    if (format == rtl::WeightFormat::Bf16Direct)
        state.addAttribute("weight_format", builder.getStringAttr("raw_bf16"));
    else if (format == rtl::WeightFormat::Fp8E4M3Fn)
        state.addAttribute("weight_format", builder.getStringAttr("fp8_e4m3fn"));
    else if (format != rtl::WeightFormat::Int8)
        throw std::invalid_argument("unknown native MatMul weight format");
    builder.create(state);
}
} // namespace ftlpu::compiler::schedule
