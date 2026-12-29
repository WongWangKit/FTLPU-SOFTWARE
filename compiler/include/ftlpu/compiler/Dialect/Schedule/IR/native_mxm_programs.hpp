#pragma once

#include "ftlpu/compiler/Dialect/Schedule/IR/native_matmul.hpp"
#include "ftlpu/compiler/Native/mxm_run_compression.hpp"
#include <map>

namespace ftlpu::compiler::schedule {

// The verifier and Command encoding derive the same runs from bound tiles.
// All launch edges, ports and accumulator decisions belong to Schedule.
inline std::map<uint32_t, MxmProgram>
native_mxm_programs(llvm::ArrayRef<NativeW8TileOp> tiles)
{
    std::map<uint32_t, MxmProgram> programs;
    const auto bounded = [](uint64_t value, uint64_t limit) -> uint32_t {
        if (value > limit) throw std::invalid_argument("native W8 schedule field out of range");
        return static_cast<uint32_t>(value);
    };
    for (auto op : tiles) {
        MxmProgram route;
        route.unit = bounded(op.getUnitId(), hw::kMxmCount - 1);
        route.result_stream = bounded(op.getResultStream(), 63);
        route.weight_q_stream = bounded(op.getWeightStream(), 31);
        const auto params = op.getParameterStreams();
        if (params.size() != route.parameter_streams.size())
            throw std::invalid_argument("MXM requires five parameter stream bindings");
        std::copy(params.begin(), params.end(), route.parameter_streams.begin());
        auto [it, first] = programs.try_emplace(route.unit, route);
        auto& program = it->second;
        if (route.result_stream != program.result_stream || route.weight_q_stream != program.weight_q_stream ||
            route.parameter_streams != program.parameter_streams)
            throw std::invalid_argument("MXM stream bindings changed inside one invocation");
        const auto cycle = bounded(op.getCycle(), UINT32_MAX);
        const auto edge = [&](uint64_t offset) { return cycle + bounded(offset, UINT32_MAX - cycle); };
        const auto backend = schedule::parseBackend(op.getBackend());
        const auto format = op->getAttrOfType<mlir::StringAttr>("weight_format");
        if (format && format.getValue() != "raw_bf16" && format.getValue() != "int8" &&
            format.getValue() != "fp8_e4m3fn")
            throw std::invalid_argument("unknown native WS weight format");
        const bool raw = format && format.getValue() == "raw_bf16";
        const auto split=op->getAttrOfType<mlir::IntegerAttr>("second_scale_at");
        if (op->hasAttr("second_scale_at") && (!split || !split.getType().isSignlessInteger(64) || split.getInt()<=0))
            throw std::invalid_argument("invalid native W8 scale boundary");
        compiler::matmul::append(program, {raw ? 0u : cycle, edge(op.getLoadOffset()), edge(op.getComputeOffset()),
            bounded(op.getTokens(), UINT32_MAX), static_cast<uint8_t>(bounded(op.getActivationStream(), 63)),
            op.getBuffer(), backend, static_cast<uint16_t>(bounded(op.getAccumulatorRow(), UINT16_MAX)),
            op.getBf16Output(), raw ? rtl::WeightFormat::Bf16Direct :
                format && format.getValue()=="fp8_e4m3fn" ? rtl::WeightFormat::Fp8E4M3Fn : rtl::WeightFormat::Int8,
            raw ? compiler::matmul::Scale::None : compiler::matmul::Scale::TileBf16}, {},
            split ? bounded(split.getInt(),UINT32_MAX) : 0);
    }
    for (auto& [unit, program] : programs) {
        matmul::compress_mxm_runs(program);
        validate_mxm_program(program, 1, false);
    }
    return programs;
}

} // namespace ftlpu::compiler::schedule
