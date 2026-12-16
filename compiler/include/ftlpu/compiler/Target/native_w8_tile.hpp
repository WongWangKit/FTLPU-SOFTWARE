#pragma once

#include "ftlpu/mxm/program.hpp"

namespace ftlpu::compiler {

// One physical WS tile. Raw BF16 needs no Parameter launch.
// The MEM scheduler owns transport to/from these edges and the Plan owns the
// operand homes. A partial K tile still occupies a full padded weight burst.
struct NativeW8Tile {
    std::uint32_t parameter_cycle, load_cycle, compute_cycle, tokens;
    std::uint8_t activation_stream;
    bool buffer;
    rtl::BackendOperation backend;
    std::uint16_t accumulator_row;
    bool bf16_output;
    rtl::WeightFormat format = rtl::WeightFormat::Int8;
};

inline uint32_t native_mxm_backend_offset()
{
    return (hw::kTileRows - 1) * (rtl::Config::compute_hop + rtl::Config::result_hop)
        + rtl::Config::dot_stages + rtl::Config::partial_add_stages - 1;
}

// The striped runtime image stores n%stripes in the slice and reverse column
// groups in successive rows. Native Load shifts the last output column first.
struct NativeWeightSweep {
    uint32_t first_beat, rows, interval;
};

inline NativeWeightSweep native_weight_sweep(uint32_t columns, uint32_t stripes, uint32_t stripe)
{
    if (!stripes || columns % stripes || stripe >= stripes || !columns)
        throw std::invalid_argument("invalid native W8 stripe geometry");
    return {stripes - 1 - stripe, columns / stripes, stripes};
}

inline void append_native_ws_tile(MxmProgram& program, const NativeW8Tile& tile)
{
    const auto config = mxm_program_config(program);
    const auto columns = static_cast<std::uint32_t>(config.columns * config.outputs);
    const auto backend_offset = native_mxm_backend_offset();
    const bool uses_accumulator = tile.backend != rtl::BackendOperation::DirectOut;
    const bool raw = tile.format == rtl::WeightFormat::Bf16Direct;
    if (!raw && tile.format != rtl::WeightFormat::Int8 && tile.format != rtl::WeightFormat::Fp8E4M3Fn)
        throw std::invalid_argument("unsupported native WS tile format");
    if (!tile.load_cycle || (!raw && (!tile.parameter_cycle || tile.parameter_cycle >= tile.load_cycle)) || !tile.tokens ||
        std::uint64_t(tile.load_cycle) + columns > tile.compute_cycle ||
        (raw && std::uint64_t(tile.load_cycle) + columns + rtl::Config::raw_bf16_stages - 1 > tile.compute_cycle) ||
        std::uint64_t(tile.compute_cycle) + backend_offset + tile.tokens - 1 > UINT32_MAX ||
        (uses_accumulator && std::uint64_t(tile.accumulator_row) + tile.tokens > config.accumulator_depth))
        throw std::invalid_argument("native WS tile exceeds issue window or accumulator rows");
    const auto param = rtl::ParamLoadInstruction{rtl::WeightScaleMode::Bf16,
        rtl::WeightZeroMode::Implicit, tile.buffer}.encode();
    const auto load = rtl::LoadInstruction{tile.buffer, false}.encode();
    const auto dequant = rtl::DequantInstruction{tile.format, !raw && tile.buffer}.encode();
    const auto compute = rtl::ComputeInstruction{tile.activation_stream, tile.buffer}.encode();
    const auto backend = rtl::BackendInstruction{tile.backend, tile.accumulator_row, tile.bf16_output}.encode(config);
    if (!raw) program.runs.push_back({MxmStream::Parameter, tile.parameter_cycle, 1, 1, param});
    program.runs.insert(program.runs.end(), {
        {MxmStream::Load, tile.load_cycle, 1, 1, load},
        {MxmStream::Dequant, tile.load_cycle, columns, 1, dequant},
        {MxmStream::Compute, tile.compute_cycle, tile.tokens, 1, compute},
        {MxmStream::Backend, static_cast<std::uint32_t>(tile.compute_cycle + backend_offset),
            tile.tokens, 1, backend, uses_accumulator ? 1 : 0}});
}
inline void append_native_w8_tile(MxmProgram& program, const NativeW8Tile& tile)
{
    append_native_ws_tile(program, tile);
}
}
