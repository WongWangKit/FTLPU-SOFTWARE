#pragma once

#include "ftlpu/vxm/program.hpp"

namespace ftlpu::compiler::native::nvx1 {

// Static resident frames encode their full count. Expert tasks encode
// one repeat per token and the RCU multiplies by the actual valid rows.
inline VxmCommand outputs(VxmCommand command, unsigned rows) {
    command.resident.output_each = true;
    command.resident.count = rows;
    command.resident.interval = 1;
    validate_vxm_command(command);
    return command;
}

inline VxmCommand swiglu(bool bf16)
{
    using Op = rtl::VxmOperation;
    using Format = rtl::Format;
    VxmCommand swiglu;
    auto &cfg = swiglu.resident.config;
    cfg.global.chain = 2;
    cfg.global.compute = Format::Fp32;
    cfg.global.lhs = cfg.global.rhs = bf16 ? Format::Bf16 : Format::Fp32;
    cfg.global.lhs_bits = cfg.global.rhs_bits = !bf16;
    for (unsigned i = 0; i < 8; ++i) cfg.active[i] = true;
    cfg.words[0] = unsigned(Op::Negate);
    cfg.words[1] = unsigned(Op::Special0); // exp(-gate)
    cfg.words[2] = unsigned(Op::Add) | (2u << 5);
    swiglu.immediate[2] = 0x3f800000;
    cfg.words[3] = unsigned(Op::Special0); // reciprocal
    cfg.words[4] = unsigned(Op::Multiply); // original Gate
    cfg.words[5] = unsigned(Op::Multiply) | (1u << 3); // auxiliary Up
    return swiglu;
}

inline VxmCommand narrow_bf16()
{
    using Format = rtl::Format;
    VxmCommand narrow;
    auto &cast = narrow.resident.config;
    cast.global.compute = cast.global.rhs = Format::Bf16;
    cast.global.lhs = Format::Fp32;
    cast.global.lhs_bits = 1;
    cast.active[0] = cast.active[1] = true;
    cast.words[0] = 1u << 5;
    narrow.immediate[0] = 0;
    return narrow;
}

} // namespace ftlpu::compiler::native::nvx1
