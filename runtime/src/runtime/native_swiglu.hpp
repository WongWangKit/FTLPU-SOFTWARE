#pragma once

#include "ftlpu/vxm/program.hpp"

namespace ftlpu::software::runtime::nvx1 {

// Command acceptance to first input beat, and spacing including drain.
constexpr unsigned arrival = 48, slot = 112;
constexpr unsigned cast_latency = 2 * 2 + 1;
constexpr unsigned swiglu_latency(bool bf16)
{
    // Eight stages, two special functions, two multiplies, optional high beat.
    return 2 * 8 + 2 * 7 + 2 + unsigned(!bf16);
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

} // namespace ftlpu::software::runtime::nvx1
