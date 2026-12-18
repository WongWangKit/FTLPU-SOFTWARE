#pragma once

#include "ftlpu/software/runtime/binary.hpp"

namespace ftlpu::test {
namespace rt = software::runtime;

inline rt::NativeComputeImage vector_image(std::initializer_list<std::uint32_t> launches)
{
    VxmCommand command;
    auto& config = command.resident.config;
    config.active[0] = config.active[1] = true;
    config.words[0] = (1u << 3) | (1u << 5);
    config.words[1] = 0;
    command.immediate[0] = 0x3c00;
    VxmProgram program;
    for (auto cycle : launches) program.runs.push_back({cycle, command, false});
    return {rt::NativeComputeImage::Kind::Vxm, 0, encode_vxm_program_image(program)};
}

inline rt::NativeComputeImage parameter_image(unsigned unit, unsigned cycle)
{
    MxmProgram program;
    program.unit = unit;
    program.runs = {{MxmStream::Parameter, cycle, 1, 1, rtl::ParamLoadInstruction{}.encode()}};
    return {rt::NativeComputeImage::Kind::Mxm, unit, encode_mxm_program_image({program, 1, false})};
}
} // namespace ftlpu::test
