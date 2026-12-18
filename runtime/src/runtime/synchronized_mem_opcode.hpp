#pragma once
#include "ftlpu/software/runtime/icu_program.hpp"
#include "ftlpu/core/instruction_codec.hpp"

namespace ftlpu::software::runtime {
inline MemOpcode synchronized_mem_opcode(
    const InstructionControlUnit::MemIcu::EncodedSynchronizedPacket& packet)
{
    const auto& native = packet[1].lanes;
    const auto encoded =
        ((static_cast<isa::EncodedMemInstruction>(native[0])
          | (static_cast<isa::EncodedMemInstruction>(native[1]) << 32))
            >> 2)
        | (static_cast<isa::EncodedMemInstruction>(native[2]) << 62);
    return isa::decode_mem_instruction(encoded).opcode;
}
} // namespace ftlpu::software::runtime
