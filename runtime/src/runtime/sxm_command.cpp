#include "ftlpu/software/runtime/icu_program.hpp"

namespace ftlpu::software::runtime {

QueueCommand encode_sxm_command(const SxmInstruction& instruction)
{
    QueueCommand command{static_cast<isa::EncodedIcuCommand>(isa::IcuCommandOpcode::Instruction), InstructionKind::Sxm, 4, {}};
    command.words[0] = static_cast<std::uint32_t>(instruction.opcode);
    command.words[1] = static_cast<std::uint32_t>(instruction.shift_source);
    command.words[2] = static_cast<std::uint32_t>(instruction.shift_distance);
    command.words[3] =
        (instruction.output_row == SxmInstruction::kAllOutputRows
             ? 0xffu
             : static_cast<std::uint32_t>(instruction.output_row)) |
        ((instruction.input_row == SxmInstruction::kAllInputRows
              ? 0xffu
              : static_cast<std::uint32_t>(instruction.input_row))
         << 8) |
        ((instruction.output_tile == SxmInstruction::kAllOutputTiles
              ? 0xffu
              : static_cast<std::uint32_t>(instruction.output_tile))
         << 16);
    command.extension_words.push_back(
        static_cast<std::uint32_t>(instruction.src_streams.size()));
    command.extension_words.push_back(
        static_cast<std::uint32_t>(instruction.dst_streams.size()));
    for (const auto stream : instruction.src_streams)
        command.extension_words.push_back(
            static_cast<std::uint32_t>(stream.stream));
    for (const auto stream : instruction.dst_streams)
        command.extension_words.push_back(
            static_cast<std::uint32_t>(stream.stream));
    for (const auto lane : instruction.permute_map)
        command.extension_words.push_back(
            lane == SxmInstruction::kZeroFill
                ? UINT32_MAX
                : static_cast<std::uint32_t>(lane));
    return command;
}

SxmInstruction decode_sxm_command(const QueueCommand& input)
{
    auto command = input;
    if (is_macro_schedule_command(command)) command.extension_words.erase(
        command.extension_words.begin(),command.extension_words.begin()+9);
    if (command.instruction_kind != InstructionKind::Sxm ||
        command.word_count != 4 ||
        command.extension_words.size() < 2 + SxmInstruction::kTotalLanes)
        throw std::logic_error(
            "SXM queue command has an invalid variable payload");
    SxmInstruction instruction{};
    instruction.opcode = static_cast<SxmOpcode>(command.words[0]);
    instruction.shift_source = static_cast<SxmShiftSource>(command.words[1]);
    instruction.shift_distance = command.words[2];
    const auto output_row = command.words[3] & 0xffu;
    const auto input_row = (command.words[3] >> 8) & 0xffu;
    const auto output_tile = (command.words[3] >> 16) & 0xffu;
    instruction.output_row =
        output_row == 0xffu ? SxmInstruction::kAllOutputRows : output_row;
    instruction.input_row =
        input_row == 0xffu ? SxmInstruction::kAllInputRows : input_row;
    instruction.output_tile =
        output_tile == 0xffu ? SxmInstruction::kAllOutputTiles : output_tile;
    const auto src_count = command.extension_words[0];
    const auto dst_count = command.extension_words[1];
    const std::size_t map_begin = 2 + src_count + dst_count;
    if (command.extension_words.size() !=
        map_begin + SxmInstruction::kTotalLanes)
        throw std::logic_error("SXM queue command has malformed stream lists");
    for (std::size_t index = 0; index < src_count; ++index)
        instruction.src_streams.push_back(
            SxmStreamId{command.extension_words[2 + index]});
    for (std::size_t index = 0; index < dst_count; ++index)
        instruction.dst_streams.push_back(
            SxmStreamId{command.extension_words[2 + src_count + index]});
    for (std::size_t lane = 0; lane < SxmInstruction::kTotalLanes; ++lane) {
        const auto value = command.extension_words[map_begin + lane];
        instruction.permute_map[lane] =
            value == UINT32_MAX ? SxmInstruction::kZeroFill : value;
    }
    return instruction;
}

} // namespace ftlpu::software::runtime
