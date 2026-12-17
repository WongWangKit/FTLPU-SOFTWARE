#include "ftlpu/software/runtime/icu_program.hpp"

namespace ftlpu::software::runtime {

QueueCommand encode_sxm_command(const SxmInstruction& instruction)
{
    const auto encoded = isa::encode_sxm_instruction(instruction);
    return {0, InstructionKind::Sxm, 2, {encoded.words[0], encoded.words[1]}};
}

SxmInstruction decode_sxm_command(const QueueCommand& command)
{
    if (command.instruction_kind != InstructionKind::Sxm || command.word_count != 2 ||
        command.words[2] || command.words[3] ||
        (!command.extension_words.empty() &&
            (!is_macro_schedule_command(command) || command.extension_words.size() != 9)))
        throw std::invalid_argument("invalid SXM stream operand");
    return isa::decode_sxm_instruction({{command.words[0], command.words[1]}});
}

} // namespace ftlpu::software::runtime
