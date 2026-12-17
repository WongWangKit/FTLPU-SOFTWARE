#include "ftlpu/software/runtime/macro_bitstream.hpp"
#include <cstring>
#include <iostream>
#include <memory>

using namespace ftlpu;
namespace rt = ftlpu::software::runtime;

template <class Queue>
void check(const SxmInstruction& instruction, rt::QueueKind kind, IcuMacroQueueKind raw_kind) {
    rt::QueueProgram program{kind, 0, {}};
    std::vector<std::size_t> cycles;
    const auto append = [&](std::size_t start, std::size_t count, std::size_t interval) {
        program.commands.push_back(rt::encode_macro_schedule_command(
            rt::encode_sxm_command(instruction), {start, count, interval, 0, 1, 1, 0, IcuInductionTarget::None}));
        for (std::size_t i = 0; i < count; ++i) cycles.push_back(start + i * interval);
    };
    append(256, 1, 1);
    append(576, 16, 2);
    append(896, 16, 2);
    append(1216, 3, 327);
    const auto image = rt::encode_mxm_macro_bitstream(program);
    if (!image.stats.compact_template_runs || !image.stats.extended_template_runs || !image.delta_count)
        throw std::runtime_error("missing compact, extended, or dictionary coverage");
    const auto packed = rt::pack_mxm_macro_imem(image);
    const auto decoded = rt::decode_mxm_macro_imem(packed, kind, 0);
    if (decoded.commands.size() != program.commands.size())
        throw std::runtime_error("command count changed");
    using Word = typename Queue::RawImemWord;
    static_assert(Queue::macro_context_bits == 256);
    static_assert(sizeof(Word) * 8 == Word::bit_count);
    if (packed.word_bits != Word::bit_count || packed.bytes.size() % sizeof(Word))
        throw std::runtime_error("iMEM width or alignment changed");
    std::vector<Word> words(packed.word_count());
    std::memcpy(words.data(), packed.bytes.data(), packed.bytes.size());
    auto queue = std::make_unique<Queue>();
    queue->load_raw_macro(raw_kind, words);
    std::size_t count = 0;
    const auto expected = rt::encode_sxm_command(instruction);
    for (std::size_t cycle = 0; cycle <= cycles.back() + 64; ++cycle) {
        if (auto actual = queue->tick()) {
            const auto command = rt::encode_sxm_command(*actual);
            if (count == cycles.size() || cycle != cycles[count] || command.words != expected.words
                || command.extension_words != expected.extension_words)
                throw std::runtime_error("unexpected FU instruction or cycle " + std::to_string(cycle));
            ++count;
        }
    }
    if (count != cycles.size() || !queue->done()) throw std::runtime_error("incomplete SXM program");
}

int main() try {
    using T = InstructionControlUnit::SxmTransposeIcu;
    const auto fifo = SxmInstruction::FifoTranspose({2}, {8});
    const auto command = rt::encode_macro_schedule_command(
        rt::encode_sxm_command(fifo), {256, 2, hw::kPhysicalVectorBytes, 0, 1, 1, 0, IcuInductionTarget::None});
    const auto kind = rt::QueueKind::SxmTranspose;
    const auto packed = rt::pack_mxm_macro_imem(rt::encode_mxm_macro_bitstream({kind, 0, {command}}));
    const auto decoded = rt::decode_mxm_macro_imem(packed, kind, 0);
    if (rt::decode_sxm_command(decoded.commands.at(0)).opcode != SxmOpcode::FifoTranspose)
        throw std::runtime_error("FIFO opcode lost");
    if constexpr (hw::config::kSxmUseFifo) {
        check<T>(fifo, kind, IcuMacroQueueKind::SxmTranspose);
    } else {
        bool rejected = false;
        try { (void)rt::prepare_program_images({decoded}, 0); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("FIFO macro accepted on a MEM-buffered target");
    }
    std::cout << "PASS SXM FIFO macro roundtrip and architecture checks\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
