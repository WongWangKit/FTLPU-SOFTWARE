#pragma once
#include "ftlpu/software/runtime/icu_program.hpp"

namespace ftlpu::software::runtime {
// Consume a verified queue in order. Only static native streams participate;
// event-bearing and FIFO queues retain their original control protocol.
inline std::vector<isa::SxmImemWord> compact_sxm_queue(const QueueProgram& q,
                                                            bool preserve_record_indices = false) {
    if (preserve_record_indices || (q.kind != QueueKind::SxmTranspose && q.kind != QueueKind::SxmPermute)
        || hw::config::kSxmUseFifo || q.requires_raw_macro || q.packed_macro_imem) return {};
    struct Issue { std::size_t cycle; SxmInstruction op; std::uint32_t ports; };
    std::vector<Issue> issues;
    std::size_t end = 0;
    for (const auto& c : q.commands) {
        if (is_macro_schedule_command(c) || is_icu_control_raw_word_command(c)) return {};
        auto tag = isa::decode_icu_command_opcode(c.command);
        if (tag == isa::IcuCommandOpcode::Nop) {
            auto n = isa::decode_icu_nop_cycles(c.command);
            if (!n) return {};
            end += n;
            continue;
        }
        if (tag != isa::IcuCommandOpcode::Instruction || c.instruction_kind != InstructionKind::Sxm)
            return {};
        auto op = decode_sxm_command(c);
        if ((q.kind == QueueKind::SxmPermute) != (op.opcode == SxmOpcode::VectorRotate)
            || op.opcode == SxmOpcode::FifoTranspose) return {};
        issues.push_back({end++, op, isa::encode_sxm_stream_operand(op) & 8191u});
    }
    std::vector<isa::SxmImemWord> words;
    std::size_t cursor = 0;
    const auto gap = [&](std::size_t count) {
        while (count) {
            const auto chunk = std::min<std::size_t>(count, 0x3fffffff);
            words.push_back({{isa::encode_icu_nop(chunk),0,0}});
            count -= chunk;
        }
    };
    for (std::size_t i = 0; i < issues.size();) {
        const auto& a = issues[i];
        gap(a.cycle - cursor);
        const auto ii = i+1 < issues.size() ? issues[i+1].cycle-a.cycle : 0;
        unsigned inner = 1, step = 0, modulus = 0;
        if (ii && ii <= 256 && issues[i+1].ports == a.ports) {
            const auto x = a.op.shift_distance, y = issues[i+1].op.shift_distance;
            // Search legal moduli, preferring the longest exact match.
            for (auto m = std::max(x,y)+1; m <= hw::kTileRows && m <= 255; ++m) {
                const auto delta = (y+m-x)%m;
                unsigned n = 2;
                while (n < 256 && i+n < issues.size() && issues[i+n].ports == a.ports &&
                       issues[i+n].cycle-a.cycle == n*ii &&
                       issues[i+n].op.shift_distance == (x+n*delta)%m) ++n;
                if (n > inner) {
                    inner = n;
                    step = static_cast<unsigned>(delta);
                    modulus = step ? static_cast<unsigned>(m) : 0;
                }
                if (x == y || n+i == issues.size()) break;
            }
        }
        if (inner == 1) {
            words.push_back(isa::encode_sxm_word(a.op));
        } else {
            unsigned outer = 1;
            const auto period = i+inner < issues.size() ? issues[i+inner].cycle-a.cycle : 0;
            while (period && period <= 65535 && outer < 4096 && i+(outer+1)*inner <= issues.size()) {
                unsigned j = 0;
                for (; j < inner; ++j) {
                    const auto& next = issues[i+outer*inner+j];
                    if (next.ports != a.ports || next.cycle-issues[i+j].cycle != outer*period ||
                        next.op.shift_distance != issues[i+j].op.shift_distance) break;
                }
                if (j != inner) break;
                ++outer;
            }
            words.push_back(isa::encode_sxm_loop(a.op, {inner,static_cast<unsigned>(ii),outer,
                outer == 1 ? 0u : static_cast<unsigned>(period),modulus,step}));
            inner *= outer;
        }
        i += inner;
        cursor = issues[i-1].cycle + 1;
    }
    gap(end - cursor);
    if (words.size() >= q.commands.size()) return {};
    return words;
}
} // namespace ftlpu::software::runtime
