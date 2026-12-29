#pragma once

#include "ftlpu/compiler/Native/mxm_run_compression.hpp"

#include "ftlpu/software/runtime/operator_map.hpp"
#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/software/runtime/icu_program.hpp"
#include "ftlpu/mxm/program.hpp"
#include "ftlpu/vxm/program.hpp"

#include <algorithm>
#include <string_view>

namespace ftlpu::compiler::native {
using namespace ftlpu::software::runtime;
inline const char *stream_name(MxmStream stream) {
    switch (stream) {
    case MxmStream::Compute: return "Compute";
    case MxmStream::Load: return "Load";
    case MxmStream::Parameter: return "Parameter";
    case MxmStream::Dequant: return "Dequant";
    case MxmStream::Backend: return "Backend";
    }
    throw std::invalid_argument("unmapped native MXM stream");
}

inline void compress_mxm(OperatorContext ctx, MxmProgram& program) {
    const auto index = matmul::compress_mxm_runs(program);
    if (!ctx.map) return;
    const std::string_view unit = program.unit ? "MXM.W0" : "MXM.E0";
    // Keep logical subranges (start/count/tile), remap only the descriptor ID.
    for (auto& r : ctx.map->runs)
        if (r.block == ctx.block && std::string_view(r.scope) == ctx.scope && r.unit == unit)
            r.run = index.at(r.run);
}

inline void record_runs(OperatorContext ctx, const char *op, unsigned panel,
                        const MxmProgram &mxm, std::size_t first = 0, OperatorTile tile = {}) {
    if (!ctx.map) return;
    for (auto i = first; i < mxm.runs.size(); ++i) {
        const auto &r = mxm.runs[i];
        ctx.map->runs.push_back({ctx.scope, ctx.block, op, panel, mxm.unit ? "MXM.W0" : "MXM.E0",
                            stream_name(r.stream), i, r.start, r.count, r.interval, r.per_token, tile});
    }
}

inline void record_runs(OperatorContext ctx, unsigned panel, const VxmProgram &vxm,
                        std::size_t first = 0, OperatorTile tile = {}) {
    if (!ctx.map) return;
    for (auto i = first; i < vxm.runs.size(); ++i) {
        const auto &r = vxm.runs[i];
        ctx.map->runs.push_back({ctx.scope, ctx.block, "SwiGLU", panel, "VXM", "Command",
                            i, r.start, 1, 1, r.per_token, tile});
    }
}
inline void record_access(OperatorContext ctx, const char *op, unsigned panel,
                          const BinaryProgram &program, std::size_t queue, const char *role,
                          OperatorTile tile, bool weight_bank = false) {
    if (!ctx.map) return;
    const auto it = std::ranges::find_if(program.queues, [&](const auto &q) {
        return q.kind == QueueKind::Mem && q.index == queue;
    });
    if (it == program.queues.end() || it->commands.empty())
        throw std::logic_error("missing MEM command for operator mapping");
    const auto pos = it->commands.size() - 1;
    const auto schedule = decode_macro_schedule_command(it->commands.back());
    ctx.map->bindings.push_back({ctx.scope, ctx.block, op, panel, "MEM", queue, pos, role,
                                 schedule.start_cycle, tile, weight_bank});
}

// Packing the selection scores can insert macros into the same physical
// queue as Router. Resolve PC after the builder has sorted the final records.
inline void record_routing(OperatorContext ctx, const BinaryProgram &program) {
    if (!ctx.map) return;
    for (const auto &q : program.queues) {
        const bool sxm = q.kind == QueueKind::SxmTranspose || q.kind == QueueKind::SxmPermute;
        if (q.kind != QueueKind::Mem && !sxm) continue;
        if (!sxm && std::ranges::any_of(program.routing_descriptors, [&](const auto &d) {
            return d.opcode == RoutingOpcode::ExpertTemplate &&
                std::ranges::any_of(d.expert_template.queues, [&](const auto &x) {
                    return !x.kind && x.index == q.index;
                });
        })) continue;
        for (std::size_t pc = 0; pc < q.commands.size(); ++pc) {
            const auto &cmd = q.commands[pc];
            if (sxm) {
                if (cmd.instruction_kind == InstructionKind::Sxm)
                    ctx.map->bindings.push_back({ctx.scope, ctx.block, "ScorePack", 0,
                        q.kind == QueueKind::SxmTranspose ? "Transpose" : "Permute",
                        q.index, pc, "router_scores"});
                continue;
            }
            if (!is_macro_schedule_command(cmd)) continue;
            const auto start = decode_macro_schedule_command(cmd).start_cycle;
            auto found = std::ranges::find_if(ctx.map->bindings, [&](const auto &b) {
                return b.block == ctx.block && std::string_view(b.scope) == ctx.scope &&
                    std::string_view(b.resource) == "MEM" && b.queue == q.index && b.start == start;
            });
            if (found != ctx.map->bindings.end()) found->record = pc;
            else if (std::string_view(ctx.scope) == "page")
                ctx.map->bindings.push_back({ctx.scope, ctx.block, "ScorePack", 0, "MEM",
                    q.index, pc, "router_scores", start});
        }
    }
    for (std::size_t i = 0; i < program.routing_descriptors.size(); ++i) {
        const auto opcode = program.routing_descriptors[i].opcode;
        const char *op = is_routing_select(opcode) ? "TopK" : opcode == RoutingOpcode::Plan ? "Plan"
            : opcode == RoutingOpcode::Dispatch ? "Dispatch" : opcode == RoutingOpcode::Combine ? "Combine" : nullptr;
        if (op) ctx.map->bindings.push_back({ctx.scope, ctx.block, op, 0, "RCU", 0, i,
            is_routing_select(opcode) ? "router_scores" : opcode == RoutingOpcode::Combine ? "result" : "assignments"});
    }
}
} // namespace ftlpu::compiler::native
