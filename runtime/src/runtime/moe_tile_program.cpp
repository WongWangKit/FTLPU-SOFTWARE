#include "ftlpu/software/runtime/moe_tile_program.hpp"

#include "ftlpu/software/runtime/macro_bitstream.hpp"
#include "ftlpu/software/runtime/routing_program.hpp"
#include "ftlpu/system/tsp_slice_system.hpp"

#if __has_include("ftlpu/sxm/native_packet.hpp")
#include "ftlpu/software/runtime/native_projection.hpp"
#include "ftlpu/software/runtime/stream_timing.hpp"
#include "nmx2_panel.hpp"
#include "native_operator_map.hpp"
#include "native_swiglu.hpp"
#endif

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <type_traits>

namespace ftlpu::software::runtime {
namespace rt = ftlpu::software::runtime;
namespace {

void check(bool condition, const char *message) {
  if (!condition)
    throw std::logic_error(message);
}

RoutingTensorView view(RoutingElement type, unsigned rows, unsigned columns,
                       MoeTilePort port) {
  RoutingTensorView v;
  v.element = type;
  v.rows = rows;
  v.columns = columns;
  v.feature_stride = rows;
  for (unsigned p = 0; p < v.bytes(); ++p)
    v.planes[p] = {port.side, port.slice + p, port.bank, port.row};
  return v;
}
template <class Instruction>
rt::QueueCommand macro(Instruction i, IcuMacroSchedule s) {
  std::uint64_t bits;
  rt::InstructionKind kind;
  if constexpr (std::is_same_v<Instruction, MemInstruction>) {
    bits = isa::encode_mem_instruction(i);
    kind = rt::InstructionKind::Mem;
  } else {
    bits = isa::encode_mxm_instruction(i);
    kind = rt::InstructionKind::Mxm;
  }
  return rt::encode_macro_schedule_command(
      {static_cast<isa::EncodedIcuCommand>(isa::IcuCommandOpcode::Instruction),
       kind,
       static_cast<std::uint16_t>(bits >> 32 ? 2 : 1),
       {std::uint32_t(bits), std::uint32_t(bits >> 32), 0, 0}},
      s);
}
IcuMacroSchedule rows(unsigned cycle, unsigned count, std::int64_t stride,
                      IcuInductionTarget target) {
  IcuMacroSchedule s;
  s.start_cycle = cycle;
  s.outer_count = count;
  s.outer_stride = stride;
  s.induction_target = target;
  return s;
}
unsigned memq(unsigned side, unsigned slice, unsigned bank) {
  return static_cast<unsigned>(InstructionControlUnit::mem_queue(
      static_cast<Hemisphere>(side), slice, bank));
}
#if __has_include("ftlpu/sxm/native_packet.hpp")
BinaryProgram router_projection(unsigned tokens, unsigned hidden, unsigned experts,
                                bool bf16_logits, unsigned panel = 0, OperatorContext ctx = {}) {
  NativeProjection spec{tokens, hidden, experts};
  spec.activation = {50, 0, 300};
  spec.weight = {0, 1, 128};
  // BF16 logits occupy the upper bytes of zero-initialized FP32 planes.
  spec.result = {bf16_logits ? 42u : 40u, 0, 500 + panel * tokens};
  spec.bf16_output = bf16_logits;
  // The native projection implementation is linked only for LPU32.
  if constexpr (hw::kTileRows == 4 && hw::kLanesPerTile == 8 &&
                hw::kMemBytesPerLane == 1 && hw::kMemSliceColumns >= 52)
    return build_native_projection(spec, false, ctx);
  else
    throw std::invalid_argument("native MoE requires LPU32");
}

constexpr unsigned panel_limit = 8; // 32 RCU bindings, four per Gate/Up input panel
void append_expert_page(BinaryProgram&, ExpertMacroTemplateDescriptor&, unsigned, unsigned, bool, OperatorContext = {});
#endif

struct TileEmitter {
  BinaryProgram program;
  unsigned T, E, K;
  RoutingTensorView input, scores, packed, expert_output, output;
  std::vector<ExpertWeightSegment> segments;

  OperatorContext context;
  explicit TileEmitter(const MoeTileConfig &config, unsigned page, bool last, OperatorMap *map)
      : T(config.tokens), E(config.experts + config.shared_sigmoid_gate),
        K(config.k),
        input(view(RoutingElement::BF16, T, config.hidden_width, MoeTilePorts::hidden)),
        scores(view(RoutingElement::F32, T, config.experts, MoeTilePorts::scores)),
        packed(view(RoutingElement::BF16, config.task_rows, config.hidden_width, MoeTilePorts::packed)),
        expert_output(view(RoutingElement::BF16,
                           T * (K + config.shared_sigmoid_gate), config.hidden_width, MoeTilePorts::expert)),
        output(view(RoutingElement::BF16, T, config.hidden_width, MoeTilePorts::result)),
        context{map, "task", page} {
#if __has_include("ftlpu/sxm/native_packet.hpp")
    segments = native_expert_segments(E, config.expert_width, config.hidden_width);
    if (page || !last) {
      // Each page has distinct DDR backing, but reuses the same two SRAM
      // banks. Reserve one extra Down panel to reload the preceding sum.
      const auto pitch = (panel_limit * std::uint64_t(config.hidden_width) + kMoeTileWidth) *
                         hw::kPhysicalVectorBytes;
      for (std::size_t i = 0; i < segments.size(); ++i) {
        auto &segment = segments[i];
        segment.ddr_address = 0x200000ull + (page * segments.size() + i) * pitch;
        const auto plane = i % kMoeTileSegments;
        if (page && (plane == 4 || plane == 5))
          segment.vector_count += kMoeTileWidth;
      }
    }
#else
    for (unsigned expert = 0; expert < E; ++expert)
      for (unsigned index = 0; index < kMoeTileSegments; ++index) {
        const auto address = 0x200000ull + segments.size() * 0x1000ull;
        if (index < 16)
          segments.push_back({address, 12, 0, index, 1, 64, 30});
        else
          segments.push_back({address, 1, 1, index - 12, 1, 64, 30});
      }
#endif
    build(config, page != 0, last);
  }

  void build(const MoeTileConfig &config, bool carry, bool last) {
    const bool use_vxm_topk = config.vxm_topk;
#if __has_include("ftlpu/sxm/native_packet.hpp")
    if (config.gate_direct || config.gate_weight_reuse || config.retime_gate_reuse)
      throw std::invalid_argument("legacy Gate reuse profiles cannot be issued on NMX2");
    build_router(config.normalize_selected_logits);
    const auto router_ready = static_cast<unsigned>(program.max_cycle);
#else
    if (use_vxm_topk) build_router(config.normalize_selected_logits);
    constexpr unsigned router_ready = 200;
#endif
    rt::RoutingProgramBuilder builder(program);
    RouteSelectDescriptor select;
    select.tokens = T;
    select.experts = config.experts;
    select.k = K;
    select.choice_scores = scores;
    if (use_vxm_topk) {
      RouteVxmSelectSchedule schedule;
      schedule.bundle_interval = 4;
      for (unsigned stream = 0; stream < schedule.streams; ++stream)
        schedule.score_planes[stream] = {1, 16 + stream, 1, 800};
      schedule = builder.pack_vxm_scores(select, schedule, router_ready);
      builder.select_vxm(select, schedule, 1);
    } else {
      builder.select(select, 1);
    }
    RoutePlanDescriptor plan;
    plan.softmax_selected = config.normalize_selected_logits;
    if (config.shared_sigmoid_gate) {
      plan.shared_gate_logits = scores;
      plan.shared_gate_logits.columns = config.experts + 1;
    }
    builder.plan(plan, 2);
    RouteAddressDescriptor address;
    address.max_rows = config.task_rows;
    address.source = input;
    address.destination = packed;
    const auto address_id = builder.address_template(address);
    builder.dispatch({1, address_id, config.task_rows}, 3);
    std::vector<ExpertWeightEntry> entries;
    for (unsigned e = 0; e < E; ++e)
      entries.push_back({e * kMoeTileSegments, kMoeTileSegments});
    builder.weight_table(1, entries, segments);
    ExpertMacroTemplateDescriptor descriptor;
    descriptor.output = expert_output;
#if __has_include("ftlpu/sxm/native_packet.hpp")
    append_expert_page(program, descriptor, config.expert_width, config.task_rows, carry, context);
#else
    if (config.normalize_selected_logits || config.shared_sigmoid_gate)
      descriptor.vxm_output_east_mask = 1u << 3;
    // A hit omits the initial Gate weight reads and IW. The first remaining
    // issue is the Gate activation read at cycle 47 on this layout.
    if (config.retime_gate_reuse)
      descriptor.gate_hit_cycle_advance = 32;
    // Append commands to one resident image per participating queue. Binding
    // record numbers refer to logical packed-Macro records, not byte offsets.
    const auto add = [&](rt::QueueKind kind, unsigned index, auto instruction,
                         IcuMacroSchedule schedule, bool dynamic_rows = false,
                         std::optional<MacroTaskParameter> base = {},
                         unsigned relative_base = 0, bool reusable_gate_load = false) {
      auto q = std::find_if(
          program.queues.begin(), program.queues.end(),
          [&](const auto &q) { return q.kind == kind && q.index == index; });
      if (q == program.queues.end()) {
        program.queues.push_back({kind, static_cast<std::uint16_t>(index), {}});
        q = std::prev(program.queues.end());
        q->requires_raw_macro = true;
      }
      auto spec = std::find_if(descriptor.queues.begin(),
                               descriptor.queues.end(), [&](const auto &q) {
                                 return q.kind == static_cast<unsigned>(kind) &&
                                        q.index == index;
                               });
      if (spec == descriptor.queues.end()) {
        descriptor.queues.push_back(
            {static_cast<unsigned>(kind), index, {}, relative_base});
        spec = std::prev(descriptor.queues.end());
      }
      const auto record = static_cast<unsigned>(q->commands.size());
      q->commands.push_back(macro(instruction, schedule));
      if (dynamic_rows)
        spec->bindings.push_back({record, MacroBindingTarget::OuterCount,
                                  MacroTaskParameter::Rows, 1, 0, false});
      if (base)
        spec->bindings.push_back(
            {record, MacroBindingTarget::Operand, *base, 1, 0, true});
      if (reusable_gate_load)
        spec->bindings.push_back({record, MacroBindingTarget::InnerCount,
                                  MacroTaskParameter::GateLoadCount, 1, 0, false});
    };
    const auto layout = make_configured_stream_layout();
    const auto weight_latency = [&](unsigned s) {
      return unsigned(layout.mxm_weight_input.column -
                      layout.mem_ports.output_column(s, StreamDirection::East) +
                      1);
    };
    const auto input_latency = [&](unsigned s) {
      return unsigned(layout.mxm_activation_input.column -
                      layout.mem_ports.output_column(s, StreamDirection::East) +
                      1);
    };
    const auto vxm_latency = [&](unsigned s) {
      return unsigned(layout.mem_ports.output_column(s, StreamDirection::West) -
                      layout.vxm_input.column + 1);
    };
    const unsigned down_advance = config.gate_direct ? 32 : 0;
    constexpr unsigned gate_read = 260, up_read = 290, row_interval = 32, mxm_to_vxm = 16;
    const unsigned output_input = 486 - down_advance;
    for (unsigned phase = 0; phase < 3; ++phase) {
      const unsigned buffer = phase == 0 && config.gate_weight_reuse ? 1 : 0;
      const bool reuse_load = phase == 0 && config.gate_weight_reuse;
      // A single-row task may compute a second scratch row in the direct
      // epilogue. Down and expert output retain the exact bound Rows.
      const bool dynamic_rows = phase == 2 || !config.gate_direct;
      const unsigned load = phase == 0   ? 30
                            : phase == 1 ? 200
                                         : 380 - down_advance,
                     compute = phase == 0   ? 50
                               : phase == 1 ? 220
                                            : 400 - down_advance,
                     read = phase == 0   ? 120
                            : phase == 1 ? 290
                                         : 470 - down_advance;
      for (unsigned s = 0; s < 16; ++s) {
        IcuMacroSchedule schedule;
        schedule.start_cycle = load - weight_latency(s);
        schedule.inner_count = kMoeGateWeightLoadCount;
        schedule.inner_stride = 1;
        schedule.induction_target = IcuInductionTarget::MemAddress;
        add(rt::QueueKind::Mem, memq(0, s, 1),
            MemInstruction::Read(phase * 4, StreamId::East(s)), schedule, false,
            MacroTaskParameter::WeightBase, 64, reuse_load);
      }
      IcuMacroSchedule load_schedule;
      load_schedule.start_cycle = load;
      load_schedule.inner_count = kMoeGateWeightLoadCount;
      load_schedule.inner_stride = 1;
      load_schedule.induction_target = IcuInductionTarget::MxmWeightColumn;
      add(rt::QueueKind::MxmLoad, 0, MxmControlInstruction::IWDirect16(buffer, 0),
          load_schedule, false, std::nullopt, 0, reuse_load);
      for (unsigned p = 0; p < 2; ++p) {
        const auto s = phase < 2 ? 50 + p : 48 + p;
        add(rt::QueueKind::Mem, memq(0, s, 0),
            MemInstruction::Read(phase < 2 ? 0 : 220, StreamId::East(p)),
            rows(compute - input_latency(s), kMoeTileRows, 1,
                 IcuInductionTarget::MemAddress),
            dynamic_rows,
            phase < 2 ? std::optional(MacroTaskParameter::InputBase)
                      : std::nullopt);
      }
      add(rt::QueueKind::MxmCompute, 0,
          MxmControlInstruction::Compute(buffer, 0, 0,
                                         config.gate_direct && phase == 1 ? 2 : 0, 1,
                                         MxmAccumulatorDestination::Sram,
                                         MxmDataFormat::BFloat16),
          rows(compute, kMoeTileRows, 0, IcuInductionTarget::None), dynamic_rows);
      if (config.gate_direct && phase < 2) {
        if (phase == 1)
          for (unsigned row = 0; row < kMoeTileRows; ++row) {
            add(rt::QueueKind::MxmCompute, 0,
                MxmControlInstruction::AccumulatorRead(row, 0, true,
                    MxmAccumulatorOutputFormat::BFloat16), rows(gate_read + row * row_interval, 1, 0,
                    IcuInductionTarget::MxmAccumulatorAddress));
            add(rt::QueueKind::MxmCompute, 0,
                MxmControlInstruction::AccumulatorRead(2 + row, 0, true,
                    MxmAccumulatorOutputFormat::BFloat16), rows(up_read + row * row_interval, 1, 0,
                    IcuInductionTarget::MxmAccumulatorAddress));
          }
        continue;
      }
      add(rt::QueueKind::MxmCompute, 0,
          MxmControlInstruction::AccumulatorRead(
              0, phase == 1 ? 2 : 0, true,
              MxmAccumulatorOutputFormat::BFloat16),
          rows(read, kMoeTileRows, 1, IcuInductionTarget::MxmAccumulatorAddress),
          true);
    }
    // The native path stages Gate and streams Up.
    for (unsigned p = 0; p < 2; ++p) {
      if (!config.gate_direct) {
        const auto s = 40 + p;
        const auto arrival = 121 + unsigned(layout.mxm_result_output.column -
                            layout.mem_ports.input_column(s, StreamDirection::West));
        add(rt::QueueKind::Mem, memq(0, s, 0),
            MemInstruction::Write(200, StreamId::West(p)),
            rows(arrival, kMoeTileRows, 1, IcuInductionTarget::MemAddress), true);
        add(rt::QueueKind::Mem, memq(0, s, 0),
            MemInstruction::Read(200, StreamId::West(p)),
            rows(306 - vxm_latency(s), kMoeTileRows, 1, IcuInductionTarget::MemAddress),
            true);
      }
      const auto hidden_write = (config.gate_direct ? up_read + mxm_to_vxm + 9 : 306 + 18) +
                                unsigned(layout.mem_ports.input_column(
                                             48 + p, StreamDirection::East) -
                                         layout.vxm_output.column);
      // Keep logical Macro records in issue order for the packed delta chain.
      auto q = std::find_if(program.queues.begin(), program.queues.end(),
                            [&](const auto &q) {
                              return q.kind == rt::QueueKind::Mem &&
                                     q.index == memq(0, 48 + p, 0);
                            });
      check(q != program.queues.end(), "missing hidden input reader");
      auto spec =
          std::find_if(descriptor.queues.begin(), descriptor.queues.end(),
                       [&](const auto &x) {
                         return x.kind == 0 && x.index == memq(0, 48 + p, 0);
                       });
      auto hidden_schedule = rows(hidden_write, kMoeTileRows, 1, IcuInductionTarget::MemAddress);
      if (config.gate_direct)
        hidden_schedule.outer_interval = row_interval;
      q->commands.insert(
          q->commands.begin(),
          macro(MemInstruction::Write(220, StreamId::East(6 + p)),
                hidden_schedule));
      for (auto &binding : spec->bindings)
        ++binding.record;
      if (!config.gate_direct)
        spec->bindings.push_back({0, MacroBindingTarget::OuterCount,
                                  MacroTaskParameter::Rows, 1, 0, false});
      add(rt::QueueKind::Mem, memq(1, p, 0),
          MemInstruction::Write(0, StreamId::East(p)),
          rows(output_input + 2 +
                   unsigned(
                       layout.mem_ports.input_column(p, StreamDirection::East) -
                       layout.vxm_output.column),
               kMoeTileRows, 1, IcuInductionTarget::MemAddress),
          true, MacroTaskParameter::OutputBase);
    }
    for (unsigned p = 0; p < 4; ++p) {
      if (config.gate_direct && p < 2) {
        // A C0 stream operand also feeds the mirrored superlane group.
        for (unsigned row = 0; row < kMoeTileRows; ++row)
          for (unsigned issue : {gate_read, up_read})
            add(rt::QueueKind::Mem, memq(1, 4 + p, 1),
                MemInstruction::Read(0, StreamId::West(16 + p)),
                rows(issue + mxm_to_vxm + row * row_interval - vxm_latency(4 + p),
                     1, 0, IcuInductionTarget::MemAddress),
                false, MacroTaskParameter::WeightBase, 64);
      } else if (!config.gate_direct) {
        add(rt::QueueKind::Mem, memq(1, 4 + p, 1),
          MemInstruction::Read(0, StreamId::West(16 + p)),
          rows(306 - vxm_latency(4 + p), kMoeTileRows, 0,
               IcuInductionTarget::MemAddress),
          true, MacroTaskParameter::WeightBase, 64);
      }
      if (p < 2)
        add(rt::QueueKind::Mem, memq(1, 4 + p, 1),
            MemInstruction::Read(0, StreamId::West(16 + p)),
            rows(output_input - vxm_latency(4 + p), kMoeTileRows, 0,
                 IcuInductionTarget::MemAddress),
            true, MacroTaskParameter::WeightBase, 64);
    }
    rt::IcuProgram vxm;
    const auto emit_silu = [&](unsigned input, bool capture) {
      for (unsigned stage = 0; stage < 8; ++stage) {
        VxmLaneAluInstruction op;
        op.precision = VxmAluPrecision::Float32;
        op.output_type = VxmCastTarget::BFloat16;
        op.repeat_count = capture ? 1 : kMoeTileRows;
        op.lhs = stage == 0 ? VxmLaneOperand::StreamBFloat16()
                            : VxmLaneOperand::Previous();
        if (stage == 0) {
          op.operation = VxmAluOpcode::Negate;
          if (!capture)
            op.rhs = VxmLaneOperand::StreamBFloat16();
        }
        if (stage == 1)
          op.operation = VxmSpecialAluOpcode::Exp;
        if (stage == 2) {
          op.operation = VxmAluOpcode::Add;
          op.rhs = VxmLaneOperand::Imm(1.f);
        }
        if (stage == 3)
          op.operation = VxmSpecialAluOpcode::Reciprocal;
        if (stage == 4) {
          op.operation = VxmAluOpcode::Multiply;
          op.rhs = VxmLaneOperand::Original();
        }
        if (stage == 5 && !capture) {
          op.operation = VxmAluOpcode::Multiply;
          op.rhs = VxmLaneOperand::Aux();
        }
        if (stage == 7) {
          if (capture)
            op.local_scalar_write = true;
          else
            op.output_stream = 6;
        }
        vxm.emit_vxm(input - 1, stage, VxmChainDepth::Eight, op);
      }
    };
    if (config.gate_direct) {
      for (unsigned row = 0; row < kMoeTileRows; ++row) {
        emit_silu(gate_read + mxm_to_vxm + row * row_interval, true);
        for (unsigned stage = 0; stage < 8; ++stage) {
          VxmLaneAluInstruction op;
          op.precision = VxmAluPrecision::Float32;
          op.output_type = VxmCastTarget::BFloat16;
          if (stage == 0) op.lhs = VxmLaneOperand::StreamBFloat16();
          if (stage == 7) {
            op.operation = VxmAluOpcode::Multiply;
            op.rhs = VxmLaneOperand::Acc();
            op.output_stream = 6;
          }
          vxm.emit_vxm(up_read + mxm_to_vxm + row * row_interval - 1, stage,
                       VxmChainDepth::Eight, op);
        }
      }
    } else {
      emit_silu(306, false);
    }
    for (unsigned stage = 0; stage < 2; ++stage) {
      VxmLaneAluInstruction op;
      op.precision = VxmAluPrecision::Float32;
      op.output_type = VxmCastTarget::BFloat16;
      op.repeat_count = kMoeTileRows;
      op.lhs = stage == 0 ? VxmLaneOperand::StreamBFloat16()
                          : VxmLaneOperand::Previous();
      if (stage == 1)
        op.output_stream = 0;
      vxm.emit_vxm(output_input - 1, stage, VxmChainDepth::Two, op);
    }
    for (auto q : vxm.encode_queues())
      if (q.kind == rt::QueueKind::Vxm && !q.commands.empty()) {
        ExpertTemplateQueue spec{4, static_cast<unsigned>(q.index), {}, 0};
        unsigned pc = 0, packet = 0;
        for (const auto &c : q.commands) {
          if (c.instruction_kind == rt::InstructionKind::Vxm) {
            if (!config.gate_direct || packet == 2 * kMoeTileRows)
              spec.bindings.push_back({pc, MacroBindingTarget::NativeRepeatCount,
                                       MacroTaskParameter::Rows, 1, 0, false});
            ++packet;
            ++pc;
          } else
            ++pc;
        }
        descriptor.queues.push_back(std::move(spec));
        program.queues.push_back(std::move(q));
      }
#endif
    builder.expert_template(descriptor);
    if (last) builder.combine({1, expert_output, output}, 4);
    builder.completion_event(77, {last ? 4u : 3u});
    builder.wait_for(rt::QueueKind::Mem,
                     static_cast<std::uint16_t>(memq(1, 30, 0)), 77);
    if (!use_vxm_topk) {
#if !__has_include("ftlpu/sxm/native_packet.hpp")
      build_router(config.normalize_selected_logits);
#endif
      for (auto &q : program.queues)
        if (q.kind == rt::QueueKind::Routing)
          q.commands.insert(q.commands.begin(), {isa::encode_icu_nop(router_ready)});
    }
    program.max_cycle = std::max<std::size_t>(program.max_cycle, 600);
#if __has_include("ftlpu/sxm/native_packet.hpp")
    record_routing({context.map, "page", context.block}, program);
#endif
  }
#if __has_include("ftlpu/sxm/native_packet.hpp")
  void build_router(bool bf16_logits) {
    program = router_projection(T, input.columns, E, bf16_logits, 0,
                                {context.map, "page", context.block});
  }
#else
  void build_router(bool bf16_logits) {
    // A separate physical West MXM computes router logits once, before SELECT.
    // Its queues are not owned by the dynamically restarted expert template.
    const auto layout = make_configured_stream_layout();
    const auto latency = [&](unsigned slice, std::size_t endpoint) {
      return unsigned(endpoint - layout.mem_ports.output_column(slice, StreamDirection::East) + 1);
    };
    const auto global = [&](rt::QueueKind kind, unsigned index,
                            auto instruction, IcuMacroSchedule schedule) {
      auto q = std::find_if(
          program.queues.begin(), program.queues.end(),
          [&](const auto &q) { return q.kind == kind && q.index == index; });
      if (q == program.queues.end()) {
        program.queues.push_back({kind, static_cast<std::uint16_t>(index), {}});
        q = std::prev(program.queues.end());
        q->requires_raw_macro = true;
      }
      q->commands.push_back(macro(instruction, schedule));
    };
    for (unsigned s = 0; s < 16; ++s) {
      IcuMacroSchedule schedule;
      schedule.start_cycle = 30 - latency(s, layout.mxm_weight_input.column);
      schedule.inner_count = 4;
      schedule.inner_stride = 1;
      schedule.induction_target = IcuInductionTarget::MemAddress;
      global(rt::QueueKind::Mem, memq(1, s, s >= 4 && s < 8 ? 0 : 1),
             MemInstruction::Read(128, StreamId::East(s)), schedule);
    }
    const unsigned west_mxm = program.hardware.mxms_per_hemisphere;
    IcuMacroSchedule load;
    load.start_cycle = 30;
    load.inner_count = 4;
    load.inner_stride = 1;
    load.induction_target = IcuInductionTarget::MxmWeightColumn;
    global(rt::QueueKind::MxmLoad, west_mxm,
           MxmControlInstruction::IWDirect16(0, 0), load);
    for (unsigned p = 0; p < 2; ++p)
      global(rt::QueueKind::Mem, memq(1, 50 + p, 0),
             MemInstruction::Read(300, StreamId::East(p)),
             rows(50 - latency(50 + p, layout.mxm_activation_input.column), T, 1,
                  IcuInductionTarget::MemAddress));
    global(rt::QueueKind::MxmCompute, west_mxm,
           MxmControlInstruction::Compute(0, 0, 0, 0, 1,
                                          MxmAccumulatorDestination::Sram,
                                          MxmDataFormat::BFloat16),
           rows(50, T, 0, IcuInductionTarget::None));
    global(rt::QueueKind::MxmCompute, west_mxm,
           MxmControlInstruction::AccumulatorRead(
               0, 0, true, bf16_logits ? MxmAccumulatorOutputFormat::BFloat16
                                        : MxmAccumulatorOutputFormat::Float32),
           rows(120, T, 1, IcuInductionTarget::MxmAccumulatorAddress));
    // BF16 logits occupy the high two planes of the FP32 score view.
    const unsigned first_plane = bf16_logits ? 2 : 0;
    for (unsigned p = first_plane; p < 4; ++p) {
      const auto arrival = 120 +
                           unsigned(layout.mxm_result_output.column -
                                    layout.mem_ports.input_column(
                                        40 + p, StreamDirection::West)) +
                           1;
      global(rt::QueueKind::Mem, memq(1, 40 + p, 0),
             MemInstruction::Write(500, StreamId::West(p - first_plane)),
             rows(arrival, T, 1, IcuInductionTarget::MemAddress));
    }
  }
#endif
};

BinaryBinding binding(const RoutingTensorView &view, BindingAccess access,
                      std::uint32_t index, const char *role) {
  BinaryBinding result;
  result.access = access;
  result.index = index;
  result.role = role;
  result.name = role;
  result.element_type = BindingElementType::BF16;
  result.layout = BindingLayout::Fp16PairPlanar;
  result.byte_size = std::uint64_t(view.rows) * view.columns * 2;
  result.shape = {view.rows, view.columns};
  result.base_row = view.planes[0].base_row;
  result.instruction_count = view.rows * ((view.columns + kMoeTileWidth - 1) / kMoeTileWidth);
  result.address_stride = 1;
  result.bank = static_cast<std::uint16_t>(view.planes[0].bank);
  result.hemisphere_mask = static_cast<std::uint16_t>(1u << view.planes[0].hemisphere);
  result.slices = {static_cast<std::uint16_t>(view.planes[0].slice),
                   static_cast<std::uint16_t>(view.planes[1].slice)};
  return result;
}
} // namespace

#if __has_include("ftlpu/sxm/native_packet.hpp")
std::vector<ExpertWeightSegment> native_expert_segments(unsigned experts, unsigned width, unsigned hidden) {
  if (!experts || experts > ExpertWeightTableDescriptor::max_segments / kMoeTileSegments ||
      !width || width % kMoeTileWidth || width > panel_limit * kMoeTileWidth)
    throw std::invalid_argument("invalid NMX2 expert weight table dimensions");
  std::vector<ExpertWeightSegment> segments;
  if (!hidden || hidden % kMoeTileWidth ||
      hidden > (hw::kSramDepthRows - 64) / (width / kMoeTileWidth))
    throw std::invalid_argument("NMX2 hidden stripe exceeds expert weight SRAM");
  const auto vectors = hidden * (width / kMoeTileWidth);
  const auto pitch = std::max<std::size_t>(0x1000, vectors * hw::kPhysicalVectorBytes);
  for (unsigned expert = 0; expert < experts; ++expert)
    for (unsigned i = 0; i < kMoeTileSegments; ++i) {
      const auto address = 0x200000ull + segments.size() * pitch;
      if (i < 6)
        segments.push_back({address, vectors, unsigned(i >= 4), i, 1, 64, 30});
      else
        segments.push_back({address, 1, 1, i + 4, 1, 64, 30});
    }
  return segments;
}

void append_native_expert(BinaryProgram &program, ExpertMacroTemplateDescriptor &descriptor,
                          unsigned width, unsigned task_rows) {
  append_expert_page(program, descriptor, width, task_rows, false);
}

namespace {
// A single-row task has no variable repeat count. Encode the H stripe as
// affine runs so even a wide expert fits the shared RCU descriptor RAM.
nmx2::PanelTiming append_single_row_stripe(MxmProgram &mxm, unsigned load, unsigned step,
    unsigned blocks, bool down, rtl::BackendOperation down_op, bool emit) {
  using Op = rtl::BackendOperation;
  const auto first = nmx2::append_panel(mxm, load, 1, 32, rtl::WeightFormat::Bf16Direct,
                                        down ? down_op : Op::Store, down && emit, true);
  auto &runs = mxm.runs;
  const auto base = runs.size() - 4;
  runs[base].count = blocks;
  runs[base].interval = step;
  auto &compute = runs[base + 2];
  compute.per_token = false;
  compute.count = blocks;
  compute.interval = step;
  auto &backend = runs[base + 3];
  backend.per_token = false;
  if (down) {
    backend.count = blocks;
    backend.interval = step;
    backend.address_step = 1;
  } else {
    if (blocks > 2)
      runs.push_back({MxmStream::Backend, first.backend + step, blocks - 2, step,
                      rtl::BackendInstruction{Op::AccStore, 0, false}.encode({})});
    runs.push_back({MxmStream::Backend, first.backend + (blocks - 1) * step, 1, 1,
                    rtl::BackendInstruction{Op::AccOut, 0, true}.encode({})});
  }
  // The 32 dequant beats can repeat along either axis. Use the smaller
  // number of descriptors, bounded by the available active contexts.
  const auto dequant = runs[base + 1];
  if (blocks <= kMoeTileWidth) {
    for (unsigned i = 1; i < blocks; ++i)
      runs.push_back({MxmStream::Dequant, load + i * step, kMoeTileWidth, 1, dequant.word});
  } else {
    runs[base + 1].count = blocks;
    runs[base + 1].interval = step;
    for (unsigned i = 1; i < kMoeTileWidth; ++i)
      runs.push_back({MxmStream::Dequant, load + i, blocks, step, dequant.word});
  }
  return first;
}

void append_expert_page(BinaryProgram &program, ExpertMacroTemplateDescriptor &descriptor,
                        unsigned width, unsigned task_rows, bool carry, OperatorContext ctx) {
  if (!task_rows || task_rows > 32 || !width || width % kMoeTileWidth ||
      width > panel_limit * kMoeTileWidth)
    throw std::invalid_argument("NMX2 expert requires 1..32 rows and 1..8 full panels");
  const auto panels = width / kMoeTileWidth;
  const auto hidden = descriptor.output.columns;
  const auto blocks = hidden / kMoeTileWidth;
  if (!blocks || hidden % kMoeTileWidth || blocks > hw::kMxmAccumulatorRows / task_rows)
    throw std::invalid_argument("invalid expert output panel count");
  // All queues here are restarted by the RCU. Global router instructions
  // must never occupy these MEM queues.
  const char *op_name = nullptr;
  unsigned panel = 0;
  OperatorTile info{};
  const auto mem = [&](const char *role, unsigned side, unsigned slice, unsigned bank,
                       MemInstruction ins, unsigned cycle, unsigned count,
                       unsigned interval, unsigned stride, bool dynamic = false,
                       std::optional<MacroTaskParameter> base = {}, unsigned repeats = 1,
                       unsigned period = nvx1::slot, unsigned outer_stride = 0) {
    const auto index = memq(side, slice, bank);
    auto spec = std::ranges::find_if(descriptor.queues,
        [&](const auto &q) { return q.kind == 0 && q.index == index; });
    auto q = std::ranges::find_if(program.queues,
        [&](const auto &q) { return q.kind == QueueKind::Mem && q.index == index; });
    if (spec == descriptor.queues.end()) {
      check(q == program.queues.end(), "expert MEM queue conflicts with router");
      descriptor.queues.push_back({0, index, {}, 64});
      spec = std::prev(descriptor.queues.end());
      program.queues.push_back({QueueKind::Mem, static_cast<std::uint16_t>(index), {}});
      q = std::prev(program.queues.end());
      q->requires_raw_macro = true;
    }
    const auto record = static_cast<unsigned>(q->commands.size());
    IcuMacroSchedule schedule;
    schedule.start_cycle = cycle;
    schedule.inner_count = count;
    schedule.inner_interval = interval;
    schedule.inner_stride = stride;
    schedule.outer_count = repeats;
    schedule.outer_interval = repeats == 1 ? nvx1::slot : period;
    schedule.outer_stride = repeats == 1 ? 0 : outer_stride;
    schedule.induction_target = IcuInductionTarget::MemAddress;
    q->commands.push_back(macro(ins, schedule));
    record_access(ctx, op_name, panel, program, index, role, info, base == MacroTaskParameter::WeightBase);
    if (dynamic)
      spec->bindings.push_back({record, MacroBindingTarget::InnerCount, MacroTaskParameter::Rows});
    if (base)
      spec->bindings.push_back({record, MacroBindingTarget::Operand, *base, 1, 0, true});
  };
  using Param = MacroTaskParameter;
  constexpr unsigned interval = 32;
  MxmProgram east, west;
  west.unit = hw::kMxmsPerHemisphere;
  // The odd spacing keeps adjacent dynamic runs distinct even when the
  // descriptor verifier expands each per-token run to 32 rows.
  const unsigned step = 112 + task_rows * interval + (blocks > 1);
  const auto span = blocks * step;
  const auto projection = [&](unsigned side, unsigned weight, unsigned activation,
                              unsigned result, unsigned load, unsigned group, bool down) {
    using Op = rtl::BackendOperation;
    const bool restore = down && group == panels;
    op_name = restore ? "Restore" : down ? "Down" : weight ? "Up" : "Gate";
    panel = group;
    info = {task_rows, down ? hidden : width, restore ? 32u : down ? width : hidden,
            0, down ? 0 : group * 32, down && !restore ? group * 32 : 0,
            task_rows, down ? hidden : 32u, down ? 32u : hidden};
    const bool emit = !down || group + 1 == panels;
    const bool initial = restore || (!group && !carry);
    const auto down_op = initial ? (emit ? Op::DirectOut : Op::Store)
                                 : (emit ? Op::AccOut : Op::AccStore);
    auto &mxm = side ? west : east;
    const auto begin = mxm.runs.size();
    // Gate/Up reduce H into one FP32 accumulator per token. Down keeps
    // distinct (output panel, token) accumulators across F panels.
    const auto operation = [&](unsigned i) {
      if (down) return down_op;
      if (blocks == 1) return Op::DirectOut;
      return !i ? Op::Store : i + 1 == blocks ? Op::AccOut : Op::AccStore;
    };
    nmx2::PanelTiming first{};
    if (task_rows == 1 && blocks > 1) {
      first = append_single_row_stripe(mxm, load, step, blocks, down, down_op, emit);
      record_runs(ctx, op_name, group, mxm, begin, info);
    } else {
      for (unsigned i = 0; i < blocks; ++i) {
        const auto from = mxm.runs.size();
        const auto timing = nmx2::append_panel(mxm, load + i * step, 1, interval,
            rtl::WeightFormat::Bf16Direct, operation(i), down ? emit : i + 1 == blocks,
            true, static_cast<std::uint16_t>(down ? i * task_rows : 0));
        auto part = info;
        if (down) part.n_begin = i * 32;
        else part.k_begin = i * 32;
        part.columns = part.depth = 32;
        record_runs(ctx, op_name, group, mxm, from, part);
        if (!i) first = timing;
      }
    }
    const auto out_stride = descriptor.output.feature_stride;
    for (unsigned b = 0; b < 2; ++b) {
      const auto stream = b ? rtl::Config::raw_weight_hi : rtl::Config::raw_weight_lo;
      mem("weight", side, weight + b, 1,
          MemInstruction::Read(group * hidden, StreamId::East(stream)).with_delay3(),
          load - nmx2::distance + (weight + b) / hw::kMemSlicesPerGroup,
          kMoeTileWidth, 1, 1, false, Param::WeightBase, blocks, step, restore ? 0 : kMoeTileWidth);
      mem(restore ? "partial" : "activation", side, activation + b, 0,
          MemInstruction::Read(down && !restore ? 220 + group * task_rows : 0, StreamId::East(8 + b)).with_delay3(),
          first.compute - nmx2::distance + (activation + b) / hw::kMemSlicesPerGroup,
          task_rows, interval, 1, true, restore ? std::optional{Param::OutputBase} :
              down ? std::nullopt : std::optional{Param::InputBase},
          blocks, step, restore ? out_stride : down ? 0 : task_rows);
      if (emit)
        mem("result", side, result + b, 0, MemInstruction::Write(down ? 0 : 200, StreamId::West(16 + b)),
            first.backend + (down ? 0 : span - step) + nmx2::result_latency +
                nmx2::distance - (result + b) / hw::kMemSlicesPerGroup,
            task_rows, interval, 1, true, down ? std::optional{Param::OutputBase} : std::nullopt,
            down ? blocks : 1, step, down ? out_stride : 0);
    }
  };

  // BF16 Gate and Up enter an eight-stage FP32 chain. Keep both halves
  // until a second, two-stage chain rounds the product once to BF16.
  const auto swiglu = nvx1::swiglu(true);
  const auto narrow = nvx1::narrow_bf16();
  descriptor.vxm_output_east_mask = 1u << 3;
  VxmProgram vxm;
  const auto layout = make_configured_stream_layout();
  const auto read_at = [&](unsigned slice, unsigned arrival) {
    return arrival - stream_timing::issue_distance(
        layout.mem_ports.output_column(slice, StreamDirection::West), layout.vxm_input.column);
  };
  const auto write_at = [&](unsigned slice, unsigned ready) {
    return ready + stream_timing::issue_distance(
        layout.vxm_output.column, layout.mem_ports.input_column(slice, StreamDirection::East));
  };
  // The RCU binds MXM runs and MEM counts to valid_rows. NVX1 repeats
  // reduce, so use independent commands for the bounded scratch window.
  // A short task never projects or commits an unused scratch row.
  using nvx1::arrival;
  using nvx1::slot;
  unsigned load = 64;
  if (carry) {
    // Assignment order is identical on every page. Read this task's BF16
    // partials through OutputBase and multiply by the appended identity to
    // seed the West accumulator. Only the last Down panel writes them back.
    projection(1, 4, 0, 0, load, panels, true);
    load += span;
  }
  for (unsigned group = 0; group < panels; ++group) {
    projection(0, 0, 50, 40, load, group, false);
    projection(0, 2, 50, 42, load + span, group, false);
    const auto start = load + 2 * span - 16;
    const auto cast = start + task_rows * slot;
    const auto activation = vxm.runs.size();
    for (unsigned row = 0; row < task_rows; ++row)
      vxm.runs.push_back({start + row * slot, swiglu, false});
    for (unsigned row = 0; row < task_rows; ++row)
      vxm.runs.push_back({cast + row * slot, narrow, false});
    op_name = "SwiGLU";
    panel = group;
    info = {task_rows, width, 0, 0, group * 32, 0, task_rows, 32, 0};
    record_runs(ctx, group, vxm, activation, info);
    const auto a = start + arrival, c = cast + arrival;
    for (unsigned b = 0; b < 4; ++b) {
      mem(b < 2 ? "gate" : "up", 0, 40 + b, 0, MemInstruction::Read(200, StreamId::West(b)),
          read_at(40 + b, a), task_rows, slot, 1);
      mem("zero", 1, 10 + b, 1, MemInstruction::Read(0, StreamId::West(16 + b)),
          read_at(10 + b, a + 1), task_rows, slot, 0, false, Param::WeightBase);
      mem("product", 0, 36 + b, 0, MemInstruction::Write(210, StreamId::East(6 + b % 2)),
          write_at(36 + b, a + nvx1::swiglu_latency(true) + b / 2), task_rows, slot, 1);
      mem("product", 0, 36 + b, 0, MemInstruction::Read(210, StreamId::West(b % 2)),
          read_at(36 + b, c + b / 2), task_rows, slot, 1);
    }
    for (unsigned b = 0; b < 2; ++b) {
      mem("zero", 1, 10 + b, 1, MemInstruction::Read(0, StreamId::West(16 + b)),
          read_at(10 + b, c + 1), 2, 1, 0, false, Param::WeightBase, task_rows);
      mem("result", 1, 48 + b, 0, MemInstruction::Write(220 + group * task_rows, StreamId::East(b)),
          write_at(48 + b, c + nvx1::cast_latency), task_rows, slot, 1);
    }
    const auto down = cast + task_rows * slot + 16;
    projection(1, 4, 48, 0, down, group, true);
    // Native descriptors are validated for the hardware maximum of 32
    // rows before the RCU installs the actual count for each task.
    load = std::max(down + span, load + 2 * span - step + 32 * interval);
  }
  descriptor.mxm_programs = {std::move(east), std::move(west)};
  descriptor.vxm_program = std::move(vxm);
}
} // namespace
#endif

#if __has_include("ftlpu/sxm/native_packet.hpp")
namespace {
// The RCU can rank more experts than its weight descriptors can hold.
// Project all router columns first. After global SELECT drains, each token
// uses the same K+1 resident slots (including its sigmoid shared expert).
MoeTileProgram grouped_moe(const MoeTileConfig &config, OperatorMap *map) {
  // Global SELECT has no shared candidate. Only the resident PLAN needs
  // the extra expert ID and one free Top-K slot.
  if (!config.normalize_selected_logits || !config.vxm_topk || !config.shared_sigmoid_gate ||
      config.experts > RoutingConfig::max_experts || config.k >= RoutingConfig::max_k)
    throw std::invalid_argument("grouped MoE requires normalized Qwen routing within RCU capacity");
  auto local = config;
  local.tokens = local.task_rows = 1;
  local.experts = config.k;
  auto tile = build_moe_tile_program(local, map);
  auto &resident = tile.program;
  BinaryProgram parent;
  parent.hardware = resident.hardware;
  parent.target_name = resident.target_name;
  parent.target_abi = resident.target_abi;
  parent.bindings = std::move(resident.bindings);
  // Expose the full prefill to the session memory planner. The serialized
  // expert template is still a single-row fallback for a partial window.
  for (auto &binding : parent.bindings) {
    if (binding.access == BindingAccess::Internal) continue;
    binding.shape.at(0) = config.tokens;
    binding.byte_size *= config.tokens;
    binding.instruction_count *= config.tokens;
  }
  // The global projection uses a single SRAM panel of router weights.
  // Consecutive launches write distinct columns of the same score tensor.
  for (unsigned first = 0; first < config.experts; first += kMoeTileWidth) {
    const auto n = std::min(kMoeTileWidth, config.experts - first);
    auto projection = router_projection(config.tokens, config.hidden_width, n, true,
                                        first / kMoeTileWidth, {map, "router", parent.native_blocks.size()});
    projection.hardware = parent.hardware;
    projection.target_abi = parent.target_abi;
    projection.target_name = parent.target_name;
    if (first + n == config.experts) {
      RoutingProgramBuilder builder(projection);
      RouteSelectDescriptor select;
      select.tokens = config.tokens;
      select.experts = config.experts;
      select.k = config.k;
      select.choice_scores = view(RoutingElement::F32, config.tokens, config.experts, MoeTilePorts::scores);
      builder.select(select, 1);
      builder.completion_event(77, {1});
      builder.wait_for(QueueKind::Mem, static_cast<std::uint16_t>(memq(1, 30, 0)), 77);
      for (auto &q : projection.queues)
        if (q.kind == QueueKind::Routing)
          q.commands.insert(q.commands.begin(), {isa::encode_icu_nop(projection.max_cycle)});
    }
    record_routing({map, "router", parent.native_blocks.size()}, projection);
    parent.max_cycle += projection.max_cycle;
    parent.native_blocks.push_back(std::move(projection));
  }
  parent.max_cycle += resident.max_cycle;
  if (resident.native_blocks.empty()) {
    resident.bindings.clear();
    parent.native_blocks.push_back(std::move(resident));
  } else {
    for (auto &block : resident.native_blocks)
      parent.native_blocks.push_back(std::move(block));
  }
  return {std::move(parent), std::move(tile.segments)};
}
} // namespace
#endif

MoeTileProgram build_moe_tile_program(const MoeTileConfig &request, OperatorMap *map) {
  if (map) map->clear();
  auto config = request;
#if __has_include("ftlpu/sxm/native_packet.hpp")
  // Above 16 hidden panels, use one-row dispatch for the default schedule.
  // This lets compact repeats replace the per-token MXM descriptors and
  // leaves all accumulator rows available for independent output panels.
  if (config.task_rows == kMoeTileRows && config.hidden_width / kMoeTileWidth > 16)
    config.task_rows = 1;
#endif
  const auto total_experts = std::uint64_t(config.experts) + config.shared_sigmoid_gate;
  if (!config.tokens || config.tokens > kMoeTileWidth || !config.experts ||
      !config.k || config.k > config.experts)
    throw std::invalid_argument("MoE tile exceeds token or Top-K capacity");
  if (total_experts > ExpertWeightTableDescriptor::max_segments / kMoeTileSegments) {
#if __has_include("ftlpu/sxm/native_packet.hpp")
    return grouped_moe(config, map);
#else
    throw std::invalid_argument("legacy MoE exceeds DMA segment capacity");
#endif
  }
  if ((config.gate_direct || config.gate_weight_reuse) &&
      (!config.vxm_topk || !config.normalize_selected_logits || !config.shared_sigmoid_gate))
    throw std::invalid_argument("Triton expert schedule requires normalized VXM TopK and a sigmoid shared expert");
  if (config.retime_gate_reuse && !(config.gate_direct && config.gate_weight_reuse))
    throw std::invalid_argument("Gate reuse retiming requires both Gate direct and weight reuse");
#if !__has_include("ftlpu/sxm/native_packet.hpp")
  if (config.hidden_width != kMoeTileWidth || config.expert_width != kMoeTileWidth || config.task_rows != kMoeTileRows)
    throw std::invalid_argument("legacy MoE requires one 32-wide panel and two task rows");
#endif
  const auto build_page = [](const MoeTileConfig &config, unsigned page, bool last, OperatorMap *out) {
    TileEmitter emitter(config, page, last, out);
    if (config.normalize_selected_logits) {
      const auto router_input = view(RoutingElement::BF16, config.tokens, config.hidden_width,
                                     MoeTilePorts::routerHidden);
      emitter.program.bindings = {
          binding(emitter.input, BindingAccess::Input, 0, "moe_hidden"),
          binding(router_input, BindingAccess::Input, 1, "moe_router_hidden"),
          binding(emitter.output, BindingAccess::Output, 0, "moe_output")};
      auto zero_scores = binding(emitter.scores, BindingAccess::Internal, 0, "moe_router_scores");
      zero_scores.element_type = BindingElementType::F32;
      zero_scores.layout = BindingLayout::Fp32QuadPlanar;
      zero_scores.byte_size = std::uint64_t(config.tokens) * config.experts * 4;
      zero_scores.slices = {40, 41, 42, 43};
      zero_scores.initializer = BindingInitializer::Zero;
      emitter.program.bindings.push_back(std::move(zero_scores));
    }
    return MoeTileProgram{std::move(emitter.program), std::move(emitter.segments)};
  };
#if __has_include("ftlpu/sxm/native_packet.hpp")
  if (!config.expert_width || config.expert_width % kMoeTileWidth ||
      !config.task_rows || config.task_rows > 32)
    throw std::invalid_argument("invalid NMX2 expert dimensions");
  const unsigned h = config.hidden_width;
  const unsigned blocks = h / kMoeTileWidth;
  if (!blocks || h % kMoeTileWidth || blocks > hw::kMxmAccumulatorRows / config.task_rows ||
      (config.task_rows > 1 && (blocks - 1) * config.task_rows + 32 > hw::kMxmAccumulatorRows))
    throw std::invalid_argument("NMX2 hidden panels exceed Down accumulator capacity");
  // Reserve an extra identity tile for a continuation, plus the base row.
  const auto capacity = unsigned((hw::kSramDepthRows - 64 - kMoeTileWidth) / h);
  if (!capacity) throw std::invalid_argument("NMX2 hidden stripe exceeds SRAM");
  const auto groups = std::min({panel_limit, capacity, config.expert_width / kMoeTileWidth});
  unsigned rows = nmx2::weight_page_rows(groups * h, h, config.task_rows) / blocks;
  // Weight entries and the native template share the RCU descriptor RAM.
  // Let the actual encoder size the largest page (restore plus Combine)
  // instead of duplicating its variable-length instruction format here.
  for (;;) {
    try {
      if (config.expert_width == rows) return build_page(config, 0, true, map);
      auto probe = config;
      probe.expert_width = rows;
      (void)build_page(probe, 1, true, nullptr);
      break;
    } catch (const std::invalid_argument &e) {
      if (rows == kMoeTileWidth || std::string_view(e.what()) != "routing descriptor word capacity")
        throw;
      if (map) map->clear(); // Discard the failed capacity candidate.
      rows -= kMoeTileWidth;
    }
  }
  if (!config.normalize_selected_logits || !config.vxm_topk || !config.shared_sigmoid_gate)
    throw std::invalid_argument("paged experts require normalized Qwen routing with a shared expert");
  const auto pages = 1 + (config.expert_width - 1) / rows;
  if (pages > 65536) throw std::invalid_argument("too many native expert blocks");
  MoeTileProgram result;
  auto &parent = result.program;
  for (unsigned page = 0; page < pages; ++page) {
    auto part = config;
    part.expert_width = std::min(rows, config.expert_width - page * rows);
    auto block = build_page(part, page, page + 1 == pages, map);
    if (!page) {
      parent.hardware = block.program.hardware;
      parent.target_name = block.program.target_name;
      parent.target_abi = block.program.target_abi;
      parent.bindings = std::move(block.program.bindings);
    }
    block.program.bindings.clear();
    parent.max_cycle += block.program.max_cycle;
    parent.native_blocks.push_back(std::move(block.program));
    result.segments.insert(result.segments.end(), block.segments.begin(), block.segments.end());
  }
  return result;
#else
  return build_page(config, 0, true, map);
#endif
}
} // namespace ftlpu::software::runtime
