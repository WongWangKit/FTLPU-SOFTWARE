#pragma once
#include "ftlpu/core/bf16.hpp"
#include "ftlpu/software/runtime/macro_bitstream.hpp"

// Included by routing_runtime_test after its existing SRAM/assertion helpers.
static rt::QueueCommand task_macro(MemInstruction instruction,
                                   IcuMacroSchedule schedule) {
    const auto bits = isa::encode_mem_instruction(instruction);
    const auto kind = rt::InstructionKind::Mem;
  rt::QueueCommand c{
      static_cast<isa::EncodedIcuCommand>(isa::IcuCommandOpcode::Instruction),
      kind,
      static_cast<std::uint16_t>((bits >> 32) ? 2 : 1),
      {static_cast<std::uint32_t>(bits), static_cast<std::uint32_t>(bits >> 32),
       0, 0}};
  return rt::encode_macro_schedule_command(c, schedule);
}
static IcuMacroSchedule row_schedule(std::size_t cycle, std::size_t rows,
                                     std::int64_t stride,
                                     IcuInductionTarget target) {
  IcuMacroSchedule s;
  s.start_cycle = cycle;
  s.outer_count = rows;
  s.outer_stride = stride;
  s.induction_target = target;
  return s;
}
static void macro_case(bool dynamic, bool top2 = false) {
  const std::uint32_t tokens = top2      ? 3
                               : dynamic ? 42
                                         : 1,
                      rows = top2      ? 2
                             : dynamic ? 32
                                       : 1;
  rt::BinaryProgram p;
  rt::RoutingProgramBuilder b(p);
  RouteSelectDescriptor select;
  select.tokens = tokens;
  select.experts = 4;
  select.k = top2 ? 2 : 1;
  select.choice_scores = view(RoutingElement::F32, tokens, 4, 28, 0);
  b.select(select, 1);
  RoutePlanDescriptor plan;
  if (top2)
    plan.weights = view(RoutingElement::F32, tokens, 2, 36, 0);
  b.plan(plan, 2);
  RouteAddressDescriptor a;
  a.max_rows = rows;
  a.source = view(RoutingElement::BF16, tokens, 32, 44, 0);
  a.destination = view(RoutingElement::BF16, rows, 32, 50, 64);
  auto address = b.address_template(a);
  b.dispatch({1, address, rows}, 3);
  const auto segments = ftlpu::compiler::native::native_expert_segments(2, 32);
  constexpr unsigned count = rt::kMoeTileSegments;
  b.weight_table(1, {{0, count}, {0, count}, {0, count}, {count, count}}, segments);
  ExpertMacroTemplateDescriptor t;
  t.output = view(RoutingElement::BF16, tokens * select.k, 32, 0, 0, 1);
  RouteCombineDescriptor combine;
  combine.source = t.output;
  combine.destination = view(RoutingElement::BF16, tokens, 32, 8, 0, 1);
  ftlpu::compiler::native::append_native_expert(p, t, 32, rows);
  check(t.mxm_programs.size() == 2 && t.vxm_program &&
        std::ranges::all_of(t.queues, [](const auto &q) { return q.kind == 0; }),
        "expert task requires native MXM/VXM programs and MEM-only macro queues");
  b.expert_template(t);
  b.combine(combine, 4);
  b.completion_event(77, {4});
  b.wait_for(rt::QueueKind::Mem,
             static_cast<std::uint16_t>(
                 InstructionControlUnit::mem_queue(Hemisphere::West, 30, 0)),
             77);
  p.max_cycle = 200;
  if (dynamic) {
    rejects([&] {
      validate_routing_descriptor_references(p.routing_descriptors, 3);
    });
    rejects([&] {
      validate_routing_descriptor_references(p.routing_descriptors, 4);
    });
    auto invalid = p;
    for (auto &d : invalid.routing_descriptors)
      if (d.opcode == RoutingOpcode::ExpertTemplate)
        d.expert_template.queues.front().bindings.front().record = 999;
    rejects([&] {
      std::ostringstream discarded;
      rt::write_binary_program(invalid, discarded);
    });
    invalid = p;
    for (auto &d : invalid.routing_descriptors)
      if (d.opcode == RoutingOpcode::ExpertTemplate) {
        auto &runs = d.expert_template.mxm_programs.front().runs;
        runs.push_back(runs.front());
      }
    rejects([&] {
      std::ostringstream discarded;
      rt::write_binary_program(invalid, discarded);
    });
  }
  std::ostringstream os(std::ios::binary);
  rt::write_binary_program(p, os);
  const auto bytes = os.str();
  auto program = rt::read_binary_program(std::span(
      reinterpret_cast<const std::uint8_t *>(bytes.data()), bytes.size()));
  SystemHardwareConfiguration cfg;
  cfg.routing.enabled = true;
  auto system = std::make_unique<C2cDmaSystem>(
      Ddr4Config{}, hw::config::kDmaFifoDepthVectors, cfg);
  auto &chip = system->chip();
  rt::CModelRuntime runtime(*system);
  const auto input = [](unsigned token, unsigned c) {
    return c == 31 ? 1.f : static_cast<float>(token + c) / 64;
  };
  for (unsigned token = 0; token < tokens; ++token) {
    for (unsigned e = 0; e < 4; ++e)
      put(chip, select.choice_scores, token, e,
          std::bit_cast<std::uint32_t>(top2 ? (e == 3   ? 4.f
                                               : e == 1 ? 3.f
                                                        : 0.f)
                                       : e == (token < 37 ? 3u : 1u) ? 1.f
                                                                     : 0.f));
    if (top2) {
      put(chip, plan.weights, token, 0, std::bit_cast<std::uint32_t>(0.1f));
      put(chip, plan.weights, token, 1, std::bit_cast<std::uint32_t>(0.9f));
    }
    for (unsigned c = 0; c < 32; ++c)
      put(chip, a.source, token, c,
          Bf16::from_float(input(token, c)).bits());
  }
  for (std::size_t index = 0; index < segments.size(); ++index) {
    const auto &segment = segments[index];
    // Gate=16 from the constant last lane, Up=x. SwiGLU rounds to
    // 16*x at BF16 precision. Down applies the expert's exact scale.
    const float scale = index < count ? 1.f : 0.5f;
    rt::stage_native_expert_segment(*system, segment, index % count,
        [&](unsigned projection, unsigned n, unsigned k) {
          const float value = projection == 0 ? (k == 31 ? 16.f : 0.f)
                              : k != n ? 0.f : projection == 1 ? 1.f : scale / 16;
          return Bf16::from_float(value).bits();
        });
  }
  auto sentinel = t.output;
  sentinel.rows = t.output.rows + 1;
  auto final_sentinel = combine.destination;
  final_sentinel.rows = tokens + 1;
  for (unsigned c = 0; c < 32; ++c) {
    put(chip, sentinel, t.output.rows, c, 0xdeadu);
    put(chip, final_sentinel, tokens, c, 0xbeefu);
  }
  if (dynamic) {
    runtime.load_timed(program);
    check(!runtime.all_images_committed() &&
              chip.expert_macros().trace().empty(),
          "expert template ran before timed image commit");
  } else {
    runtime.load(program);
  }
  bool injected = false;
  std::uint64_t issues = 0;
  for (unsigned n = 0; n < 200000 && !runtime.kernel_done(); ++n) {
    try {
      runtime.run_until_complete(1);
    } catch (...) {
      const auto &tr = chip.expert_macros().trace();
      std::cerr << "macro failure physical=" << system->cycle() << " local="
                << (tr.empty() ? 0 : chip.cycle() - tr.back().start_cycle)
                << '\n';
      for (unsigned col = 0; col < 3; ++col)
        std::cerr << "col=" << col << " east0="
                  << chip.stream_fabric(Hemisphere::East)
                         .cell(col, 0, 0, StreamId::West(0))
                         .valid
                  << " west16="
                  << chip.stream_fabric(Hemisphere::West)
                         .cell(col, 0, 0, StreamId::West(16))
                         .valid
                  << '\n';
      throw;
    }
    const auto &trace = chip.expert_macros().trace();
    if(!chip.routing_combine().idle()) {
      check(!runtime.can_load_program() && !chip.icu().queue_completion_ready(77),
            "combine released completion or program switching before drain");
    }
    if (!trace.empty() && !trace.back().finish_cycle) {
      check(!runtime.can_load_program(),
            "active expert macro allowed program replacement");
      for (const auto &q : t.queues)
        chip.icu().visit_program_queue(
            static_cast<IcuMacroQueueKind>(q.kind), q.index, false,
            [&](const auto &queue) {
              const auto &event = queue.last_trace();
              if (event.action == IcuQueueAction::MacroIssue ||
                  event.action == IcuQueueAction::FunctionalIssue) {
                check(system->cycle() - 1 ==
                          trace.back().start_cycle + event.cycle,
                      "task queues lost common epoch");
                ++issues;
              }
            });
    }
    if (dynamic && trace.size() == 2 && !injected) {
      rejects([&] { chip.expert_macros().input_ready(trace.front().task); });
      injected = true;
    }
  }
  check(runtime.kernel_done() && runtime.can_load_program(),
        "expert macro pipeline timeout");
  const auto &trace = chip.expert_macros().trace();
  check(trace.size() == (top2      ? 4u
                         : dynamic ? 3u
                                   : 1u) &&
            issues > 0,
        "expert macro task trace missing");
  for (const auto &entry : trace)
    check(entry.finish_cycle > entry.start_cycle &&
              entry.output_segments == entry.task.valid_rows * 8,
          "TASK_DONE before output commit");
  for (unsigned token = 0; token < tokens; ++token)
    for (unsigned c = 0; c < 32; ++c) {
      const auto expert = token < 37 ? 3u : 1u;
      const auto assignment = top2      ? tokens + token
                              : dynamic ? (expert == 3 ? 5 + token : token - 37)
                                        : 0;
      const auto expected =
          input(token, c) * (expert == 3 ? 0.5f : 1.f);
      check(get(chip, t.output, assignment, c) ==
                Bf16::from_float(expected).bits(),
            "expert MXM/VXM numeric mismatch");
      auto final_expected = expected;
      if (top2) {
        const auto x = input(token, c);
        check(get(chip, t.output, token, c) == Bf16::from_float(x).bits(),
              "second expert output mismatch");
        const auto first = Bf16::from_float(x * 0.5f).to_float() * 0.1f;
        const auto second = Bf16::from_float(x).to_float() * 0.9f;
        final_expected = first + second;
      }
      check(get(chip, combine.destination, token, c) ==
                Bf16::from_float(final_expected).bits(),
            "device weighted combine mismatch");
    }
  for (unsigned c = 0; c < 32; ++c)
    check(get(chip, sentinel, t.output.rows, c) == 0xdeadu &&
              get(chip, final_sentinel, tokens, c) == 0xbeefu,
          "expert macro tail overwrite");
  if (dynamic)
    check(injected && chip.expert_weights().statistics().residency_hits ==
                          (top2 ? 2u : 1u),
          "dynamic task identity/residency not exercised");
  check(
      chip.routing_combine().statistics().contributions == tokens * select.k &&
          chip.routing_combine().statistics().committed_segments == tokens * 8,
      "combine physical accounting");
  std::cout << "macro+combine "
            << (top2      ? "top2"
                : dynamic ? "dynamic"
                          : "static")
            << " tasks=" << trace.size() << " cycles=" << system->cycle()
            << " numeric exact\n";
}
