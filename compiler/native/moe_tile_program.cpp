#include "ftlpu/compiler/Native/moe_tile_program.hpp"

#include "ftlpu/software/runtime/vxm_top512_program.hpp"
#include "ftlpu/software/runtime/routing_program.hpp"
#include "ftlpu/system/tsp_slice_system.hpp"

#include "ftlpu/compiler/Native/native_projection.hpp"
#include "ftlpu/software/runtime/stream_timing.hpp"
#include "ftlpu/compiler/Native/resident_ffn_schedule.hpp"
#include "native_operator_map.hpp"
#include "native_swiglu.hpp"

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <string_view>

namespace ftlpu::compiler::native {
using namespace ftlpu::software::runtime;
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
unsigned memq(unsigned side, unsigned slice, unsigned bank) {
  return static_cast<unsigned>(InstructionControlUnit::mem_queue(
      static_cast<Hemisphere>(side), slice, bank));
}
BinaryProgram router_projection(unsigned tokens, unsigned hidden, unsigned experts,
                                bool bf16_logits, unsigned buffers, unsigned panel, OperatorContext ctx) {
  NativeProjection spec{tokens, hidden, experts};
  spec.activation = {50, 0, 300};
  spec.weight = {0, 1, 128};
  // BF16 logits occupy the upper bytes of zero-initialized FP32 planes.
  spec.result = {bf16_logits ? 42u : 40u, 0, 500 + panel * tokens};
  spec.bf16_output = bf16_logits;
  spec.ping_pong = buffers == 2;
  // The RCU expert ABI reserves 52 slices even when projection needs fewer.
  if constexpr (hw::kTileRows == 4 && hw::kLanesPerTile == 8 &&
                hw::kMemBytesPerLane == 1 && hw::kMemSliceColumns >= 52)
    return build_embedded_projection(spec, ctx);
  else
    throw std::invalid_argument("native MoE requires LPU32");
}

constexpr unsigned panel_limit = 8; // 32 RCU bindings, four per Gate/Up input panel
void append_expert_page(BinaryProgram&, ExpertMacroTemplateDescriptor&, unsigned, unsigned, bool, OperatorContext = {});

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
    build(config, page != 0, last);
  }

  void build(const MoeTileConfig &config, bool carry, bool last) {
    const bool use_vxm_topk = config.vxm_topk;
    build_router(config.normalize_selected_logits, config.router_buffer_limit);
    const auto router_ready = static_cast<unsigned>(program.max_cycle);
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
    append_expert_page(program, descriptor, config.expert_width, config.task_rows, carry, context);
    builder.expert_template(descriptor);
    if (last) builder.combine({1, expert_output, output}, 4);
    builder.completion_event(77, {last ? 4u : 3u});
    builder.wait_for(rt::QueueKind::Mem,
                     static_cast<std::uint16_t>(memq(1, 30, 0)), 77);
    if (!use_vxm_topk) {
      for (auto &q : program.queues)
        if (q.kind == rt::QueueKind::Routing)
          q.commands.insert(q.commands.begin(), {isa::encode_icu_nop(router_ready)});
    }
    program.max_cycle = std::max<std::size_t>(program.max_cycle, 600);
    record_routing({context.map, "page", context.block}, program);
  }
  void build_router(bool bf16_logits, unsigned buffers) {
    program = router_projection(T, input.columns, E, bf16_logits, buffers, 0,
                                {context.map, "page", context.block});
  }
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
void append_expert_page(BinaryProgram &program, ExpertMacroTemplateDescriptor &descriptor,
                        unsigned width, unsigned task_rows, bool carry, OperatorContext ctx) {
  if (!task_rows || task_rows > 32 || !width || width % kMoeTileWidth ||
      width > panel_limit * kMoeTileWidth)
    throw std::invalid_argument("NMX2 expert requires 1..32 rows and 1..8 full panels");
  const auto panels = width / kMoeTileWidth;
  const auto hidden = descriptor.output.columns;
  const auto blocks = hidden / kMoeTileWidth;
  const matmul::Accumulator acc{hw::kMxmAccumulatorRows, task_rows, task_rows == 1 ? 1 : 32};
  if (!acc.fits(blocks) || hidden % kMoeTileWidth)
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
                       unsigned period = 1, unsigned outer_stride = 0,
                       MacroBindingTarget row_count = MacroBindingTarget::InnerCount) {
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
    schedule.outer_interval = repeats == 1 ? 1 : period;
    schedule.outer_stride = repeats == 1 ? 0 : outer_stride;
    schedule.induction_target = IcuInductionTarget::MemAddress;
    q->commands.push_back(encode_macro_schedule_command(vxm512::mem_cmd(ins), schedule));
    record_access(ctx, op_name, panel, program, index, role, info, base == MacroTaskParameter::WeightBase);
    if (dynamic)
      spec->bindings.push_back({record, row_count, MacroTaskParameter::Rows});
    if (base)
      spec->bindings.push_back({record, MacroBindingTarget::Operand, *base, 1, 0, true});
  };
  using Param = MacroTaskParameter;
  constexpr unsigned interval = 1;
  MxmProgram east, west;
  east.unit = static_cast<unsigned>(matmul::resident_units.unit(0));
  west.unit = static_cast<unsigned>(matmul::resident_units.unit(1));
  // The task chooses one weight buffer. A panel owns it through the
  // last activation read. At II=1 the full 32-row validation domain of
  // adjacent dynamic runs also fits without any queue interleaving.
  constexpr auto lead = matmul::panel_lead(rtl::WeightFormat::Bf16Direct);
  const unsigned step = lead + task_rows;
  const auto span = blocks * step;
  const auto projection = [&](unsigned side, unsigned weight, unsigned activation,
                              unsigned result, unsigned load, unsigned group, bool down) {
    const bool restore = down && group == panels;
    op_name = restore ? "Restore" : down ? "Down" : weight ? "Up" : "Gate";
    panel = group;
    info = {task_rows, down ? hidden : width, restore ? 32u : down ? width : hidden,
            0, down ? 0 : group * 32, down && !restore ? group * 32 : 0,
            task_rows, down ? hidden : 32u, down ? 32u : hidden};
    const bool emit = !down || group + 1 == panels;
    const bool initial = restore || (!group && !carry);
    const matmul::Reduction across_groups{initial, emit};
    auto &mxm = side ? west : east;
    const auto begin = mxm.runs.size();
    // Gate/Up reduce H into one FP32 accumulator per token. Down keeps
    // distinct (output panel, token) accumulators across F panels.
    matmul::PanelTiming first{};
    if (task_rows == 1 && blocks > 1) {
      first = matmul::append_single_row_stripe(mxm, load, step, blocks,
          down ? matmul::Axis::N : matmul::Axis::K, across_groups);
      record_runs(ctx, op_name, group, mxm, begin, info);
    } else {
      for (unsigned i = 0; i < blocks; ++i) {
        const auto from = mxm.runs.size();
        const auto timing = matmul::append_panel(mxm, load + i * step, 1, interval,
            rtl::WeightFormat::Bf16Direct,
            down ? across_groups : matmul::Reduction{true, true}.part(i, blocks), true,
            true, acc.address(down ? i : 0));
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
          load - matmul::distance + (weight + b) / hw::kMemSlicesPerGroup,
          kMoeTileWidth, 1, 1, false, Param::WeightBase, blocks, step, restore ? 0 : kMoeTileWidth);
      mem(restore ? "partial" : "activation", side, activation + b, 0,
          MemInstruction::Read(down && !restore ? 220 + group * task_rows : 0, StreamId::East(8 + b)).with_delay3(),
          first.compute - matmul::distance + (activation + b) / hw::kMemSlicesPerGroup,
          task_rows, interval, 1, true, restore ? std::optional{Param::OutputBase} :
              down ? std::nullopt : std::optional{Param::InputBase},
          blocks, step, restore ? out_stride : down ? 0 : task_rows);
      if (emit)
        mem("result", side, result + b, 0, MemInstruction::Write(down ? 0 : 200, StreamId::West(16 + b)),
            first.backend + (down ? 0 : span - step) + matmul::result_latency +
                matmul::distance - (result + b) / hw::kMemSlicesPerGroup,
            task_rows, interval, 1, true, down ? std::optional{Param::OutputBase} : std::nullopt,
            down ? blocks : 1, step, down ? out_stride : 0);
    }
  };

  // BF16 Gate and Up enter an eight-stage FP32 chain. Keep both halves
  // until a second, two-stage chain rounds the product once to BF16.
  const auto swiglu = nvx1::outputs(nvx1::swiglu(true), 1);
  const auto narrow = nvx1::outputs(nvx1::narrow_bf16(), 1);
  const SwiGLUFrame frame(task_rows, true);
  const auto activation_period = unsigned(frame.activation.ii);
  const auto cast_period = unsigned(frame.cast.ii);
  VxmProgram vxm;
  const auto layout = make_configured_stream_layout();
  const auto read_at = [&](unsigned slice, unsigned arrival) {
    return arrival - ftlpu::software::stream_timing::issue_distance(
        layout.mem_ports.output_column(slice, StreamDirection::West), layout.vxm_input.column);
  };
  const auto write_at = [&](unsigned slice, unsigned ready) {
    return ready + ftlpu::software::stream_timing::issue_distance(
        layout.vxm_output.column, layout.mem_ports.input_column(slice, StreamDirection::East));
  };
  // The maximum task reserves the command window. On each launch the
  // RCU binds both NVX1 repeats and the matching MEM domains to valid_rows.
  // FP32 cast input from the mirror consumes two beats per live row.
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
    // Bind activation ingress after the last Up write in each byte
    // plane. The read and write share one non-preemptible MEM ICU.
    const auto backend = load + 2 * span - step + lead + matmul::backend_offset();
    unsigned start = 0;
    for (unsigned plane = 42; plane < 44; ++plane) {
      const auto end = backend + matmul::result_latency + matmul::distance
                     - plane / hw::kMemSlicesPerGroup + task_rows;
      const auto issue = read_at(plane, frame.input);
      if (end > issue) start = std::max(start, unsigned(end - issue));
    }
    const auto cast = start + unsigned(frame.activation.frame);
    const auto activation = vxm.runs.size();
    vxm.runs.push_back({start, swiglu, true});
    vxm.runs.push_back({cast, narrow, true});
    op_name = "SwiGLU";
    panel = group;
    info = {task_rows, width, 0, 0, group * 32, 0, task_rows, 32, 0};
    record_runs(ctx, group, vxm, activation, info);
    const auto a = start + frame.input, c = cast + frame.input;
    for (unsigned b = 0; b < 4; ++b) {
      mem(b < 2 ? "gate" : "up", 0, 40 + b, 0, MemInstruction::Read(200, StreamId::West(b)),
          read_at(40 + b, a), task_rows, activation_period, 1, true);
      mem("zero", 1, 10 + b, 1, MemInstruction::Read(0, StreamId::West(16 + b)),
          read_at(10 + b, a + 1), task_rows, activation_period, 0, true, Param::WeightBase);
      mem("product", 0, 36 + b, 0, MemInstruction::Write(210, StreamId::East(6 + b % 2)),
          write_at(36 + b, a + unsigned(frame.activation.latency) + b / 2), task_rows, activation_period, 1, true);
      mem("product", 0, 36 + b, 0, MemInstruction::Read(210, StreamId::West(b % 2)),
          read_at(36 + b, c + b / 2), task_rows, cast_period, 1, true);
    }
    for (unsigned b = 0; b < 2; ++b) {
      mem("zero", 1, 10 + b, 1, MemInstruction::Read(0, StreamId::West(16 + b)),
          read_at(10 + b, c + 1), 2, 1, 0, true, Param::WeightBase, task_rows,
          cast_period, 0, MacroBindingTarget::OuterCount);
      mem("result", 1, 48 + b, 0, MemInstruction::Write(220 + group * task_rows, StreamId::East(b)),
          write_at(48 + b, c + unsigned(frame.cast.latency)), task_rows, cast_period, 1, true);
    }
    const auto down = cast + unsigned(frame.cast.frame) + matmul::distance;
    projection(1, 4, 48, 0, down, group, true);
    load = down + span;
  }
  descriptor.mxm_programs = {std::move(east), std::move(west)};
  descriptor.vxm_program = std::move(vxm);
}
} // namespace

namespace {
// The RCU can rank more experts than its weight descriptors can hold.
// Project all router columns first. After global SELECT drains, each token
// uses the same K+1 resident slots (including its sigmoid shared expert).
MoeTileProgram grouped_moe(const MoeTileConfig &config, OperatorMap *map, const MoeTilePlan &selection) {
  auto local = config;
  local.tokens = 1;
  local.experts = config.k;
  const auto emit = [&](OperatorMap *out) {
    auto limits = selection;
    limits.grouped = false;
    limits.group_tokens = local.tokens;
    return build_moe_tile_program(local, out, &limits);
  };
  auto tile = emit(map);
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
                                        selection.router_weight_buffers, first / kMoeTileWidth, {map, "router", parent.native_blocks.size()});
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
  // A Combine terminates each resident alternative. The single-token
  // chain above is the mandatory fallback, including for older packages.
  // SELECT determines the actual union cardinality only after execution.
  // Emit only reachable (tokens, distinct winners) pairs. No token IDs,
  // expert identities or operand values are needed at compile time.
  const unsigned prefix = (config.experts + kMoeTileWidth - 1) / kMoeTileWidth;
  const unsigned capacity = ExpertWeightTableDescriptor::max_segments / kMoeTileSegments - 1;
  for (unsigned tokens = 2; tokens <= selection.group_tokens; ++tokens) {
    for (unsigned experts = config.k; experts <= std::min(capacity, tokens * config.k); ++experts) {
      local.tokens = tokens;
      local.experts = experts;
      OperatorMap variant;
      auto image = emit(map ? &variant : nullptr);
      const auto first = parent.native_blocks.size() - prefix;
      if (map) {
        for (auto run : variant.runs) {
          run.block += first;
          map->runs.push_back(run);
        }
        for (auto binding : variant.bindings) {
          binding.block += first;
          map->bindings.push_back(binding);
        }
      }
      // These are mutually exclusive choices, not sequential work.
      // The static cycle count remains router + one fallback chain.
      auto &body = image.program;
      if (body.native_blocks.empty()) {
        body.bindings.clear();
        parent.native_blocks.push_back(std::move(body));
      } else {
        for (auto &block : body.native_blocks)
          parent.native_blocks.push_back(std::move(block));
      }
    }
  }
  return {std::move(parent), std::move(tile.segments)};
}
} // namespace

// Resource bounds, independent of token values and physical addresses.
// For large E the global SELECT runs once. Each alternative has one
// local shared slot, and the one-token alternative is mandatory.
static MoeTilePlan constrained_tile(const MoeTileConfig &request, const MoeTilePlan *selected) {
  auto config = request;
  if (!config.tokens || config.tokens > kMoeTileWidth || !config.experts ||
      !config.k || config.k > config.experts)
    throw std::invalid_argument("MoE tile exceeds token or Top-K capacity");
  if constexpr (matmul::tile != kMoeTileWidth)
    throw std::invalid_argument("native MoE requires the LPU32 expert ports");
  const bool grouped = std::uint64_t(config.experts) + config.shared_sigmoid_gate >
                       ExpertWeightTableDescriptor::max_segments / kMoeTileSegments;
  if (grouped && (!config.normalize_selected_logits || !config.vxm_topk ||
                  !config.shared_sigmoid_gate || config.experts > RoutingConfig::max_experts ||
                  config.k >= RoutingConfig::max_k))
    throw std::invalid_argument("grouped MoE requires normalized Qwen routing within RCU capacity");
  // One load feeds every valid row of the same expert. The NMX2 task
  // has no conditional cross-task Load, so grow the dispatch domain.
  if (config.gate_direct || config.retime_gate_reuse)
    throw std::invalid_argument("NMX2 does not support legacy direct Gate or task retiming");
  if (config.gate_weight_reuse || (selected && selected->task_rows == 4 && config.task_rows == kMoeTileRows)) {
    if (grouped || config.hidden_width != kMoeTileWidth || config.expert_width != kMoeTileWidth ||
        !config.vxm_topk || !config.normalize_selected_logits || !config.shared_sigmoid_gate)
      throw std::invalid_argument("NMX2 expert reuse requires single-panel normalized Qwen routing");
    config.task_rows = 4;
  }
  // Compact single-row stripes bound descriptor growth on large H.
  if (grouped || (config.task_rows == kMoeTileRows &&
                  (config.hidden_width / kMoeTileWidth > 16 || (selected && selected->task_rows == 1))))
    config.task_rows = 1;
  if (!config.expert_width || config.expert_width % kMoeTileWidth ||
      !config.task_rows || config.task_rows > 32)
    throw std::invalid_argument("invalid NMX2 expert dimensions");
  const unsigned h = config.hidden_width;
  const unsigned blocks = h / kMoeTileWidth;
  const matmul::Accumulator acc{hw::kMxmAccumulatorRows, config.task_rows, config.task_rows == 1 ? 1 : 32};
  if (!h || h % kMoeTileWidth || !acc.fits(blocks))
    throw std::invalid_argument("NMX2 hidden panels exceed Down accumulator capacity");
  // Reserve an extra identity tile for a continuation, plus the base row.
  constexpr int64_t available = int64_t(hw::kSramDepthRows) - 64 - kMoeTileWidth;
  if (h > available) throw std::invalid_argument("NMX2 hidden stripe exceeds SRAM");
  const auto capacity = hw::kSramDepthRows / (blocks * (std::uint64_t(config.k) + 1));
  if (!capacity || (!grouped && capacity < config.tokens))
    throw std::invalid_argument("MoE combined expert outputs exceed SRAM");
  const auto group_tokens = std::min(config.tokens, unsigned(capacity));
  const auto buffers = std::min(2u, config.router_buffer_limit);
  if (!buffers) throw std::invalid_argument("MoE router has no MXM weight buffer");
  if (selected) {
    // Validate the supplied choices against the resource bounds without
    // invoking the optimizer again. Smaller pages and windows are legal.
    const auto columns = selected->max_page_columns;
    const auto panels = columns / kMoeTileWidth;
    if (!selected->router_weight_buffers || selected->router_weight_buffers > buffers ||
        selected->grouped != grouped || selected->task_rows != config.task_rows ||
        !selected->group_tokens || selected->group_tokens > group_tokens ||
        (!grouped && selected->group_tokens != config.tokens) ||
        !columns || columns % kMoeTileWidth || columns > config.expert_width ||
        panels > panel_limit || panels > available / h ||
        panels > matmul::swiglu_rows / config.task_rows)
      throw std::invalid_argument("invalid MoE Plan: incompatible RCU group, dispatch rows or page bound");
    return *selected;
  }
  matmul::Constraints limits;
  limits.max_panels = panel_limit;
  limits.consumer_rows = matmul::swiglu_rows;
  const auto plan = matmul::plan(matmul::WeightLayout(
      {config.task_rows, h, config.expert_width, kMoeTileWidth}),
      {available, hw::kSramDepthRows, hw::kMxmAccumulatorRows}, limits);
  return {config.task_rows, group_tokens, static_cast<unsigned>(plan.columns_per_page), grouped, buffers};
}

MoeTilePlan plan_moe_tile(const MoeTileConfig &request) {
  return constrained_tile(request, nullptr);
}

void verify_moe_tile(const MoeTileConfig &request, const MoeTilePlan &selected) {
  (void)constrained_tile(request, &selected);
}

MoeTileProgram build_moe_tile_program(const MoeTileConfig &request, OperatorMap *map,
                                      const MoeTilePlan *selected) {
  if (map) map->clear();
  auto config = request;
  MoeTilePlan defaults;
  if (selected) {
    verify_moe_tile(config, *selected);
  } else {
    defaults = plan_moe_tile(config);
    selected = &defaults;
  }
  config.task_rows = selected->task_rows;
  config.router_buffer_limit = selected->router_weight_buffers;
  if (selected->grouped) return grouped_moe(config, map, *selected);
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
  unsigned rows = selected->max_page_columns;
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
}
} // namespace ftlpu::compiler::native
