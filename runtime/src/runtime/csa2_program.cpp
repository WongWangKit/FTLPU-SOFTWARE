#include "ftlpu/software/runtime/native_projection.hpp"
#include "ftlpu/software/runtime/stream_timing.hpp"
#include "ftlpu/software/runtime/csa2_program.hpp"

#include "ftlpu/software/runtime/imem_capacity.hpp"

#include <fstream>
#include <sstream>

namespace ftlpu::software::runtime::csa2 {

rt::BinaryProgram mxm_dot_page(U groups, U heads, U blocks) {
  require_indexer_geometry();
#if __has_include("ftlpu/sxm/native_packet.hpp")
  if (!heads || heads > mxm_dim)
    throw std::invalid_argument("invalid native CSA2 head count");
  const auto output = layout::planes(dot_group).front();
  NativeProjection spec{heads, std::int64_t(blocks) * mxm_dim, std::int64_t(groups) * mxm_dim};
  spec.activation = {mxm_query_slice, mxm_bank, mxm_input_row};
  spec.weight = {0, mxm_bank, mxm_input_row};
  spec.result = {output.slice, output.bank, output.base_row};
  return build_native_projection(spec, false);
#else
  const auto topology = make_configured_stream_layout();
  constexpr U columns_per_iw = hw::kMxmSupercellColumns;
  constexpr U iw_per_block = hw::kMxmSupercellsPerPlane;
  constexpr U weight_lead = 10, accumulator_drain = 12;
  const U first_read =
      first_input + (blocks - 1) * mxm_dim + heads + accumulator_drain;
  const U group_period = first_read - first_input + heads + 4;
  rt::BinaryProgram program;
  auto schedule = [](U start, U count, U stride, IcuInductionTarget target) {
    IcuMacroSchedule s;
    s.start_cycle = start;
    s.inner_count = count;
    s.inner_stride = stride;
    s.induction_target = target;
    return s;
  };
  auto emit_mxm = [&](rt::QueueKind queue, MxmControlInstruction instruction,
                      IcuMacroSchedule s) {
    const auto bits = isa::encode_mxm_instruction(instruction);
    layout::emit(program, queue, mxm_unit,
                 {0,
                  rt::InstructionKind::Mxm,
                  std::uint16_t(bits >> 32 ? 2 : 1),
                  {U(bits), U(bits >> 32)}},
                 s);
  };
  auto mem_read = [&](U slice, U row, U stream, U start, U count,
                      StreamEndpoint target) {
    const U latency = ftlpu::software::stream_timing::issue_latency(
        topology.mem_ports.output_column(slice, target.direction),
        target.column);
    layout::emit(
        program, rt::QueueKind::Mem,
        InstructionControlUnit::mem_queue(Hemisphere::West, slice, mxm_bank),
        layout::mem_cmd(MemInstruction::Read(row, StreamId::East(stream))),
        schedule(start - latency, count, 1, IcuInductionTarget::MemAddress));
  };
  for (U group = 0; group < groups; ++group) {
    const U offset = group * group_period;
    for (U block = 0; block < blocks; ++block) {
      const U compute = first_input + offset + block * mxm_dim;
      const U load = compute - weight_lead;
      const U buffer = block % 2;
      const U key_row = mxm_input_row + (group * blocks + block) * iw_per_block;
      for (U stream = 0; stream < 2 * columns_per_iw; ++stream)
        mem_read(stream, key_row, mxm_key_stream + stream, load, iw_per_block,
                 topology.mxm_weight_input);
      emit_mxm(
          rt::QueueKind::MxmLoad,
          MxmControlInstruction::IWDirect16(buffer, 0, mxm_key_stream),
          schedule(load, iw_per_block, 1, IcuInductionTarget::MxmWeightColumn));
      for (U byte = 0; byte < 2; ++byte)
        mem_read(mxm_query_slice + byte, mxm_input_row + block * heads, byte,
                 compute, heads, topology.mxm_activation_input);
      // Each MXM row is one head and each column is one candidate. Reuse
      // the same accumulator rows for the K tiles of this candidate group.
      emit_mxm(rt::QueueKind::MxmCompute,
               MxmControlInstruction::Compute(buffer, 0, 0, 0, 1,
                                              MxmAccumulatorDestination::Sram,
                                              MxmDataFormat::BFloat16, false),
               schedule(compute, heads, 0, IcuInductionTarget::None));
    }
    const U read = first_read + offset;
    emit_mxm(
        rt::QueueKind::MxmCompute, MxmControlInstruction::AccumulatorRead(0),
        schedule(read, heads, 1, IcuInductionTarget::MxmAccumulatorAddress));
    for (U byte = 0; byte < 4; ++byte) {
      const auto plane = layout::planes(dot_group, group * heads)[byte];
      const auto endpoint = topology.mxm_result_output;
      const U latency = ftlpu::software::stream_timing::issue_latency(
          endpoint.column,
          topology.mem_ports.input_column(plane.slice, endpoint.direction));
      layout::emit(
          program, rt::QueueKind::Mem, layout::queue(plane),
          layout::mem_cmd(
              MemInstruction::Write(plane.base_row, StreamId::West(byte))),
          schedule(read + latency, heads, 1, IcuInductionTarget::MemAddress));
    }
  }
  program.max_cycle = first_read + (groups - 1) * group_period + heads + 64;
  return program;
#endif
}

static void vxm_chain(rt::BinaryProgram &program, U terms, U outputs, bool weighted) {
  using A = VxmAluOpcode;
  using O = VxmLaneOperand;
  for (U stage = 0; stage < 8; ++stage) {
    const U setup = first_input - 1 + (stage == 7 ? 7 : 0);
    rt::QueueProgram queue{
        rt::QueueKind::Vxm, stage, {{isa::encode_icu_nop(setup)}}};
    VxmLaneAluInstruction op;
    op.precision = VxmAluPrecision::Float32;
    op.output_type = VxmCastTarget::Float32;
    if (stage == 0) {
      op.operation = weighted ? A::Bypass : A::Multiply;
      op.lhs = O::StreamFloat32();
      op.rhs = O::StreamFloat32();
    } else if (weighted && stage == 1) {
      op.operation = A::Max;
    } else if (weighted && stage == 2) {
      op.operation = A::Multiply;
      op.rhs = O::Aux();
    }
    auto emit = [&](U count, bool reset, bool emit_result) {
      op.repeat_count = count;
      if (stage == 7) {
        op.operation = A::Add;
        op.rhs = O::Acc();
        op.accumulator_write = true;
        op.accumulator_reset = reset;
        op.accumulator_emit = emit_result;
        if (emit_result)
          op.output_stream = 6;
        else
          op.output_stream.reset();
      }
      const auto packet =
          isa::encode_vxm_instruction(stage, VxmChainDepth::Eight, op);
      queue.commands.push_back({0,
                                rt::InstructionKind::Vxm,
                                3,
                                {U(packet.control), U(packet.control >> 32),
                                 packet.immediate_bits, 0}});
    };
    if (stage < 7) {
      emit(terms * outputs, false, false);
    } else
      for (U result = 0; result < outputs; ++result) {
        emit(1, true, false);
        emit(terms - 2, false, false);
        emit(1, false, true);
        if (result + 1 < outputs)
          queue.commands.push_back({isa::encode_icu_nop(terms - 3)});
      }
    program.queues.push_back(std::move(queue));
  }
}

rt::BinaryProgram score_page(U groups, U heads, U dim, U first_group,
                             bool weighted) {
  require_indexer_geometry();
  const auto topology = make_configured_stream_layout();
#if __has_include("ftlpu/sxm/native_packet.hpp")
  if (weighted) {
    // One native mirrored chain computes max(dot,0)*weight and accumulates
    // across heads. Only the final head writes the candidate vector to SRAM.
    rt::BinaryProgram page;
    VxmProgram vxm;
    VxmCommand command;
    auto& config = command.resident.config;
    config.global.chain = 1; // four ALUs per chain
    config.global.lhs = config.global.rhs = config.global.compute = rtl::Format::Fp32;
    config.global.lhs_bits = config.global.rhs_bits = 1;
    for (U q = 0; q < 4; ++q) config.active[q] = true;
    config.words[0] = unsigned(rtl::VxmOperation::Bypass);
    config.words[1] = unsigned(rtl::VxmOperation::Max) | (2u << 3); // immediate zero
    command.immediate[1] = 0;
    config.words[2] = unsigned(rtl::VxmOperation::Multiply) | (1u << 5); // head RHS
    config.words[3] = unsigned(rtl::VxmOperation::Add) | (3u << 3); // accumulator
    constexpr U slot = 96, arrival = 48, latency = 2 * 4 + 1 + 1;
    for (U g = 0; g < groups; ++g)
      for (U h = 0; h < heads; ++h) {
        command.phase = rtl::VxmTile::Phase{h == 0, h + 1 == heads, true, true};
        vxm.runs.push_back({(g*heads+h)*slot, command, false});
      }
    page.native_compute_images.push_back({NativeComputeImage::Kind::Vxm, 0,
                                          encode_vxm_program_image(vxm)});
    // FP32 is carried as low/high 16-bit beats on the same SR pair. Both
    // mirrored inputs must be driven; only the west result is used.
    for (U mirror = 0; mirror < 2; ++mirror)
      for (U rhs = 0; rhs < 2; ++rhs)
        for (U b = 0; b < 4; ++b) {
          const auto src = mirror ? RoutingPlane{0, 4*rhs+b, 0, 0}
                                  : layout::planes(rhs ? weight_group : dot_group)[b];
          const auto delay = stream_timing::issue_distance(
              topology.mem_ports.output_column(src.slice, StreamDirection::West), topology.vxm_input.column);
          IcuMacroSchedule s;
          s.start_cycle = arrival + mirror + b/2 - delay;
          s.inner_count = heads;
          s.inner_interval = slot;
          s.inner_stride = mirror ? 0 : 1;
          s.outer_count = groups;
          s.outer_interval = heads*slot;
          s.outer_stride = mirror || rhs ? 0 : heads;
          s.induction_target = IcuInductionTarget::MemAddress;
          const auto queue = InstructionControlUnit::mem_queue(static_cast<Hemisphere>(src.hemisphere), src.slice, src.bank);
          layout::emit(page, QueueKind::Mem, queue,
              layout::mem_cmd(MemInstruction::Read(src.base_row, StreamId::West(16*mirror+2*rhs+b%2))), s);
        }
    for (U b = 0; b < 4; ++b) {
      const auto dst = layout::planes(layout::dense_score, first_group)[b];
      const auto delay = stream_timing::issue_distance(topology.vxm_output.column,
          topology.mem_ports.input_column(dst.slice, StreamDirection::East));
      IcuMacroSchedule s;
      s.start_cycle = (heads-1)*slot + arrival + latency + delay + b/2;
      s.inner_count = groups;
      s.inner_interval = heads*slot;
      s.inner_stride = 1;
      s.induction_target = IcuInductionTarget::MemAddress;
      layout::emit(page, QueueKind::Mem, layout::queue(dst),
          layout::mem_cmd(MemInstruction::Write(dst.base_row, StreamId::East(2+b%2))), s);
    }
    page.max_cycle = groups*heads*slot + arrival;
    return page;
  }
#endif
  const U input_rows = groups * heads * (weighted ? 1 : dim);
  const U terms = weighted ? heads : dim;
  const U outputs = input_rows / terms;
  rt::BinaryProgram program;
  vxm_chain(program, terms, outputs, weighted);

  for (U byte = 0; byte < 4; ++byte) {
    auto read = [&](RoutingPlane source, Hemisphere side, U stream, U first,
                    U inner, U outer, U outer_interval, U stride,
                    U outer_stride) {
      IcuMacroSchedule s;
      s.start_cycle = first - ftlpu::software::stream_timing::issue_latency(
                                  topology.mem_ports.output_column(
                                      source.slice, StreamDirection::West),
                                  topology.vxm_input.column);
      s.inner_count = inner;
      s.inner_stride = stride;
      s.outer_count = outer;
      s.outer_interval = outer_interval;
      s.outer_stride = outer_stride;
      s.induction_target = IcuInductionTarget::MemAddress;
      const auto queue =
          InstructionControlUnit::mem_queue(side, source.slice, source.bank);
      layout::emit(program, rt::QueueKind::Mem, queue,
                   layout::mem_cmd(MemInstruction::Read(
                       source.base_row, StreamId::West(stream))),
                   s);
    };
    if (weighted) {
      read(layout::planes(dot_group)[byte], Hemisphere::West, byte, first_input,
           input_rows, 1, 1, 1, 0);
      read(layout::planes(weight_group)[byte], Hemisphere::West, 4 + byte,
           first_input, heads, groups, heads, 1, 0);
    } else {
      for (U group = 0; group < groups; ++group)
        read(layout::planes(key_group, group * dim)[byte], Hemisphere::West,
             byte, first_input + group * heads * dim, dim, heads, dim, 1, 0);
      read(layout::planes(query_group)[byte], Hemisphere::West, 4 + byte,
           first_input, heads * dim, groups, heads * dim, 1, 0);
    }
    read({0, byte, 0, 0}, Hemisphere::East, 16 + byte, first_input, input_rows,
         1, 1, 0, 0);
    read({0, 4 + byte, 0, 0}, Hemisphere::East, 20 + byte, first_input,
         input_rows, 1, 1, 0, 0);

    const auto target =
        weighted ? layout::planes(layout::dense_score, first_group)[byte]
                 : layout::planes(dot_group)[byte];
    const auto latency = ftlpu::software::stream_timing::issue_latency(
        topology.vxm_output.column,
        topology.mem_ports.input_column(target.slice, StreamDirection::East));
    IcuMacroSchedule write;
    write.start_cycle = first_input + 8 + terms - 1 + latency;
    write.inner_count = outputs;
    write.inner_interval = terms;
    write.inner_stride = 1;
    write.induction_target = IcuInductionTarget::MemAddress;
    layout::emit(program, rt::QueueKind::Mem, layout::queue(target),
                 layout::mem_cmd(MemInstruction::Write(
                     target.base_row, StreamId::East(6 + byte))),
                 write);
  }
  program.max_cycle = first_input + input_rows + 64;
  return program;
}

namespace {
constexpr std::string_view magic = "FTLPU-CSA2-1";

void validate_candidates(U candidates) {
  if (candidates < 512 || candidates > 16384 || candidates % 128)
    throw std::invalid_argument("CSA2 requires 512..16384 candidates in groups of 128");
}

U slab_limit(IndexerShape shape) {
  validate_candidates(shape.candidates);
  if (shape.heads < 4 || shape.heads > mxm_dim || !shape.dimension ||
      shape.dimension > 128 || shape.dimension % mxm_dim)
    throw std::invalid_argument("CSA2 Direct16 requires 4..32 heads and a dimension of 32, 64, 96 or 128");
  return std::min({groups_per_page, 400u / shape.heads,
                   U(hw::kSramDepthRows) / shape.dimension});
}

void check_capacity(const BinaryProgram& page) {
  const auto usage = analyze_physical_imem(page);
  if (!usage.fits() || usage.macro_context_overflow_queues)
    throw std::invalid_argument("CSA2 Indexer page exceeds physical i-MEM");
}

struct RadixEmitter {
  std::vector<BinaryProgram> pages;

  std::uint64_t run(const BinaryProgram& page, bool = false) {
    check_capacity(page);
    pages.push_back(page);
    return 0;
  }

  void fill(U, U, U) {
    throw std::logic_error("Radix first round requires a device-side parameter");
  }
  void write(U, U, U, U) {
    throw std::logic_error("Radix first round requires a device-side parameter");
  }
};
} // namespace

U indexer_page_groups(IndexerShape shape) { return slab_limit(shape); }

IndexerProgram lower_indexer(IndexerShape shape, U max_groups) {
  require_indexer_geometry();
  if (max_groups != indexer_page_groups(shape))
    throw std::invalid_argument("CSA2 page groups conflict with the execution image ABI");
  const U total_groups = shape.candidates / lanes;
  IndexerProgram result{shape.heads, shape.dimension, {}};
  for (U first = 0; first < total_groups; first += max_groups) {
    const U groups = std::min(max_groups, total_groups - first);
    auto dot = mxm_dot_page(groups, shape.heads, shape.dimension / mxm_dim);
    auto scores = score_page(groups, shape.heads, shape.dimension, first, true);
    check_capacity(dot);
    check_capacity(scores);
    result.tiles.push_back({first, groups, std::move(dot), std::move(scores)});
  }
  return result;
}

Top512Program lower_top512(U candidates, U pack_limit) {
  validate_candidates(candidates);
  if (pack_limit > 16384)
    throw std::invalid_argument("invalid CSA2 Radix packing limit");
  RadixEmitter emitter;
  using namespace radix::device_bucket;
  const U rows = candidates / lanes;
  fill_constant(emitter, radix::active, 0, -radix::unit, rows);
  for (U bucket = 0; bucket < 15; ++bucket)
    emitter.run(radix::cdf_boundary_page(4, 28, 0, bucket, radix::active,
                                         radix::dense_score, rows));
  reduce(emitter, radix::count, 0, 8, scratch);
  reduce(emitter, radix::count, 8, 7, scratch + 1);
  select_adjacent(emitter, 512, candidates, true, false, true);
  return {pack_limit, std::move(emitter.pages)};
}

void write_csa2_plan(const ExecutionPlan& plan, const std::filesystem::path& path) {
  std::ofstream output(path, std::ios::binary);
  if (!output)
    throw std::runtime_error("cannot write CSA2 plan: " + path.string());
  const auto* indexer = plan.indexer ? &*plan.indexer : nullptr;
  output << magic << ' ' << plan.candidates << ' '
         << (indexer ? indexer->heads : 0) << ' '
         << (indexer ? indexer->dimension : 0) << ' '
         << (plan.top512 ? plan.top512->first_round.size() : 0) << ' '
         << (plan.top512 ? plan.top512->pack_limit : 0) << '\n';
  if (indexer)
    for (const auto& tile : indexer->tiles) {
      write_binary_program(tile.dot, output);
      write_binary_program(tile.scores, output);
    }
  if (plan.top512)
    for (const auto& page : plan.top512->first_round)
      write_binary_program(page, output);
  if (!output)
    throw std::runtime_error("failed writing CSA2 plan: " + path.string());
}

ExecutionPlan read_csa2_plan(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  std::string line, signature, trailing;
  std::getline(input, line);
  std::istringstream header(line);
  U candidates = 0, heads = 0, dimension = 0, top = 0, limit = 0;
  if (!(header >> signature >> candidates >> heads >> dimension >> top >> limit) ||
      signature != magic || top > 128 || limit > 16384 || (!top && limit) ||
      static_cast<bool>(heads) != static_cast<bool>(dimension) ||
      (!heads && !top) || (header >> trailing))
    throw std::runtime_error("invalid CSA2 execution plan: " + path.string());
  validate_candidates(candidates);
  ExecutionPlan result{candidates};
  if (heads) {
    const U step = slab_limit({candidates, heads, dimension});
    auto& indexer = result.indexer.emplace(IndexerProgram{heads, dimension, {}});
    for (U first = 0; first < candidates / lanes; first += step) {
      const U groups = std::min(step, candidates / lanes - first);
      auto dot = read_binary_program(input);
      auto scores = read_binary_program(input);
      indexer.tiles.push_back({first, groups, std::move(dot), std::move(scores)});
    }
  }
  if (top) {
    auto& radix_plan = result.top512.emplace(Top512Program{limit, {}});
    for (U i = 0; i < top; ++i)
      radix_plan.first_round.push_back(read_binary_program(input));
  }
  if (input.peek() != std::istream::traits_type::eof())
    throw std::runtime_error("unexpected extra data in CSA2 plan");
  return result;
}

} // namespace ftlpu::software::runtime::csa2
