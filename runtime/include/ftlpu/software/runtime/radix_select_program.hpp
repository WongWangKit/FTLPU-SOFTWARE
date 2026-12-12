#pragma once

#include "ftlpu/software/runtime/stream_timing.hpp"
#include "ftlpu/software/runtime/vxm_top512_program.hpp"

#include <bit>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>

namespace ftlpu::software::runtime::radix_select {

using U = std::uint32_t;
using Planes = vxm512::Planes;
using enum VxmAluOpcode;
constexpr U digit = 0, active = 1, count = 2, cut_low = 3, cut_high = 4;
constexpr U output = 5, sign_active = 6;
// Compaction can reuse the sign mask and the released Indexer dot workspace.
constexpr U deferred_live0 = sign_active, deferred_live1 = 7;
constexpr U replicated_scores = 23, packed_scores = 24;
constexpr U pack_batch = 64;
constexpr U lanes = hw::kPhysicalVectorBytes;
constexpr U dense_score = vxm512::dense_score;
constexpr float unit = std::numeric_limits<float>::denorm_min();

struct Stage {
  VxmAluOpcode operation;
  VxmLaneOperand rhs = VxmLaneOperand::Imm(0);
};

inline void append_chain(BinaryProgram &program, std::array<Stage, 8> stages,
                         Planes lhs, Planes rhs, Planes dest, U rows,
                         bool accumulate, bool broadcast_rhs = false) {
  constexpr U first = 64, interval = 1;
  const auto layout = make_configured_stream_layout();
  auto read_direction = layout.vxm_input.direction,
       write_direction = layout.vxm_output.direction;
  const auto stream = [](StreamDirection dir, U index) {
    return dir == StreamDirection::West ? StreamId::West(index)
                                        : StreamId::East(index);
  };
  for (U i = 0; i < 8; ++i) {
    QueueProgram commands{QueueKind::Vxm, i, {}};
    commands.commands.push_back({isa::encode_icu_nop(first - 1)});
    const auto append = [&](U repeats, bool reset, bool emit) {
      VxmLaneAluInstruction op;
      op.operation = stages[i].operation;
      op.lhs = i ? VxmLaneOperand::Previous() : VxmLaneOperand::StreamFloat32();
      op.rhs = stages[i].rhs;
      op.repeat_count = repeats;
      op.precision = VxmAluPrecision::Float32;
      op.output_type = VxmCastTarget::Float32;
      op.accumulator_write = accumulate && i == 7;
      op.accumulator_reset = reset;
      op.accumulator_emit = emit;
      if (i == 7 && emit)
        op.output_stream = 6;
      const auto packet =
          isa::encode_vxm_instruction(i, VxmChainDepth::Eight, op);
      commands.commands.push_back({0,
                                   InstructionKind::Vxm,
                                   3,
                                   {U(packet.control), U(packet.control >> 32),
                                    packet.immediate_bits, 0}});
    };
    if (i == 7 && accumulate && rows > 1) {
      append(1, true, false);
      if (rows > 2)
        append(rows - 2, false, false);
      append(1, false, true);
    } else
      append(rows, i == 7 && accumulate, true);
    program.queues.push_back(std::move(commands));
  }
  for (U b = 0; b < 4; ++b) {
    for (U arg = 0; arg < 2; ++arg) {
      const auto p = arg ? rhs[b] : lhs[b];
      IcuMacroSchedule schedule;
      schedule.start_cycle = first -
                             vxm512::distance(layout.mem_ports.output_column(
                                                  p.slice, read_direction),
                                              layout.vxm_input.column) -
                             1;
      schedule.inner_count = rows;
      schedule.inner_interval = interval;
      schedule.inner_stride = arg && broadcast_rhs ? 0 : 1;
      schedule.induction_target = IcuInductionTarget::MemAddress;
      vxm512::emit(program, QueueKind::Mem, vxm512::queue(p),
                   vxm512::mem_cmd(MemInstruction::Read(
                       p.base_row, stream(read_direction, 4 * arg + b))),
                   schedule);
      // ICU VXM configurations are mirrored. Feed the unused mirror zeros
      // from independent banks so the physical bundle is complete.
      const U zero_slice = 4 * arg + b;
      schedule.start_cycle = first -
                             vxm512::distance(layout.mem_ports.output_column(
                                                  zero_slice, read_direction),
                                              layout.vxm_input.column) -
                             1;
      schedule.inner_stride = 0;
      vxm512::emit(
          program, QueueKind::Mem,
          InstructionControlUnit::mem_queue(Hemisphere::East, zero_slice, 0),
          vxm512::mem_cmd(MemInstruction::Read(
              0, stream(read_direction, 16 + 4 * arg + b))),
          schedule);
    }
    const auto p = dest[b];
    IcuMacroSchedule schedule;
    const U output_latency =
        7 + static_cast<U>(std::ranges::count_if(stages, [](const auto &stage) {
          return stage.operation == Multiply;
        }));
    schedule.start_cycle = first + output_latency +
                           vxm512::distance(layout.vxm_output.column,
                                            layout.mem_ports.input_column(
                                                p.slice, write_direction)) +
                           1 + (accumulate ? rows - 1 : 0);
    schedule.inner_count = accumulate ? 1 : rows;
    schedule.inner_interval = interval;
    schedule.inner_stride = 1;
    schedule.induction_target = IcuInductionTarget::MemAddress;
    vxm512::emit(program, QueueKind::Mem, vxm512::queue(p),
                 vxm512::mem_cmd(MemInstruction::Write(
                     p.base_row, stream(write_direction, 6 + b))),
                 schedule);
  }
  program.max_cycle = first + rows + 48;
}
inline Planes byte_input(U byte, U score_group = dense_score) {
  auto input = vxm512::planes(digit);
  input[0] = vxm512::planes(score_group)[byte];
  return input;
}

// A raw byte is an exact multiple of the smallest positive FP32 number.
// Clamp the difference to 0/1, apply the eligible-lane mask, and accumulate.
inline BinaryProgram cdf_page(U rows, U byte, U boundary, Planes destination,
                              U mask_group, U score_group,
                              bool accumulate = true) {
  using Operand = VxmLaneOperand;
  BinaryProgram program;
  append_chain(program,
               {{{Bypass, Operand::StreamFloat32()},
                 {Subtract, Operand::Imm(boundary * unit)},
                 {Max},
                 {Negate},
                 {Max, Operand::Imm(-unit)},
                 {Max, Operand::Aux()},
                 {Negate},
                 {accumulate ? Add : Bypass,
                  accumulate ? Operand::Acc() : Operand::Imm(0)}}},
               byte_input(byte, score_group), vxm512::planes(mask_group),
               destination, rows, accumulate);
  return program;
}

inline BinaryProgram cdf_boundary_page(U bits, U shift, U prefix, U bucket,
                                       U mask, U source, U rows) {
  const U digit_offset = shift % 8;
  const U base = (prefix << (bits + digit_offset)) & 255u;
  const U boundary = base + ((bucket + 1) << digit_offset) - 1;
  return cdf_page(rows, shift / 8, boundary, vxm512::planes(count, bucket),
                  mask, source);
}
inline BinaryProgram prefix_page(U rows) {
  using Operand = VxmLaneOperand;
  BinaryProgram program;
  append_chain(program,
               {{{Max, Operand::StreamFloat32()},
                 {Subtract, Operand::Imm(unit)},
                 {Bypass},
                 {Bypass},
                 {Bypass},
                 {Bypass},
                 {Bypass},
                 {Bypass}}},
               vxm512::planes(vxm512::less), vxm512::planes(vxm512::greater),
               vxm512::planes(active), rows, false);
  return program;
}

// Numeric comparisons consider signed zeros equal. Restrict the sign when
// the selected bit prefix reaches zero, before inspecting more FP32 bits.
inline BinaryProgram sign_page(U rows, bool negative) {
  using Operand = VxmLaneOperand;
  BinaryProgram program;
  append_chain(program,
               {{{Bypass, Operand::StreamFloat32()},
                 {Subtract, Operand::Imm(127 * unit)},
                 {Max},
                 {Negate},
                 {Max, Operand::Imm(-unit)},
                 {negative ? Bypass : Negate},
                 {negative ? Bypass : Subtract, Operand::Imm(unit)},
                 {Max, Operand::Aux()}}},
               byte_input(3), vxm512::planes(active),
               vxm512::planes(sign_active), rows, false);
  return program;
}

// Extract one source lane per record and replicate it across an SRAM row.
inline BinaryProgram extract_pair_page(std::span<const U> selected,
                                       Planes source, Planes dest, U first_rank,
                                       U byte_pair, U interval) {
  auto layout = make_configured_stream_layout();
  auto east = StreamDirection::East, west = StreamDirection::West;
  SxmInstruction::StreamList intermediate, destination;
  for (U i = 0; i < 16; ++i) {
    intermediate.push_back({StreamId::East(16 + i).packed()});
    destination.push_back({StreamId::West(i).packed()});
  }
  auto tr = SxmInstruction::Transpose(
      {{StreamId::East(0).packed()}, {StreamId::East(1).packed()}},
      intermediate);
  tr.input_row = SxmInstruction::kBroadcastInputRows;
  BinaryProgram p;
  for (U rank = 0; rank < selected.size(); ++rank) {
    const U id = selected[rank], lane = id % lanes;
    const U issue = 64 + rank * interval;
    IcuMacroSchedule schedule;
    schedule.start_cycle = issue;
    const auto tile = lane / hw::kLanesPerTile;
    // Select the source tile before selecting one row from the transpose.
    auto map = vxm512::identity_permutation();
    for (U i = 0; i < lanes; ++i)
      map[i] = tile * hw::kLanesPerTile + i % hw::kLanesPerTile;
    auto perm = SxmInstruction::Permute(intermediate, destination, map);
    const U row = lane % hw::kLanesPerTile;
    perm.output_row = row == hw::kLanesPerTile - 1
                          ? row
                          : SxmInstruction::kConsumeOutputRowBase + row;
    vxm512::emit(p, QueueKind::SxmTranspose, 1, encode_sxm_command(tr),
                 schedule);
    schedule.start_cycle = issue + 5;
    vxm512::emit(p, QueueKind::SxmPermute, 1, encode_sxm_command(perm),
                 schedule);
    schedule.induction_target = IcuInductionTarget::MemAddress;
    for (U b = 0; b < 2; ++b) {
      const auto src = source[byte_pair + b];
      schedule.start_cycle =
          issue -
          vxm512::distance(layout.mem_ports.output_column(src.slice, east),
                           layout.sxm_ports.input_column(east)) -
          1;
      vxm512::emit(
          p, QueueKind::Mem, vxm512::queue(src),
          vxm512::mem_cmd(MemInstruction::Read(id / lanes, StreamId::East(b))),
          schedule);
      const auto dst = dest[byte_pair + b];
      schedule.start_cycle =
          issue + 5 +
          vxm512::distance(layout.sxm_ports.output_column(west),
                           layout.mem_ports.input_column(dst.slice, west)) +
          1;
      vxm512::emit(p, QueueKind::Mem, vxm512::queue(dst),
                   vxm512::mem_cmd(MemInstruction::WriteTap(
                       first_rank + rank, StreamId::West(2 * row + b))),
                   schedule);
    }
  }
  p.max_cycle = 128 + selected.size() * interval;
  return p;
}

inline BinaryProgram collect_page(std::span<const U> selected, U first_rank) {
  return extract_pair_page(selected, vxm512::planes(vxm512::dense_id),
                           vxm512::planes(output), first_rank, 0, 32);
}

// Eight scalar rows become one 8-lane tile by transposing. An identity
// Permute emits all four tiles together. The normal tile skew of WriteTap
// then commits just the destination tile at the corresponding edge.
inline BinaryProgram pack_pair_page(U entries, U first_candidate, U dest_group,
                                    U byte_pair,
                                    U source_group = replicated_scores,
                                    U source_row = 0) {
  const auto layout = make_configured_stream_layout();
  constexpr auto east = StreamDirection::East, west = StreamDirection::West;
  constexpr U tile_lanes = hw::kLanesPerTile;
  constexpr U transpose_interval = 5;
  constexpr U tile_interval = 56;
  SxmInstruction::StreamList intermediate, output_streams;
  for (U i = 0; i < 2 * tile_lanes; ++i) {
    intermediate.push_back({StreamId::East(16 + i).packed()});
    output_streams.push_back({StreamId::West(i).packed()});
  }
  auto transpose = SxmInstruction::Transpose(
      {{StreamId::East(0).packed()}, {StreamId::East(1).packed()}},
      intermediate);
  auto permute = SxmInstruction::Permute(intermediate, output_streams,
                                         vxm512::identity_permutation());
  permute.output_row = tile_lanes - 1;
  BinaryProgram program;
  for (U base = 0; base < entries; base += tile_lanes) {
    const U issue = 64 + (base / tile_lanes) * tile_interval;
    const U position = first_candidate + base;
    const U tile = (position % lanes) / tile_lanes;
    for (U row = 0; row < tile_lanes; ++row) {
      transpose.input_row = row;
      IcuMacroSchedule schedule;
      schedule.start_cycle = issue + transpose_interval * row;
      vxm512::emit(program, QueueKind::SxmTranspose, 1,
                   encode_sxm_command(transpose), schedule);
    }
    constexpr U permute_delay =
        transpose_interval * (tile_lanes - 1) + hw::kTileRows + 1;
    IcuMacroSchedule schedule;
    schedule.start_cycle = issue + permute_delay;
    vxm512::emit(program, QueueKind::SxmPermute, 1, encode_sxm_command(permute),
                 schedule);
    schedule.induction_target = IcuInductionTarget::MemAddress;
    for (U b = 0; b < 2; ++b) {
      const auto src = vxm512::planes(source_group)[byte_pair + b];
      const auto latency =
          vxm512::distance(layout.mem_ports.output_column(src.slice, east),
                           layout.sxm_ports.input_column(east)) +
          1;
      IcuMacroSchedule reads;
      reads.start_cycle = issue - latency;
      reads.inner_count = std::min(tile_lanes, entries - base);
      reads.inner_interval = transpose_interval;
      reads.inner_stride = 1;
      reads.induction_target = IcuInductionTarget::MemAddress;
      vxm512::emit(program, QueueKind::Mem, vxm512::queue(src),
                   vxm512::mem_cmd(MemInstruction::Read(source_row + base,
                                                        StreamId::East(b))),
                   reads);
      if (reads.inner_count < tile_lanes) {
        reads.start_cycle += reads.inner_count * transpose_interval;
        reads.inner_count = tile_lanes - reads.inner_count;
        reads.inner_stride = 0;
        vxm512::emit(program, QueueKind::Mem, vxm512::queue(src),
                     vxm512::mem_cmd(MemInstruction::Read(
                         source_row + entries - 1, StreamId::East(b))),
                     reads);
      }
      const auto dst = vxm512::planes(dest_group)[byte_pair + b];
      schedule.start_cycle =
          issue + permute_delay +
          vxm512::distance(layout.sxm_ports.output_column(west),
                           layout.mem_ports.input_column(dst.slice, west)) +
          1 - tile;
      vxm512::emit(
          program, QueueKind::Mem, vxm512::queue(dst),
          vxm512::mem_cmd(MemInstruction::WriteTap(
              position / lanes, StreamId::West(2 * permute.output_row + b))),
          schedule);
    }
    program.max_cycle = issue + 96;
  }
  return program;
}

struct ScorePackingCycles {
  std::uint64_t extract{}, repack{};
};

template <class Device>
std::uint64_t copy_packed_scores(Device &device, std::span<const U> selected,
                                 U source, U destination,
                                 ScorePackingCycles *profile = nullptr) {
  const U size = static_cast<U>(selected.size());
  ScorePackingCycles cycles;
  for (U first = 0; first < size; first += pack_batch) {
    const U entries = std::min(pack_batch, size - first);
    const auto batch = selected.subspan(first, entries);
    for (U byte_pair : {0u, 2u}) {
      cycles.extract += device.run(extract_pair_page(
          batch, vxm512::planes(source), vxm512::planes(replicated_scores), 0,
          byte_pair, 16));
      cycles.repack +=
          device.run(pack_pair_page(entries, first, destination, byte_pair));
    }
  }
  if (profile)
    *profile = cycles;
  return cycles.extract + cycles.repack;
}

// Scratch rows above the score, candidate and Indexer input arenas. Keep the
// two inputs of a VXM program on distinct MEM slices.
namespace device_bucket {
constexpr U scratch = 6144;
static_assert(scratch + 31 < hw::kSramDepthRows);
constexpr U total_group = 13, record = scratch + 4;
constexpr std::array<U, 4> transposed{7, 8, 9, 10};
constexpr U pair0 = 11, pair1 = 12;
constexpr U before = 14, through = 15, direction = 16, positive = 17;
constexpr U sign_count = 18, rank = 19, margin_before = 20, margin_through = 21;
constexpr U gate = 22, negative_count = 23, signed_before = 24,
            signed_through = 25;
constexpr U digit_id = 4, payload = 5;
// Four transposed banks of eight FP32 rows, twenty-four other FP32 rows,
// and two low-byte-pair padding rows. Reuse the legacy extraction arena.
constexpr U scratch_bytes = (4 * 8 + 24) * lanes * sizeof(U) + 2 * lanes * 2;
constexpr U adjacent_scratch_bytes =
    (4 * 8 + 30) * lanes * sizeof(U) + 2 * lanes * 2;
using Operand = VxmLaneOperand;

struct Choice {
  U digit{}, rank{}, eligible{};
  bool operator==(const Choice &) const = default;
};

enum class SelectPhase {
  ExtractBoundaries,
  PackBoundaries,
  BroadcastSignCount,
  PrepareRank,
  SignBoundaries,
  ComputeMargins,
  TestBucket,
  BuildPayload,
  RoutePayload,
  SumPayload,
  WriteRecord,
  PrepareDirectRank,
  FindDigit,
  PickNeighbors,
  BuildDirectRecord,
  Count
};

template <class Device>
std::uint64_t run_page(Device &device, const BinaryProgram &program,
                       bool arithmetic, SelectPhase phase) {
  if constexpr (requires {
                  device.run_bucket_page(program, arithmetic, phase);
                }) {
    if (phase != SelectPhase::Count)
      return device.run_bucket_page(program, arithmetic, phase);
  }
  return device.run(program, arithmetic);
}

// Transpose up to eight histogram rows inside each of the four source tiles.
// Route a row from each transposed tile to the same eight destination lanes,
// in distinct banks, so the VXM can add two source tiles on each beat.
inline BinaryProgram transpose_counts(U source, U first_row, U row_count) {
  constexpr U tile_lanes = hw::kLanesPerTile;
  static_assert(hw::kTileRows == 4 && tile_lanes == 8 && lanes == 32);
  const auto layout = make_configured_stream_layout();
  constexpr auto east = StreamDirection::East, west = StreamDirection::West;
  constexpr U first_capture = 64, capture_interval = 5;
  constexpr U first_permute =
      first_capture + capture_interval * (tile_lanes - 1) + 9;
  // Leave time for the packed SXM macro decoder to admit each tile map.
  constexpr U permute_interval = 8;
  SxmInstruction::StreamList intermediate, output_streams;
  for (U i = 0; i < 2 * tile_lanes; ++i) {
    intermediate.push_back({StreamId::East(16 + i).packed()});
    output_streams.push_back({StreamId::West(i).packed()});
  }
  auto trans = SxmInstruction::Transpose(
      {{StreamId::East(0).packed()}, {StreamId::East(1).packed()}},
      intermediate);
  BinaryProgram program;
  for (U row = 0; row < tile_lanes; ++row) {
    IcuMacroSchedule schedule;
    schedule.start_cycle = first_capture + capture_interval * row;
    trans.input_row = row;
    vxm512::emit(program, QueueKind::SxmTranspose, 1, encode_sxm_command(trans),
                 schedule);
    for (U byte = 0; byte < 2; ++byte) {
      const auto plane = vxm512::planes(
          source, row < row_count ? first_row + row : scratch + 31)[byte];
      auto read = schedule;
      read.induction_target = IcuInductionTarget::MemAddress;
      read.start_cycle -= ftlpu::software::stream_timing::issue_distance(
          layout.mem_ports.output_column(plane.slice, east),
          layout.sxm_ports.input_column(east));
      vxm512::emit(program, QueueKind::Mem, vxm512::queue(plane),
                   vxm512::mem_cmd(MemInstruction::Read(plane.base_row,
                                                        StreamId::East(byte))),
                   read);
    }
  }
  for (U row = 0; row < tile_lanes; ++row) {
    for (U tile = 0; tile < hw::kTileRows; ++tile) {
      auto map = vxm512::identity_permutation();
      for (U lane = 0; lane < lanes; ++lane)
        map[lane] = tile * tile_lanes + lane % tile_lanes;
      auto perm = SxmInstruction::Permute(intermediate, output_streams, map);
      perm.output_row = row;
      perm.output_tile = 0;
      IcuMacroSchedule schedule;
      schedule.start_cycle =
          first_permute + permute_interval * (row * hw::kTileRows + tile);
      vxm512::emit(program, QueueKind::SxmPermute, 1, encode_sxm_command(perm),
                   schedule);
      for (U byte = 0; byte < 2; ++byte) {
        const auto plane =
            vxm512::planes(transposed[tile], scratch + row)[byte];
        auto write = schedule;
        write.induction_target = IcuInductionTarget::MemAddress;
        write.start_cycle += ftlpu::software::stream_timing::issue_distance(
            layout.sxm_ports.output_column(west),
            layout.mem_ports.input_column(plane.slice, west));
        vxm512::emit(program, QueueKind::Mem, vxm512::queue(plane),
                     vxm512::mem_cmd(MemInstruction::WriteTap(
                         plane.base_row, StreamId::West(2 * row + byte))),
                     write);
        program.max_cycle = std::max(program.max_cycle, write.start_cycle + 32);
      }
    }
  }
  return program;
}

template <class Device>
std::uint64_t
alu(Device &device, U lhs, U lhs_row, U rhs, U rhs_row, U dest, U dest_row,
    std::initializer_list<Stage> ops, U rows = 1, bool accumulate = false,
    SelectPhase phase = SelectPhase::Count, bool broadcast_rhs = false) {
  std::array<Stage, 8> stages;
  stages.fill({Bypass});
  std::copy(ops.begin(), ops.end(), stages.begin());
  if (accumulate)
    stages.back() = {Add, Operand::Acc()};
  BinaryProgram page;
  append_chain(page, stages, vxm512::planes(lhs, lhs_row),
               vxm512::planes(rhs, rhs_row), vxm512::planes(dest, dest_row),
               rows, accumulate, broadcast_rhs);
  return run_page(device, page, true, phase);
}

template <class Device>
std::uint64_t reduce(Device &device, U source, U source_row, U rows,
                     U out_row) {
  const bool gather_record = out_row == record;
  auto cycles =
      run_page(device, transpose_counts(source, source_row, rows), false,
               gather_record ? SelectPhase::RoutePayload : SelectPhase::Count);
  const auto pair = [&](U first, U dest) {
    return alu(device, transposed[first], scratch, transposed[first + 1],
               scratch, dest, scratch, {{Add, Operand::StreamFloat32()}},
               hw::kLanesPerTile, true,
               gather_record ? SelectPhase::SumPayload : SelectPhase::Count);
  };
  cycles += pair(0, pair0);
  cycles += pair(2, pair1);
  return cycles +
         alu(device, pair0, scratch, pair1, scratch, total_group, out_row,
             {{Add, Operand::StreamFloat32()}}, 1, false,
             gather_record ? SelectPhase::WriteRecord : SelectPhase::Count);
}

// The CDF is a count of raw digits strictly above d. Add C[-1] = n and
// C[15] = 0. Fixed SXM schedules align the adjacent values for all 16 bins.
inline U cdf_position(int digit) {
  if (digit < 0)
    return (scratch + 2) * lanes;
  if (digit == 15)
    return (scratch + 3) * lanes;
  return (scratch + U(digit) / 8) * lanes + U(digit) % 8;
}

template <class Device>
std::uint64_t select(Device &device, U k, U eligible, bool first,
                     bool negative) {
  std::uint64_t cycles = 0;
  device.fill(total_group, scratch + 2, eligible);
  std::array<U, 16> lower{}, upper{};
  for (U lane = 0; lane < lanes; ++lane) {
    const bool neg = first ? lane >= 8 : negative;
    device.write(direction, scratch, lane, std::bit_cast<U>(neg ? -1.f : 1.f));
    device.write(positive, scratch, lane, std::bit_cast<U>(neg ? 0.f : 1.f));
    device.write(digit_id, scratch, lane, lane);
    if (lane < lower.size()) {
      lower[lane] = cdf_position(int(lane) - int(neg));
      upper[lane] = cdf_position(int(lane) - int(!neg));
    }
  }
  const auto pack = [&](const auto &positions, U group) {
    cycles +=
        run_page(device,
                 extract_pair_page(positions, vxm512::planes(total_group),
                                   vxm512::planes(replicated_scores), 0, 0, 16),
                 false, SelectPhase::ExtractBoundaries);
    cycles += run_page(
        device, pack_pair_page(U(positions.size()), scratch * lanes, group, 0),
        false, SelectPhase::PackBoundaries);
  };
  pack(lower, before);
  pack(upper, through);
  if (first) {
    const std::array one{cdf_position(7)};
    cycles +=
        run_page(device,
                 extract_pair_page(one, vxm512::planes(total_group),
                                   vxm512::planes(sign_count), scratch, 0, 16),
                 false, SelectPhase::BroadcastSignCount);
  }

  // Set D = k - n + (n + negatives) * is_positive, with negatives used
  // only in the first round. For a raw boundary C the numeric margin is
  // s * C - D, with s = +1 on positive digits and -1 on negative digits.
  const auto transform = [&](SelectPhase phase, U a, U b, U dest,
                             std::initializer_list<Stage> ops,
                             U row = scratch) {
    cycles +=
        alu(device, a, scratch, b, scratch, dest, row, ops, 1, false, phase);
  };
  cycles += alu(device, sign_count, first ? scratch : scratch + 1, positive,
                scratch, rank, scratch,
                {{Bypass, Operand::StreamFloat32()},
                 {Add, Operand::Imm(eligible * unit)},
                 {Multiply, Operand::Aux()},
                 {Add, Operand::Imm((int(k) - int(eligible)) * unit)}},
                1, false, SelectPhase::PrepareRank);
  transform(SelectPhase::SignBoundaries, before, direction, signed_before,
            {{Multiply, Operand::StreamFloat32()}});
  transform(SelectPhase::SignBoundaries, through, direction, signed_through,
            {{Multiply, Operand::StreamFloat32()}});
  transform(SelectPhase::ComputeMargins, signed_before, rank, margin_before,
            {{Subtract, Operand::StreamFloat32()}});
  transform(SelectPhase::ComputeMargins, signed_through, rank, margin_through,
            {{Subtract, Operand::StreamFloat32()}});

  // X = before - k, Y = through - k. The winner has X < 0 and Y >= 0.
  // Make a negative cap of -16384*u for the winner and zero elsewhere.
  // Clamping each negative payload by that cap masks it exactly.
  transform(SelectPhase::TestBucket, margin_through, margin_before, gate,
            {{Bypass, Operand::StreamFloat32()},
             {Negate},
             {Subtract, Operand::Imm(unit)},
             {Max, Operand::Aux()},
             {Max, Operand::Imm(-unit)},
             {Negate},
             {Max},
             {Multiply, Operand::Imm(-16384.f)}});
  transform(SelectPhase::BuildPayload, digit_id, gate, payload,
            {{Bypass, Operand::StreamFloat32()},
             {Negate},
             {Max, Operand::Aux()},
             {Negate}});
  transform(SelectPhase::BuildPayload, margin_before, gate, payload,
            {{Bypass, Operand::StreamFloat32()},
             {Negate},
             {Max},
             {Negate},
             {Max, Operand::Aux()},
             {Negate}},
            scratch + 1);
  transform(SelectPhase::BuildPayload, margin_before, margin_through,
            negative_count, {{Subtract, Operand::StreamFloat32()}});
  transform(SelectPhase::BuildPayload, negative_count, gate, payload,
            {{Max, Operand::StreamFloat32()}, {Negate}}, scratch + 2);
  return cycles + reduce(device, payload, scratch, 3, record);
}

struct TileOutput {
  U column, group, row;
};

// Only tile 0 contains the eight live values. The last Permute releases all
// four transpose blocks; the WriteTap calendar commits only tile 0.
inline BinaryProgram route_tile0(U source, U source_row, U rows, bool broadcast,
                                 std::span<const TileOutput> outputs) {
  const auto layout = make_configured_stream_layout();
  constexpr auto east = StreamDirection::East, west = StreamDirection::West;
  SxmInstruction::StreamList intermediate, streams;
  for (U i = 0; i < 16; ++i) {
    intermediate.push_back({StreamId::East(16 + i).packed()});
    streams.push_back({StreamId::West(i).packed()});
  }
  auto transpose = SxmInstruction::Transpose(
      {{StreamId::East(0).packed()}, {StreamId::East(1).packed()}},
      intermediate);
  BinaryProgram program;
  for (U row = 0; row < (broadcast ? 1u : 8u); ++row) {
    IcuMacroSchedule issue;
    issue.start_cycle = 64 + 5 * row;
    transpose.input_row = broadcast ? SxmInstruction::kBroadcastInputRows : row;
    vxm512::emit(program, QueueKind::SxmTranspose, 1,
                 encode_sxm_command(transpose), issue);
    for (U b = 0; b < 2; ++b) {
      const auto plane = vxm512::planes(source, row < rows ? source_row + row
                                                           : scratch + 31)[b];
      auto read = issue;
      read.induction_target = IcuInductionTarget::MemAddress;
      read.start_cycle -= ftlpu::software::stream_timing::issue_distance(
          layout.mem_ports.output_column(plane.slice, east),
          layout.sxm_ports.input_column(east));
      vxm512::emit(program, QueueKind::Mem, vxm512::queue(plane),
                   vxm512::mem_cmd(
                       MemInstruction::Read(plane.base_row, StreamId::East(b))),
                   read);
    }
  }
  for (U i = 0; i < outputs.size(); ++i) {
    const auto [column, group, row] = outputs[i];
    const bool last = i + 1 == outputs.size();
    auto permute = SxmInstruction::Permute(intermediate, streams,
                                           vxm512::identity_permutation());
    permute.output_tile = last ? SxmInstruction::kAllOutputTiles : 0;
    permute.output_row = last && column < 7
                             ? SxmInstruction::kConsumeOutputRowBase + column
                             : column;
    IcuMacroSchedule issue;
    issue.start_cycle = (broadcast ? 73 : 108) + 8 * i;
    vxm512::emit(program, QueueKind::SxmPermute, 1, encode_sxm_command(permute),
                 issue);
    for (U b = 0; b < 2; ++b) {
      const auto plane = vxm512::planes(group, row)[b];
      auto write = issue;
      write.induction_target = IcuInductionTarget::MemAddress;
      write.start_cycle += ftlpu::software::stream_timing::issue_distance(
          layout.sxm_ports.output_column(west),
          layout.mem_ports.input_column(plane.slice, west));
      vxm512::emit(program, QueueKind::Mem, vxm512::queue(plane),
                   vxm512::mem_cmd(MemInstruction::WriteTap(
                       plane.base_row, StreamId::West(2 * column + b))),
                   write);
      program.max_cycle = std::max(program.max_cycle, write.start_cycle + 32);
    }
  }
  return program;
}

template <class Device>
std::uint64_t sum_tile0(Device &device, U source, U rows, bool broadcast,
                        U dest, SelectPhase phase) {
  std::array<TileOutput, 8> outputs{};
  for (U j = 0; j < outputs.size(); ++j)
    outputs[j] = {j, transposed[0], scratch + j};
  auto cycles =
      run_page(device, route_tile0(source, scratch, rows, broadcast, outputs),
               false, phase);
  return cycles + alu(device, transposed[0], scratch, direction, scratch + 24,
                      dest, scratch, {}, 8, true, phase, true);
}

template <class Device>
void prepare_adjacent(Device &device, bool fused = false) {
  for (U row = 0; row < 2; ++row) {
    for (U lane = 0; lane < lanes; ++lane) {
      const bool sentinel = row == 1 && lane == 7;
      const U id = lane < 8 && !sentinel ? row * 8 + lane : 17;
      device.write(before, scratch + 8 + row, lane, id);
      device.write(through, scratch + 8 + row, lane, sentinel ? 0 : id + 1);
    }
  }
  if (fused)
    for (U lane = 0; lane < lanes; ++lane) {
      device.write(before, scratch + 26, lane, lane == 7 ? 1 : 0);
      device.write(digit_id, scratch + 8, lane, lane);
    }
}

template <class Device>
std::uint64_t fill_constant(Device &device, U dest, U row, float value,
                            U rows = 1) {
  // The digit workspace stays zero outside of the byte alias used by CDF.
  return alu(device, digit, 0, direction, scratch + 24, dest, row,
             {{Add, Operand::Imm(value)}}, rows, false, SelectPhase::Count,
             true);
}

template <class Device>
std::uint64_t select_adjacent(Device &device, U k, U eligible, bool first,
                              bool negative, bool fused = false) {
  constexpr U flag_sums = gate, pick_mask = margin_before;
  constexpr U picked = margin_through, neighbor_totals = negative_count;
  constexpr U positive_cap = direction;
  constexpr float cap = 16384.f;
  using P = SelectPhase;
  std::uint64_t cycles = 0;
  const auto op = [&](P phase, U left, U right, U dest,
                      std::initializer_list<Stage> stages,
                      U out_row = scratch) {
    cycles += alu(device, left, scratch, right, scratch, dest, out_row, stages,
                  1, false, phase);
  };

  // Convert the numeric rank to a rank in descending raw digit order. In
  // the mixed-sign first round, C[7] is the number of negative scores.
  const U reversed_rank = eligible - k + 1;
  if (first) {
    const std::array one{cdf_position(7)};
    cycles +=
        run_page(device,
                 extract_pair_page(one, vxm512::planes(total_group),
                                   vxm512::planes(sign_count), scratch, 0, 16),
                 false, P::PrepareDirectRank);
    op(P::PrepareDirectRank, sign_count, positive, positive_cap,
       {{Add, Operand::Imm((int(k) - int(eligible)) * unit)},
        {Max},
        {Negate},
        {Add, Operand::Imm(unit)},
        {Max},
        {Multiply, Operand::Imm(-cap)}});
    op(P::PrepareDirectRank, sign_count, positive_cap, positive,
       {{Bypass, Operand::StreamFloat32()},
        {Add, Operand::Imm(k * unit)},
        {Negate},
        {Max, Operand::Aux()},
        {Negate}});
    op(P::PrepareDirectRank, positive_cap, positive, rank,
       {{Bypass, Operand::StreamFloat32()},
        {Multiply, Operand::Imm(reversed_rank / cap)},
        {Add, Operand::Aux()},
        {Add, Operand::Imm(reversed_rank * unit)}});
  } else if (fused) {
    const U digit_rank = negative ? reversed_rank : k;
    cycles += fill_constant(device, rank, scratch, digit_rank * unit);
  } else {
    device.fill(rank, scratch, negative ? reversed_rank : k);
  }

  // The first boundary with C[d] < rank is d = sum(C[j] >= rank).
  // Reduce the two CDF rows vertically, then the eight lanes in tile 0.
  cycles += alu(device, total_group, scratch, rank, scratch, flag_sums, scratch,
                {{Subtract, Operand::StreamFloat32()},
                 {Add, Operand::Imm(unit)},
                 {Max},
                 {Negate},
                 {Max, Operand::Imm(-unit)},
                 {Negate}},
                2, true, P::FindDigit, true);
  cycles += sum_tile0(device, flag_sums, 1, true, payload, P::FindDigit);

  // Match indices against the device-produced digit. For the upper count
  // match j+1 and use the now-dead C[15] slot to supply C[-1] = eligible.
  // On the lower path a miss for digit 15 gives the required C[15] = 0.
  if (fused)
    cycles += alu(device, before, scratch + 26, total_group, scratch + 1,
                  total_group, scratch + 1,
                  {{Bypass, Operand::StreamFloat32()},
                   {Multiply, Operand::Imm(float(eligible))},
                   {Add, Operand::Aux()}},
                  1, false, P::PickNeighbors);
  else
    device.write(total_group, scratch + 1, 7, eligible);
  for (U upper = 0; upper < 2; ++upper) {
    constexpr U rows = 2;
    cycles +=
        alu(device, upper ? through : before, scratch + 8, payload, scratch,
            signed_before, scratch, {{Subtract, Operand::StreamFloat32()}},
            rows, false, P::PickNeighbors, true);
    // The lane-local original operand makes abs(id - digit) available with
    // Negate/Max. An exact zero becomes a negative cap; all misses become 0.
    cycles += alu(device, signed_before, scratch, direction, scratch + 24,
                  pick_mask, scratch,
                  {{Negate},
                   {Max, Operand::Original()},
                   {Negate},
                   {Add, Operand::Imm(unit)},
                   {Max},
                   {Multiply, Operand::Imm(-cap)}},
                  rows, false, P::PickNeighbors, true);
    cycles += alu(device, total_group, scratch, pick_mask, scratch, picked,
                  scratch + upper,
                  {{Bypass, Operand::StreamFloat32()},
                   {Negate},
                   {Max, Operand::Aux()},
                   {Negate}},
                  rows, true, P::PickNeighbors);
  }
  cycles +=
      sum_tile0(device, picked, 2, false, neighbor_totals, P::PickNeighbors);
  const std::array neighbors{TileOutput{0, before, scratch},
                             TileOutput{1, through, scratch}};
  cycles += run_page(device,
                     route_tile0(neighbor_totals, scratch, 1, true, neighbors),
                     false, P::PickNeighbors);

  if (first) {
    op(P::BuildDirectRecord, rank, before, signed_before,
       {{Subtract, Operand::StreamFloat32()}});
    op(P::BuildDirectRecord, rank, through, signed_through,
       {{Subtract, Operand::StreamFloat32()}, {Subtract, Operand::Imm(unit)}});
    op(P::BuildDirectRecord, signed_before, positive_cap, sign_count,
       {{Bypass, Operand::StreamFloat32()},
        {Negate},
        {Max, Operand::Aux()},
        {Negate}});
    op(P::BuildDirectRecord, positive_cap, signed_through, positive,
       {{Bypass, Operand::StreamFloat32()},
        {Negate},
        {Add, Operand::Imm(-cap * unit)},
        {Max, Operand::Aux()},
        {Negate}});
    op(P::BuildDirectRecord, sign_count, positive, payload,
       {{Add, Operand::StreamFloat32()}}, scratch + 1);
  } else if (negative) {
    op(P::BuildDirectRecord, through, rank, payload,
       {{Subtract, Operand::StreamFloat32()}, {Add, Operand::Imm(unit)}},
       scratch + 1);
  } else {
    op(P::BuildDirectRecord, rank, before, payload,
       {{Subtract, Operand::StreamFloat32()}}, scratch + 1);
  }
  op(P::BuildDirectRecord, through, before, payload,
     {{Subtract, Operand::StreamFloat32()}}, scratch + 2);
  return cycles + run_page(device,
                           pack_pair_page(3, record * lanes, total_group, 0,
                                          payload, scratch),
                           false, P::BuildDirectRecord);
}
} // namespace device_bucket

inline std::uint64_t histogram_sram_bytes(U n, U bits) {
  // One score-byte plane, three zero-extend planes, four mask planes,
  // one four-plane result row per threshold and eight mirror-stream rows.
  return (8ull * (n / lanes) + 4 * ((1u << bits) - 1) + 8) * lanes;
}

inline std::uint64_t select_sram_bytes(U n, U k, U bits) {
  // Also reserve the rest of the score, dense IDs, sign mask, two predicate
  // arenas, output, cutoff constants, and unused TOP1 inputs and outputs.
  return histogram_sram_bytes(n, bits) +
         (19ull * (n / lanes) + 4 * k + 48) * lanes;
}

struct BucketByteRange {
  U byte, low, high;
};

inline BucketByteRange bucket_byte_range(U remaining, U prefix) {
  const U shift = remaining % 8;
  const U low = (prefix << shift) & 255u;
  return {remaining / 8, low, low + (1u << shift) - 1};
}

struct PackingRound {
  U shift, source_slots, candidates;
  ScorePackingCycles cycles;
};

struct DeferredRound {
  U shift, candidates;
  std::uint64_t cycles;
};

struct ReadRows {
  U group, row, rows, bytes;
  U lanes_per_row = lanes;
};

// The host reads the VXM's partial counts and predicates between pages,
// chooses the next prefix, then supplies the schedule for stable extraction.
// The score tensor stays on device throughout the selection.
template <class Device> struct RadixRun {
  Device &device;
  U n, bits;
  bool fused{};
  std::span<const BinaryProgram> compiled_first_round;
  std::uint64_t histogram_cycles{}, prefix_cycles{}, filter_cycles{},
      collect_cycles{};
  std::vector<U> active_counts;
  std::vector<U> histogram_rows;
  std::uint64_t boundary_cycles{}, compact_cycles{}, boundary_readback_bytes{};
  std::uint64_t deferred_mask_cycles{};
  U singleton_round{};
  std::vector<PackingRound> packing_rounds;
  std::vector<DeferredRound> deferred_rounds;
  std::uint64_t count_reduce_cycles{}, bucket_select_cycles{};
  U bucket_record_readback_bytes{}, diagnostic_readback_bytes{},
      verified_rounds{};
  std::vector<device_bucket::Choice> round_choices;
  std::array<U, 2> packed_rows{};

  RadixRun(Device &memory, U size, U digit_bits, bool combine_rounds = false)
      : device(memory), n(size), bits(digit_bits), fused(combine_rounds) {
    if ((bits != 4 && bits != 8) || !n || n > 16384 || n % 128)
      throw std::invalid_argument("radix selection supports 4 or 8 bits and a "
                                  "multiple of 128 scores up to 16384");
  }

  std::vector<std::vector<U>> read_rows(std::span<const ReadRows> requests) {
    if constexpr (requires { device.readback_batch(requests); }) {
      if (fused)
        return device.readback_batch(requests);
    }
    std::vector<std::vector<U>> result;
    for (const auto &r : requests)
      result.push_back(
          read_rows(r.group, r.row, r.rows, r.bytes, r.lanes_per_row));
    return result;
  }

  std::vector<U> read_rows(U group, U row, U rows, U bytes,
                           U lanes_per_row = lanes) {
    if constexpr (requires {
                    device.readback(group, row, rows, bytes, lanes_per_row);
                  }) {
      return device.readback(group, row, rows, bytes, lanes_per_row);
    } else {
      std::vector<U> result;
      result.reserve(rows * lanes_per_row);
      for (U r = 0; r < rows; ++r)
        for (U lane = 0; lane < lanes_per_row; ++lane)
          result.push_back(bytes == 1 ? device.byte(group, row + r, lane)
                                      : device.read(group, row + r, lane));
      return result;
    }
  }

  void histogram_pages(U shift, U prefix, U mask_group, U score_group, U rows) {
    if (!rows)
      rows = n / lanes;
    const U bins = 1u << bits;
    for (U bucket = 0; bucket < bins - 1; ++bucket) {
      auto page = cdf_boundary_page(bits, shift, prefix, bucket, mask_group,
                                    score_group, rows);
      // The score byte occupies its own bank in this CDF program.
      const auto score_queue =
          vxm512::queue(vxm512::planes(score_group)[shift / 8]);
      const auto read_queue =
          std::ranges::find_if(page.queues, [&](const auto &q) {
            return q.kind == QueueKind::Mem && q.index == score_queue;
          });
      if (read_queue == page.queues.end() || read_queue->commands.size() != 1)
        throw std::logic_error("expected one affine histogram score read");
      const auto schedule =
          decode_macro_schedule_command(read_queue->commands.front());
      const auto row_reads = schedule.inner_count * schedule.outer_count;
      if (row_reads != rows)
        throw std::logic_error("histogram MEM schedule row mismatch");
      if (bucket == 0)
        histogram_rows.push_back(static_cast<U>(row_reads));
      histogram_cycles += device.run(page, true);
    }
  }

  std::vector<U> histogram(U shift, U prefix, U eligible, U mask_group,
                           U score_group = dense_score, U rows = 0) {
    histogram_pages(shift, prefix, mask_group, score_group, rows);
    const U bins = 1u << bits;
    std::vector<U> counts(bins);
    U previous = eligible;
    for (U bucket = 0; bucket < bins - 1; ++bucket) {
      U above = 0;
      for (U lane = 0; lane < lanes; ++lane)
        above += device.read(count, bucket, lane);
      if (above > previous)
        throw std::runtime_error("nonmonotone histogram at bucket " +
                                 std::to_string(bucket));
      counts[bucket] = previous - above;
      previous = above;
    }
    counts.back() = previous;
    return counts;
  }

  device_bucket::Choice choose_bucket(std::span<const U> counts, U k,
                                      bool first, bool negative) const {
    const U bins = 1u << bits;
    for (U i = 0; i < bins; ++i) {
      const U value = first ? (i < bins / 2 ? bins / 2 - i - 1 : i)
                            : (negative ? i : bins - 1 - i);
      if (k <= counts[value])
        return {value, k, counts[value]};
      k -= counts[value];
    }
    throw std::logic_error("rank outside histogram");
  }

  void verify_bucket(std::span<const float> scores, U shift, U prefix, U k,
                     bool first, bool negative, device_bucket::Choice choice) {
    std::array<U, 16> bins{};
    U live = 0;
    for (float score : scores) {
      const U bits = std::bit_cast<U>(score);
      if (!first && (bits >> (shift + 4)) != prefix)
        continue;
      ++bins[(bits >> shift) & 15u];
      ++live;
    }
    U cdf = live;
    for (U i = 0; i < 15; ++i) {
      cdf -= bins[i];
      const auto observed = device.read(device_bucket::total_group,
                                        device_bucket::scratch + i / 8, i % 8);
      diagnostic_readback_bytes += sizeof(U);
      if (observed != cdf)
        throw std::runtime_error("reduced CDF mismatch at shift " +
                                 std::to_string(shift) + " threshold " +
                                 std::to_string(i) + " (actual " +
                                 std::to_string(observed) + ", expected " +
                                 std::to_string(cdf) + ")");
    }
    const auto expected_choice = choose_bucket(bins, k, first, negative);
    if (choice != expected_choice) {
      const auto format_choice = [](device_bucket::Choice c) {
        return std::to_string(c.digit) + "/" + std::to_string(c.rank) + "/" +
               std::to_string(c.eligible);
      };
      throw std::runtime_error("device bucket mismatch at shift " +
                               std::to_string(shift) + " (actual " +
                               format_choice(choice) + ", expected " +
                               format_choice(expected_choice) + ")");
    }
    ++verified_rounds;
  }

  device_bucket::Choice choose_on_device(U shift, U prefix, U eligible, U k,
                                         U mask_group, U source, U scan_rows,
                                         std::span<const float> score_reference,
                                         bool adjacent) {
    using namespace device_bucket;
    const bool first = shift == 28;
    const bool negative = !first && (prefix >> (27 - shift));
    if (first && !compiled_first_round.empty()) {
      histogram_rows.push_back(scan_rows);
      for (const auto &page : compiled_first_round)
        device.run(page);
    } else {
      histogram_pages(shift, prefix, mask_group, source, scan_rows);
      count_reduce_cycles += reduce(device, count, 0, 8, scratch);
      count_reduce_cycles += reduce(device, count, 8, 7, scratch + 1);
      bucket_select_cycles +=
          adjacent ? select_adjacent(device, k, eligible, first, negative, fused)
                   : select(device, k, eligible, first, negative);
    }
    const auto words = read_rows(total_group, record, 1, 4, 3);
    const Choice choice{words[0], words[1], words[2]};
    bucket_record_readback_bytes += 3 * sizeof(U);
    if (!score_reference.empty())
      verify_bucket(score_reference, shift, prefix, k, first, negative, choice);
    if (choice.digit > 15 || !choice.rank || choice.rank > k ||
        choice.rank > choice.eligible || choice.eligible > eligible)
      throw std::runtime_error("invalid device bucket record at shift " +
                               std::to_string(shift));
    return choice;
  }

  std::uint64_t compare_range(U low, U high) {
    std::uint64_t cycles = 0;
    if (fused) {
      cycles += device_bucket::fill_constant(device, cut_low, 0,
                                             std::bit_cast<float>(low));
      cycles += device_bucket::fill_constant(device, cut_high, 0,
                                             std::bit_cast<float>(high));
    } else {
      device.fill(cut_low, 0, low);
      device.fill(cut_high, 0, high);
      return device.run(vxm512::compare_array(n, {cut_high, 0, true},
                                              {vxm512::dense_score, 0},
                                              vxm512::greater)) +
             device.run(vxm512::compare_array(n, {vxm512::dense_score, 0},
                                              {cut_low, 0, true},
                                              vxm512::less));
    }
    cycles += device.run(vxm512::compare_array(
        n, {cut_high, 0, true}, {vxm512::dense_score, 0}, vxm512::greater));
    cycles += device.run(vxm512::compare_array(
        n, {vxm512::dense_score, 0}, {cut_low, 0, true}, vxm512::less));
    return cycles;
  }

  U create_prefix_mask(U prefix, U remaining) {
    const U first_raw = prefix << remaining;
    const bool negative = first_raw >> 31;
    const U max_valid = negative ? 0xff800000u : 0x7f800000u;
    const U last_raw = std::min(max_valid, first_raw | ((1u << remaining) - 1));
    prefix_cycles += compare_range(negative ? last_raw : first_raw,
                                   negative ? first_raw : last_raw);
    prefix_cycles += device.run(prefix_page(n / lanes), true);
    if ((first_raw & 0x7fffffffu) != 0)
      return active;
    prefix_cycles += device.run(sign_page(n / lanes, negative), true);
    return sign_active;
  }

  std::uint64_t boundary_flags(U rows, BucketByteRange range, U source,
                               U mask) {
    std::uint64_t cycles = 0;
    if (range.low)
      cycles += device.run(cdf_page(rows, range.byte, range.low - 1,
                                    vxm512::planes(vxm512::greater), mask,
                                    source, false),
                           true);
    if (range.high < 255)
      cycles += device.run(cdf_page(rows, range.byte, range.high,
                                    vxm512::planes(vxm512::less), mask, source,
                                    false),
                           true);
    return cycles;
  }

  U defer_packing(U remaining, U prefix, U source, U rows, U mask,
                  U hit_count) {
    using Operand = VxmLaneOperand;
    const auto range = bucket_byte_range(remaining, prefix);
    auto cycles = boundary_flags(rows, range, source, mask);
    const U dest = mask == deferred_live0 ? deferred_live1 : deferred_live0;
    // Lower and upper predicates are +unit when true. Live masks are -unit.
    // Combine the two predicates, or combine the old mask and the upper
    // predicate when the lower endpoint spans all live lanes.
    if (range.low && range.high < 255) {
      cycles +=
          device_bucket::alu(device, vxm512::less, 0, vxm512::greater, 0, dest,
                             0, {{Subtract, Operand::StreamFloat32()}}, rows);
    } else if (range.low) {
      cycles += device_bucket::alu(device, vxm512::greater, 0, digit, 0, dest,
                                   0, {{Negate}}, rows);
    } else {
      cycles += device_bucket::alu(device, mask, 0, vxm512::less, 0, dest, 0,
                                   {{Add, Operand::StreamFloat32()}}, rows);
    }
    deferred_mask_cycles += cycles;
    deferred_rounds.push_back({remaining, hit_count, cycles});
    return dest;
  }

  std::vector<U> locate_boundary(U remaining, U prefix, U source,
                                 U source_slots, U hit_count, U mask) {
    const U rows = (source_slots + lanes - 1) / lanes;
    const auto range = bucket_byte_range(remaining, prefix);
    boundary_cycles += boundary_flags(rows, range, source, mask);
    std::vector<U> selected;
    selected.reserve(hit_count);
    std::vector<ReadRows> requests;
    const bool use_lower = range.low || mask != active;
    const bool use_upper = range.high < 255;
    if (use_lower)
      requests.push_back({range.low ? vxm512::greater : mask, 0, rows, 1});
    if (use_upper)
      requests.push_back({vxm512::less, 0, rows, 1});
    const auto flags = read_rows(requests);
    const auto test = [&](const std::vector<U> &flags, U position) {
      ++boundary_readback_bytes;
      return flags[position] != 0;
    };
    for (U position = 0; position < source_slots; ++position) {
      const bool lower = !use_lower || test(flags.front(), position);
      if (lower && (!use_upper || !test(flags.back(), position)))
        selected.push_back(position);
    }
    if (selected.size() != hit_count)
      throw std::runtime_error("boundary mask and histogram disagree");
    return selected;
  }

  U singleton_threshold(U remaining, U prefix, U source, U source_slots,
                        U mask) {
    if (source_slots > lanes) {
      const U position =
          locate_boundary(remaining, prefix, source, source_slots, 1, mask)
              .front();
      const U score =
          read_rows(source, position / lanes, 1, 4)[position % lanes];
      if ((score >> remaining) != prefix)
        throw std::runtime_error("singleton position does not match prefix");
      return score;
    }
    const auto scores = read_rows(source, 0, 1, 4);
    std::optional<U> score;
    for (U lane = 0; lane < source_slots; ++lane)
      if ((scores[lane] >> remaining) == prefix) {
        if (score)
          throw std::runtime_error(
              "more than one score matches singleton prefix");
        score = scores[lane];
      }
    if (!score)
      throw std::runtime_error("no score matches singleton prefix");
    return *score;
  }

  // Source slots include holes when packed storage is still deferred.
  void compact(U remaining, U prefix, U source, U source_slots, U hit_count,
               U destination, U mask) {
    const auto selected = locate_boundary(remaining, prefix, source,
                                          source_slots, hit_count, mask);
    ScorePackingCycles cycles;
    compact_cycles +=
        copy_packed_scores(device, selected, source, destination, &cycles);
    packing_rounds.push_back({remaining, source_slots, hit_count, cycles});
    const U output_rows = (hit_count + lanes - 1) / lanes;
    auto &reserved = packed_rows[destination - packed_scores];
    reserved = std::max(reserved, output_rows);
    // The arena stays enabled except for the unused tail lanes. Because
    // the live count only shrinks, all earlier rows are still enabled.
    const U live_tail = ((hit_count - 1) % lanes) + 1;
    if (fused && live_tail != lanes) {
      using namespace device_bucket;
      compact_cycles += alu(device, digit_id, scratch + 8, direction,
                            scratch + 24, active, output_rows - 1,
                            {{Add, Operand::Imm(-float(live_tail) * unit)},
                             {Max, Operand::Imm(-unit)},
                             {Negate},
                             {Max},
                             {Negate}});
    } else {
      for (U lane = live_tail; lane < lanes; ++lane)
        device.write(active, output_rows - 1, lane, 0);
    }
  }

  U threshold(U k, bool use_compaction = false, bool on_chip = false,
              std::span<const float> score_reference = {},
              bool adjacent = false,
              std::optional<U> initial_pack_limit = std::nullopt) {
    if (!k || k > n)
      throw std::invalid_argument("radix rank outside input");
    if ((initial_pack_limit && (!use_compaction || bits != 4)) ||
        (adjacent && !on_chip) || (fused && !adjacent) ||
        (!compiled_first_round.empty() && (!fused || k != 512)) ||
        (on_chip && (bits != 4 || !use_compaction)) ||
        (!score_reference.empty() && (!on_chip || score_reference.size() != n)))
      throw std::invalid_argument(
          "device bucket selection requires compact 4-bit radix");
    active_counts.clear();
    histogram_rows.clear();
    round_choices.clear();
    packing_rounds.clear();
    deferred_rounds.clear();
    deferred_mask_cycles = 0;
    singleton_round = 0;
    count_reduce_cycles = bucket_select_cycles = 0;
    bucket_record_readback_bytes = diagnostic_readback_bytes = verified_rounds =
        0;
    if (adjacent)
      device_bucket::prepare_adjacent(device, fused);
    // Earlier calls may have left a prefix mask in the primary arena.
    if (fused) {
      if (compiled_first_round.empty())
        device_bucket::fill_constant(device, active, 0, -unit, n / lanes);
    } else {
      for (U row = 0; row < n / lanes; ++row)
        device.fill(active, row, 0x80000001u);
    }
    U prefix = 0, eligible = n, mask_group = active, source = dense_score;
    U source_slots = n;
    for (U remaining = 32; remaining > 0;) {
      remaining -= bits;
      active_counts.push_back(eligible);
      const U source_count = eligible;
      const U scan_rows = (source_slots + lanes - 1) / lanes;
      const bool first = remaining == 32 - bits;
      const bool negative = !first && (prefix >> (31 - remaining - bits));
      const auto choice =
          on_chip
              ? choose_on_device(remaining, prefix, eligible, k, mask_group,
                                 source, scan_rows, score_reference, adjacent)
              : choose_bucket(histogram(remaining, prefix, eligible, mask_group,
                                        source, scan_rows),
                              k, first, negative);
      round_choices.push_back(choice);
      prefix = (prefix << bits) | choice.digit;
      k = choice.rank;
      eligible = choice.eligible;
      if (!remaining)
        break;
      if (fused && eligible == 1) {
        singleton_round = static_cast<U>(round_choices.size());
        return singleton_threshold(remaining, prefix, source, source_slots,
                                   mask_group);
      }
      if (!use_compaction) {
        mask_group = create_prefix_mask(prefix, remaining);
      } else if (eligible != source_count) {
        // A zero limit retains the mask throughout: a selected bucket is
        // always nonempty. No limit preserves immediate packing.
        if (source == dense_score && initial_pack_limit &&
            eligible > *initial_pack_limit) {
          mask_group = defer_packing(remaining, prefix, source, scan_rows,
                                     mask_group, eligible);
          continue;
        }
        const U destination =
            source == packed_scores ? packed_scores + 1 : packed_scores;
        compact(remaining, prefix, source, source_slots, eligible, destination,
                mask_group);
        source = destination;
        source_slots = eligible;
        mask_group = active;
      }
    }
    return prefix;
  }

  std::vector<U> collect(U cutoff, U k) {
    if (!k || k > n || k > 512)
      throw std::invalid_argument("radix output requires 1..512 indices");
    filter_cycles = compare_range(cutoff, cutoff);
    // The runtime reads predicates for the dynamic output schedule. It
    // chooses the tie quota, then SXM copies the matching IDs from SRAM.
    const std::array predicates{ReadRows{vxm512::greater, 0, n / lanes, 1},
                                ReadRows{vxm512::less, 0, n / lanes, 1}};
    const auto flags = read_rows(predicates);
    const auto &higher = flags[0];
    const auto &lower = flags[1];
    const auto above =
        std::ranges::count_if(higher, [](U flag) { return flag != 0; });
    if (above >= k)
      throw std::runtime_error("threshold too low");
    U ties = k - above;
    std::vector<U> selected;
    for (U i = 0; i < n; ++i) {
      if (higher[i])
        selected.push_back(i);
      else if (!lower[i] && ties) {
        selected.push_back(i);
        --ties;
      }
    }
    if (ties || selected.size() != k)
      throw std::runtime_error("wrong cutoff cardinality");
    for (U first = 0; first < k; first += 64)
      collect_cycles += device.run(collect_page(
          std::span<const U>(selected).subspan(first, std::min(64u, k - first)),
          first));
    return read_rows(output, 0, k, 4, 1);
  }
};

} // namespace ftlpu::software::runtime::radix_select
