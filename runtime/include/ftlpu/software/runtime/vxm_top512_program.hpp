#pragma once
#include "ftlpu/software/runtime/vxm_topk_program.hpp"
#include "ftlpu/sxm/instruction.hpp"
#include <numeric>

namespace ftlpu::software::runtime::vxm512 {
using U = std::uint32_t;
inline SxmInstruction::PermuteMap identity_permutation() {
  SxmInstruction::PermuteMap map{};
  std::iota(map.begin(), map.end(), std::size_t{0});
  return map;
}
using Planes = std::array<RoutingPlane, 4>;
constexpr U width = 32, ranks = 16;
constexpr U index_group = 8, value_group = 9, dense_score = 10, dense_id = 11;
constexpr U less = 12, greater = 13, later = 14, tied = 15, sink = 16;
constexpr U zero_group = 17;
inline Planes planes(U group, U row = 0) {
  Planes p{};
  for (U b = 0; b < 4; ++b)
    p[b] = {1, (group % 13) * 4 + b, group / 13, row};
  return p;
}
inline void set_word(VxmTopKWorkspace &w, U column, Planes p,
                     bool broadcast = false) {
  for (U j = 0; j < 4; ++j) {
    w.input[4 * column + j] = p[j];
    w.broadcast_batches[4 * column + j] = broadcast;
  }
}
inline BinaryProgram rank_page(U n, U first_rank, bool masked,
                               U score_row = 0) {
  VxmTopKWorkspace w;
  for (U j = 0; j < 8; ++j)
    set_word(w, j, planes(j, score_row));
  w.mask_offset = masked ? n / 8 : 0;
  w.indices = planes(index_group, first_rank);
  w.values = planes(value_group);
  BinaryProgram p;
  append_vxm_topk(p, {width, n, ranks, 0xffff, masked}, w, 64, 1);
  return p;
}
struct Word {
  U group, row;
  bool broadcast = false;
};
inline BinaryProgram compare_page(U rows, Word a, Word b, U dest, U first_row) {
  VxmTopKWorkspace w;
  set_word(w, 0, planes(a.group, a.row), a.broadcast);
  set_word(w, 1, planes(b.group, b.row), b.broadcast);
  for (U j = 2; j < 8; ++j)
    set_word(w, j, planes(17 + j - 2), true);
  w.indices = planes(dest, first_row);
  w.values = planes(sink);
  BinaryProgram p;
  append_vxm_topk(p, {rows, 2, 1, 0xffff, false}, w, 64, 1);
  return p;
}
inline QueueCommand mem_cmd(MemInstruction i) {
  auto bits = isa::encode_mem_instruction(i);
  return {0,
          InstructionKind::Mem,
          std::uint16_t(bits >> 32 ? 2 : 1),
          {U(bits), U(bits >> 32)}};
}
inline void emit(BinaryProgram &p, QueueKind kind, U index, QueueCommand op,
                 IcuMacroSchedule s) {
  auto it = std::ranges::find_if(
      p.queues, [&](auto &q) { return q.kind == kind && q.index == index; });
  if (it == p.queues.end()) {
    p.queues.push_back({kind, static_cast<std::uint16_t>(index), {}});
    it = std::prev(p.queues.end());
    it->requires_raw_macro = true;
  }
  it->commands.push_back(encode_macro_schedule_command(op, s));
}
inline U distance(std::size_t a, std::size_t b) {
  return static_cast<U>(a > b ? a - b : b - a);
}
inline U queue(RoutingPlane p) {
  return InstructionControlUnit::mem_queue(Hemisphere::West, p.slice, p.bank);
}
// Broadcast transpose makes each of eight flags into a separate byte stream.
// Fan out source tile t to all four destination tiles. Four affine sweeps
// transform 32 contiguous candidate flags to the native eight-chain layout.
inline BinaryProgram pack_pair(U n, U base, RoutingPlane low, RoutingPlane high,
                               U dest_byte = 0) {
  auto layout = make_configured_stream_layout();
  const U rows = n / 32, interval = 12;
  auto east = StreamDirection::East, west = StreamDirection::West;
  SxmInstruction::StreamList inter, out;
  for (U i = 0; i < 16; ++i) {
    inter.push_back({StreamId::East(16 + i).packed()});
    out.push_back({StreamId::West(i).packed()});
  }
  BinaryProgram p;
  for (U tile = 0; tile < 4; ++tile) {
    const U first = 80 + tile * (rows * interval + 80);
    IcuMacroSchedule s;
    s.inner_count = rows;
    s.inner_interval = interval;
    auto tr = SxmInstruction::Transpose(
        {{StreamId::East(0).packed()}, {StreamId::East(1).packed()}}, inter);
    tr.input_row = SxmInstruction::kBroadcastInputRows;
    s.start_cycle = first;
    emit(p, QueueKind::SxmTranspose, 1, encode_sxm_command(tr), s);
    auto map = identity_permutation();
    for (U l = 0; l < 32; ++l)
      map[l] = tile * 8 + l % 8;
    s.start_cycle = first + 5;
    emit(p, QueueKind::SxmPermute, 1,
         encode_sxm_command(SxmInstruction::Permute(inter, out, map)), s);
    s.induction_target = IcuInductionTarget::MemAddress;
    for (U b = 0; b < 2; ++b) {
      auto src = b ? high : low;
      s.start_cycle = first -
                      distance(layout.mem_ports.output_column(src.slice, east),
                               layout.sxm_ports.input_column(east)) -
                      1;
      s.inner_stride = 1;
      emit(p, QueueKind::Mem, queue(src),
           mem_cmd(MemInstruction::Read(0, StreamId::East(b))), s);
    }
    for (U c = 0; c < 8; ++c)
      for (U b = 0; b < 2; ++b) {
        auto dst = planes(c)[dest_byte + b];
        s.start_cycle =
            first + 5 +
            distance(layout.sxm_ports.output_column(west),
                     layout.mem_ports.input_column(dst.slice, west)) +
            1;
        s.inner_stride = 4;
        emit(p, QueueKind::Mem, queue(dst),
             mem_cmd(MemInstruction::WriteTap(base + tile,
                                              StreamId::West(2 * c + b))),
             s);
      }
  }
  p.max_cycle = 4 * (rows * interval + 80) + 80;
  return p;
}

// Chain independent native instructions on queue 0. It stalls automatically
// while TOPK is active. MEM/SXM macros retain absolute issue times per page.
inline void concatenate(BinaryProgram &dst, BinaryProgram src) {
  U offset = static_cast<U>(dst.max_cycle);
  for (auto &q : src.queues) {
    auto it = std::ranges::find_if(dst.queues, [&](auto &other) {
      return q.kind == other.kind && q.index == other.index;
    });
    if (it == dst.queues.end()) {
      dst.queues.push_back({q.kind, q.index, {}});
      it = std::prev(dst.queues.end());
      it->requires_raw_macro = q.requires_raw_macro;
    }
    for (auto &op : q.commands) {
      if (is_macro_schedule_command(op))
        op.extension_words[1] += offset;
      else if (q.kind == QueueKind::Vxm && offset && !is_vxm_topk_command(op))
        continue;
      it->commands.push_back(std::move(op));
    }
  }
  dst.max_cycle += src.max_cycle + 8;
}
inline BinaryProgram compare_array(U n, Word a, Word b, U dest) {
  BinaryProgram p;
  for (U i = 0; i < n; i += 128) {
    auto x = a, y = b;
    if (!x.broadcast)
      x.row += i / 32;
    if (!y.broadcast)
      y.row += i / 32;
    concatenate(p, compare_page(128, x, y, dest, i / 32));
  }
  return p;
}
// A native two-column TOP1 returns a U32 boolean: bit 0 is set exactly
// when column 1 is strictly larger. FP32 comparisons include signed zeros and
// infinities. The small index/boolean words are monotone FP32 subnormals.
template <class ExecuteCompare, class ExecutePack>
void update_mask(U n, U last_rank, ExecuteCompare compare, ExecutePack pack) {
  const Word score{dense_score, 0}, cutoff{value_group, 15, true};
  compare(compare_array(n, score, cutoff, less));
  compare(compare_array(n, cutoff, score, greater));
  compare(
      compare_array(n, {index_group, last_rank, true}, {dense_id, 0}, later));
  // later > greater is later && !greater. OR with less by packing the
  // predicates as distinct bytes of the native nonzero eligibility word.
  compare(compare_array(n, {greater, 0}, {later, 0}, tied));
  pack(pack_pair(n, n / 8, planes(less)[0], planes(tied)[0]));
}

inline U key_constant_row(U n) { return std::max(128u, n / 4); }

inline Planes position_word(U sorted_block, U lane) {
  auto word = planes(lane, sorted_block);
  const auto zeros = planes(zero_group);
  word[2] = zeros[2];
  word[3] = zeros[3];
  return word;
}

// Distinct physical 32-byte SRAM rows reserved by the supplied layout.
// Ranking and final ordering alias the first 32 score/mask banks.
inline std::uint64_t data_sram_bytes(U n, U rounds) {
  const std::uint64_t striped_rows = 32ull * std::max(n / 4, 4 * rounds);
  const std::uint64_t dense_rows =
      6ull * 4 * (n / 32); // two inputs + four gates
  const std::uint64_t result_rows =
      4ull * (16 * rounds + 16); // IDs and cutoff scores
  constexpr U sort_constants = 32, discard_values = 16,
              unused_input_planes = 24;
  return (striped_rows + dense_rows + result_rows + sort_constants +
          discard_values + unused_input_planes) *
         hw::kPhysicalVectorBytes;
}
// Convert 16-bit significant global IDs from successive rank rows to eight
// column banks. Higher input bytes for the sorting key come from constants.
inline BinaryProgram stripe_indices(U count) {
  auto layout = make_configured_stream_layout();
  auto east = StreamDirection::East, west = StreamDirection::West;
  SxmInstruction::StreamList inter, out;
  for (U i = 0; i < 16; ++i) {
    inter.push_back({StreamId::East(16 + i).packed()});
    out.push_back({StreamId::West(i).packed()});
  }
  BinaryProgram p;
  auto tr = SxmInstruction::Transpose(
      {{StreamId::East(0).packed()}, {StreamId::East(1).packed()}}, inter);
  tr.input_row = SxmInstruction::kBroadcastInputRows;
  auto perm = SxmInstruction::Permute(inter, out, identity_permutation());
  for (U j = 0; j < 8; ++j) {
    const U first = 80 + j * (count / 8 * 12 + 80);
    IcuMacroSchedule s;
    s.inner_count = count / 8;
    s.inner_interval = 12;
    s.start_cycle = first;
    emit(p, QueueKind::SxmTranspose, 1, encode_sxm_command(tr), s);
    s.start_cycle = first + 5;
    emit(p, QueueKind::SxmPermute, 1, encode_sxm_command(perm), s);
    s.induction_target = IcuInductionTarget::MemAddress;
    for (U b = 0; b < 2; ++b) {
      auto src = planes(index_group)[b], dst = planes(j)[b];
      s.start_cycle = first -
                      distance(layout.mem_ports.output_column(src.slice, east),
                               layout.sxm_ports.input_column(east)) -
                      1;
      s.inner_stride = 8;
      emit(p, QueueKind::Mem, queue(src),
           mem_cmd(MemInstruction::Read(j, StreamId::East(b))), s);
      s.start_cycle = first + 5 +
                      distance(layout.sxm_ports.output_column(west),
                               layout.mem_ports.input_column(dst.slice, west)) +
                      1;
      s.inner_stride = 1;
      emit(p, QueueKind::Mem, queue(dst),
           mem_cmd(MemInstruction::WriteTap(0, StreamId::West(b))), s);
    }
  }
  p.max_cycle = 8 * (count / 8 * 12 + 80) + 80;
  return p;
}
inline BinaryProgram sort_pair(U left, U right, U dst, U constant_row) {
  VxmTopKWorkspace w;
  for (U j = 0; j < 8; ++j) {
    auto word = planes(j, left);
    word[2].base_row = word[3].base_row = constant_row;
    set_word(w, j, word);
  }
  w.indices = planes(index_group);
  w.values = planes(value_group);
  BinaryProgram p;
  constexpr U start = 64, interval = 1;
  append_vxm_topk(p, {32, 16, 16, 0xffff, false}, w, start, interval);
  const auto layout = make_configured_stream_layout();
  const auto output_direction = layout.vxm_output.direction;
  std::erase_if(p.queues, [&](auto &q) {
    return q.kind == QueueKind::Mem &&
           q.index >= queue(planes(index_group)[0]) &&
           q.index <= queue(planes(value_group)[3]);
  });
  for (U j = 0; j < 8; ++j)
    for (U b = 0; b < 4; ++b) {
      auto dst_plane = planes(j)[b];
      auto it = std::ranges::find_if(p.queues, [&](auto &q) {
        return q.kind == QueueKind::Mem && q.index == queue(dst_plane);
      });
      if (it == p.queues.end())
        throw std::logic_error("missing input queue");
      for (auto &op : it->commands)
        op.extension_words[7] = b < 2 ? static_cast<U>(static_cast<int>(right) -
                                                       static_cast<int>(left))
                                      : 0;
      if (b < 2) {
        const U first = start + 16 * 2 * interval +
                        15 * VxmRouteTopK::merge_input_gap - interval +
                        hw::kTileRows - 1 + VxmRouteTopK::scan_to_result_cycles;
        IcuMacroSchedule s;
        s.start_cycle = first + j +
                        distance(layout.vxm_output.column,
                                 layout.mem_ports.input_column(
                                     dst_plane.slice, output_direction)) +
                        1;
        s.inner_count = 2;
        s.inner_interval = 8;
        s.inner_stride = 1;
        s.induction_target = IcuInductionTarget::MemAddress;
        const auto stream = output_direction == StreamDirection::East
                                ? StreamId::East(4 + b)
                                : StreamId::West(4 + b);
        emit(p, QueueKind::Mem, queue(dst_plane),
             mem_cmd(MemInstruction::WriteTap(dst, stream)), s);
        p.max_cycle = std::max<std::size_t>(p.max_cycle, s.start_cycle + 16);
      }
    }
  return p;
}
template <class Execute>
std::vector<U> order_by_position(U count, U constant_row, Execute execute) {
  execute(stripe_indices(count));
  const U blocks = count / 8;
  std::vector<U> current(blocks);
  std::iota(current.begin(), current.end(), 0u);
  U dst = blocks;
  auto step = [&](U width, U stride) {
    std::vector<U> next(blocks);
    BinaryProgram p;
    U slot = dst;
    for (U pair = 0; pair < blocks; pair += width)
      for (U base = 0; base < width; base += 2 * stride)
        for (U i = base; i < base + stride; ++i) {
          concatenate(p,
                      sort_pair(current[pair + i], current[pair + i + stride],
                                slot, constant_row));
          next[pair + i] = slot++;
          next[pair + i + stride] = slot++;
        }
    execute(p);
    current = std::move(next);
    dst = dst ? 0 : blocks;
  };
  step(2, 1);
  for (U half = 2; half < blocks; half *= 2) {
    for (U base = 0; base < blocks; base += 2 * half)
      std::reverse(current.begin() + base + half,
                   current.begin() + base + 2 * half);
    for (U stride = half; stride; stride /= 2)
      step(2 * half, stride);
  }
  return current;
}

enum class Phase { InputPack, Ranking, MaskCompare, MaskPack, PositionOrder };

// Each page drains before the next load. The only dynamic state is data SRAM.
// Return the ordered U32 result views as eight-lane blocks.
template <class Execute>
std::vector<U> program(U n, U rounds, Execute &&execute) {
  if (n < 128 || n > 16384 || n % 128 || !std::has_single_bit(rounds) ||
      rounds > 32 || rounds * ranks > n)
    throw std::invalid_argument("unsupported VXM Top-512 shape");
  const auto score = planes(dense_score);
  execute(pack_pair(n, 0, score[0], score[1]), Phase::InputPack, 0);
  execute(pack_pair(n, 0, score[2], score[3], 2), Phase::InputPack, 0);
  for (U round = 0; round < rounds; ++round) {
    execute(rank_page(n, round * ranks, round != 0), Phase::Ranking, round);
    if (round + 1 < rounds)
      update_mask(
          n, (round + 1) * ranks - 1,
          [&](const auto &page) { execute(page, Phase::MaskCompare, round); },
          [&](const auto &page) { execute(page, Phase::MaskPack, round); });
  }
  return order_by_position(rounds * ranks, key_constant_row(n),
                           [&](const auto &page) {
                             execute(page, Phase::PositionOrder, rounds - 1);
                           });
}
} // namespace ftlpu::software::runtime::vxm512
