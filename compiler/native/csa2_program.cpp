#include "ftlpu/compiler/Native/native_projection.hpp"
#include "ftlpu/compiler/Native/radix_select_program.hpp"
#include "ftlpu/software/runtime/stream_timing.hpp"
#include "ftlpu/compiler/Native/csa2_program.hpp"

#include "ftlpu/software/runtime/imem_capacity.hpp"


namespace ftlpu::compiler::native::csa2 {
using namespace software::runtime::csa2;
using software::runtime::QueueCommand;
using software::runtime::NativeComputeImage;

using ftlpu::compiler::native::NativeProjection;
using ftlpu::compiler::native::build_embedded_projection;
rt::BinaryProgram mxm_dot_page(U groups, U heads, U blocks, U buffers) {
  require_indexer_geometry();
  if (!heads || heads > mxm_dim)
    throw std::invalid_argument("invalid native CSA2 head count");
  const auto output = layout::planes(dot_group).front();
  NativeProjection spec{heads, std::int64_t(blocks) * mxm_dim, std::int64_t(groups) * mxm_dim};
  if (!buffers || buffers > 2) throw std::invalid_argument("invalid Indexer MXM weight buffers");
  spec.ping_pong = buffers == 2;
  spec.activation = {mxm_query_slice, mxm_bank, mxm_input_row};
  spec.weight = {0, mxm_bank, mxm_input_row};
  spec.result = {output.slice, output.bank, output.base_row};
  return build_embedded_projection(spec);
}

rt::BinaryProgram score_page(U groups, U heads, U dim, U first_group,
                             bool weighted) {
  require_indexer_geometry();
  using namespace ftlpu::compiler::native;
  using Operand = VectorOperand;
  using enum rtl::VxmOperation;
  BinaryProgram page;
  if (weighted) {
    // One resident reduction per candidate vector across all heads.
    const std::array<VectorStage, 4> chain{{
        {Bypass, Operand::StreamFloat32()}, {Max, Operand::Imm(0)},
        {Multiply, Operand::Aux()}, {Add, Operand::Acc()}}};
    emit_fp32_vector(page, chain, {layout::planes(dot_group), 1, heads},
                     {layout::planes(weight_group)}, layout::planes(layout::dense_score, first_group),
                     heads, groups, true);
  } else {
    // A key is shared by the heads of its group. Queries rewind per group.
    const std::array<VectorStage, 4> chain{{
        {Multiply, Operand::StreamFloat32()}, {Bypass}, {Bypass}, {Add, Operand::Acc()}}};
    emit_fp32_vector(page, chain, {layout::planes(key_group), 1, 0, heads, dim},
                     {layout::planes(query_group), 1, dim, heads, 0}, layout::planes(dot_group),
                     dim, groups * heads, true);
  }
  return page;
}

namespace {
// All MEM/SXM commands are relative to the beginning of their fragment.
// Fused pages have one device origin. Invalidate any packed page before
// appending commands and keep the caller's cached fragments immutable.
void append_fragment(BinaryProgram &dst, BinaryProgram &src) {
  for (auto &q : src.queues) {
    if (q.kind != rt::QueueKind::Mem && q.kind != rt::QueueKind::SxmPermute &&
        q.kind != rt::QueueKind::SxmTranspose)
      throw std::invalid_argument("unexpected ICU queue in native radix fragment");
    auto it = std::ranges::find_if(dst.queues, [&](const auto &other) {
      return other.kind == q.kind && other.index == q.index;
    });
    if (it == dst.queues.end())
      it = dst.queues.insert(it, {q.kind, q.index});
    it->requires_raw_macro |= q.requires_raw_macro;
    for (auto &command : q.commands) {
      if (!rt::is_macro_schedule_command(command) ||
          rt::decode_macro_schedule_command(command).start_cycle >= src.max_cycle)
        throw std::invalid_argument("missing or out-of-range radix macro schedule");
      command.extension_words[1] += static_cast<U>(dst.max_cycle);
      it->commands.push_back(std::move(command));
    }
  }
  dst.max_cycle += src.max_cycle;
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

BinaryProgram compose_radix_fragments(std::span<const BinaryProgram> fragments) {
  BinaryProgram result;
  VxmProgram combined;
  for (const auto &source : fragments) {
    auto part = source;
    if (part.max_cycle > UINT32_MAX - result.max_cycle)
      throw std::invalid_argument("radix command offset overflow");
    for (const auto &image : part.native_compute_images) {
      if (image.kind != NativeComputeImage::Kind::Vxm || image.unit != 0)
        throw std::invalid_argument("radix fragments require native VXM unit 0");
      auto [program, rows] = decode_vxm_program_image(image.words);
      if (rows != 1)
        throw std::invalid_argument("dynamic expert VXM on a static radix page");
      for (auto &run : program.runs) {
        if (run.start > UINT32_MAX - result.max_cycle)
          throw std::invalid_argument("radix VXM start overflow");
        run.start += static_cast<U>(result.max_cycle);
        combined.runs.push_back(std::move(run));
      }
    }
    append_fragment(result, part);
  }
  if (!combined.runs.empty())
    result.native_compute_images.push_back({NativeComputeImage::Kind::Vxm, 0,
                                             encode_vxm_program_image(combined)});
  return result;
}

IndexerProgram lower_indexer(IndexerShape shape, U max_groups, U buffers) {
  require_indexer_geometry();
  if (!max_groups || max_groups > indexer_page_groups(shape))
    throw std::invalid_argument("CSA2 page groups conflict with the execution image ABI");
  const U total_groups = shape.candidates / lanes;
  IndexerProgram result{shape.heads, shape.dimension, {}};
  for (U first = 0; first < total_groups; first += max_groups) {
    const U groups = std::min(max_groups, total_groups - first);
    auto dot = mxm_dot_page(groups, shape.heads, shape.dimension / mxm_dim, buffers);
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
  namespace radix = ftlpu::compiler::native::radix_select;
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

} // namespace ftlpu::compiler::native::csa2
