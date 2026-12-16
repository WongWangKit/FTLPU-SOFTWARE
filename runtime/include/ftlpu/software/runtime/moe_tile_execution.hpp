#pragma once

#include "ftlpu/software/runtime/cmodel_runtime.hpp"

#include "ftlpu/software/runtime/operator_map.hpp"
#include <filesystem>
#include <string>
#include <utility>
#include <functional>
#include <span>

namespace ftlpu::software::runtime {

// Optional diagnostic cursor. A simulator tick observer can record each
// task's intermediate values before the following task reuses SRAM.
struct MoePageCursor {
  unsigned row_base{}, captured{}, intermediate{}, first{}, columns{}, task_rows{};
};

struct MoeTileReport {
  struct Assignment { unsigned token, slot, bits; };
  struct Task { unsigned expert, offset, rows; std::uint64_t begin, end; };
  std::vector<std::vector<Assignment>> assignments;
  std::vector<Task> tasks;
  std::vector<unsigned> group_tokens, group_pages;
  std::vector<std::uint32_t> ids, scores;
  std::vector<std::uint8_t> output;
  std::uint64_t bytes{}, hits{}, wait{}, gathered{}, start{}, contributions{}, gate_hits{};

  unsigned tokens{}, k{};
  std::uint64_t expert_bytes{}, logical_cycles{}, physical_cycles{};
};

// Optional diagnostics. Reports are cumulative through the finished group.
// The tick callback may sample SRAM but must never advance device time.
struct MoeInstanceLog {
  struct Task {
    std::size_t group, page, task, expert, local, rows, buffer, assignment;
    std::string tokens;
    std::size_t input_base, output_base, weight_base;
  };
  std::vector<Task> tasks;
  std::vector<std::pair<std::size_t, OperatorMap>> templates;
};

struct MoeTileObserver {
  std::function<void(const TspSliceSystem &, MoePageCursor &)> sample;
  std::function<void(const MoeTileReport &)> group_complete;
  MoeInstanceLog *instances{};
};

// The BF16 file layout is [X, router, routed GU, routed D, shared GU,
// shared D, shared gate]. A session supplies the live X instead of file X.
MoeTileReport execute_moe_tile(CModelRuntime &runtime, C2cDmaSystem &system,
    const BinaryProgram &program, const std::filesystem::path &operands,
    std::span<const std::uint8_t> hidden = {}, const MoeTileObserver *observer = nullptr,
    std::int64_t trace_origin = 0, bool append_trace = false,
    std::uint64_t scratch_base = 0);

} // namespace ftlpu::software::runtime
