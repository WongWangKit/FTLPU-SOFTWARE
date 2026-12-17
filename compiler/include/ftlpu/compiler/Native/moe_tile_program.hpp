#pragma once
#include "ftlpu/software/runtime/moe_tile_program.hpp"
#include "ftlpu/software/runtime/operator_map.hpp"

namespace ftlpu::compiler::native {
using software::runtime::BinaryProgram;
using software::runtime::OperatorContext;
using software::runtime::OperatorMap;
using software::runtime::kMoeTileRows;
using software::runtime::kMoeTileWidth;

struct MoeTileConfig {
  unsigned tokens{}, experts{}, k{};
  bool vxm_topk{true};
  bool normalize_selected_logits{};
  bool shared_sigmoid_gate{};
  bool gate_direct{};
  bool gate_weight_reuse{};
  bool retime_gate_reuse{};
  unsigned expert_width{kMoeTileWidth};
  unsigned task_rows{kMoeTileRows};
  unsigned hidden_width{kMoeTileWidth};
  unsigned router_buffer_limit{2};
};

// Symbolic limits selected before the fixed RCU ports acquire addresses.
// The descriptor encoder may need a narrower page for a particular
// (tokens, winners) combination; it must never exceed this bound.
struct MoeTilePlan {
  unsigned task_rows{};
  unsigned group_tokens{};
  unsigned max_page_columns{};
  bool grouped{};
  unsigned router_weight_buffers{1};
};

MoeTilePlan plan_moe_tile(const MoeTileConfig &config);
void verify_moe_tile(const MoeTileConfig &config, const MoeTilePlan &selected);

struct MoeTileProgram {
  BinaryProgram program;
  std::vector<ExpertWeightSegment> segments;
};

// RCU dispatch supplies valid_rows, input/output bases and weight bank.
// Each F panel contains H/32 consecutive K panels for Gate/Up and
// H/32 independent output panels for Down.
std::vector<ExpertWeightSegment> native_expert_segments(unsigned experts, unsigned width,
                                                         unsigned hidden = kMoeTileWidth);
void append_native_expert(BinaryProgram &program, ExpertMacroTemplateDescriptor &descriptor,
                          unsigned width, unsigned task_rows);

MoeTileProgram build_moe_tile_program(const MoeTileConfig &config, OperatorMap *map = nullptr,
                                      const MoeTilePlan *selected = nullptr);

} // namespace ftlpu::compiler::native
