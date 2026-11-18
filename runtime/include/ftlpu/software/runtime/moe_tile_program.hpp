#pragma once

#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/routing/expert_weight_descriptor.hpp"

namespace ftlpu::software::runtime {

inline constexpr unsigned kMoeTileWidth = 32;
inline constexpr unsigned kMoeTileRows = 2;
inline constexpr unsigned kMoeTileSegments = 20;

struct MoeTileConfig {
  unsigned tokens{}, experts{}, k{};
  bool vxm_topk{true};
  bool normalize_selected_logits{};
  bool shared_sigmoid_gate{};
  bool gate_direct{};
  bool gate_weight_reuse{};
  bool retime_gate_reuse{};
};

struct MoeTileProgram {
  BinaryProgram program;
  std::vector<ExpertWeightSegment> segments;
};

MoeTileProgram build_moe_tile_program(const MoeTileConfig &config);

} // namespace ftlpu::software::runtime
