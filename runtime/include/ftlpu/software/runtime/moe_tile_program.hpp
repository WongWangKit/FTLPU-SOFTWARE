#pragma once

#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/software/runtime/operator_map.hpp"
#include "ftlpu/routing/expert_weight_descriptor.hpp"

namespace ftlpu::software::runtime {

inline constexpr unsigned kMoeTileWidth = 32;
inline constexpr unsigned kMoeTileRows = 2;
#if __has_include("ftlpu/sxm/native_packet.hpp")
// Two contiguous byte planes each for Gate, Up and Down, plus four
// broadcast zero planes for the mirrored VXM inputs.
inline constexpr unsigned kMoeTileSegments = 10;
#else
inline constexpr unsigned kMoeTileSegments = 20;
#endif

// The Tensor IR physical ports and the device template use the same layout.
struct MoeTilePort {
  unsigned side, slice, bank, row;
};

struct MoeTilePorts {
  static constexpr MoeTilePort hidden{0, 44, 0, 0};
  static constexpr MoeTilePort routerHidden{1, 50, 0, 300};
  static constexpr MoeTilePort scores{1, 40, 0, 500};
  static constexpr MoeTilePort packed{0, 50, 0, 64};
  static constexpr MoeTilePort expert{1, 0, 0, 0};
  static constexpr MoeTilePort result{1, 8, 0, 0};
};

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
};

struct MoeTileProgram {
  BinaryProgram program;
  std::vector<ExpertWeightSegment> segments;
};

#if __has_include("ftlpu/sxm/native_packet.hpp")
// RCU dispatch supplies valid_rows, input/output bases and weight bank.
// Each F panel contains H/32 consecutive K panels for Gate/Up and
// H/32 independent output panels for Down.
std::vector<ExpertWeightSegment> native_expert_segments(unsigned experts, unsigned width,
                                                         unsigned hidden = kMoeTileWidth);
void append_native_expert(BinaryProgram &program, ExpertMacroTemplateDescriptor &descriptor,
                          unsigned width, unsigned task_rows);
#endif

MoeTileProgram build_moe_tile_program(const MoeTileConfig &config, OperatorMap *map = nullptr);

} // namespace ftlpu::software::runtime
