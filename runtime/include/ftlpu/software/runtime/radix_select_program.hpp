#pragma once

#include "ftlpu/software/runtime/vxm_top512_program.hpp"

#include <limits>

namespace ftlpu::software::runtime::radix_select {

// Shared CSA2 scratch layout. Only the compiler emits device programs.
using U = std::uint32_t;
using Planes = vxm512::Planes;
constexpr U digit = 0, active = 1, count = 2, cut_low = 3, cut_high = 4;
constexpr U output = 5, sign_active = 6;
// Compaction can reuse the sign mask and the released Indexer dot workspace.
constexpr U deferred_live0 = sign_active, deferred_live1 = 7;
constexpr U replicated_scores = 23, packed_scores = 24;
constexpr U pack_batch = 64;
constexpr U lanes = hw::kPhysicalVectorBytes;
constexpr U dense_score = vxm512::dense_score;
constexpr float unit = std::numeric_limits<float>::denorm_min();
} // namespace ftlpu::software::runtime::radix_select
