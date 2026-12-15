#pragma once

#include "ftlpu/software/runtime/csa2_geometry.hpp"
#include "ftlpu/software/runtime/radix_select_program.hpp"
#include "ftlpu/system/tsp_slice_system.hpp"

namespace ftlpu::software::runtime::csa2 {

namespace rt = ftlpu::software::runtime;
namespace radix = rt::radix_select;
namespace layout = rt::vxm512;
using radix::U;

// The score producer and selector share dense_score on every submission.
// Other groups serve as scratch before the selector acquires them.
constexpr U key_group = radix::packed_scores, query_group = key_group + 1;
constexpr U dot_group = 7, weight_group = 8;
constexpr U first_input = 64;
constexpr U groups_per_page = 32;
constexpr U mxm_unit =
    static_cast<U>(Hemisphere::West) * TspSliceSystem::kMxmCountPerHemisphere;
constexpr U mxm_bank = 1, mxm_input_row = 4096, mxm_query_slice = 50;
constexpr U mxm_dim = hw::kMxmRows;
constexpr U mxm_key_stream = 16;
inline void require_indexer_geometry() {
    if constexpr (lanes != hw::kMxmColumns || mxm_dim != 32 ||
                  mxm_input_row >= hw::kSramDepthRows || mxm_query_slice >= hw::kMemSliceColumns)
        throw std::invalid_argument("CSA2 indexer requires its LPU32 MXM and MEM layout");
}

BinaryProgram mxm_dot_page(U groups, U heads, U blocks);
BinaryProgram score_page(U groups, U heads, U dim, U first_group, bool weighted);

struct IndexerTile {
    U first_group, groups;
    BinaryProgram dot, scores;
};

struct IndexerProgram {
    U heads, dimension;
    std::vector<IndexerTile> tiles;
};

struct Top512Program {
    U pack_limit;
    std::vector<BinaryProgram> first_round;
};

// A standalone Indexer, standalone Top-512, or their direct SRAM connection.
struct ExecutionPlan {
    U candidates;
    std::optional<IndexerProgram> indexer;
    std::optional<Top512Program> top512;
};

IndexerProgram lower_indexer(IndexerShape shape, U groups_per_page);
inline IndexerProgram lower_indexer(IndexerShape shape) { return lower_indexer(shape, indexer_page_groups(shape)); }
Top512Program lower_top512(U candidates, U pack_limit);
void write_csa2_plan(const ExecutionPlan& plan, const std::filesystem::path& path);
ExecutionPlan read_csa2_plan(const std::filesystem::path& path);

} // namespace ftlpu::software::runtime::csa2
