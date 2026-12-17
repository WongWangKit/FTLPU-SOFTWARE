#pragma once
#include "ftlpu/software/runtime/csa2_program.hpp"
namespace ftlpu::compiler::native::csa2 {
using software::runtime::BinaryProgram;
using software::runtime::csa2::U;
using software::runtime::csa2::IndexerProgram;
using software::runtime::csa2::IndexerShape;
using software::runtime::csa2::Top512Program;

// Join a serial span in device time. Each queue and each native VXM
// command is rebased together before the physical iMEM check.
BinaryProgram compose_radix_fragments(std::span<const BinaryProgram> fragments);
BinaryProgram mxm_dot_page(U groups, U heads, U blocks, U buffers = 2);
BinaryProgram score_page(U groups, U heads, U dim, U first_group, bool weighted);

IndexerProgram lower_indexer(IndexerShape shape, U groups_per_page, U buffers = 2);
inline IndexerProgram lower_indexer(IndexerShape shape) { return lower_indexer(shape, indexer_page_groups(shape)); }
Top512Program lower_top512(U candidates, U pack_limit);
} // namespace ftlpu::compiler::native::csa2
