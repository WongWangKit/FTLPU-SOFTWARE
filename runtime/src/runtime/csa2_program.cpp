#include "ftlpu/software/runtime/csa2_program.hpp"
#include <fstream>
#include <sstream>
namespace ftlpu::software::runtime::csa2 {
namespace {
constexpr std::string_view legacy_magic = "FTLPU-CSA2-1";
constexpr std::string_view magic = "FTLPU-CSA2-2";
}

// Upper bound of the fixed Indexer ABI, not the selected page size.
// Only version 1 used this value as an implicit first/last group table.
U indexer_page_groups(IndexerShape shape) {
  validate_candidates(shape.candidates);
  if (shape.heads < 4 || shape.heads > mxm_dim || !shape.dimension ||
      shape.dimension > 128 || shape.dimension % mxm_dim)
    throw std::invalid_argument("CSA2 Direct16 requires 4..32 heads and a dimension of 32, 64, 96 or 128");
  return std::min({groups_per_page, 400u / shape.heads,
                   U(hw::kSramDepthRows) / shape.dimension});
}

void write_csa2_plan(const ExecutionPlan& plan, const std::filesystem::path& path) {
  validate_candidates(plan.candidates);
  if (!plan.indexer && !plan.top512)
    throw std::invalid_argument("empty CSA2 execution plan");
  U step = 0;
  if (plan.indexer) {
    const auto &p = *plan.indexer;
    const auto capacity = indexer_page_groups({plan.candidates, p.heads, p.dimension});
    const auto count = plan.candidates / lanes;
    step = p.tiles.empty() ? 0 : p.tiles.front().groups;
    if (!step || step > capacity || p.tiles.size() != (count + step - 1) / step)
      throw std::invalid_argument("invalid CSA2 indexer page count or width");
    U first = 0;
    for (const auto &page : p.tiles) {
      if (page.first_group != first || page.groups != std::min(step, count - first))
        throw std::invalid_argument("invalid CSA2 page sequence");
      first += page.groups;
    }
  }
  if (plan.top512 && (plan.top512->first_round.empty() ||
      plan.top512->first_round.size() > 128 || plan.top512->pack_limit > 16384))
    throw std::invalid_argument("invalid CSA2 selection plan");
  std::ofstream output(path, std::ios::binary);
  if (!output)
    throw std::runtime_error("cannot write CSA2 plan: " + path.string());
  const auto* indexer = plan.indexer ? &*plan.indexer : nullptr;
  output << magic << ' ' << plan.candidates << ' '
         << (indexer ? indexer->heads : 0) << ' '
         << (indexer ? indexer->dimension : 0) << ' ' << step << ' '
         << (plan.top512 ? plan.top512->first_round.size() : 0) << ' '
         << (plan.top512 ? plan.top512->pack_limit : 0) << '\n';
  if (indexer)
    for (const auto& tile : indexer->tiles) {
      write_binary_program(tile.dot, output);
      write_binary_program(tile.scores, output);
    }
  if (plan.top512)
    for (const auto& page : plan.top512->first_round)
      write_binary_program(page, output);
  if (!output)
    throw std::runtime_error("failed writing CSA2 plan: " + path.string());
}

ExecutionPlan read_csa2_plan(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  std::string line, signature, trailing;
  std::getline(input, line);
  std::istringstream header(line);
  U candidates = 0, heads = 0, dimension = 0, top = 0, limit = 0, step = 0;
  if (!(header >> signature >> candidates >> heads >> dimension) ||
      (signature != magic && signature != legacy_magic) ||
      (signature == magic && !(header >> step)) ||
      !(header >> top >> limit) || (!heads && step) ||
      top > 128 || limit > 16384 || (!top && limit) ||
      static_cast<bool>(heads) != static_cast<bool>(dimension) ||
      (!heads && !top) || (header >> trailing))
    throw std::runtime_error("invalid CSA2 execution plan: " + path.string());
  validate_candidates(candidates);
  ExecutionPlan result{candidates};
  if (heads) {
    const auto capacity = indexer_page_groups({candidates, heads, dimension});
    if (signature == legacy_magic) step = capacity;
    else if (!step || step > capacity || step > candidates / lanes)
      throw std::runtime_error("invalid CSA2 page width in execution plan");
    auto& indexer = result.indexer.emplace(IndexerProgram{heads, dimension, {}});
    for (U first = 0; first < candidates / lanes; first += step) {
      const U groups = std::min(step, candidates / lanes - first);
      auto dot = read_binary_program(input);
      auto scores = read_binary_program(input);
      indexer.tiles.push_back({first, groups, std::move(dot), std::move(scores)});
    }
  }
  if (top) {
    auto& radix_plan = result.top512.emplace(Top512Program{limit, {}});
    for (U i = 0; i < top; ++i)
      radix_plan.first_round.push_back(read_binary_program(input));
  }
  if (input.peek() != std::istream::traits_type::eof())
    throw std::runtime_error("unexpected extra data in CSA2 plan");
  return result;
}

} // namespace ftlpu::software::runtime::csa2
