#include "ftlpu/software/runtime/moe_tile_execution.hpp"
#include "ftlpu/software/runtime/moe_tile_program.hpp"
#include "ftlpu/system/c2c_dma_system.hpp"

#if __has_include("ftlpu/sxm/native_packet.hpp")
#include "ftlpu/software/runtime/moe_native_weights.hpp"
#endif
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <stdexcept>

namespace {
using namespace ftlpu;
namespace rt = ftlpu::software::runtime;
constexpr unsigned width = rt::kMoeTileWidth;

std::vector<std::uint8_t> read_bytes(std::istream &stream, std::size_t size) {
  std::vector<std::uint8_t> bytes(size);
  if (!stream.read(reinterpret_cast<char *>(bytes.data()), size))
    throw std::runtime_error("truncated MoE operand payload");
  return bytes;
}

std::vector<std::uint16_t> read_words(std::istream &stream, std::size_t size) {
  const auto bytes = read_bytes(stream, size * 2);
  std::vector<std::uint16_t> words(size);
  for (std::size_t i = 0; i < size; ++i)
    words[i] = std::uint16_t(bytes[2 * i]) | (std::uint16_t(bytes[2 * i + 1]) << 8);
  return words;
}

const RoutingDescriptor &find(const rt::BinaryProgram &program, RoutingOpcode op) {
  const auto it = std::ranges::find_if(program.routing_descriptors,
                                       [&](const auto &d) { return d.opcode == op; });
  if (it == program.routing_descriptors.end())
    throw std::invalid_argument("compiled MoE descriptor missing");
  return *it;
}

void stage_router(C2cDmaSystem &system, const std::vector<std::uint16_t> &router,
                  const std::vector<std::uint16_t> &shared_gate) {
#if __has_include("ftlpu/sxm/native_packet.hpp")
  const auto h = shared_gate.size();
  rt::stage_native_router(system, [&](unsigned output, unsigned input) -> std::uint16_t {
    const auto experts = router.size() / h;
    if (output < experts) return router[output * h + input];
    return output == experts ? shared_gate[input] : 0;
  }, static_cast<unsigned>(h));
#else
  auto &mem = system.chip().mem_array(Hemisphere::West);
  const auto experts = router.size() / width;
  for (unsigned output = 0; output < width; ++output)
    for (unsigned input = 0; input < width; ++input) {
      std::uint16_t bits = 0;
      if (output < experts)
        bits = router[output * width + input];
      if (output == experts)
        bits = shared_gate[input];
      for (unsigned p = 0; p < 2; ++p) {
        const auto slice = (output % 8) * 2 + p;
        mem.set_sram_byte(slice, slice >= 4 && slice < 8 ? 0 : 1,
                          128 + output / 8, input, std::uint8_t(bits >> (8 * p)));
      }
    }
#endif
}

struct ExpertWeights {
  std::vector<std::uint16_t> gate_up, down;
};

void stage_experts(C2cDmaSystem &system, const ExpertWeightTableDescriptor &table,
                   const std::vector<const ExpertWeights *> &weights,
                   unsigned first, unsigned columns, unsigned h) {
  const auto intermediate = weights.back()->down.size() / h;
  if (weights.size() != table.experts)
    throw std::invalid_argument("expert mapping does not match weight table");
  for (unsigned expert = 0; expert < table.experts; ++expert) {
    const auto base = table.words.at(2 * expert);
    const auto count = table.words.at(2 * expert + 1);
    if (count != rt::kMoeTileSegments)
      throw std::invalid_argument("invalid BF16 tile weight segments");
    const auto &gate_up = weights[expert]->gate_up;
    const auto &down = weights[expert]->down;
    for (unsigned index = 0; index < count; ++index) {
      const auto segment = expert_weight_segment(table, base + index);
#if __has_include("ftlpu/sxm/native_packet.hpp")
      const bool restore = first && (index == 4 || index == 5);
      if (index < 6 && segment.vector_count != columns * (h / width) + (restore ? width : 0))
        throw std::invalid_argument("inconsistent NMX2 expert panel count");
      rt::stage_native_expert_segment(system, segment, index,
          [&](unsigned projection, unsigned output, unsigned input) {
            if (projection < 2)
              return gate_up[(projection * intermediate + first + output) * h + input];
            if (input >= columns)
              return std::uint16_t(input - columns == output ? 0x3f80 : 0); // BF16 identity
            return down[output * intermediate + first + input];
          }, h);
#else
      if (segment.vector_count != (index < 16 ? 12u : 1u))
        throw std::invalid_argument("unexpected BF16 tile weight segment size");
      for (unsigned row = 0; row < segment.vector_count; ++row) {
        C2cVector vector{};
        if (index < 16)
          for (unsigned input = 0; input < width; ++input) {
            const auto projection = row / 4;
            const auto output = (row % 4) * 8 + index / 2;
            const auto bits = projection < 2 ? gate_up[(projection * intermediate + output) * width + input]
                                             : down[output * intermediate + input];
            vector.payload[input / hw::kLanesPerTile][input % hw::kLanesPerTile] =
                std::uint8_t(bits >> (8 * (index % 2)));
          }
        system.ddr4().initialize_vector(
            segment.ddr_address + row * hw::kPhysicalVectorBytes, vector);
      }
#endif
    }
  }
}

// The binary operand layout is [X, router, routed GU, routed D, shared
// GU, shared D, shared gate]. Keep file offsets in words until the seek.
struct ExpertOperands {
  std::ifstream file;
  std::size_t experts, h, matrix, base;
  std::vector<std::uint8_t> hidden;
  std::vector<std::uint16_t> router, shared_gate;
  ExpertWeights shared;
  std::map<unsigned, ExpertWeights> cache;
  std::uint64_t expert_bytes{};

  ExpertOperands(const std::filesystem::path &path, std::span<const std::uint8_t> input, const RouteSelectDescriptor &route, unsigned width, unsigned f)
      : file(path, std::ios::binary), experts(route.experts), h(width), matrix(h * f),
        base((route.tokens + experts) * h) {
    const auto shared_base = base + 3 * matrix * experts;
    file.seekg(0, std::ios::end);
    if (!file || std::uint64_t(file.tellg()) != 2 * (shared_base + 3 * matrix + h))
      throw std::invalid_argument("invalid MoE operand payload size");
    file.seekg(0);
    const auto bytes = route.tokens * h * 2;
    if (input.empty()) {
      hidden = read_bytes(file, bytes);
    } else {
      if (input.size() != bytes) throw std::invalid_argument("invalid MoE activation size");
      hidden.assign(input.begin(), input.end());
      file.seekg(bytes);
    }
    router = read_words(file, experts * h);
    file.seekg(2 * shared_base);
    shared.gate_up = read_words(file, 2 * matrix);
    shared.down = read_words(file, matrix);
    shared_gate = read_words(file, h);
    expert_bytes = 6 * matrix;
  }

  // Retain the intersection with the previous window. Evict before
  // reading so the cache never exceeds one physical expert table.
  std::vector<const ExpertWeights *> load(const std::vector<unsigned> &ids,
                                           std::vector<std::uint16_t> &gates) {
    std::erase_if(cache, [&](const auto &item) {
      return !std::binary_search(ids.begin(), ids.end(), item.first);
    });
    gates.clear();
    std::vector<const ExpertWeights *> weights;
    for (auto id : ids) {
      if (id >= experts) throw std::invalid_argument("global expert ID out of range");
      auto [it, fresh] = cache.try_emplace(id);
      if (fresh) {
        file.seekg(2 * (base + id * 2 * matrix));
        it->second.gate_up = read_words(file, 2 * matrix);
        file.seekg(2 * (base + (2 * experts + id) * matrix));
        it->second.down = read_words(file, matrix);
        expert_bytes += 6 * matrix;
      }
      weights.push_back(&it->second);
      gates.insert(gates.end(), router.begin() + id * h, router.begin() + (id + 1) * h);
    }
    weights.push_back(&shared);
    return weights;
  }
};

// Indices are relative to the first expert block following global SELECT.
// An older binary with just the single-row chain remains executable.
struct Chain { std::size_t first, count; };
using Catalog = std::map<std::pair<unsigned, unsigned>, Chain>;

struct Window {
  unsigned tokens{};
  std::vector<unsigned> ids;
  Chain chain{};
};

// Preserve token order for scatter and for assignment offsets. The union
// contains every winner of every row, so replay on the sorted subset has
// the same Top-K, including the global ID tie break.
Window next_window(const std::vector<std::uint32_t> &selected, unsigned first,
                   const RouteSelectDescriptor &global, const Catalog &catalog) {
  Window w;
  std::vector<unsigned> ids;
  const auto limit = std::min<unsigned>(global.tokens - first, catalog.rbegin()->first.first);
  for (unsigned rows = 1; rows <= limit; ++rows) {
    const auto start = selected.begin() + (first + rows - 1) * global.k;
    ids.insert(ids.end(), start, start + global.k);
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    const auto match = catalog.find({rows, static_cast<unsigned>(ids.size())});
    if (match != catalog.end()) w = {rows, ids, match->second};
  }
  if (!w.tokens) throw std::invalid_argument("no compiled MoE template for selected experts");
  return w;
}

void collect(rt::MoeTileReport &totals, rt::CModelRuntime &runtime, const TspSliceSystem &chip,
             unsigned token, const std::vector<unsigned> &mapping,
             const std::vector<ExpertMacroTaskTrace> &trace) {
  const auto &routing = chip.routing();
  const auto raw = runtime.download_output(0);
  totals.output.insert(totals.output.end(), raw.begin(), raw.end());
  for (const auto &t : trace) {
    auto local = t.task.expert_id;
    auto expert = mapping.at(local);
    const auto offset = totals.assignments.at(expert).size() + t.task.assignment_base - routing.offsets().at(local);
    totals.tasks.push_back({expert, static_cast<unsigned>(offset), t.task.valid_rows,
                     t.start_cycle, t.finish_cycle + 1});
  }
  for (unsigned e = 0; e < mapping.size(); ++e)
    for (auto pos = routing.offsets().at(e); pos < routing.offsets().at(e + 1); ++pos) {
      const auto &a = routing.assignments().at(pos);
      totals.assignments.at(mapping[e]).push_back({token + a.token, a.slot, a.weight_bits});
    }
  totals.contributions += chip.routing_combine().statistics().contributions;
  totals.gate_hits += chip.expert_macros().gate_weight_hits();
}
} // namespace

namespace ftlpu::software::runtime {

MoeTileReport execute_moe_tile(CModelRuntime &runtime, C2cDmaSystem &system,
    const BinaryProgram &program, const std::filesystem::path &path,
    std::span<const std::uint8_t> input, const MoeTileObserver *observer,
    std::int64_t trace_origin, bool append_trace, std::uint64_t scratch_base) {
  if (!program.native_blocks.empty()) validate_native_blocks(program);
  std::size_t prefix = 0;
  for (std::size_t i = 0; i < program.native_blocks.size(); ++i) {
    const auto &ds = program.native_blocks[i].routing_descriptors;
    if (ds.size() == 1 && ds.front().opcode == RoutingOpcode::Select) prefix = i + 1;
  }
  const auto total = std::max<std::size_t>(1, program.native_blocks.size() - prefix);
  const auto page = [&](std::size_t i) -> const rt::BinaryProgram& {
    return program.native_blocks.empty() ? program : program.native_blocks.at(prefix + i);
  };
  const auto &select = find(page(0), RoutingOpcode::SelectVxm).select;
  const auto task_rows = find(page(0), RoutingOpcode::Dispatch).dispatch.block_rows;
  Catalog catalog;
  std::size_t first_page = 0;
  for (std::size_t i = 0; i < total; ++i) {
    if (!std::ranges::any_of(page(i).routing_descriptors,
        [](const auto &d) { return d.opcode == RoutingOpcode::Combine; })) continue;
    const auto &key = find(page(first_page), RoutingOpcode::SelectVxm).select;
    if (!catalog.emplace(std::make_pair(key.tokens, key.experts), Chain{first_page, i + 1 - first_page}).second)
      throw std::invalid_argument("duplicate MoE template key");
    first_page = i + 1;
  }
  if (first_page != total) throw std::invalid_argument("missing MoE template Combine");
  const auto fallback = catalog.at({select.tokens, select.experts});
  const auto &combine = find(page(fallback.count - 1), RoutingOpcode::Combine).combine;
  const auto h = combine.destination.columns;
  if (!h || h % width) throw std::invalid_argument("invalid MoE hidden dimension");
  const auto blocks = h / width;
  std::vector<unsigned> widths;
  unsigned intermediate = 0, chain_columns = 0;
  for (std::size_t i = 0; i < total; ++i) {
    const auto &block = page(i);
    const auto &route = find(block, RoutingOpcode::SelectVxm).select;
    const auto &plan = find(block, RoutingOpcode::Plan).plan;
    const auto &table = find(block, RoutingOpcode::WeightTable).weight_table;
    if (!plan.softmax_selected || !plan.shared_gate_logits.present() ||
        route.k != select.k ||
        find(block, RoutingOpcode::Dispatch).dispatch.block_rows != task_rows ||
        table.experts != route.experts + 1 || find(block, RoutingOpcode::Address).address.source.columns != h)
      throw std::invalid_argument("expected compatible Qwen3-Next BF16 MoE pages");
#if __has_include("ftlpu/sxm/native_packet.hpp")
    const auto vectors = expert_weight_segment(table, table.words.at(0)).vector_count;
    const auto columns = vectors / blocks;
    if (!columns || vectors % h || columns > 8 * width)
      throw std::invalid_argument("invalid NMX2 expert page width");
#else
    if (h != width) throw std::invalid_argument("legacy MoE requires H=32");
    constexpr auto columns = width;
#endif
    widths.push_back(columns);
    chain_columns += columns;
    const auto &chain = catalog.at({route.tokens, route.experts});
    if (i + 1 == chain.first + chain.count) {
      if (!intermediate) intermediate = chain_columns;
      if (chain_columns != intermediate || find(block, RoutingOpcode::Combine).combine.destination.columns != h)
        throw std::invalid_argument("incompatible MoE template dimensions");
      chain_columns = 0;
    }
  }

  const auto &global = prefix ? find(program.native_blocks[prefix - 1], RoutingOpcode::Select).select : select;
  ExpertOperands operands(path, input, global, h, intermediate);
  MoeTileReport totals;
  totals.tokens = global.tokens;
  totals.k = global.k;
  totals.assignments.resize(global.experts + 1);
  const auto begin_cycle = system.chip().cycle();
  const auto launch = [&](const BinaryProgram &block) {
    const auto offset = system.chip().cycle() - begin_cycle;
    runtime.configure_execution_trace_segment(trace_origin + offset, append_trace || offset);
    runtime.load_timed(block, scratch_base + 0x100000000ull);
  };
  unsigned first = 0;
#if __has_include("ftlpu/sxm/native_packet.hpp")
  // Finish the entire device-side router before choosing a resident table.
  // The host never ranks logits or acknowledges individual expert tasks.
  for (std::size_t i = 0; i < prefix; ++i) {
    auto block = program.native_blocks[i];
    auto x = program.bindings.at(1);
    x.index = 0;
    x.shape[0] = global.tokens;
    x.instruction_count = global.tokens * blocks;
    x.byte_size = operands.hidden.size();
    block.bindings = {x};
    if (!i) {
      auto zero = program.bindings.at(3);
      zero.shape = {global.tokens, global.experts};
      zero.instruction_count = global.tokens * prefix;
      zero.byte_size = global.tokens * global.experts * 4;
      block.bindings.push_back(zero);
    }
    launch(block);
    runtime.upload_input(0, operands.hidden);
    rt::stage_native_router(system, [&](unsigned n, unsigned k) -> std::uint16_t {
      const auto e = i * width + n;
      return e < global.experts ? operands.router.at(e * h + k) : 0;
    }, h);
    if (!runtime.run_until_complete(1000000) || !runtime.can_load_program())
      throw std::runtime_error("global MoE router did not drain");
    if (runtime.execution_trace_enabled())
      runtime.record_execution_trace_interval(0, runtime.execution_trace_local_cycle(system.chip().cycle()),
          "MoE.Router", "block=" + std::to_string(i));
    totals.logical_cycles += runtime.logical_cycles();
    if (!i) totals.start = runtime.program_load_statistics().program_start.value_or(0);
  }
  if (prefix) {
    const auto &routing = system.chip().routing();
    totals.ids = routing.selected_experts();
    totals.scores = routing.selected_score_bits();
    if (totals.ids.size() != global.tokens * global.k)
      throw std::runtime_error("incomplete global Top-K");
  }
#endif
  std::vector<std::uint16_t> router;
  auto *instances = observer && runtime.execution_trace_enabled() ? observer->instances : nullptr;
  for (unsigned token = 0; token < global.tokens;) {
    Window window;
    if (prefix) {
      window = next_window(totals.ids, token, global, catalog);
    } else {
      window.tokens = global.tokens;
      window.ids.resize(global.experts);
      std::iota(window.ids.begin(), window.ids.end(), 0);
      window.chain = fallback;
    }
    const auto count = window.chain.count;
    totals.group_tokens.push_back(window.tokens);
    totals.group_pages.push_back(static_cast<unsigned>(count));
    const auto weights = operands.load(window.ids, router);
    auto &mapping = window.ids;
    mapping.push_back(global.experts);
    const auto begin = operands.hidden.begin() + token * h * 2;
    std::vector<std::uint8_t> hidden(begin, begin + window.tokens * h * 2);
    std::vector<ExpertMacroTaskTrace> tasks;
    first = 0;
    for (std::size_t i = 0; i < count; ++i) {
      const auto template_block = window.chain.first + i;
      auto block = page(template_block);
      block.bindings = program.bindings;
      if (prefix) {
        for (auto &binding : block.bindings) {
          const bool scores = binding.access == BindingAccess::Internal;
          const auto columns = scores ? window.ids.size() : h;
          binding.shape.at(0) = window.tokens;
          binding.shape.at(1) = columns;
          binding.byte_size = window.tokens * columns * (scores ? 4 : 2);
          binding.instruction_count = window.tokens * ((columns + width - 1) / width);
        }
      }
      block.hardware = program.hardware;
      block.target_abi = program.target_abi;
      block.target_name = program.target_name;
      if (scratch_base) {
        for (auto &d : block.routing_descriptors) {
          if (d.opcode != RoutingOpcode::WeightTable) continue;
          auto &table = d.weight_table;
          for (unsigned seg = 0; seg < table.segments; ++seg) {
            auto entry = expert_weight_segment(table, seg);
            if (entry.ddr_address > UINT64_MAX - scratch_base)
              throw std::overflow_error("MoE DDR relocation overflow");
            entry.ddr_address += scratch_base;
            auto words = expert_weight_segment_words(entry);
            std::copy(words.begin(), words.end(), table.words.begin() + 2 * table.experts + 8 * seg);
          }
          validate_expert_weight_table(table);
        }
      }
      const auto &table = find(block, RoutingOpcode::WeightTable).weight_table;
      const auto columns = widths.at(template_block);
      const bool sample = observer && observer->sample;
      MoePageCursor cursor{token * (global.k + 1), 0, intermediate, first,
                           static_cast<unsigned>(columns), task_rows};
      launch(block);
      runtime.upload_input(0, hidden);
      runtime.upload_input(1, hidden);
      stage_router(system, router, operands.shared_gate);
      stage_experts(system, table, weights, first, columns, h);
      // Snapshot the bounded 256-entry ring before it wraps. Only the
      // final page contributes assignments to the legacy validation report.
      tasks.clear();
      std::size_t budget = 300000ull * blocks * (columns / width) * window.tokens;
      const bool final = i + 1 == count;
      const bool collect_tasks = final || runtime.execution_trace_enabled();
      const bool rolling = collect_tasks && window.tokens * (select.k + 1) > 256;
      bool done = false;
      while (!done && budget) {
        const auto step = rolling ? std::min<std::size_t>(budget, 128) : budget;
        if (sample) {
          for (std::size_t n = 0; n < step && !done; ++n) {
            done = runtime.run_until_complete(1);
            observer->sample(system.chip(), cursor);
          }
        } else {
          done = runtime.run_until_complete(step);
        }
        budget -= step;
        if (collect_tasks) {
          const auto &trace = system.chip().expert_macros().trace();
          const auto last = tasks.empty() ? 0 : tasks.back().finish_cycle;
          auto first_new = trace.end();
          while (first_new != trace.begin()) {
            const auto &t = *std::prev(first_new);
            if (t.finish_cycle && t.finish_cycle <= last) break;
            --first_new;
          }
          for (; first_new != trace.end(); ++first_new)
            if (first_new->finish_cycle) tasks.push_back(*first_new);
        }
      }
      if (!done || !runtime.can_load_program())
        throw std::runtime_error("MoE page did not drain");
      if (runtime.execution_trace_enabled()) {
        const auto page_detail = "group=" + std::to_string(totals.group_tokens.size() - 1)
            + " page=" + std::to_string(i) + " template_block=" + std::to_string(template_block)
            + " token_begin=" + std::to_string(token)
            + " token_count=" + std::to_string(window.tokens) + " column_begin="
            + std::to_string(first) + " columns=" + std::to_string(columns);
        runtime.record_execution_trace_interval(0, runtime.execution_trace_local_cycle(system.chip().cycle()),
            "MoE.Page", page_detail);
        const auto &assignments = system.chip().routing().assignments();
        for (const auto &t : tasks) {
          std::string tokens;
          for (unsigned row = 0; row < t.task.valid_rows; ++row) {
            if (row) tokens += '|';
            tokens += std::to_string(token + assignments.at(t.task.assignment_base + row).token);
          }
          if (instances) {
            const auto &input = find(block, RoutingOpcode::Address).address.destination;
            const auto &desc = find(block, RoutingOpcode::ExpertTemplate).expert_template;
            const auto &output = desc.output;
            instances->tasks.push_back({totals.group_tokens.size() - 1, i, t.task.identity.task_id,
                mapping.at(t.task.expert_id), t.task.expert_id, t.task.valid_rows, t.weight_buffer,
                t.task.assignment_base, tokens, input.planes[0].base_row,
                output.planes[0].base_row + std::size_t(t.task.assignment_base) * output.token_stride,
                desc.queues.at(0).weight_base});
          }
          runtime.record_execution_trace_interval(runtime.execution_trace_local_cycle(t.start_cycle),
              runtime.execution_trace_local_cycle(t.finish_cycle + 1), "MoE.Task",
              page_detail + " task=" + std::to_string(t.task.identity.task_id)
                  + " expert=" + std::to_string(mapping.at(t.task.expert_id))
                  + " local_expert=" + std::to_string(t.task.expert_id)
                  + " valid_rows=" + std::to_string(t.task.valid_rows)
                  + " tokens=" + tokens + " buffer=" + std::to_string(t.weight_buffer));
        }
      }
      totals.logical_cycles += runtime.logical_cycles();
      if (sample && cursor.captured != window.tokens * (select.k + 1))
        throw std::runtime_error("incomplete expert SwiGLU page");
      if (!prefix && !i) totals.start = runtime.program_load_statistics().program_start.value_or(0);
      const auto &stats = system.chip().expert_weights().statistics();
      totals.bytes += stats.committed_vectors * hw::kPhysicalVectorBytes;
      totals.wait += stats.wait_cycles;
      totals.hits += stats.residency_hits;
      const auto &routing = system.chip().routing();
      totals.gathered += routing.statistics().gathered_vectors;
      if (prefix) {
        for (unsigned rank = 0; rank < window.tokens * global.k; ++rank) {
          const auto j = token * global.k + rank;
          if (mapping.at(routing.selected_experts().at(rank)) != totals.ids.at(j) ||
              routing.selected_score_bits().at(rank) != totals.scores.at(j))
            throw std::runtime_error("resident Top-K differs from global selection");
        }
      } else {
        totals.ids = routing.selected_experts();
        totals.scores = routing.selected_score_bits();
      }
      first += columns;
    }
    if (first != intermediate) throw std::runtime_error("incomplete expert page sequence");
    collect(totals, runtime, system.chip(), token, mapping, tasks);
    token += window.tokens;
    totals.physical_cycles = system.chip().cycle() - begin_cycle;
    totals.expert_bytes = operands.expert_bytes;
    if (observer && observer->group_complete) observer->group_complete(totals);
  }
  return totals;
}

} // namespace ftlpu::software::runtime
