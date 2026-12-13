#include "ftlpu/software/runtime/cmodel_runtime.hpp"
#include "ftlpu/software/runtime/moe_tile_program.hpp"
#include "ftlpu/system/c2c_dma_system.hpp"

#if __has_include("ftlpu/sxm/native_packet.hpp")
#include "moe_native_weights.hpp"
#endif
#include <algorithm>
#include <bit>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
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

void stage_experts(C2cDmaSystem &system, const ExpertWeightTableDescriptor &table,
                   const std::vector<std::uint16_t> &routed_gate_up,
                   const std::vector<std::uint16_t> &routed_down,
                   const std::vector<std::uint16_t> &shared_gate_up,
                   const std::vector<std::uint16_t> &shared_down,
                   unsigned first, unsigned columns, unsigned h) {
  const auto intermediate = shared_down.size() / h;
  for (unsigned expert = 0; expert < table.experts; ++expert) {
    const auto base = table.words.at(2 * expert);
    const auto count = table.words.at(2 * expert + 1);
    if (count != rt::kMoeTileSegments)
      throw std::invalid_argument("invalid BF16 tile weight segments");
    const bool shared = expert + 1 == table.experts;
    const auto *gate_up = shared ? shared_gate_up.data()
                                 : routed_gate_up.data() + expert * 2 * h * intermediate;
    const auto *down = shared ? shared_down.data()
                              : routed_down.data() + expert * h * intermediate;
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
  std::vector<std::uint16_t> router, shared_gu, shared_d, shared_gate;
  std::uint64_t expert_bytes{};

  ExpertOperands(const char *path, const RouteSelectDescriptor &route, unsigned width, unsigned f)
      : file(path, std::ios::binary), experts(route.experts), h(width), matrix(h * f),
        base((route.tokens + experts) * h) {
    const auto shared_base = base + 3 * matrix * experts;
    file.seekg(0, std::ios::end);
    if (!file || std::uint64_t(file.tellg()) != 2 * (shared_base + 3 * matrix + h))
      throw std::invalid_argument("invalid MoE operand payload size");
    file.seekg(0);
    hidden = read_bytes(file, route.tokens * h * 2);
    router = read_words(file, experts * h);
    file.seekg(2 * shared_base);
    shared_gu = read_words(file, 2 * matrix);
    shared_d = read_words(file, matrix);
    shared_gate = read_words(file, h);
    expert_bytes = 6 * matrix;
  }

  void load(const std::vector<unsigned> &ids, std::vector<std::uint16_t> &gu,
            std::vector<std::uint16_t> &down, std::vector<std::uint16_t> &gates) {
    gu.clear();
    down.clear();
    gates.clear();
    const auto append = [&](auto &dst, std::size_t offset, std::size_t count) {
      file.seekg(2 * offset);
      const auto data = read_words(file, count);
      dst.insert(dst.end(), data.begin(), data.end());
      expert_bytes += 2 * count;
    };
    for (auto id : ids) {
      if (id >= experts) throw std::invalid_argument("global expert ID out of range");
      append(gu, base + id * 2 * matrix, 2 * matrix);
      append(down, base + (2 * experts + id) * matrix, matrix);
      gates.insert(gates.end(), router.begin() + id * h, router.begin() + (id + 1) * h);
    }
  }
};

struct Results {
  struct Assignment { unsigned token, slot, bits; };
  struct Task { unsigned expert, offset, rows; std::uint64_t begin, end; };
  std::vector<std::vector<Assignment>> assignments;
  std::vector<Task> tasks;
  std::vector<std::uint32_t> ids, scores;
  std::vector<std::uint8_t> output;
  std::uint64_t bytes{}, hits{}, wait{}, gathered{}, start{}, contributions{}, gate_hits{};

  void collect(rt::CModelRuntime &runtime, const TspSliceSystem &chip,
               unsigned token, const std::vector<unsigned> &mapping) {
    const auto &routing = chip.routing();
    const auto raw = runtime.download_output(0);
    output.insert(output.end(), raw.begin(), raw.end());
    for (const auto &t : chip.expert_macros().trace()) {
      auto local = t.task.expert_id;
      auto expert = mapping.at(local);
      const auto offset = assignments.at(expert).size() + t.task.assignment_base - routing.offsets().at(local);
      tasks.push_back({expert, static_cast<unsigned>(offset), t.task.valid_rows,
                       t.start_cycle, t.finish_cycle + 1});
    }
    for (unsigned e = 0; e < mapping.size(); ++e)
      for (auto pos = routing.offsets().at(e); pos < routing.offsets().at(e + 1); ++pos) {
        const auto &a = routing.assignments().at(pos);
        assignments.at(mapping[e]).push_back({token + a.token, a.slot, a.weight_bits});
      }
    contributions += chip.routing_combine().statistics().contributions;
    gate_hits += chip.expert_macros().gate_weight_hits();
  }
};

void dump(const std::filesystem::path &out, rt::CModelRuntime &runtime,
          const RouteSelectDescriptor &select, const Results &totals, std::size_t pages,
          std::size_t groups_run, std::uint64_t expert_bytes) {
  std::ofstream raw(out / "output.bf16", std::ios::binary);
  raw.write(reinterpret_cast<const char *>(totals.output.data()), totals.output.size());
  std::ofstream selected(out / "selected.csv"), plan(out / "assignments.csv"),
      groups(out / "groups.csv"), tasks(out / "tasks.csv"), stats_out(out / "cycles.json");
  selected << "token,slot,expert,logit\n" << std::setprecision(9);
  for (unsigned token = 0; token < select.tokens; ++token)
    for (unsigned slot = 0; slot < select.k; ++slot) {
      const auto i = token * select.k + slot;
      selected << token << ',' << slot << ',' << totals.ids.at(i) << ','
               << std::bit_cast<float>(totals.scores.at(i)) << '\n';
    }
  groups << "expert,count,offset\n";
  plan << "expert,token,slot,weight,weight_bits\n" << std::setprecision(9);
  std::vector<unsigned> offsets;
  unsigned offset = 0;
  for (unsigned expert = 0; expert < totals.assignments.size(); ++expert) {
    const auto &records = totals.assignments[expert];
    offsets.push_back(offset);
    groups << expert << ',' << records.size() << ',' << offset << '\n';
    for (const auto &a : records)
      plan << expert << ',' << a.token << ',' << a.slot << ','
           << std::bit_cast<float>(a.bits) << ',' << a.bits << '\n';
    offset += static_cast<unsigned>(records.size());
  }
  tasks << "expert,assignment_base,valid_rows,begin,end\n";
  for (const auto &t : totals.tasks)
    tasks << t.expert << ',' << offsets.at(t.expert) + t.offset << ',' << t.rows
          << ',' << t.begin << ',' << t.end << '\n';
  stats_out << "{\"physical_cycles\":" << runtime.physical_cycles()
            << ",\"program_start\":" << totals.start
            << ",\"weight_pages\":" << pages
            << ",\"gathered_vectors\":" << totals.gathered
            << ",\"combine_contributions\":" << totals.contributions
            << ",\"weight_c2c_bytes\":" << totals.bytes
            << ",\"weight_wait_cycles\":" << totals.wait
            << ",\"weight_residency_hits\":" << totals.hits
            << ",\"mxm_gate_weight_hits\":" << totals.gate_hits
            << ",\"expert_groups\":" << groups_run
            << ",\"expert_operand_bytes\":" << expert_bytes
            << "}\n";
  runtime.write_execution_trace_csv(out / "pipeline.csv");
  if (!raw || !selected || !plan || !groups || !tasks || !stats_out)
    throw std::runtime_error("could not write MoE validation outputs");
}
} // namespace

int main(int argc, char **argv) try {
  if (argc != 4)
    throw std::invalid_argument("usage: ftlpu-moe-run program.ftlpu operands.bf16 output-directory");
  const auto program = rt::read_binary_program(argv[1]);
  std::size_t prefix = 0;
  for (std::size_t i = 0; i < program.native_blocks.size(); ++i) {
    const auto &ds = program.native_blocks[i].routing_descriptors;
    if (ds.size() == 1 && ds.front().opcode == RoutingOpcode::Select) prefix = i + 1;
  }
  const auto pages = std::max<std::size_t>(1, program.native_blocks.size() - prefix);
  const auto page = [&](std::size_t i) -> const rt::BinaryProgram& {
    return program.native_blocks.empty() ? program : program.native_blocks.at(prefix + i);
  };
  const auto &select = find(page(0), RoutingOpcode::SelectVxm).select;
  const auto task_rows = find(page(0), RoutingOpcode::Dispatch).dispatch.block_rows;
  const auto &combine = find(page(pages - 1), RoutingOpcode::Combine).combine;
  const auto h = combine.destination.columns;
  if (!h || h % width) throw std::invalid_argument("invalid MoE hidden dimension");
  const auto blocks = h / width;
  std::vector<unsigned> widths;
  unsigned intermediate = 0;
  for (std::size_t i = 0; i < pages; ++i) {
    const auto &block = page(i);
    const auto &route = find(block, RoutingOpcode::SelectVxm).select;
    const auto &plan = find(block, RoutingOpcode::Plan).plan;
    const auto &table = find(block, RoutingOpcode::WeightTable).weight_table;
    if (!plan.softmax_selected || !plan.shared_gate_logits.present() ||
        route.tokens != select.tokens || route.k != select.k || route.experts != select.experts ||
        find(block, RoutingOpcode::Dispatch).dispatch.block_rows != task_rows ||
        table.experts != select.experts + 1 || find(block, RoutingOpcode::Address).address.source.columns != h)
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
    intermediate += columns;
  }

  const auto &global = prefix ? find(program.native_blocks[prefix - 1], RoutingOpcode::Select).select : select;
  ExpertOperands operands(argv[2], global, h, intermediate);
  const auto groups_run = prefix ? global.tokens : 1u;
  SystemHardwareConfiguration config;
  config.routing.enabled = true;
  auto system = std::make_unique<C2cDmaSystem>(Ddr4Config{}, hw::config::kDmaFifoDepthVectors, config);
  const std::filesystem::path out = argv[3];
  std::filesystem::create_directories(out);
  // SwiGLU SRAM is reused by the next task. Capture every valid row before
  // it can be overwritten, in actual expert execution order.
  std::ofstream swiglu(out / "expert_swiglu.bf16", std::ios::binary);
  std::uint64_t last_finish = 0;
  unsigned first = 0, columns = 0, captured = 0;
  unsigned row_base = 0;
  Results totals;
  totals.assignments.resize(global.experts + 1);
  rt::CModelRuntime runtime(*system, [&](TspSliceSystem::LogSinks sinks) {
    system->tick(sinks);
    const auto &chip = system->chip();
    const auto &trace = chip.expert_macros().trace();
    if (trace.empty() || trace.back().finish_cycle <= last_finish)
      return;
    last_finish = trace.back().finish_cycle;
#if __has_include("ftlpu/sxm/native_packet.hpp")
    const auto &mem = chip.mem_array(Hemisphere::West);
#else
    const auto &mem = chip.mem_array(Hemisphere::East);
#endif
    for (unsigned row = 0; row < trace.back().task.valid_rows; ++row) {
      // Reassemble only the diagnostic file. The actual partial sums stay
      // in device SRAM, keyed by assignment_base, between timed launches.
      swiglu.seekp(2 * (std::uint64_t(row_base + captured++) * intermediate + first));
      for (unsigned column = 0; column < columns; ++column)
        for (unsigned byte = 0; byte < 2; ++byte)
          swiglu.put(static_cast<char>(mem.sram_byte(48 + byte, 0,
              220 + (column / width) * task_rows + row, column % width)));
    }
  });
  runtime.enable_execution_trace();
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
    runtime.configure_execution_trace_segment(0, i != 0);
    runtime.load_timed(block);
    runtime.upload_input(0, operands.hidden);
    rt::stage_native_router(*system, [&](unsigned n, unsigned k) -> std::uint16_t {
      const auto e = i * width + n;
      return e < global.experts ? operands.router.at(e * h + k) : 0;
    }, h);
    if (!runtime.run_until_complete(1000000) || !runtime.can_load_program())
      throw std::runtime_error("global MoE router did not drain");
    if (!i) totals.start = runtime.program_load_statistics().program_start.value_or(0);
  }
  if (prefix) {
    const auto &routing = system->chip().routing();
    totals.ids = routing.selected_experts();
    totals.scores = routing.selected_score_bits();
    if (totals.ids.size() != global.tokens * global.k)
      throw std::runtime_error("incomplete global Top-K");
  }
#endif
  std::vector<std::uint16_t> gate_up, down, router;
  for (unsigned group = 0; group < groups_run; ++group) {
    std::vector<unsigned> mapping(select.experts);
    if (prefix) {
      std::copy_n(totals.ids.begin() + group * global.k, global.k, mapping.begin());
      // Keep global ID tie-breaking when the device replays selected logits.
      std::sort(mapping.begin(), mapping.end());
      if (std::adjacent_find(mapping.begin(), mapping.end()) != mapping.end())
        throw std::runtime_error("duplicate expert in global Top-K");
    } else {
      std::iota(mapping.begin(), mapping.end(), 0);
    }
    operands.load(mapping, gate_up, down, router);
    mapping.push_back(global.experts);
    const auto begin = operands.hidden.begin() + group * h * 2;
    std::vector<std::uint8_t> hidden(begin, begin + select.tokens * h * 2);
    first = 0;
    for (std::size_t i = 0; i < pages; ++i) {
      auto block = page(i);
      block.bindings = program.bindings;
      columns = widths[i];
      captured = 0;
      runtime.configure_execution_trace_segment(0, prefix || i);
      runtime.load_timed(block);
      runtime.upload_input(0, hidden);
      runtime.upload_input(1, hidden);
      stage_router(*system, router, operands.shared_gate);
      const auto &table = find(block, RoutingOpcode::WeightTable).weight_table;
      stage_experts(*system, table, gate_up, down, operands.shared_gu, operands.shared_d, first, columns, h);
      if (!runtime.run_until_complete(300000ull * blocks * (columns / width)) || !runtime.can_load_program())
        throw std::runtime_error("MoE page did not drain");
      if (!swiglu || captured != select.tokens * (select.k + 1))
        throw std::runtime_error("incomplete expert SwiGLU page");
      if (!prefix && !i) totals.start = runtime.program_load_statistics().program_start.value_or(0);
      const auto &weights = system->chip().expert_weights().statistics();
      totals.bytes += weights.committed_vectors * hw::kPhysicalVectorBytes;
      totals.wait += weights.wait_cycles;
      totals.hits += weights.residency_hits;
      const auto &routing = system->chip().routing();
      totals.gathered += routing.statistics().gathered_vectors;
      if (prefix) {
        for (unsigned rank = 0; rank < global.k; ++rank) {
          const auto j = group * global.k + rank;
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
    row_base += captured;
    totals.collect(runtime, system->chip(), group, mapping);
  }
  dump(out, runtime, global, totals, pages, groups_run, operands.expert_bytes);
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
