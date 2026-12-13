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

struct PageStats {
  std::uint64_t bytes{}, hits{}, wait{}, gathered{}, start{};
};

void dump(const std::filesystem::path &out, C2cDmaSystem &system, rt::CModelRuntime &runtime,
          const RouteSelectDescriptor &select, const PageStats &totals, std::size_t pages) {
  const auto &chip = system.chip();
  const auto &routing = chip.routing();
  auto output = runtime.download_output(0);
  std::ofstream raw(out / "output.bf16", std::ios::binary);
  raw.write(reinterpret_cast<const char *>(output.data()), output.size());
  std::ofstream selected(out / "selected.csv"), plan(out / "assignments.csv"),
      groups(out / "groups.csv"), tasks(out / "tasks.csv"), stats_out(out / "cycles.json");
  selected << "token,slot,expert,logit\n" << std::setprecision(9);
  for (unsigned token = 0; token < select.tokens; ++token)
    for (unsigned slot = 0; slot < select.k; ++slot) {
      const auto i = token * select.k + slot;
      selected << token << ',' << slot << ',' << routing.selected_experts().at(i) << ','
               << std::bit_cast<float>(routing.selected_score_bits().at(i)) << '\n';
    }
  groups << "expert,count,offset\n";
  plan << "expert,token,slot,weight,weight_bits\n" << std::setprecision(9);
  for (unsigned expert = 0; expert < routing.counts().size(); ++expert) {
    groups << expert << ',' << routing.counts().at(expert) << ','
           << routing.offsets().at(expert) << '\n';
    for (auto pos = routing.offsets().at(expert); pos < routing.offsets().at(expert + 1); ++pos) {
      const auto &a = routing.assignments().at(pos);
      plan << expert << ',' << a.token << ',' << a.slot << ','
           << std::bit_cast<float>(a.weight_bits) << ',' << a.weight_bits << '\n';
    }
  }
  tasks << "expert,assignment_base,valid_rows,begin,end\n";
  for (const auto &t : chip.expert_macros().trace())
    tasks << t.task.expert_id << ',' << t.task.assignment_base << ',' << t.task.valid_rows
          << ',' << t.start_cycle << ',' << t.finish_cycle + 1 << '\n';
  stats_out << "{\"physical_cycles\":" << runtime.physical_cycles()
            << ",\"program_start\":" << totals.start
            << ",\"weight_pages\":" << pages
            << ",\"gathered_vectors\":" << totals.gathered
            << ",\"combine_contributions\":" << chip.routing_combine().statistics().contributions
            << ",\"weight_c2c_bytes\":" << totals.bytes
            << ",\"weight_wait_cycles\":" << totals.wait
            << ",\"weight_residency_hits\":" << totals.hits
            << ",\"mxm_gate_weight_hits\":" << chip.expert_macros().gate_weight_hits()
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
  const auto pages = std::max<std::size_t>(1, program.native_blocks.size());
  const auto page = [&](std::size_t i) -> const rt::BinaryProgram& {
    return program.native_blocks.empty() ? program : program.native_blocks.at(i);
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

  std::ifstream operands(argv[2], std::ios::binary);
  const auto hidden = read_bytes(operands, select.tokens * std::size_t(h) * 2);
  const auto router = read_words(operands, select.experts * std::size_t(h));
  const auto gate_up = read_words(operands, select.experts * 2 * std::size_t(h) * intermediate);
  const auto down = read_words(operands, select.experts * std::size_t(h) * intermediate);
  const auto shared_gate_up = read_words(operands, 2 * std::size_t(h) * intermediate);
  const auto shared_down = read_words(operands, std::size_t(h) * intermediate);
  const auto shared_gate = read_words(operands, std::size_t(h));
  if (operands.peek() != std::char_traits<char>::eof())
    throw std::invalid_argument("extra data in MoE operand payload");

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
  PageStats totals;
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
      swiglu.seekp(2 * (std::uint64_t(captured++) * intermediate + first));
      for (unsigned column = 0; column < columns; ++column)
        for (unsigned byte = 0; byte < 2; ++byte)
          swiglu.put(static_cast<char>(mem.sram_byte(48 + byte, 0,
              220 + (column / width) * task_rows + row, column % width)));
    }
  });
  runtime.enable_execution_trace();
  // Stage every page once. Only the RCU selects which experts to transfer.
  for (std::size_t i = 0; i < pages; ++i) {
    const auto &table = find(page(i), RoutingOpcode::WeightTable).weight_table;
    stage_experts(*system, table, gate_up, down, shared_gate_up, shared_down, first, widths[i], h);
    first += widths[i];
  }
  first = 0;
  for (std::size_t i = 0; i < pages; ++i) {
    auto block = page(i);
    block.bindings = program.bindings;
    columns = widths[i];
    captured = 0;
    runtime.configure_execution_trace_segment(0, i != 0);
    runtime.load_timed(block);
    runtime.upload_input(0, hidden);
    runtime.upload_input(1, hidden);
    stage_router(*system, router, shared_gate);
    if (!runtime.run_until_complete(300000ull * blocks * (columns / width)) || !runtime.can_load_program())
      throw std::runtime_error("MoE page did not drain");
    if (!swiglu || captured != select.tokens * (select.k + 1))
      throw std::runtime_error("incomplete expert SwiGLU page");
    if (!i) totals.start = runtime.program_load_statistics().program_start.value_or(0);
    const auto &weights = system->chip().expert_weights().statistics();
    totals.bytes += weights.committed_vectors * hw::kPhysicalVectorBytes;
    totals.wait += weights.wait_cycles;
    totals.hits += weights.residency_hits;
    totals.gathered += system->chip().routing().statistics().gathered_vectors;
    first += columns;
  }
  dump(out, *system, runtime, select, totals, pages);
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
