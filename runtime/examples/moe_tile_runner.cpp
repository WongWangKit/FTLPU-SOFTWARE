#include "ftlpu/software/runtime/moe_tile_execution.hpp"
#include "ftlpu/software/runtime/moe_tile_program.hpp"
#include "ftlpu/software/runtime/model_session.hpp"
#include "ftlpu/system/c2c_dma_system.hpp"

#include "ftlpu/software/runtime/operator_map_json.hpp"
#include <bit>
#include <charconv>
#include <limits>
#include <optional>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>

namespace {
using namespace ftlpu;
namespace rt = ftlpu::software::runtime;
constexpr unsigned width = rt::kMoeTileWidth;

void dump(const std::filesystem::path &out,
          const rt::MoeTileReport &totals) {
  std::ofstream raw(out / "output.bf16", std::ios::binary);
  raw.write(reinterpret_cast<const char *>(totals.output.data()), totals.output.size());
  std::ofstream selected(out / "selected.csv"), plan(out / "assignments.csv"),
      groups(out / "groups.csv"), tasks(out / "tasks.csv"), stats_out(out / "cycles.json");
  selected << "token,slot,expert,logit\n" << std::setprecision(9);
  for (unsigned token = 0; token < totals.tokens; ++token)
    for (unsigned slot = 0; slot < totals.k; ++slot) {
      const auto i = token * totals.k + slot;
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
  stats_out << "{\"physical_cycles\":" << totals.physical_cycles
            << ",\"program_start\":" << totals.start
            << ",\"weight_pages\":" << totals.group_pages.front()
            << ",\"gathered_vectors\":" << totals.gathered
            << ",\"combine_contributions\":" << totals.contributions
            << ",\"weight_c2c_bytes\":" << totals.bytes
            << ",\"weight_wait_cycles\":" << totals.wait
            << ",\"weight_residency_hits\":" << totals.hits
            << ",\"mxm_gate_weight_hits\":" << totals.gate_hits
            << ",\"expert_groups\":" << totals.group_tokens.size()
            << ",\"expert_operand_bytes\":" << totals.expert_bytes;
  const auto array = [&](const char *name, const auto &v) {
    stats_out << ",\"" << name << "\":[";
    for (std::size_t i = 0; i < v.size(); ++i) stats_out << (i ? "," : "") << v[i];
    stats_out << "]";
  };
  array("group_tokens", totals.group_tokens);
  array("group_pages", totals.group_pages);
  stats_out << "}\n";
  if (!raw || !selected || !plan || !groups || !tasks || !stats_out)
    throw std::runtime_error("could not write MoE validation outputs");
}

struct TraceOptions {
  std::filesystem::path directory;
  std::int64_t begin = 0, end = std::numeric_limits<std::int64_t>::max();
  bool enabled = false, instructions = false;

  void configure(auto &target) const {
    if (!enabled) return;
    target.set_execution_trace_window(begin, end);
    target.enable_instruction_details(instructions);
    target.enable_execution_trace();
    std::filesystem::create_directories(directory);
  }
  void write(const auto &target) const {
    if (enabled) target.write_execution_trace_csv(directory / "pipeline.csv");
  }
};

std::int64_t parse_cycle(std::string_view text) {
  std::int64_t value = 0;
  const auto *end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end || value < 0)
    throw std::invalid_argument("expected a nonnegative physical cycle");
  return value;
}

void run_session(C2cDmaSystem &system, const rt::BinaryProgram &program,
                 const std::filesystem::path &operands, const std::filesystem::path &input,
                 std::shared_ptr<const rt::MoeTileObserver> observer, const TraceOptions &trace) {
  const auto &x = program.bindings.at(0);
  std::vector<std::uint8_t> data(x.byte_size);
  std::ifstream stream(input, std::ios::binary);
  if (!stream.read(reinterpret_cast<char *>(data.data()), data.size()) || stream.peek() != EOF)
    throw std::invalid_argument("invalid MoE session activation file");
  rt::ModelPackage package;
  package.model_name = "qwen-moe";
  package.architecture = "qwen3-next";
  package.executables.push_back({"moe", program});
  package.values = {{"x", x.element_type, x.shape, true, false},
                    {"y", x.element_type, x.shape, false, true}};
  package.invocations.push_back({"prefill", 0, {{0, "x"}}, {{0, "y"}}});
  rt::ModelSession session(system);
  session.load(std::move(package));
  session.set_moe_operands(0, operands);
  session.set_input("x", data);
  auto check = std::make_shared<rt::MoeTileObserver>(*observer);
  rt::MoeTileReport final;
  check->group_complete = [&](const auto &report) {
    observer->group_complete(report);
    final = report;
  };
  session.set_moe_observer(check);
  trace.configure(session);
  session.run();
  trace.write(session);
  const auto &stats = session.stats();
  if (session.value("y") != final.output || stats.moe_groups != final.group_tokens.size() ||
      stats.moe_operand_bytes != final.expert_bytes || stats.moe_c2c_bytes != final.bytes ||
      stats.moe_weight_hits != final.hits)
    throw std::runtime_error("MoE session egress or statistics differ from device report");
}
} // namespace

int main(int argc, char **argv) try {
  if (argc < 4)
    throw std::invalid_argument("usage: ftlpu-moe-run program.ftlpu operands.bf16 output-directory "
                                "[--session hidden.bf16] [--trace-mode off|full|window] "
                                "[--trace-cycle-begin N --trace-cycle-end N] [--trace-output directory] [--trace-detail summary|instructions]");
  std::optional<std::filesystem::path> input;
  std::optional<std::string_view> mode;
  TraceOptions options{argv[3]};
  bool have_begin = false, have_end = false;
  for (int i = 4; i < argc; ++i) {
    const std::string_view key = argv[i];
    if (++i == argc) throw std::invalid_argument("missing option value for " + std::string(key));
    if (key == "--session") input = argv[i];
    else if (key == "--trace-mode") mode = argv[i];
    else if (key == "--trace-detail") {
      const std::string_view detail = argv[i];
      if (detail != "summary" && detail != "instructions")
        throw std::invalid_argument("trace detail must be summary or instructions");
      options.instructions = detail == "instructions";
    }
    else if (key == "--trace-output") options.directory = argv[i];
    else if (key == "--trace-cycle-begin") {
      options.begin = parse_cycle(argv[i]);
      have_begin = true;
    } else if (key == "--trace-cycle-end") {
      options.end = parse_cycle(argv[i]);
      have_end = true;
    } else throw std::invalid_argument("unknown option " + std::string(key));
  }
  // Keep direct traces on and large session traces opt-in.
  if (!mode) mode = input && !options.instructions ? "off" : "full";
  if (*mode != "off" && *mode != "full" && *mode != "window")
    throw std::invalid_argument("trace mode must be off, full or window");
  if (have_begin != (*mode == "window") || have_end != have_begin || options.end <= options.begin)
    throw std::invalid_argument("window mode requires both cycle bounds with begin < end");
  options.enabled = *mode != "off";
  if (!options.enabled && options.instructions)
    throw std::invalid_argument("instruction detail requires full or window tracing");
  const auto program = rt::read_binary_program(argv[1]);
  SystemHardwareConfiguration config;
  config.routing.enabled = true;
  auto system = std::make_unique<C2cDmaSystem>(Ddr4Config{}, hw::config::kDmaFifoDepthVectors, config);
  const std::filesystem::path out = argv[3];
  std::filesystem::create_directories(out);
  // SwiGLU SRAM is reused by the next task. Capture every valid row before
  // it can be overwritten, in actual expert execution order.
  std::ofstream swiglu(out / "expert_swiglu.bf16", std::ios::binary);
  std::uint64_t last_finish = 0;
  auto observer = std::make_shared<rt::MoeTileObserver>();
  rt::MoeInstanceLog instances;
  if (options.instructions) observer->instances = &instances;
  observer->sample = [&](const TspSliceSystem &chip, rt::MoePageCursor &cursor) {
    const auto &trace = chip.expert_macros().trace();
    if (trace.empty() || trace.back().finish_cycle <= last_finish)
      return;
    last_finish = trace.back().finish_cycle;
#if __has_include("ftlpu/sxm/native_packet.hpp")
    const auto &mem = chip.mem_array(Hemisphere::West);
#else
    const auto &mem = chip.mem_array(Hemisphere::East);
#endif
    auto &[row_base, captured, intermediate, first, columns, task_rows] = cursor;
    for (unsigned row = 0; row < trace.back().task.valid_rows; ++row) {
      // Reassemble only the diagnostic file. The actual partial sums stay
      // in device SRAM, keyed by assignment_base, between timed launches.
      swiglu.seekp(2 * (std::uint64_t(row_base + captured++) * intermediate + first));
      for (unsigned column = 0; column < columns; ++column)
        for (unsigned byte = 0; byte < 2; ++byte)
          swiglu.put(static_cast<char>(mem.sram_byte(48 + byte, 0,
              220 + (column / width) * task_rows + row, column % width)));
    }
  };
  observer->group_complete = [&](const rt::MoeTileReport &report) {
    swiglu.flush();
    if (!swiglu) throw std::runtime_error("could not write SwiGLU trace");
    const auto complete = std::accumulate(report.group_tokens.begin(), report.group_tokens.end(), 0u);
    if (complete == report.tokens) {
      dump(out, report);
    } else {
      const auto prefix = out / ("through-token-" + std::to_string(complete));
      std::filesystem::create_directories(prefix);
      dump(prefix, report);
    }
  };
  if (input) {
    run_session(*system, program, argv[2], *input, observer, options);
  } else {
    rt::CModelRuntime runtime(*system, [&](TspSliceSystem::LogSinks sinks) { system->tick(sinks); });
    options.configure(runtime);
    rt::execute_moe_tile(runtime, *system, program, argv[2], {}, observer.get());
    options.write(runtime);
  }
  if (options.instructions) {
    std::ofstream out(options.directory / "instances.json");
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << "{\"schema\":\"ftlpu.instances.v1\",\"program_id\":\"" << rt::operator_program_id(argv[1])
        << "\",\"templates\":[";
    bool first = true;
    for (const auto &[group, map] : instances.templates) {
      if (!first) out << ',';
      first = false;
      out << "{\"group\":" << group << ",\"map\":";
      rt::write_operator_json(out, map);
      out << '}';
    }
    out << "],\"tasks\":[";
    first = true;
    for (const auto &t : instances.tasks) {
      if (!first) out << ',';
      first = false;
      out << "{\"group\":" << t.group << ",\"page\":" << t.page << ",\"task\":" << t.task
          << ",\"expert\":" << t.expert << ",\"local_expert\":" << t.local
          << ",\"valid_rows\":" << t.rows << ",\"buffer\":" << t.buffer
          << ",\"assignment_base\":" << t.assignment << ",\"tokens\":\"" << t.tokens
          << "\",\"input_base\":" << t.input_base << ",\"output_base\":" << t.output_base
          << ",\"weight_base\":" << t.weight_base << '}';
    }
    out << "]}\n";
    out.close();
  }
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
