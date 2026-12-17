#include "ftlpu/core/bf16.hpp"
#include "ftlpu/software/runtime/cmodel_runtime.hpp"
#include "ftlpu/compiler/Native/moe_tile_program.hpp"
#include "ftlpu/software/runtime/routing_program.hpp"
#include "ftlpu/system/c2c_dma_system.hpp"
#if __has_include("ftlpu/sxm/native_packet.hpp")
#include "moe_native_weights.hpp"
#endif
#include "moe_cycle_trace.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>

using namespace ftlpu;
namespace rt = ftlpu::software::runtime;
namespace {
constexpr unsigned T = 5, E = 4, K = 2, H = 32, BLOCK = 2;
using Matrix = std::array<float, H * H>;
float bf(float x) { return Bf16::from_float(x).to_float(); }
void check(bool value, const char *why) {
  if (!value)
    throw std::runtime_error(why);
}
RoutingTensorView view(RoutingElement type, unsigned rows, unsigned columns,
                       unsigned side, unsigned slice, unsigned bank = 0,
                       unsigned base = 0) {
  RoutingTensorView v;
  v.element = type;
  v.rows = rows;
  v.columns = columns;
  v.feature_stride = rows;
  for (unsigned p = 0; p < v.bytes(); ++p)
    v.planes[p] = {side, slice + p, bank, base};
  return v;
}
void put(TspSliceSystem &chip, const RoutingTensorView &v, unsigned r,
         unsigned c, std::uint32_t bits) {
  for (unsigned p = 0; p < v.bytes(); ++p) {
    const auto q = v.planes[p];
    chip.mem_array(static_cast<Hemisphere>(q.hemisphere))
        .set_sram_byte(q.slice, q.bank, v.row(r, c, p), c % 32,
                       static_cast<std::uint8_t>(bits >> (8 * p)));
  }
}
std::uint32_t get(const TspSliceSystem &chip, const RoutingTensorView &v,
                  unsigned r, unsigned c) {
  std::uint32_t bits = 0;
  for (unsigned p = 0; p < v.bytes(); ++p) {
    const auto q = v.planes[p];
    bits |=
        std::uint32_t(chip.mem_array(static_cast<Hemisphere>(q.hemisphere))
                          .sram_byte(q.slice, q.bank, v.row(r, c, p), c % 32))
        << (8 * p);
  }
  return bits;
}
struct Fixture {
  rt::BinaryProgram program;
  RoutingTensorView input = view(RoutingElement::BF16, T, H, 0, 44),
                    router_input =
                        view(RoutingElement::BF16, T, H, 1, 50, 0, 300);
  RoutingTensorView scores = view(RoutingElement::F32, T, E, 1, 40, 0, 500),
                    packed = view(RoutingElement::BF16, BLOCK, H, 0, 50, 0, 64);
  RoutingTensorView expert_output = view(RoutingElement::BF16, T *K, H, 1, 0),
                    output = view(RoutingElement::BF16, T, H, 1, 8);
  std::array<float, T * H> x{};
  Matrix router{};
  std::array<std::array<Matrix, 3>, E> weights{};
  std::vector<ExpertWeightSegment> segments;
  explicit Fixture(const std::filesystem::path &checkpoint_tiles = {}) {
    if (!checkpoint_tiles.empty()) {
      load_checkpoint_tiles(checkpoint_tiles);
      build(true);
      return;
    }
    for (unsigned t = 0; t < T; ++t)
      for (unsigned c = 0; c < H; ++c)
        x[t * H + c] = bf(float(int((t * 11 + c * 5) % 23) - 11) / 32);
    for (unsigned t = 0; t < T; ++t) {
      x[t * H] = bf((t % 2 ? -1.f : 1.f) * (0.25f + t / 32.f));
      x[t * H + 1] = bf((t % 3 ? -1.f : 1.f) * 0.1875f);
      x[t * H + 31] = 1.f;
    }
    for (unsigned e = 0; e < E; ++e) {
      router[31 * H + e] = 0.5f;
      router[(e / 2) * H + e] = (e % 2 ? -1.f : 1.f) * 0.25f;
    }
    for (unsigned e = 0; e < E; ++e)
      for (unsigned projection = 0; projection < 3; ++projection)
        for (unsigned r = 0; r < H; ++r)
          for (unsigned c = 0; c < H; ++c) {
            const float diagonal = projection == 0   ? 0.5f + e / 8.f
                                   : projection == 1 ? 0.75f + e / 16.f
                                                     : 0.5f + e / 16.f;
            weights[e][projection][r * H + c] = bf(
                (r == c ? diagonal : 0.f) +
                float(int((r * 3 + c * 5 + e + projection) % 7) - 3) / 128.f);
          }
    build(false);
  }
  void load_checkpoint_tiles(const std::filesystem::path &path) {
    std::ifstream source(path, std::ios::binary);
    if (!source)
      throw std::runtime_error("cannot open checkpoint tiles");
    const auto read = [&] {
      std::array<unsigned char, 2> bytes{};
      source.read(reinterpret_cast<char *>(bytes.data()), bytes.size());
      if (!source)
        throw std::runtime_error("truncated checkpoint tile payload");
      return Bf16::from_bits(std::uint16_t(bytes[0] | (std::uint16_t(bytes[1]) << 8))).to_float();
    };
    for (auto &value : x) value = read();
    for (unsigned expert = 0; expert < E; ++expert)
      for (unsigned hidden = 0; hidden < H; ++hidden)
        router[hidden * H + expert] = read();
    for (auto &expert : weights)
      for (auto &projection : expert)
        for (unsigned output = 0; output < H; ++output)
          for (unsigned input = 0; input < H; ++input)
            projection[input * H + output] = read();
    if (source.peek() != std::char_traits<char>::eof())
      throw std::runtime_error("extra data in checkpoint tile payload");
  }
  void build(bool use_vxm_topk) {
    auto tile = ftlpu::compiler::native::build_moe_tile_program({T, E, K, use_vxm_topk});
    program = std::move(tile.program);
    segments = std::move(tile.segments);
  }
  void initialize(C2cDmaSystem &system) {
    auto &chip = system.chip();
    for (unsigned t = 0; t < T; ++t)
      for (unsigned c = 0; c < H; ++c) {
        const auto bits = Bf16::from_float(x[t * H + c]).bits();
        put(chip, input, t, c, bits);
        put(chip, router_input, t, c, bits);
      }
#if __has_include("ftlpu/sxm/native_packet.hpp")
    rt::stage_native_router(system, [&](unsigned n, unsigned k) {
      return Bf16::from_float(router[k * H + n]).bits();
    });
    for (unsigned index = 0; index < segments.size(); ++index)
      rt::stage_native_expert_segment(system, segments[index], index % rt::kMoeTileSegments,
          [&](unsigned projection, unsigned n, unsigned k) {
            return Bf16::from_float(weights[index / rt::kMoeTileSegments][projection][k * H + n]).bits();
          });
#else
    for (unsigned r = 0; r < H; ++r)
      for (unsigned c = 0; c < H; ++c) {
        const auto bits = Bf16::from_float(router[r * H + c]).bits();
        for (unsigned p = 0; p < 2; ++p) {
          const auto s = (c % 8) * 2 + p;
          chip.mem_array(Hemisphere::West)
              .set_sram_byte(s, s >= 4 && s < 8 ? 0 : 1, 128 + c / 8, r,
                             static_cast<std::uint8_t>(bits >> (8 * p)));
        }
      }
    for (unsigned index = 0; index < segments.size(); ++index) {
      const auto &segment = segments[index];
      const unsigned expert = index / 20, slice = index % 20;
      for (unsigned row = 0; row < segment.vector_count; ++row) {
        C2cVector vector{};
        if (slice < 16)
          for (unsigned r = 0; r < H; ++r) {
            const auto projection = row / 4, column = (row % 4) * 8 + slice / 2;
            const auto bits =
                Bf16::from_float(weights[expert][projection][r * H + column])
                    .bits();
            vector.payload[r / hw::kLanesPerTile][r % hw::kLanesPerTile] =
                static_cast<std::uint8_t>(bits >> (8 * (slice % 2)));
          }
        system.ddr4().initialize_vector(
            segment.ddr_address + row * hw::kPhysicalVectorBytes, vector);
      }
    }
#endif
  }
};
std::array<float, H> dot(const std::array<float, H> &x, const Matrix &w,
                         bool cast) {
  std::array<float, H> y{};
  for (unsigned c = 0; c < H; ++c) {
    float sum = 0;
    for (unsigned r = 0; r < H; ++r)
      sum += x[r] * w[r * H + c];
    y[c] = cast ? bf(sum) : sum;
  }
  return y;
}
#if !__has_include("ftlpu/sxm/native_packet.hpp")
VxmSpecialAlu reference_lut() {
  VxmSpecialAlu alu;
  constexpr float ln2 = 0.6931471805599453f;
  const auto make = [&](auto opcode, float begin, float step, auto fn) {
    std::vector<VxmLutEntry> entries;
    for (unsigned i = 0; i < 256; ++i) {
      const float x = begin + i * step;
      const float y = fn(x);
      entries.push_back(VxmLutEntry::from_float((fn(x + step) - y) / step, y));
    }
    alu.configure_lut(opcode, {begin, step}, std::move(entries));
  };
  make(VxmSpecialAluOpcode::Exp, -ln2 / 2, ln2 / 256,
       [](float x) { return std::exp(x); });
  make(VxmSpecialAluOpcode::Reciprocal, 1, 1.f / 256,
       [](float x) { return 1.f / x; });
  return alu;
}
#endif
struct Reference {
  std::array<float, T * H> quantized{}, mathematical{};
  std::array<std::array<unsigned, K>, T> experts{};
  std::array<float, T * K> route_weights{};
  std::array<unsigned, E> counts{};
};
Reference reference(const Fixture &f, const TspSliceSystem &chip) {
  Reference result;
#if __has_include("ftlpu/sxm/native_packet.hpp")
  // Evaluate the scalar reference against the configured 64-entry banks.
  // Keep the mathematical comparison below independent of the device LUT.
  const auto &lut = chip.vxm_unit().native_tile(0).lane_luts(0);
  const auto sigmoid_of = [&](float gate) {
    bool fault = false;
    const auto exp = rtl::VxmArithmetic::exp(
        rtl::Format::Fp32, std::bit_cast<std::uint32_t>(-gate), lut[0], fault);
    const auto sum = 1.f + std::bit_cast<float>(exp);
    const auto bits = rtl::VxmArithmetic::reciprocal_or_rsqrt(
        false, rtl::Format::Fp32, std::bit_cast<std::uint32_t>(sum), lut[1], fault);
    check(!fault, "native sigmoid LUT fault");
    return std::bit_cast<float>(bits);
  };
#else
  (void)chip;
  auto lut = reference_lut();
  const auto sigmoid_of = [&](float gate) {
    return lut.execute(VxmSpecialAluOpcode::Reciprocal,
                       1.f + lut.execute(VxmSpecialAluOpcode::Exp, -gate));
  };
#endif
  for (unsigned t = 0; t < T; ++t) {
    std::array<float, H> x;
    std::copy_n(f.x.begin() + t * H, H, x.begin());
    const auto score = dot(x, f.router, false);
    std::array<unsigned, E> order;
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](auto a, auto b) {
      return score[a] == score[b] ? a < b : score[a] > score[b];
    });
    for (unsigned slot = 0; slot < K; ++slot) {
      const auto e = order[slot];
      result.experts[t][slot] = e;
      result.route_weights[t * K + slot] = score[e];
      ++result.counts[e];
      const auto g = dot(x, f.weights[e][0], true),
                 u = dot(x, f.weights[e][1], true);
      auto hidden = g;
      for (unsigned c = 0; c < H; ++c) {
        const float sigmoid = sigmoid_of(g[c]);
        hidden[c] = bf((sigmoid * g[c]) * u[c]);
      }
      const auto y = dot(hidden, f.weights[e][2], true);
      const auto exact_g = dot(x, f.weights[e][0], false),
                 exact_u = dot(x, f.weights[e][1], false);
      auto exact_hidden = exact_g;
      for (unsigned c = 0; c < H; ++c)
        exact_hidden[c] =
            (exact_g[c] / (1.f + std::exp(-exact_g[c]))) * exact_u[c];
      const auto exact_y = dot(exact_hidden, f.weights[e][2], false);
      for (unsigned c = 0; c < H; ++c) {
        result.quantized[t * H + c] += score[e] * y[c];
        result.mathematical[t * H + c] += score[e] * exact_y[c];
      }
    }
    for (unsigned c = 0; c < H; ++c)
      result.quantized[t * H + c] = bf(result.quantized[t * H + c]);
  }
  return result;
}
void observed_trace(rt::CModelRuntime &runtime, TspSliceSystem &chip,
                    std::uint64_t cycle) {
  const auto record = [&](std::string resource, std::string detail) {
    runtime.record_execution_trace_interval(
        cycle, cycle + 1, std::move(resource), std::move(detail));
  };
  if (!chip.expert_tasks().idle())
    record("MoE.Dispatch",
           "device task traversal / Gather / weights / expert; source=runtime");
  if (!chip.routing_combine().idle())
    record("MoE.Combine", "inverse index / Gather / VXM FP32 accumulate / MEM "
                          "commit; source=runtime");
  for (unsigned side = 0; side < 2; ++side)
    for (const auto &trace : chip.mem_array(static_cast<Hemisphere>(side))
                                 .executed_instructions()) {
      if (trace.instruction.routing_owner == ExpertWeightLoader::owner)
        record("MoE.WeightWrite",
               std::string(side ? "W" : "E") +
                   " slice=" + std::to_string(trace.mem_slice) +
                   " bank=" + std::to_string(trace.bank) +
                   " tile=" + std::to_string(trace.tile) + " source=runtime");
    }
#if __has_include("ftlpu/sxm/native_packet.hpp")
  if (!chip.vxm_unit().idle())
    record("VXM.Native", "native VXM active; source=runtime");
#else
  const auto &lane = chip.vxm_unit().superlane(0).lane(0);
  for (unsigned stage = 0; stage < 8; ++stage)
    if (lane.last_trace()[stage].state == VxmLaneAluTraceState::Executed)
      record("VXM.Datapath.C" + std::to_string(stage),
             "actual lane=0 tile=0 source=runtime");
#endif
}
} // namespace
int main(int argc, char **argv) try {
  const std::filesystem::path out = argc > 1 ? argv[1] : "moe_ffn_demo_output";
  const std::filesystem::path checkpoint_tiles = argc > 2 ? argv[2] : "";
  const std::string_view mode = argc > 3 ? argv[3] : "serial";
  const bool double_buffered = mode == "double-buffered";
  const bool overlap = mode == "overlap" || double_buffered;
  if (argc > 4 || (!overlap && mode != "serial"))
    throw std::invalid_argument("usage: moe_ffn_demo [output [checkpoint_tiles [serial|overlap|double-buffered]]]");
  std::filesystem::create_directories(out);
  Fixture fixture(checkpoint_tiles);
  rt::write_binary_program(fixture.program, out / "program.ftlpu");
  auto program = rt::read_binary_program(out / "program.ftlpu");
  SystemHardwareConfiguration config;
  config.routing.enabled = true;
  auto system = std::make_unique<C2cDmaSystem>(
      Ddr4Config{}, hw::config::kDmaFifoDepthVectors, config);
  fixture.initialize(*system);
  auto &chip = system->chip();
  rt::CModelRuntime runtime(*system);
  runtime.enable_execution_trace();
  runtime.enable_mem_execution_trace();
  runtime.stream_mem_execution_trace_csv(out / "runtime.mem.csv");
  runtime.load_timed(program);
  const auto golden = reference(fixture, chip);
  chip.expert_tasks().set_input_weight_overlap(overlap);
  chip.expert_weights().set_double_buffered(double_buffered);
  // The SwiGLU chain writes East. The final BF16 result goes West.
  chip.configure_vxm_output_block_destination(3, Hemisphere::East);
  MoeCycleTrace instructions(out / "instructions.cycles.csv", program);
  instructions.enable(*system);
  struct ObservedRoute {
    RoutingOpcode opcode;
    std::uint64_t start, end;
  };
  std::vector<ObservedRoute> observed_routes;
  std::size_t route_sequence = 0;
  for (unsigned n = 0; n < 300000 && !runtime.kernel_done(); ++n) {
    runtime.run_until_complete(1);
    instructions.sample(*system, runtime.native_issues());
    observed_trace(runtime, chip, system->cycle() - 1);
    if (chip.routing().busy() && !chip.routing().trace().empty()) {
      if (route_sequence != chip.routing().trace().size()) {
        route_sequence = chip.routing().trace().size();
        observed_routes.push_back({chip.routing().trace().back().opcode,
                                   system->cycle() - 1, system->cycle()});
      } else
        observed_routes.back().end = system->cycle();
    }
  }
  check(runtime.kernel_done() && runtime.can_load_program(),
        "MoE device pipeline timeout");
  std::ofstream tasks(out / "expert_tasks.csv"),
      operations(out / "rcu_operations.csv");
  tasks << "task,expert,rows,row_offset,assignment_base,start,end,weight_buffer\n";
  operations << "opcode,start,end\n";
  const auto &load_stats = runtime.program_load_statistics();
  if (load_stats.request_accepted && load_stats.program_start)
    runtime.record_execution_trace_interval(
        *load_stats.request_accepted, *load_stats.program_start,
        "MoE.ProgramLoad",
        "actual timed instruction and descriptor DMA; inputs already resident; "
        "source=runtime");
  // RCU internal clock is held during timed program load. Capture operations
  // in the same physical clock domain as DMA, MEM and the task-local epochs.
  for (const auto &operation : observed_routes) {
    operations << routing_opcode_name(operation.opcode) << ','
               << operation.start << ',' << operation.end << '\n';
    runtime.record_execution_trace_interval(
        operation.start, operation.end,
        operation.opcode == RoutingOpcode::Address
            ? "MoE.InputGather"
            : "MoE.Router." +
                  std::string(routing_opcode_name(operation.opcode)),
        "source=runtime actual RCU state interval");
  }
  for (const auto &task : chip.expert_macros().trace())
    tasks << task.task.identity.task_id << ',' << task.task.expert_id << ','
          << task.task.valid_rows << ',' << task.task.row_offset << ','
          << task.task.assignment_base << ',' << task.start_cycle << ','
          << task.finish_cycle + 1 << ',' << task.weight_buffer << '\n';
  for (const auto &task : chip.expert_macros().trace())
    runtime.record_execution_trace_interval(
        task.start_cycle, task.finish_cycle + 1,
        "MoE.Expert.E" + std::to_string(task.task.expert_id),
        "task=" + std::to_string(task.task.identity.task_id) +
            " rows=" + std::to_string(task.task.valid_rows) + " offset=" +
            std::to_string(task.task.row_offset) + " source=runtime");
  // Preserve the final drain after the last visible instruction.
  runtime.record_execution_trace_interval(0, system->cycle(), "Session.Invocation",
                                          "index=0 name=moe_ffn_demo");
  runtime.write_execution_trace_csv(out / "runtime.pipeline.csv");
  check(chip.routing().counts() ==
            std::vector<std::uint32_t>(golden.counts.begin(),
                                       golden.counts.end()),
        "device expert counts mismatch");
  for (unsigned t = 0; t < T; ++t)
    for (unsigned s = 0; s < K; ++s) {
      check(chip.routing().selected_experts()[t * K + s] ==
                golden.experts[t][s],
            "device Top-2 differs from router reference");
      check(chip.routing().selected_score_bits()[t * K + s] ==
                std::bit_cast<std::uint32_t>(golden.route_weights[t * K + s]),
            "FP32 router score mismatch");
    }
  std::ofstream values(out / "output.csv"),
      raw(out / "actual.bf16.bin", std::ios::binary),
      summary(out / "summary.json"), routes(out / "routing.csv");
  values << "token,feature,actual,reference_bf16_lut,reference_math\n";
  routes << "token,slot,expert,weight\n";
  double square = 0, scale = 0, math_square = 0, math_scale = 0;
  float maximum = 0;
  unsigned mismatches = 0;
  for (unsigned t = 0; t < T; ++t) {
    for (unsigned s = 0; s < K; ++s)
      routes << t << ',' << s << ','
             << chip.routing().selected_experts()[t * K + s] << ','
             << std::bit_cast<float>(
                    chip.routing().selected_score_bits()[t * K + s])
             << '\n';
    for (unsigned c = 0; c < H; ++c) {
      const auto bits =
          static_cast<std::uint16_t>(get(chip, fixture.output, t, c));
      const float actual = Bf16::from_bits(bits).to_float();
      const auto index = t * H + c;
      const float delta = actual - golden.quantized[index];
      maximum = std::max(maximum, std::fabs(delta));
      square += double(delta) * delta;
      scale += double(golden.quantized[index]) * golden.quantized[index];
      const float math_delta = actual - golden.mathematical[index];
      math_square += double(math_delta) * math_delta;
      math_scale +=
          double(golden.mathematical[index]) * golden.mathematical[index];
      mismatches += bits != Bf16::from_float(golden.quantized[index]).bits();
      raw.write(reinterpret_cast<const char *>(&bits), 2);
      values << t << ',' << c << ',' << std::setprecision(10) << actual << ','
             << golden.quantized[index] << ',' << golden.mathematical[index]
             << '\n';
    }
  }
  const auto rel = std::sqrt(square / std::max(scale, 1e-30));
  const auto weight_stats = chip.expert_weights().statistics();
  summary << "{\n  \"case\": \""
          << (checkpoint_tiles.empty() ? "constructed linear-router Top2 SwiGLU MoE"
                                       : "Qwen3-30B-A3B layer 0 BF16 weight tiles")
          << "\",\n  \"input_weight_overlap\": " << (overlap ? "true" : "false")
          << ",\n  \"weight_buffers\": " << (double_buffered ? 2 : 1)
          << ",\n  \"prefetches\": " << weight_stats.prefetches
          << ",\n  \"prefetch_hits\": " << weight_stats.prefetch_hits
          << ",\n  \"dma_segments\": " << weight_stats.dma_segments
          << ",\n  \"committed_weight_vectors\": " << weight_stats.committed_vectors
          << ",\n  \"topk_unit\": \"" << (checkpoint_tiles.empty() ? "RCU" : "VXM")
          << "\",\n  "
             "\"tokens\": 5, \"experts\": 4, \"top_k\": 2, \"hidden\": 32, "
             "\"intermediate\": 32,\n  \"router_weights\": \"selected "
             "FP32 logits; no softmax or renormalization\",\n  "
             "\"expert_dtype\": \"BF16 storage; VXM FP32 basic ALUs "
             "and LUT special functions\",\n  \"physical_cycles\": "
          << system->cycle()
          << ",\n  \"expert_tasks\": " << chip.expert_macros().trace().size()
          << ",\n  \"max_abs_error_vs_bf16_lut\": " << maximum
          << ",\n  \"relative_l2_vs_bf16_lut\": " << rel
          << ",\n  \"bit_mismatches\": " << mismatches
          << ",\n  \"relative_l2_vs_mathematical\": "
          << std::sqrt(math_square / std::max(math_scale, 1e-30))
          << ",\n  \"counts\": [";
  for (unsigned e = 0; e < E; ++e)
    summary << (e ? ", " : "") << golden.counts[e];
  summary << "],\n  \"status\": \"" << (mismatches == 0 ? "passed" : "failed")
          << "\"\n}\n";
  summary.flush();
  check(mismatches == 0, "MoE numeric reference failed; see output.csv");
  std::cout << "MoE SwiGLU T=" << T << " E=" << E << " K=" << K << " H=F=" << H
            << " tasks=" << chip.expert_macros().trace().size()
            << " cycles=" << system->cycle() << " max_abs=" << maximum
            << " relative_l2=" << rel << " bit_mismatches=" << mismatches
            << "\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << "moe_ffn_demo: " << e.what() << '\n';
  return 1;
}
