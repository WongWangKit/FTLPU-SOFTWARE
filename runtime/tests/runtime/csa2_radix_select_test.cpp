#include "csa2_bucket_profile.hpp"
#include "ftlpu/software/runtime/cmodel_runtime.hpp"
#include "ftlpu/software/runtime/imem_capacity.hpp"
#include "ftlpu/compiler/Native/radix_select_program.hpp"

#include <bit>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <string_view>

using namespace ftlpu;
namespace rt = ftlpu::software::runtime;
namespace r = ftlpu::compiler::native::radix_select;
namespace v = rt::vxm512;
using r::U;

namespace {

class Device {
public:
  csa2_test::BucketProfile bucket_profile;

private:
  std::unique_ptr<TspSliceSystem> chip = std::make_unique<TspSliceSystem>();
  rt::CModelRuntime runtime{*chip, [this](auto sinks) {
                              sinks.capture_mem_trace = bucket_profile.active();
                              chip->tick(sinks);
                              if (bucket_profile.active())
                                bucket_profile.observe(*chip);
                            }};

public:
  std::uint64_t peak_imem_bits{};
  std::uint64_t run(const rt::BinaryProgram &p, bool arithmetic = false) {
    const auto capacity = rt::analyze_physical_imem(p);
    if (!capacity.fits() || capacity.macro_context_overflow_queues)
      throw std::runtime_error("instruction storage overflow");
    peak_imem_bits = std::max(peak_imem_bits, capacity.used_bits);
    runtime.load(p);
    if (arithmetic)
      for (U group = 0; group < 16; ++group)
        chip->configure_vxm_input_group_source(
            group, group < 8 ? Hemisphere::West : Hemisphere::East);
    const auto start = chip->cycle();
    if (!runtime.run_until_complete(p.max_cycle + 1000))
      throw std::runtime_error("program failed to drain");
    return chip->cycle() - start;
  }
  std::uint64_t run_bucket_page(const rt::BinaryProgram &p, bool arithmetic,
                                r::device_bucket::SelectPhase phase) {
    if (!bucket_profile.enabled)
      return run(p, arithmetic);
    bucket_profile.begin(phase, arithmetic);
    const auto cycles = run(p, arithmetic);
    bucket_profile.finish(cycles);
    return cycles;
  }
  void write(U group, U row, U lane, U bits) {
    auto planes = v::planes(group, row);
    for (U b = 0; b < 4; ++b)
      chip->mem_array(Hemisphere::West)
          .set_sram_byte(planes[b].slice, planes[b].bank, row, lane,
                         static_cast<std::uint8_t>(bits >> (8 * b)));
  }
  U byte(U group, U row, U lane, U offset = 0) const {
    const auto plane = v::planes(group, row)[offset];
    return chip->mem_array(Hemisphere::West)
        .sram_byte(plane.slice, plane.bank, row, lane);
  }
  U read(U group, U row, U lane) const {
    U result = 0;
    for (U b = 0; b < 4; ++b)
      result |= byte(group, row, lane, b) << (8 * b);
    return result;
  }
  void fill(U group, U row, U bits) {
    for (U lane = 0; lane < r::lanes; ++lane)
      write(group, row, lane, bits);
  }
};

std::vector<float> make_scores(U n, std::string_view fixture) {
  std::mt19937 generator(51219);
  std::vector<float> scores(n);
  for (U i = 0; i < n; ++i) {
    const U raw = generator();
    if (fixture == "ties")
      scores[i] = float(int(raw % 9) - 4);
    else if (fixture == "equal")
      scores[i] = -INFINITY;
    else if (fixture == "signed-zero")
      scores[i] = (i % 3 == 0) ? 0.0f : (i % 3 == 1) ? -0.0f : -r::unit;
    else if (fixture == "random") {
      scores[i] = std::bit_cast<float>(raw);
      if (std::isnan(scores[i]))
        scores[i] = 0;
    } else
      throw std::invalid_argument("unknown fixture");
  }
  if (fixture == "random") {
    const std::array edge = {0.f, -0.f, INFINITY, -INFINITY, r::unit, r::unit};
    std::copy(edge.begin(), edge.end(), scores.begin());
  }
  return scores;
}

void verify_packing(Device &device) {
  constexpr U source_count = 128;
  constexpr U output_count = 73;
  std::array<U, source_count> payload{};
  std::vector<U> selected;
  for (U position = 0; position < source_count; ++position) {
    // Distinct byte values let this catch either pair, lane, or tile errors.
    payload[position] = position * 0x0103070bu + 0x9a2154ebu;
    device.write(r::dense_score, position / r::lanes, position % r::lanes,
                 payload[position]);
    if ((position * 3) % 127 < output_count && position != 127)
      selected.push_back(position);
  }
  const auto cycles =
      r::copy_packed_scores(device, selected, r::dense_score, r::packed_scores);
  if (selected.size() != output_count)
    throw std::logic_error("unexpected packing fixture length");
  for (U i = 0; i < output_count; ++i)
    if (device.read(r::packed_scores, i / r::lanes, i % r::lanes) !=
        payload[selected[i]])
      throw std::runtime_error("packed score mismatch at position " +
                               std::to_string(i));
  std::cout << "checked " << output_count << " packed FP32 words in " << cycles
            << " cycles\n";
}

void verify_fifo_buckets(Device &device) {
  namespace bucket = r::device_bucket;
  constexpr U rows = 7, base = 43;
  const auto element = [](U row, U lane) { return 0x1200 + row * 61 + lane; };
  for (U row = 0; row < rows; ++row)
    for (U lane = 0; lane < r::lanes; ++lane)
      device.write(r::count, base + row, lane, element(row, lane));
  auto cycles = device.run(bucket::transpose_counts(r::count, base, rows));
  for (U column = 0; column < r::lanes; ++column)
    for (U lane = 0; lane < r::lanes; ++lane) {
      const auto group = bucket::transposed[column / hw::kLanesPerTile];
      const auto row = bucket::scratch + column % hw::kLanesPerTile;
      if (device.read(group, row, lane) != (lane < rows ? element(lane, column) : 0))
        throw std::runtime_error("FIFO histogram routing mismatch");
    }
  const std::array outputs{bucket::TileOutput{1, bucket::before, base},
                           bucket::TileOutput{7, bucket::through, base + 1}};
  for (bool broadcast : {false, true}) {
    cycles += device.run(bucket::route_tile0(r::count, base, broadcast ? 1 : rows,
                                             broadcast, outputs));
    for (auto [column, group, row] : outputs)
      for (U lane = 0; lane < r::lanes; ++lane) {
        const auto expected = lane < (broadcast ? hw::kLanesPerTile : rows)
                                  ? element(broadcast ? 0 : lane, column) : 0;
        if (device.read(group, row, lane) != expected)
          throw std::runtime_error("FIFO bucket boundary mismatch");
      }
  }
  std::cout << "checked FIFO histogram and bucket routing in " << cycles << " cycles\n";
}
} // namespace

int main(int argc, char **argv) try {
  const U bits = argc > 1 ? std::stoul(argv[1]) : 4;
  const std::string mode = argc > 2 ? argv[2] : "histogram";
  const U n = argc > 3 ? std::stoul(argv[3]) : 1024;
  const std::string fixture =
      argc > 4 ? argv[4] : (mode == "histogram" ? "uniform" : "random");
  if ((bits != 4 && bits != 8) || n < 128 || n > 16384 || n % 128)
    throw std::invalid_argument(
        "expected 4|8 histogram|select|compact|pack n fixture; n "
        "must be a multiple of 128 up to 16384");
  Device device;
  if (mode == "pack") {
    verify_packing(device);
    verify_fifo_buckets(device);
    return 0;
  }
  r::RadixRun run(device, n, bits);
  if (mode == "compare") {
    // Each flag is the exact integer bit pattern 0 or 1. Exercise strict
    // comparisons where a floating-point subtraction alone would be NaN.
    const auto largest = std::numeric_limits<float>::max();
    const std::array values{-INFINITY, -largest, -1.f, -r::unit, -0.f, 0.f,
                            r::unit, 1.f, largest, INFINITY};
    for (U i = 0; i < n; ++i)
      device.write(r::dense_score, i / r::lanes, i % r::lanes,
                   std::bit_cast<U>(values[i % values.size()]));
    for (const auto threshold : values) {
      const U bits = std::bit_cast<U>(threshold);
      run.compare_range(bits, bits);
      for (U i = 0; i < n; ++i) {
        const auto value = values[i % values.size()];
        if (device.read(v::less, i / r::lanes, i % r::lanes) != U(value < threshold) ||
            device.read(v::greater, i / r::lanes, i % r::lanes) != U(value > threshold))
          throw std::runtime_error("strict FP32 comparison mismatch at threshold bits " +
                                   std::to_string(bits) + " lane " + std::to_string(i));
      }
    }
    return 0;
  }
  const U bins = 1u << bits;
  // Count every touched physical SRAM row. Input bytes and FP32 zero padding
  // occupy four planes; eligibility occupies another four.
  const auto histogram_sram = r::histogram_sram_bytes(n, bits);
  if (mode == "histogram") {
    if (fixture != "uniform" && fixture != "single")
      throw std::invalid_argument("unknown histogram fixture");
    for (U row = 0; row < n / r::lanes; ++row)
      device.fill(r::active, row, 0x80000001u);
    std::vector<U> reference(bins);
    for (U i = 0; i < n; ++i) {
      const U value = fixture == "uniform" ? i % 256 : 29;
      run.device.write(v::dense_score, i / r::lanes, i % r::lanes, value << 24);
      ++reference[value >> (8 - bits)];
    }
    const auto counts = run.histogram(32 - bits, 0, n, r::active);
    if (counts != reference)
      throw std::runtime_error("histogram did not match reference");
    std::cout << "{\"mode\":\"histogram\",\"bits\":" << bits << ",\"n\":" << n
              << ",\"fixture\":\"" << fixture
              << "\",\"cycles\":" << run.histogram_cycles
              << ",\"data_sram_bytes\":" << histogram_sram
              << ",\"peak_page_imem_bits\":" << run.device.peak_imem_bits
              << "}\n";
    return 0;
  }
  const bool adjacent = mode == "compact-adjacent";
  const bool on_chip = mode == "compact-device" || adjacent;
  const bool compact = mode == "compact" || on_chip;
  bool verify_rounds = false;
  std::optional<U> pack_limit;
  for (int i = 5; i < argc; ++i) {
    const std::string_view option = argv[i];
    if (option == "verify")
      verify_rounds = true;
    else if (option == "profile")
      device.bucket_profile.enabled = true;
    else if (option.starts_with("defer="))
      pack_limit = csa2_test::parse_pack_limit(option);
    else
      throw std::invalid_argument(
          "expected verify, profile or defer=<pack limit>");
  }
  if (mode != "select" && !compact)
    throw std::invalid_argument("unknown mode");
  const U k = std::min(512u, n);
  const auto scores = make_scores(n, fixture);
  for (U i = 0; i < n; ++i) {
    run.device.write(v::dense_score, i / r::lanes, i % r::lanes,
                     std::bit_cast<U>(scores[i]));
    run.device.write(v::dense_id, i / r::lanes, i % r::lanes, i);
  }
  const U cutoff = run.threshold(k, compact, on_chip,
                                 verify_rounds ? std::span<const float>(scores)
                                               : std::span<const float>{},
                                 adjacent, pack_limit);
  const auto observed = run.collect(cutoff, k);
  std::vector<U> reference(n);
  std::iota(reference.begin(), reference.end(), 0u);
  std::sort(reference.begin(), reference.end(), [&](U a, U b) {
    return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
  });
  if (std::bit_cast<float>(cutoff) != scores[reference[k - 1]])
    throw std::runtime_error("cutoff mismatch");
  reference.resize(k);
  std::sort(reference.begin(), reference.end());
  for (U i = 0; i < k; ++i)
    if (reference[i] != observed[i])
      throw std::runtime_error("wrong index at " + std::to_string(i) + ": " +
                               std::to_string(observed[i]) + " vs " +
                               std::to_string(reference[i]));
  const auto baseline_sram = r::select_sram_bytes(n, k, bits);
  const auto data_sram =
      compact
          ? baseline_sram - 4 * n +
                4 * r::lanes *
                    (r::pack_batch + run.packed_rows[0] + run.packed_rows[1])
          : baseline_sram;
  // The first deferred mask uses the sign-mask arena reserved by baseline_sram.
  const auto extra_mask_sram = run.deferred_rounds.size() > 1 ? 4 * n : 0;
  std::cout << "{\"mode\":\"" << mode << "\",\"n\":" << n
            << ",\"bits\":" << bits << ",\"fixture\":\"" << fixture
            << "\",\"checked_ids\":" << k
            << ",\"histogram_cycles\":" << run.histogram_cycles
            << ",\"prefix_cycles\":" << run.prefix_cycles
            << ",\"boundary_cycles\":" << run.boundary_cycles
            << ",\"compaction_cycles\":" << run.compact_cycles
            << ",\"boundary_readback_bytes\":" << run.boundary_readback_bytes
            << ",\"filter_cycles\":" << run.filter_cycles
            << ",\"collect_cycles\":" << run.collect_cycles << ",\"cycles\":"
            << run.histogram_cycles + run.prefix_cycles + run.boundary_cycles +
                   run.compact_cycles + run.filter_cycles + run.collect_cycles +
                   run.count_reduce_cycles + run.bucket_select_cycles +
                   run.deferred_mask_cycles
            << ",\"count_reduce_cycles\":" << run.count_reduce_cycles
            << ",\"bucket_select_cycles\":" << run.bucket_select_cycles
            << ",\"bucket_record_readback_bytes\":"
            << run.bucket_record_readback_bytes
            << ",\"diagnostic_readback_bytes\":"
            << run.diagnostic_readback_bytes
            << ",\"verified_rounds\":" << run.verified_rounds
            << ",\"data_sram_bytes\":"
            << data_sram + extra_mask_sram +
                   (adjacent ? r::device_bucket::adjacent_scratch_bytes
                             : (on_chip ? r::device_bucket::scratch_bytes : 0))
            << ",\"peak_page_imem_bits\":" << run.device.peak_imem_bits
            << ",\"active_counts\":[";
  for (U i = 0; i < run.active_counts.size(); ++i)
    std::cout << (i ? "," : "") << run.active_counts[i];
  std::cout << "],\"histogram_rows_per_boundary\":[";
  for (U i = 0; i < run.histogram_rows.size(); ++i)
    std::cout << (i ? "," : "") << run.histogram_rows[i];
  std::cout << "],\"round_choices\":[";
  for (U i = 0; i < run.round_choices.size(); ++i) {
    const auto choice = run.round_choices[i];
    std::cout << (i ? "," : "") << '[' << choice.digit << ',' << choice.rank
              << ',' << choice.eligible << ']';
  }
  std::cout << ']';
  csa2_test::print_packing_profile(std::cout, run, pack_limit);
  device.bucket_profile.print(std::cout, run.bucket_select_cycles);
  std::cout << ",\"indices\":[";
  for (U i = 0; i < k; ++i)
    std::cout << (i ? "," : "") << observed[i];
  std::cout << "]}\n";
} catch (const std::exception &error) {
  std::cerr << error.what() << "\n";
  return 1;
}
