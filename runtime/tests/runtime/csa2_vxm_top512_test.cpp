#include "ftlpu/software/runtime/cmodel_runtime.hpp"
#include "ftlpu/software/runtime/imem_capacity.hpp"
#include "ftlpu/software/runtime/vxm_top512_program.hpp"
#include <bit>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <set>

using namespace ftlpu;
namespace rt = ftlpu::software::runtime;
namespace v = rt::vxm512;
using v::U;
class Device {
  std::unique_ptr<TspSliceSystem> chip = std::make_unique<TspSliceSystem>();
  rt::CModelRuntime rt_{*chip};

public:
  std::uint64_t pages{};
  std::uint64_t run(const rt::BinaryProgram &p) {
    rt_.load(p);
    const auto start = chip->cycle();
    if (!rt_.run_until_complete(p.max_cycle + 1000))
      throw std::runtime_error("device did not drain");
    ++pages;
    return chip->cycle() - start;
  }
  void write(v::Planes p, U lane, U x) {
    for (U b = 0; b < 4; ++b)
      chip->mem_array(Hemisphere::West)
          .set_sram_byte(p[b].slice, p[b].bank, p[b].base_row, lane,
                         static_cast<std::uint8_t>(x >> (8 * b)));
  }
  U read(v::Planes p, U lane = 0) {
    U x = 0;
    for (U b = 0; b < 4; ++b)
      x |= U(chip->mem_array(Hemisphere::West)
                 .sram_byte(p[b].slice, p[b].bank, p[b].base_row, lane))
           << (8 * b);
    return x;
  }
};
// Independent footprint check: enumerate the native MEM macro address
// progressions, then count distinct physical (queue,row) pairs. Include
// caller initialization even when a later page only reads a subset.
static void audit_layout(U n, U rounds) {
  using RowMap = std::bitset<hw::kSramDepthRows>;
  std::vector<RowMap> touched(hw::kHemispheres * hw::kMemSliceColumns *
                              hw::kMemBanksPerSlice);
  std::set<std::array<std::int64_t, 6>> seen;
  auto mark = [&](v::Planes planes, U count) {
    for (const auto &p : planes)
      for (U r = 0; r < count; ++r)
        touched[v::queue(p)].set(p.base_row + r);
  };
  mark(v::planes(v::dense_id), n / 32);
  mark(v::planes(v::dense_score), n / 32);
  mark(v::planes(v::zero_group), 1);
  for (U j = 0; j < 8; ++j) {
    mark(v::planes(j, v::key_constant_row(n)), 1);
    mark(v::planes(j, n / 8), n / 8);
  }
  std::uint64_t peak_imem_bits = 0, pages = 0;
  v::program(n, rounds, [&](const rt::BinaryProgram &page, v::Phase, U) {
    auto report = rt::analyze_physical_imem(page);
    if (!report.fits() || report.macro_context_overflow_queues)
      throw std::runtime_error("local instruction storage overflow");
    ++pages;
    peak_imem_bits = std::max(peak_imem_bits, report.used_bits);
    for (const auto &q : page.queues)
      if (q.kind == rt::QueueKind::Mem)
        for (const auto &command : q.commands) {
          const auto s = rt::decode_macro_schedule_command(command);
          const auto op = isa::decode_mem_instruction(
              std::uint64_t(command.words[1]) << 32 | command.words[0]);
          const std::int64_t base = op.address;
          if (!seen.insert({std::int64_t(q.index), base, std::int64_t(s.inner_count),
                            s.inner_stride, std::int64_t(s.outer_count),
                            s.outer_stride})
                   .second)
            continue;
          for (std::int64_t o = 0; o < std::int64_t(s.outer_count); ++o)
            for (std::int64_t i = 0; i < std::int64_t(s.inner_count); ++i)
              touched.at(q.index).set(base + o * s.outer_stride +
                                      i * s.inner_stride);
        }
  });
  std::uint64_t bytes = 0;
  for (const auto &bank : touched)
    bytes += bank.count() * hw::kPhysicalVectorBytes;
  if (rounds > 1 && bytes != v::data_sram_bytes(n, rounds))
    throw std::runtime_error("physical SRAM rows disagree: " +
                             std::to_string(bytes));
  std::cout << "{\"mode\":\"layout\",\"n\":" << n << ",\"pages\":" << pages
            << ",\"data_sram_bytes\":" << bytes
            << ",\"peak_page_imem_bits\":" << peak_imem_bits << "}\n";
}
int main(int argc, char **argv) try {
  const U n = argc > 1 ? std::stoul(argv[1]) : 16384,
          rounds = argc > 2 ? std::stoul(argv[2]) : 32;
  const std::string fixture = argc > 3 ? argv[3] : "random";
  if (n < 128 || n > 16384 || n % 128 || !std::has_single_bit(rounds) ||
      rounds > 32 || rounds * 16 > n)
    throw std::invalid_argument("invalid shape");
  if (fixture == "layout") {
    audit_layout(n, rounds);
    return 0;
  }
  Device d;
  std::mt19937 rng(51219);
  std::vector<float> scores(n);
  for (U i = 0; i < n; ++i) {
    U bits = rng();
    float x = std::bit_cast<float>(bits);
    if (std::isnan(x))
      x = 0.f;
    if (fixture == "random") {
      if (i < 6) {
        const float edge[] = {0.f,
                              -0.f,
                              INFINITY,
                              -INFINITY,
                              std::numeric_limits<float>::denorm_min(),
                              std::numeric_limits<float>::denorm_min()};
        x = edge[i];
      }
    } else if (fixture == "ties")
      x = float(int(bits % 9) - 4);
    else if (fixture == "equal")
      x = -INFINITY;
    else
      throw std::invalid_argument("unknown fixture");
    scores[i] = x;
    bits = std::bit_cast<U>(x);
    d.write(v::planes(v::dense_score, i / 32), i % 32, bits);
    d.write(v::planes(v::dense_id, i / 32), i % 32, i);
  }
  const U constant_row = v::key_constant_row(n);
  for (U j = 0; j < 8; ++j)
    for (U lane = 0; lane < 32; ++lane)
      d.write(v::planes(j, constant_row), lane, 0xbf000000);
  // SETUP: static zero mask padding and the zero-extension plane are part
  // of the caller-provided workspace. All dynamic writes follow on device.
  for (U j = 0; j < 8; ++j)
    for (U block = 0; block < n / 8; ++block)
      for (U lane = 0; lane < 32; ++lane)
        d.write(v::planes(j, n / 8 + block), lane, 0);
  for (U lane = 0; lane < 32; ++lane)
    d.write(v::planes(v::zero_group), lane, 0);
  std::vector<U> ref(n);
  std::iota(ref.begin(), ref.end(), 0u);
  std::sort(ref.begin(), ref.end(), [&](U a, U b) {
    return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
  });
  std::array<std::uint64_t, 5> elapsed{};
  auto ordered =
      v::program(n, rounds, [&](const auto &page, v::Phase phase, U round) {
        elapsed[static_cast<std::size_t>(phase)] += d.run(page);
        if (phase == v::Phase::Ranking) {
          for (U j = 0; j < v::ranks; ++j) {
            const U rank = round * v::ranks + j;
            const U actual = d.read(v::planes(v::index_group, rank));
            if (actual != ref[rank])
              throw std::runtime_error("rank " + std::to_string(rank) +
                                       " actual " + std::to_string(actual) +
                                       " expected " +
                                       std::to_string(ref[rank]));
          }
          std::cerr << "verified ranks through " << (round + 1) * v::ranks
                    << "\n";
        }
        if (phase == v::Phase::MaskPack && n <= 1024) {
          const U last = ref[(round + 1) * v::ranks - 1];
          for (U i = 0; i < n; ++i) {
            const bool expected = scores[i] < scores[last] ||
                                  (scores[i] == scores[last] && i > last);
            if (bool(d.read(v::planes(i % 8, n / 8 + i / 8))) != expected)
              throw std::runtime_error("bad mask at " + std::to_string(i));
          }
        }
      });
  const auto [input_cycles, rank_cycles, compare_cycles, pack_cycles,
              position_cycles] = elapsed;
  std::vector<U> ids;
  ref.resize(rounds * 16);
  std::sort(ref.begin(), ref.end());
  for (U i = 0; i < ref.size(); ++i) {
    const U actual = d.read(v::position_word(ordered[i / 8], i % 8));
    ids.push_back(actual);
    if (actual != ref[i])
      throw std::runtime_error("position " + std::to_string(i) + " got " +
                               std::to_string(actual) + " expected " +
                               std::to_string(ref[i]));
  }
  std::cout << "{\"n\":" << n << ",\"fixture\":\"" << fixture
            << "\",\"input_pack_cycles\":" << input_cycles
            << ",\"checked\":" << rounds * 16
            << ",\"rank_cycles\":" << rank_cycles
            << ",\"mask_compare_cycles\":" << compare_cycles
            << ",\"mask_pack_cycles\":" << pack_cycles
            << ",\"position_cycles\":" << position_cycles
            << ",\"pages\":" << d.pages
            << ",\"data_sram_bytes\":" << v::data_sram_bytes(n, rounds)
            << ",\"total_cycles\":"
            << input_cycles + rank_cycles + compare_cycles + pack_cycles +
                   position_cycles
            << ",\"indices\":[";
  for (U i = 0; i < ids.size(); ++i)
    std::cout << (i ? "," : "") << ids[i];
  std::cout << "]}\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << "\n";
  return 1;
}
