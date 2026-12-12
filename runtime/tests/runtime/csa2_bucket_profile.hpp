#pragma once

#include "ftlpu/software/runtime/radix_select_program.hpp"
#include "ftlpu/system/tsp_slice_system.hpp"

#include <charconv>
#include <optional>
#include <ostream>
#include <string_view>

namespace csa2_test {

class BucketProfile {
  using Phase =
      ftlpu::software::runtime::radix_select::device_bucket::SelectPhase;
  struct Stats {
    std::uint64_t pages{}, cycles{}, read_bytes{}, write_bytes{},
        write_cycles{};
    std::uint64_t first_mem_delay{}, drain_after_write{}, vxm_write_tail{};
  };
  static constexpr std::array names{
      "extract_boundaries", "pack_boundaries", "broadcast_sign_count",
      "prepare_rank",       "sign_boundaries", "compute_margins",
      "test_bucket",        "build_payload",   "route_payload",
      "sum_payload",        "write_record",    "prepare_direct_rank",
      "find_digit",         "pick_neighbors",  "build_direct_record"};
  static_assert(names.size() == static_cast<std::size_t>(Phase::Count));

  std::array<Stats, names.size()> stages_{};
  Stats *stage_{};
  std::optional<std::uint64_t> start_, first_mem_, last_write_,
      last_vxm_output_;
  bool arithmetic_{};

public:
  bool enabled{};
  bool active() const { return stage_ != nullptr; }

  void begin(Phase phase, bool arithmetic) {
    stage_ = &stages_.at(static_cast<std::size_t>(phase));
    arithmetic_ = arithmetic;
    start_.reset();
    first_mem_.reset();
    last_write_.reset();
    last_vxm_output_.reset();
  }

  void observe(const ftlpu::TspSliceSystem &chip) {
    using namespace ftlpu;
    const auto cycle = chip.cycle() - 1;
    if (!start_)
      start_ = cycle;
    for (auto side : {Hemisphere::East, Hemisphere::West}) {
      for (const auto &transfer : chip.mem_array(side).executed_transfers()) {
        if (!first_mem_)
          first_mem_ = cycle;
        if (transfer.kind ==
            MemArrayModel::MemTransfer::Kind::StoreStreamToSram) {
          stage_->write_bytes += transfer.bytes.size();
          if (last_write_ != cycle)
            ++stage_->write_cycles;
          last_write_ = cycle;
        } else {
          stage_->read_bytes += transfer.bytes.size();
        }
      }
    }
    if (arithmetic_)
      for (std::size_t tile = 0; tile < hw::kTileRows; ++tile)
#if __has_include("ftlpu/sxm/native_packet.hpp")
        if (!chip.vxm_unit().outputs_at(tile).empty())
#else
        if (chip.vxm_unit().output_at(tile))
#endif
          last_vxm_output_ = cycle;
  }

  void finish(std::uint64_t cycles) {
    if (!start_ || !first_mem_ || !last_write_ ||
        *last_write_ >= *start_ + cycles ||
        (arithmetic_ &&
         (!last_vxm_output_ || *last_vxm_output_ > *last_write_)))
      throw std::runtime_error("incomplete MEM/VXM trace for bucket page");
    ++stage_->pages;
    stage_->cycles += cycles;
    stage_->first_mem_delay += *first_mem_ - *start_;
    stage_->drain_after_write += *start_ + cycles - 1 - *last_write_;
    if (last_vxm_output_)
      stage_->vxm_write_tail += *last_write_ - *last_vxm_output_;
    stage_ = nullptr;
  }

  void print(std::ostream &out, std::uint64_t expected_cycles) const {
    if (!enabled)
      return;
    std::uint64_t measured_cycles = 0;
    out << ",\"bucket_profile\":{";
    for (std::size_t i = 0; i < stages_.size(); ++i) {
      const auto &stage = stages_[i];
      measured_cycles += stage.cycles;
      out << (i ? ",\"" : "\"") << names[i] << "\":{\"pages\":" << stage.pages
          << ",\"cycles\":" << stage.cycles
          << ",\"read_bytes\":" << stage.read_bytes
          << ",\"write_bytes\":" << stage.write_bytes
          << ",\"write_cycles\":" << stage.write_cycles
          << ",\"first_mem_delay_cycles\":" << stage.first_mem_delay
          << ",\"drain_after_write_cycles\":" << stage.drain_after_write
          << ",\"last_vxm_output_to_store_cycles\":" << stage.vxm_write_tail
          << '}';
    }
    out << '}';
    if (measured_cycles != expected_cycles)
      throw std::runtime_error(
          "bucket page timing does not equal total bucket selection cycles");
  }
};

inline std::optional<std::uint32_t> parse_pack_limit(std::string_view option) {
  if (option == "defer=all")
    return 0;
  option.remove_prefix(6);
  std::uint32_t value{};
  const auto end = option.data() + option.size();
  const auto parsed = std::from_chars(option.data(), end, value);
  if (parsed.ec != std::errc{} || parsed.ptr != end)
    throw std::invalid_argument("expected a candidate limit or defer=all");
  if (!value)
    return std::nullopt;
  return value;
}

template <class Run>
void print_packing_profile(std::ostream &out, const Run &run,
                           std::optional<std::uint32_t> pack_limit) {
  out << ",\"initial_pack_limit\":" << pack_limit.value_or(0)
      << ",\"mask_only\":" << (pack_limit == 0u ? "true" : "false")
      << ",\"deferred_mask_cycles\":" << run.deferred_mask_cycles
      << ",\"deferred_rounds\":[";
  bool comma = false;
  for (const auto &round : run.deferred_rounds) {
    out << (comma ? "," : "") << "{\"shift\":" << round.shift
        << ",\"candidates\":" << round.candidates
        << ",\"cycles\":" << round.cycles << '}';
    comma = true;
  }
  out << "],\"packing_rounds\":[";
  comma = false;
  for (const auto &round : run.packing_rounds) {
    out << (comma ? "," : "") << "{\"shift\":" << round.shift
        << ",\"source_slots\":" << round.source_slots
        << ",\"candidates\":" << round.candidates
        << ",\"extract_cycles\":" << round.cycles.extract
        << ",\"repack_cycles\":" << round.cycles.repack << '}';
    comma = true;
  }
  out << ']';
}

} // namespace csa2_test
