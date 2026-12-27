#include "csa2_bucket_profile.hpp"
#include "ftlpu/core/bf16.hpp"
#include "ftlpu/software/runtime/c2c_weight_pager.hpp"
#include "ftlpu/software/runtime/c2c_packet_routes.hpp"
#include "ftlpu/software/runtime/cmodel_runtime.hpp"
#include "ftlpu/compiler/Native/csa2_program.hpp"
#include "ftlpu/software/runtime/imem_capacity.hpp"
#include "ftlpu/compiler/Native/radix_select_program.hpp"
#include "ftlpu/system/c2c_dma_system.hpp"

#include <bit>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <string_view>

using namespace ftlpu;
namespace rt = ftlpu::software::runtime;
namespace radix_impl = ftlpu::compiler::native::radix_select;
namespace layout = rt::vxm512;
using radix_impl::U;

namespace {
using namespace rt::csa2;
using namespace ftlpu::compiler::native::csa2;

struct MxmIssues {
  std::uint64_t load{}, compute{}, read{}, overlap{};
};

struct Frame {
  std::uint64_t cycles{}, last_output{}, last_store{}, first_store{};
  U stores{};
  MxmIssues mxm;
};

struct TransportTime {
  std::uint64_t cycles{}, ddr_bytes{}, calls{};
};

struct RoundTrip {
  TransportTime program_load, bucket_download, predicate_download,
      index_download, parameter_upload, parameter_download;
  std::uint64_t fused_execution_cycles{}, fused_download_bytes{};
  U fused_submissions{}, capacity_splits{};
  std::vector<U> bucket_submission_pages;
};

class Device {
public:
  csa2_test::BucketProfile bucket_profile;
  RoundTrip round_trip;

private:
  std::unique_ptr<C2cDmaSystem> c2c_ = std::make_unique<C2cDmaSystem>();
  TspSliceSystem *chip = &c2c_->chip();
  Frame frame_{};
  bool trace_writeback_{};
  bool trace_mxm_{};
  std::size_t begin_{};
  bool timed_{};
  bool fused_{};
  std::vector<rt::BinaryProgram> fragments_;
  std::map<std::pair<U, U>, std::array<std::optional<U>, lanes>> pending_;
  static constexpr auto data_base = std::uint64_t{0x2'0000'0000};
  rt::CModelRuntime runtime{
      *chip, [this](auto sinks) {
        sinks.capture_mem_trace = trace_writeback_ || bucket_profile.active();
        const auto cycle = chip->cycle() - begin_;
        c2c_->tick(sinks);
        if (bucket_profile.active())
          bucket_profile.observe(*chip);
        if (trace_mxm_) {
          const auto& out = chip->mxm_unit(mxm_unit).core().output();
          const bool load = !out.load.empty() && out.load.front().has_value();
          const bool compute = !out.compute.empty() && out.compute.front().has_value();
          frame_.mxm.load += load;
          frame_.mxm.compute += compute;
          frame_.mxm.read += !out.result.empty() && out.result.front().values.has_value();
          frame_.mxm.overlap += load && compute;
        }
        if (!trace_writeback_)
          return;
        for (U tile = 0; tile < hw::kTileRows; ++tile)
          if (!chip->vxm_unit().outputs_at(tile).empty())
            frame_.last_output = cycle;
        for (const auto &store :
             chip->mem_array(Hemisphere::West).executed_transfers()) {
          const auto planes = layout::planes(layout::dense_score);
          if (store.kind !=
                  MemArrayModel::MemTransfer::Kind::StoreStreamToSram ||
              store.bank != planes.front().bank ||
              store.mem_slice < planes.front().slice ||
              store.mem_slice > planes.back().slice)
            continue;
          if (!frame_.stores++)
            frame_.first_store = cycle;
          frame_.last_store = cycle;
        }
      }};
  rt::CModelRuntime timed_runtime_{*c2c_};
  std::filesystem::path radix_trace_;
  std::ofstream submission_log_;
  std::size_t traced_submissions_{}, trace_origin_{};
  std::size_t indexer_pages_{}, indexer_cycles_{};

  std::uint64_t run_timed(const rt::BinaryProgram &program, bool arithmetic) {
    const auto begin = c2c_->cycle();
    if (!radix_trace_.empty()) {
      if (!traced_submissions_)
        trace_origin_ = begin;
      timed_runtime_.configure_execution_trace_segment(begin - trace_origin_,
                                                        traced_submissions_ != 0);
    }
    timed_runtime_.load_timed(program);
    configure_arithmetic(arithmetic);
    try {
      if (!timed_runtime_.run_until_complete(program.max_cycle + 1'000'000))
        throw std::runtime_error("timed program failed to drain");
    } catch (...) {
      if (!radix_trace_.empty()) {
        rt::write_binary_program(program, radix_trace_ / "incomplete.ftlpu");
        timed_runtime_.write_execution_trace_csv(radix_trace_ / "incomplete.pipeline.csv");
      }
      throw;
    }
    const auto &stats = timed_runtime_.program_load_statistics();
    if (!stats.program_start || !stats.kernel_done_cycle || !stats.dma_bytes)
      throw std::runtime_error("missing timed instruction DMA completion");
    if (!radix_trace_.empty()) {
      timed_runtime_.record_execution_trace_interval(0, *stats.program_start - begin,
          "C2C.ProgramLoad", "radix ICU image");
      timed_runtime_.record_execution_trace_interval(*stats.program_start - begin,
          *stats.kernel_done_cycle - begin, "Session.Invocation", "radix device submission");
      const auto file = "submission_" + std::to_string(traced_submissions_++) + ".bin";
      rt::write_binary_program(program, radix_trace_ / file);
      submission_log_ << file << ',' << begin - trace_origin_ << ','
                      << *stats.program_start - trace_origin_ << ','
                      << *stats.kernel_done_cycle - trace_origin_ << '\n';
    }
    round_trip.program_load.cycles += *stats.program_start - begin;
    round_trip.program_load.ddr_bytes += stats.dma_bytes;
    ++round_trip.program_load.calls;
    return *stats.kernel_done_cycle - *stats.program_start;
  }

  void configure_arithmetic(bool arithmetic) {
    if (arithmetic)
      for (U group = 0; group < 16; ++group)
        chip->configure_vxm_input_group_source(
            group, group < 8 ? Hemisphere::West : Hemisphere::East);
  }

  std::vector<U> download(U group, U row, U rows, U bytes, U lanes_per_row,
                          TransportTime &time);
  void flush_parameters();

public:
  void trace_radix(const std::filesystem::path &directory) {
    std::filesystem::create_directories(directory);
    radix_trace_ = directory;
    submission_log_.exceptions(std::ios::failbit | std::ios::badbit);
    submission_log_.open(directory / "submissions.csv");
    submission_log_ << "program,load_start,program_start,kernel_done\n";
    timed_runtime_.enable_execution_trace();
    // Indexer operands are explicitly resident in SRAM. Its timeline
    // excludes Radix host transfers and has its own device-time origin.
    runtime.enable_execution_trace();
    std::filesystem::create_directories(directory / "indexer");
  }
  void finish_indexer_trace() const {
    if (indexer_pages_)
      runtime.write_execution_trace_csv(radix_trace_ / "indexer" / "runtime.pipeline.csv");
  }
  void finish_radix_trace() const {
    if (traced_submissions_)
      timed_runtime_.write_execution_trace_csv(radix_trace_ / "runtime.pipeline.csv");
  }
  // Exercise the same parameter upload and both egress paths independently
  // of the Radix computation's optional FIFO transpose instructions.
  void verify_dma_roundtrip() {
    constexpr U rows = 8;
    constexpr U group = layout::dense_score;
    std::vector<U> expected(rows * lanes);
    begin_timed_radix(false);
    for (U i = 0; i < expected.size(); ++i) {
      expected[i] = (i + 1) * 0x0103070bu;
      write(group, i / lanes, i % lanes, expected[i]);
    }
    flush_parameters();
    constexpr auto bytes = rows * lanes * 4;
    if (round_trip.parameter_upload.ddr_bytes != bytes)
      throw std::runtime_error("CSA2 parameter upload size mismatch");
    for (const bool fused : {false, true}) {
      begin_timed_radix(fused);
      // Poison the shared staging slot after upload. A missing Store must
      // not succeed by reading the original parameter bytes back from DDR.
      for (U offset = 0; offset < bytes; offset += lanes)
        c2c_->ddr4().initialize_vector(data_base + offset, C2cVector{});
      const auto before = c2c_->ddr4().write_bytes_transferred();
      if (readback(group, 0, rows, 4, lanes) != expected ||
          c2c_->ddr4().write_bytes_transferred() - before != bytes ||
          !c2c_->can_load_program())
        throw std::runtime_error("CSA2 timed egress mismatch or did not drain");
    }
    if (round_trip.program_load.calls < 3 || !round_trip.program_load.ddr_bytes)
      throw std::runtime_error("CSA2 transfers bypassed instruction DMA");
    std::cout << "CSA2 DMA round trip: " << bytes << " B in, " << 2 * bytes
              << " B out, " << round_trip.program_load.ddr_bytes << " B instructions\n";
  }

  void begin_timed_radix(bool fused) {
    timed_ = true;
    fused_ = fused;
  }
  std::size_t cycle() const { return chip->cycle(); }

  Frame execute(const rt::BinaryProgram &program, bool arithmetic,
                bool trace = false, bool trace_mxm = false) {
    const auto report = rt::analyze_physical_imem(program);
    if (!report.fits() || report.macro_context_overflow_queues)
      throw std::runtime_error("page exceeds instruction storage");
    if (timed_) {
      flush_parameters();
      Frame result;
      result.cycles = run_timed(program, arithmetic);
      return result;
    }
    if (!radix_trace_.empty())
      runtime.configure_execution_trace_segment(indexer_cycles_, indexer_pages_ != 0);
    runtime.load(program);
    configure_arithmetic(arithmetic);
    begin_ = chip->cycle();
    frame_ = {};
    trace_writeback_ = trace;
    trace_mxm_ = trace_mxm;
    if (!runtime.run_until_complete(program.max_cycle + 1000))
      throw std::runtime_error("program failed to drain");
    frame_.cycles = chip->cycle() - begin_;
    if (!radix_trace_.empty()) {
      const auto file = "submission_" + std::to_string(indexer_pages_++) + ".bin";
      rt::write_binary_program(program, radix_trace_ / "indexer" / file);
      runtime.record_execution_trace_interval(0, frame_.cycles, "Session.Invocation", file);
      indexer_cycles_ += frame_.cycles;
    }
    return frame_;
  }
  std::uint64_t run(const rt::BinaryProgram &program, bool arithmetic = false) {
    if (fused_) {
      fragments_.push_back(program);
      return 0;
    }
    return execute(program, arithmetic).cycles;
  }
  std::uint64_t run_bucket_page(const rt::BinaryProgram &program,
                                bool arithmetic,
                                radix_impl::device_bucket::SelectPhase phase) {
    if (!bucket_profile.enabled)
      return run(program, arithmetic);
    bucket_profile.begin(phase, arithmetic);
    const auto cycles = run(program, arithmetic);
    bucket_profile.finish(cycles);
    return cycles;
  }
  U byte(U group, U row, U lane, U offset = 0) const {
    const auto plane = layout::planes(group, row)[offset];
    return chip->mem_array(Hemisphere::West)
        .sram_byte(plane.slice, plane.bank, row, lane);
  }
  U read(U group, U row, U lane) const {
    U bits = 0;
    for (U b = 0; b < 4; ++b)
      bits |= byte(group, row, lane, b) << (8 * b);
    return bits;
  }
  std::vector<std::vector<U>> readback_batch(std::span<const radix_impl::ReadRows>);

  std::vector<U> readback(U group, U row, U rows, U bytes, U lanes_per_row) {
    if (fused_) {
      const std::array request{
          radix_impl::ReadRows{group, row, rows, bytes, lanes_per_row}};
      auto result = readback_batch(request);
      return std::move(result.front());
    }
    if (timed_) {
      auto &stats = group == radix_impl::device_bucket::total_group &&
                            row == radix_impl::device_bucket::record
                        ? round_trip.bucket_download
                    : group == radix_impl::output ? round_trip.index_download
                                             : round_trip.predicate_download;
      return download(group, row, rows, bytes, lanes_per_row, stats);
    }
    std::vector<U> result;
    result.reserve(rows * lanes_per_row);
    for (U r = 0; r < rows; ++r)
      for (U lane = 0; lane < lanes_per_row; ++lane)
        result.push_back(bytes == 1 ? byte(group, row + r, lane)
                                    : read(group, row + r, lane));
    return result;
  }
  void write(U group, U row, U lane, U bits) {
    if (timed_) {
      pending_[{group, row}][lane] = bits;
      return;
    }
    for (U b = 0; b < 4; ++b) {
      const auto plane = layout::planes(group, row)[b];
      chip->mem_array(Hemisphere::West)
          .set_sram_byte(plane.slice, plane.bank, row, lane,
                         static_cast<std::uint8_t>(bits >> (8 * b)));
    }
  }
  void fill(U group, U row, U bits) {
    for (U lane = 0; lane < lanes; ++lane)
      write(group, row, lane, bits);
  }
  void write_mxm_bf16(U slice, U row, U lane, float value) {
    const auto bits = Bf16::from_float(value).bits();
    for (U byte = 0; byte < 2; ++byte)
      chip->mem_array(Hemisphere::West)
          .set_sram_byte(slice + byte, mxm_bank, row, lane,
                         static_cast<std::uint8_t>(bits >> (8 * byte)));
  }
};

template <class Commands>
void append_packets(rt::BinaryProgram &program, rt::QueueKind kind,
                    std::size_t index, const Commands &packets) {
  auto queue = std::ranges::find_if(program.queues, [&](const auto &q) {
    return q.kind == kind && q.index == index;
  });
  if (queue == program.queues.end())
    queue = program.queues.insert(program.queues.end(), {kind, index});
  queue->commands.insert(queue->commands.end(), packets.begin(), packets.end());
}

bool fits_imem(const rt::BinaryProgram &program) {
  const auto capacity = rt::analyze_physical_imem(program);
  return capacity.fits() && !capacity.macro_context_overflow_queues;
}

// End-of-segment readback shares the MEM Macro queues used by the compute
// stages. Start TX before the first read, and pace the four possible streams
// so their aggregate rate stays below the modeled C2C/DDR bandwidth.
void append_egress(rt::BinaryProgram &program,
                   std::span<const radix_impl::ReadRows> requests,
                   std::uint64_t address) {
  constexpr auto west = Hemisphere::West;
  constexpr auto side = hemisphere_index(west);
  constexpr U row_interval = 8;
  const auto first_read = program.max_cycle + 32;
  if (program.max_cycle) {
    const auto wait = rt::encode_icu_control_raw_word(
        IcuControlInstruction::Nop(program.max_cycle));
    for (const auto kind : {rt::QueueKind::C2cTx, rt::QueueKind::C2cDma})
      append_packets(program, kind, side, std::array{wait});
  }
  U lane = 0;
  U max_rows = 0;
  for (const auto &request : requests) {
    max_rows = std::max(max_rows, request.rows);
    for (U b = 0; b < request.bytes; ++b, ++lane) {
      if (lane >= program.hardware.c2c_streams_per_direction)
        throw std::logic_error("too many simultaneous Radix egress streams");
      const auto plane = layout::planes(request.group, request.row)[b];
      const auto fabric = rt::c2cDataStream(lane, lane);
      const auto tx = C2cIcuPacketCodec::encode(
          C2cTxIcuInstruction::Send(west, lane, fabric, request.rows));
      const auto dma = C2cIcuPacketCodec::encode(C2cDmaIcuInstruction::Store(
          west, lane, address, request.rows, lanes));
      append_packets(program, rt::QueueKind::C2cTx, side,
                     std::array{rt::encode_c2c_endpoint_icu_packet(tx)});
      append_packets(program, rt::QueueKind::C2cDma, side,
                     rt::encode_c2c_dma_icu_packet(dma));
      IcuMacroSchedule schedule;
      schedule.start_cycle = first_read;
      schedule.inner_count = request.rows;
      schedule.inner_interval = row_interval;
      schedule.inner_stride = 1;
      schedule.induction_target = IcuInductionTarget::MemAddress;
      layout::emit(program, rt::QueueKind::Mem, layout::queue(plane),
                   layout::mem_cmd(
                       MemInstruction::Read(request.row, StreamId::East(fabric))),
                   schedule);
      address += static_cast<std::uint64_t>(request.rows) * lanes;
    }
  }
  const auto sync =
      rt::encode_icu_control_raw_word(IcuControlInstruction::Sync());
  for (U i = 0; i < lane; ++i)
    append_packets(program, rt::QueueKind::C2cDma, side, std::array{sync});
  program.max_cycle = first_read + max_rows * row_interval + 128;
}

std::vector<std::vector<U>>
Device::readback_batch(std::span<const radix_impl::ReadRows> requests) {
  if (requests.empty())
    return {};
  flush_parameters();
  ++round_trip.fused_submissions;
  const auto page_begin = round_trip.program_load.calls;
  const auto make_program = [&](std::size_t first, std::size_t last,
                                bool egress) {
    auto program = compose_radix_fragments(
        std::span<const rt::BinaryProgram>(fragments_).subspan(first, last - first));
    if (egress)
      append_egress(program, requests, data_base);
    return program;
  };
  const auto execute = [&](const rt::BinaryProgram &program) {
    const bool arithmetic = !program.native_compute_images.empty() ||
        std::ranges::any_of(program.queues, [](const auto &q) {
          return q.kind == rt::QueueKind::Vxm &&
                 std::ranges::any_of(q.commands, [](const auto &command) {
                   return command.instruction_kind ==
                              rt::InstructionKind::Vxm &&
                          !rt::is_vxm_topk_command(command);
                 });
        });
    round_trip.fused_execution_cycles += run_timed(program, arithmetic);
  };
  const auto before = c2c_->ddr4().write_bytes_transferred();
  const auto count = fragments_.size();
  for (std::size_t first = 0;;) {
    const auto full = make_program(first, count, true);
    if (fits_imem(full)) {
      execute(full);
      break;
    }
    // Find the longest serial compute prefix that fits before reloading.
    std::size_t low = first, high = count + 1;
    while (low + 1 < high) {
      const auto middle = low + (high - low) / 2;
      if (fits_imem(make_program(first, middle, false)))
        low = middle;
      else
        high = middle;
    }
    if (low == first)
      throw std::runtime_error("a single Radix fragment exceeds i-MEM");
    execute(make_program(first, low, false));
    first = low;
    ++round_trip.capacity_splits;
  }
  fragments_.clear();
  if (requests.size() == 1 &&
      requests.front().group == radix_impl::device_bucket::total_group &&
      requests.front().row == radix_impl::device_bucket::record)
    round_trip.bucket_submission_pages.push_back(
        static_cast<U>(round_trip.program_load.calls - page_begin));

  std::vector<std::vector<U>> result;
  auto address = data_base;
  for (const auto &request : requests) {
    auto &words = result.emplace_back(request.rows * request.lanes_per_row);
    for (U b = 0; b < request.bytes; ++b)
      for (U r = 0; r < request.rows; ++r, address += lanes) {
        const auto vector = c2c_->ddr4().read_vector(address);
        for (U lane = 0; lane < request.lanes_per_row; ++lane)
          words[r * request.lanes_per_row + lane] |=
              U(vector.payload[lane / hw::kLanesPerTile]
                              [lane % hw::kLanesPerTile])
              << (b * 8);
      }
  }
  const auto transferred = c2c_->ddr4().write_bytes_transferred() - before;
  if (transferred != address - data_base)
    throw std::runtime_error("short fused Radix C2C readback");
  round_trip.fused_download_bytes += transferred;
  return result;
}

std::vector<U> Device::download(U group, U row, U rows, U bytes,
                                U lanes_per_row, TransportTime &time) {
  constexpr auto west = Hemisphere::West;
  constexpr auto side = hemisphere_index(west);
  rt::BinaryProgram program;
  for (U b = 0; b < bytes; ++b) {
    const auto plane = layout::planes(group, row)[b];
    const auto queue =
        InstructionControlUnit::mem_queue(west, plane.slice, plane.bank);
    const auto tag = 0x8000u + b;
    const auto address =
        data_base + static_cast<std::uint64_t>(b * rows) * lanes;
    const auto fabric = rt::c2cDataStream(b, b);
    const auto mem =
        InstructionControlUnit::MemIcu::encode_synchronized_raw_packet(
            rows, tag, 0, 1, MemInstruction::Read(row, StreamId::East(fabric)),
            rows);
    const auto tx = C2cIcuPacketCodec::encode(C2cTxIcuInstruction::Send(
        west, b, fabric, rows, tag,
        C2cMemNotifyRoute::Mem(west, plane.slice, plane.bank)));
    const auto dma = C2cIcuPacketCodec::encode(
        C2cDmaIcuInstruction::Store(west, b, address, rows, lanes));
    append_packets(program, rt::QueueKind::Mem, queue,
                   rt::encode_mem_synchronized_icu_packet(mem));
    append_packets(program, rt::QueueKind::C2cTx, side,
                   std::array{rt::encode_c2c_endpoint_icu_packet(tx)});
    append_packets(program, rt::QueueKind::C2cDma, side,
                   rt::encode_c2c_dma_icu_packet(dma));
  }
  const auto sync =
      rt::encode_icu_control_raw_word(IcuControlInstruction::Sync());
  for (U b = 0; b < bytes; ++b)
    append_packets(program, rt::QueueKind::C2cDma, side, std::array{sync});

  const auto before = c2c_->ddr4().write_bytes_transferred();
  time.cycles += run_timed(program, false);
  const auto transferred = c2c_->ddr4().write_bytes_transferred() - before;
  if (transferred != static_cast<std::uint64_t>(rows) * bytes * lanes)
    throw std::runtime_error("short Radix C2C download");
  time.ddr_bytes += transferred;
  ++time.calls;
  std::vector<U> result(rows * lanes_per_row);
  for (U b = 0; b < bytes; ++b)
    for (U r = 0; r < rows; ++r) {
      const auto payload = c2c_->ddr4().read_vector(
          data_base + static_cast<std::uint64_t>(b * rows + r) * lanes);
      for (U lane = 0; lane < lanes_per_row; ++lane)
        result[r * lanes_per_row + lane] |=
            U(payload
                  .payload[lane / hw::kLanesPerTile][lane % hw::kLanesPerTile])
            << (b * 8);
    }
  return result;
}

void Device::flush_parameters() {
  if (pending_.empty())
    return;
  constexpr auto west = Hemisphere::West;
  constexpr auto side = hemisphere_index(west);
  // Preserve the lanes not patched by the host, including the live CDF values
  // sharing the scratch row with the eligible count.
  for (auto &[position, words] : pending_) {
    if (std::ranges::all_of(words,
                            [](const auto &word) { return word.has_value(); }))
      continue;
    const auto [group, row] = position;
    const auto original =
        download(group, row, 1, 4, lanes, round_trip.parameter_download);
    for (U lane = 0; lane < lanes; ++lane)
      if (!words[lane])
        words[lane] = original[lane];
  }

  std::array<rt::C2cWeightPage, hw::kMemBanksPerSlice> pages;
  for (U bank = 0; bank < pages.size(); ++bank) {
    pages[bank].bank = static_cast<std::uint16_t>(bank);
    for (U lane = 0; lane < 4; ++lane)
      pages[bank].fabric_streams.push_back(static_cast<std::uint16_t>(
          rt::c2cDataStream(lane, 16 + lane)));
  }
  auto address = data_base;
  for (auto first = pending_.cbegin(); first != pending_.cend();) {
    const auto [group, row] = first->first;
    auto last = std::next(first);
    while (last != pending_.cend() && last->first.first == group &&
           last->first.second == std::prev(last)->first.second + 1)
      ++last;
    const auto rows = static_cast<U>(std::distance(first, last));
    const auto planes = layout::planes(group, row);
    for (U b = 0; b < planes.size(); ++b) {
      const auto plane = planes[b];
      pages[plane.bank].segments.push_back(
          {west, static_cast<std::uint16_t>(plane.slice),
           static_cast<std::uint16_t>(plane.bank), row, 0, address, rows});
      for (auto current = first; current != last; ++current) {
        C2cVector payload{};
        for (U lane = 0; lane < lanes; ++lane)
          payload.payload[lane / hw::kLanesPerTile][lane % hw::kLanesPerTile] =
              static_cast<std::uint8_t>(current->second[lane].value() >>
                                        (8 * b));
        c2c_->ddr4().initialize_vector(address, payload);
        address += lanes;
      }
    }
    first = last;
  }

  rt::BinaryProgram program;
  const auto sync =
      rt::encode_icu_control_raw_word(IcuControlInstruction::Sync());
  U tag = 1;
  for (const auto &page : pages) {
    if (page.segments.empty())
      continue;
    const auto lowered = rt::lower_c2c_weight_page_to_icu(
        page, chip->hardware_configuration(), tag);
    tag = lowered.next_sync_tag;
    for (const auto &segment : lowered.segments) {
      append_packets(
          program, rt::QueueKind::Mem, segment.mem_queue,
          rt::encode_mem_synchronized_icu_packet(segment.mem_write_sync));
      append_packets(
          program, rt::QueueKind::C2cRx, side,
          std::array{rt::encode_c2c_endpoint_icu_packet(segment.rx)});
      append_packets(program, rt::QueueKind::C2cDma, side,
                     rt::encode_c2c_dma_icu_packet(segment.dma));
      append_packets(program, rt::QueueKind::C2cDma, side, std::array{sync});
    }
  }
  const auto before = c2c_->ddr4().read_bytes_transferred();
  const auto load_before = round_trip.program_load.ddr_bytes;
  round_trip.parameter_upload.cycles += run_timed(program, false);
  const auto transferred = c2c_->ddr4().read_bytes_transferred() - before -
                           (round_trip.program_load.ddr_bytes - load_before);
  if (transferred != address - data_base)
    throw std::runtime_error("short Radix C2C parameter upload");
  round_trip.parameter_upload.ddr_bytes += transferred;
  ++round_trip.parameter_upload.calls;
  pending_.clear();
}


} // namespace

int main(int argc, char **argv) try {
  std::optional<std::filesystem::path> trace_directory;
  if (argc >= 3 && std::string_view(argv[argc - 2]) == "--radix-trace-dir") {
    trace_directory = argv[argc - 1];
    argc -= 2;
  }
  if (argc == 2 && std::string_view(argv[1]) == "--dma-roundtrip") {
    Device device;
    if (trace_directory) device.trace_radix(*trace_directory);
    device.verify_dma_roundtrip();
    device.finish_radix_trace();
    return 0;
  }
  std::optional<ExecutionPlan> compiled;
  const bool roundtrip = argc > 1 && std::string_view(argv[1]) == "--indexer-roundtrip";
  if (roundtrip || (argc > 1 && std::string_view(argv[1]) == "--compiled")) {
    if (argc != 3)
      throw std::invalid_argument("expected one CSA2 plan path");
    if (roundtrip)
      write_csa2_plan({1024, lower_indexer({1024, 32, 128}), {}}, argv[2]);
    compiled = read_csa2_plan(argv[2]);
  }
  const auto* indexer = compiled && compiled->indexer ? &*compiled->indexer : nullptr;
  const U n = compiled ? compiled->candidates : argc > 1 ? std::stoul(argv[1]) : 16384;
  const U heads = compiled ? (indexer ? indexer->heads : 32)
                           : argc > 2 ? std::stoul(argv[2]) : 32;
  const U dim = compiled ? (indexer ? indexer->dimension : 128)
                         : argc > 3 ? std::stoul(argv[3]) : 128;
  if (roundtrip) {
    // Each candidate group reduces all heads with one repeated command.
    for (const auto &tile : indexer->tiles) {
      if (tile.scores.native_compute_images.size() != 1)
        throw std::runtime_error("missing native score program");
      auto [program, rows] = decode_vxm_program_image(tile.scores.native_compute_images.front().words);
      if (rows != 1 || program.runs.size() != tile.groups ||
          !std::ranges::all_of(program.runs, [&](const auto &run) {
            return run.command.resident.count == heads && run.command.resident.accumulate &&
                   run.command.resident.output && !run.command.phase;
          }))
        throw std::runtime_error("expected one resident reduction per candidate group");
    }
    // A fused submission must retain both resident configurations and
    // shift the second command by exactly the same amount as its MEM reads.
    const std::array fragments{radix_impl::prefix_page(4), radix_impl::sign_page(4, false)};
    auto joined = compose_radix_fragments(fragments);
    auto [program, rows] = decode_vxm_program_image(joined.native_compute_images.at(0).words);
    const auto start = [&](unsigned i) {
      return decode_vxm_program_image(fragments[i].native_compute_images.at(0).words)
          .first.runs.at(0).start;
    };
    if (rows != 1 || program.runs.size() != 2 || program.runs[0].start != start(0) ||
        program.runs[1].start != fragments[0].max_cycle + start(1) ||
        !program.runs[1].command.resident.output_each)
      throw std::runtime_error("native VXM command lost or retimed during composition");
  }
  const std::string_view backend = compiled ? "mxm" : argc > 4 ? argv[4] : "vxm";
  const bool use_mxm = backend == "mxm";
  const std::string_view selection = compiled ? "adjacent-verify"
                                           : argc > 5 ? argv[5] : "host";
  const bool adjacent =
      selection == "adjacent" || selection == "adjacent-verify";
  const bool on_chip =
      selection == "device" || selection == "device-verify" || adjacent;
  if (selection != "host" && !on_chip)
    throw std::invalid_argument("expected host, device, device-verify, "
                                "adjacent or adjacent-verify selection");
  if (n < 512 || n > 16384 || n % 128 || heads < 4 || heads > 64 || dim < 4 ||
      dim > 128)
    throw std::invalid_argument("expected candidates (512..16384, multiple of "
                                "128), heads (4..64), dim (4..128)");
  if (backend != "vxm" && !use_mxm)
    throw std::invalid_argument("expected dot backend vxm or mxm");
  if (use_mxm && (heads > mxm_dim || dim % mxm_dim))
    throw std::invalid_argument(
        "mxm requires at most 32 heads and a dimension divisible by 32");
  const U blocks = dim / mxm_dim;
  const U groups = n / lanes;
  const U slab_limit = use_mxm ? indexer_page_groups({n, heads, dim})
      : std::min({groups_per_page, 400u / heads, U(hw::kSramDepthRows) / dim});
  Device device;
  std::optional<U> pack_limit;
  bool fused_radix = compiled && compiled->top512;
  bool timed_radix = fused_radix;
  if (fused_radix)
    pack_limit = compiled->top512->pack_limit;
  for (int i = 6; i < argc; ++i) {
    const std::string_view option = argv[i];
    if (option == "profile")
      device.bucket_profile.enabled = true;
    else if (option == "timed-radix")
      timed_radix = true;
    else if (option == "fused-radix")
      fused_radix = timed_radix = true;
    else if (option.starts_with("defer="))
      pack_limit = csa2_test::parse_pack_limit(option);
    else
      throw std::invalid_argument(
          "expected profile, timed-radix, fused-radix or defer=<pack limit>");
  }
  if (timed_radix && (!on_chip || device.bucket_profile.enabled))
    throw std::invalid_argument("timed-radix requires device bucket selection "
                                "and its own transport profile");
  if (fused_radix && !adjacent)
    throw std::invalid_argument(
        "fused-radix requires adjacent bucket selection");
  if (trace_directory) {
    if (!timed_radix)
      throw std::invalid_argument("radix trace requires timed or fused radix");
    device.trace_radix(*trace_directory);
  }
  std::mt19937 rng(51219);
  constexpr std::array e2m1{0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const auto decode = [e2m1](U code, float scale) {
    return (code & 8 ? -1.0f : 1.0f) * e2m1[code & 7] * scale;
  };
  std::vector<float> query(heads * dim), keys(n * dim), weights(heads),
      reference(n);
  std::vector<float> dot_reference(use_mxm ? n * heads : 0);
  for (U h = 0; h < heads; ++h) {
    weights[h] = float(int(rng() % 31) - 15) / 256;
    device.fill(weight_group, h, std::bit_cast<U>(weights[h]));
    for (U d = 0; d < dim; ++d) {
      const U coordinate = h * dim + d;
      query[coordinate] = decode(rng(), 0.5f);
      if (use_mxm)
        device.write_mxm_bf16(mxm_query_slice,
                              mxm_input_row + (d / mxm_dim) * heads + h,
                              d % mxm_dim, query[coordinate]);
      else
        device.fill(query_group, coordinate,
                    std::bit_cast<U>(query[coordinate]));
    }
  }
  for (U i = 0; i < n; ++i) {
    const float scale = (i & 1) ? 1.0f : 0.5f;
    for (U d = 0; d < dim; ++d)
      keys[i * dim + d] = decode(rng(), scale);
    device.write(layout::dense_id, i / lanes, i % lanes, i);
    for (U h = 0; h < heads; ++h) {
      float dot = 0;
      for (U d = 0; d < dim; ++d)
        dot += query[h * dim + d] * keys[i * dim + d];
      if (use_mxm)
        dot_reference[i * heads + h] = dot;
      reference[i] += weights[h] * std::max(dot, 0.0f);
    }
    if (compiled && !indexer)
      device.write(layout::dense_score, i / lanes, i % lanes,
                   std::bit_cast<U>(reference[i]));
  }

  std::uint64_t dot_cycles = 0, reduction_cycles = 0, writeback_tail = 0;
  std::uint64_t writeback_span = 0, writes = 0;
  MxmIssues mxm;
  for (U group = 0, tile_number = 0; (!compiled || indexer) && group < groups;
       ++tile_number) {
    const auto* tile = indexer ? &indexer->tiles.at(tile_number) : nullptr;
    if (tile && tile->first_group != group)
      throw std::invalid_argument("compiled CSA2 tile order does not match the SRAM score layout");
    const U slab = tile ? tile->groups : std::min(slab_limit, groups - group);
    constexpr U columns_per_iw = hw::kMxmSupercellColumns;
    constexpr U iw_per_block = hw::kMxmSupercellsPerPlane;
    for (U local = 0; local < slab; ++local)
      for (U d = 0; d < dim; ++d)
        for (U lane = 0; lane < lanes; ++lane) {
          const float key = keys[((group + local) * lanes + lane) * dim + d];
          if (use_mxm) {
            const U slot = (local * blocks + d / mxm_dim) * mxm_dim + mxm_dim - 1 - lane;
            device.write_mxm_bf16(0, mxm_input_row + slot, d % mxm_dim, key);
          } else {
            device.write(key_group, local * dim + d, lane,
                         std::bit_cast<U>(key));
          }
        }
    try {
      if (use_mxm) {
        const auto dot = tile ? device.execute(tile->dot, false, false, true)
                              : device.execute(mxm_dot_page(slab, heads, blocks),
                                               false, false, true);
        const U expected_loads = slab * blocks;
        if (dot.mxm.load != expected_loads ||
            dot.mxm.compute != slab * blocks * heads ||
            dot.mxm.read != slab * heads)
          throw std::runtime_error(
              "unexpected MXM issue counts (IW=" +
              std::to_string(dot.mxm.load) +
              ", Compute=" + std::to_string(dot.mxm.compute) +
              ", AccumulatorRead=" + std::to_string(dot.mxm.read) + ")");
        dot_cycles += dot.cycles;
        mxm.load += dot.mxm.load;
        mxm.compute += dot.mxm.compute;
        mxm.read += dot.mxm.read;
        mxm.overlap += dot.mxm.overlap;
        for (U local = 0; (!compiled || roundtrip) && local < slab; ++local)
          for (U h = 0; h < heads; ++h)
            for (U lane = 0; lane < lanes; ++lane) {
              const U candidate = (group + local) * lanes + lane;
              const float actual = std::bit_cast<float>(
                  device.read(dot_group, local * heads + h, lane));
              const float expected = dot_reference[candidate * heads + h];
              if (actual != expected)
                throw std::runtime_error(
                    "MXM dot mismatch for candidate " +
                    std::to_string(candidate) + ", head " + std::to_string(h) +
                    ": actual=" + std::to_string(actual) +
                    " expected=" + std::to_string(expected));
            }
      } else {
        dot_cycles +=
            device.run(score_page(slab, heads, dim, group, false), true);
      }
    } catch (const std::exception &e) {
      throw std::runtime_error("dot page " + std::to_string(group) + ": " +
                               e.what());
    }
    Frame frame;
    try {
      frame = tile ? device.execute(tile->scores, true, true)
                   : device.execute(score_page(slab, heads, dim, group, true), true, true);
    } catch (const std::exception &e) {
      throw std::runtime_error("reduce page " + std::to_string(group) + ": " +
                               e.what());
    }
    if (frame.stores != slab * 4 * hw::kTileRows ||
        frame.last_store < frame.last_output)
      throw std::runtime_error("incomplete trace of direct score writeback");
    reduction_cycles += frame.cycles;
    writeback_tail += frame.last_store - frame.last_output;
    writeback_span += frame.last_store - frame.first_store + 1;
    writes += frame.stores;
    group += slab;
  }
  device.finish_indexer_trace();
  const auto verify_scores = [&] {
    for (U i = 0; i < n; ++i) {
      const float actual = std::bit_cast<float>(
          device.read(layout::dense_score, i / lanes, i % lanes));
      if (actual != reference[i])
        throw std::runtime_error("score mismatch at " + std::to_string(i) +
                                 " actual " + std::to_string(actual) +
                                 " reference " + std::to_string(reference[i]));
    }
    std::cerr << "verified " << n << " device-produced scores\n";
  };
  if (!compiled || !compiled->top512)
    verify_scores();
  if (compiled && !compiled->top512) {
    std::cout << "{\"compiled_indexer_tiles\":" << indexer->tiles.size()
              << ",\"verified_scores\":" << n << "}\n";
    return 0;
  }

  constexpr U k = 512;
  const auto radix_begin = device.cycle();
  if (timed_radix)
    device.begin_timed_radix(fused_radix);
  radix_impl::RadixRun run(device, n, 4, fused_radix);
  if (compiled && compiled->top512)
    run.compiled_first_round = compiled->top512->first_round;
  const U cutoff = run.threshold(k, true, on_chip,
                                 selection == "device-verify" ||
                                         selection == "adjacent-verify"
                                     ? std::span<const float>(reference)
                                     : std::span<const float>{},
                                 adjacent, pack_limit);
  const auto actual = run.collect(cutoff, k);
  const auto radix_elapsed = device.cycle() - radix_begin;
  if (indexer)
    verify_scores();
  std::vector<U> expected(n);
  std::iota(expected.begin(), expected.end(), 0u);
  std::sort(expected.begin(), expected.end(), [&](U a, U b) {
    return reference[a] != reference[b] ? reference[a] > reference[b] : a < b;
  });
  expected.resize(k);
  if (std::bit_cast<float>(cutoff) != reference[expected.back()])
    throw std::runtime_error("Radix cutoff differs from sorted FP32 score");
  std::sort(expected.begin(), expected.end());
  for (U i = 0; i < k; ++i)
    if (actual[i] != expected[i])
      throw std::runtime_error("index mismatch at rank " + std::to_string(i));

  const auto top_cycles = run.histogram_cycles + run.prefix_cycles +
                          run.boundary_cycles + run.compact_cycles +
                          run.filter_cycles + run.collect_cycles +
                          run.count_reduce_cycles + run.bucket_select_cycles +
                          run.deferred_mask_cycles;
  std::cout << "{\"candidates\":" << n << ",\"heads\":" << heads
            << ",\"dimension\":" << dim << ",\"verified_scores\":"
            << ((!compiled || indexer) ? n : 0)
            << ",\"verified_indices\":" << k << ",\"dot_cycles\":" << dot_cycles
            << ",\"reduction_and_writeback_cycles\":" << reduction_cycles
            << ",\"final_score_write_span_cycles\":" << writeback_span
            << ",\"final_score_write_tail_cycles\":" << writeback_tail
            << ",\"final_score_store_segments\":" << writes;
  if (!fused_radix)
    std::cout << ",\"top512_cycles\":" << top_cycles << ",\"total_cycles\":"
              << dot_cycles + reduction_cycles + top_cycles
              << ",\"histogram_cycles\":" << run.histogram_cycles
              << ",\"boundary_cycles\":" << run.boundary_cycles
              << ",\"compaction_cycles\":" << run.compact_cycles
              << ",\"filter_cycles\":" << run.filter_cycles
              << ",\"collect_cycles\":" << run.collect_cycles
              << ",\"count_reduce_cycles\":" << run.count_reduce_cycles
              << ",\"bucket_select_cycles\":" << run.bucket_select_cycles;
  std::cout << ",\"bucket_record_readback_bytes\":"
            << run.bucket_record_readback_bytes
            << ",\"diagnostic_readback_bytes\":"
            << run.diagnostic_readback_bytes
            << ",\"verified_rounds\":" << run.verified_rounds;
  if (compiled)
    std::cout << ",\"compiled_indexer_tiles\":" << (indexer ? indexer->tiles.size() : 0)
              << ",\"compiled_radix_fragments\":"
              << (compiled->top512 ? compiled->top512->first_round.size() : 0);
  if (use_mxm && (!compiled || indexer))
    std::cout << ",\"dot_backend\":\"mxm_direct16\",\"verified_dots\":"
              << (compiled ? 0 : dot_reference.size()) << ",\"mxm_iw_issue_cycles\":" << mxm.load
              << ",\"mxm_compute_issue_cycles\":" << mxm.compute
              << ",\"mxm_accumulator_read_issue_cycles\":" << mxm.read
              << ",\"mxm_iw_compute_overlap_cycles\":" << mxm.overlap;
  std::cout << ",\"round_choices\":[";
  for (U i = 0; i < run.round_choices.size(); ++i) {
    const auto choice = run.round_choices[i];
    std::cout << (i ? "," : "") << '[' << choice.digit << ',' << choice.rank
              << ',' << choice.eligible << ']';
  }
  std::cout << ']';
  if (!fused_radix) {
    csa2_test::print_packing_profile(std::cout, run, pack_limit);
  } else {
    std::cout << ",\"singleton_round\":" << run.singleton_round
              << ",\"cutoff_bits\":" << cutoff
              << ",\"deferred_round_count\":" << run.deferred_rounds.size()
              << ",\"packing_round_count\":" << run.packing_rounds.size();
  }
  std::cout << ",\"histogram_rows_per_boundary\":[";
  for (U i = 0; i < run.histogram_rows.size(); ++i)
    std::cout << (i ? "," : "") << run.histogram_rows[i];
  std::cout << ']';
  device.bucket_profile.print(std::cout, run.bucket_select_cycles);
  if (timed_radix) {
    const auto &transport = device.round_trip;
    const auto accounted =
        top_cycles + transport.fused_execution_cycles +
        transport.program_load.cycles + transport.bucket_download.cycles +
        transport.predicate_download.cycles + transport.index_download.cycles +
        transport.parameter_upload.cycles + transport.parameter_download.cycles;
    const auto bucket_downloads = fused_radix
                                      ? transport.bucket_submission_pages.size()
                                      : transport.bucket_download.calls;
    if (accounted != radix_elapsed ||
        bucket_downloads != run.round_choices.size())
      throw std::runtime_error("incomplete timed Radix round trip");
    std::cout << ",\"timed_radix\":{\"elapsed_cycles\":" << radix_elapsed;
    const auto print = [](std::string_view name, const TransportTime &time) {
      std::cout << ",\"" << name << "\":{\"cycles\":" << time.cycles
                << ",\"ddr_bytes\":" << time.ddr_bytes
                << ",\"calls\":" << time.calls << '}';
    };
    print("instruction_load", transport.program_load);
    if (fused_radix) {
      std::cout << ",\"fused\":{\"execution_cycles\":"
                << transport.fused_execution_cycles
                << ",\"download_bytes\":" << transport.fused_download_bytes
                << ",\"submissions\":" << transport.fused_submissions
                << ",\"capacity_splits\":" << transport.capacity_splits
                << ",\"pages_per_bucket_submission\":[";
      for (std::size_t i = 0; i < transport.bucket_submission_pages.size(); ++i)
        std::cout << (i ? "," : "") << transport.bucket_submission_pages[i];
      std::cout << "]}";
    } else {
      print("bucket_download", transport.bucket_download);
      print("predicate_download", transport.predicate_download);
      print("index_download", transport.index_download);
    }
    print("parameter_upload", transport.parameter_upload);
    print("parameter_download", transport.parameter_download);
    std::cout << '}';
  }
  std::cout << ",\"indices\":[";
  for (U i = 0; i < k; ++i)
    std::cout << (i ? "," : "") << actual[i];
  device.finish_radix_trace();
  std::cout << "]}\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
