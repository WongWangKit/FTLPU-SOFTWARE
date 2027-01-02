#include "ftlpu/software/runtime/queue_phase_release.hpp"
#include "ftlpu/software/runtime/common_page_storage.hpp"
#include "ftlpu/software/runtime/planar_input_batch.hpp"
#include "ftlpu/software/runtime/planar_input_footprint.hpp"
#include "ftlpu/software/runtime/c2c_packet_routes.hpp"
#include "ftlpu/software/runtime/model_session.hpp"
#include "ftlpu/software/runtime/fast_compatibility.hpp"
#include "ftlpu/software/runtime/moe_tile_execution.hpp"
#include "ftlpu/software/runtime/macro_queue_link.hpp"

#include "ftlpu/core/bf16.hpp"
#include "ftlpu/core/fp16.hpp"
#include "ftlpu/c2c/dma_instruction.hpp"
#include "ftlpu/icu/instruction.hpp"
#include "ftlpu/icu/location.hpp"
#include "ftlpu/mem/port.hpp"
#include "ftlpu/software/runtime/icu_program.hpp"
#include "ftlpu/software/runtime/weight_page_builder.hpp"
#include "stored_ddr_binding.hpp"
#include "ftlpu/software/runtime/issue_inspector.hpp"
#include "weight_ddr_layout.hpp"
#include "weight_preload.hpp"
#include "ftlpu/software/runtime/nmx2_lookahead.hpp"
#include "ftlpu/system/hardware_configuration.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <limits>
#include <ranges>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ftlpu::software::runtime {
namespace {

void validate_session_target(const ModelExecutable& executable, const BinaryProgram& program) {
  if (program.target_abi != executable_target_abi(program.hardware) ||
      program.target_abi != executable.program.target_abi)
    throw std::invalid_argument("model executable target ABI mismatch: " + executable.name);
}

BinaryProgram materialize_session_program(const ModelExecutable& executable) {
  auto program = materialize_model_executable(executable);
  validate_session_target(executable, program);
  return program;
}

template <typename System>
void configure_instruction_data_arbiter_if_supported(
    System& system, std::size_t issueWidth)
{
  if constexpr (requires(System& candidate) {
                  candidate.ddr_arbiter().set_issue_width(issueWidth);
                })
    system.ddr_arbiter().set_issue_width(issueWidth);
}

bool is_16bit_float(BindingElementType type) {
  return type == BindingElementType::F16 || type == BindingElementType::BF16;
}

float decode_16bit_float(std::uint16_t bits, BindingElementType type) {
  if (type == BindingElementType::BF16)
    return Bf16::from_bits(bits).to_float();
  if (type == BindingElementType::F16)
    return Fp16::from_bits(bits).to_float();
  throw std::logic_error("model value is not a 16-bit float");
}

std::uint16_t encode_16bit_float(float value, BindingElementType type) {
  if (type == BindingElementType::BF16)
    return Bf16::from_float(value).bits();
  if (type == BindingElementType::F16)
    return Fp16::from_float(value).bits();
  throw std::logic_error("model value is not a 16-bit float");
}

const BinaryBinding &find_binding(const BinaryProgram &program,
                                  BindingAccess access, std::uint32_t index) {
  for (const BinaryBinding &binding : program.bindings)
    if (binding.access == access && binding.index == index)
      return binding;
  throw std::logic_error(
      "session plan references a missing executable binding");
}

const ModelTensor &find_tensor(const ModelPackage &package,
                               const std::string &name) {
  for (const ModelTensor &tensor : package.tensors)
    if (tensor.name == name)
      return tensor;
  throw std::logic_error(
      "executable scale relocation requires a model tensor input");
}

const ModelBindingRef &find_input_ref(const ModelInvocation &invocation,
                                      std::uint32_t binding_index) {
  for (const ModelBindingRef &input : invocation.inputs)
    if (input.binding_index == binding_index)
      return input;
  throw std::logic_error(
      "executable scale relocation references an unbound input");
}

std::size_t element_count(const std::vector<std::uint64_t> &shape) {
  std::size_t result = 1;
  for (const std::uint64_t dimension : shape) {
    if (dimension > std::numeric_limits<std::size_t>::max() / result)
      throw std::overflow_error("model tensor shape is too large");
    result *= static_cast<std::size_t>(dimension);
  }
  return result;
}

std::size_t element_size(BindingElementType type) {
  switch (type) {
  case BindingElementType::I8:
    return 1;
  case BindingElementType::F16:
  case BindingElementType::BF16:
    return 2;
  case BindingElementType::I32:
  case BindingElementType::F32:
    return 4;
  }
  throw std::invalid_argument("model state has an unknown element type");
}

BinaryProgram parameterize_program(const ModelPackage &package,
                                   const ModelInvocation &invocation,
                                   const SessionInvocationPlan &invocation_plan,
                                   BinaryProgram program) {
  const bool report_progress = std::getenv("FTLPU_SESSION_PROGRESS") != nullptr;
  if (!program.scale_relocations.empty())
    throw std::invalid_argument("queue scale relocations require recompilation with native parameter streams");
  std::unordered_set<std::uint64_t> relocated_bindings;
  std::unordered_map<std::uint64_t, std::size_t> relocation_counts;
  std::unordered_map<std::uint64_t, std::pair<std::int64_t, std::int64_t>>
      relocation_address_ranges;
  const auto relocation_key = [](BindingAccess access, std::uint32_t index) {
    return (static_cast<std::uint64_t>(access) << 32) | index;
  };
  for (const BinaryAddressRelocation &relocation :
       program.address_relocations) {
    const auto input = std::find_if(
        invocation_plan.inputs.begin(), invocation_plan.inputs.end(),
        [&](const SessionInputPlan &candidate) {
          return relocation.binding_access == BindingAccess::Input &&
                 candidate.binding_index == relocation.binding_index;
        });
    const auto state = std::find_if(
        invocation_plan.states.begin(), invocation_plan.states.end(),
        [&](const SessionStatePlan &candidate) {
          return relocation.binding_access == BindingAccess::Internal &&
                 candidate.binding_index == relocation.binding_index;
        });
    const bool resident_input =
        input != invocation_plan.inputs.end() &&
        input->transfer == SessionTransferKind::Resident;
    if (!resident_input && state == invocation_plan.states.end())
      continue;
    const BindingAccess access = relocation.binding_access;
    const std::uint64_t key = relocation_key(access, relocation.binding_index);
    relocated_bindings.insert(key);
    ++relocation_counts[key];
    const BinaryBinding &original_binding =
        find_binding(program, access, relocation.binding_index);
    const BinaryBinding &resolved_binding =
        resident_input ? input->resolved_binding : state->resolved_binding;
    const std::int64_t delta =
        resolved_binding.base_row - original_binding.base_row;
    auto& relocationQueues = relocation.transport_queue
        ? program.transport_queues : program.queues;
    auto queue =
        std::find_if(relocationQueues.begin(), relocationQueues.end(),
                     [&](const QueueProgram &candidate) {
                       return candidate.kind == relocation.queue_kind &&
                              candidate.index == relocation.queue_index;
                     });
    if (queue == relocationQueues.end() ||
        relocation.command_index >= queue->commands.size())
      throw std::logic_error("address relocation references a missing command");
    QueueCommand &command = queue->commands[relocation.command_index];
    if (relocation.write_port)
      throw std::logic_error(
          "legacy MEM ReadWrite relocation is not supported by "
          "the banked MEM ISA");
    const auto relocate_address = [&](std::size_t sourceAddress) {
      auto [range, inserted] = relocation_address_ranges.try_emplace(
          key, static_cast<std::int64_t>(sourceAddress),
          static_cast<std::int64_t>(sourceAddress));
      if (!inserted) {
        range->second.first = std::min(
            range->second.first, static_cast<std::int64_t>(sourceAddress));
        range->second.second = std::max(
            range->second.second, static_cast<std::int64_t>(sourceAddress));
      }
      const std::int64_t relocated =
          static_cast<std::int64_t>(sourceAddress) + delta;
      if (relocated < 0 || relocated >= program.hardware.sram_depth_rows)
        throw std::logic_error(
            "resident address relocation exceeds physical MEM: binding=" +
            std::to_string(relocation.binding_index) +
            " original_base=" + std::to_string(original_binding.base_row) +
            " resolved_base=" + std::to_string(resolved_binding.base_row) +
            " command_address=" + std::to_string(sourceAddress) +
            " relocated=" + std::to_string(relocated));
      return static_cast<std::size_t>(relocated);
    };

    if (relocation.queue_kind == QueueKind::Mem &&
        is_mem_synchronized_raw_packet_header(command)) {
      auto packet = decode_mem_synchronized_icu_packet(
          *queue, relocation.command_index);
      const auto &header = packet[0].lanes;
      const auto &native = packet[1].lanes;
      const std::size_t count = ((header[0] >> 2) & 0xffffU) + 1;
      const std::size_t tag =
          ((header[0] >> 18) | (header[1] << 14)) & 0xffffU;
      const std::size_t delay = (header[1] >> 2) & 0xffffU;
      constexpr std::uint32_t kStrideMask = (1U << 14) - 1;
      constexpr std::uint32_t kStrideSign = 1U << 13;
      const std::uint32_t strideBits = (header[1] >> 18) & kStrideMask;
      const std::int64_t stride = (strideBits & kStrideSign) == 0
          ? static_cast<std::int64_t>(strideBits)
          : -static_cast<std::int64_t>(
                ((~strideBits) & kStrideMask) + 1);
      const std::size_t reservation = (header[2] & 0x00ffffffU) + 1;
      const auto encoded =
          ((static_cast<isa::EncodedMemInstruction>(native[0]) |
            (static_cast<isa::EncodedMemInstruction>(native[1]) << 32)) >> 2) |
          (static_cast<isa::EncodedMemInstruction>(native[2]) << 62);
      auto instruction = isa::decode_mem_instruction(encoded);
      instruction.address = relocate_address(instruction.address);
      packet = InstructionControlUnit::MemIcu::encode_synchronized_raw_packet(
          count, tag, delay, stride, instruction, reservation);
      const auto commands = encode_mem_synchronized_icu_packet(packet);
      for (std::size_t word = 0; word < commands.size(); ++word)
        queue->commands[relocation.command_index + word] = commands[word];
      continue;
    }


    if (command.instruction_kind != InstructionKind::Mem ||
        command.word_count == 0 || command.word_count > 2)
      throw std::logic_error(
          "address relocation target is not a MEM instruction");
    const isa::EncodedMemInstruction encoded =
        static_cast<isa::EncodedMemInstruction>(command.words[0]) |
        (static_cast<isa::EncodedMemInstruction>(command.words[1]) << 32);
    MemInstruction instruction = isa::decode_mem_instruction(encoded);
    const std::size_t sourceAddress = instruction.address;
    instruction.address = relocate_address(sourceAddress);
    const isa::EncodedMemInstruction patched =
        isa::encode_mem_instruction(instruction);
    command.words[0] = static_cast<std::uint32_t>(patched);
    command.words[1] = static_cast<std::uint32_t>(patched >> 32);
    command.word_count =
        static_cast<std::uint16_t>((patched >> 32) == 0 ? 1 : 2);
  }
  for (const SessionInputPlan &input : invocation_plan.inputs) {
    if (input.transfer != SessionTransferKind::Resident)
      continue;
    const BinaryBinding &original_binding =
        find_binding(program, BindingAccess::Input, input.binding_index);
    const std::uint64_t key =
        relocation_key(BindingAccess::Input, input.binding_index);
    if (report_progress) {
      const auto range = relocation_address_ranges.find(key);
      std::clog << "FTLPU resident relocation: binding=" << input.binding_index
                << " name=" << original_binding.name
                << " base=" << original_binding.base_row << "->"
                << input.resolved_binding.base_row
                << " commands=" << relocation_counts[key];
      if (range != relocation_address_ranges.end())
        std::clog << " address_range=[" << range->second.first << ','
                  << range->second.second << ']';
      std::clog << std::endl;
    }
    if (input.resolved_binding.base_row != original_binding.base_row &&
        !relocated_bindings.contains(key))
      throw std::logic_error(
          "resident binding moved without MEM address relocation: "
          "binding=" +
          std::to_string(input.binding_index) +
          " original_base=" + std::to_string(original_binding.base_row) +
          " resolved_base=" + std::to_string(input.resolved_binding.base_row));
    auto binding =
        std::find_if(program.bindings.begin(), program.bindings.end(),
                     [&](const BinaryBinding &candidate) {
                       return candidate.access == BindingAccess::Input &&
                              candidate.index == input.binding_index;
                     });
    if (binding == program.bindings.end())
      throw std::logic_error(
          "resident session input references a missing binding");
    *binding = input.resolved_binding;
  }
  for (const SessionStatePlan &state : invocation_plan.states) {
    const BinaryBinding &original_binding =
        find_binding(program, BindingAccess::Internal, state.binding_index);
    if (state.resolved_binding.base_row != original_binding.base_row &&
        !relocated_bindings.contains(
            relocation_key(BindingAccess::Internal, state.binding_index)))
      throw std::logic_error(
          "persistent state moved without MEM address relocation: "
          "binding=" +
          std::to_string(state.binding_index));
    auto binding =
        std::find_if(program.bindings.begin(), program.bindings.end(),
                     [&](const BinaryBinding &candidate) {
                       return candidate.access == BindingAccess::Internal &&
                              candidate.index == state.binding_index;
                     });
    if (binding == program.bindings.end())
      throw std::logic_error(
          "persistent session state references a missing binding");
    *binding = state.resolved_binding;
  }
  return program;
}

bool weight_page_overlaps_program(const C2cWeightPage &page,
                                  const BinaryProgram &program) {
  for (const C2cWeightSegment &segment : page.segments) {
    const std::uint64_t segmentBegin = segment.base_row;
    const std::uint64_t segmentEnd = segmentBegin + segment.vector_count;
    const std::uint16_t hemisphereBit =
        static_cast<std::uint16_t>(1u << hemisphere_index(segment.hemisphere));
    for (const BinaryBinding &binding : program.bindings) {
      if (binding.bank != segment.bank ||
          (binding.hemisphere_mask & hemisphereBit) == 0 ||
          std::find(binding.slices.begin(), binding.slices.end(),
                    static_cast<std::uint16_t>(segment.slice)) ==
              binding.slices.end())
        continue;
      const std::uint64_t bindingBegin = binding.base_row;
      const std::uint64_t bindingEnd = bindingBegin + binding.instruction_count;
      if (segmentBegin < bindingEnd && bindingBegin < segmentEnd)
        return true;
    }
  }
  return false;
}

bool region_overlaps_binding(const WeightResidencyRegion &region,
                             const BinaryBinding &binding) {
  if (binding.bank != region.bank ||
      (binding.hemisphere_mask & region.hemisphere_mask) == 0 ||
      binding.instruction_count <= 0)
    return false;
  if (!region.wildcard_slice && !binding.slices.empty() &&
      std::find(binding.slices.begin(), binding.slices.end(), region.slice) ==
          binding.slices.end())
    return false;
  const std::uint64_t bindingBegin = static_cast<std::uint64_t>(
      std::max<std::int64_t>(0, binding.base_row));
  const std::uint64_t stride = static_cast<std::uint64_t>(
      std::max<std::int64_t>(1, binding.address_stride));
  const std::uint64_t bindingEnd = bindingBegin +
      static_cast<std::uint64_t>(binding.instruction_count) * stride;
  return region.row_begin < bindingEnd && bindingBegin < region.row_end;
}

std::uint64_t safe_inter_invocation_prefetch_cycle(
    const BinaryProgram &program,
    std::span<const WeightPrefetchPlan> currentPlans,
    const WeightPrefetchPlan &nextPlan) {
  std::uint64_t safeCycle = 0;
  for (const WeightPrefetchPlan &current : currentPlans)
    if (weight_prefetch_plans_overlap(current, nextPlan))
      safeCycle = std::max(safeCycle, current.release_cycle);

  // Paged bindings have exact release intervals above. Other allocations do
  // not yet carry a release cycle in the binary ABI, so an overlapping range
  // remains live through the executable. This is conservative and keeps the
  // same binary correct when DDR latency changes at runtime.
  for (const BinaryBinding &binding : program.bindings) {
    if (binding.paged_weight)
      continue;
    const bool overlaps = std::any_of(
        nextPlan.regions.begin(), nextPlan.regions.end(),
        [&](const WeightResidencyRegion &region) {
          return region_overlaps_binding(region, binding);
        });
    if (overlaps)
      safeCycle = std::max<std::uint64_t>(safeCycle, program.max_cycle);
  }
  return safeCycle;
}

struct C2cFabricLease {
  std::optional<std::uint16_t> stream_base{};
  std::uint64_t start_cycle{0};
};

C2cFabricLease select_inter_invocation_c2c_fabric(
    const BinaryProgram &program, std::uint64_t earliestCycle) {
  const std::size_t streamCount = program.hardware.streams_per_direction;
  const std::size_t laneCount =
      program.hardware.c2c_streams_per_direction;
  if (laneCount == 0 || laneCount > streamCount ||
      streamCount > hw::kWestStreams)
    throw std::logic_error(
        "invalid target stream geometry for inter-invocation C2C");

  const std::size_t defaultBase = streamCount - laneCount;
  std::size_t releaseOffset = 0;
  if (program.stream_release_cycles.size() ==
      program.hardware.encoded_streams) {
    if (program.hardware.encoded_streams != 2 * streamCount)
      throw std::logic_error(
          "directional stream-release metadata has invalid geometry");
    // C2C RX enters the ordinary fabric through the West stream file.
    releaseOffset = streamCount;
  } else if (program.stream_release_cycles.size() != streamCount) {
    return {AxiProfile::distributed ? std::nullopt : std::optional{static_cast<std::uint16_t>(defaultBase)},
            std::max<std::uint64_t>(
                earliestCycle,
                static_cast<std::uint64_t>(program.max_cycle) + 1)};
  }

  const auto availableAt = [&](std::size_t base) {
    std::uint64_t cycle = earliestCycle;
    for (std::size_t lane = 0; lane < laneCount; ++lane)
      cycle = std::max(
          cycle,
          program.stream_release_cycles.at(releaseOffset + c2cDataStream(lane, base + lane)));
    return cycle;
  };
  std::size_t bestBase = defaultBase;
  std::uint64_t bestCycle = availableAt(bestBase);
  if constexpr (AxiProfile::distributed)
    return {std::nullopt, bestCycle};
  for (std::size_t base = 0; base + laneCount <= streamCount; ++base) {
    const std::uint64_t cycle = availableAt(base);
    if (cycle < bestCycle) {
      bestBase = base;
      bestCycle = cycle;
    }
  }
  return {static_cast<std::uint16_t>(bestBase), bestCycle};
}

WeightPrefetchPlan model_page_plan(const C2cWeightPage &page,
                                   std::uint32_t pageIndex) {
  WeightPrefetchPlan plan;
  plan.page_index = pageIndex;
  plan.bank = page.bank;
  plan.pre_execution = true;
  for (const C2cWeightSegment &segment : page.segments) {
    const auto side = hemisphere_index(segment.hemisphere);
    plan.bytes[side] += static_cast<std::uint64_t>(segment.vector_count) *
                        hw::kPhysicalVectorBytes;
    plan.regions.push_back(WeightResidencyRegion{
        segment.bank,
        static_cast<std::uint16_t>(1u << side),
        segment.slice,
        segment.base_row,
        static_cast<std::uint32_t>(segment.base_row + segment.vector_count),
        false});
  }
  return plan;
}

void verify_c2c_weight_page_residency(C2cDmaSystem &system,
                                      const C2cWeightPage &page) {
  for (std::size_t segmentIndex = 0; segmentIndex < page.segments.size();
       ++segmentIndex) {
    const C2cWeightSegment &segment = page.segments[segmentIndex];
    std::uint64_t source=segment.ddr4_address;
    if(segment.row_index.row_limit) {
      const auto addr=segment.row_index.address;
      const auto vec=system.ddr4().read_vector(addr-addr%hw::kPhysicalVectorBytes);
      std::uint32_t id=0;
      for(unsigned p=0;p<4;++p) {
        const auto lane=addr%hw::kPhysicalVectorBytes+p;
        id|=std::uint32_t(vec.payload[lane/hw::kLanesPerTile][lane%hw::kLanesPerTile])<<(8*p);
      }
      if(id>=segment.row_index.row_limit)throw std::out_of_range("diagnostic indexed weight source");
      source+=std::uint64_t(id)*512;
    }
    for (std::uint32_t row = 0; row < segment.vector_count; ++row) {
      const C2cVector expected = system.ddr4().read_vector(
          source +
          static_cast<std::uint64_t>(row) * hw::kPhysicalVectorBytes);
      for (std::size_t tile = 0; tile < hw::kTileRows; ++tile)
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
          const std::uint8_t actual = system.chip().read_mem_sram_lane_byte(
              segment.hemisphere, segment.slice, segment.bank, tile,
              segment.base_row + row, lane);
          if (actual != expected.payload[tile][lane])
            throw std::runtime_error(
                "inter-invocation C2C residency verification failed: layer=" +
                std::to_string(page.layer) + " segment=" +
                std::to_string(segmentIndex) + " hemisphere=" +
                std::to_string(hemisphere_index(segment.hemisphere)) +
                " slice=" + std::to_string(segment.slice) + " bank=" +
                std::to_string(segment.bank) + " row=" +
                std::to_string(segment.base_row + row) + " tile=" +
                std::to_string(tile) + " lane=" + std::to_string(lane));
        }
    }
  }
}

bool has_compiler_mem_sync(const BinaryProgram &program) {
  for (const auto &queue : program.queues)
    if (queue.kind == QueueKind::Mem)
      for (const auto &command : queue.commands)
        if (is_mem_synchronized_raw_packet_header(command)) return true;
  return false;
}

void preserve_compiler_mem_sync(BinaryProgram &compiled,
                               const BinaryProgram &linked) {
  // Runtime packing has the concrete page segments and is authoritative for
  // executable MEM_WRITE_SYNC packets.  Compiler MEM_READ_SYNC packets belong
  // to the later KV page-out path, so restore each one over the one-word NOP
  // placeholder created by without_compiled_mem_read_sync().  The relocation
  // already points at that placeholder; inserting the continuation word only
  // requires shifting later relocations on the same queue.
  BinaryProgram restored = linked;
  constexpr std::size_t words =
      InstructionControlUnit::MemIcu::synchronized_packet_word_count;
  for (const BinaryAddressRelocation &sourceRelocation :
       compiled.address_relocations) {
    if (sourceRelocation.queue_kind != QueueKind::Mem)
      continue;
    const auto sourceQueue = std::ranges::find_if(compiled.queues,
        [&](const QueueProgram &candidate) {
          return candidate.kind == QueueKind::Mem
              && candidate.index == sourceRelocation.queue_index;
        });
    if (sourceQueue == compiled.queues.end()
        || sourceRelocation.command_index >= sourceQueue->commands.size()
        || !is_mem_synchronized_raw_packet_header(
            sourceQueue->commands[sourceRelocation.command_index]))
      continue;
    const auto packet = decode_mem_synchronized_icu_packet(
        *sourceQueue, sourceRelocation.command_index);
    const auto &native = packet[1].lanes;
    const auto encoded =
        ((static_cast<isa::EncodedMemInstruction>(native[0])
          | (static_cast<isa::EncodedMemInstruction>(native[1]) << 32))
            >> 2)
        | (static_cast<isa::EncodedMemInstruction>(native[2]) << 62);
    if (isa::decode_mem_instruction(encoded).opcode != MemOpcode::Read)
      continue;

    auto targetQueue = std::ranges::find_if(restored.queues,
        [&](const QueueProgram &candidate) {
          return candidate.kind == QueueKind::Mem
              && candidate.index == sourceRelocation.queue_index;
        });
    const auto reservation = (packet[0].lanes[2] & 0x00ffffffU) + 1;
    const auto isMatchingPlaceholder = [&](std::size_t commandIndex) {
      if (targetQueue == restored.queues.end()
          || commandIndex >= targetQueue->commands.size())
        return false;
      const auto &command = targetQueue->commands[commandIndex];
      if (isa::decode_icu_command_opcode(command.command)
          != isa::IcuCommandOpcode::Nop)
        return false;
      if (is_icu_control_raw_word_command(command)) {
        const auto control = decode_icu_control_raw_word(command);
        return control.opcode == IcuControlOpcode::Nop
            && control.count == reservation;
      }
      return command.instruction_kind == InstructionKind::None
          && command.word_count == 0 && command.extension_words.empty()
          && isa::decode_icu_nop_cycles(command.command) == reservation;
    };
    auto targetRelocation = std::ranges::find_if(
        restored.address_relocations,
        [&](const BinaryAddressRelocation &candidate) {
          return candidate.binding_index == sourceRelocation.binding_index
              && candidate.binding_access
                  == sourceRelocation.binding_access
              && candidate.queue_kind == QueueKind::Mem
              && candidate.queue_index == sourceRelocation.queue_index
              && isMatchingPlaceholder(candidate.command_index);
        });
    if (targetQueue == restored.queues.end())
      throw std::logic_error(
          "runtime C2C plan lost a compiler MEM_READ_SYNC queue");
    const auto commands = encode_mem_synchronized_icu_packet(packet);
    if (targetRelocation == restored.address_relocations.end()) {
      BinaryAddressRelocation restoredRelocation = sourceRelocation;
      restoredRelocation.command_index = static_cast<std::uint32_t>(
          targetQueue->commands.size());
      targetQueue->commands.insert(targetQueue->commands.end(),
          commands.begin(), commands.end());
      restored.address_relocations.push_back(restoredRelocation);
      continue;
    }
    const std::size_t placeholder = targetRelocation->command_index;
    const auto &placeholderCommand = targetQueue->commands[placeholder];
    std::optional<std::size_t> placeholderCycles;
    if (isa::decode_icu_command_opcode(placeholderCommand.command)
        == isa::IcuCommandOpcode::Nop) {
      if (is_icu_control_raw_word_command(placeholderCommand)) {
        const auto control = decode_icu_control_raw_word(placeholderCommand);
        if (control.opcode == IcuControlOpcode::Nop)
          placeholderCycles = control.count;
      } else if (placeholderCommand.instruction_kind
                     == InstructionKind::None
                 && placeholderCommand.word_count == 0
                 && placeholderCommand.extension_words.empty()) {
        placeholderCycles =
            isa::decode_icu_nop_cycles(placeholderCommand.command);
      }
    }
    if (!placeholderCycles || *placeholderCycles != reservation)
      throw std::logic_error(
          "runtime C2C plan changed a compiler MEM_READ_SYNC placeholder");
    targetQueue->commands[placeholder] = commands[0];
    targetQueue->commands.insert(
        targetQueue->commands.begin() + placeholder + 1,
        commands.begin() + 1, commands.end());
    const auto shiftLater = [&](auto &relocations) {
      for (auto &relocation : relocations)
        if (relocation.queue_kind == QueueKind::Mem
            && relocation.queue_index == sourceRelocation.queue_index
            && relocation.command_index > placeholder)
          relocation.command_index += static_cast<std::uint32_t>(words - 1);
    };
    shiftLater(restored.address_relocations);
    shiftLater(restored.scale_relocations);
  }
  compiled = std::move(restored);
}

bool linked_queue_done(InstructionControlUnit &icu,
                       const QueueProgram &queue) {
  if (queue.commands.empty()) return true;
  switch (queue.kind) {
  case QueueKind::Mem:
    return icu.mem_iq(queue.index).done();
  case QueueKind::MxmLoad:
  case QueueKind::MxmCompute:
  case QueueKind::MxmDequant:
        throw std::invalid_argument("MXM has no distributed ICU location");
  case QueueKind::Vxm:
    return icu.vxm_iq(queue.index).done();
  case QueueKind::SxmTranspose:
    return icu.sxm_transpose_iq(
        static_cast<Hemisphere>(queue.index)).done();
  case QueueKind::SxmPermute:
    return icu.sxm_permute_iq(
        static_cast<Hemisphere>(queue.index)).done();
  case QueueKind::C2cDma:
    return icu.c2c_dma_iq(
        static_cast<Hemisphere>(queue.index)).done();
  case QueueKind::C2cTx:
    return icu.c2c_tx_iq(
        static_cast<Hemisphere>(queue.index)).done();
  case QueueKind::C2cRx:
    return icu.c2c_rx_iq(
        static_cast<Hemisphere>(queue.index)).done();
  case QueueKind::Routing:
    return icu.routing_iq().done();
  }
  throw std::logic_error("unknown linked ICU queue kind");
}

class IndexedReadTrace {
public:
  explicit IndexedReadTrace(C2cDmaSystem* system) : system_(system) { enable(true); }
  ~IndexedReadTrace() { enable(false); }
  IndexedReadTrace(const IndexedReadTrace&) = delete;
  IndexedReadTrace& operator=(const IndexedReadTrace&) = delete;
private:
  void enable(bool active) {
    if (system_) for (auto side : {Hemisphere::East, Hemisphere::West})
      system_->dma(side).enable_cycle_trace(active);
  }
  C2cDmaSystem* system_;
};

template <class DmaSystem>
void record_indexed_reads(CModelRuntime& runtime, DmaSystem& system,
                          std::size_t cycle, const char* readResource) {
  if constexpr (requires { system.dma(Hemisphere::East).last_cycle_trace().front().instruction.row_index; })
  for (auto side : {Hemisphere::East, Hemisphere::West}) {
    for (const auto& event : system.dma(side).last_cycle_trace()) {
      const auto index = dma_row_index(event.instruction);
      if (!index.row_limit) continue;
      const std::string_view stage(event.stage);
      const bool resolved = stage == "row_index_resolved";
      if (!resolved && stage != "ddr_read_request") continue;
      std::string detail = "index_ddr=" + std::to_string(index.address)
          + " address=" + std::to_string(event.address);
      if (resolved) detail += " row=" + std::to_string(event.tag);
      runtime.record_execution_trace_interval(cycle, cycle + 1,
          resolved ? "C2C.IndexResolved" : readResource, detail);
    }
  }
}

bool linked_program_done(C2cDmaSystem &system,
                         const BinaryProgram &program) {
  auto &icu = system.chip().icu();
  for (const auto& image : program.native_compute_images) {
    if (image.kind == NativeComputeImage::Kind::Vxm && !icu.native_vxm_iq().done()) return false;
    if (image.kind == NativeComputeImage::Kind::Mxm && !icu.native_mxm_iq(image.unit).done()) return false;
  }
  return std::ranges::all_of(program.queues, [&](const QueueProgram &queue) {
    return linked_queue_done(icu, queue);
  }) && (!program.common_barrier_protocol || (icu.common_barriers_done()
      && std::ranges::all_of(program.transport_queues, [&](const auto& queue) {
          return icu.mem_transport_iq(queue.index).done();
      })));
}

} // namespace

ModelSession::ModelSession(TspSliceSystem &system) : runtime_(system) {}

ModelSession::ModelSession(C2cDmaSystem &system)
    : runtime_(system,
               [this, &system](TspSliceSystem::LogSinks sinks) {
                 system.tick(sinks);
                 observe_weight_page_tick();
                 // A cycle-zero launch tag belongs to the installed program.
                 // The runtime delivers BARR tags once all images are committed.
                 if (system.program_loader().busy() && !runtime_.common_barrier_protocol())
                   return;
                 observe_executable_weight_page_tick();
                 release_due_executable_weight_pages();
               }),
      c2c_system_(&system),
      weight_pager_(std::make_unique<C2cWeightPager>(system)) {}

void ModelSession::set_ddr_latency_perturbation(std::uint32_t extra, std::uint32_t seed) {
  if(loaded_) throw std::logic_error("DDR latency must be configured before loading a model package");
  ddr_latency_perturbation_=std::pair{extra,seed};
}

void ModelSession::set_ddr_peak_bandwidth_mbytes_per_second(
    std::uint32_t bandwidth) {
  if (loaded_)
    throw std::logic_error(
        "DDR bandwidth must be configured before loading a model package");
  if (bandwidth == 0)
    throw std::invalid_argument("DDR bandwidth must be non-zero");
  ddr_peak_bandwidth_mbytes_per_second_override_ = bandwidth;
}

ExecutableHardwareConfig ModelSession::effective_external_transport(
    const ExecutableHardwareConfig &hardware) const {
  ExecutableHardwareConfig effective = hardware;
  if (ddr_peak_bandwidth_mbytes_per_second_override_)
    effective.ddr_peak_bandwidth_mbytes_per_second =
        *ddr_peak_bandwidth_mbytes_per_second_override_;
  return effective;
}

void ModelSession::enable_online_stats(bool enabled) {
  if (loaded_) throw std::logic_error("select online statistics before session load");
  collect_stats_ = enabled;
  runtime_.enable_online_stats(enabled);
}

void OnlinePerformance::add_launch(std::uint64_t begin, std::uint64_t cycles,
                                   const ComputeCounters& counts,
                                   const ExecutableHardwareConfig& hardware) {
  const auto units = hardware.hemispheres * hardware.mxms_per_hemisphere;
  if (!units || !hardware.vxm_alus ||
      (launches && (units != mxm_units || hardware.vxm_alus + 8 != vxm_units)))
    throw std::logic_error("online statistics require a consistent compute topology");
  // ModelSession launches are serialized, although the transfers they
  // initiate may overlap. Do not sum intersecting invocation intervals.
  if (begin < end || counts.idle_page_wait > counts.page_wait ||
      counts.page_wait > cycles || counts.mxm_slots > units * cycles ||
      counts.vxm_slots > (hardware.vxm_alus + 8) * cycles)
    throw std::logic_error("inconsistent online launch interval or slot counts");
  mark_input(begin);
  ++launches;
  mxm_units = units;
  vxm_units = hardware.vxm_alus + 8;
  invocation_cycles += cycles;
  compute.mxm_slots += counts.mxm_slots;
  compute.vxm_slots += counts.vxm_slots;
  compute.page_wait += counts.page_wait;
  compute.idle_page_wait += counts.idle_page_wait;
  end = ready = begin + cycles;
}

void ModelSession::enable_execution_trace(bool enabled) noexcept {
  execution_trace_enabled_ = enabled;
  execution_trace_has_segment_ = false;
  execution_trace_cycle_cursor_ = 0;
  runtime_.enable_execution_trace(enabled);
}

void ModelSession::write_execution_trace_csv(
    const std::filesystem::path &path) const {
  runtime_.write_execution_trace_csv(path);
}

void ModelSession::enable_mem_execution_trace(bool enabled) noexcept {
  mem_execution_trace_enabled_ = enabled;
  execution_trace_has_segment_ = false;
  execution_trace_cycle_cursor_ = 0;
  runtime_.enable_mem_execution_trace(enabled);
}

void ModelSession::stream_mem_execution_trace_csv(
    const std::filesystem::path &path) {
  mem_execution_trace_enabled_ = true;
  execution_trace_has_segment_ = false;
  execution_trace_cycle_cursor_ = 0;
  runtime_.stream_mem_execution_trace_csv(path);
}

void ModelSession::write_mem_execution_trace_csv(
    const std::filesystem::path &path) const {
  runtime_.write_mem_execution_trace_csv(path);
}

void ModelSession::configure_external_transport(
    const ExecutableHardwareConfig &hardware) {
  if (c2c_system_ == nullptr)
    throw std::logic_error(
        "ModelSession external transfers require C2cDmaSystem");

  c2c_bytes_per_stream_per_cycle_ =
      hardware.c2c_bytes_per_stream_per_cycle;

  SystemHardwareConfiguration cmodelHardware;
  // Transport setup must preserve the device's RCU and VXM Top-K capability.
  cmodelHardware.routing = c2c_system_->chip().hardware_configuration().routing;
  cmodelHardware.sram_depth_rows = hardware.sram_depth_rows;
  cmodelHardware.mxms_per_hemisphere = hardware.mxms_per_hemisphere;
  cmodelHardware.mxm_weight_buffers = hardware.mxm_weight_buffers;
  cmodelHardware.vxm_alus = hardware.vxm_alus;
  cmodelHardware.c2c_streams_per_direction =
      hardware.c2c_streams_per_direction;
  cmodelHardware.mxm_local_dequant_enabled =
      hardware.mxm_local_dequant_enabled != 0;
  cmodelHardware.mxm_weight_activation_overlap_enabled =
      hardware.mxm_weight_activation_overlap_enabled != 0;
  c2c_system_->chip().configure_hardware(cmodelHardware);

  Ddr4Config ddr;
  ddr.beat_bytes = hardware.c2c_bytes_per_stream_per_cycle;
  ddr.read_latency_cycles = hardware.ddr_read_latency_cycles;
  ddr.write_latency_cycles = hardware.ddr_write_latency_cycles;
  ddr.read_latency_jitter_cycles =
      hardware.ddr_read_latency_jitter_cycles;
  ddr.write_latency_jitter_cycles =
      hardware.ddr_write_latency_jitter_cycles;
  ddr.request_queue_depth = hardware.ddr_request_queue_depth;
  // The AXI profile shares DDR service between D and I ports. Its transfer
  // width is a physical limit, independent of the number of active D lanes.
  if constexpr (!AxiProfile::distributed)
    ddr.transfer_channels = static_cast<std::size_t>(hardware.hemispheres) *
                            hardware.c2c_streams_per_direction;
  ddr.lpu_clock_hz =
      static_cast<std::uint64_t>(hardware.lpu_clock_mhz) * 1'000'000;
  ddr.peak_bandwidth_bytes_per_second =
      static_cast<std::uint64_t>(
          hardware.ddr_peak_bandwidth_mbytes_per_second) *
      1'000'000;
  ddr.latency_random_seed = hardware.ddr_latency_random_seed;
  if(ddr_latency_perturbation_) {
    ddr.read_latency_cycles+=ddr_latency_perturbation_->first;
    ddr.latency_random_seed=ddr_latency_perturbation_->second;
  }
  c2c_system_->ddr4().configure(ddr);
  configure_instruction_data_arbiter_if_supported(
      *c2c_system_, ddr.transfer_channels);
}

void ModelSession::submit_input_page(const C2cWeightPage& page, const std::string& traceResource,
                                     std::string traceDetail) {
  if (!c2c_system_->can_load_program()) {
    const auto& loader=c2c_system_->program_loader();
    throw std::logic_error("input C2C program cannot start: "+traceDetail
        +" cycle="+std::to_string(c2c_system_->cycle())+" loader_busy="+std::to_string(loader.busy())
        +" started="+std::to_string(loader.started())+" kernel_done="+std::to_string(loader.kernel_done())
        +" queues_done="+std::to_string(c2c_system_->chip().icu().program_queues_done())
        +" fu_drained="+std::to_string(c2c_system_->chip().program_resources_drained())
        +" ddr_drained="+std::to_string(c2c_system_->ddr4().drained()));
  }
  c2c_system_->clear_completed_program();
  weight_pager_->enqueue(page);
  pre_execution_icu_programs_.push_back(
      weight_pager_->last_enqueued_program());
  const std::size_t beginCycle = c2c_system_->cycle();
  std::size_t vectors = 0;
  for (const auto &segment : page.segments)
    vectors += segment.vector_count;
  const std::size_t transferCycles = wait_for_standalone_weight_page(
      std::max<std::size_t>(4096, vectors * 64));
  if (collect_stats_ && transferCycles &&
      (traceResource == "C2C.HostInput" || traceResource == "C2C.StatePageIn"))
    stats_.online.mark_input(execution_trace_cycle_cursor_ - transferCycles);
  if (execution_trace_enabled_ && transferCycles != 0) {
    runtime_.record_execution_trace_interval(
        0, static_cast<std::int64_t>(transferCycles),
        traceResource, std::move(traceDetail));
  }
  stats_.c2c_ingress_cycles += c2c_system_->cycle() - beginCycle;
  stats_.c2c_ingress_bytes += vectors * hw::kPhysicalVectorBytes;
  weight_pager_->retire();
}

#include "resident_column_session.inc"

bool ModelSession::try_batch_planar_inputs(const BinaryProgram& program, const SessionInvocationPlan& plan) {
  // A controller with no page rendezvous may still batch standalone
  // uploads before launch. check_resident_columns already proved that
  // none of these immutable inputs touch a live producer. The old path
  // for DDR views and paged weights remains single-bank.
  // A stateless producer can carry the common protocol even without a
  // single weight page. A validated retained input then allows disjoint
  // bank batches before program load. Each batch still fully drains.
  const bool residentOnly = (!resident_imports_.empty() || !retained_inputs_.empty()) &&
                            program.weight_page_uses.empty() && ddr_inputs_.empty() &&
                            (!program.common_barrier_protocol || !checked_inputs_.empty());
  if (!weight_pager_ || !c2c_system_ || (!program.common_barrier_protocol && !residentOnly) ||
      program.native_compute_images.empty() || !program.routing_descriptors.empty() ||
      !plan.states.empty() || !prefetched_inputs_.empty() ||
      std::getenv("FTLPU_DISABLE_PLANAR_INPUT_BATCH")) return false;
  // A proven in-place alias issues no MEM command. It can coexist with
  // a batch only if every uploaded span is outside its live rows. All
  // alias validation, lifetime bookkeeping and accounting still run.
  bool checkedAliases=false;
  std::vector<const SessionInputPlan*> hosts, columns;
  std::optional<std::uint16_t> bank;
  for (const auto& input : plan.inputs) {
    const auto& b = find_binding(program, BindingAccess::Input, input.binding_index);
    // These destinations have already been checked against every host load.
    if (resident_imports_.contains(input.value)) continue;
    if (table_inputs_.contains(input.value) ||
        indexed_weights_.contains(input.value) || b.role == "prefetch.input") return false;
    if (input.transfer == SessionTransferKind::DeviceAlias) {
      if (!checkedAliases && !planar_ingress::static_image(program)) return false;
      checkedAliases=true;
      const auto prior=device_values_.find(input.value);
      if (prior==device_values_.end() || prior->second.target_abi!=program.target_abi ||
          b.layout!=BindingLayout::Fp16PairPlanar || b.element_type!=BindingElementType::BF16 ||
          !bindings_physically_alias(prior->second.binding,b) ||
          prior->second.binding.word_lane_rotation || !prior->second.binding.pieces.empty() ||
          prior->second.binding.paged_weight || prior->second.binding.initializer!=BindingInitializer::None ||
          !planar_ingress::independent(program,b)) return false;
      continue;
    }
    if (input.transfer == SessionTransferKind::WeightPage && b.paged_weight) continue;
    if (input.transfer != SessionTransferKind::HostUpload || b.paged_weight ||
        (b.layout != BindingLayout::Fp16PairPlanar && b.layout != BindingLayout::Fp32QuadPlanar &&
         b.layout != BindingLayout::Fp32ScalarBroadcastPlanar) || (!residentOnly && bank && *bank != b.bank))
      return false;
    bank = b.bank;
    if (const auto src = ddr_inputs_.find(input.value); src != ddr_inputs_.end()) {
      if (!batch_columns_ || !src->second.first_column) return false;
      columns.push_back(&input);
    } else {
      hosts.push_back(&input);
    }
  }
  if (hosts.size() < 2) return false;
  struct HostGroup {
    std::vector<PackedWeightImage> images;
    std::string ids;
    PlanarInputBatch plan;
    std::optional<WeightDdrLayout> placement;
    std::uint64_t start{};
  };
  std::map<std::uint16_t, HostGroup> groups;
  for (const auto* input : hosts) {
    const auto& b = find_binding(program, BindingAccess::Input, input->binding_index);
    auto& group = groups[b.bank];
    group.images.push_back(pack_binding_image(b, resolve_value(input->value), program.hardware));
    if (!group.ids.empty()) group.ids += '+';
    group.ids += std::to_string(b.index);
  }
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
  constexpr bool allowInputWaves = true;
#else
  constexpr bool allowInputWaves = false;
#endif
  // Validate every bank and reserve disjoint DDR extents before the
  // first byte of any batch is written. Each page drains independently.
  const char *layout = std::getenv("FTLPU_WEIGHT_DDR_LAYOUT");
  const bool spread = uses_banked_ddr(c2c_system_->ddr4().config()) &&
                      (!layout || std::string_view(layout) == "AUTO");
  auto next = executable_ddr4_address_;
  for (auto& [id, group] : groups) {
    auto batch = plan_planar_input_batch(group.images, id, program.hardware, next,
                                         allowInputWaves, residentOnly && spread);
    if (!batch) return false;
    group.start = next;
    group.plan = std::move(*batch);
    if (spread)
      group.placement = spread_planar_input_wave(next, group.plan,
          encodableC2cRoutes(program.hardware.c2c_streams_per_direction));
    next = group.placement ? group.placement->end : next + group.plan.bytes;
  }

  std::vector<ColumnLoad> loads;
  for (const auto* input : columns) {
    const auto& b = find_binding(program, BindingAccess::Input, input->binding_index);
    const auto& src = ddr_inputs_.at(input->value);
    auto resolved = resolve_ddr_input(*src.source, b, program.hardware, src.byte_offset, src.first_column);
    if (resolved.placements.empty()) throw std::logic_error("empty DDR column view");
    for (std::size_t i = 0; i < resolved.placements.size(); ++i)
      loads.push_back({b.index, resolved.placements[i], resolved.addresses.at(i)});
  }
  if (!columns.empty() && groups.size() != 1) return false;
  auto transfers = plan_column_loads(loads, groups.begin()->second.plan, *bank, program.hardware,
                                     executable_ddr4_address_, columns.size());
  if (!transfers) return false;

  std::size_t wave = 0;
  for (const auto& entry : groups) {
    const auto& group = entry.second;
    auto address = group.start;
    for (std::size_t i = 0; i < group.plan.fragments.size(); ++i) {
      if (group.placement) address = group.placement->addresses[i];
      const auto data = group.plan.fragments[i];
      for (std::size_t offset = 0; offset < data.size(); offset += hw::kPhysicalVectorBytes) {
        C2cVector payload;
        for (std::size_t byte = 0; byte < hw::kPhysicalVectorBytes; ++byte)
          payload.payload[byte / hw::kLanesPerTile][byte % hw::kLanesPerTile] = data[offset + byte];
        c2c_system_->ddr4().initialize_vector(address, payload);
        address += hw::kPhysicalVectorBytes;
      }
    }
  }
  executable_ddr4_address_ = next;
  for (const auto& entry : groups) {
    const auto& group = entry.second;
    for (const auto& page : group.plan.pages) {
      std::size_t bytes = 0;
      for (const auto& s : page.segments) bytes += s.vector_count * hw::kPhysicalVectorBytes;
      submit_input_page(page, "C2C.HostInput", "bindings=" + group.ids + " wave=" +
          std::to_string(wave++) + " physical_bytes=" + std::to_string(bytes));
    }
  }
  stats_.host_uploads += hosts.size();
  wave = 0;
  std::map<std::tuple<std::uint16_t, std::uint16_t, std::uint32_t>, std::uint32_t> owner;
  for (const auto& load : loads) {
    const auto& s = load.target;
    owner[{s.hemisphere, s.slice, s.base_row}] = load.binding;
  }
  for (const auto& page : *transfers) {
    submit_input_page(page, "C2C.StatePageIn", "columns=" + std::to_string(columns.size()) +
        " wave=" + std::to_string(wave++));
    for (const auto& s : page.segments)
      ddr_input_segments_.emplace_back(
          owner.at({static_cast<std::uint16_t>(s.hemisphere), s.slice, s.base_row}), s);
  }
  return true;
}

void ModelSession::upload_binding_through_c2c(
    const BinaryBinding &binding, std::span<const std::uint8_t> data,
    const ExecutableHardwareConfig &hardware, std::string traceResource,
    std::string traceDetail, const StoredDdrBinding* stored, std::uint64_t logicalOffset,
    std::optional<std::uint64_t> firstColumn) {
  if (c2c_system_ == nullptr || !weight_pager_)
    throw std::logic_error(
        "LPU input cannot bypass C2C in this ModelSession");
  PackedWeightImage image;
  std::vector<std::uint64_t> storedAddresses;
  try {
    if (stored) {
      auto plan = resolve_ddr_input(*stored, binding, hardware, logicalOffset, firstColumn);
      image.segments = std::move(plan.placements);
      storedAddresses = std::move(plan.addresses);
    } else {
      image = pack_binding_image(binding, data, hardware);
    }
  } catch (const std::exception &error) {
    throw std::runtime_error(
        "failed to pack C2C input binding=" +
        std::to_string(binding.index) + " role=" + binding.role +
        " base_row=" + std::to_string(binding.base_row) + " rows=" +
        std::to_string(binding.instruction_count) + ": " + error.what());
  }
  if (image.segments.empty())
    throw std::logic_error("packed C2C input has no physical SRAM segments");

  if (!stored)
    checked_c2c_image_end(executable_ddr4_address_, image.segments);
  const bool striped=binding.layout==BindingLayout::Fp16MxmBankStripedBlock4PartitionDistributed16;
  for(std::uint16_t parity=0;parity<(striped?2:1);++parity) {
  const auto transferBank=static_cast<std::uint16_t>(binding.bank^parity);
  C2cWeightPage page;
  page.bank = transferBank;
  std::array<std::array<std::uint64_t, hw::kC2cStreamsPerDirection>,
             hw::kHemispheres>
      laneLoads{};
  const auto laneCount = configure_host_input_routes(page, hardware.c2c_streams_per_direction);
  for (std::size_t i = 0; i < image.segments.size(); ++i) {
    const auto& source = image.segments[i];
    const auto sourceBank=binding.bank ^ (striped?((source.base_row-binding.base_row)/4)%2:0);
    if(sourceBank!=transferBank)continue;
    const auto side = static_cast<std::size_t>(source.hemisphere);
    if (side >= hardware.hemispheres || laneCount == 0)
      throw std::logic_error("packed C2C input has an invalid hemisphere");
    const auto lane = static_cast<std::size_t>(std::distance(
        laneLoads[side].begin(),
        std::min_element(laneLoads[side].begin(),
                         laneLoads[side].begin() + laneCount)));
    const std::uint64_t bytes =
        static_cast<std::uint64_t>(source.vector_count) *
        hw::kPhysicalVectorBytes;
    const std::uint64_t ddrAddress = stored ? storedAddresses[i] : executable_ddr4_address_;
    if (!stored) for (std::uint32_t vector = 0; vector < source.vector_count; ++vector) {
      C2cVector payload;
      const std::size_t offset =
          static_cast<std::size_t>(source.byte_offset) +
          static_cast<std::size_t>(vector) * hw::kPhysicalVectorBytes;
      for (std::size_t byte = 0; byte < hw::kPhysicalVectorBytes; ++byte)
        payload.payload[byte / hw::kLanesPerTile]
                       [byte % hw::kLanesPerTile] = image.data[offset + byte];
      c2c_system_->ddr4().initialize_vector(
          ddrAddress + vector * hw::kPhysicalVectorBytes, payload);
    }
    page.segments.push_back(C2cWeightSegment{
        static_cast<Hemisphere>(source.hemisphere), source.slice,
        transferBank, source.base_row, static_cast<std::uint16_t>(lane),
        ddrAddress, source.vector_count});
    if (stored) ddr_input_segments_.emplace_back(binding.index,page.segments.back());
    laneLoads[side][lane] += source.vector_count;
    if (!stored) executable_ddr4_address_ += bytes;
  }

  submit_input_page(page, traceResource, traceDetail + (traceDetail.empty() ? "" : " ") +
      "binding=" + std::to_string(binding.index) + " role=" + binding.role +
      " bytes=" + std::to_string(binding.byte_size));
  }
}

std::vector<std::uint8_t> ModelSession::download_binding_through_c2c(
    const BinaryBinding &binding,
    const ExecutableHardwareConfig &hardware,
    const BinaryProgram *compilerProgram, StoredDdrBinding* retained) {
  if (c2c_system_ == nullptr)
    throw std::logic_error(
        "LPU output cannot bypass C2C in this ModelSession");
  if (std::any_of(binding.pieces.begin(), binding.pieces.end(),
          [&](const auto& piece) { return piece.bank != binding.bank; })) {
    if (compilerProgram != nullptr)
      throw std::logic_error("mixed-bank pieces are diagnostic outputs, not persistent state");
    const auto groups = validated_native_output_banks(binding, hardware);
    const auto striped = BindingLayout::Fp16MxmBankStripedBlock4PartitionDistributed16;
    if (binding.layout == striped || std::any_of(binding.pieces.begin(), binding.pieces.end(),
            [striped](const auto& piece) { return piece.layout == striped; })) {
      // These pieces derive the bank for each row from their own base address.
      std::vector<std::uint8_t> result;
      result.reserve(binding.byte_size);
      for (const auto& piece : binding.pieces) {
        auto data = download_binding_through_c2c(piece, hardware, nullptr, retained);
        result.insert(result.end(), data.begin(), data.end());
      }
      return result;
    }
    // Consecutive physical rows from different logical pieces can share a DMA
    // burst. Keep the existing per-bank FIFO/ICU limits and scatter the returned
    // bytes into logical order only after that bank's C2C reads have completed.
    std::vector<std::uint8_t> result(binding.byte_size);
    for (const auto& [bank, group] : groups) {
      const auto bytes = download_binding_through_c2c(group, hardware, nullptr, retained);
      std::size_t src = 0, dst = 0;
      for (const auto& piece : binding.pieces) {
        if (piece.bank == bank) {
          std::copy_n(bytes.data() + src, piece.byte_size, result.data() + dst);
          src += piece.byte_size;
        }
        dst += piece.byte_size;
      }
    }
    return result;
  }
  const std::vector<std::uint8_t> zero(
      static_cast<std::size_t>(binding.byte_size), 0);
  PackedWeightImage image = pack_binding_image(binding, zero, hardware);
  const auto retainedBase = executable_ddr4_address_;

  const auto segmentBank=[&](const PackedWeightSegment& segment) {
    return binding.bank ^ (binding.layout==BindingLayout::Fp16MxmBankStripedBlock4PartitionDistributed16 ? ((segment.base_row-binding.base_row)/4)%2 : 0);
  };
  if (image.segments.empty())
    throw std::logic_error("packed C2C output has no physical SRAM segments");

  const ExecutableHardwareConfig runtimeHardware =
      effective_external_transport(hardware);

  struct CompiledReadSegment {
    std::size_t queue{0};
    InstructionControlUnit::MemIcu::EncodedSynchronizedPacket packet{};
    MemInstruction instruction{};
    std::size_t count{0};
    std::size_t tag{0};
    bool used{false};
  };
  std::vector<CompiledReadSegment> compiledReads;
  if (compilerProgram != nullptr) {
    for (const BinaryAddressRelocation &relocation :
         compilerProgram->address_relocations) {
      if (relocation.binding_access != BindingAccess::Internal ||
          relocation.binding_index != binding.index ||
          relocation.queue_kind != QueueKind::Mem)
        continue;
      const auto& readQueues = relocation.transport_queue
          ? compilerProgram->transport_queues : compilerProgram->queues;
      const auto queue = std::find_if(
          readQueues.begin(), readQueues.end(),
          [&](const QueueProgram &candidate) {
            return candidate.kind == QueueKind::Mem &&
                   candidate.index == relocation.queue_index;
          });
      if (queue == readQueues.end() ||
          relocation.command_index >= queue->commands.size() ||
          !is_mem_synchronized_raw_packet_header(
              queue->commands[relocation.command_index]))
        continue;
      const auto packet = decode_mem_synchronized_icu_packet(
          *queue, relocation.command_index);
      const auto &header = packet[0].lanes;
      const auto &native = packet[1].lanes;
      const auto encoded =
          ((static_cast<isa::EncodedMemInstruction>(native[0]) |
            (static_cast<isa::EncodedMemInstruction>(native[1]) << 32)) >> 2) |
          (static_cast<isa::EncodedMemInstruction>(native[2]) << 62);
      const auto instruction = isa::decode_mem_instruction(encoded);
      if (instruction.opcode != MemOpcode::Read)
        continue;
      compiledReads.push_back(CompiledReadSegment{
          relocation.queue_index, packet, instruction,
          ((header[0] >> 2) & 0xffffU) + 1,
          ((header[0] >> 18) | (header[1] << 14)) & 0xffffU, false});
    }
    if (binding.role.starts_with("state.kv.") && compiledReads.empty())
      throw std::logic_error(
          "KV-cache page-out has no compiler-authored MEM_READ_SYNC");
  }

  const std::size_t laneCount = encodableC2cRoutes(hardware.c2c_streams_per_direction);
  if (!laneCount) throw std::logic_error("no encodable C2C output lane");
  const auto outputLane = [laneCount](StreamId stream) {
    if (stream.direction() != StreamDirection::East)
      throw std::logic_error("compiled MEM_READ_SYNC requires an East SR");
    return c2cDataLane(stream.index(), laneCount, stream.index());
  };
  for (const auto& read : compiledReads)
    (void)outputLane(read.instruction.stream_id());
  if (retained) {
    if (image.data.size() > std::numeric_limits<std::uint64_t>::max() - retainedBase)
      throw std::overflow_error("C2C retained output address overflow");
    executable_ddr4_address_ += image.data.size();
  } else {
    checked_c2c_image_end(executable_ddr4_address_, image.segments);
  }
  const std::uint64_t effectiveBandwidth =
      static_cast<std::uint64_t>(
          runtimeHardware.ddr_peak_bandwidth_mbytes_per_second) *
      runtimeHardware.ddr_scheduling_efficiency_percent;
  if (effectiveBandwidth == 0)
    throw std::logic_error("C2C output requires non-zero DDR bandwidth");
  // At less than one physical vector per LPU cycle, filling every C2C
  // lane can make the synchronized MEM readers and the shared DDR writer
  // hold one another under sustained backpressure.  Submit one segment per
  // hemisphere in that regime; faster configurations retain full lane
  // parallelism.  This is a static decision from the executable/runtime
  // hardware parameters and requires no dynamic empty/full protocol.
  const auto lanesPerHemisphere = c2cOutputLanes(
      laneCount, effectiveBandwidth, runtimeHardware.lpu_clock_mhz, hw::kPhysicalVectorBytes);
  // Keep the packer's row map intact for unpacking and recurrent DDR handoff.
  // A distributed TX requests each MEM read only after reserving a FIFO credit.
  // Its synchronized descriptor can span multiple AXI bursts. Legacy TX must
  // be able to hold the entire descriptor in the FIFO.
  std::vector<PackedWeightSegment> transfers;
  std::vector<std::uint32_t> readStrides;
  if (compiledReads.empty()) {
    for (const auto &segment : image.segments) {
      constexpr std::uint32_t maxCount = 1u << 16; // count - 1 on both packets
      if (AxiProfile::distributed && segment.vector_count == 1 && !transfers.empty()) {
        auto& previous = transfers.back();
        const auto count = previous.vector_count;
        const auto stride = count == 1 ? segment.base_row - previous.base_row : readStrides.back();
        if (previous.hemisphere == segment.hemisphere && previous.slice == segment.slice &&
            segmentBank(previous) == segmentBank(segment) && count < maxCount &&
            stride > 0 && stride < (1u << 13) &&
            previous.base_row + std::uint64_t(count) * stride == segment.base_row &&
            previous.byte_offset + std::uint64_t(count) * hw::kPhysicalVectorBytes == segment.byte_offset) {
          readStrides.back() = stride;
          ++previous.vector_count;
          continue;
        }
      }
      const auto limit = AxiProfile::distributed ? maxCount :
          c2c_system_->dma(static_cast<Hemisphere>(segment.hemisphere)).fifo_depth_vectors();
      for (std::uint32_t offset = 0; offset < segment.vector_count;) {
        auto burst = segment;
        burst.base_row += offset;
        burst.byte_offset += std::uint64_t(offset) * hw::kPhysicalVectorBytes;
        burst.vector_count = std::min<std::size_t>(segment.vector_count - offset, limit);
        transfers.push_back(burst);
        readStrides.push_back(1);
        offset += burst.vector_count;
      }
    }
  } else {
    transfers = image.segments;
    readStrides.assign(transfers.size(), 1);
  }
  std::array<std::vector<std::size_t>, hw::kHemispheres> byHemisphere;
  std::vector<std::size_t> queueRound(transfers.size());
  std::unordered_map<std::size_t, std::size_t> nextRound;
  for (std::size_t index = 0; index < transfers.size(); ++index) {
    const auto& segment = transfers[index];
    const auto side = static_cast<std::size_t>(segment.hemisphere);
    if (side >= hardware.hemispheres)
      throw std::logic_error("packed C2C output has an invalid hemisphere");
    byHemisphere[side].push_back(index);
    const auto queue = InstructionControlUnit::mem_queue(
        static_cast<Hemisphere>(side), segment.slice, segmentBank(segment));
    queueRound[index] = nextRound[queue]++;
  }
  if (compiledReads.empty() && lanesPerHemisphere > 1) {
    // Interleave independent bank queues while preserving the order of
    // each queue. byte_offset retains the logical unpacking order.
    for (auto& indices : byHemisphere) {
      std::stable_sort(indices.begin(), indices.end(), [&](auto a, auto b) {
        return queueRound[a] < queueRound[b];
      });
      if ((!retained || batch_columns_) && !compilerProgram && uses_banked_ddr(c2c_system_->ddr4().config()) &&
          std::ranges::all_of(indices, [&](auto i) {
              return segmentBank(transfers[i]) == binding.bank;
          }))
        balance_planar_bursts(indices, queueRound, lanesPerHemisphere, [&](auto i) {
            return transfers[i].slice;
        });
    }
  }
  std::array<std::size_t, hw::kHemispheres> cursor{};
  std::size_t transferredVectors = 0;
  while (cursor[0] < byHemisphere[0].size() ||
         cursor[1] < byHemisphere[1].size()) {
    c2c_system_->clear_completed_program();
    const std::size_t batchBeginCycle = c2c_system_->cycle();
    struct BatchSegment {
      std::size_t image_index{0};
      std::uint64_t ddr_address{0};
      std::size_t lane{0};
      std::optional<std::size_t> compiled_read{};
    };
    std::vector<BatchSegment> batch;
    std::vector<std::size_t> memQueues;
    std::size_t batchVectors = 0;
    for (std::size_t side = 0; side < hw::kHemispheres; ++side) {
      const auto hemisphere = static_cast<Hemisphere>(side);
      for (std::size_t lane = 0;
           lane < lanesPerHemisphere &&
           cursor[side] < byHemisphere[side].size();
           ++lane, ++cursor[side]) {
        const std::size_t imageIndex = byHemisphere[side][cursor[side]];
        const PackedWeightSegment &segment = transfers[imageIndex];
        // A MEM ICU can service only one synchronized read at a time.
        // A TX lane must not send its notifications ahead of that read.
        if (lane && queueRound[imageIndex] != queueRound[batch.back().image_index])
          break;
        const std::uint64_t ddrAddress = retained ? retainedBase + segment.byte_offset : executable_ddr4_address_;
        if (!retained) executable_ddr4_address_ +=
            static_cast<std::uint64_t>(segment.vector_count) *
            hw::kPhysicalVectorBytes;
        std::optional<std::size_t> compiledRead;
        std::size_t transportLane = lane;
        if (!compiledReads.empty()) {
          const auto queue = InstructionControlUnit::mem_queue(
              hemisphere, segment.slice, segmentBank(segment));
          for (std::size_t read = 0; read < compiledReads.size(); ++read) {
            auto &candidate = compiledReads[read];
            if (candidate.used || candidate.queue != queue ||
                candidate.instruction.address != segment.base_row ||
                candidate.count != segment.vector_count)
              continue;
            candidate.used = true;
            compiledRead = read;
            transportLane = outputLane(candidate.instruction.stream_id());
            break;
          }
          if (!compiledRead.has_value())
            throw std::logic_error(
                "KV-cache segment has no matching MEM_READ_SYNC packet");
        }
        batch.push_back(BatchSegment{
            imageIndex, ddrAddress, transportLane, compiledRead});
        transferredVectors += segment.vector_count;
        batchVectors += segment.vector_count;
      }
    }

    const std::uint64_t producerDemand =
        static_cast<std::uint64_t>(batch.size()) *
        hw::kPhysicalVectorBytes * runtimeHardware.lpu_clock_mhz * 100;
    const std::size_t memReadInterval = static_cast<std::size_t>(
        std::max<std::uint64_t>(
            1, (producerDemand + effectiveBandwidth - 1) /
                   effectiveBandwidth));
    std::array<std::size_t, hw::kHemispheres> dmaTransfers{};
    for (const BatchSegment &copy : batch) {
      const PackedWeightSegment &segment = transfers[copy.image_index];
      const auto hemisphere =
          static_cast<Hemisphere>(segment.hemisphere);
      const std::size_t fabricStream = c2cDataStream(copy.lane, copy.lane);
      const auto queue = InstructionControlUnit::mem_queue(
          hemisphere, segment.slice, segmentBank(segment));
      if (copy.compiled_read.has_value()) {
        const auto &read = compiledReads[*copy.compiled_read];
        c2c_system_->chip().icu().push_mem_synchronized_raw(
            queue, EncodedMemIcuSynchronizedPacket{
                       {read.packet[0], read.packet[1]}});
        c2c_system_->chip().icu().enqueue_c2c_tx_raw(
            hemisphere,
            C2cIcuPacketCodec::encode(C2cTxIcuInstruction::Send(
                hemisphere, copy.lane, fabricStream,
                segment.vector_count, static_cast<std::uint32_t>(read.tag),
                C2cMemNotifyRoute::Mem(
                    hemisphere, segment.slice, segmentBank(segment)))));
      } else {
        // The DDR writer may serialize lanes even when aggregate bandwidth
        // exceeds MEM demand. Unconditional reads can therefore outrun a TX
        // lane and lose SR vectors. Use the native per-vector TX request, as
        // compiler-authored cache page-out does, for generic external I/O too.
        const auto tag = static_cast<std::uint32_t>(0x8000u + copy.lane);
        c2c_system_->chip().icu().enqueue_mem_synchronized_read(queue,
            MemInstruction::Read(segment.base_row, StreamId::East(fabricStream)),
            segment.vector_count, tag, 0, readStrides[copy.image_index], segment.vector_count);
        c2c_system_->chip().icu().enqueue_c2c_tx_raw(hemisphere,
            C2cIcuPacketCodec::encode(C2cTxIcuInstruction::Send(
                hemisphere, copy.lane, fabricStream, segment.vector_count, tag,
                C2cMemNotifyRoute::Mem(hemisphere, segment.slice, segmentBank(segment)))));
      }
      c2c_system_->chip().icu().enqueue_c2c_dma(
          hemisphere,
          C2cDmaInstruction::Store(copy.ddr_address, segment.vector_count,
                                   hw::kPhysicalVectorBytes, copy.lane));
      ++dmaTransfers[static_cast<std::size_t>(segment.hemisphere)];
      memQueues.push_back(queue);
    }
    for (std::size_t side = 0; side < hw::kHemispheres; ++side) {
      const auto hemisphere = static_cast<Hemisphere>(side);
      for (std::size_t transfer = 0; transfer < dmaTransfers[side]; ++transfer)
        c2c_system_->chip().icu().enqueue_control(
            IcuLocation::C2cDma(hemisphere),
            IcuControlInstruction::Sync());
    }

    bool ready = false;
    // Both hemispheres may reach the shared DDR writer in sequence under
    // backpressure.  A 64-cycle/vector guard only covered one half of a
    // full KV batch and could time out just as the second hemisphere became
    // runnable.  Keep a generous watchdog; successful transfers still exit
    // on the first ready cycle, so this does not change measured latency.
    const std::size_t maxCycles = std::max<std::size_t>(
        4096, batchVectors * 256 + runtimeHardware.ddr_write_latency_cycles +
                  runtimeHardware.ddr_write_latency_jitter_cycles);
    InstructionControlUnit::DispatchWindow window(c2c_system_->chip().icu());
    for (std::size_t cycle = 0; cycle < maxCycles; ++cycle) {
      c2c_system_->tick();
      ready = c2c_system_->ddr4().idle();
      for (std::size_t side = 0; side < hw::kHemispheres; ++side) {
        const auto hemisphere = static_cast<Hemisphere>(side);
        ready = ready && c2c_system_->chip().icu().c2c_tx_iq(hemisphere).done()
                && c2c_system_->chip().icu().c2c_dma_iq(hemisphere).done()
                && c2c_system_->chip().c2c_endpoint(hemisphere).tx().idle()
                && c2c_system_->dma(hemisphere).idle();
      }
      for (const auto queue : memQueues)
        ready = ready && c2c_system_->chip().icu().mem_iq(queue).done();
      ready = ready && c2c_system_->can_load_program();
      if (ready) break;
    }
    if (!ready) {
      std::string detail =
          "C2C output transfer timed out: vectors=" +
          std::to_string(batchVectors) + " segments=" +
          std::to_string(batch.size()) + " max_cycles=" +
          std::to_string(maxCycles) + " ddr_write_bytes=" +
          std::to_string(c2c_system_->ddr4().write_bytes_transferred()) +
          " ddr_idle=" + std::to_string(c2c_system_->ddr4().idle()) +
          " lpu_clock_mhz=" +
          std::to_string(runtimeHardware.lpu_clock_mhz) +
          " ddr_mbytes=" +
          std::to_string(
              runtimeHardware.ddr_peak_bandwidth_mbytes_per_second) +
          " ddr_efficiency=" +
          std::to_string(
              runtimeHardware.ddr_scheduling_efficiency_percent) +
          " lanes_per_hemisphere=" +
          std::to_string(lanesPerHemisphere) +
          " mem_read_interval=" + std::to_string(memReadInterval);
      for (std::size_t side = 0; side < hw::kHemispheres; ++side) {
        const auto hemisphere = static_cast<Hemisphere>(side);
        detail += " h" + std::to_string(side) + "{tx_iq=" +
                  std::to_string(
                      c2c_system_->chip().icu().c2c_tx_iq(hemisphere).done()) +
                  ",dma_iq=" +
                  std::to_string(
                      c2c_system_->chip().icu().c2c_dma_iq(hemisphere).done()) +
                  ",tx_idle=" +
                  std::to_string(
                      c2c_system_->chip().c2c_endpoint(hemisphere).tx().idle()) +
                  ",dma_idle=" +
                  std::to_string(c2c_system_->dma(hemisphere).idle());
        for (std::size_t lane = 0; lane < laneCount; ++lane)
          detail += ",lane" + std::to_string(lane) + "=" +
                    std::to_string(c2c_system_->dma(hemisphere)
                                       .outbound_queue_size(lane));
        detail += "}";
      }
      detail += " pending_mem=";
      for (const auto queue : memQueues)
        if (!c2c_system_->chip().icu().mem_iq(queue).done())
          detail += std::to_string(queue) + ",";
      throw std::runtime_error(detail);
    }
    stats_.c2c_egress_cycles += c2c_system_->cycle() - batchBeginCycle;
    if (retained && ddr_store_imem_trace_) {
      // Read the committed on-chip instruction storage after the transport
      // queues and DDR drain, before the next batch clears local iMEM.
      auto& out = *ddr_store_imem_trace_;
      const auto snapshot = [&](const auto& queue, const char* kind, std::size_t index) {
        if (!queue.done()) throw std::logic_error("capturing an undrained output ICU");
        for (std::size_t pc = 0; pc < queue.imem_occupancy(); ++pc) {
          const auto word = queue.read_committed_imem(pc);
          out << batchBeginCycle << '\t' << c2c_system_->cycle() << '\t' << retained->binding.index
              << '\t' << kind << '\t' << index << '\t' << pc << '\t' << queue.issued_count()
              << '\t' << queue.synchronized_completed_count() << '\t';
          const auto& lanes = [&]() -> const auto& {
            if constexpr (requires { word.lanes; }) return word.lanes;
            else return word.words;
          }();
          for (std::size_t i = 0; i < lanes.size(); ++i) {
            if (i) out << ' ';
            out << std::hex << std::setw(8) << std::setfill('0') << lanes[i];
          }
          out << std::dec << '\n';
        }
      };
      auto queues = memQueues;
      std::sort(queues.begin(), queues.end());
      queues.erase(std::unique(queues.begin(), queues.end()), queues.end());
      auto& icu = c2c_system_->chip().icu();
      for (const auto q : queues) snapshot(icu.mem_iq(q), "MEM", q);
      for (std::size_t side = 0; side < dmaTransfers.size(); ++side) {
        if (!dmaTransfers[side]) continue;
        const auto h = static_cast<Hemisphere>(side);
        snapshot(icu.c2c_tx_iq(h), "C2C.TX", side);
        snapshot(icu.c2c_dma_iq(h), "C2C.DMA", side);
      }
      if (!out) throw std::runtime_error("failed to write committed output ICU words");
    }

    for (const BatchSegment &copy : batch) {
      const PackedWeightSegment &segment = transfers[copy.image_index];
      for (std::uint32_t vector = 0; vector < segment.vector_count; ++vector) {
        if (retained) {
          const StoredDdrBinding::Word word{segmentBank(segment),segment.hemisphere,segment.slice,
                                           segment.base_row + vector * readStrides[copy.image_index]};
          if (!retained->words.emplace(word,copy.ddr_address + vector * hw::kPhysicalVectorBytes).second)
            throw std::logic_error("stored DDR word has multiple producers");
        }
        const C2cVector payload = c2c_system_->ddr4().read_vector(
            copy.ddr_address + vector * hw::kPhysicalVectorBytes);
        const std::size_t offset =
            static_cast<std::size_t>(segment.byte_offset) +
            static_cast<std::size_t>(vector) * hw::kPhysicalVectorBytes;
        for (std::size_t byte = 0; byte < hw::kPhysicalVectorBytes; ++byte)
          image.data[offset + byte] =
              payload.payload[byte / hw::kLanesPerTile]
                             [byte % hw::kLanesPerTile];
      }
    }
  }
  stats_.c2c_egress_bytes +=
      transferredVectors * hw::kPhysicalVectorBytes;
  if (!compiledReads.empty() &&
      std::ranges::any_of(compiledReads,
                          [](const auto &read) { return !read.used; }))
    throw std::logic_error(
        "compiler-authored MEM_READ_SYNC packet was not consumed");
  return unpack_binding_image(binding, image, hardware);
}

std::size_t ModelSession::wait_for_standalone_weight_page(
    std::size_t maxCycles, bool traceIndices, const char* readResource) {
  const bool tracing = execution_trace_enabled_ || mem_execution_trace_enabled_;
  if (tracing) {
    runtime_.begin_external_execution_trace_segment(
        weight_pager_->last_enqueued_program(), execution_trace_cycle_cursor_,
        execution_trace_has_segment_);
    execution_trace_has_segment_ = true;
  }
  const bool observe = traceIndices && execution_trace_enabled_;
  IndexedReadTrace indexedTrace(observe ? c2c_system_ : nullptr);
  std::size_t elapsed = 0;
  // A final MEM commit can precede the last SR beat draining from the chip.
  // The next standalone packet image is installed only after the loader
  // accepts a program replacement. Charge these clocks to the same transfer.
  InstructionControlUnit::DispatchWindow window(c2c_system_->chip().icu());
  while (elapsed < maxCycles && !(weight_pager_->ready() && c2c_system_->can_load_program())) {
    weight_pager_->tick();
    if (tracing) runtime_.sample_external_execution_trace_cycle(elapsed);
    if (observe) record_indexed_reads(runtime_, *c2c_system_, elapsed, readResource);
    ++elapsed;
  }
  if (!weight_pager_->ready() || !c2c_system_->can_load_program())
    throw std::runtime_error("standalone C2C transfer did not commit and drain: page_ready=" +
        std::to_string(weight_pager_->ready()) + " queues_done=" +
        std::to_string(c2c_system_->chip().icu().program_queues_done()) + " resources_drained=" +
        std::to_string(c2c_system_->chip().program_resources_drained()));
  if (tracing || collect_stats_)
    execution_trace_cycle_cursor_ += static_cast<std::int64_t>(elapsed);
  return elapsed;
}

void ModelSession::prepare_weight_pages() {
  c2c_pages_.clear();
  ready_weight_page_.reset();
  inflight_weight_page_.reset();
  if (package_.weight_pages.empty())
    return;
  if (c2c_system_ == nullptr)
    throw std::logic_error(
        "paged model weights require ModelSession(C2cDmaSystem&)");

  std::uint64_t nextDdrAddress = executable_ddr4_address_;
  for (const ModelWeightPage &source : package_.weight_pages) {
    C2cWeightPage page;
    page.layer = source.layer;
    page.bank = source.bank;
    for (const ModelWeightPage::Segment &segment : source.segments) {
      const ModelTensor &tensor = find_tensor(package_, segment.tensor);
      const std::uint64_t bytes =
          static_cast<std::uint64_t>(segment.vector_count) *
          hw::kPhysicalVectorBytes;
      const std::uint64_t ddrAddress = nextDdrAddress;
      for (std::uint32_t vector = 0; vector < segment.vector_count; ++vector) {
        C2cVector payload;
        const std::size_t sourceOffset = static_cast<std::size_t>(
            segment.byte_offset +
            static_cast<std::uint64_t>(vector) * hw::kPhysicalVectorBytes);
        for (std::size_t tile = 0; tile < hw::kTileRows; ++tile)
          for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane)
            payload.payload[tile][lane] =
                tensor.data[sourceOffset + tile * hw::kLanesPerTile + lane];
        c2c_system_->ddr4().initialize_vector(
            ddrAddress +
                static_cast<std::uint64_t>(vector) * hw::kPhysicalVectorBytes,
            payload);
      }
      page.segments.push_back(
          C2cWeightSegment{static_cast<Hemisphere>(segment.hemisphere),
                           segment.slice, source.bank, segment.base_row,
                           segment.stream, ddrAddress, segment.vector_count});
      nextDdrAddress += bytes;
    }
    c2c_pages_.push_back(std::move(page));
  }
  executable_ddr4_address_ = nextDdrAddress;
}

void ModelSession::start_weight_page(std::uint32_t page_index) {
  if (!weight_pager_ || page_index >= c2c_pages_.size())
    throw std::logic_error("model weight page is unavailable");
  if (ready_weight_page_ == page_index || inflight_weight_page_ == page_index)
    return;
  if (inflight_weight_page_)
    throw std::logic_error(
        "cannot start a weight page while another page is in flight");
  weight_pager_->enqueue(c2c_pages_[page_index]);
  pre_execution_icu_programs_.push_back(
      weight_pager_->last_enqueued_program());
  ++stats_.weight_page_prefetches;
  stats_.weight_page_prefetch_bytes += weight_pager_->stats().bytes;
  inflight_weight_page_ = page_index;
  ready_weight_page_.reset();
}

void ModelSession::observe_weight_page_tick() {
  if (!weight_pager_)
    return;
  weight_pager_->observe_tick();
  if (!weight_pager_->ready())
    return;
  if (inflight_weight_page_) {
    ready_weight_page_ = *inflight_weight_page_;
    inflight_weight_page_.reset();
  }
  weight_pager_->retire();
}

std::vector<ModelSession::ExecutableWeightTransfer>
ModelSession::build_executable_weight_pages(
    const BinaryProgram &program, const ModelInvocation &invocation) {
  std::vector<ExecutableWeightTransfer> transfers;
  if (program.weight_page_uses.empty())
    return transfers;
  if (c2c_system_ == nullptr || !weight_pager_)
    throw std::logic_error(
        "executable-local paged weights require ModelSession(C2cDmaSystem&)");

  std::uint64_t nextDdrAddress = executable_ddr4_address_;
  const ExecutableHardwareConfig runtimeHardware =
      effective_external_transport(program.hardware);
  auto plans = plan_weight_prefetches(program, runtimeHardware);
  const char *layout = std::getenv("FTLPU_WEIGHT_DDR_LAYOUT");
  if (layout && std::string_view(layout) != "AUTO" &&
      std::string_view(layout) != "LINEAR")
    throw std::invalid_argument("FTLPU_WEIGHT_DDR_LAYOUT expects AUTO or LINEAR");
  const bool spreadWeights = uses_banked_ddr(c2c_system_->ddr4().config()) &&
      (!layout || std::string_view(layout) == "AUTO");
  transfers.reserve(plans.size());
  for (const WeightPrefetchPlan &plan : plans) {
    ExecutableWeightTransfer transfer;
    transfer.plan = plan;
    transfer.page.layer = invocation.executable_index;
    transfer.page.bank = plan.bank;
    std::array<std::array<std::uint64_t, hw::kC2cStreamsPerDirection>,
               hw::kHemispheres>
        streamLoads{};
    std::array<std::array<std::array<std::optional<std::size_t>,
        hw::kMemBanksPerSlice>, hw::kMemSliceColumns>,
        hw::kHemispheres> targetLanes{};
    for (const std::size_t useIndex : plan.use_indices) {
      const BinaryWeightPageUse &use = program.weight_page_uses.at(useIndex);
      const BinaryBinding &binding =
          find_binding(program, BindingAccess::Input, use.binding_index);
      const ModelBindingRef &input =
          find_input_ref(invocation, use.binding_index);
      const auto indexed=indexed_weights_.find(input.value);
      PackedWeightImage image;
      try {
        if (indexed==indexed_weights_.end())
          image=pack_weight_binding_page(binding,use.page_index,resolve_value(input.value),program.hardware);
        else
          image=pack_weight_binding_page(binding,use.page_index,
              std::vector<std::uint8_t>(binding.byte_size),program.hardware);
      } catch (const std::exception &error) {
        throw std::runtime_error(
            "failed to pack executable C2C weight binding=" +
            std::to_string(binding.index) + " page=" +
            std::to_string(use.page_index) + " base_row=" +
            std::to_string(binding.base_row) + " page_rows=" +
            std::to_string(binding.page_rows) + ": " + error.what());
      }
      transfer.uses.push_back(use);
      WeightDdrLayout placement;
      if (indexed == indexed_weights_.end())
        placement = plan_weight_ddr(nextDdrAddress, image.segments, binding,
            spreadWeights && plan.use_indices.size() == 1,
            encodableC2cRoutes(program.hardware.c2c_streams_per_direction));
      for (std::size_t i = 0; i < image.segments.size(); ++i) {
        const auto &segment = image.segments[i];
        const auto side = static_cast<std::size_t>(segment.hemisphere);
        if (side >= hw::kHemispheres)
          throw std::logic_error(
              "packed executable page has an invalid hemisphere");
        const auto laneCount = static_cast<std::size_t>(
            program.hardware.c2c_streams_per_direction);
        auto &targetLane =
            targetLanes[side][segment.slice][use.bank];
        if (!targetLane.has_value()) {
          const auto begin = streamLoads[side].begin();
          targetLane = static_cast<std::size_t>(std::distance(
              begin, std::min_element(begin, begin + laneCount)));
        }
        const auto lane = *targetLane;
        if (indexed!=indexed_weights_.end()) {
          const auto &table=indexed->second;
          const auto base=table.page_bases.at(use.page_index);
          for (std::uint32_t sent=0;sent<segment.vector_count;) {
            const auto offset=segment.byte_offset+std::uint64_t(sent)*hw::kPhysicalVectorBytes;
            const auto count=std::min<std::uint32_t>(segment.vector_count-sent,
                (512-offset%512)/hw::kPhysicalVectorBytes);
            if(!count)throw std::logic_error("unaligned packed weight segment");
            transfer.page.segments.push_back({static_cast<Hemisphere>(segment.hemisphere),
                segment.slice,use.bank,segment.base_row+sent,static_cast<std::uint16_t>(lane),
                indexed_weight_address(base,offset,table.table_rows,0),count,1,
                hw::kPhysicalVectorBytes,{table.index_address,table.table_rows}});
            sent+=count;
          }
          streamLoads[side][lane]+=segment.vector_count;
          continue;
        }
        const std::uint64_t ddrAddress = placement.addresses[i];
        for (std::uint32_t vector = 0; vector < segment.vector_count;
             ++vector) {
          C2cVector payload;
          const std::size_t sourceOffset =
              static_cast<std::size_t>(segment.byte_offset) +
              static_cast<std::size_t>(vector) * hw::kPhysicalVectorBytes;
          for (std::size_t tile = 0; tile < hw::kTileRows; ++tile)
            for (std::size_t localLane = 0;
                 localLane < hw::kLanesPerTile; ++localLane)
              payload.payload[tile][localLane] =
                  image.data[sourceOffset +
                             tile * hw::kLanesPerTile + localLane];
          c2c_system_->ddr4().initialize_vector(
              ddrAddress + static_cast<std::uint64_t>(vector) *
                               hw::kPhysicalVectorBytes,
              payload);
        }
        transfer.page.segments.push_back(C2cWeightSegment{
            static_cast<Hemisphere>(segment.hemisphere), segment.slice,
            use.bank, segment.base_row, static_cast<std::uint16_t>(lane),
            ddrAddress, segment.vector_count});
        streamLoads[side][lane] += segment.vector_count;
      }
      if (indexed == indexed_weights_.end()) nextDdrAddress = placement.end;
    }
    transfer.plan.bytes = {};
    for (const C2cWeightSegment &segment : transfer.page.segments)
      transfer.plan.bytes[hemisphere_index(segment.hemisphere)] +=
          static_cast<std::uint64_t>(segment.vector_count) *
          hw::kPhysicalVectorBytes;
    transfers.push_back(std::move(transfer));
  }
  for (std::size_t index = 0; index < plans.size(); ++index)
    plans[index] = transfers[index].plan;
  schedule_weight_prefetches(program, plans, runtimeHardware);
  for (std::size_t index = 0; index < plans.size(); ++index) {
    auto& plan = plans[index];
    if (plan.pre_execution) {
      // Packed segments now have exact lane assignments. Account for the
      // busiest route even if several fragments share the same MEM queue.
      std::array<std::array<std::uint64_t, hw::kC2cStreamsPerDirection>, hw::kHemispheres> loads{};
      for (const auto& segment : transfers[index].page.segments)
        loads[hemisphere_index(segment.hemisphere)][segment.stream] += segment.vector_count;
      std::uint64_t duration = 0;
      for (const auto& side : loads) {
        const auto active = std::ranges::count_if(side, [](auto n) { return n != 0; });
        if (active)
          duration = std::max(duration, std::ranges::max(side) +
              hw::kMemEastBoundaryStreamRegisterColumn + hw::kTileRows + active);
      }
      plan.transfer_end_cycle = plan.start_cycle + duration;
    }
    transfers[index].plan = plan;
    // The compiler-authored MEM_WRITE_SYNC packets and the runtime-authored
    // C2C RX packets must use the same lane-to-West-SR mapping.  Leaving the
    // page at its default contiguous range would make RX drive W24..31 while
    // the linked MEM queues consume only the statically selected idle subset.
    transfers[index].page.fabric_streams = plans[index].fabric_streams;
    if (std::getenv("FTLPU_SESSION_PROGRESS") == nullptr) continue;
    const auto &transfer = transfers[index];
    std::size_t vectors = 0;
    for (const C2cWeightSegment &segment : transfer.page.segments)
      vectors += segment.vector_count;
    std::clog << "FTLPU executable page plan: binding="
              << program.weight_page_uses[
                     transfer.plan.use_indices.front()].binding_index
              << " page=" << transfer.plan.page_index
              << " residency_page="
              << transfer.plan.residency_page_index
              << " bank=" << transfer.plan.bank
              << " pre_execution=" << transfer.plan.pre_execution
              << " segments=" << transfer.page.segments.size()
              << " vectors=" << vectors
              << " physical_bytes="
              << vectors * hw::kPhysicalVectorBytes
              << " start=" << transfer.plan.start_cycle
              << " end=" << transfer.plan.transfer_end_cycle
              << " ready=" << transfer.plan.ready_cycle << std::endl;
  }
  executable_ddr4_address_ = nextDdrAddress;
  return transfers;
}

void ModelSession::prepare_executable_weight_pages(
    BinaryProgram &program, const ModelInvocation &invocation,
    std::size_t invocationIndex) {
  executable_weight_transfers_.clear();
  executable_cycle_ = 0;
  executable_clock_active_ = false;
  if (lookahead_invocation_index_ == invocationIndex) {
    executable_weight_transfers_ =
        std::move(lookahead_executable_weight_transfers_);
    lookahead_invocation_index_.reset();
    lookahead_model_weight_transfer_.reset();
    for (ExecutableWeightTransfer &transfer :
         executable_weight_transfers_) {
      if (transfer.block_lookahead) {
        if (!transfer.ready_before_execution || !transfer.actual_ready_cycle ||
            !std::ranges::equal(transfer.uses, program.weight_page_uses,
                [](const auto& a, const auto& b) {
                  return a.binding_index == b.binding_index && a.page_index == b.page_index &&
                         a.bank == b.bank && a.release_cycle == b.release_cycle;
                }))
          throw std::logic_error("native prefetch consumer does not match committed pages");
        // The fence refers to the preceding ICU generation, never rearm it.
        transfer.launch_event_tag = 0;
        stats_.weight_page_hidden_prefetches += transfer.uses.size() - 1;
      }
      transfer.inter_invocation_lookahead = false;
      if (transfer.plan.pre_execution && transfer.ready_before_execution)
        ++stats_.weight_page_hidden_prefetches;
    }
  } else {
    lookahead_executable_weight_transfers_.clear();
    lookahead_model_weight_transfer_.reset();
    lookahead_invocation_index_.reset();
    executable_weight_transfers_ =
        build_executable_weight_pages(program, invocation);
  }

  // Device-indexed pages split at physical DDR row boundaries. A legal
  // projection can therefore exceed transport iMEM only after binding its
  // table. Move the minimum storage-safe prefix to standalone startup DMA.
  const bool hasIndexedInput = std::ranges::any_of(invocation.inputs,
      [&](const auto &input) { return indexed_weights_.contains(input.value); });
  if (program.common_barrier_protocol && hasIndexedInput) {
    std::array<std::size_t, hw::kHemispheres> residentWords{};
    std::vector<decltype(residentWords)> pageWords;
    std::vector<WeightPrefetchPlan> plans;
    for (const auto &transfer : executable_weight_transfers_) {
      decltype(residentWords) words{};
      for (const auto &segment : transfer.page.segments) {
        auto &sideWords = words[hemisphere_index(segment.hemisphere)];
        if (sideWords == 0) ++sideWords; // WAIT_EVENT before the first packet
        sideWords += C2cDmaIcuPacket::kWordCount + 1; // DMA plus completion SYNC
      }
      pageWords.push_back(words);
      plans.push_back(transfer.plan);
      if (!transfer.plan.pre_execution)
        for (std::size_t side = 0; side < words.size(); ++side)
          residentWords[side] += words[side];
    }
    const auto hardware = effective_external_transport(program.hardware);
    for (std::size_t index = 0; index < plans.size(); ++index) {
      if (std::ranges::max(residentWords) <= hw::kIcuC2cImemDepth) break;
      if (plans[index].pre_execution) continue;
      if (!plans[index].runtime_prefetch) break;
      auto trial = plans;
      trial[index].runtime_prefetch = false;
      schedule_weight_prefetches(program, trial, hardware);
      if (!trial[index].pre_execution) break;
      for (const auto use : trial[index].use_indices)
        program.weight_page_uses[use].runtime_prefetch = false;
      // Removing the runtime-prefetch fence may also admit disjoint pages
      // that the original program had already marked preloadable.
      for (std::size_t i = index; i < trial.size() && trial[i].pre_execution; ++i)
        if (!plans[i].pre_execution)
          for (std::size_t side = 0; side < residentWords.size(); ++side)
            residentWords[side] -= pageWords[i][side];
      plans = std::move(trial);
      if (std::getenv("FTLPU_SESSION_PROGRESS"))
        std::clog << "C2C DMA iMEM: preload binding "
                  << program.weight_page_uses[plans[index].use_indices.front()].binding_index
                  << " before execution, remaining page transport words per side "
                  << std::ranges::max(residentWords) << '/' << hw::kIcuC2cImemDepth << '\n';
    }
    for (std::size_t i = 0; i < plans.size(); ++i) {
      auto &transfer = executable_weight_transfers_[i];
      transfer.plan = plans[i];
      transfer.page.fabric_streams = plans[i].fabric_streams;
    }
  }
  if (!program.common_barrier_protocol)
    execute_executable_weight_preloads(program);
}

void ModelSession::execute_executable_weight_preloads(const BinaryProgram& program) {
  const auto pageLoads = build_common_page_load_ranges(program);
  CommonPageStorageValidator storageProof(program);
  const auto eligible = [&](const ExecutableWeightTransfer& item) {
    return !item.ready_before_execution && item.uses.size() == 1 &&
           is_nmx2_int8(find_binding(program, BindingAccess::Input,
                                    item.uses.front().binding_index).layout);
  };
  auto& transfers = executable_weight_transfers_;
  for (std::size_t i = 0; i < transfers.size(); ++i) {
    auto& first = transfers[i];
    if (!first.plan.pre_execution || first.ready_before_execution)
      continue;

    // Preserve both binding records for residency validation and page stats.
    // Only the standalone packet image and its physical time interval are shared.
    auto* next = i + 1 < transfers.size() ? &transfers[i + 1] : nullptr;
    std::optional<ExecutableWeightTransfer> batch;
    if (!program.common_barrier_protocol && next && eligible(first) && eligible(*next) &&
        first.uses.front().binding_index != next->uses.front().binding_index &&
        can_pair_weight_preloads(first.plan, first.page, next->plan, next->page,
                                 program.hardware.c2c_streams_per_direction)) {
      batch.emplace(first);
      batch->uses.push_back(next->uses.front());
      batch->page.segments.insert(batch->page.segments.end(),
          next->page.segments.begin(), next->page.segments.end());
      for (std::size_t side = 0; side < hw::kHemispheres; ++side)
        batch->plan.bytes[side] += next->plan.bytes[side];
    }
    auto& transfer = batch ? *batch : first;
    if (program.common_barrier_protocol) {
      std::vector<std::uint32_t> ownerBindings;
      std::uint64_t pageRelease = 0;
      for (const auto use : transfer.plan.use_indices) {
        ownerBindings.push_back(program.weight_page_uses.at(use).binding_index);
        pageRelease = std::max(pageRelease, program.weight_page_uses.at(use).release_cycle);
      }
      for (const auto& segment : transfer.page.segments)
        storageProof.validate(0,
            InstructionControlUnit::mem_queue(segment.hemisphere, segment.slice, segment.bank),
            segment.base_row, segment.vector_count, ownerBindings, pageRelease, pageLoads);
    }
    c2c_system_->clear_completed_program();
    weight_pager_->enqueue(transfer.page);
    pre_execution_icu_programs_.push_back(
        weight_pager_->last_enqueued_program());
    stats_.weight_page_prefetches += batch ? 2 : 1;
    transfer.fence.rx_streams = weight_pager_->stats().rx_streams;
    std::size_t vectors = 0;
    for (const C2cWeightSegment &segment : transfer.page.segments)
      vectors += segment.vector_count;
    stats_.weight_page_prefetch_bytes +=
        vectors * hw::kPhysicalVectorBytes;
    const std::size_t waitCycles = wait_for_standalone_weight_page(
        std::max<std::size_t>(4096, vectors * 64),
        std::ranges::any_of(transfer.page.segments,[](const auto &s){return s.row_index.row_limit!=0;}),
        "C2C.IndexedWeightRead");
    transfer.pre_execution_cycles = waitCycles;
    stats_.weight_page_wait_cycles += waitCycles;
    if (completed_invocation_)
      stats_.weight_page_boundary_wait_cycles += waitCycles;
    else
      stats_.weight_page_initial_wait_cycles += waitCycles;
    transfer.actual_start_cycle = 0;
    transfer.actual_transport_ready_cycle =
        static_cast<std::int64_t>(waitCycles);
    transfer.actual_ready_cycle = static_cast<std::int64_t>(waitCycles);
    if (std::getenv("FTLPU_VERIFY_EXECUTABLE_WEIGHTS") != nullptr)
      verify_c2c_weight_page_residency(*c2c_system_, transfer.page);
    record_weight_page_trace(transfer);
    weight_pager_->retire();
    if (!batch) {
      first.ready_before_execution = true;
    } else {
      for (auto* item : {&first, next}) {
        item->ready_before_execution = true;
        item->trace_recorded = transfer.trace_recorded;
        item->actual_start_cycle = transfer.actual_start_cycle;
        item->actual_transport_ready_cycle = transfer.actual_transport_ready_cycle;
        item->actual_ready_cycle = transfer.actual_ready_cycle;
      }
    }
  }
}

// Disjoint MEM queues can run alongside the current Macro. The compiler
// bound two alternating groups and the previous generation has drained.
void ModelSession::prepare_block_lookahead(std::size_t index, const BinaryProgram& current,
                                           const BinaryProgram& next) {
  const auto fragments = nmx2_lookahead(current.bindings, current, next);
  if (fragments.empty() || has_compiler_mem_sync(current)) return;
  const auto& invocation = package_.invocations.at(index);
  for (const auto& use : next.weight_page_uses)
    if (indexed_weights_.contains(find_input_ref(invocation, use.binding_index).value)) return;
  BinaryProgram consumer = next;
  consumer.bindings = current.bindings;
  auto transfers = build_executable_weight_pages(consumer, invocation);
  if (transfers.empty()) throw std::logic_error("missing native prefetch destinations");
  auto batch = std::move(transfers.front());
  for (std::size_t i = 1; i < transfers.size(); ++i) {
    const auto& part = transfers[i];
    if (!part.plan.pre_execution || part.plan.page_index != batch.plan.page_index ||
        part.plan.bank != batch.plan.bank)
      throw std::logic_error("incompatible native page batch");
    batch.uses.insert(batch.uses.end(), part.uses.begin(), part.uses.end());
    batch.page.segments.insert(batch.page.segments.end(), part.page.segments.begin(), part.page.segments.end());
    for (std::size_t side = 0; side < hw::kHemispheres; ++side)
      batch.plan.bytes[side] += part.plan.bytes[side];
  }
  if (!batch.plan.pre_execution || batch.uses.size() != next.weight_page_uses.size() ||
      batch.page.segments.size() != fragments.size())
    throw std::logic_error("native prefetch does not match the bound fragments");
  auto packed = std::move(batch.page.segments);
  batch.page.segments.clear();
  std::uint64_t reservation = 0;
  for (const auto& f : fragments) {
    const auto it = std::ranges::find_if(packed, [&](const auto& s) {
      return s.hemisphere == Hemisphere::West && s.slice == f.slice &&
             s.bank == f.bank && s.vector_count == f.rows && !s.base_row;
    });
    if (it == packed.end()) throw std::logic_error("missing native prefetch fragment");
    batch.page.segments.push_back(*it);
    reservation = std::max<std::uint64_t>(reservation, f.rows);
  }
  // Count MEM issue slots only. The fence checks real synchronized writes.
  batch.page.fabric_streams = nmx2_prefetch_routes(current.hardware.c2c_streams_per_direction);
  batch.plan.start_cycle = 0;
  batch.plan.transfer_end_cycle = reservation;
  batch.inter_invocation_lookahead = true;
  batch.block_lookahead = true;
  lookahead_executable_weight_transfers_.push_back(std::move(batch));
  lookahead_invocation_index_ = index;
}

void ModelSession::prepare_executable_weight_lookahead(
    std::size_t invocationIndex, const BinaryProgram &program) {
  lookahead_executable_weight_transfers_.clear();
  lookahead_model_weight_transfer_.reset();
  lookahead_invocation_index_.reset();
  // A compiler-authored MEM iMEM cannot accept writes for the next
  // executable at runtime. Load those pages at the invocation boundary.
  if (program.common_barrier_protocol || has_compiler_mem_sync(program)
      || std::getenv("FTLPU_SESSION_STOP_CYCLE") != nullptr ||
      invocationIndex + 1 >= package_.invocations.size())
    return;

  const std::size_t nextIndex = invocationIndex + 1;
  const ModelInvocation &nextInvocation = package_.invocations[nextIndex];
  // The preceding invocation may still be producing the device row index.
  if (std::ranges::any_of(nextInvocation.inputs,[&](const auto &in){return indexed_weights_.contains(in.value);}))
    return;
  const ModelExecutable &nextExecutable =
      package_.executables.at(nextInvocation.executable_index);
  const BinaryProgram nextProgram = parameterize_program(
      package_, nextInvocation, memory_plan_.invocations.at(nextIndex),
      materialize_session_program(nextExecutable));
  if (!nextProgram.native_blocks.empty()) return;
  lookahead_executable_weight_transfers_ =
      build_executable_weight_pages(nextProgram, nextInvocation);

  std::vector<WeightPrefetchPlan> currentPlans;
  currentPlans.reserve(executable_weight_transfers_.size());
  for (const ExecutableWeightTransfer &transfer :
       executable_weight_transfers_)
    currentPlans.push_back(transfer.plan);
  for (ExecutableWeightTransfer &transfer :
       lookahead_executable_weight_transfers_) {
    if (!transfer.plan.pre_execution)
      continue;
    transfer.inter_invocation_lookahead = true;
    const auto fabric = select_inter_invocation_c2c_fabric(
        program, safe_inter_invocation_prefetch_cycle(
                     program, currentPlans, transfer.plan));
    transfer.page.fabric_stream_base = fabric.stream_base;
    transfer.plan.start_cycle = fabric.start_cycle;
  }

  const std::uint32_t nextPage = nextInvocation.weight_page;
  const std::uint32_t currentPage =
      package_.invocations[invocationIndex].weight_page;
  if (nextPage != 0xffffffffu && nextPage != currentPage) {
    if (nextPage >= c2c_pages_.size())
      throw std::logic_error("next model weight page is unavailable");
    ExecutableWeightTransfer transfer;
    transfer.page = c2c_pages_[nextPage];
    auto modelPagePlans = std::vector<WeightPrefetchPlan> {
        model_page_plan(transfer.page, nextPage)};
    schedule_weight_prefetches(program, modelPagePlans,
                               effective_external_transport(program.hardware));
    transfer.plan = std::move(modelPagePlans.front());
    const auto fabric = select_inter_invocation_c2c_fabric(
        program, safe_inter_invocation_prefetch_cycle(
                     program, currentPlans, transfer.plan));
    transfer.page.fabric_stream_base = fabric.stream_base;
    transfer.plan.start_cycle = fabric.start_cycle;
    transfer.plan.ready_cycle = program.max_cycle;
    transfer.inter_invocation_lookahead = true;
    transfer.model_page_index = nextPage;
    if (transfer.plan.start_cycle >= program.max_cycle)
      ++stats_.weight_page_deferred_prefetches;
    lookahead_model_weight_transfer_ = std::move(transfer);
  }
  lookahead_invocation_index_ = nextIndex;
}

void ModelSession::schedule_executable_weight_pages(BinaryProgram &program) {
  execution_epochs_.clear();
  if (executable_weight_transfers_.empty() &&
      lookahead_executable_weight_transfers_.empty() &&
      !lookahead_model_weight_transfer_) {
    ++stats_.execution_epochs;
    return;
  }
  std::int64_t preExecutionCursor = 0;
  for (ExecutableWeightTransfer &transfer : executable_weight_transfers_)
    if (transfer.plan.pre_execution && !transfer.trace_recorded
        && (!program.common_barrier_protocol || transfer.ready_before_execution))
      preExecutionCursor -= static_cast<std::int64_t>(
          transfer.pre_execution_cycles);
  for (ExecutableWeightTransfer &transfer : executable_weight_transfers_) {
    if (!transfer.plan.pre_execution || transfer.trace_recorded
        || (program.common_barrier_protocol && !transfer.ready_before_execution))
      continue;
    transfer.actual_start_cycle = preExecutionCursor;
    transfer.actual_transport_ready_cycle = preExecutionCursor
        + static_cast<std::int64_t>(transfer.pre_execution_cycles);
    transfer.actual_ready_cycle = preExecutionCursor
        + static_cast<std::int64_t>(transfer.pre_execution_cycles);
    record_weight_page_trace(transfer);
    preExecutionCursor += static_cast<std::int64_t>(
        transfer.pre_execution_cycles);
  }
  std::optional<std::size_t> debugStopCycle;
  // Compiler-owned common barriers must retain the complete page contract
  // even for a diagnostic stop. Dropping future pages changes the lifetime
  // validation of earlier pages and can make an otherwise valid image fail
  // linking. The execution limit still stops before future consumers run.
  if (!program.common_barrier_protocol)
    if (const char *stop = std::getenv("FTLPU_SESSION_STOP_CYCLE"))
      debugStopCycle = static_cast<std::size_t>(std::stoull(stop));
  const bool compilerMemSync = has_compiler_mem_sync(program);
  BinaryProgram relinked;
  if (compilerMemSync)
    relinked = without_compiled_mem_read_sync(
        without_compiled_mem_write_sync(program));
  BinaryProgram &linkProgram = compilerMemSync ? relinked : program;
  weight_pager_->begin_schedule(linkProgram);
  std::vector<std::size_t> launchOrder;
  launchOrder.reserve(executable_weight_transfers_.size());
  for (std::size_t transferIndex = 0;
       transferIndex < executable_weight_transfers_.size(); ++transferIndex)
    if (!executable_weight_transfers_[transferIndex].plan.pre_execution)
      launchOrder.push_back(transferIndex);
  std::ranges::sort(launchOrder, [&](std::size_t lhs, std::size_t rhs) {
    const auto &left = executable_weight_transfers_[lhs].plan;
    const auto &right = executable_weight_transfers_[rhs].plan;
    // A later consumer must not precede an earlier consumer in the physical
    // DMA/RX FIFOs: the earlier common stop would freeze the later launch.
    // Launch eligibility can still precede its consumer and overlap compute.
    if (program.common_barrier_protocol && left.ready_cycle!=right.ready_cycle)
      return left.ready_cycle<right.ready_cycle;
    return left.start_cycle != right.start_cycle
               ? left.start_cycle < right.start_cycle
               : left.ready_cycle < right.ready_cycle;
  });
  for (const std::size_t transferIndex : launchOrder) {
    const auto &transfer = executable_weight_transfers_[transferIndex];
    if (debugStopCycle && transfer.plan.ready_cycle > *debugStopCycle)
      continue;
    const auto epoch = std::ranges::find_if(execution_epochs_,
        [&](const ExecutionEpoch &candidate) {
          return candidate.start_cycle == transfer.plan.ready_cycle;
        });
    if (epoch == execution_epochs_.end()) {
      ExecutionEpoch next;
      next.start_cycle = static_cast<std::size_t>(transfer.plan.ready_cycle);
      next.event_tag = 0x30000u + execution_epochs_.size();
      next.transfer_indices.push_back(transferIndex);
      execution_epochs_.push_back(std::move(next));
    } else {
      epoch->transfer_indices.push_back(transferIndex);
    }
  }
  std::ranges::sort(execution_epochs_,
      [](const ExecutionEpoch &lhs, const ExecutionEpoch &rhs) {
        return lhs.start_cycle < rhs.start_cycle;
      });
  for (std::size_t index = 0; index < execution_epochs_.size(); ++index)
    execution_epochs_[index].event_tag = 0x30000u + index;
  std::vector<std::size_t> transferEpoch(
      executable_weight_transfers_.size(),
      std::numeric_limits<std::size_t>::max());
  for (std::size_t epochIndex = 0;
       epochIndex < execution_epochs_.size(); ++epochIndex)
    for (const std::size_t transferIndex :
         execution_epochs_[epochIndex].transfer_indices)
      transferEpoch[transferIndex] = epochIndex;
  for (const std::size_t transferIndex : launchOrder) {
    ExecutableWeightTransfer &transfer =
        executable_weight_transfers_[transferIndex];
    // A bounded diagnostic run must not inject traffic for a page whose first
    // consumer is beyond the stop point. Besides saving time, this keeps
    // stage captures isolated from future C2C/MEM traffic.
    if (debugStopCycle && transfer.plan.ready_cycle > *debugStopCycle)
      continue;
    transfer.launch_event_tag = 0x10000u + transferIndex;
    const auto epochIndex = transferEpoch[transferIndex];
    if (epochIndex == std::numeric_limits<std::size_t>::max())
      throw std::logic_error("executable weight transfer has no epoch");
    transfer.page_ready_event_tag = execution_epochs_[epochIndex].event_tag;
    transfer.fence = weight_pager_->schedule(linkProgram, transfer.page,
        static_cast<std::size_t>(transfer.plan.start_cycle),
        static_cast<std::size_t>(transfer.plan.transfer_end_cycle),
        static_cast<std::size_t>(transfer.plan.ready_cycle),
        transfer.launch_event_tag, transfer.page_ready_event_tag,
        static_cast<std::size_t>(transfer.plan.earliest_mem_cycle),
        transfer.plan.use_indices);
    transfer.plan.start_cycle = transfer.fence.scheduled_start_cycle;
    transfer.plan.transfer_end_cycle =
        transfer.fence.scheduled_end_cycle;
    ++stats_.weight_page_prefetches;
    for (const C2cWeightSegment &segment : transfer.page.segments)
      stats_.weight_page_prefetch_bytes +=
          static_cast<std::size_t>(segment.vector_count) *
          hw::kPhysicalVectorBytes;
  }

  std::vector<ExecutableWeightTransfer *> lookahead;
  for (ExecutableWeightTransfer &transfer :
       lookahead_executable_weight_transfers_)
    if (transfer.plan.pre_execution)
      lookahead.push_back(&transfer);
  if (lookahead_model_weight_transfer_)
    lookahead.push_back(&*lookahead_model_weight_transfer_);
  std::ranges::sort(lookahead, [](const auto *lhs, const auto *rhs) {
    return lhs->plan.start_cycle < rhs->plan.start_cycle;
  });
  for (std::size_t index = 0; index < lookahead.size(); ++index) {
    ExecutableWeightTransfer &transfer = *lookahead[index];
    const std::uint64_t duration = transfer.plan.transfer_end_cycle;
    transfer.plan.start_cycle = std::max<std::uint64_t>(
        transfer.plan.start_cycle,
        weight_pager_->earliest_schedule_cycle(transfer.page));
    transfer.plan.transfer_end_cycle = transfer.plan.start_cycle + duration;
    transfer.launch_event_tag = 0x20000u + index;
    transfer.fence = weight_pager_->schedule(linkProgram, transfer.page,
        static_cast<std::size_t>(transfer.plan.start_cycle),
        static_cast<std::size_t>(transfer.plan.transfer_end_cycle),
        std::numeric_limits<std::size_t>::max(),
        transfer.launch_event_tag);
    transfer.plan.start_cycle = transfer.fence.scheduled_start_cycle;
    transfer.plan.transfer_end_cycle =
        transfer.fence.scheduled_end_cycle;
    stats_.weight_page_prefetches += transfer.block_lookahead ? transfer.uses.size() : 1;
    for (const C2cWeightSegment &segment : transfer.page.segments)
      stats_.weight_page_prefetch_bytes +=
          static_cast<std::size_t>(segment.vector_count) *
          hw::kPhysicalVectorBytes;
  }
  // Pages occupying one MEM idle interval can have different first uses but
  // share the same earliest queue collision. Admit all of them with one
  // rendezvous at that cut; stacked events would replay the wavefront skew.
  const auto eventAliases = weight_pager_->coalesce_page_ready_events();
  std::vector<ExecutionEpoch> mergedEpochs;
  for (auto& epoch : execution_epochs_) {
    for (const auto& [oldTag, newTag] : eventAliases)
      if (epoch.event_tag == oldTag) { epoch.event_tag = newTag; break; }
    const auto existing = std::ranges::find_if(mergedEpochs,
        [&](const auto& other) { return other.event_tag == epoch.event_tag; });
    if (existing == mergedEpochs.end()) mergedEpochs.push_back(std::move(epoch));
    else existing->transfer_indices.insert(existing->transfer_indices.end(),
        epoch.transfer_indices.begin(), epoch.transfer_indices.end());
  }
  execution_epochs_ = std::move(mergedEpochs);
  for (auto& transfer : executable_weight_transfers_)
    for (const auto& [oldTag, newTag] : eventAliases)
      if (transfer.page_ready_event_tag == oldTag) {
        transfer.page_ready_event_tag = newTag;
        break;
      }
  weight_pager_->finalize_schedule(linkProgram);
  if (!program.common_barrier_protocol)
    for (ExecutionEpoch &epoch : execution_epochs_)
      epoch.releases = weight_pager_->page_ready_releases(epoch.event_tag);
  stats_.execution_epochs += 1 + execution_epochs_.size();
  if (compilerMemSync) {
    // The compiler image retains its MEM_READ_SYNC page-out packets while the
    // runtime relinked view replaces them with idle time.  Apply the same
    // page-ready barriers to that image before comparing/merging the queues.
    weight_pager_->inject_page_ready_barriers(program);
    preserve_compiler_mem_sync(program, relinked);
  }
  executable_clock_active_ = true;
}

void ModelSession::release_due_executable_weight_pages() {
  if (!executable_clock_active_ || c2c_system_ == nullptr)
    return;
  if (runtime_.common_barrier_protocol()) {
    for (auto& transfer : executable_weight_transfers_)
      if (transfer.launch_event_tag != 0)
        transfer.launch_released = runtime_.common_transport_launched(
            static_cast<std::uint32_t>(transfer.launch_event_tag));
    return;
  }
  std::vector<ExecutableWeightTransfer *> launchOrder;
  const auto pending = [&](const ExecutableWeightTransfer& t) {
    // A released transfer is still a fence for the next launch until the
    // post-commit observer has seen its actual transport completion.
    return t.launch_event_tag && !(c2c_system_->chip().fast_timing() &&
        t.launch_released && t.actual_transport_ready_cycle);
  };
  for (ExecutableWeightTransfer &transfer : executable_weight_transfers_)
    if (pending(transfer)) launchOrder.push_back(&transfer);
  for (ExecutableWeightTransfer &transfer :
       lookahead_executable_weight_transfers_)
    if (pending(transfer)) launchOrder.push_back(&transfer);
  if (lookahead_model_weight_transfer_ &&
      lookahead_model_weight_transfer_->launch_event_tag != 0)
    launchOrder.push_back(&*lookahead_model_weight_transfer_);
  std::ranges::stable_sort(launchOrder, [](const auto *lhs, const auto *rhs) {
    return lhs->plan.start_cycle != rhs->plan.start_cycle
               ? lhs->plan.start_cycle < rhs->plan.start_cycle
               : lhs->plan.ready_cycle < rhs->plan.ready_cycle;
  });
  const auto release = [&](ExecutableWeightTransfer &transfer) {
    if (transfer.launch_event_tag == 0 || transfer.launch_released ||
        transfer.plan.start_cycle > runtime_.logical_cycles())
      return false;
    for (std::size_t side = 0; side < hw::kHemispheres; ++side) {
      if (transfer.fence.dma_issues_end[side] ==
          transfer.fence.dma_issues_begin[side])
        continue;
      const auto hemisphere = static_cast<Hemisphere>(side);
      c2c_system_->chip().icu().notify_tagged(
          IcuLocation::C2cDma(hemisphere), transfer.launch_event_tag);
      c2c_system_->chip().icu().notify_tagged(
          IcuLocation::C2cRx(hemisphere), transfer.launch_event_tag);
    }
    transfer.launch_released = true;
    return true;
  };
  // The physical machine has one DMA ICU and one RX ICU per hemisphere.
  // Keep one page-level transport instruction in flight.  A later launch
  // event remains pending even when its planned cycle has arrived, and is
  // released only after the preceding page has crossed DDR, RX and the MEM
  // write pipe.  Do not wait for that page's MEM ownership reservation to
  // retire: distinct Down pages target distinct queues and may be prefetched
  // while an earlier page remains reserved for its consumer.
  for (ExecutableWeightTransfer *transfer : launchOrder) {
    if (!transfer->launch_released) {
      if (!release(*transfer)) break;
    }
    if (!weight_pager_->transport_ready(transfer->fence)) break;
  }
}

void ModelSession::observe_executable_weight_page_tick() {
  if (!executable_clock_active_ || !weight_pager_)
    return;
  const auto physicalCycle =
      static_cast<std::int64_t>(runtime_.physical_cycles());
  if (execution_trace_enabled_ && !indexed_weights_.empty())
    record_indexed_reads(runtime_, *c2c_system_, runtime_.execution_trace_local_cycle(physicalCycle),
                         "C2C.IndexedWeightRead");
  const auto observe = [&](ExecutableWeightTransfer &transfer) {
    // This callback runs after the ICU tick, before the session copies
    // launch_released. Observe the first actual issue independently of
    // that copy and retain the existing actual_start diagnostic interval.
    if (transfer.fence.common_stop_cycle && !transfer.first_dma_cycle &&
        transfer.launch_event_tag && weight_pager_->started(transfer.fence) &&
        runtime_.common_transport_launched(static_cast<std::uint32_t>(transfer.launch_event_tag))) {
      transfer.first_dma_cycle = physicalCycle;
      transfer.first_dma_logical = runtime_.logical_cycles();
    }
    if (execution_trace_enabled_ && transfer.first_dma_cycle && !transfer.trace_recorded) {
      // A linked common page emits one receive per DMA segment in the
      // same launch order. Observe each side's first actual RX issue, as
      // the DMA can start before it owns any on-chip route.
      const auto &fence = transfer.fence;
      auto &icu = c2c_system_->chip().icu();
      for (std::size_t side = 0; side < hw::kHemispheres; ++side)
        if (!transfer.first_rx_cycle[side] &&
            fence.dma_issues_end[side] > fence.dma_issues_begin[side] &&
            icu.c2c_rx_iq(static_cast<Hemisphere>(side)).issued_count() >
                fence.dma_issues_begin[side])
          transfer.first_rx_cycle[side] = physicalCycle;
    }
    if (transfer.launch_event_tag == 0 || !transfer.launch_released ||
        transfer.trace_recorded)
      return;
    if (!transfer.actual_start_cycle &&
        weight_pager_->started(transfer.fence))
      transfer.actual_start_cycle = physicalCycle;
    if (!transfer.actual_transport_ready_cycle
        && weight_pager_->transport_ready(transfer.fence))
      transfer.actual_transport_ready_cycle = physicalCycle + 1;
    if (!transfer.actual_ready_cycle) {
      if (!(runtime_.common_barrier_protocol()
              ? runtime_.common_transport_committed(static_cast<std::uint32_t>(transfer.launch_event_tag))
              : weight_pager_->ready(transfer.fence)))
        return;
      if (!transfer.actual_start_cycle)
        transfer.actual_start_cycle = physicalCycle;
      transfer.actual_ready_cycle = physicalCycle + 1;
      if (std::getenv("FTLPU_VERIFY_EXECUTABLE_WEIGHTS") != nullptr)
        verify_c2c_weight_page_residency(*c2c_system_, transfer.page);
      record_weight_page_trace(transfer);
    }
  };
  for (ExecutableWeightTransfer &transfer : executable_weight_transfers_)
    observe(transfer);
  for (ExecutableWeightTransfer &transfer :
       lookahead_executable_weight_transfers_)
    observe(transfer);
  if (lookahead_model_weight_transfer_)
    observe(*lookahead_model_weight_transfer_);

  // The common controller aggregates exact committed instances. It resumes
  // every compute queue together, so legacy phase releases do not apply.
  if (runtime_.common_barrier_protocol()) {
    for (auto& epoch : execution_epochs_)
      epoch.released = std::ranges::all_of(epoch.transfer_indices,
          [&](auto index) { return executable_weight_transfers_.at(index).actual_ready_cycle.has_value(); });
    return;
  }

  // QCTL loads this same phase plan from the executable. Runtime owns its
  // post-commit edge; ModelSession only records transport diagnostics.
  if (runtime_.queue_control_protocol()) {
    for (auto& epoch : execution_epochs_)
      epoch.released=runtime_.queue_release_complete(static_cast<std::uint32_t>(epoch.event_tag));
    return;
  }

  // An epoch event represents a set of SRAM resources, not one transfer.
  // Release it only after every page required by that epoch has committed.
  // A release phase is a real multi-ICU rendezvous: all queues in that phase
  // must have reached their WAIT_EVENT before any receives the token.  This
  // matters when C2C runs later than its static estimate.  Otherwise an MXM
  // queue can consume a latched token while its MEM producer is still in the
  // NOP that originally separated ingress from the consumer boundary.
  for (ExecutionEpoch &epoch : execution_epochs_) {
    if (epoch.released)
      continue;
    bool allReady = true;
    std::int64_t readyCycle = 0;
    for (const std::size_t transferIndex : epoch.transfer_indices) {
      const auto &transfer = executable_weight_transfers_.at(transferIndex);
      if (!transfer.actual_ready_cycle) {
        allReady = false;
        break;
      }
      readyCycle = std::max(readyCycle, *transfer.actual_ready_cycle);
    }
    if (!allReady)
      continue;
    if (!epoch.actual_ready_cycle)
      epoch.actual_ready_cycle = readyCycle;
    release_queue_phase(epoch,c2c_system_->chip().icu(),physicalCycle+1);
  }
}

std::size_t ModelSession::settle_executable_weight_lookahead() {
  if (!weight_pager_ || !c2c_system_ || !lookahead_invocation_index_)
    return 0;
  std::vector<ExecutableWeightTransfer *> transfers;
  for (ExecutableWeightTransfer &transfer :
       lookahead_executable_weight_transfers_)
    if (transfer.plan.pre_execution && transfer.launch_event_tag != 0)
      transfers.push_back(&transfer);
  if (lookahead_model_weight_transfer_ &&
      lookahead_model_weight_transfer_->launch_event_tag != 0)
    transfers.push_back(&*lookahead_model_weight_transfer_);
  if (transfers.empty())
    return 0;

  std::ranges::stable_sort(transfers, [](const auto *lhs, const auto *rhs) {
    return lhs->plan.start_cycle != rhs->plan.start_cycle
               ? lhs->plan.start_cycle < rhs->plan.start_cycle
               : lhs->plan.ready_cycle < rhs->plan.ready_cycle;
  });
  // Once the executable drains, planned launch cycles no longer matter, but
  // the single physical C2C ICU still executes one page instruction at a
  // time. Release only the first unfinished page here; the wait loop below
  // advances to the next page after real completion.
  const auto releaseTransfer = [&](ExecutableWeightTransfer &transfer) {
    if (transfer.launch_released) return;
    for (std::size_t side = 0; side < hw::kHemispheres; ++side) {
      if (transfer.fence.dma_issues_end[side] ==
          transfer.fence.dma_issues_begin[side])
        continue;
      const auto hemisphere = static_cast<Hemisphere>(side);
      c2c_system_->chip().icu().notify_tagged(
          IcuLocation::C2cDma(hemisphere), transfer.launch_event_tag);
      c2c_system_->chip().icu().notify_tagged(
          IcuLocation::C2cRx(hemisphere), transfer.launch_event_tag);
    }
    transfer.launch_released = true;
  };
  if (const auto first = std::ranges::find_if(transfers,
          [](const auto *transfer) { return !transfer->launch_released; });
      first != transfers.end())
    releaseTransfer(**first);

  std::size_t maximumCycles = 4096;
  for (const ExecutableWeightTransfer *transfer : transfers)
    for (const C2cWeightSegment &segment : transfer->page.segments) {
      const std::size_t vectors = segment.vector_count;
      if (vectors > (std::numeric_limits<std::size_t>::max() -
                     maximumCycles) /
                        64)
        throw std::overflow_error("lookahead C2C timeout overflows size_t");
      maximumCycles += vectors * 64;
    }
  const auto physicalBase = static_cast<std::int64_t>(c2c_system_->cycle());
  std::size_t waited = 0;
  const auto allReady = [&] {
    return std::ranges::all_of(transfers, [&](const auto *transfer) {
      return weight_pager_->ready(transfer->fence);
    });
  };
  InstructionControlUnit::DispatchWindow window(c2c_system_->chip().icu());
  while (!allReady() && waited < maximumCycles) {
    // Use the same half-open [tick, tick + 1) interval as the runtime callback.
    // This direct tick advances the shared device clock before we inspect it.
    const auto physicalCycle = static_cast<std::int64_t>(c2c_system_->cycle());
    c2c_system_->tick();
    ++waited;
    for (ExecutableWeightTransfer *transfer : transfers) {
      if (!transfer->actual_start_cycle &&
          weight_pager_->started(transfer->fence))
        transfer->actual_start_cycle = physicalCycle;
      if (!transfer->actual_transport_ready_cycle
          && weight_pager_->transport_ready(transfer->fence))
        transfer->actual_transport_ready_cycle = physicalCycle + 1;
      if (!transfer->trace_recorded &&
          weight_pager_->ready(transfer->fence)) {
        if (!transfer->actual_start_cycle)
          transfer->actual_start_cycle = physicalCycle;
        transfer->actual_ready_cycle = physicalCycle + 1;
        record_weight_page_trace(*transfer);
      }
    }
    for (std::size_t index = 0; index < transfers.size(); ++index) {
      auto &transfer = *transfers[index];
      if (transfer.launch_released) continue;
      const bool predecessorReady = index == 0 ||
          weight_pager_->transport_ready(transfers[index - 1]->fence);
      if (predecessorReady) releaseTransfer(transfer);
      break;
    }
  }
  if (!allReady())
    throw std::runtime_error(
        "inter-invocation C2C weight lookahead timed out");
  if (std::getenv("FTLPU_VERIFY_LOOKAHEAD_WEIGHTS") != nullptr)
    for (const ExecutableWeightTransfer *transfer : transfers)
      verify_c2c_weight_page_residency(*c2c_system_, transfer->page);
  for (ExecutableWeightTransfer *transfer : transfers) {
    if (!transfer->actual_start_cycle)
      transfer->actual_start_cycle = physicalBase;
    if (!transfer->actual_ready_cycle)
      transfer->actual_ready_cycle = physicalBase + static_cast<std::int64_t>(waited);
    if (!transfer->actual_transport_ready_cycle)
      transfer->actual_transport_ready_cycle =
          transfer->actual_ready_cycle;
    record_weight_page_trace(*transfer);
    transfer->ready_before_execution = true;
  }
  if (lookahead_model_weight_transfer_) {
    ready_weight_page_ =
        *lookahead_model_weight_transfer_->model_page_index;
    inflight_weight_page_.reset();
  }
  if (waited != 0) {
    stats_.weight_page_wait_cycles += waited;
    stats_.weight_page_boundary_wait_cycles += waited;
  }
  return waited;
}

void ModelSession::record_weight_page_trace(
    ExecutableWeightTransfer &transfer) {
  if (transfer.trace_recorded || !transfer.actual_start_cycle ||
      !transfer.actual_ready_cycle)
    return;
  // Transfer completion is also consumed by page scheduling. Only the
  // descriptive strings and trace intervals are optional.
  if (!execution_trace_enabled_ && !std::getenv("FTLPU_SESSION_PROGRESS")) {
    transfer.trace_recorded = true;
    return;
  }
  const std::int64_t transportReady =
      transfer.actual_transport_ready_cycle.value_or(
          *transfer.actual_ready_cycle);
  std::ostringstream bindings;
  for (std::size_t index = 0; index < transfer.uses.size(); ++index) {
    if (index != 0)
      bindings << '+';
    bindings << transfer.uses[index].binding_index;
  }
  const std::size_t c2cStreamCount =
      c2c_system_->chip().hardware_configuration()
          .c2c_streams_per_direction;
  const std::size_t fabricStreamBase =
      transfer.page.fabric_stream_base.value_or(
          static_cast<std::uint16_t>(hw::kWestStreams - c2cStreamCount));
  if (std::getenv("FTLPU_SESSION_PROGRESS") != nullptr)
    std::clog << "FTLPU executable page complete: binding="
              << bindings.str() << " page=" << transfer.plan.page_index
              << " bank=" << transfer.plan.bank
              << " planned_start=" << transfer.plan.start_cycle
              << " consumer=" << transfer.plan.ready_cycle
              << " actual_start=" << *transfer.actual_start_cycle
              << " transport_ready=" << transportReady
              << " actual_ready=" << *transfer.actual_ready_cycle
              << std::endl;
  for (std::size_t side = 0; side < hw::kHemispheres; ++side) {
    if (transfer.plan.bytes[side] == 0)
      continue;
    const char *sideName = side == 0 ? "E" : "W";
    const auto &streams = !transfer.fence.rx_streams[side].empty()
        ? transfer.fence.rx_streams[side] : transfer.page.fabric_streams;
    const auto bandwidth = std::uint64_t(streams.empty() ? c2cStreamCount : streams.size())
                           * c2c_bytes_per_stream_per_cycle_;
    std::ostringstream fabricStreams;
    if (AxiProfile::distributed && streams.empty()) {
      for (std::size_t i = 0; i < c2cStreamCount; ++i)
        fabricStreams << (i ? "/" : "") << AxiProfile::data_sr(i);
    } else if (streams.empty()) {
      fabricStreams << fabricStreamBase << ".." << (fabricStreamBase + c2cStreamCount - 1);
    } else {
      for (std::size_t i = 0; i < streams.size(); ++i)
        fabricStreams << (i ? "/" : "") << streams[i];
    }
    std::ostringstream detail;
    detail << "page=" << transfer.plan.page_index
           << " bank=" << transfer.plan.bank
           << " bindings=" << bindings.str()
           << " bytes=" << transfer.plan.bytes[side]
           << " bandwidth=" << bandwidth << "B/cycle"
           << " fabric_streams=" << fabricStreams.str()
           << " candidate_lanes=" << (transfer.page.fabric_streams.empty()
                                       ? c2cStreamCount : transfer.page.fabric_streams.size())
           << " consumer_cycle=" << transfer.plan.ready_cycle
           << " transport_ready=" << transportReady
           << " actual_ready=" << *transfer.actual_ready_cycle
           << " phase=";
    if (transfer.block_lookahead)
      detail << "block_lookahead";
    else if (transfer.inter_invocation_lookahead)
      detail << "inter_invocation_lookahead";
    else if (transfer.plan.pre_execution)
      detail << "pre_execution";
    else if (transfer.fence.common_stop_cycle) {
      const auto stop = *transfer.fence.common_stop_cycle;
      const auto issue = transfer.first_dma_logical.value_or(stop);
      detail << (issue < stop ? "overlap" : "serialized")
             << " lease_cycle=" << transfer.fence.scheduled_start_cycle
             << " stop_cycle=" << stop;
      if (transfer.first_rx_cycle[side])
        detail << " first_rx_cycle=" << *transfer.first_rx_cycle[side];
      if (transfer.first_dma_cycle && transportReady > *transfer.first_dma_cycle)
        detail << " first_dma_cycle=" << *transfer.first_dma_cycle
               << " first_dma_logical=" << issue
               << " payload_bytes_per_cycle=" << double(transfer.plan.bytes[side]) /
                      double(transportReady - *transfer.first_dma_cycle);
    }
    else
      detail << (transfer.fence.scheduled_start_cycle < transfer.plan.ready_cycle
                     ? "overlap" : "serialized");
    if (transfer.plan.pre_execution && (transfer.block_lookahead || !transfer.inter_invocation_lookahead) &&
        transportReady > *transfer.actual_start_cycle)
      detail << " payload_bytes_per_cycle=" << double(transfer.plan.bytes[side]) /
                    double(transportReady - *transfer.actual_start_cycle);
    if (transfer.model_page_index)
      detail << " scope=model invocation_page="
             << *transfer.model_page_index;
    // Tick observations use the runtime's absolute physical clock. The trace
    // segment adds its own origin; standalone pre-execution transfers already
    // carry local timestamps.
    const bool absolute = !transfer.plan.pre_execution || transfer.inter_invocation_lookahead;
    const auto traceStart = absolute ? runtime_.execution_trace_local_cycle(*transfer.actual_start_cycle)
                                    : *transfer.actual_start_cycle;
    const auto traceEnd = absolute ? runtime_.execution_trace_local_cycle(transportReady) : transportReady;
    runtime_.record_execution_trace_interval(traceStart,
        traceEnd,
        std::string("C2C.") + sideName + ".Prefetch", detail.str());
    // These two rows describe the reservation envelope. Per-tick
    // activity is recorded separately by the actual transport queues.
    const auto rxStart = absolute && transfer.first_rx_cycle[side]
        ? runtime_.execution_trace_local_cycle(*transfer.first_rx_cycle[side]) : traceStart;
    runtime_.record_execution_trace_interval(rxStart,
        traceEnd,
        std::string("SR.") + sideName + ".C2C.Shared",
        "page=" + std::to_string(transfer.plan.page_index) +
            " bank=" + std::to_string(transfer.plan.bank) +
            " streams=" + fabricStreams.str());
    runtime_.record_execution_trace_interval(rxStart,
        traceEnd,
        std::string("MEM.") + sideName + ".C2CWrite",
        "page=" + std::to_string(transfer.plan.page_index) +
            " bank=" + std::to_string(transfer.plan.bank));
  }
  transfer.trace_recorded = true;
}

void ModelSession::ensure_weight_page(std::uint32_t page_index) {
  if (ready_weight_page_ == page_index) {
    ++stats_.weight_page_hidden_prefetches;
    return;
  }
  if (inflight_weight_page_ != page_index) {
    if (inflight_weight_page_)
      throw std::logic_error(
          "cannot replace a model weight page while another page is in flight");
    // Standalone C2C transactions, including resident uploads during session
    // load, leave their ICU programs launched. Start each unscheduled model
    // page from a fresh execution context; SRAM and DDR contents survive.
    c2c_system_->clear_completed_program();
    start_weight_page(page_index);
  }
  const std::size_t waitCycles = wait_for_standalone_weight_page(
      std::max<std::size_t>(1024, weight_pager_->stats().vectors * 64));
  if (execution_trace_enabled_ && waitCycles != 0) {
    runtime_.record_execution_trace_interval(
        0, static_cast<std::int64_t>(waitCycles), "C2C.ModelWeightPage",
        "page=" + std::to_string(page_index) + " phase=" +
            (completed_invocation_ ? "layer_boundary" : "initial"));
  }
  stats_.weight_page_wait_cycles += waitCycles;
  if (completed_invocation_)
    stats_.weight_page_boundary_wait_cycles += waitCycles;
  else
    stats_.weight_page_initial_wait_cycles += waitCycles;
  ready_weight_page_ = page_index;
  inflight_weight_page_.reset();
  weight_pager_->retire();
}

void require_fast_compatible(const ModelPackage& package) {
  if (!package.embedding_lookups.empty() || !package.host_lm_heads.empty())
    throw std::invalid_argument("Fast incompatible with host embedding or LM head");
  for (const auto& executable : package.executables) {
    if (executable.serialized_program.empty())
      require_fast_compatible(executable.program, executable.name);
    else
      require_fast_compatible(materialize_model_executable(executable), executable.name);
  }
}

void ModelSession::load(ModelPackage package) {
  load(std::move(package), 0);
}

void ModelSession::load(ModelPackage package, std::uint64_t firstFreeDdrAddress) {
  if (AxiProfile::distributed && firstFreeDdrAddress % AxiProfile::beat)
    throw std::invalid_argument("C2C D transfers require a beat-aligned DDR base");
  validate_model_package(package);
  if (c2c_system_ && c2c_system_->chip().fast_timing()) require_fast_compatible(package);
  // Validate the full packed range before initializing any page. The cursor
  // after the last vector must still be representable for later allocations.
  auto pageBudget = (UINT64_MAX - firstFreeDdrAddress) / hw::kPhysicalVectorBytes;
  for (const auto &page : package.weight_pages)
    for (const auto &segment : page.segments) {
      if (segment.vector_count > pageBudget)
        throw std::overflow_error("C2C model weight page address overflow");
      pageBudget -= segment.vector_count;
    }
  // A QCTL relink recomputes the command ABI. Check the original hardware
  // and transport identity before planning or writing any resident data.
  for (const auto& executable : package.executables) {
    validate_session_target(executable, executable.program);
    if (!executable.serialized_program.empty())
      validate_session_target(executable, read_binary_program_metadata(executable.serialized_program));
  }
  auto nextPlan=SessionMemoryPlanner::plan(package);
  if(!resident_columns_.empty() && (!runtime_.can_load_program() || package.invocations.size()!=1 ||
      !nextPlan.resident_tensors.empty() || !package.states.empty()))
    throw std::logic_error("incompatible package while SRAM columns are live");
  resident_imports_.clear();resident_exports_.clear();
  retained_inputs_.clear();checked_inputs_.clear();
  memory_plan_=std::move(nextPlan);
  package_ = std::move(package);
  values_.clear();
  recurrent_io_.clear();
  ddr_outputs_.clear();
  ddr_inputs_.clear();
  ddr_input_segments_.clear();
  ddr_store_imem_trace_ = nullptr;
  external_ddr_end_ = firstFreeDdrAddress;
  executable_ddr4_address_ = firstFreeDdrAddress;
  host_input_overrides_.clear();
  table_inputs_.clear();
  indexed_weights_.clear();
  moe_operands_.clear();
  moe_observer_.reset();
  device_values_.clear();
  state_backing_.clear();
  prefetched_inputs_.clear();
  prefetched_input_consumer_.reset();
  stats_ = {};
  load_stats_ = {};
  last_linked_program_.reset();
  pre_execution_icu_programs_.clear();
  executable_weight_transfers_.clear();
  lookahead_executable_weight_transfers_.clear();
  lookahead_model_weight_transfer_.reset();
  lookahead_invocation_index_.reset();
  completed_invocation_ = false;
  execution_trace_has_segment_ = false;
  execution_trace_cycle_cursor_ = 0;
  const ExecutableHardwareConfig *sessionHardware = nullptr;
  const bool usesLpu = !package_.invocations.empty() ||
                       !memory_plan_.resident_tensors.empty() ||
                       !memory_plan_.persistent_states.empty();
  if (usesLpu && !package_.executables.empty()) {
    sessionHardware = &package_.executables.front().program.hardware;
    for (const ModelExecutable &executable : package_.executables) {
      const auto &candidate = executable.program.hardware;
      if (candidate.lpu_clock_mhz != sessionHardware->lpu_clock_mhz ||
          candidate.ddr_peak_bandwidth_mbytes_per_second !=
              sessionHardware->ddr_peak_bandwidth_mbytes_per_second ||
          candidate.ddr_scheduling_efficiency_percent !=
              sessionHardware->ddr_scheduling_efficiency_percent ||
          candidate.ddr_read_latency_cycles !=
              sessionHardware->ddr_read_latency_cycles ||
          candidate.ddr_write_latency_cycles !=
              sessionHardware->ddr_write_latency_cycles ||
          candidate.ddr_read_latency_jitter_cycles !=
              sessionHardware->ddr_read_latency_jitter_cycles ||
          candidate.ddr_write_latency_jitter_cycles !=
              sessionHardware->ddr_write_latency_jitter_cycles ||
          candidate.ddr_request_queue_depth !=
              sessionHardware->ddr_request_queue_depth ||
          candidate.ddr_latency_random_seed !=
              sessionHardware->ddr_latency_random_seed)
        throw std::invalid_argument(
            "all executables in one session must share the external-memory "
            "target configuration");
    }
    configure_external_transport(
        effective_external_transport(*sessionHardware));
  }
  prepare_weight_pages();
  const bool report_progress = std::getenv("FTLPU_SESSION_PROGRESS") != nullptr;
  if (report_progress)
    std::clog << "FTLPU session resident uploads: "
              << memory_plan_.resident_tensors.size() << std::endl;
  for (const auto &resident : memory_plan_.resident_tensors) {
    const std::size_t upload_index = stats_.resident_uploads + 1;
    if (report_progress &&
        (memory_plan_.resident_tensors.size() <= 16 || upload_index == 1 ||
         upload_index == memory_plan_.resident_tensors.size() ||
         upload_index % 25 == 0))
      std::clog << "FTLPU resident upload " << upload_index << '/'
                << memory_plan_.resident_tensors.size() << ": "
                << resident.value << " base_row=" << resident.binding.base_row
                << " bytes=" << resident.binding.byte_size << std::endl;
    if (sessionHardware == nullptr)
      throw std::logic_error(
          "resident LPU data requires an executable hardware target");
    upload_binding_through_c2c(
        resident.binding, resolve_value(resident.value), *sessionHardware,
        "C2C.ResidentInput", "value=" + resident.value);
    ++stats_.resident_uploads;
    stats_.resident_upload_bytes +=
        static_cast<std::size_t>(resident.binding.byte_size);
  }
  for (const ModelState &state : package_.states) {
    const std::size_t elements = element_count(state.shape);
    const std::size_t bytesPerElement = element_size(state.element_type);
    if (elements > std::numeric_limits<std::size_t>::max() / bytesPerElement)
      throw std::overflow_error("persistent state backing is too large");
    const std::size_t logicalBytes = elements * bytesPerElement;
    const auto [_, inserted] = state_backing_.emplace(
        state.name, std::vector<std::uint8_t>(logicalBytes, 0));
    if (!inserted)
      throw std::logic_error("duplicate persistent state backing: " +
                             state.name);
    ++stats_.state_initializations;
    stats_.state_initialization_bytes += logicalBytes;
  }
  load_stats_ = stats_;
  loaded_ = true;
}

void ModelSession::load_file(const std::filesystem::path &path) {
  load(read_model_package(path, ModelPackageLoadMode::LazyExecutables));
}

void ModelSession::retain_output_in_ddr(const std::string& name) {
  if (!loaded_ || !c2c_system_ || !ddr_outputs_.emplace(name,std::make_shared<StoredDdrBinding>()).second)
    throw std::logic_error("invalid DDR retention request for " + name);
}

void ModelSession::bind_recurrent_io(const std::string& input, const std::string& output) {
  bind_recurrent_io(std::span<const std::string>(&input, 1), output);
}

void ModelSession::bind_recurrent_io(std::span<const std::string> inputs, const std::string& output) {
  const auto *src = find_value_metadata(output);
  if (!loaded_ || !c2c_system_ || !src || !src->external_output || inputs.empty() ||
      ddr_outputs_.contains(output) || (inputs.size() > 1 && src->shape.empty()))
    throw std::invalid_argument("invalid recurrent DDR output " + output);
  const auto bytes = element_size(src->element_type);
  const auto elements = element_count(src->shape);
  if (!elements || elements > std::numeric_limits<std::uint64_t>::max() / bytes)
    throw std::invalid_argument("invalid recurrent DDR extent " + output);
  std::map<std::string,RecurrentSource> edges;
  std::uint64_t cursor = 0;
  for (const auto &input : inputs) {
    const auto *dst = find_value_metadata(input);
    if (!dst || !dst->external_input || src->element_type != dst->element_type ||
        src->shape.size() != dst->shape.size() || input == output ||
        (!src->shape.empty() && !std::equal(src->shape.begin()+1, src->shape.end(), dst->shape.begin()+1)) ||
        recurrent_io_.contains(input) || table_inputs_.contains(input) || indexed_weights_.contains(input) ||
        !edges.emplace(input, RecurrentSource{output, cursor * bytes}).second)
      throw std::invalid_argument("invalid recurrent DDR edge " + output + " -> " + input);
    const auto size = element_count(dst->shape);
    if (!size || size > elements - cursor)
      throw std::invalid_argument("invalid recurrent segment extent " + input);
    cursor += size;
  }
  if (cursor != elements)
    throw std::invalid_argument("incomplete recurrent DDR output " + output);
  retain_output_in_ddr(output);
  recurrent_io_.merge(edges);
}

void ModelSession::trace_ddr_store_imem(std::ostream& out) {
  out << "batch_start\tbatch_end\tbinding\tqueue\tqueue_index\tpc\tqueue_issued"
         "\tsync_completed\tword_u32_low_first\n";
  ddr_store_imem_trace_ = &out;
}

std::shared_ptr<const StoredDdrBinding> ModelSession::stored_output(const std::string& name) const {
  const auto& source = ddr_outputs_.at(name);
  if (!source->system || source->words.empty()) throw std::logic_error("requested DDR output was not stored");
  return source;
}

void ModelSession::bind_ddr_input(const std::string& name, std::shared_ptr<const StoredDdrBinding> source,
    std::uint64_t logicalOffset) {
  if (!loaded_ || !source || !c2c_system_ || source->system != c2c_system_ ||
      source->words.empty() || ddr_inputs_.contains(name))
    throw std::logic_error("invalid DDR input reference for " + name);
  // The allocation cursor can already include this session's weights.
  // Only the original reservation protects an external snapshot.
  for (const auto &[word, address] : source->words)
    if (address > external_ddr_end_ || hw::kPhysicalVectorBytes > external_ddr_end_ - address)
      throw std::invalid_argument("DDR input exceeds the range reserved at load for " + name);
  ddr_inputs_.emplace(name, DdrInput{std::move(source), logicalOffset});
}

void ModelSession::bind_ddr_columns(const std::string& name,
                                    std::shared_ptr<const StoredDdrBinding> source,
                                    std::uint64_t firstColumn) {
  const auto* value = find_value_metadata(name);
  if (!loaded_ || !value || !value->external_input)
    throw std::logic_error("invalid DDR column reference for " + name);
  bind_ddr_input(name, std::move(source), 0);
  ddr_inputs_.at(name).first_column = firstColumn;
}

void ModelSession::set_state(std::string name,
                             std::span<const std::uint8_t> data) {
  if (!loaded_)
    throw std::logic_error("no FTLPU model package is loaded");
  const auto state = state_backing_.find(name);
  if (state == state_backing_.end())
    throw std::out_of_range("unknown FTLPU model state: " + name);
  if (data.size() != state->second.size())
    throw std::invalid_argument("persistent state byte size mismatch for " +
                                name + ": expected " +
                                std::to_string(state->second.size()) +
                                ", got " + std::to_string(data.size()));
  std::copy(data.begin(), data.end(), state->second.begin());
  ++stats_.state_initializations;
  stats_.state_initialization_bytes += data.size();
}

std::vector<std::uint8_t> ModelSession::read_state(const std::string &name) {
  if (!loaded_)
    throw std::logic_error("no FTLPU model package is loaded");
  const auto state = state_backing_.find(name);
  if (state == state_backing_.end())
    throw std::out_of_range("unknown FTLPU model state: " + name);
  return state->second;
}

void ModelSession::reset_states() {
  if (!loaded_)
    throw std::logic_error("no FTLPU model package is loaded");
  for (const auto &[input, source] : recurrent_io_) {
    ddr_inputs_.erase(input);
    if (!source.byte_offset)
      ddr_outputs_.at(source.output) = std::make_shared<StoredDdrBinding>();
  }
  for (auto &[name, state] : state_backing_) {
    (void)name;
    std::fill(state.begin(), state.end(), 0);
    ++stats_.state_initializations;
    stats_.state_initialization_bytes += state.size();
  }
}

const ModelValue *
ModelSession::find_value_metadata(const std::string &name) const {
  for (const auto &value : package_.values)
    if (value.name == name)
      return &value;
  return nullptr;
}

void ModelSession::set_indexed_weight(std::string name, IndexedWeightSource source) {
  if (c2c_system_ && c2c_system_->chip().fast_timing())
    throw std::invalid_argument("Fast incompatible with device-indexed weight pages");
  if (!loaded_ || !c2c_system_ || completed_invocation_ || source.page_bases.empty() ||
      !source.table_rows || source.table_rows >= (1u<<31) || source.index_address%4 ||
      source.index_address/4 >= (1ULL<<40))
    throw std::invalid_argument("invalid indexed weight input or session state");
  bool used=false;
  for (const auto& inv:package_.invocations) for (const auto& ref:inv.inputs) {
    if (ref.value!=name) continue;
    const auto& exe=package_.executables.at(inv.executable_index).program;
    const auto& binding=find_binding(exe,BindingAccess::Input,ref.binding_index);
    if (!binding.paged_weight || binding.role!="weight" || binding.page_count!=source.page_bases.size())
      throw std::invalid_argument("indexed source requires a paged weight at every use");
    used=true;
  }
  if (!used || std::ranges::any_of(source.page_bases,[](auto base){return base%512!=0;}))
    throw std::invalid_argument("no matching paged binding or unaligned weight table");
  table_inputs_.erase(name);
  prefetched_inputs_.erase(name);
  host_input_overrides_.erase(name);
  indexed_weights_[std::move(name)]=std::move(source);
}

void ModelSession::set_moe_observer(std::shared_ptr<const MoeTileObserver> observer) {
  moe_observer_ = std::move(observer);
}

void ModelSession::set_moe_operands(std::size_t index, std::filesystem::path file) {
  if (c2c_system_ && c2c_system_->chip().fast_timing())
    throw std::invalid_argument("Fast incompatible with grouped MoE");
  if (!loaded_ || index >= package_.invocations.size())
    throw std::invalid_argument("MoE operands require a loaded invocation");
  if (!c2c_system_ || file.empty())
    throw std::invalid_argument("MoE requires C2C and a BF16 operand file");
  moe_operands_[index] = std::move(file);
}

void ModelSession::set_input(std::string name,
                             std::span<const std::uint8_t> data) {
  if (!loaded_)
    throw std::logic_error("no FTLPU model package is loaded");
  const ModelValue *metadata = find_value_metadata(name);
  if (!metadata || !metadata->external_input)
    throw std::invalid_argument(
        "FTLPU model input is not declared as external");
  host_input_overrides_.insert(name);
  table_inputs_.erase(name);
  indexed_weights_.erase(name);
  prefetched_inputs_.erase(name);
  values_[std::move(name)] =
      std::vector<std::uint8_t>(data.begin(), data.end());
}

const std::vector<std::uint8_t> &
ModelSession::resolve_value(const std::string &name) const {
  if (const auto value = values_.find(name); value != values_.end())
    return value->second;
  for (const auto &tensor : package_.tensors)
    if (tensor.name == name)
      return tensor.data;
  throw std::out_of_range("FTLPU model value is not available: " + name);
}

void ModelSession::run_invocation(std::size_t index, std::size_t drain_cycles) {
  execute_invocation(index, drain_cycles, false);
}

void ModelSession::run_invocation_to_completion(std::size_t index) {
  execute_invocation(index, 0, true);
}

void ModelSession::execute_invocation(std::size_t index, std::size_t drain_cycles,
                                      bool await_quiescence) {
  if (!loaded_)
    throw std::logic_error("no FTLPU model package is loaded");
  if (index >= package_.invocations.size())
    throw std::out_of_range("FTLPU model invocation index is out of range");
  if (prefetched_input_consumer_ != index) prefetched_inputs_.clear();
  last_linked_program_.reset();
  const bool reportProgress = std::getenv("FTLPU_SESSION_PROGRESS") != nullptr;
  const auto report = [&](const char *phase) {
    if (reportProgress)
      std::clog << "FTLPU invocation " << index << ": " << phase << std::endl;
  };
  report("begin");
  const auto &invocation = package_.invocations[index];
  const auto &executable = package_.executables.at(invocation.executable_index);
  const SessionInvocationPlan &invocation_plan =
      memory_plan_.invocations.at(index);
  auto compiledInput = materialize_session_program(executable);
  if (invocation.weight_page != 0xffffffffu)
    ensure_weight_page(invocation.weight_page);
  report("model weight page ready");
  // A single resident RCU page already has its final routing queues.
  // Only ordinary QCTL images have a boundary recipe for the pager.
  const bool routedTile = moe_operands_.contains(index) &&
      !compiledInput.routing_descriptors.empty() && !compiledInput.queue_link_source.required &&
      compiledInput.queue_link_source.queues.empty();
  const bool queueControlRequested=compiledInput.queue_control_protocol && !routedTile;
  if(queueControlRequested) compiledInput=macro_queue_link_input(compiledInput);
  BinaryProgram program =
      parameterize_program(package_, invocation, invocation_plan,std::move(compiledInput));
  const bool finalQueueEncoding=queueControlRequested || std::getenv("FTLPU_QUEUE_CONTROL_FINAL_ENCODING")!=nullptr;
  report("program parameterized");
  checked_inputs_=check_resident_columns(program,invocation_plan,resident_columns_);

  const std::size_t stateIngressCyclesBefore = stats_.c2c_ingress_cycles;
  const std::size_t stateIngressBytesBefore = stats_.c2c_ingress_bytes;
  for (const SessionStatePlan &state : invocation_plan.states) {
    const BinaryBinding &binding =
        find_binding(program, BindingAccess::Internal, state.binding_index);
    const auto backing = state_backing_.find(state.state);
    if (backing == state_backing_.end())
      throw std::logic_error("persistent state backing is unavailable: " +
                             state.state);
    const std::size_t residentBytes =
        static_cast<std::size_t>(binding.byte_size);
    if (backing->second.size() < residentBytes)
      throw std::logic_error(
          "persistent state backing is smaller than its SRAM window: " +
          state.state);
    upload_binding_through_c2c(
        binding,
        std::span<const std::uint8_t>(backing->second.data(), residentBytes),
        program.hardware, "C2C.StatePageIn", "state=" + state.state);
    ++stats_.state_page_ins;
  }
  const std::size_t statePageInCycles =
      stats_.c2c_ingress_cycles - stateIngressCyclesBefore;
  const std::size_t statePageInBytes =
      stats_.c2c_ingress_bytes - stateIngressBytesBefore;
  stats_.state_page_in_cycles += statePageInCycles;
  stats_.state_page_in_bytes += statePageInBytes;
  report("persistent state paged in");

  const bool batchedInputs = try_batch_planar_inputs(program, invocation_plan);
  if (batchedInputs) report(ddr_inputs_.empty() ? "batched planar host inputs" : "batched planar inputs and DDR columns");
  for (const SessionInputPlan &input : invocation_plan.inputs) {
    if (resident_imports_.contains(input.value)) {
      ++stats_.device_aliases;
      continue;
    }
    if (batchedInputs && input.transfer == SessionTransferKind::HostUpload) continue;
    const auto& destinationBinding = find_binding(program, BindingAccess::Input, input.binding_index);
    if (const auto stored = ddr_inputs_.find(input.value); stored != ddr_inputs_.end()) {
      if (destinationBinding.paged_weight || destinationBinding.role == "prefetch.input")
        throw std::logic_error("unsupported paged DDR input " + input.value);
      upload_binding_through_c2c(destinationBinding, {}, program.hardware, "C2C.StatePageIn",
          "value=" + input.value, stored->second.source.get(), stored->second.byte_offset,
          stored->second.first_column);
      continue;
    }
    if (destinationBinding.role == "prefetch.input") continue;
    // Executable weight paging owns transport for this binding. Its catalog
    // and device index are already in DDR; there is no host tensor to upload.
    if (indexed_weights_.contains(input.value)) continue;
    if (const auto ready = prefetched_inputs_.find(input.value); ready != prefetched_inputs_.end()) {
      if (ready->second.target_abi != program.target_abi
          || !bindings_physically_alias(ready->second.binding, destinationBinding))
        throw std::logic_error("prefetched input does not match its consumer placement: " + input.value);
      prefetched_inputs_.erase(ready);
      ++stats_.prefetched_input_hits;
      continue;
    }
    if (const auto table = table_inputs_.find(input.value); table != table_inputs_.end()) {
      upload_table_input(destinationBinding, table->second, program.hardware);
      continue;
    }
    if (input.transfer == SessionTransferKind::Resident ||
        input.transfer == SessionTransferKind::WeightPage)
      continue;
    if (input.transfer == SessionTransferKind::HostUpload ||
        host_input_overrides_.contains(input.value)) {
      upload_binding_through_c2c(
          find_binding(program, BindingAccess::Input, input.binding_index),
          resolve_value(input.value), program.hardware, "C2C.HostInput",
          "value=" + input.value);
      ++stats_.host_uploads;
      continue;
    }
    const auto source = device_values_.find(input.value);
    if (source == device_values_.end())
      throw std::logic_error("device-resident model value is not available");
    if (source->second.target_abi != program.target_abi)
      throw std::logic_error("device-resident value cannot cross target ABIs");
    const BinaryBinding &destination =
        find_binding(program, BindingAccess::Input, input.binding_index);
    if (input.transfer == SessionTransferKind::DeviceAlias) {
      if (!bindings_physically_alias(source->second.binding, destination))
        throw std::logic_error(
            "session device alias no longer matches executable ABI");
      ++stats_.device_aliases;
    } else {
      runtime_.copy_binding(source->second.binding, destination);
      ++stats_.device_copies;
      stats_.device_copy_bytes +=
          static_cast<std::size_t>(destination.byte_size);
    }
    if (input.release_after_transfer)
      device_values_.erase(source);
  }
  report("inputs ready");
  prefetched_inputs_.clear();
  prefetched_input_consumer_.reset();
  // Internal constants may share physical SRAM with executable-local weight
  // pages whose lifetimes start later.  Initialize them before pre-execution
  // C2C page loads so the page data is the final writer for its residency
  // interval.  The final runtime load below installs ICU programs without
  // writing the constants a second time.
  if (weight_pager_)
    runtime_.initialize_internal_data(program);
  // Only the global router prefix is static. Replaying the container as
  // ordinary native blocks would execute its decode fallback for every T.
  const bool grouped = std::ranges::any_of(program.native_blocks, [](const auto &block) {
    const auto &d = block.routing_descriptors;
    return d.size() == 1 && d.front().opcode == RoutingOpcode::Select;
  });
  const auto source = moe_operands_.find(index);
  if (grouped || source != moe_operands_.end()) {
    if (collect_stats_)
      throw std::invalid_argument("online statistics do not yet support dynamic MoE launches");
    if (!c2c_system_ || source == moe_operands_.end())
      throw std::invalid_argument("grouped MoE requires C2C and set_moe_operands");
    if (!invocation_plan.states.empty() || invocation.weight_page != 0xffffffffu ||
        finalQueueEncoding || std::getenv("FTLPU_SESSION_STOP_CYCLE") ||
        std::getenv("FTLPU_SESSION_EXECUTE_LINKED_IMAGE"))
      throw std::invalid_argument("MoE requires a complete stateless native invocation");
    const auto activation = std::ranges::find_if(invocation.inputs, [](const auto &v) {
      return v.binding_index == 0;
    });
    if (activation == invocation.inputs.end() || std::ranges::any_of(invocation.inputs,
        [&](const auto &v) { return v.binding_index > 1 || v.value != activation->value; }))
      throw std::invalid_argument("MoE requires a single shared hidden activation");
    last_linked_program_ = std::move(program);
    const auto &tile = *last_linked_program_;
    if (const char *path = std::getenv("FTLPU_SESSION_DIAGNOSTIC_PROGRAM"))
      write_last_linked_program(path);
    if (std::getenv("FTLPU_SESSION_LINK_ONLY")) return;
    const auto hidden = runtime_.download_binding(find_binding(tile, BindingAccess::Input, 0));
    const auto &output = find_binding(tile, BindingAccess::Output, 0);
    // Transient expert pages live beyond the session's allocated DDR.
    if (executable_ddr4_address_ > UINT64_MAX - 4095)
      throw std::overflow_error("DDR expert scratch base alignment overflow");
    const auto scratch = (executable_ddr4_address_ + 4095) & ~std::uint64_t(4095);
    const auto result = execute_moe_tile(runtime_, *c2c_system_, tile, source->second,
        hidden, moe_observer_.get(), execution_trace_cycle_cursor_, execution_trace_has_segment_, scratch);
    // execute_moe_tile leaves the last page as the active trace segment.
    // Convert absolute chip times relative to that page exactly once.
    const auto invocationEnd = runtime_.execution_trace_local_cycle(c2c_system_->chip().cycle());
    if (execution_trace_enabled_)
      runtime_.record_execution_trace_interval(
          invocationEnd - static_cast<std::int64_t>(result.physical_cycles), invocationEnd,
          "Session.Invocation", "index=" + std::to_string(index) + " name=" + invocation.name);
    runtime_.upload_binding(output, result.output);
    stats_.moe_groups += result.group_tokens.size();
    stats_.moe_operand_bytes += result.expert_bytes;
    stats_.moe_c2c_bytes += result.bytes;
    stats_.moe_weight_hits += result.hits;
    stats_.main_logical_cycles += result.logical_cycles;
    stats_.main_physical_cycles += result.physical_cycles;
    execution_trace_cycle_cursor_ += result.physical_cycles;
    execution_trace_has_segment_ = true;
    completed_invocation_ = true;
    const auto before = stats_.c2c_egress_cycles;
    resolve_outputs(index, tile);
    const auto egress = stats_.c2c_egress_cycles - before;
    if (execution_trace_enabled_ && egress)
      runtime_.record_execution_trace_interval(invocationEnd, invocationEnd + egress,
          "C2C.Output", "invocation=" + std::to_string(index));
    execution_trace_cycle_cursor_ += egress;
    return;
  }
  if (program.native_blocks.empty()) {
    execute_launch(index, std::move(program), LaunchKind::Standalone,
                   drain_cycles, await_quiescence, finalQueueEncoding);
    return;
  }

  // Native blocks share the parent bindings. Only the final launch exports
  // outputs. Earlier launches must drain before replacing weight SRAM.
  if (!weight_pager_ || finalQueueEncoding || std::getenv("FTLPU_SESSION_STOP_CYCLE") ||
      std::getenv("FTLPU_SESSION_EXECUTE_LINKED_IMAGE"))
    throw std::invalid_argument("native blocks require C2C and complete native launches");
  validate_native_blocks(program);
  last_linked_program_ = std::move(program);
  auto& blocks = last_linked_program_->native_blocks;
  if (const char *path = std::getenv("FTLPU_SESSION_DIAGNOSTIC_PROGRAM"))
    write_last_linked_program(path);
  if (std::getenv("FTLPU_SESSION_LINK_ONLY")) return;
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    auto block = blocks[i];
    block.bindings = last_linked_program_->bindings;
    const bool last = i + 1 == blocks.size();
    execute_launch(index, std::move(block),
                   last ? LaunchKind::FinalBlock : LaunchKind::IntermediateBlock,
                   last ? drain_cycles : 0, !last || await_quiescence, false,
                   &blocks[i], last ? nullptr : &blocks[i+1]);
  }
}

void ModelSession::resolve_outputs(std::size_t index, const BinaryProgram &program) {
  const auto outputBegin = stats_.c2c_egress_cycles;
  if (collect_stats_ && c2c_system_) c2c_system_->chip().mark_output_ready();
  if(!checked_inputs_.empty()) {
    if(!completed_invocation_ || !runtime_.can_load_program())
      throw std::logic_error("cannot publish resident inputs before chip drain");
    resident_columns_.merge(checked_inputs_);
    if(!checked_inputs_.empty())throw std::logic_error("duplicate resident input");
  }
  const auto &invocation = package_.invocations.at(index);
  const auto &invocation_plan = memory_plan_.invocations.at(index);
  const bool validate_fp16 =
      std::getenv("FTLPU_SESSION_VALIDATE_FP16") != nullptr;
  for (const SessionOutputPlan &output : invocation_plan.outputs) {
    const BinaryBinding &binding =
        find_binding(program, BindingAccess::Output, output.binding_index);
    std::optional<std::vector<std::uint8_t>> hostData;
    if (auto e=resident_exports_.find(output.value);e!=resident_exports_.end()) {
      if(!completed_invocation_ || !runtime_.can_load_program() ||
         !resident_columns_.emplace(e->second,ResidentExport{program.target_abi,
             ResidentMatrix::decode(binding,program.hardware)}).second)
        throw std::logic_error("cannot publish resident columns before chip drain");
      if(!validate_fp16 && !std::getenv("FTLPU_SESSION_DIAGNOSE_RESIDENT"))continue;
    }
    if (auto request = ddr_outputs_.find(output.value); request != ddr_outputs_.end()) {
      // Publish a fresh snapshot only after all DMA stores have completed.
      // A diagnostic host download must reuse the same transfer.
      auto snapshot = std::make_shared<StoredDdrBinding>();
      snapshot->binding = binding;
      snapshot->hardware = program.hardware;
      snapshot->system = c2c_system_;
      const auto before = stats_.c2c_egress_cycles;
      hostData = download_binding_through_c2c(binding, program.hardware, nullptr,
                                              snapshot.get());
      if (collect_stats_) {
        c2c_system_->chip().mark_output_ready();
        stats_.online.retained_cycles += stats_.c2c_egress_cycles - before;
        stats_.online.ready = stats_.online.end + stats_.c2c_egress_cycles - outputBegin;
      }
      request->second = std::move(snapshot);
    } else if (validate_fp16 || output.download_to_host) {
      hostData = download_binding_through_c2c(binding, program.hardware);
    }
    if (validate_fp16 && is_16bit_float(binding.element_type)) {
      const auto &data = *hostData;
      for (std::size_t element = 0;
           element < data.size() / sizeof(std::uint16_t); ++element) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, data.data() + element * sizeof(std::uint16_t),
                    sizeof(bits));
        if (!std::isfinite(decode_16bit_float(bits, binding.element_type)))
          throw std::logic_error("model invocation produced non-finite "
                                 "16-bit float: " +
                                 invocation.name +
                                 " element=" + std::to_string(element));
      }
    }
    if (output.retain_on_device) {
      device_values_[output.value] = DeviceValue{
          binding,
          program.target_abi,
      };
    }
    if (output.download_to_host) {
      values_[output.value] = std::move(*hostData);
      ++stats_.host_downloads;
    }
  }
}

std::uint64_t ModelSession::instruction_image_base(const BinaryProgram& program) const {
  // Session allocations include current and lookahead pages. Explicit DDR
  // bindings and embedded DMA addresses may be above that allocation cursor.
  // No further allocations occur until this image has committed and drained.
  constexpr std::uint64_t word = hw::kPhysicalVectorBytes;
  auto base = executable_ddr4_address_;
  const auto reserve = [&](std::uint64_t address, std::uint64_t count,
                           std::uint64_t stride, std::uint64_t bytes) {
    if (!count) return;
    if (bytes > UINT64_MAX - address ||
        (stride && count - 1 > (UINT64_MAX - address - bytes) / stride))
      throw std::overflow_error("DDR data reservation leaves no room for program images");
    base = std::max(base, address + (count - 1) * stride + bytes);
  };
  for (const auto& [name, input] : ddr_inputs_)
    for (const auto& [key, address] : input.source->words)
      reserve(address, 1, word, word);
  for (const auto& [name, table] : table_inputs_) {
    reserve(table.ddr_base, table.table_rows, table.row_stride_bytes, table.row_stride_bytes);
    if (table.index_ddr_base)
      reserve(*table.index_ddr_base, table.device_index_count, 4, 4);
    for (const auto& page : table.linked_pages)
      for (const auto& segment : page.segments) {
        reserve(segment.ddr4_address, segment.vector_count, segment.ddr_vector_stride, word);
        if (segment.row_index.row_limit) {
          reserve(segment.row_index.address, 1, 4, 4);
          reserve(segment.ddr4_address, segment.row_index.row_limit, 512, 512);
        }
      }
  }
  if (!indexed_weights_.empty()) {
    for (const auto& invocation : package_.invocations)
      for (const auto& input : invocation.inputs) {
        const auto found = indexed_weights_.find(input.value);
        if (found == indexed_weights_.end()) continue;
        const auto& source = found->second;
        const auto& executable = package_.executables.at(invocation.executable_index).program;
        const auto& binding = find_binding(executable, BindingAccess::Input, input.binding_index);
        reserve(source.index_address, 1, 4, 4);
        // Reserve complete catalog stripes for all possible index values.
        const auto stripes = binding.byte_size / 512 + (binding.byte_size % 512 != 0);
        const auto stride = std::uint64_t{512} * source.table_rows;
        for (const auto address : source.page_bases)
          reserve(address, stripes, stride, stride);
      }
  }
  for (const auto& queue : program.queues) {
    if (queue.kind != QueueKind::C2cDma) continue;
    for (std::size_t pc = 0; pc < queue.commands.size(); ++pc) {
      if (queue.commands[pc].instruction_kind != InstructionKind::C2cDma) continue;
      const auto dma = C2cIcuPacketCodec::decode_dma(decode_c2c_dma_icu_packet(queue, pc));
      reserve(dma.ddr4_address, dma.vector_count, dma.address_stride_bytes, word);
      pc += C2cDmaIcuPacket::kWordCount - 1;
    }
  }
  for (const auto& descriptor : program.routing_descriptors) {
    if (descriptor.opcode != RoutingOpcode::WeightTable) continue;
    for (std::size_t i = 0; i < descriptor.weight_table.segments; ++i) {
      const auto segment = expert_weight_segment(descriptor.weight_table, i);
      reserve(segment.ddr_address, segment.vector_count, word, word);
    }
  }
  if (base > UINT64_MAX - (word - 1))
    throw std::overflow_error("DDR program image base alignment overflow");
  return (base + word - 1) / word * word;
}

void ModelSession::execute_launch(std::size_t index, BinaryProgram program, LaunchKind kind,
                                  std::size_t drain_cycles, bool await_quiescence, bool finalQueueEncoding,
                                  BinaryProgram* linkedBlock, const BinaryProgram* nextBlock) {
  const bool blocked = kind != LaunchKind::Standalone;
  const auto &invocation = package_.invocations[index];
  const auto &invocation_plan = memory_plan_.invocations.at(index);
  const bool reportProgress = std::getenv("FTLPU_SESSION_PROGRESS") != nullptr;
  const auto report = [&](const char *phase) {
    if (reportProgress)
      std::clog << "FTLPU invocation " << index << ": " << phase << std::endl;
  };
  BinaryQueueLinkSource relinkRecipe;
  if (finalQueueEncoding)
    relinkRecipe = {false, program.queues, program.address_relocations, program.scale_relocations};
  prepare_executable_weight_pages(program, invocation, index);
  report("executable weight pages prepared");
  // Standalone model-page, state, host-input and executable-page transfers
  // have already advanced this cursor while recording their real ICU cycles.
  // The main executable therefore starts immediately after the last sampled
  // pre-execution transport segment.
  auto traceOrigin = execution_trace_cycle_cursor_;
  if (!program.common_barrier_protocol && (execution_trace_enabled_ || mem_execution_trace_enabled_))
    runtime_.configure_execution_trace_segment(traceOrigin,
                                               execution_trace_has_segment_);
  if (weight_pager_) {
    if (nextBlock) prepare_block_lookahead(index, program, *nextBlock);
    if (!blocked) prepare_executable_weight_lookahead(index, program);
    schedule_executable_weight_pages(program);
    if (linkedBlock && !lookahead_executable_weight_transfers_.empty()) {
      if (program.max_cycle != linkedBlock->max_cycle)
        throw std::logic_error("native prefetch exceeds scheduled block");
      // Keep the actual linked MEM, DMA and RX queues in the ICU export.
      linkedBlock->queues = program.queues;
    }
    if (program.common_barrier_protocol) {
      // All run-time barriers and future SRAM replacement instances must be
      // known and validated before even the initial weight DMA may start.
      // Bootstrap transfers have isolated queues; they must not deliver
      // execution events against the previous invocation's runtime state.
      executable_clock_active_ = false;
      execute_executable_weight_preloads(program);
      traceOrigin = execution_trace_cycle_cursor_;
    }
  }
  if (program.common_barrier_protocol && (execution_trace_enabled_ || mem_execution_trace_enabled_))
    runtime_.configure_execution_trace_segment(traceOrigin, execution_trace_has_segment_);
  // Keep the fully linked image available even when execution reports a
  // datapath error.  Besides making failures diagnosable, this reflects the
  // program that was actually handed to the runtime, including its linked
  // C2C queues and compiler-authored MEM sync words.
  if (!blocked) {
    last_linked_program_ = program;
    if (const char *diagnosticPath = std::getenv("FTLPU_SESSION_DIAGNOSTIC_PROGRAM"))
      write_last_linked_program(diagnosticPath);
  }
  report("loading runtime program");
  BinaryProgram runtimeProgram = without_compiled_mem_read_sync(program);
  // The linked WAIT_EVENT instructions are the hardware-visible page
  // synchronization.  The legacy CModel residency list freezes every queue
  // at one logical cycle and can suspend a Macro halfway through
  // its issue sequence, which a physical ICU cannot do.
  if (weight_pager_ && !program.common_barrier_protocol
      && !finalQueueEncoding
      && !executable_weight_transfers_.empty())
    runtimeProgram.weight_page_uses.clear();
  // Validation entry: encode precisely the Native link result after its
  // phase plan has been established, without changing scheduling or releases.
  if (finalQueueEncoding) {
    runtimeProgram.hardware.queue_control_version=hw::kQueueControlVersion;
    runtimeProgram.hardware.queue_control_capacity=hw::kQueueControlCapacity;
    runtimeProgram.hardware.queue_control_cache_depth=hw::kQueueControlCacheDepth;
    runtimeProgram.hardware.queue_control_read_latency=hw::kQueueControlReadLatency;
    runtimeProgram.hardware.queue_control_read_ports=hw::kQueueControlReadPorts;
    runtimeProgram.hardware.queue_control_storage_version=hw::kQueueControlStorageVersion;
    runtimeProgram.hardware.queue_control_pool_capacity=hw::kQueueControlPoolCapacity;
    runtimeProgram.hardware.queue_control_pool_read_ii=hw::kQueueControlPoolReadIi;

    runtimeProgram.target_abi=executable_target_abi(runtimeProgram.hardware);
    for(const auto& epoch:execution_epochs_) {
      BinaryQueueControlEvent event{static_cast<std::uint32_t>(epoch.event_tag),QueueEventSource::PageCommit,{}};
      for(const auto transferIndex:epoch.transfer_indices) {
        const auto& transfer=executable_weight_transfers_.at(transferIndex);
        for(const auto instance:transfer.plan.use_indices) {
          runtimeProgram.weight_page_uses.at(instance).transport_launch_event_id=static_cast<std::uint32_t>(transfer.launch_event_tag);
          event.page_use_indices.push_back(static_cast<std::uint32_t>(instance));
        }
      }
      runtimeProgram.queue_sync_plan.events.push_back(std::move(event));
    }
    const auto encodingOverride=std::getenv("FTLPU_QUEUE_CONTROL_FINAL_ENCODING");
    const bool nativeControl=encodingOverride && std::string_view(encodingOverride)=="native";
    link_queue_controls(runtimeProgram,!nativeControl,[&](QueueSyncPlan& syncPlan) {
    for(auto& partition:syncPlan.partitions)
      for(auto& control:partition.entries) {
        if(control.opcode!=IcuControlOpcode::WaitEvent) continue;
        const auto epoch=std::ranges::find_if(execution_epochs_,[&](const auto& e){return e.event_tag==control.operand;});
        if(epoch==execution_epochs_.end()) continue;
        const auto location=queue_sync_location(partition.kind,partition.index,runtimeProgram.hardware.mxms_per_hemisphere);
        const auto release=std::ranges::find_if(epoch->releases,[&](const auto& r){return r.location==location;});
        if(release==epoch->releases.end() && !epoch->releases.empty()) throw std::logic_error("QCTL page wait has no Native release phase");
        if(release!=epoch->releases.end() && release->phase_offset>UINT32_MAX) throw std::overflow_error("QCTL release phase exceeds uint32");
        control.release_group=control.operand;
        control.activation_producer=release!=epoch->releases.end() && release->activation_producer;
        control.phase_offset=release==epoch->releases.end() ? 0 : static_cast<std::uint32_t>(release->phase_offset);
      }
    });
    runtimeProgram.queue_link_source=relinkRecipe;
    validate_queue_sync_plan(runtimeProgram);
  }
  if (!blocked) {
    if (const char *diagnosticPath = std::getenv("FTLPU_SESSION_DIAGNOSTIC_PROGRAM"))
      write_binary_program(runtimeProgram, std::string(diagnosticPath) + ".loaded.ftlpu");
  }
  if(const auto finalImage=std::getenv("FTLPU_SESSION_EXECUTE_LINKED_IMAGE")) {
    auto loadedImage=read_binary_program(std::filesystem::path(finalImage));
    std::ostringstream expected(std::ios::binary),actual(std::ios::binary);
    write_binary_program(runtimeProgram,expected);write_binary_program(loadedImage,actual);
    if(expected.str()!=actual.str())
      throw std::logic_error("saved final image differs from the checked current Native paging plan");
    runtimeProgram=std::move(loadedImage);
  }
  // Link-only and partial-cycle diagnostics retain their direct load lifecycle.
  const bool timedLaunch = AxiProfile::distributed && c2c_system_ &&
      !std::getenv("FTLPU_SESSION_LINK_ONLY") && !std::getenv("FTLPU_SESSION_STOP_CYCLE");
  if (timedLaunch) {
    // execute_invocation has resolved these inputs and initialized constants
    // before the preloads. Page-backed inputs retain their linked ICU fences.
    std::vector<std::size_t> residentInputs;
    residentInputs.reserve(invocation_plan.inputs.size());
    for (const auto& input : invocation_plan.inputs)
      residentInputs.push_back(input.binding_index);
    runtime_.load_timed_resident(runtimeProgram, instruction_image_base(runtimeProgram),
                                 residentInputs);
    runtime_.allow_load_jump_ = !runtime_.common_barrier_protocol() &&
        !inflight_weight_page_ && !weight_pager_->active();
    runtime_.allow_execution_jump_ = runtime_.allow_load_jump_ &&
        executable_weight_transfers_.empty() && lookahead_executable_weight_transfers_.empty() &&
        !lookahead_model_weight_transfer_ && execution_epochs_.empty();
  } else {
    runtime_.load(runtimeProgram, weight_pager_ == nullptr);
  }
  const auto invocationPhysicalBegin=runtime_.physical_cycles();
  if(runtimeProgram.queue_control_protocol) last_linked_program_=runtimeProgram;
  if(runtime_.queue_control_protocol()) {
    for(auto& transfer:executable_weight_transfers_) {
      if(!transfer.launch_event_tag) continue;
      transfer.fence.commit_generation=runtime_.execution_generation();
      transfer.fence.commit_launch=static_cast<std::uint32_t>(transfer.launch_event_tag);
      for(const auto& segment:transfer.page.segments) {
        const auto queue=InstructionControlUnit::mem_queue(segment.hemisphere,segment.slice,segment.bank);
        transfer.fence.commit_vectors[queue]+=segment.vector_count;
      }
    }
  }
  if (program.common_barrier_protocol && weight_pager_)
    executable_clock_active_ = true;
  report("runtime program loaded");
  // Diagnostic link check: materialize the complete hardware image without
  // executing arithmetic or pretending that output values were produced.
  if (std::getenv("FTLPU_SESSION_LINK_ONLY") != nullptr) {
    report("linked only; computation was not executed");
    return;
  }
  std::size_t executionCycles = program.max_cycle + drain_cycles;
  if (const char *stop = std::getenv("FTLPU_SESSION_STOP_CYCLE"))
    executionCycles =
        std::min(executionCycles, static_cast<std::size_t>(std::stoull(stop)));
  report("executing runtime program");
  IndexedReadTrace indexedTrace(execution_trace_enabled_ && !indexed_weights_.empty() ? c2c_system_ : nullptr);
  const char *traceStartText = std::getenv("FTLPU_SESSION_TRACE_START");
  const char *traceCyclesText = std::getenv("FTLPU_SESSION_TRACE_CYCLES");
  if (traceStartText != nullptr && traceCyclesText != nullptr) {
    const auto traceStart =
        static_cast<std::size_t>(std::stoull(traceStartText));
    const auto traceCycles =
        static_cast<std::size_t>(std::stoull(traceCyclesText));
    if (traceStart + traceCycles > executionCycles)
      throw std::logic_error(
          "session trace window exceeds invocation execution");
    runtime_.run_cycles(traceStart);
    runtime_.run_cycles(traceCycles, &std::cerr);
    runtime_.run_cycles(executionCycles - traceStart - traceCycles);
  } else {
    if (!reportProgress) {
      runtime_.run_cycles(executionCycles);
    } else {
      for (std::size_t cycle = 0; cycle < executionCycles;) {
        const auto count = std::min<std::size_t>(100'000, executionCycles - cycle);
        runtime_.run_cycles(count);
        cycle += count;
        std::clog << "FTLPU invocation " << index << ": execution cycle="
                  << cycle << "/" << executionCycles << std::endl;
        if (c2c_system_ != nullptr) {
          for (const auto &epoch : execution_epochs_) {
            if (epoch.released) continue;
            std::clog << "FTLPU pending epoch: tag=" << epoch.event_tag
                      << " ready=" << epoch.actual_ready_cycle.has_value()
                      << " release=" << epoch.next_release << "/"
                      << epoch.releases.size() << std::endl;
            if (epoch.next_release < epoch.releases.size()) {
              const auto offset = epoch.releases[epoch.next_release].phase_offset;
              std::size_t missing = 0;
              for (auto i = epoch.next_release; i < epoch.releases.size()
                   && epoch.releases[i].phase_offset == offset; ++i) {
                const auto location = epoch.releases[i].location;
                if (c2c_system_->chip().icu().blocked_on_tagged_event(
                        location, epoch.event_tag)) continue;
                if (missing++ < 8)
                  std::clog << "FTLPU epoch participant not waiting: kind="
                            << static_cast<int>(location.kind)
                            << " unit=" << location.unit
                            << " index=" << location.index
                            << " bank=" << location.bank
                            << " offset=" << offset << std::endl;
              }
              std::clog << "FTLPU epoch missing participants=" << missing
                        << std::endl;
            }
            break;
          }
        }
      }
    }
  }
  if (c2c_system_ != nullptr && !executable_weight_transfers_.empty()
      && std::getenv("FTLPU_SESSION_STOP_CYCLE") == nullptr) {
    constexpr std::size_t kCompletionWatchdogCycles = 10'000'000;
    std::size_t delayedCycles = 0;
    while (!linked_program_done(*c2c_system_, runtimeProgram)) {
      if (reportProgress && delayedCycles % 100'000 == 0) {
        std::clog << "FTLPU invocation " << index
                  << ": completion wait cycles=" << delayedCycles << std::endl;
        const auto reportQueue = [&](const auto &iq, const char *kind,
                                     std::size_t queue) {
          if (!iq.done())
            std::clog << "FTLPU unfinished queue: " << kind << " index="
                      << queue << " fetch_pc=" << iq.fetch_pc() << std::endl;
        };
        auto &icu = c2c_system_->chip().icu();
        for (std::size_t queue = 0; queue < InstructionControlUnit::kMemQueues;
             ++queue)
          reportQueue(icu.mem_iq(queue), "mem", queue);
        for (std::size_t queue = 0; queue < 2; ++queue) {
          const auto hemisphere = static_cast<Hemisphere>(queue);
          reportQueue(icu.c2c_dma_iq(hemisphere), "c2c_dma", queue);
          reportQueue(icu.c2c_rx_iq(hemisphere), "c2c_rx", queue);
        }
      }
      if (delayedCycles++ == kCompletionWatchdogCycles)
        throw std::runtime_error(
            "linked ICU queues did not complete after page-ready waits");
      runtime_.run_cycles(1);
    }
    if (delayedCycles != 0) {
      if (!program.common_barrier_protocol)
        stats_.weight_page_runtime_wait_cycles += delayedCycles;
      if (!await_quiescence)
        runtime_.run_cycles(drain_cycles);
      executionCycles += delayedCycles + drain_cycles;
    }
  }
  if (await_quiescence && std::getenv("FTLPU_SESSION_STOP_CYCLE") == nullptr) {
    constexpr std::size_t kDrainWatchdogCycles = 10'000'000;
    for (std::size_t elapsed = 0; !runtime_.can_load_program(); ++elapsed) {
      if (elapsed == kDrainWatchdogCycles)
        throw std::runtime_error("invocation did not reach hardware completion and transport drain");
      runtime_.run_cycles(1);
      ++executionCycles;
    }
  }
  report("runtime program completed");
  for (const auto& input : invocation.inputs) {
    const auto& binding = find_binding(program, BindingAccess::Input, input.binding_index);
    if (binding.role != "prefetch.input") continue;
    const auto transfer = std::ranges::find_if(executable_weight_transfers_, [&](const auto& item) {
      return std::ranges::any_of(item.uses, [&](const auto& use) { return use.binding_index == input.binding_index; });
    });
    if (transfer == executable_weight_transfers_.end()
        || (!transfer->ready_before_execution && !transfer->actual_ready_cycle.has_value()))
      throw std::logic_error("prefetched input did not complete its synchronized transfer");
    prefetched_inputs_[input.value] = DeviceValue{binding, program.target_abi};
    prefetched_input_consumer_ = index + 1;
  }
  if (c2c_system_ != nullptr
      && std::getenv("FTLPU_VERIFY_EXECUTABLE_WEIGHTS_AFTER_EXECUTION")
          != nullptr)
    for (const ExecutableWeightTransfer &transfer :
         executable_weight_transfers_)
      if (transfer.launch_event_tag != 0
          && transfer.actual_ready_cycle.has_value())
        verify_c2c_weight_page_residency(*c2c_system_, transfer.page);
  // The boundary wait ticks the shared system directly. Count it only in the
  // lookahead interval; include any subsequent loader drain in the main window.
  std::size_t lookaheadBoundaryCycles = 0;
  const auto finishLaunch = [&] {
    lookaheadBoundaryCycles = settle_executable_weight_lookahead();
    if (!std::getenv("FTLPU_SESSION_STOP_CYCLE") && !runtime_.run_until_complete(10'000'000))
      throw std::runtime_error("kernel did not safely drain after invocation and lookahead transport");
  };
  if (timedLaunch) finishLaunch();
  const std::size_t invocationPhysicalCycles =
      (timedLaunch ? c2c_system_->cycle() - lookaheadBoundaryCycles : runtime_.physical_cycles())
      - invocationPhysicalBegin;
  std::size_t instructionLoadCycles = 0, instructionStartupCycles = 0;
  if (timedLaunch) {
    const auto& load = runtime_.program_load_statistics();
    if (!load.request_accepted || !load.all_images_committed || !load.frontend_ready ||
        !load.program_start || *load.request_accepted != invocationPhysicalBegin ||
        *load.all_images_committed < *load.request_accepted ||
        *load.frontend_ready < *load.all_images_committed || *load.program_start < *load.frontend_ready)
      throw std::logic_error("inconsistent timed instruction loader timestamps");
    instructionLoadCycles = *load.all_images_committed - *load.request_accepted;
    instructionStartupCycles = *load.program_start - *load.request_accepted;
    ++stats_.instruction_load_count;
    stats_.instruction_dma_bytes += load.dma_bytes;
    stats_.instruction_load_cycles += instructionLoadCycles;
    stats_.instruction_startup_cycles += instructionStartupCycles;
    if (execution_trace_enabled_) {
      if (instructionLoadCycles)
        runtime_.record_execution_trace_interval(0, instructionLoadCycles, "ICU.ProgramLoad",
            "bytes=" + std::to_string(load.dma_bytes));
#if FTLPU_DETAILED_DMA
      // All timestamps are offsets from the same request, not additive stalls.
      for (const auto& im : load.images) {
        if (!im.first_ddr_request || !im.image_committed) continue;
        const auto offset = [&](const auto& stamp) {
          return stamp ? std::to_string(*stamp - *load.request_accepted) : "-";
        };
        std::ostringstream detail;
        detail << "chain=" << im.chain << " storage=" << unsigned(im.image.storage)
               << " kind=" << unsigned(im.image.kind) << " queue=" << im.image.queue_index
               << " bytes=" << im.dma_bytes << " words=" << im.written_words
               << " request=" << offset(im.first_ddr_request)
               << " first_data=" << offset(im.first_data_return)
               << " source_done=" << offset(im.source_done)
               << " first_write=" << offset(im.first_write_accepted)
               << " last_write=" << offset(im.last_write_accepted)
               << " commit=" << offset(im.image_committed);
        runtime_.record_execution_trace_interval(*im.first_ddr_request - *load.request_accepted,
            *im.image_committed - *load.request_accepted, "ICU.ImageLoad", detail.str());
      }
#endif
      if (instructionStartupCycles > instructionLoadCycles)
        runtime_.record_execution_trace_interval(instructionLoadCycles, instructionStartupCycles,
            "ICU.ProgramStart", "prime_cycles=" + std::to_string(runtime_.instruction_prefill_cycles()));
    }
  }
  if (std::getenv("FTLPU_SESSION_BENCHMARK") != nullptr) {
    std::cout << "Session benchmark: invocation=" << index
              << ", logical_cycles=" << runtime_.logical_cycles()
              << ", physical_cycles=" << invocationPhysicalCycles
              << ", instruction_load_cycles=" << instructionLoadCycles
              << ", instruction_startup_cycles=" << instructionStartupCycles
              << ", instruction_prefill_cycles=" << runtime_.instruction_prefill_cycles()
              << ", imem_reload_cycles=" << runtime_.imem_reload_cycles()
              << ", imem_reload_count=" << runtime_.imem_reload_count()
              << ", ingress_cycles=" << stats_.c2c_ingress_cycles
              << ", initial_wait_cycles=" << stats_.weight_page_initial_wait_cycles
              << '\n';
    if (c2c_system_ != nullptr) {
      const auto f = c2c_system_->chip().icu().frontend_statistics();
      std::cout << "Session frontend: macro_queues=" << f.macro_queues
                << ", peak_macro_contexts=" << f.peak_macro_contexts_per_queue
                << ", descriptors=" << f.macro_descriptor_count
                << ", decoder_starvation_queue_cycles=" << f.macro_decoder_starvation_cycles
                << ", decoder_ddb_stall_queue_cycles=" << f.macro_decoder_ddb_stall_cycles
                << ", admission_stall_queue_cycles=" << f.macro_admission_stall_cycles
                << '\n';
    }
  }
  stats_.main_logical_cycles += runtime_.logical_cycles();
  stats_.main_physical_cycles += invocationPhysicalCycles;
  stats_.instruction_prime_cycles += runtime_.instruction_prefill_cycles();
  stats_.imem_reload_cycles += runtime_.imem_reload_cycles();
  stats_.imem_reload_count += runtime_.imem_reload_count();
  const auto& poolStats=runtime_.queue_control_pool_statistics();
  stats_.qctl_prime_reads+=poolStats.prime_reads;stats_.qctl_run_reads+=poolStats.run_reads;
  stats_.qctl_max_arbitration_wait=std::max(stats_.qctl_max_arbitration_wait,poolStats.max_arbitration_wait);
  stats_.qctl_peak_pending=std::max(stats_.qctl_peak_pending,poolStats.peak_pending);
  stats_.qctl_peak_cached=std::max(stats_.qctl_peak_cached,poolStats.peak_cached);
  for(auto progress:runtime_.queue_execution_progress()) {
    progress.invocation_index=index;
    stats_.queue_progress.push_back(progress);
  }
  const auto& overlap = runtime_.paging_overlap_statistics();
  stats_.compute_dma_overlap_cycles += overlap.compute_dma;
  stats_.compute_rx_overlap_cycles += overlap.compute_rx;
  stats_.compute_commit_overlap_cycles += overlap.compute_commit;
  stats_.transport_commit_segments += overlap.commit_segments;
  if (program.common_barrier_protocol) {
    const auto accounted = runtime_.logical_cycles() + runtime_.imem_reload_cycles() +
                           instructionStartupCycles;
    if (accounted > invocationPhysicalCycles)
      throw std::logic_error("invocation intervals exceed the physical execution window");
    stats_.weight_page_runtime_wait_cycles += invocationPhysicalCycles - accounted;
  }
  if (!timedLaunch) finishLaunch();
  if (c2c_system_ != nullptr)
    for (std::size_t queue = 0;
         queue < InstructionControlUnit::kMemQueues; ++queue)
      stats_.weight_page_synchronized_writes +=
          c2c_system_->chip().icu().mem_iq(queue).synchronized_issued_count()
          + std::as_const(c2c_system_->chip().icu()).mem_transport_iq(queue).synchronized_issued_count();
  if (execution_trace_enabled_)
    runtime_.record_execution_trace_interval(
        0, static_cast<std::int64_t>(invocationPhysicalCycles),
        "Session.Invocation",
        "index=" + std::to_string(index) + " name=" + invocation.name);
  executable_clock_active_ = false;
  completed_invocation_ = true;
  if (collect_stats_)
    stats_.online.add_launch(traceOrigin, invocationPhysicalCycles,
                             runtime_.compute_counters(), program.hardware);
  if (kind == LaunchKind::IntermediateBlock) {
    execution_trace_cycle_cursor_ = traceOrigin + static_cast<std::int64_t>(invocationPhysicalCycles);
    execution_trace_has_segment_ = true;
    return;
  }
  if (std::getenv("FTLPU_SESSION_TRACE_BINDINGS") != nullptr) {
    for (const BinaryBinding &binding : program.bindings) {
      if (binding.shape.size() != 2 || !is_16bit_float(binding.element_type) ||
          binding.paged_weight || binding.role == "weight")
        continue;
      std::vector<std::uint8_t> data;
      try {
        data = download_binding_through_c2c(binding, program.hardware);
      } catch (const std::exception &error) {
        std::clog << "FTLPU binding trace: cycle=" << executionCycles
                  << " access=" << static_cast<int>(binding.access)
                  << " index=" << binding.index << " role=" << binding.role
                  << " name=" << binding.name << " bank=" << binding.bank
                  << " base=" << binding.base_row
                  << " layout=" << static_cast<int>(binding.layout)
                  << " unavailable=" << error.what() << std::endl;
        continue;
      }
      std::size_t nonFinite = 0;
      float minimum = std::numeric_limits<float>::infinity();
      float maximum = -std::numeric_limits<float>::infinity();
      for (std::size_t element = 0;
           element < data.size() / sizeof(std::uint16_t); ++element) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, data.data() + element * sizeof(std::uint16_t),
                    sizeof(bits));
        const float value = decode_16bit_float(bits, binding.element_type);
        if (!std::isfinite(value)) {
          ++nonFinite;
          continue;
        }
        minimum = std::min(minimum, value);
        maximum = std::max(maximum, value);
      }
      std::clog << "FTLPU binding trace: cycle=" << executionCycles
                << " access=" << static_cast<int>(binding.access)
                << " index=" << binding.index << " role=" << binding.role
                << " name=" << binding.name << " bank=" << binding.bank
                << " base=" << binding.base_row
                << " layout=" << static_cast<int>(binding.layout)
                << " non_finite=" << nonFinite << " min=" << minimum
                << " max=" << maximum << std::endl;
    }
  }
  const std::size_t stateEgressCyclesBefore = stats_.c2c_egress_cycles;
  const std::size_t stateEgressBytesBefore = stats_.c2c_egress_bytes;
  for (const SessionStatePlan &state : invocation_plan.states) {
    const BinaryBinding &binding =
        find_binding(program, BindingAccess::Internal, state.binding_index);
    std::vector<std::uint8_t> resident =
        download_binding_through_c2c(binding, program.hardware, &program);
    auto backing = state_backing_.find(state.state);
    if (backing == state_backing_.end() ||
        backing->second.size() < resident.size())
      throw std::logic_error(
          "persistent state backing cannot receive its SRAM window: " +
          state.state);
    std::copy(resident.begin(), resident.end(), backing->second.begin());
    ++stats_.state_page_outs;
  }
  const std::size_t statePageOutCycles =
      stats_.c2c_egress_cycles - stateEgressCyclesBefore;
  const std::size_t statePageOutBytes =
      stats_.c2c_egress_bytes - stateEgressBytesBefore;
  stats_.state_page_out_cycles += statePageOutCycles;
  stats_.state_page_out_bytes += statePageOutBytes;
  report("persistent state paged out");
  if (execution_trace_enabled_ && statePageOutCycles != 0)
    runtime_.record_execution_trace_interval(
        static_cast<std::int64_t>(invocationPhysicalCycles +
                                  lookaheadBoundaryCycles),
        static_cast<std::int64_t>(invocationPhysicalCycles +
                                  lookaheadBoundaryCycles + statePageOutCycles),
        "C2C.StatePageOut",
        "invocation=" + std::to_string(index) +
            " states=" + std::to_string(invocation_plan.states.size()) +
            " bytes=" + std::to_string(statePageOutBytes));

  const std::size_t egressBefore = stats_.c2c_egress_cycles;
  if (collect_stats_) {
    stats_.online.end += lookaheadBoundaryCycles + statePageOutCycles;
    if (statePageOutCycles) stats_.online.ready = stats_.online.end;
  }
  resolve_outputs(index, program);
  for (const auto &[name,edge]:resident_imports_)
    if(edge.last)resident_columns_.erase(edge.id);
  const std::size_t outputTransferCycles =
      stats_.c2c_egress_cycles - egressBefore;
  report("outputs resolved");
  if (execution_trace_enabled_ && outputTransferCycles != 0)
    runtime_.record_execution_trace_interval(
        static_cast<std::int64_t>(invocationPhysicalCycles +
                                  lookaheadBoundaryCycles + statePageOutCycles),
        static_cast<std::int64_t>(invocationPhysicalCycles +
                                  lookaheadBoundaryCycles + statePageOutCycles +
                                  outputTransferCycles),
        "C2C.HostOutput", "invocation=" + std::to_string(index));
  execution_trace_cycle_cursor_ =
      traceOrigin + static_cast<std::int64_t>(invocationPhysicalCycles) +
      static_cast<std::int64_t>(lookaheadBoundaryCycles) +
      static_cast<std::int64_t>(statePageOutCycles) +
      static_cast<std::int64_t>(outputTransferCycles);
  if (collect_stats_) stats_.online.end = execution_trace_cycle_cursor_;
  execution_trace_has_segment_ = true;
  report("complete");
  if (!blocked && !runtimeProgram.queue_control_protocol) last_linked_program_ = std::move(program);
}

void ModelSession::run_embedding_lookups() {
  for (const ModelEmbeddingLookup &lookup : package_.embedding_lookups) {
    const ModelValue *ids_metadata = find_value_metadata(lookup.token_ids);
    const ModelValue *output_metadata = find_value_metadata(lookup.output);
    const ModelTensor &table = find_tensor(package_, lookup.table);
    if (!ids_metadata ||
        ids_metadata->element_type != BindingElementType::I32 ||
        ids_metadata->shape.size() != 1 || !output_metadata ||
        !is_16bit_float(output_metadata->element_type) ||
        output_metadata->shape.size() != 2 ||
        table.element_type != output_metadata->element_type ||
        table.encoding != ModelTensorEncoding::Raw || table.shape.size() != 2 ||
        output_metadata->shape[0] != ids_metadata->shape[0] ||
        output_metadata->shape[1] != table.shape[1])
      throw std::logic_error(
          "embedding lookup requires i32 ids and a matching raw "
          "rank-2 16-bit float table");
    const auto &ids = resolve_value(lookup.token_ids);
    if (ids.size() !=
            element_count(ids_metadata->shape) * sizeof(std::int32_t) ||
        table.data.size() != element_count(table.shape) * sizeof(std::uint16_t))
      throw std::logic_error("embedding lookup tensor byte size mismatch");

    const std::size_t row_bytes =
        static_cast<std::size_t>(table.shape[1]) * sizeof(std::uint16_t);
    std::vector<std::uint8_t> output(
        static_cast<std::size_t>(ids_metadata->shape[0]) * row_bytes);
    for (std::size_t row = 0; row < ids_metadata->shape[0]; ++row) {
      std::int32_t token = 0;
      std::memcpy(&token, ids.data() + row * sizeof(token), sizeof(token));
      if (token < 0 || static_cast<std::uint64_t>(token) >= table.shape[0])
        throw std::out_of_range("embedding token id is out of range");
      std::memcpy(output.data() + row * row_bytes,
                  table.data.data() +
                      static_cast<std::size_t>(token) * row_bytes,
                  row_bytes);
    }
    values_[lookup.output] = std::move(output);
    ++stats_.host_operations;
  }
}

void ModelSession::run_host_lm_heads() {
  for (const ModelHostLmHead &lm_head : package_.host_lm_heads) {
    const ModelValue *hidden_metadata = find_value_metadata(lm_head.hidden);
    const ModelValue *output_metadata = find_value_metadata(lm_head.output);
    const ModelTensor &weight = find_tensor(package_, lm_head.weight);
    if (!hidden_metadata || !is_16bit_float(hidden_metadata->element_type) ||
        hidden_metadata->shape.size() != 2 || !output_metadata ||
        output_metadata->shape.size() != 2 ||
        (output_metadata->element_type != hidden_metadata->element_type &&
         output_metadata->element_type != BindingElementType::F32) ||
        weight.element_type != hidden_metadata->element_type ||
        weight.encoding != ModelTensorEncoding::Raw ||
        weight.shape.size() != 2 ||
        hidden_metadata->shape[1] != weight.shape[1] ||
        output_metadata->shape[0] !=
            (lm_head.last_token_only ? 1 : hidden_metadata->shape[0]) ||
        output_metadata->shape[1] != weight.shape[0])
      throw std::logic_error(
          "host LM head requires matching [tokens, hidden] and "
          "[vocab, hidden] 16-bit float tensors");

    const auto &hidden = resolve_value(lm_head.hidden);
    if (hidden.size() !=
            element_count(hidden_metadata->shape) * sizeof(std::uint16_t) ||
        weight.data.size() !=
            element_count(weight.shape) * sizeof(std::uint16_t))
      throw std::logic_error("host LM head tensor byte size mismatch");

    const std::size_t hidden_size = static_cast<std::size_t>(weight.shape[1]);
    const std::size_t vocabulary = static_cast<std::size_t>(weight.shape[0]);
    const std::size_t output_rows =
        static_cast<std::size_t>(output_metadata->shape[0]);
    const std::size_t first_hidden_row =
        lm_head.last_token_only
            ? static_cast<std::size_t>(hidden_metadata->shape[0] - 1)
            : 0;
    const std::size_t output_element_bytes =
        output_metadata->element_type == BindingElementType::F32
            ? sizeof(float)
            : sizeof(std::uint16_t);
    std::vector<std::uint8_t> output(output_rows * vocabulary *
                                     output_element_bytes);

    const auto read_16bit = [&](const std::uint8_t *source) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, source, sizeof(bits));
      return decode_16bit_float(bits, hidden_metadata->element_type);
    };
    for (std::size_t row = 0; row < output_rows; ++row) {
      const std::size_t hidden_row = first_hidden_row + row;
      for (std::size_t token = 0; token < vocabulary; ++token) {
        float accumulator = 0.0f;
        for (std::size_t column = 0; column < hidden_size; ++column) {
          const std::size_t hidden_index = hidden_row * hidden_size + column;
          const std::size_t weight_index = token * hidden_size + column;
          accumulator +=
              read_16bit(hidden.data() + hidden_index * sizeof(std::uint16_t)) *
              read_16bit(weight.data.data() +
                         weight_index * sizeof(std::uint16_t));
        }
        const std::size_t output_index = row * vocabulary + token;
        if (output_metadata->element_type == BindingElementType::F32) {
          std::memcpy(output.data() + output_index * sizeof(float),
                      &accumulator, sizeof(accumulator));
        } else {
          const std::uint16_t bits =
              encode_16bit_float(accumulator, output_metadata->element_type);
          std::memcpy(output.data() + output_index * sizeof(bits), &bits,
                      sizeof(bits));
        }
      }
    }
    values_[lm_head.output] = std::move(output);
    ++stats_.host_operations;
  }
}

void ModelSession::run(std::size_t drain_cycles) {
  if (!loaded_)
    throw std::logic_error("no FTLPU model package is loaded");
  device_values_.clear();
  stats_ = load_stats_;
  executable_weight_transfers_.clear();
  lookahead_executable_weight_transfers_.clear();
  lookahead_model_weight_transfer_.reset();
  lookahead_invocation_index_.reset();
  completed_invocation_ = false;
  execution_trace_has_segment_ = false;
  execution_trace_cycle_cursor_ = 0;
  // A failed step must leave every retained state at the previous
  // version, even when one of the DMA stores has already completed.
  auto previous = ddr_outputs_;
  ddr_input_segments_.clear();
  try {
    run_embedding_lookups();
    const bool report_progress = std::getenv("FTLPU_SESSION_PROGRESS") != nullptr;
    for (std::size_t index = 0; index < package_.invocations.size(); ++index) {
      if (report_progress)
        std::clog << "FTLPU session invocation " << (index + 1) << '/'
                  << package_.invocations.size() << ": "
                  << package_.invocations[index].name << std::endl;
      run_invocation(index, drain_cycles);
    }
    run_host_lm_heads();
    if (!recurrent_io_.empty()) {
      auto next = ddr_inputs_;
      for (const auto &[input, source] : recurrent_io_) {
        const auto &[output, offset] = source;
        auto snapshot = stored_output(output);
        if (snapshot == previous.at(output))
          throw std::logic_error("missing recurrent state update for " + output);
        bool bound = false;
        for (std::size_t i = 0; i < memory_plan_.invocations.size(); ++i) {
          const auto &inv = package_.invocations.at(i);
          const auto &program = package_.executables.at(inv.executable_index).program;
          for (const auto &port : memory_plan_.invocations[i].inputs) {
            if (port.value != input) continue;
            // Host uploads use the original executable port, not a
            // relocated on-chip binding from the residency planner.
            const auto &dest = find_binding(program, BindingAccess::Input, port.binding_index);
            if (port.transfer != SessionTransferKind::HostUpload || dest.paged_weight ||
                dest.role == "prefetch.input")
              throw std::invalid_argument("invalid recurrent input placement for " + input);
            resolve_ddr_input(*snapshot, dest, program.hardware, offset);
            bound = true;
          }
        }
        if (!bound) throw std::invalid_argument("no consumer for recurrent input " + input);
        next[input] = {std::move(snapshot), offset};
      }
      ddr_inputs_.swap(next);
    }
  } catch (...) {
    ddr_outputs_.swap(previous);
    throw;
  }
}

const ModelPackage &ModelSession::package() const {
  if (!loaded_)
    throw std::logic_error("no FTLPU model package is loaded");
  return package_;
}

const std::vector<std::uint8_t> &
ModelSession::value(const std::string &name) const {
  return resolve_value(name);
}

const SessionMemoryPlan &ModelSession::memory_plan() const {
  if (!loaded_)
    throw std::logic_error("no FTLPU model package is loaded");
  return memory_plan_;
}

const ModelSessionStats &ModelSession::stats() const {
  if (!loaded_)
    throw std::logic_error("no FTLPU model package is loaded");
  return stats_;
}

std::vector<WeightPrefetchPlan>
ModelSession::executable_weight_prefetch_plans() const {
  std::vector<WeightPrefetchPlan> plans;
  plans.reserve(executable_weight_transfers_.size());
  for (const ExecutableWeightTransfer &transfer : executable_weight_transfers_)
    plans.push_back(transfer.plan);
  return plans;
}

const BinaryProgram &ModelSession::last_linked_program() const {
  if (!last_linked_program_)
    throw std::logic_error(
        "no successfully linked FTLPU invocation is available");
  return *last_linked_program_;
}

void ModelSession::write_last_linked_program(
    const std::filesystem::path &path) const {
  write_binary_program(last_linked_program(), path);
}

void ModelSession::write_pre_execution_icu_programs(
    const std::filesystem::path &directory) const {
  std::filesystem::create_directories(directory);
  for (const auto &entry : std::filesystem::directory_iterator(directory)) {
    if (!entry.is_regular_file()) continue;
    const auto name = entry.path().filename().string();
    if (name.starts_with("pre_execution_") && name.ends_with(".ftlpu"))
      std::filesystem::remove(entry.path());
  }
  for (std::size_t index = 0; index < pre_execution_icu_programs_.size();
       ++index)
    write_binary_program(pre_execution_icu_programs_[index],
        directory / ("pre_execution_" + std::to_string(index)
            + ".ftlpu"));
}

} // namespace ftlpu::software::runtime
