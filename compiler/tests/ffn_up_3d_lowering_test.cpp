#include "ftlpu/compiler/Dialect/Command/IR/command_dialect.hpp"
#include "ftlpu/compiler/Dialect/Command/Transforms/macro_command_materializer.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Analysis/ffn_up_3d_lowering.hpp"
#include "ftlpu/compiler/Target/command_binary.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/software/runtime/imem_capacity.hpp"
#include "ftlpu/software/runtime/macro_bitstream.hpp"
#include "ftlpu/software/runtime/issue_inspector.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Verifier.h"

#include <algorithm>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>

using ftlpu::compiler::MemDomainOperation;
using ftlpu::compiler::DomainCoordinate;
using ftlpu::compiler::MxmBufferSelection;

namespace {

void require(bool condition, const std::string& message)
{
    if (!condition) throw std::logic_error(message);
}

ftlpu::compiler::schedule::FfnUp3DPlacement qwenPlacement()
{
    using namespace ftlpu::compiler::schedule;
    FfnUp3DPlacement placement;
    placement.mem_slices_per_hemisphere = 52;
    placement.mem_banks_per_slice = 2;
    placement.mxms_per_hemisphere = 1;
    placement.weight_stream_base = 8;
    placement.activation_stream_base = 16;
    placement.activation_bank = 1;
    placement.result_bank = 0;
    placement.accumulator_address_base = 32;
    placement.weight_outer_group_size = 2;
    placement.hemispheres.resize(2);
    for (std::size_t h = 0; h < placement.hemispheres.size(); ++h) {
        auto& hemisphere = placement.hemispheres[h];
        hemisphere.weight_regions = {
            {0, 42, 1, 36, 0},
            {42, 42, 1, 44, 0},
            {84, 42, 0, 36, 0},
            {126, 14, 0, 44, 0},
        };
        for (std::size_t slice = 0;
             slice < hemisphere.activation_slices.size(); ++slice)
            hemisphere.activation_slices[slice] =
                static_cast<std::int64_t>(slice);
        hemisphere.result_slices = {8, 9};
        hemisphere.mxm_queue = static_cast<std::int64_t>(h);
        hemisphere.result_stream_base =
            static_cast<std::int64_t>(12 + 8 * h);
    }
    return placement;
}

ftlpu::compiler::schedule::FfnUp3DTimeline qwenTimeline()
{
    using namespace ftlpu::compiler::schedule;
    FfnUp3DTimeline timeline;
    timeline.mxm_load_start_cycle = 32;
    timeline.mxm_dequant_start_cycle = 32;
    timeline.mxm_compute_start_cycle = 64;
    timeline.mxm_result_start_cycle = 1584;
    timeline.reduction_cycle_stride = 32;
    timeline.pair_cycle_stride = 1536;
    return timeline;
}

ftlpu::compiler::schedule::FfnUp3DRouteLatencies qwenRouteLatencies()
{
    using namespace ftlpu::compiler;
    schedule::FfnUp3DRouteLatencies result;
    const target::LPUTargetModel model;
    const auto latency = [&](target::StreamEndpoint source,
                             target::StreamEndpoint destination,
                             target::StreamDirection direction,
                             std::size_t slice) {
        const auto value = model.transport_latency(source, destination,
            direction, static_cast<std::int64_t>(slice));
        if (!value)
            throw std::logic_error(
                "default target is missing a Qwen Up physical route");
        return *value;
    };
    for (std::size_t slice = 0;
         slice < ftlpu::hw::kMemSliceColumns; ++slice) {
        result.mem_to_mxm_weight_cycles[slice] = latency(
            target::StreamEndpoint::Mem,
            target::StreamEndpoint::MxmWeight,
            target::StreamDirection::East, slice);
        result.mem_to_mxm_activation_cycles[slice] = latency(
            target::StreamEndpoint::Mem,
            target::StreamEndpoint::MxmActivation,
            target::StreamDirection::East, slice);
        result.mxm_result_to_mem_cycles[slice] = latency(
            target::StreamEndpoint::MxmResult,
            target::StreamEndpoint::Mem,
            target::StreamDirection::West, slice);
    }
    return result;
}

std::size_t points(const ftlpu::compiler::AffineLoopDomain& loop)
{
    return ftlpu::compiler::detail::affine_point_count(loop);
}

} // namespace

int main() try
{
    using namespace ftlpu;
    using namespace ftlpu::compiler::schedule;

    // Qwen2.5-1.5B FFN Up: [32,1536] x [1536,8960]. The
    // lowering is invoked directly from shape/placement/timeline/topology; no
    // Schedule dialect events or schedule-compression API exist in this path.
    const FfnUp3DShape shape {32, 1536, 8960};
    auto placement = qwenPlacement();
    const auto timeline = qwenTimeline();
    const auto routeLatencies = qwenRouteLatencies();
    std::string error;
    auto lowered = lowerFfnUpToMacroDomains(
        shape, placement, timeline, routeLatencies, 0x3c00, &error);
    require(mlir::succeeded(lowered),
        "direct Qwen Up 3-D lowering failed: " + error);

    const auto& program = *lowered;
    const auto memReads = std::count_if(program.mem_commands.begin(),
        program.mem_commands.end(), [](const auto& command) {
            return command.instruction.opcode == MemDomainOperation::Read;
        });
    const auto memWrites = std::count_if(program.mem_commands.begin(),
        program.mem_commands.end(), [](const auto& command) {
            return command.instruction.opcode == MemDomainOperation::Write;
        });
    require(program.mem_commands.size() == 100
            && memReads == 96 && memWrites == 4,
        "Qwen Up must lower to 64 weight reads, 32 activation reads, and 4 writes");
    require(program.mxm_load_commands.size() == 2
            && program.mxm_dequant_commands.size() == 2
            && program.mxm_compute_commands.size() == 2
            && program.hardware_command_count() == 106,
        "Qwen Up must lower to 106 FU-specific coarse commands");
    const auto& firstWeight = program.mem_commands[0];
    const auto& firstActivation = program.mem_commands[64];
    const auto& firstResult = program.mem_commands[96];
    std::unordered_set<std::size_t> memQueues;
    for (const auto& command : program.mem_commands)
        require(memQueues.insert(command.queue).second,
            "Qwen Up emitted more than one coarse command to a MEM queue");
    const auto requireZeroHardwareOrigins = [](const auto& commands,
                                                const char* family) {
        for (const auto& command : commands)
            require(command.instruction.loop.start_cycle == 0,
                std::string(family)
                    + " hardware instruction retained an absolute cycle");
    };
    requireZeroHardwareOrigins(program.mem_commands, "MEM");
    requireZeroHardwareOrigins(program.mxm_load_commands, "MXM load");
    requireZeroHardwareOrigins(program.mxm_dequant_commands, "MXM dequant");
    requireZeroHardwareOrigins(program.mxm_compute_commands, "MXM compute");

    std::size_t commandIndex = 0;
    for (const auto& hemisphere : placement.hemispheres) {
        for (const auto& region : hemisphere.weight_regions) {
            const auto loadAnchor = static_cast<std::size_t>(
                timeline.mxm_load_start_cycle
                + region.first_pair * timeline.pair_cycle_stride);
            for (std::size_t lane = 0;
                 lane < hw::kLanesPerTile; ++lane) {
                const auto slice = static_cast<std::size_t>(
                    region.first_slice + static_cast<std::int64_t>(lane));
                const auto& command = program.mem_commands[commandIndex++];
                require(command.cycle
                            + static_cast<std::size_t>(
                                routeLatencies.mem_to_mxm_weight_cycles[slice])
                        == loadAnchor,
                    "weight MEM issue did not align at its Load Macro consumer");
            }
        }
    }
    for (const auto& hemisphere : placement.hemispheres) {
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
            for (std::size_t byte = 0; byte < sizeof(std::uint16_t); ++byte) {
                const auto slice = static_cast<std::size_t>(
                    hemisphere.activation_slices[2 * lane + byte]);
                const auto& command = program.mem_commands[commandIndex++];
                require(command.cycle
                            + static_cast<std::size_t>(routeLatencies
                                    .mem_to_mxm_activation_cycles[slice])
                        == static_cast<std::size_t>(
                            timeline.mxm_compute_start_cycle)
                            + lane,
                    "activation MEM issue did not align at its Compute Macro row");
            }
        }
    }
    for (const auto& hemisphere : placement.hemispheres) {
        for (std::size_t byte = 0; byte < sizeof(std::uint16_t); ++byte) {
            const auto slice = static_cast<std::size_t>(
                hemisphere.result_slices[byte]);
            const auto& command = program.mem_commands[commandIndex++];
            require(command.cycle
                        == static_cast<std::size_t>(
                            timeline.mxm_result_start_cycle
                            + routeLatencies.mxm_result_to_mem_cycles[slice]),
                "result MEM issue did not include its MXM-to-MEM latency");
        }
    }
    require(commandIndex == program.mem_commands.size(),
        "route-alignment checks did not cover every MEM coarse command");

    require(firstWeight.queue == 73
            && firstWeight.cycle == 26
            && firstWeight.instruction.stream == StreamId::East(8).packed()
            && firstWeight.instruction.loop.start_cycle == 0
            && firstWeight.instruction.loop.counts
                == std::array<std::size_t, 3> {4, 48, 42}
            && firstWeight.instruction.loop.cycle_strides
                == std::array<std::size_t, 3> {1, 32, 1536},
        "first Qwen weight Read has the wrong physical descriptor");
    require(ftlpu::compiler::detail::mem_domain_address(firstWeight.instruction,
                DomainCoordinate {{3, 47, 41}})
            == 8063,
        "blocked Qwen weight address does not reach its high boundary");

    const auto& finalEastWeightRegion = program.mem_commands[31];
    require(finalEastWeightRegion.queue == 102
            && finalEastWeightRegion.cycle == 32 + 126 * 1536 - 3
            && finalEastWeightRegion.instruction.loop.start_cycle == 0
            && finalEastWeightRegion.instruction.loop.counts[2] == 14
            && ftlpu::compiler::detail::mem_domain_address(
                finalEastWeightRegion.instruction,
                DomainCoordinate {{3, 47, 13}}) == 2687,
        "tail Qwen weight region was not lowered directly");
    require(program.mem_commands[32].queue == 177,
        "west-hemisphere MEM queue mapping is wrong");

    require(firstActivation.queue == 1
            && firstActivation.cycle == 49
            && firstActivation.instruction.stream
                == StreamId::East(16).packed()
            && firstActivation.instruction.loop.start_cycle == 0
            && firstActivation.instruction.loop.counts
                == std::array<std::size_t, 3> {4, 48, 140}
            && firstActivation.instruction.loop.cycle_strides
                == std::array<std::size_t, 3> {8, 32, 1536}
            && ftlpu::compiler::detail::mem_domain_address(firstActivation.instruction,
                DomainCoordinate {{3, 47, 139}}) == 191,
        "distributed activation Read has the wrong closed-form domain");

    require(firstResult.queue == 16
            && firstResult.cycle == 1597
            && firstResult.instruction.stream
                == StreamId::West(12).packed()
            && firstResult.instruction.loop.start_cycle == 0
            && firstResult.instruction.loop.counts
                == std::array<std::size_t, 3> {32, 140, 1}
            && ftlpu::compiler::detail::mem_domain_address(firstResult.instruction,
                DomainCoordinate {{31, 139, 0}}) == 4479,
        "Qwen result Write has the wrong physical descriptor");

    // Put the two bytes of one logical activation lane in different route
    // groups. Their independently addressed MEM ICUs must receive different
    // starts while both values still reach the same Compute Macro row.
    auto byteSkewPlacement = placement;
    std::swap(byteSkewPlacement.hemispheres[0].activation_slices[1],
        byteSkewPlacement.hemispheres[0].activation_slices[4]);
    auto byteSkew = lowerFfnUpToMacroDomains(shape, byteSkewPlacement, timeline,
        routeLatencies, 0x3c00, &error);
    require(mlir::succeeded(byteSkew),
        "direct lowering rejected a valid per-byte route skew: " + error);
    const auto& byte0 = byteSkew->mem_commands[64];
    const auto& byte1 = byteSkew->mem_commands[65];
    const auto byte0Slice = static_cast<std::size_t>(
        byteSkewPlacement.hemispheres[0].activation_slices[0]);
    const auto byte1Slice = static_cast<std::size_t>(
        byteSkewPlacement.hemispheres[0].activation_slices[1]);
    require(byte0.cycle != byte1.cycle
            && byte0.instruction.loop.start_cycle == 0
            && byte1.instruction.loop.start_cycle == 0
            && byte0.cycle
                    + static_cast<std::size_t>(routeLatencies
                            .mem_to_mxm_activation_cycles[byte0Slice])
                == static_cast<std::size_t>(
                    timeline.mxm_compute_start_cycle)
            && byte1.cycle
                    + static_cast<std::size_t>(routeLatencies
                            .mem_to_mxm_activation_cycles[byte1Slice])
                == static_cast<std::size_t>(
                    timeline.mxm_compute_start_cycle),
        "two activation bytes did not independently compensate route skew");

    auto invalidPlacement = placement;
    ++invalidPlacement.hemispheres[1].weight_regions[1].first_pair;
    auto invalid = lowerFfnUpToMacroDomains(
        shape, invalidPlacement, timeline, routeLatencies, 0x3c00, &error);
    require(mlir::failed(invalid)
            && error.find("contiguously") != std::string::npos,
        "direct lowering accepted a gap in physical weight placement");

    auto unpairedTimeline = timeline;
    ++unpairedTimeline.mxm_dequant_start_cycle;
    invalid = lowerFfnUpToMacroDomains(
        shape, placement, unpairedTimeline, routeLatencies, 0x3c00, &error);
    require(mlir::failed(invalid)
            && error.find("paired") != std::string::npos,
        "direct lowering accepted unpaired MXM load/dequant loops");

    const auto requireWeightStrideOverflow = [&](std::int64_t groupSize,
                                                 const char* expectedError) {
        auto overflowPlacement = placement;
        overflowPlacement.weight_outer_group_size = groupSize;
        const auto overflowed = lowerFfnUpToMacroDomains(shape, overflowPlacement,
            timeline, routeLatencies, 0x3c00, &error);
        require(mlir::failed(overflowed) && error == expectedError,
            std::string("direct lowering did not reject ") + expectedError
                + ": " + error);
    };
    requireWeightStrideOverflow(std::int64_t {1} << 62,
        "weight middle address stride overflows size_t");
    requireWeightStrideOverflow(std::int64_t {1} << 61,
        "weight middle address stride overflows int64");
    requireWeightStrideOverflow(std::int64_t {1} << 58,
        "weight outer-group address stride overflows size_t");
    requireWeightStrideOverflow(std::int64_t {1} << 56,
        "weight outer-group address stride overflows int64");

    std::cout << "Qwen FFN Up affine planning and route checks passed\n";
    return 0;
} catch (const std::exception& exception) {
    std::cerr << "ffn_up_3d_lowering_test failed: "
              << exception.what() << '\n';
    return 1;
}
