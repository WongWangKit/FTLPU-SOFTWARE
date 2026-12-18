#include "ftlpu/compiler/Dialect/Schedule/Transforms/attention_schedule_emitter.hpp"

#include "AttentionEmitterUtils.hpp"
#include "CommonBarrierSchedule.hpp"
#include "ProjectionGemmSchedule.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Analysis/attention_memory_layout.hpp"
#include "ftlpu/compiler/Support/float_format.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <vector>

namespace ftlpu::compiler::schedule {
using namespace attention_detail;
namespace {

int64_t functionArgumentIndex(mlir::Value value) {
  if (auto argument = llvm::dyn_cast<mlir::BlockArgument>(value))
    return argument.getArgNumber();
  return -1;
}

} // namespace

int64_t AttentionScheduleEmitter::emitOutputProjection(
    int64_t pvEnd) {
  const AttentionMemoryLayout layout(op_, target_, static_cast<bool>(op_.output_gate));
  const auto contextPlacement =
      op_.getMemoryPlan().getAs<mlir::DictionaryAttr>(op_.output_gate ? "gated_context" : "context");
  const int64_t contextBank =
      contextPlacement.getAs<mlir::IntegerAttr>("bank").getInt();
  const auto outputResultPlacement =
      op_.getMemoryPlan().getAs<mlir::DictionaryAttr>("result");
  const bool partitionedResult = outputResultPlacement
      .getAs<mlir::StringAttr>("hemisphere").getValue() == "both";
  const auto resultSliceAttrs =
      outputResultPlacement.getAs<mlir::ArrayAttr>("slices");
  std::array<int64_t, 4> resultSlices{};
  for (std::size_t i = 0; i < resultSlices.size(); ++i)
    resultSlices[i] =
        llvm::cast<mlir::IntegerAttr>(resultSliceAttrs[i]).getInt();
  const int64_t resultBank =
      outputResultPlacement.getAs<mlir::IntegerAttr>("bank").getInt();
  const auto elementType =
      llvm::cast<mlir::RankedTensorType>(op_.getInput().getType())
          .getElementType();
  const llvm::StringRef dataFormat = lpu_16bit_data_format(elementType);
  const int64_t tile = target_.throughput().mxm_rows;
  const int64_t tokenBlocks = (op_.getSeqLen() + tile - 1) / tile;
  const int64_t projectionRows = std::min<int64_t>(tile, op_.getSeqLen());
  const int64_t headBlocks = op_.getHeadDim() / tile;
  const int64_t reductionBlocks = op_.getQueryHeads() * op_.getHeadDim() / tile;
  const int64_t outputGroups =
      op_.getHidden() / (tile * target_.memory().hemispheres);
  int64_t projectionIssueInterval =
      op_.getSeqLen() == 1
          ? std::max(target_.throughput().mxm0_accumulator_latency,
                     target_.throughput().mxm1_accumulator_latency)
          : tile;
  const int64_t localMxm = 0;
  const int64_t weightToIw = target_.throughput().vxm_weight_to_iw_latency;
  const int64_t mxmResultToVxmLatency =
      target_.throughput().accumulator_to_vxm_latency
      - target_.mxm_first_result_latency();
  // Passive cross-hemisphere forwarding composes physical SR routes and
  // does not traverse the VXM arithmetic chain.
  const auto remoteResultToMemLatency = [&](int64_t slice) {
    const auto bridgeLatency = target_.transport_latency(
        target::StreamEndpoint::VxmBridgeResult,
        target::StreamEndpoint::Mem,
        target::StreamDirection::East, slice);
    return bridgeLatency
        ? std::optional<int64_t>(
              mxmResultToVxmLatency + *bridgeLatency)
        : std::nullopt;
  };
  const bool localDequant = target_.supports_mxm_local_dequant();
  const bool columnLoad = localDequant && target_.throughput().mxm_prefill_weight_streams == 1;
  const int64_t weightLoadCycles = columnLoad ? tile
      : target_.throughput().tile_rows;
  // One-vector IW takes tile cycles, but each of the eight striped MEM
  // slices contributes only tile/8 rows, interleaved at an eight-cycle II.
  const int64_t weightReadRows = target_.throughput().tile_rows;
  const int64_t loadToIw = localDequant ? 0 : weightToIw;
  const int64_t weightStreamBase =
      localDequant ? target_.streams().streams_per_direction -
                         target_.throughput().mxm_int8_load_streams_per_cycle
                   : target_.streams().streams_per_direction;
  const auto readLatency = [&](int64_t slice) {
    return slice / target_.streams().mem_slices_per_register_group + 2;
  };
  const auto weightReadLatency = [&](int64_t slice) {
    return target_
        .transport_latency(target::StreamEndpoint::Mem,
                           target::StreamEndpoint::MxmWeight,
                           target::StreamDirection::East, slice)
        .value_or(readLatency(slice));
  };
  const int64_t weightLoadLead =
      (columnLoad ? 0 : (target_.memory().hemispheres - 1) * 8) + weightLoadCycles + loadToIw;
  if (op_.getSeqLen() == 1) {
    // With two alternating weight buffers, the next use of a buffer cannot
    // begin loading until the previous reduction has released it.  Fold that
    // residency constraint into a uniform reduction cadence.  Besides being
    // the fastest legal cadence, keeping it affine lets MEM/MXM ICUs express
    // the whole projection as one closed-form domain instead of interleaving
    // many long-lived descriptors.
    const int64_t weightBuffers = target_.throughput().mxm_weight_buffers;
    const int64_t bufferResidency =
        weightLoadLead + target_.mxm_result_window_cycles(projectionRows);
    projectionIssueInterval =
        std::max({projectionIssueInterval, weightLoadCycles,
                  (bufferResidency + weightBuffers - 1) / weightBuffers});
  }
  const int64_t computeInterval = projectionIssueInterval;
  int64_t contextReadLatency = 0;
  for (int64_t slice : layout.contextSlices())
    contextReadLatency =
        std::max(contextReadLatency,
                 target_
                     .transport_latency(target::StreamEndpoint::Mem,
                                        target::StreamEndpoint::MxmActivation,
                                        target::StreamDirection::East, slice)
                     .value_or(0));
  // A shorter MEM fabric also shortens the passive result-return path.
  // The first returned vector can reach an activation READ injection point
  // before the last token has left it. Opposite hemispheres do not provide
  // separate SR namespaces after the bridge. Select a disjoint result pair
  // when the physical transfer windows overlap; do not pad a model's cycles.
  int64_t resultStreamBase = 0;
  for (int64_t slice : layout.contextSlices()) {
    const auto returned = remoteResultToMemLatency(slice);
    const auto activation = target_.transport_latency(
        target::StreamEndpoint::Mem, target::StreamEndpoint::MxmActivation,
        target::StreamDirection::East, slice);
    if (!returned || !activation) return -1;
    // A MEM write consumes SR one cycle after the passive link stages it.
    const int64_t firstReturn = target_.mxm_first_result_latency() + *returned - 1;
    const int64_t lastRead = (tokenBlocks - 1) * computeInterval
        + projectionRows - 1 - *activation;
    if (firstReturn <= lastRead) {
      resultStreamBase = localDequant ? 4 : std::max<int64_t>(
          4, target_.throughput().mxm_load_streams_per_cycle);
      if (resultStreamBase + 2 > target_.streams().streams_per_direction ||
          (localDequant && resultStreamBase + 2 > weightStreamBase))
        throw std::runtime_error(
            "output projection requires a result stream pair disjoint from activation and weight ingress");
      break;
    }
  }
  // Reserve the output token window inside the configured ACC SRAM.
  // Its depth is independent from MEM and must not assume 32 contexts.
  const int64_t accumulatorCapacity =
      target_.throughput().mxm_accumulator_blocks
      * target_.throughput().mxm_rows;
  const int64_t outputAccumulatorBase = accumulatorCapacity - op_.getSeqLen();
  const auto outputWeightScaleAttr =
      op_.output.getConfig().getAs<mlir::FloatAttr>("output_weight_scale");
  const float outputWeightScale =
      outputWeightScaleAttr
          ? static_cast<float>(outputWeightScaleAttr.getValueAsDouble())
          : 1.0f;
  const auto accumulatorAddress = [&](int64_t token) {
    return outputAccumulatorBase + token;
  };

  int64_t phaseStart = pvEnd;
  // PV supplies the on-chip dependency. Actual external weight completion
  // is handled by page-ready SYNC, independent of DDR bandwidth or jitter.
  const auto plannedOutputGroupEnd = [&](int64_t finalFirstCompute) {
    const int64_t resultCycle =
        finalFirstCompute + target_.mxm_first_result_latency();
    int64_t finalWriteEnd = finalFirstCompute;
    for (int64_t hemisphere = 0;
         hemisphere < target_.memory().hemispheres; ++hemisphere) {
      for (int64_t byte = 0; byte < 2; ++byte) {
        const int64_t slice = resultSlices[hemisphere * 2 + byte];
        const int64_t latency = *target_.transport_latency(
            target::StreamEndpoint::MxmResult,
            target::StreamEndpoint::Mem,
            target::StreamDirection::West, slice);
        finalWriteEnd = std::max(
            finalWriteEnd, resultCycle + latency + op_.getSeqLen());
        if (partitionedResult || hemisphere != 0) {
          const auto remoteLatency = remoteResultToMemLatency(slice);
          if (!remoteLatency) return finalFirstCompute;
          finalWriteEnd = std::max(
              finalWriteEnd,
              resultCycle + *remoteLatency + op_.getSeqLen());
        }
      }
    }
    return std::max(finalFirstCompute + tokenBlocks * computeInterval,
                    finalWriteEnd);
  };
  struct OutputGroupPlan {
    int64_t start;
    int64_t end;
    std::vector<int64_t> firstComputeCycles;
    std::vector<int64_t> dequantStartCycles;
  };
  std::vector<OutputGroupPlan> groupPlans;
  groupPlans.reserve(static_cast<std::size_t>(outputGroups));
  int64_t plannedPhaseStart = phaseStart;
  for (int64_t outputGroup = 0; outputGroup < outputGroups; ++outputGroup) {
    const int64_t page = layout.outputWeightPage(outputGroup);
    if (requestsRawMacroBarriers(op_.output.getOperation(), target_)
        && page >= 0
        && (outputGroup == 0 || page != layout.outputWeightPage(outputGroup - 1))) {
      const int64_t begin = plannedPhaseStart;
      plannedPhaseStart += commonBarrierDrainCycles(target_);
      emitCommonBarrierCandidate(rewriter_, op_.getLoc(),
          functionArgumentIndex(op_.getOutputWeight()), page, begin, plannedPhaseStart);
    }
    const auto selectedWeightSlices = layout.outputWeightSlices(outputGroup);
    int64_t maxWeightReadLatency = 0;
    for (int64_t slice : selectedWeightSlices)
      maxWeightReadLatency =
          std::max(maxWeightReadLatency, weightReadLatency(slice));
    const int64_t initialReadyLead =
        std::max(maxWeightReadLatency + weightLoadLead, contextReadLatency);
    OutputGroupPlan plan;
    plan.start = plannedPhaseStart;
    plan.firstComputeCycles.resize(static_cast<std::size_t>(reductionBlocks));
    plan.dequantStartCycles.resize(static_cast<std::size_t>(reductionBlocks));
    int64_t plannedNextCompute = plannedPhaseStart + initialReadyLead;
    std::vector<int64_t> plannedWeightBufferRelease(
        static_cast<std::size_t>(target_.throughput().mxm_weight_buffers),
        std::numeric_limits<int64_t>::min());
    for (int64_t reductionBlock = 0; reductionBlock < reductionBlocks;
         ++reductionBlock) {
      const int64_t weightBuffer =
          (outputGroup * reductionBlocks + reductionBlock) %
          target_.throughput().mxm_weight_buffers;
      int64_t firstCompute = plannedNextCompute;
      int64_t dequantStart = std::max(
          firstCompute - weightLoadLead,
          plannedWeightBufferRelease[static_cast<std::size_t>(weightBuffer)]);
      firstCompute = std::max(firstCompute, dequantStart + weightLoadLead);
      plan.firstComputeCycles[static_cast<std::size_t>(reductionBlock)] =
          firstCompute;
      plan.dequantStartCycles[static_cast<std::size_t>(reductionBlock)] =
          dequantStart;
      const int64_t lastCompute =
          firstCompute + (tokenBlocks - 1) * computeInterval;
      // Column ingress is ascending, so the next load follows the retiring
      // wave column by column; it need not wait for the final output column.
      plannedWeightBufferRelease[static_cast<std::size_t>(weightBuffer)] =
          lastCompute + (columnLoad ? projectionRows
              : target_.mxm_result_window_cycles(projectionRows));
      plannedNextCompute = firstCompute + tokenBlocks * computeInterval;
    }
    plan.end = plannedOutputGroupEnd(plan.firstComputeCycles.back());
    plannedPhaseStart = plan.end;
    groupPlans.push_back(std::move(plan));
  }

  // Prove the output-group recurrence from the operator schedule before
  // emitting any ICU instruction.  An affine recurrence can occupy the third
  // MEM counter when the per-group domain uses only row and reduction axes.
  int64_t outerGroupInterval = 1;
  bool affineOutputGroups = outputGroups > 1;
  if (affineOutputGroups) {
    outerGroupInterval = groupPlans[1].start - groupPlans[0].start;
    affineOutputGroups = outerGroupInterval > 0;
    for (int64_t group = 1; affineOutputGroups && group < outputGroups;
         ++group) {
      const auto &base = groupPlans[0].firstComputeCycles;
      const auto &current = groupPlans[static_cast<std::size_t>(group)];
      if (current.start != groupPlans[0].start +
                               group * outerGroupInterval)
        affineOutputGroups = false;
      for (int64_t reduction = 0;
           affineOutputGroups && reduction < reductionBlocks; ++reduction)
        if (current.firstComputeCycles[static_cast<std::size_t>(reduction)] !=
            base[static_cast<std::size_t>(reduction)] +
                group * outerGroupInterval)
          affineOutputGroups = false;
    }
  }
  const auto slicesIntersect = [](llvm::ArrayRef<int64_t> lhs,
                                  llvm::ArrayRef<int64_t> rhs) {
    return llvm::any_of(lhs, [&](int64_t slice) {
      return llvm::is_contained(rhs, slice);
    });
  };
  bool contextConflictsWithWeight = false;
  bool resultConflictsWithWeight = false;
  for (int64_t group = 0; group < outputGroups; ++group) {
    const auto slices = layout.outputWeightSlices(group);
    contextConflictsWithWeight |=
        contextBank == layout.outputWeightBank(group) &&
        slicesIntersect(slices, layout.contextSlices());
    resultConflictsWithWeight |=
        resultBank == layout.outputWeightBank(group) &&
        llvm::any_of(resultSlices, [&](int64_t slice) {
          return llvm::is_contained(slices, slice);
        });
  }
  const bool contextConflictsWithResult =
      contextBank == resultBank &&
      llvm::any_of(resultSlices, [&](int64_t slice) {
        return llvm::is_contained(layout.contextSlices(), slice);
      });
  const bool mergeContextOutputGroups =
      affineOutputGroups && !contextConflictsWithWeight &&
      !contextConflictsWithResult;
  bool mergeResultOutputGroups =
      affineOutputGroups && !resultConflictsWithWeight &&
      !contextConflictsWithResult && outerGroupInterval >= op_.getSeqLen();
  const int64_t resultGroupAddressStride =
      outputGroups > 1 ? layout.resultAddress(1, 0) -
                             layout.resultAddress(0, 0)
                       : 0;
  for (int64_t group = 1; mergeResultOutputGroups && group < outputGroups;
       ++group)
    if (layout.resultAddress(group, 0) !=
        layout.resultAddress(0, 0) + group * resultGroupAddressStride)
      mergeResultOutputGroups = false;

  // The O MXM has three independent loop coordinates: row/weight byte,
  // reduction, and output group.  Reindex the per-group reduction domain so
  // the hardware can keep one LOAD/DEQUANT/COMPUTE descriptor per MXM queue.
  // In particular, the terminal result belongs to the last reduction of
  // every output group, not to the last output group of the entire operator.
  int64_t mxmReductionInterval = 0;
  bool mergeMxmOutputGroups = localDequant && tokenBlocks == 1 &&
      target_.throughput().mxm_weight_buffers == 2 &&
      outputGroups > 1 && reductionBlocks > 1 &&
      reductionBlocks % 2 == 0 && affineOutputGroups &&
      layout.outputWeightPage(outputGroups - 1) <= 0;
  if (mergeMxmOutputGroups) {
    const auto &base = groupPlans[0];
    mxmReductionInterval = base.dequantStartCycles[1] -
                           base.dequantStartCycles[0];
    mergeMxmOutputGroups =
        mxmReductionInterval >= projectionIssueInterval &&
        base.firstComputeCycles[1] - base.firstComputeCycles[0] ==
            mxmReductionInterval &&
        outerGroupInterval >=
            (reductionBlocks - 1) * mxmReductionInterval +
                projectionIssueInterval;
    const auto firstWeightSlices = layout.outputWeightSlices(0);
    for (int64_t group = 0;
         mergeMxmOutputGroups && group < outputGroups; ++group) {
      const auto &plan = groupPlans[static_cast<std::size_t>(group)];
      mergeMxmOutputGroups &=
          std::ranges::equal(layout.outputWeightSlices(group),
                             firstWeightSlices);
      for (int64_t reduction = 0;
           mergeMxmOutputGroups && reduction < reductionBlocks; ++reduction) {
        const int64_t expected = reduction * mxmReductionInterval +
            group * outerGroupInterval;
        mergeMxmOutputGroups &=
            plan.dequantStartCycles[static_cast<std::size_t>(reduction)] ==
                base.dequantStartCycles[0] + expected &&
            plan.firstComputeCycles[static_cast<std::size_t>(reduction)] ==
                base.firstComputeCycles[0] + expected;
      }
    }
  }
  if (mergeMxmOutputGroups) {
    const auto &base = groupPlans[0];
    for (int64_t hemisphere = 0;
         hemisphere < target_.memory().hemispheres; ++hemisphere) {
      const int64_t loadCycle = base.dequantStartCycles[0] + (columnLoad ? 0 : hemisphere * 8);
      emitMxmDequantDomain(
          rewriter_, op_.getLoc(), loadCycle,
          hemisphere * target_.throughput().mxms_per_hemisphere + localMxm,
          outputWeightScale, weightLoadCycles, 1, reductionBlocks,
          mxmReductionInterval, outputGroups, outerGroupInterval,
          functionArgumentIndex(op_.getOutputWeight()));

      const projection_detail::ProjectionGemmSchedule gemm{
          projectionRows, reductionBlocks, outputGroups,
          mxmReductionInterval, outerGroupInterval};
      const projection_detail::ProjectionGemmSchedule::Binding gemmBinding{
          hemisphere * target_.throughput().mxms_per_hemisphere + localMxm,
          0, hemisphere * 2, resultStreamBase, accumulatorAddress(0), dataFormat};
      gemm.emitLoad(rewriter_, op_.getLoc(), loadCycle + loadToIw,
          gemmBinding, weightLoadCycles, columnLoad, "int8_dequant_bf16",
          weightStreamBase);
      gemm.emitCompute(rewriter_, op_.getLoc(), base.firstComputeCycles[0],
          gemmBinding);
    }
  }

  int64_t nextOutputWeightDomain = 0;
  for (int64_t outputGroup = 0; outputGroup < outputGroups; ++outputGroup) {
    const auto &plan = groupPlans[static_cast<std::size_t>(outputGroup)];
    phaseStart = plan.start;
    const auto selectedWeightSlices = layout.outputWeightSlices(outputGroup);
    const auto &firstComputeCycles = plan.firstComputeCycles;
    const auto &dequantStartCycles = plan.dequantStartCycles;
    const int64_t outputGroupInterval = plan.end - plan.start;

    // A long-lived MEM descriptor owns one physical (hemisphere,slice,bank)
    // ICU until its last generated request.  Do not carry a weight-read domain
    // across an output-group boundary when context reads or result writes use
    // that same ICU between two weight waves.
    const bool localContextConflictsWithWeight =
        contextBank == layout.outputWeightBank(outputGroup) &&
        slicesIntersect(selectedWeightSlices, layout.contextSlices());
    const bool localResultConflictsWithWeight =
        resultBank == layout.outputWeightBank(outputGroup) &&
        llvm::any_of(resultSlices, [&](int64_t slice) {
          return llvm::is_contained(selectedWeightSlices, slice);
        });
    const int64_t weightDomainSpan =
        dequantStartCycles.back() - dequantStartCycles.front() + weightLoadCycles;
    const bool mayMergeOutputGroups =
        !localContextConflictsWithWeight && !localResultConflictsWithWeight &&
        outputGroupInterval >= weightDomainSpan;
    const auto sameWeightSlices = [](llvm::ArrayRef<int64_t> lhs,
                                     llvm::ArrayRef<int64_t> rhs) {
      return lhs.size() == rhs.size() && std::ranges::equal(lhs, rhs);
    };
    int64_t weightOutputGroupCount = 1;
    if (mayMergeOutputGroups && outputGroup == nextOutputWeightDomain) {
      const int64_t baseAddress =
          layout.outputWeightAddress(outputGroup, 0, 0);
      const int64_t groupAddressStride =
          outputGroup + 1 < outputGroups
              ? layout.outputWeightAddress(outputGroup + 1, 0, 0) -
                    baseAddress
              : 0;
      weightOutputGroupCount = 1;
      while (outputGroup + weightOutputGroupCount < outputGroups) {
        const int64_t candidateGroup =
            outputGroup + weightOutputGroupCount;
        if (!sameWeightSlices(layout.outputWeightSlices(candidateGroup),
                              selectedWeightSlices) ||
            layout.outputWeightBank(candidateGroup) !=
                layout.outputWeightBank(outputGroup) ||
            layout.outputWeightPage(candidateGroup) !=
                layout.outputWeightPage(outputGroup) ||
            layout.outputWeightAddress(candidateGroup, 0, 0) !=
                baseAddress +
                    weightOutputGroupCount * groupAddressStride)
          break;
        ++weightOutputGroupCount;
      }
      nextOutputWeightDomain = outputGroup + weightOutputGroupCount;
    } else if (mayMergeOutputGroups) {
      // The first group in this placement run already emitted the complete
      // outer domain.
      weightOutputGroupCount = 0;
    } else {
      nextOutputWeightDomain = outputGroup + 1;
    }

    // Context activation reads are affine in three logical coordinates:
    // row, reduction within one physical-slice run, and recurring slice run.
    // Flatten the contiguous token blocks into the row coordinate so that the
    // other two MEM counters can cover head blocks/query heads directly.  The
    // domain is emitted here from the operator layout; no scalar MEM events
    // are formed and subsequently compressed.
    const auto emitContextReadDomain =
        [&](int64_t firstReduction, int64_t waveReductionStride,
            int64_t waveCount, int64_t groupReductionStride,
            int64_t groupCount, int64_t hemisphere, int64_t byte) {
          if (firstReduction < 0 || waveReductionStride <= 0 ||
              waveCount <= 0 || groupReductionStride <= 0 ||
              groupCount <= 0)
            return false;
          const auto reductionAt = [&](int64_t wave, int64_t group) {
            return firstReduction + wave * waveReductionStride +
                   group * groupReductionStride;
          };
          const int64_t lastReduction =
              reductionAt(waveCount - 1, groupCount - 1);
          if (lastReduction >= reductionBlocks)
            return false;

          const int64_t queryHead = firstReduction / headBlocks;
          const int64_t headBlock = firstReduction % headBlocks;
          const int64_t slice =
              layout.contextSlice(queryHead, headBlock, byte);
          // A long-lived read domain context cannot cross an output-weight read on
          // the same physical MEM ICU.  Keep that topology as an explicit
          // piecewise-domain boundary.
          if (std::ranges::find(selectedWeightSlices, slice) !=
              selectedWeightSlices.end())
            return false;
          const int64_t address =
              layout.contextAddress(queryHead, headBlock, 0);
          const int64_t latency = *target_.transport_latency(
              target::StreamEndpoint::Mem,
              target::StreamEndpoint::MxmActivation,
              target::StreamDirection::East, slice);
          const int64_t cycle =
              firstComputeCycles[static_cast<std::size_t>(firstReduction)] -
              latency;
          const auto addressAt = [&](int64_t reduction) {
            return layout.contextAddress(reduction / headBlocks,
                                         reduction % headBlocks, 0);
          };
          const int64_t waveInterval =
              waveCount > 1
                  ? firstComputeCycles[static_cast<std::size_t>(
                        reductionAt(1, 0))] -
                        firstComputeCycles[static_cast<std::size_t>(
                            firstReduction)]
                  : 1;
          const int64_t waveAddressStride =
              waveCount > 1 ? addressAt(reductionAt(1, 0)) - address : 0;
          const int64_t groupInterval =
              groupCount > 1
                  ? firstComputeCycles[static_cast<std::size_t>(
                        reductionAt(0, 1))] -
                        firstComputeCycles[static_cast<std::size_t>(
                            firstReduction)]
                  : 1;
          const int64_t groupAddressStride =
              groupCount > 1 ? addressAt(reductionAt(0, 1)) - address : 0;

          // Prove that the requested rectangle is affine before materializing
          // its single hardware descriptor.  This inspects the operator's
          // closed-form schedule plan, not a list of generated instructions.
          for (int64_t group = 0; group < groupCount; ++group) {
            for (int64_t wave = 0; wave < waveCount; ++wave) {
              const int64_t reduction = reductionAt(wave, group);
              const int64_t candidateHead = reduction / headBlocks;
              const int64_t candidateBlock = reduction % headBlocks;
              if (layout.contextSlice(candidateHead, candidateBlock, byte) !=
                      slice ||
                  layout.contextBank(candidateBlock) !=
                      layout.contextBank(headBlock) ||
                  firstComputeCycles[static_cast<std::size_t>(reduction)] !=
                      firstComputeCycles[static_cast<std::size_t>(
                          firstReduction)] +
                          wave * waveInterval + group * groupInterval ||
                  layout.contextAddress(candidateHead, candidateBlock, 0) !=
                      address + wave * waveAddressStride +
                          group * groupAddressStride)
                return false;
            }
          }
          const int64_t repeatSpan = op_.getSeqLen() - 1;
          const int64_t waveSpan =
              repeatSpan + (waveCount - 1) * waveInterval;
          if ((waveCount > 1 && waveInterval <= repeatSpan) ||
              (groupCount > 1 && groupInterval <= waveSpan))
            return false;

          const bool useOutputGroupCounter =
              mergeContextOutputGroups && groupCount == 1 &&
              outerGroupInterval > waveSpan;
          if (useOutputGroupCounter && outputGroup != 0)
            return true;

          emitMemDomain(
              rewriter_, op_.getLoc(), cycle,
              hemisphere * target_.memory().slices_per_hemisphere + slice,
              "read", address, hemisphere * 2 + byte, op_.getSeqLen(), 1, 1,
              "sram", -1, waveCount, waveInterval, waveAddressStride,
              useOutputGroupCounter ? outputGroups : groupCount,
              useOutputGroupCounter ? outerGroupInterval : groupInterval,
              useOutputGroupCounter ? 0 : groupAddressStride,
              layout.contextBank(headBlock));
          return true;
        };
    const auto emitContextReadPiece =
        [&](int64_t firstReduction, int64_t waveReductionStride,
            int64_t waveCount, int64_t groupReductionStride,
            int64_t groupCount, int64_t hemisphere, int64_t byte) {
          if (emitContextReadDomain(firstReduction, waveReductionStride,
                                    waveCount, groupReductionStride,
                                    groupCount, hemisphere, byte))
            return;
          // A non-affine outer recurrence is still emitted directly as a
          // finite set of closed-form slice-run domains.  Scalar reduction
          // domains remain only for a true physical/body conflict.
          for (int64_t group = 0; group < groupCount; ++group) {
            const int64_t groupBase =
                firstReduction + group * groupReductionStride;
            if (emitContextReadDomain(groupBase, waveReductionStride,
                                      waveCount, 1, 1, hemisphere, byte))
              continue;
            for (int64_t wave = 0; wave < waveCount; ++wave) {
              const int64_t reduction =
                  groupBase + wave * waveReductionStride;
              const int64_t queryHead = reduction / headBlocks;
              const int64_t headBlock = reduction % headBlocks;
              const int64_t slice =
                  layout.contextSlice(queryHead, headBlock, byte);
              const int64_t latency = *target_.transport_latency(
                  target::StreamEndpoint::Mem,
                  target::StreamEndpoint::MxmActivation,
                  target::StreamDirection::East, slice);
              emitMemDomain(
                  rewriter_, op_.getLoc(),
                  firstComputeCycles[static_cast<std::size_t>(reduction)] -
                      latency,
                  hemisphere * target_.memory().slices_per_hemisphere + slice,
                  "read", layout.contextAddress(queryHead, headBlock, 0),
                  hemisphere * 2 + byte, projectionRows, 1, 1, "sram", -1,
                  tokenBlocks, computeInterval, tile, 1, 1, 0,
                  layout.contextBank(headBlock));
            }
          }
        };

    for (int64_t hemisphere = 0;
         hemisphere < target_.memory().hemispheres; ++hemisphere) {
      for (int64_t byte = 0; byte < 2; ++byte) {
        if (!layout.contextHeadBlockPacked()) {
          for (int64_t headBlock = 0; headBlock < headBlocks; ++headBlock)
            emitContextReadPiece(headBlock, headBlocks, op_.getQueryHeads(), 1,
                                 1, hemisphere, byte);
          continue;
        }
        if (!layout.contextHemispherePaired()) {
          emitContextReadPiece(0, 1, headBlocks, headBlocks,
                               op_.getQueryHeads(), hemisphere, byte);
          continue;
        }
        const int64_t queryHeadsPerKv =
            op_.getQueryHeads() / op_.getKvHeads();
        const int64_t sourceGroups =
            queryHeadsPerKv > 0 ? op_.getQueryHeads() / queryHeadsPerKv : 0;
        const int64_t reductionsPerSourceGroup =
            queryHeadsPerKv * headBlocks;
        if (queryHeadsPerKv <= 0 ||
            queryHeadsPerKv * op_.getKvHeads() != op_.getQueryHeads()) {
          emitContextReadPiece(0, 1, reductionBlocks, 1, 1, hemisphere,
                               byte);
          continue;
        }
        for (int64_t sourceHemisphere = 0;
             sourceHemisphere < target_.memory().hemispheres &&
             sourceHemisphere < sourceGroups;
             ++sourceHemisphere) {
          const int64_t recurringGroups =
              1 + (sourceGroups - 1 - sourceHemisphere) /
                      target_.memory().hemispheres;
          emitContextReadPiece(
              sourceHemisphere * reductionsPerSourceGroup, 1,
              reductionsPerSourceGroup,
              target_.memory().hemispheres * reductionsPerSourceGroup,
              recurringGroups, hemisphere, byte);
        }
      }
    }

    int64_t nextReductionDomain = 0;
    for (int64_t reductionBlock = 0; reductionBlock < reductionBlocks;
         ++reductionBlock) {
      const int64_t weightBuffer =
          (outputGroup * reductionBlocks + reductionBlock) %
          target_.throughput().mxm_weight_buffers;
      const int64_t firstCompute =
          firstComputeCycles[static_cast<std::size_t>(reductionBlock)];
      const int64_t dequantStart =
          dequantStartCycles[static_cast<std::size_t>(reductionBlock)];
      int64_t reductionDomainCount = 0;
      int64_t reductionDomainInterval = reductionBlocks > 1
                                            ? dequantStartCycles[1] -
                                                  dequantStartCycles[0]
                                            : 1;
      if (target_.throughput().mxm_weight_buffers > 2) {
        reductionDomainCount = 1;
        nextReductionDomain = reductionBlock + 1;
      } else if (reductionBlock == nextReductionDomain) {
        reductionDomainCount = 1;
        if (reductionBlock + 1 < reductionBlocks) {
          reductionDomainInterval =
              dequantStartCycles[static_cast<std::size_t>(reductionBlock + 1)] -
              dequantStart;
          while (reductionBlock + reductionDomainCount < reductionBlocks &&
                 dequantStartCycles[static_cast<std::size_t>(
                     reductionBlock + reductionDomainCount)] ==
                     dequantStart +
                         reductionDomainCount * reductionDomainInterval)
            ++reductionDomainCount;
        }
        nextReductionDomain = reductionBlock + reductionDomainCount;
      }
      for (int64_t hemisphere = 0; hemisphere < target_.memory().hemispheres;
           ++hemisphere) {
        const char *hemi = hemisphere == 0 ? "east" : "west";
        const int64_t loadCycle = dequantStart + (columnLoad ? 0 : hemisphere * 8);
        if (reductionDomainCount != 0 && weightOutputGroupCount != 0) {
          for (int64_t stream = 0; stream < 8; ++stream) {
            const int64_t slice = selectedWeightSlices[stream];
            emitMemDomain(
                rewriter_, op_.getLoc(), loadCycle - weightReadLatency(slice) + (columnLoad ? stream : 0),
                hemisphere * target_.memory().slices_per_hemisphere + slice,
                "read",
                layout.outputWeightAddress(outputGroup, reductionBlock, 0) + (columnLoad ? weightReadRows - 1 : 0),
                weightStreamBase + (columnLoad ? 0 : stream), weightReadRows, columnLoad ? 8 : 1, columnLoad ? -1 : 1, "sram",
                functionArgumentIndex(op_.getOutputWeight()),
                reductionDomainCount, reductionDomainInterval,
                weightReadRows,
                weightOutputGroupCount, outputGroupInterval,
                reductionBlocks * weightReadRows,
                layout.outputWeightBank(outputGroup),
                layout.outputWeightPage(outputGroup));
          }
        }
        if (reductionDomainCount != 0 && localDequant &&
            !mergeMxmOutputGroups)
          emitMxmDequantDomain(
              rewriter_, op_.getLoc(), loadCycle,
              hemisphere * target_.throughput().mxms_per_hemisphere + localMxm,
              outputWeightScale, weightLoadCycles, 1, reductionDomainCount,
              reductionDomainInterval, 1, 1,
              functionArgumentIndex(op_.getOutputWeight()));
        if (!localDequant) {
          for (int64_t pulse = 0; pulse < weightLoadCycles; ++pulse) {
            const int64_t cycle = loadCycle + pulse;
            for (int64_t lane = 0; lane < target_.throughput().lanes_per_tile;
                 ++lane) {
              const int64_t multiplyColumn = hemisphere == 0
                  ? lane : target_.throughput().vxm_alus - 1 - lane;
              const int64_t castColumn = hemisphere == 0
                  ? 8 + lane
                  : target_.throughput().vxm_alus - 1 - (8 + lane);
              emitVxm(rewriter_, op_.getLoc(), op_.getOutputWeight(), cycle,
                      multiplyColumn, "multiply", "stream_i8", 32 + lane, 0.0f,
                      "immediate", 0, outputWeightScale, "fp32", -1, hemi, hemi,
                      functionArgumentIndex(op_.getOutputWeight()));
              emitVxm(rewriter_, op_.getLoc(), op_.getOutputWeight(), cycle + 1,
                      castColumn, "cast", "alu", multiplyColumn, 0.0f,
                      "immediate", 0, 0.0f,
                      dataFormat,
                      localMxm *
                              target_.throughput().mxm_load_streams_per_cycle +
                          lane * 2,
                      hemi, hemi);
            }
          }
        }
        if (!mergeMxmOutputGroups &&
            (reductionDomainCount != 0 ||
             target_.throughput().mxm_weight_buffers > 2)) {
          const int64_t loadGroupCount =
              target_.throughput().mxm_weight_buffers > 2
                  ? 1
                  : reductionDomainCount;
          MxmDomain loadDomain;
          loadDomain.wave_count = weightLoadCycles;
          loadDomain.wave_interval = 1;
          loadDomain.wave_weight_column_stride = columnLoad ? 1 : -1;
          loadDomain.group_count = loadGroupCount;
          loadDomain.group_interval = reductionDomainInterval;
          if (loadGroupCount > 1 &&
              target_.throughput().mxm_weight_buffers == 2)
            loadDomain.weight_buffer_mode = "toggle_dim2";
          emitMxmDomain(
              rewriter_, op_.getLoc(), loadCycle + loadToIw,
              hemisphere * target_.throughput().mxms_per_hemisphere + localMxm,
              "iw", weightBuffer, columnLoad ? 0 : weightLoadCycles - 1, 0, 0, 0, 1, "stream", true,
              columnLoad ? "vector" : "block", 0, dataFormat,
              localDequant ? "int8_dequant_bf16" : llvm::StringRef{},
              llvm::StringRef{}, loadDomain,
              localDequant ? weightStreamBase : -1);
        }
      }

      const bool finalReduction = reductionBlock + 1 == reductionBlocks;
      int64_t finalWriteEnd = firstCompute;
      for (int64_t hemisphere = 0; hemisphere < target_.memory().hemispheres;
           ++hemisphere) {
        if (!mergeMxmOutputGroups &&
            (reductionDomainCount != 0 ||
             target_.throughput().mxm_weight_buffers > 2)) {
          const int64_t computeGroupCount =
              target_.throughput().mxm_weight_buffers > 2
                  ? 1
                  : reductionDomainCount;
          const bool includesFinal =
              reductionBlock + computeGroupCount == reductionBlocks;
          const bool finalOnly = includesFinal && computeGroupCount == 1;
          MxmDomain computeDomain;
          computeDomain.repeat_count = projectionRows;
          computeDomain.repeat_accumulator_address_stride = 0;
          computeDomain.wave_count = tokenBlocks;
          computeDomain.wave_interval = computeInterval;
          computeDomain.wave_accumulator_address_stride = tile;
          computeDomain.group_count = computeGroupCount;
          computeDomain.group_interval = reductionDomainInterval;
          if (computeGroupCount > 1 &&
              target_.throughput().mxm_weight_buffers == 2)
            computeDomain.weight_buffer_mode = "toggle_dim2";
          if (includesFinal && computeGroupCount > 1) {
            computeDomain.terminal_dimension = 2;
            computeDomain.terminal_accumulator_destination = "stream";
            computeDomain.terminal_accumulator_clear = true;
            computeDomain.terminal_accumulator_output_format = dataFormat;
          }
          emitMxmDomain(
              rewriter_, op_.getLoc(), firstCompute,
              hemisphere * target_.throughput().mxms_per_hemisphere + localMxm,
              "compute", weightBuffer, 0, hemisphere * 2, resultStreamBase,
              accumulatorAddress(0), 1, finalOnly ? "stream" : "sram",
              finalOnly, "block", 0, dataFormat, llvm::StringRef{},
              finalOnly ? dataFormat : "fp32", computeDomain);
        }

        if (!finalReduction)
          continue;

        const int64_t resultCycle =
            firstCompute + target_.mxm_first_result_latency();
        for (int64_t byte = 0; byte < 2; ++byte) {
          const int64_t slice = resultSlices[hemisphere * 2 + byte];
          const int64_t latency = *target_.transport_latency(
              target::StreamEndpoint::MxmResult,
              target::StreamEndpoint::Mem,
              target::StreamDirection::West, slice);
          const int64_t packedStream =
              target_.streams().streams_per_direction + resultStreamBase + byte;
          const int64_t localWriteCycle = resultCycle + latency;
          const int64_t destinationHemisphere = partitionedResult ? outputGroup % 2 : 0;
          const bool remoteResult = hemisphere != destinationHemisphere;
          if ((!partitionedResult || !remoteResult) &&
              (!mergeResultOutputGroups || outputGroup == 0))
            emitMemDomain(
                rewriter_, op_.getLoc(), localWriteCycle,
                hemisphere * target_.memory().slices_per_hemisphere + slice,
                remoteResult ? "write_tap" : "write",
                layout.resultAddress(outputGroup, 0), packedStream,
                op_.getSeqLen(), 1, 1, "sram", -1, 1, 1, 0,
                mergeResultOutputGroups ? outputGroups : 1,
                mergeResultOutputGroups ? outerGroupInterval : 1,
                mergeResultOutputGroups ? resultGroupAddressStride : 0,
                resultBank);
          finalWriteEnd =
              std::max(finalWriteEnd, localWriteCycle + op_.getSeqLen());
          if (remoteResult) {
            const auto remoteLatency = remoteResultToMemLatency(slice);
            if (!remoteLatency) return -1;
            const int64_t remoteWriteCycle =
                resultCycle + *remoteLatency;
            if (!mergeResultOutputGroups || outputGroup == 0)
              emitMemDomain(
                  rewriter_, op_.getLoc(), remoteWriteCycle,
                  destinationHemisphere * target_.memory().slices_per_hemisphere + slice, "write",
                  layout.resultAddress(outputGroup, 0), resultStreamBase + byte,
                  op_.getSeqLen(), 1, 1, "sram", -1, 1, 1, 0,
                  mergeResultOutputGroups ? outputGroups : 1,
                  mergeResultOutputGroups ? outerGroupInterval : 1,
                  mergeResultOutputGroups ? resultGroupAddressStride : 0,
                  resultBank);
            finalWriteEnd =
                std::max(finalWriteEnd, remoteWriteCycle + op_.getSeqLen());
          }
        }
      }
      if (finalReduction)
        phaseStart = std::max(firstCompute + tokenBlocks * computeInterval,
                              finalWriteEnd);
    }
  }
  return phaseStart;
}

// Apply the generic sigmoid gate directly to packed PV tiles. Input and result
// storage are distinct, so each MEM bank ICU owns a non-preemptible read or
// write domain. No host transfer or model-level CModel operation is involved.
int64_t AttentionScheduleEmitter::emitOutputGate(int64_t start) {
  const AttentionMemoryLayout source(op_, target_), dest(op_, target_, true);
  const auto plan = op_.getMemoryPlan();
  const auto gate = plan.getAs<mlir::DictionaryAttr>("output_gate");
  const auto context = plan.getAs<mlir::DictionaryAttr>("context");
  const auto result = plan.getAs<mlir::DictionaryAttr>("gated_context");
  const auto get = [](mlir::DictionaryAttr p, const char* n) {
    return p.getAs<mlir::IntegerAttr>(n).getInt();
  };
  const auto gateSlices = gate.getAs<mlir::ArrayAttr>("slices");
  const int64_t rows = op_.getSeqLen(), blocks = op_.getHeadDim() / 32;
  int64_t maxReadLatency = 0;
  for (auto placement : {gate, context})
    for (auto slice : placement.getAs<mlir::ArrayAttr>("slices"))
      maxReadLatency = std::max(maxReadLatency,
          *target_.transport_latency(target::StreamEndpoint::Mem,
              target::StreamEndpoint::VxmInput, target::StreamDirection::West,
              llvm::cast<mlir::IntegerAttr>(slice).getInt()));
  // The mirrored depth-8 chains share their eight ICU configurations. The
  // two stream operands are captured at the head; the context travels as
  // Auxiliary through the sigmoid stages, then is consumed by C4/C12.
  // This chain has one multiply, one cycle less than the SwiGLU chain.
  constexpr int64_t chainResultLatency = 16;
  int64_t cursor = start + maxReadLatency + 2;
  for (int64_t head = 0; head < op_.getQueryHeads(); ++head)
    for (int64_t block = 0; block < blocks; ++block) {
      const int64_t beat = cursor;
      int64_t end = cursor;
      for (int64_t h = 0; h < 2; ++h) {
        const int64_t inputStream = h * 16;
        const int64_t outputStream = 6 + h * 8;
        for (int64_t byte = 0; byte < 2; ++byte) {
          const bool stripedGate = gateSlices.size() == 4;
          const int64_t gateBlock = head*blocks+block;
          const int64_t gs = llvm::cast<mlir::IntegerAttr>(gateSlices[
              (stripedGate ? 2*(gateBlock%2) : 0)+byte]).getInt();
          const int64_t cs = source.contextSlice(head, block, byte);
          const int64_t ds = dest.contextSlice(head, block, byte);
          const auto read = [&](int64_t slice, int64_t address, int64_t bank, int64_t stream) {
            const int64_t latency = *target_.transport_latency(target::StreamEndpoint::Mem,
                target::StreamEndpoint::VxmInput, target::StreamDirection::West, slice);
            emitMemDomain(rewriter_, op_.getLoc(), beat-latency,
                h*target_.memory().slices_per_hemisphere+slice, "read", address,
                32+stream, rows, 1, 1, "sram", -1, 1, 1, 0, 1, 1, 0, bank);
          };
          read(gs, get(gate,"base_row")+(stripedGate ? gateBlock/2 : gateBlock)*rows,
              get(gate,"bank"), inputStream+byte);
          read(cs, source.contextAddress(head,block,0), get(context,"bank"), inputStream+2+byte);
          const int64_t latency = *target_.transport_latency(target::StreamEndpoint::VxmResult,
              target::StreamEndpoint::Mem, target::StreamDirection::East, ds);
          const int64_t write = beat + chainResultLatency + latency;
          emitMemDomain(rewriter_, op_.getLoc(), write,
              (1-h)*target_.memory().slices_per_hemisphere+ds, "write",
              dest.contextAddress(head,block,0), outputStream+byte,
              rows,1,1,"sram",-1,1,1,0,1,1,0,get(result,"bank"));
          end = std::max(end, write+rows);
        }
      }
      const char* operations[] = {"negate", "exp", "add", "reciprocal",
                                  "multiply", "bypass", "bypass", "bypass"};
      for (int64_t stage = 0; stage < 8; ++stage)
        emitVxmConfigured(rewriter_, op_.getLoc(), op_.getOutputGate(),
            beat - 1, stage, operations[stage],
            stage == 0 ? "stream_bf16" : "previous", stage == 0 ? 32 : 0, 0,
            stage == 0 ? "stream_bf16" : stage == 4 ? "auxiliary" : "immediate",
            stage == 0 ? 34 : 0, stage == 2 ? 1 : 0,
            stage == 7 ? "bf16" : "fp32", stage == 7 ? 6 : -1,
            "east", "west", -1, 8, rows, 1);
      cursor = end + maxReadLatency + 2;
    }
  return cursor;
}

} // namespace ftlpu::compiler::schedule
