#pragma once

#include "SxmWavefrontEmitterUtils.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Analysis/attention_memory_layout.hpp"
#include "ftlpu/compiler/Dialect/Schedule/IR/schedule_dialect.hpp"
#include "ftlpu/compiler/Dialect/Stream/IR/stream_dialect.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"

#include "mlir/IR/PatternMatch.h"

#include <array>
#include <optional>

namespace ftlpu::compiler::schedule::attention_detail {

struct MxmDomain {
  int64_t repeat_count = 1;
  int64_t repeat_interval = 1;
  int64_t repeat_weight_column_stride = 0;
  int64_t repeat_accumulator_address_stride = 0;
  int64_t wave_count = 1;
  int64_t wave_interval = 1;
  int64_t wave_weight_column_stride = 0;
  int64_t wave_accumulator_address_stride = 0;
  int64_t group_count = 1;
  int64_t group_interval = 1;
  int64_t group_weight_column_stride = 0;
  int64_t group_accumulator_address_stride = 0;
  llvm::StringRef weight_buffer_mode = "fixed";
  int64_t terminal_dimension = -1;
  llvm::StringRef terminal_accumulator_destination;
  std::optional<bool> terminal_accumulator_clear;
  llvm::StringRef terminal_accumulator_output_format;
};

void emitMem(mlir::IRRewriter &rewriter, mlir::Location location, int64_t cycle,
             int64_t queue, llvm::StringRef opcode, int64_t address,
             int64_t packedStream, int64_t repeatCount, int64_t repeatInterval,
             int64_t addressStride, llvm::StringRef destination = "sram",
             int64_t addressBinding = -1, int64_t bank = -1,
             int64_t weightPage = -1, int64_t logicalBaseRow = -1);

void emitMemWave(mlir::IRRewriter &rewriter, mlir::Location location,
                 int64_t cycle, int64_t queue, llvm::StringRef opcode,
                 int64_t address, int64_t packedStream, int64_t repeatCount,
                 int64_t repeatInterval, int64_t addressStride,
                 llvm::StringRef destination, int64_t addressBinding,
                 int64_t waveCount, int64_t waveInterval,
                 int64_t waveAddressStride);

void emitMemWave(mlir::IRRewriter &rewriter, mlir::Location location,
                 int64_t cycle, int64_t queue, llvm::StringRef opcode,
                 int64_t address, int64_t packedStream, int64_t repeatCount,
                 int64_t repeatInterval, int64_t addressStride,
                 llvm::StringRef destination, int64_t addressBinding,
                 int64_t waveCount, int64_t waveInterval,
                 int64_t waveAddressStride, int64_t bank);

// Emit one hardware MEM loop descriptor.  The three domains map directly to
// the three counters in read domain/write domain/tap-write domain; callers do not need to
// enumerate their logical rows before Schedule IR is formed.
void emitMemDomain(mlir::IRRewriter &rewriter, mlir::Location location,
               int64_t cycle, int64_t queue, llvm::StringRef opcode,
               int64_t address, int64_t packedStream, int64_t repeatCount,
               int64_t repeatInterval, int64_t addressStride,
               llvm::StringRef destination, int64_t addressBinding,
               int64_t waveCount, int64_t waveInterval,
               int64_t waveAddressStride, int64_t groupCount,
               int64_t groupInterval, int64_t groupAddressStride,
               int64_t bank = -1, int64_t weightPage = -1,
               int64_t logicalBaseRow = -1, int64_t outerGroupSize = 1,
               int64_t outerInnerStride = 0,
               int64_t outerGroupStride = 0);

// Read a distributed16 activation into the attention staging stream, with
// token waves within a tile separate from the outer token-block dimension.
void emitDistributedActivationStagingReads(
    mlir::IRRewriter &rewriter, mlir::Location location,
    const target::LPUTargetModel &target, llvm::ArrayRef<int64_t> inputSlices,
    int64_t inputBase, int64_t inputBank, int64_t seqLen,
    int64_t hiddenBlocks, int64_t stagingCycle);

void emitMxm(mlir::IRRewriter &rewriter, mlir::Location location, int64_t cycle,
             int64_t queue, llvm::StringRef opcode, int64_t weightBuffer,
             int64_t weightColumn, int64_t activationStream,
             int64_t outputStream, int64_t repeatCount, int64_t repeatInterval,
             int64_t accumulatorAddress = 0, int64_t accumulatorRowStride = 1,
             llvm::StringRef accumulatorDestination = "stream",
             bool accumulatorClear = true,
             llvm::StringRef weightLoadMode = "block",
             int64_t weightInnerColumn = 0, llvm::StringRef dataFormat = "fp16",
             llvm::StringRef weightInputMode = {},
             llvm::StringRef accumulatorOutputFormat = {},
             int64_t weightStreamBase = -1);

// Emit one physical MXM load domain, compute domain, or accumulator-read domain
// descriptor. Every loop axis and operand induction is supplied by the
// operator lowering; this helper never reconstructs a domain from prior ops.
void emitMxmDomain(mlir::IRRewriter &rewriter, mlir::Location location,
               int64_t cycle, int64_t queue, llvm::StringRef opcode,
               int64_t weightBuffer, int64_t weightColumn,
               int64_t activationStream, int64_t outputStream,
               int64_t accumulatorAddress, int64_t accumulatorRowStride,
               llvm::StringRef accumulatorDestination, bool accumulatorClear,
               llvm::StringRef weightLoadMode, int64_t weightInnerColumn,
               llvm::StringRef dataFormat, llvm::StringRef weightInputMode,
               llvm::StringRef accumulatorOutputFormat,
               const MxmDomain &domain, int64_t weightStreamBase = -1);

void emitMxmWave(mlir::IRRewriter &rewriter, mlir::Location location,
                 int64_t cycle, int64_t queue, llvm::StringRef opcode,
                 int64_t weightBuffer, int64_t weightColumn,
                 int64_t activationStream, int64_t outputStream,
                 int64_t repeatCount, int64_t repeatInterval,
                 int64_t accumulatorAddress, int64_t accumulatorRowStride,
                 llvm::StringRef accumulatorDestination, bool accumulatorClear,
                 llvm::StringRef weightLoadMode, int64_t weightInnerColumn,
                 llvm::StringRef dataFormat, llvm::StringRef weightInputMode,
                 llvm::StringRef accumulatorOutputFormat, int64_t waveCount,
                 int64_t waveInterval, int64_t waveWeightColumnStride,
                 int64_t groupCount = 1, int64_t groupInterval = 1,
                 int64_t waveAccumulatorAddressStride = 0,
                 int64_t weightStreamBase = -1);

void emitMxmDequant(mlir::IRRewriter &rewriter, mlir::Location location,
                    int64_t cycle, int64_t unitId, float scale,
                    int64_t repeatCount = 1, int64_t repeatInterval = 1,
                    int64_t scaleBinding = -1);

void emitMxmDequantWave(mlir::IRRewriter &rewriter, mlir::Location location,
                        int64_t cycle, int64_t unitId, float scale,
                        int64_t repeatCount, int64_t repeatInterval,
                        int64_t waveCount, int64_t waveInterval,
                        int64_t scaleBinding = -1);

void emitMxmDequantDomain(mlir::IRRewriter &rewriter, mlir::Location location,
                      int64_t cycle, int64_t unitId, float scale,
                      int64_t repeatCount, int64_t repeatInterval,
                      int64_t waveCount, int64_t waveInterval,
                      int64_t groupCount, int64_t groupInterval,
                      int64_t scaleBinding = -1);

using sxm_detail::blockDiagonalMap;
using sxm_detail::emitSxm;
using sxm_detail::emitWavefrontBeat;
using sxm_detail::emitWavefrontTail;
using sxm_detail::identityMap;

VxmOp emitVxm(mlir::IRRewriter &rewriter, mlir::Location location,
              mlir::Value value, int64_t cycle, int64_t queue,
              llvm::StringRef opcode, llvm::StringRef lhsKind, int64_t lhsIndex,
              float lhsImmediate, llvm::StringRef rhsKind, int64_t rhsIndex,
              float rhsImmediate, llvm::StringRef castTarget,
              int64_t outputStream, llvm::StringRef inputHemisphere,
              llvm::StringRef outputHemisphere, int64_t scaleBinding = -1);

VxmOp emitVxmConfigured(mlir::IRRewriter &rewriter, mlir::Location location,
                        mlir::Value value, int64_t cycle, int64_t queue,
                        llvm::StringRef opcode, llvm::StringRef lhsKind,
                        int64_t lhsIndex, float lhsImmediate,
                        llvm::StringRef rhsKind, int64_t rhsIndex,
                        float rhsImmediate, llvm::StringRef castTarget,
                        int64_t outputStream, llvm::StringRef inputHemisphere,
                        llvm::StringRef outputHemisphere, int64_t scaleBinding,
                        int64_t chainDepth, int64_t repeatCount,
                        int64_t repeatInterval,
                        llvm::StringRef lhsStreamSource = {},
                        llvm::StringRef rhsStreamSource = {},
                        int64_t waveCount = 1,
                        int64_t waveInterval = 1);

int64_t emitDistributedActivationStaging(mlir::IRRewriter &rewriter,
    mlir::Location location, const target::LPUTargetModel &target,
    mlir::DictionaryAttr source, mlir::DictionaryAttr destination,
    int64_t rows, int64_t columns);

// Copy a replicated, feature-block-major BF16/FP16 pair without arithmetic.
// Each source traverses the passive bridge into the other replica; source
// and destination MEM ICU queues must be independent during the copy.
int64_t emitPlanarActivationStaging(mlir::IRRewriter &rewriter,
    mlir::Location location, const target::LPUTargetModel &target,
    mlir::DictionaryAttr source, mlir::DictionaryAttr destination,
    int64_t rows, int64_t columns);

AttentionProjectionKind projectionKind(int64_t index);

void emitRopeOrCast(mlir::IRRewriter &rewriter, mlir::Location location,
                    const target::LPUTargetModel &target, int64_t cycle,
                    int64_t hemisphere, bool rope, mlir::Value value,
                    mlir::Type elementType, int64_t repeatCount = 1);

} // namespace ftlpu::compiler::schedule::attention_detail
