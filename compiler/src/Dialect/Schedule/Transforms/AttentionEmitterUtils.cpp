#include "AttentionEmitterUtils.hpp"

#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <stdexcept>

namespace ftlpu::compiler::schedule::attention_detail {

int64_t emitPlanarActivationStaging(mlir::IRRewriter &rewriter,
    mlir::Location location, const target::LPUTargetModel &target,
    mlir::DictionaryAttr source, mlir::DictionaryAttr destination,
    int64_t rows, int64_t columns) {
  const auto get=[](mlir::DictionaryAttr p,const char *key) {
    return p.getAs<mlir::IntegerAttr>(key).getInt();
  };
  const auto src=source.getAs<mlir::ArrayAttr>("slices");
  const auto dst=destination.getAs<mlir::ArrayAttr>("slices");
  const auto pair=[](mlir::DictionaryAttr p) {
    return p.getAs<mlir::StringAttr>("kind").getValue()=="fp16_pair_planar"
        && p.getAs<mlir::StringAttr>("hemisphere").getValue()=="both";
  };
  const int64_t tile=target.throughput().mxm_rows;
  if (!pair(source) || !pair(destination) || src.size()!=2 || dst.size()!=2
      || rows<=0 || columns<=0 || columns%tile
      || target.memory().hemispheres!=2) return -1;
  if (source==destination) return 0;
  if (get(source,"bank")==get(destination,"bank"))
    for (auto s:src) if (llvm::is_contained(dst,s)) return -1;
  const int64_t count=rows*(columns/tile);
  if (get(source,"base_row")+count>target.memory().words_per_bank
      || get(destination,"base_row")+count>target.memory().words_per_bank)
    return -1;
  std::array<int64_t,2> readLatency{},writeLatency{},activationLatency{};
  int64_t beat=0;
  for (int64_t byte=0;byte<2;++byte) {
    const auto s=llvm::cast<mlir::IntegerAttr>(src[byte]).getInt();
    const auto d=llvm::cast<mlir::IntegerAttr>(dst[byte]).getInt();
    auto r=target.transport_latency(target::StreamEndpoint::Mem,
        target::StreamEndpoint::VxmInput,target::StreamDirection::West,s);
    auto w=target.transport_latency(target::StreamEndpoint::VxmBridgeResult,
        target::StreamEndpoint::Mem,target::StreamDirection::East,d);
    auto a=target.transport_latency(target::StreamEndpoint::Mem,
        target::StreamEndpoint::MxmActivation,target::StreamDirection::East,d);
    if (!r || !w || !a) return -1;
    readLatency[byte]=*r;writeLatency[byte]=*w;activationLatency[byte]=*a;
    beat=std::max(beat,*r);
  }
  int64_t end=0;
  for (int64_t h=0;h<2;++h) for (int64_t byte=0;byte<2;++byte) {
    const auto s=llvm::cast<mlir::IntegerAttr>(src[byte]).getInt();
    const auto d=llvm::cast<mlir::IntegerAttr>(dst[byte]).getInt();
    emitMem(rewriter,location,beat-readLatency[byte],
        h*target.memory().slices_per_hemisphere+s,"read",get(source,"base_row"),
        32+h*16+byte,count,1,1,"sram",-1,get(source,"bank"));
    emitMem(rewriter,location,beat+writeLatency[byte],
        h*target.memory().slices_per_hemisphere+d,"write",get(destination,"base_row"),
        (1-h)*16+byte,count,1,1,"sram",-1,get(destination,"bank"));
    end=std::max(end,beat+writeLatency[byte]+count+activationLatency[byte]);
  }
  return end;
}

int64_t emitDistributedActivationStaging(mlir::IRRewriter &rewriter,
    mlir::Location location, const target::LPUTargetModel &target,
    mlir::DictionaryAttr source, mlir::DictionaryAttr destination,
    int64_t rows, int64_t columns) {
  const auto get = [](mlir::DictionaryAttr p, const char *key) {
    return p.getAs<mlir::IntegerAttr>(key).getInt();
  };
  auto src = source.getAs<mlir::ArrayAttr>("slices");
  auto dst = destination.getAs<mlir::ArrayAttr>("slices");
  const auto tile = target.throughput().mxm_rows;
  const auto blocks = columns/tile;
  if (src.size() != 16 || dst.size() != 2 || rows%tile || columns%tile)
    return -1;
  const int64_t beat = 32;
  for (int64_t h = 0; h < 2; ++h) {
    for (int64_t lane = 0; lane < 8; ++lane)
      for (int64_t byte = 0; byte < 2; ++byte) {
        const auto slice = llvm::cast<mlir::IntegerAttr>(src[2*lane+byte]).getInt();
        const auto latency = target.transport_latency(target::StreamEndpoint::Mem,
            target::StreamEndpoint::VxmInput, target::StreamDirection::West, slice);
        if (!latency) return -1;
        emitMemDomain(rewriter, location, beat+lane-*latency,
            h*target.memory().slices_per_hemisphere+slice,"read",get(source,"base_row"),
            32+h*16+byte,4,8,1,"sram",-1,rows/tile,tile,blocks*4,
            blocks,rows,4,get(source,"bank"));
      }
  }
  int64_t end = beat;
  for (int64_t h = 0; h < 2; ++h)
    for (int64_t byte = 0; byte < 2; ++byte) {
      const auto slice = llvm::cast<mlir::IntegerAttr>(dst[byte]).getInt();
      const auto latency = target.transport_latency(target::StreamEndpoint::VxmResult,
          target::StreamEndpoint::Mem,target::StreamDirection::East,slice);
      if (!latency) return -1;
      // The passive bridge connects the two MEM fabrics at the VXM input
      // boundary. No ALU traversal or arithmetic result latency is involved.
      const auto cycle = beat+*latency;
      emitMemDomain(rewriter,location,cycle,h*target.memory().slices_per_hemisphere+slice,
          "write",get(destination,"base_row"),(1-h)*16+byte,blocks*rows,1,1,
          "sram",-1,1,1,0,1,1,0,get(destination,"bank"));
      end = std::max(end,cycle+blocks*rows);
    }
  return end+32;
}

void emitMem(mlir::IRRewriter &rewriter, mlir::Location location, int64_t cycle,
             int64_t queue, llvm::StringRef opcode, int64_t address,
             int64_t packedStream, int64_t repeatCount, int64_t repeatInterval,
             int64_t addressStride, llvm::StringRef destination,
             int64_t addressBinding, int64_t bank, int64_t weightPage,
             int64_t logicalBaseRow) {
  emitMemDomain(rewriter, location, cycle, queue, opcode, address, packedStream,
            repeatCount, repeatInterval, addressStride, destination,
            addressBinding, 1, 1, 0, 1, 1, 0, bank, weightPage,
            logicalBaseRow, 1, 0, 0);
}

void emitMemDomain(mlir::IRRewriter &rewriter, mlir::Location location,
               int64_t cycle, int64_t queue, llvm::StringRef opcode,
               int64_t address, int64_t packedStream, int64_t repeatCount,
               int64_t repeatInterval, int64_t addressStride,
               llvm::StringRef destination, int64_t addressBinding,
               int64_t waveCount, int64_t waveInterval,
               int64_t waveAddressStride, int64_t groupCount,
               int64_t groupInterval, int64_t groupAddressStride,
               int64_t bank, int64_t weightPage, int64_t logicalBaseRow,
               int64_t outerGroupSize, int64_t outerInnerStride,
               int64_t outerGroupStride) {
  // Callers encode a global MEM queue using the program's target topology.
  // Decode with that same topology, never the compiler build's default
  // slice count (which turns West slice 0 into East slice N on small chips).
  auto targetModel = target::LPUTargetModel::from_operation(
      rewriter.getInsertionBlock()->getParentOp());
  if (mlir::failed(targetModel))
    throw std::logic_error("attention MEM lowering requires a valid target");
  const auto& target = *targetModel;
  const int64_t hemisphere =
      queue / target.memory().slices_per_hemisphere;
  const int64_t slice = queue % target.memory().slices_per_hemisphere;
  (void)destination;
  mlir::OperationState state(location, MemTransferOp::getOperationName());
  state.addAttributes({
      rewriter.getNamedAttr("cycle", rewriter.getI64IntegerAttr(cycle)),
      rewriter.getNamedAttr("hemisphere",
                            rewriter.getI64IntegerAttr(
                                hemisphere)),
      rewriter.getNamedAttr("slice",
                            rewriter.getI64IntegerAttr(
                                slice)),
      rewriter.getNamedAttr("opcode", rewriter.getStringAttr(opcode)),
      rewriter.getNamedAttr("address", rewriter.getI64IntegerAttr(address)),
      rewriter.getNamedAttr("packed_stream",
                            rewriter.getI64IntegerAttr(packedStream)),
      rewriter.getNamedAttr("repeat_count",
                            rewriter.getI64IntegerAttr(repeatCount)),
      rewriter.getNamedAttr("repeat_interval",
                            rewriter.getI64IntegerAttr(repeatInterval)),
      rewriter.getNamedAttr("address_stride",
                            rewriter.getI64IntegerAttr(addressStride)),
      rewriter.getNamedAttr("wave_count",
                            rewriter.getI64IntegerAttr(waveCount)),
      rewriter.getNamedAttr("wave_interval",
                            rewriter.getI64IntegerAttr(waveInterval)),
      rewriter.getNamedAttr("wave_address_stride",
                            rewriter.getI64IntegerAttr(waveAddressStride)),
      rewriter.getNamedAttr("group_count",
                            rewriter.getI64IntegerAttr(groupCount)),
      rewriter.getNamedAttr("group_interval",
                            rewriter.getI64IntegerAttr(groupInterval)),
      rewriter.getNamedAttr("group_address_stride",
                            rewriter.getI64IntegerAttr(groupAddressStride)),
  });
  if (addressBinding >= 0)
    state.addAttribute("address_binding",
                       rewriter.getI64IntegerAttr(addressBinding));
  if (bank >= 0)
    state.addAttribute("bank", rewriter.getI64IntegerAttr(bank));
  if (weightPage >= 0)
    state.addAttribute("weight_page", rewriter.getI64IntegerAttr(weightPage));
  if (logicalBaseRow >= 0)
    state.addAttribute("logical_base_row",
                       rewriter.getI64IntegerAttr(logicalBaseRow));
  if (outerGroupSize > 1) {
    state.addAttribute("outer_group_size",
                       rewriter.getI64IntegerAttr(outerGroupSize));
    state.addAttribute("outer_inner_stride",
                       rewriter.getI64IntegerAttr(outerInnerStride));
    state.addAttribute("outer_group_stride",
                       rewriter.getI64IntegerAttr(outerGroupStride));
  }
  rewriter.create(state);
}

void emitDistributedActivationStagingReads(
    mlir::IRRewriter &rewriter, mlir::Location location,
    const target::LPUTargetModel &target, llvm::ArrayRef<int64_t> inputSlices,
    int64_t inputBase, int64_t inputBank, int64_t seqLen,
    int64_t hiddenBlocks, int64_t stagingCycle) {
  const int64_t tile = target.throughput().mxm_rows;
  const int64_t tokenBlocks = (seqLen + tile - 1) / tile;
  const int64_t projectionRows = std::min(tile, seqLen);
  // Decode may occupy only one lane. For prefill, wave already visits each
  // token block: repeat must cover only that lane's tokens within one tile.
  // Counting seqLen here multiplies tokenBlocks twice, duplicating cycles
  // and SRAM reads as soon as the sequence spans more than one tile.
  const int64_t activeTokenLanes = std::min<int64_t>(8, seqLen);
  for (int64_t tokenLane = 0; tokenLane < activeTokenLanes; ++tokenLane) {
    const int64_t tokenWaves = (projectionRows - tokenLane + 7) / 8;
    for (int64_t hemisphere = 0;
         hemisphere < target.memory().hemispheres; ++hemisphere) {
      for (int64_t byte = 0; byte < 2; ++byte) {
        const int64_t sourceSlice = inputSlices[2 * tokenLane + byte];
        const int64_t sourceLatency = *target.transport_latency(
            target::StreamEndpoint::Mem, target::StreamEndpoint::VxmInput,
            target::StreamDirection::West, sourceSlice);
        emitMemDomain(rewriter, location, stagingCycle + tokenLane - sourceLatency,
                  hemisphere * target.memory().slices_per_hemisphere + sourceSlice,
                  "read", inputBase, 32 + hemisphere * 16 + byte,
                  tokenWaves, 8, 1, "sram", -1, tokenBlocks, tile,
                  hiddenBlocks * 4, hiddenBlocks, seqLen, 4, inputBank);
      }
    }
  }
}

void emitMemWave(mlir::IRRewriter &rewriter, mlir::Location location,
                 int64_t cycle, int64_t queue, llvm::StringRef opcode,
                 int64_t address, int64_t packedStream, int64_t repeatCount,
                 int64_t repeatInterval, int64_t addressStride,
                 llvm::StringRef destination, int64_t addressBinding,
                 int64_t waveCount, int64_t waveInterval,
                 int64_t waveAddressStride) {
  emitMemWave(rewriter, location, cycle, queue, opcode, address, packedStream,
              repeatCount, repeatInterval, addressStride, destination,
              addressBinding, waveCount, waveInterval, waveAddressStride, -1);
}

void emitMemWave(mlir::IRRewriter &rewriter, mlir::Location location,
                 int64_t cycle, int64_t queue, llvm::StringRef opcode,
                 int64_t address, int64_t packedStream, int64_t repeatCount,
                 int64_t repeatInterval, int64_t addressStride,
                 llvm::StringRef destination, int64_t addressBinding,
                 int64_t waveCount, int64_t waveInterval,
                 int64_t waveAddressStride, int64_t bank) {
  emitMemDomain(rewriter, location, cycle, queue, opcode, address, packedStream,
            repeatCount, repeatInterval, addressStride, destination,
            addressBinding, waveCount, waveInterval, waveAddressStride,
            1, 1, 0, bank);
}

void emitMxmDomain(mlir::IRRewriter &rewriter, mlir::Location location,
               int64_t cycle, int64_t queue, llvm::StringRef opcode,
               int64_t weightBuffer, int64_t weightColumn,
               int64_t activationStream, int64_t outputStream,
               int64_t accumulatorAddress, int64_t accumulatorRowStride,
               llvm::StringRef accumulatorDestination, bool accumulatorClear,
               llvm::StringRef weightLoadMode, int64_t weightInnerColumn,
               llvm::StringRef dataFormat, llvm::StringRef weightInputMode,
               llvm::StringRef accumulatorOutputFormat,
               const MxmDomain &domain, int64_t weightStreamBase) {
  mlir::OperationState state(location, MxmIssueOp::getOperationName());
  state.addAttributes({
      rewriter.getNamedAttr("cycle", rewriter.getI64IntegerAttr(cycle)),
      rewriter.getNamedAttr("unit_id", rewriter.getI64IntegerAttr(queue)),
      rewriter.getNamedAttr("opcode", rewriter.getStringAttr(opcode)),
      rewriter.getNamedAttr("weight_buffer",
                            rewriter.getI64IntegerAttr(weightBuffer)),
      rewriter.getNamedAttr("weight_column",
                            rewriter.getI64IntegerAttr(weightColumn)),
      rewriter.getNamedAttr("activation_stream_base",
                            rewriter.getI64IntegerAttr(activationStream)),
      rewriter.getNamedAttr("output_stream_base",
                            rewriter.getI64IntegerAttr(outputStream)),
      rewriter.getNamedAttr("repeat_count",
                            rewriter.getI64IntegerAttr(domain.repeat_count)),
      rewriter.getNamedAttr("repeat_interval",
                            rewriter.getI64IntegerAttr(domain.repeat_interval)),
      rewriter.getNamedAttr("accumulator_address",
                            rewriter.getI64IntegerAttr(accumulatorAddress)),
      rewriter.getNamedAttr("accumulator_row_stride",
                            rewriter.getI64IntegerAttr(accumulatorRowStride)),
      rewriter.getNamedAttr("accumulator_destination",
                            rewriter.getStringAttr(accumulatorDestination)),
      rewriter.getNamedAttr("accumulator_clear",
                            rewriter.getBoolAttr(accumulatorClear)),
      rewriter.getNamedAttr("data_format", rewriter.getStringAttr(dataFormat)),
      rewriter.getNamedAttr("weight_load_mode",
                            rewriter.getStringAttr(weightLoadMode)),
      rewriter.getNamedAttr("weight_inner_column",
                            rewriter.getI64IntegerAttr(weightInnerColumn)),
      rewriter.getNamedAttr("weight_buffer_mode",
                            rewriter.getStringAttr(domain.weight_buffer_mode)),
      rewriter.getNamedAttr("repeat_weight_column_stride",
                            rewriter.getI64IntegerAttr(
                                domain.repeat_weight_column_stride)),
      rewriter.getNamedAttr("repeat_accumulator_address_stride",
                            rewriter.getI64IntegerAttr(
                                domain.repeat_accumulator_address_stride)),
      rewriter.getNamedAttr("wave_count",
                            rewriter.getI64IntegerAttr(domain.wave_count)),
      rewriter.getNamedAttr("wave_interval",
                            rewriter.getI64IntegerAttr(domain.wave_interval)),
      rewriter.getNamedAttr("wave_weight_column_stride",
                            rewriter.getI64IntegerAttr(
                                domain.wave_weight_column_stride)),
      rewriter.getNamedAttr("wave_accumulator_address_stride",
                            rewriter.getI64IntegerAttr(
                                domain.wave_accumulator_address_stride)),
      rewriter.getNamedAttr("group_count",
                            rewriter.getI64IntegerAttr(domain.group_count)),
      rewriter.getNamedAttr("group_interval",
                            rewriter.getI64IntegerAttr(domain.group_interval)),
      rewriter.getNamedAttr("group_weight_column_stride",
                            rewriter.getI64IntegerAttr(
                                domain.group_weight_column_stride)),
      rewriter.getNamedAttr("group_accumulator_address_stride",
                            rewriter.getI64IntegerAttr(
                                domain.group_accumulator_address_stride)),
  });
  if (!weightInputMode.empty())
    state.addAttribute("weight_input_mode",
                       rewriter.getStringAttr(weightInputMode));
  if (weightStreamBase >= 0)
    state.addAttribute("weight_stream_base",
                       rewriter.getI64IntegerAttr(weightStreamBase));
  if (!accumulatorOutputFormat.empty())
    state.addAttribute("accumulator_output_format",
                       rewriter.getStringAttr(accumulatorOutputFormat));
  if (domain.terminal_dimension >= 0)
    state.addAttribute("terminal_dimension",
                       rewriter.getI64IntegerAttr(domain.terminal_dimension));
  if (!domain.terminal_accumulator_destination.empty())
    state.addAttribute("terminal_accumulator_destination",
                       rewriter.getStringAttr(
                           domain.terminal_accumulator_destination));
  if (domain.terminal_accumulator_clear)
    state.addAttribute("terminal_accumulator_clear",
                       rewriter.getBoolAttr(
                           *domain.terminal_accumulator_clear));
  if (!domain.terminal_accumulator_output_format.empty())
    state.addAttribute("terminal_accumulator_output_format",
                       rewriter.getStringAttr(
                           domain.terminal_accumulator_output_format));
  rewriter.create(state);
}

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
                 int64_t groupCount, int64_t groupInterval,
                 int64_t waveAccumulatorAddressStride,
                 int64_t weightStreamBase) {
  MxmDomain domain;
  domain.repeat_count = repeatCount;
  domain.repeat_interval = repeatInterval;
  domain.wave_count = waveCount;
  domain.wave_interval = waveInterval;
  domain.wave_weight_column_stride = waveWeightColumnStride;
  domain.wave_accumulator_address_stride = waveAccumulatorAddressStride;
  domain.group_count = groupCount;
  domain.group_interval = groupInterval;
  emitMxmDomain(rewriter, location, cycle, queue, opcode, weightBuffer,
            weightColumn, activationStream, outputStream, accumulatorAddress,
            accumulatorRowStride, accumulatorDestination, accumulatorClear,
            weightLoadMode, weightInnerColumn, dataFormat, weightInputMode,
            accumulatorOutputFormat, domain, weightStreamBase);
}

// Preserve the helper ABI for incremental builds and out-of-tree emitters.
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
                 int64_t waveInterval, int64_t waveWeightColumnStride) {
  emitMxmWave(rewriter, location, cycle, queue, opcode, weightBuffer,
              weightColumn, activationStream, outputStream, repeatCount,
              repeatInterval, accumulatorAddress, accumulatorRowStride,
              accumulatorDestination, accumulatorClear, weightLoadMode,
              weightInnerColumn, dataFormat, weightInputMode,
              accumulatorOutputFormat, waveCount, waveInterval,
              waveWeightColumnStride, 1, 1, 0, -1);
}

void emitMxm(mlir::IRRewriter &rewriter, mlir::Location location, int64_t cycle,
             int64_t queue, llvm::StringRef opcode, int64_t weightBuffer,
             int64_t weightColumn, int64_t activationStream,
             int64_t outputStream, int64_t repeatCount, int64_t repeatInterval,
             int64_t accumulatorAddress, int64_t accumulatorRowStride,
             llvm::StringRef accumulatorDestination, bool accumulatorClear,
             llvm::StringRef weightLoadMode, int64_t weightInnerColumn,
             llvm::StringRef dataFormat, llvm::StringRef weightInputMode,
             llvm::StringRef accumulatorOutputFormat,
             int64_t weightStreamBase) {
  emitMxmWave(rewriter, location, cycle, queue, opcode, weightBuffer,
              weightColumn, activationStream, outputStream, repeatCount,
              repeatInterval, accumulatorAddress, accumulatorRowStride,
              accumulatorDestination, accumulatorClear, weightLoadMode,
              weightInnerColumn, dataFormat, weightInputMode,
              accumulatorOutputFormat, 1, 1, 0, 1, 1, 0, weightStreamBase);
}

void emitMxmDequant(mlir::IRRewriter &rewriter, mlir::Location location,
                    int64_t cycle, int64_t unitId, float scale,
                    int64_t repeatCount, int64_t repeatInterval,
                    int64_t scaleBinding) {
  mlir::OperationState state(location, MxmDequantOp::getOperationName());
  state.addAttributes({
      rewriter.getNamedAttr("cycle", rewriter.getI64IntegerAttr(cycle)),
      rewriter.getNamedAttr("unit_id", rewriter.getI64IntegerAttr(unitId)),
      rewriter.getNamedAttr("scale", rewriter.getF32FloatAttr(scale)),
      rewriter.getNamedAttr("repeat_count",
                            rewriter.getI64IntegerAttr(repeatCount)),
      rewriter.getNamedAttr("repeat_interval",
                            rewriter.getI64IntegerAttr(repeatInterval)),
  });
  if (scaleBinding >= 0)
    state.addAttribute("scale_binding",
                       rewriter.getI64IntegerAttr(scaleBinding));
  rewriter.create(state);
}

void emitMxmDequantWave(mlir::IRRewriter &rewriter, mlir::Location location,
                        int64_t cycle, int64_t unitId, float scale,
                        int64_t repeatCount, int64_t repeatInterval,
                        int64_t waveCount, int64_t waveInterval,
                        int64_t scaleBinding) {
  emitMxmDequantDomain(rewriter, location, cycle, unitId, scale, repeatCount,
                   repeatInterval, waveCount, waveInterval, 1, 1,
                   scaleBinding);
}

void emitMxmDequantDomain(mlir::IRRewriter &rewriter, mlir::Location location,
                      int64_t cycle, int64_t unitId, float scale,
                      int64_t repeatCount, int64_t repeatInterval,
                      int64_t waveCount, int64_t waveInterval,
                      int64_t groupCount, int64_t groupInterval,
                      int64_t scaleBinding) {
  mlir::OperationState state(location, MxmDequantOp::getOperationName());
  state.addAttributes({
      rewriter.getNamedAttr("cycle", rewriter.getI64IntegerAttr(cycle)),
      rewriter.getNamedAttr("unit_id", rewriter.getI64IntegerAttr(unitId)),
      rewriter.getNamedAttr("scale", rewriter.getF32FloatAttr(scale)),
      rewriter.getNamedAttr("repeat_count",
                            rewriter.getI64IntegerAttr(repeatCount)),
      rewriter.getNamedAttr("repeat_interval",
                            rewriter.getI64IntegerAttr(repeatInterval)),
      rewriter.getNamedAttr("wave_count",
                            rewriter.getI64IntegerAttr(waveCount)),
      rewriter.getNamedAttr("wave_interval",
                            rewriter.getI64IntegerAttr(waveInterval)),
      rewriter.getNamedAttr("group_count",
                            rewriter.getI64IntegerAttr(groupCount)),
      rewriter.getNamedAttr("group_interval",
                            rewriter.getI64IntegerAttr(groupInterval)),
  });
  if (scaleBinding >= 0)
    state.addAttribute("scale_binding",
                       rewriter.getI64IntegerAttr(scaleBinding));
  rewriter.create(state);
}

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
                        llvm::StringRef lhsStreamSource,
                        llvm::StringRef rhsStreamSource,
                        int64_t waveCount, int64_t waveInterval) {
  mlir::OperationState state(location, VxmOp::getOperationName());
  state.addOperands({value, value});
  state.addTypes(value.getType());
  state.addAttributes({
      rewriter.getNamedAttr("cycle", rewriter.getI64IntegerAttr(cycle)),
      rewriter.getNamedAttr("queue", rewriter.getI64IntegerAttr(queue)),
      rewriter.getNamedAttr("opcode", rewriter.getStringAttr(opcode)),
      rewriter.getNamedAttr("chain_depth",
                            rewriter.getI64IntegerAttr(chainDepth)),
      rewriter.getNamedAttr("lhs_kind", rewriter.getStringAttr(lhsKind)),
      rewriter.getNamedAttr("lhs_index", rewriter.getI64IntegerAttr(lhsIndex)),
      rewriter.getNamedAttr("lhs_immediate",
                            rewriter.getF32FloatAttr(lhsImmediate)),
      rewriter.getNamedAttr("rhs_kind", rewriter.getStringAttr(rhsKind)),
      rewriter.getNamedAttr("rhs_index", rewriter.getI64IntegerAttr(rhsIndex)),
      rewriter.getNamedAttr("rhs_immediate",
                            rewriter.getF32FloatAttr(rhsImmediate)),
      rewriter.getNamedAttr("cast_target", rewriter.getStringAttr(castTarget)),
      rewriter.getNamedAttr("output_stream",
                            rewriter.getI64IntegerAttr(outputStream)),
      rewriter.getNamedAttr("repeat_count",
                            rewriter.getI64IntegerAttr(repeatCount)),
      rewriter.getNamedAttr("repeat_interval",
                            rewriter.getI64IntegerAttr(repeatInterval)),
      rewriter.getNamedAttr("wave_count",
                            rewriter.getI64IntegerAttr(waveCount)),
      rewriter.getNamedAttr("wave_interval",
                            rewriter.getI64IntegerAttr(waveInterval)),
      rewriter.getNamedAttr("input_hemisphere",
                            rewriter.getStringAttr(inputHemisphere)),
      rewriter.getNamedAttr("output_hemisphere",
                            rewriter.getStringAttr(outputHemisphere)),
  });
  if (scaleBinding >= 0)
    state.addAttribute("scale_binding",
                       rewriter.getI64IntegerAttr(scaleBinding));
  if (!lhsStreamSource.empty())
    state.addAttribute("lhs_stream_source",
                       rewriter.getStringAttr(lhsStreamSource));
  if (!rhsStreamSource.empty())
    state.addAttribute("rhs_stream_source",
                       rewriter.getStringAttr(rhsStreamSource));
  return llvm::cast<VxmOp>(rewriter.create(state));
}

VxmOp emitVxm(mlir::IRRewriter &rewriter, mlir::Location location,
              mlir::Value value, int64_t cycle, int64_t queue,
              llvm::StringRef opcode, llvm::StringRef lhsKind, int64_t lhsIndex,
              float lhsImmediate, llvm::StringRef rhsKind, int64_t rhsIndex,
              float rhsImmediate, llvm::StringRef castTarget,
              int64_t outputStream, llvm::StringRef inputHemisphere,
              llvm::StringRef outputHemisphere, int64_t scaleBinding) {
  return emitVxmConfigured(
      rewriter, location, value, cycle, queue, opcode, lhsKind, lhsIndex,
      lhsImmediate, rhsKind, rhsIndex, rhsImmediate, castTarget, outputStream,
      inputHemisphere, outputHemisphere, scaleBinding, 8, 1, 1);
}

AttentionProjectionKind projectionKind(int64_t index) {
  return static_cast<AttentionProjectionKind>(index);
}
} // namespace ftlpu::compiler::schedule::attention_detail
