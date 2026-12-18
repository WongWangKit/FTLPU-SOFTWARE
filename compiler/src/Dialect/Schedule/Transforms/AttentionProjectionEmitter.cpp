#include "ftlpu/compiler/Dialect/Schedule/Transforms/attention_schedule_emitter.hpp"

#include "AttentionEmitterUtils.hpp"
#include "CommonBarrierSchedule.hpp"
#include "ProjectionGemmSchedule.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Analysis/attention_memory_layout.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Analysis/attention_projection_planner.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Analysis/attention_work_planner.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Analysis/lpu_resource_model.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Analysis/resource_scheduler.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Transforms/stream_schedule_emitters.hpp"
#include "ftlpu/compiler/Support/float_format.hpp"

#include <algorithm>
#include <tuple>
#include <stdexcept>

namespace ftlpu::compiler::schedule {
using namespace attention_detail;
namespace {

int64_t functionArgumentIndex(mlir::Value value) {
  if (auto argument = llvm::dyn_cast<mlir::BlockArgument>(value))
    return argument.getArgNumber();
  return -1;
}

void emitProjectionImemDrain(mlir::OpBuilder &builder,
                            mlir::Location location, int64_t binding,
                            int64_t page, int64_t begin, int64_t stop) {
  mlir::OperationState state(location, TimelineOp::getOperationName());
  state.addAttributes({
      builder.getNamedAttr("name", builder.getStringAttr(
          "imem.drain.attention.projection.binding:" + std::to_string(binding) +
          ".page:" + std::to_string(page))),
      builder.getNamedAttr("start", builder.getI64IntegerAttr(begin)),
      builder.getNamedAttr("end", builder.getI64IntegerAttr(stop))});
  builder.create(state);
}

llvm::SmallVector<int64_t> placementSlices(
    mlir::DictionaryAttr placement) {
  llvm::SmallVector<int64_t> result;
  for (mlir::Attribute value : placement.getAs<mlir::ArrayAttr>("slices"))
    result.push_back(llvm::cast<mlir::IntegerAttr>(value).getInt());
  return result;
}

int64_t placementBase(mlir::DictionaryAttr placement) {
  return placement.getAs<mlir::IntegerAttr>("base_row").getInt();
}

int64_t placementBankValue(mlir::DictionaryAttr placement) {
  return placement.getAs<mlir::IntegerAttr>("bank").getInt();
}

// Repack the existing raw token stripes using the passive cross-fabric
// stream route. Both raw and planar head tensors are mirrored, so each side
// sends its replica to the other side. No transpose or arithmetic is needed.
int64_t emitRopeNormPlanarTransfer(mlir::IRRewriter &rewriter,
    mlir::Location location,const target::LPUTargetModel &target,
    const AttentionMemoryLayout &layout,AttentionProjectionKind kind,
    int64_t head,int64_t seqLen,int64_t headDim,int64_t rawBank,
    mlir::DictionaryAttr planar,bool rawToPlanar,int64_t start) {
  const auto raw=layout.ropeStagingSlices();
  const auto pair=placementSlices(planar);
  const int64_t tile=target.throughput().mxm_rows;
  const int64_t lanes=target.throughput().lanes_per_tile;
  const int64_t tileRows=target.throughput().tile_rows;
  if (seqLen!=tile || pair.size()!=2 || raw.size()!=2*lanes
      || headDim%tile) throw std::logic_error("unsupported planar head repacking shape");
  const auto readLatency=[&](int64_t s) {
    return target.transport_latency(target::StreamEndpoint::Mem,target::StreamEndpoint::VxmInput,
        target::StreamDirection::West,s).value();
  };
  const auto writeLatency=[&](int64_t s) {
    return target.transport_latency(target::StreamEndpoint::VxmBridgeResult,target::StreamEndpoint::Mem,
        target::StreamDirection::East,s).value();
  };
  int64_t lead=0;
  for (auto s:rawToPlanar?raw:llvm::ArrayRef<int64_t>(pair))lead=std::max(lead,readLatency(s));
  const int64_t beat=start+lead;
  int64_t end=start;
  for (int64_t block=0;block<headDim/tile;++block)for(int64_t side=0;side<2;++side) {
    const int64_t at=beat+block*seqLen;
    const int64_t rawAddress=layout.ropeStagingAddress(kind,head,block,0,0);
    const int64_t planarAddress=placementBase(planar)+block*seqLen;
    for (int64_t byte=0;byte<2;++byte) {
      const int64_t s=pair[byte];
      const int64_t cycle=rawToPlanar?at+writeLatency(s):at-readLatency(s);
      emitMem(rewriter,location,cycle,side*target.memory().slices_per_hemisphere+s,
          rawToPlanar?"write":"read",planarAddress,
          rawToPlanar?(1-side)*16+byte:32+side*16+byte,seqLen,1,1,"sram",-1,placementBankValue(planar));
      end=std::max(end,cycle+seqLen);
      for (int64_t lane=0;lane<lanes;++lane) {
        const int64_t rs=raw[(2*lane+byte+2*block)%raw.size()];
        const int64_t rc=rawToPlanar?at+lane-readLatency(rs):at+lane+writeLatency(rs);
        emitMem(rewriter,location,rc,side*target.memory().slices_per_hemisphere+rs,
            rawToPlanar?"read":"write",rawAddress,
            rawToPlanar?32+side*16+byte:(1-side)*16+byte,tileRows,lanes,1,"sram",-1,rawBank);
        end=std::max(end,rc+(tileRows-1)*lanes+1);
      }
    }
  }
  return end;
}

// Convert one projected head between the RoPE FIFO's MXM-oriented layout and
// the packed VXM layout used by the feedback RMSNorm implementation.
int64_t emitRopeNormTranspose(
    mlir::IRRewriter &rewriter, mlir::Location location,
    const target::LPUTargetModel &target,
    const AttentionMemoryLayout &layout, AttentionProjectionKind kind,
    int64_t head, int64_t seqLen, int64_t headDim,
    int64_t rawBank, mlir::DictionaryAttr packedPlacement,
    bool rawToPacked, int64_t start) {
  const auto rawSlices = layout.ropeStagingSlices();
  const auto packedSlices = placementSlices(packedPlacement);
  const int64_t width = 2 * target.throughput().lanes_per_tile;
  const int64_t tile = target.throughput().mxm_rows;
  const int64_t tileRows = target.throughput().tile_rows;
  const int64_t headBlocks = headDim / tile;
  const int64_t inputBeats = ((seqLen + tile - 1) / tile)
      * headBlocks * tileRows;
  if (rawSlices.size() != static_cast<std::size_t>(width) ||
      packedSlices.size() != static_cast<std::size_t>(width))
    return start;

  llvm::SmallVector<int64_t> sourceStreams(
      static_cast<std::size_t>(width));
  llvm::SmallVector<int64_t> transposeStreams(
      static_cast<std::size_t>(width));
  llvm::SmallVector<int64_t> outputStreams(
      static_cast<std::size_t>(width));
  const int64_t sourceBase = target.streams().streams_per_direction - width;
  const int64_t outputBase = target.streams().streams_per_direction;
  for (int64_t stream = 0; stream < width; ++stream) {
    sourceStreams[static_cast<std::size_t>(stream)] = sourceBase + stream;
    transposeStreams[static_cast<std::size_t>(stream)] = stream;
    outputStreams[static_cast<std::size_t>(stream)] = outputBase + stream;
  }
  const auto readLatency = [&](int64_t slice) {
    return target
        .transport_latency(target::StreamEndpoint::Mem,
                           target::StreamEndpoint::SxmInput,
                           target::StreamDirection::East, slice)
        .value();
  };
  const auto writeLatency = [&](int64_t slice) {
    return target
        .transport_latency(target::StreamEndpoint::SxmResult,
                           target::StreamEndpoint::Mem,
                           target::StreamDirection::West, slice)
        .value();
  };
  int64_t maxReadLatency = 0;
  int64_t maxWriteLatency = 0;
  for (int64_t slice : rawToPacked ? rawSlices
                                   : llvm::ArrayRef<int64_t>(packedSlices))
    maxReadLatency = std::max(maxReadLatency, readLatency(slice));
  for (int64_t slice : rawToPacked ? llvm::ArrayRef<int64_t>(packedSlices)
                                   : rawSlices)
    maxWriteLatency = std::max(maxWriteLatency, writeLatency(slice));

  const int64_t packedBank = placementBankValue(packedPlacement);
  const int64_t batchBeats = rawBank == packedBank ? std::min<int64_t>(16, inputBeats) : inputBeats;
  int64_t captureStart = start + maxReadLatency;
  int64_t end = start;
  // A wide head can make the restore transpose's SRAM drain overlap its
  // remaining reads on the same bank ICU. Run bounded SXM batches with a
  // complete drain between them; never interleave two coarse MEM domains.
  for (int64_t first = 0; first < inputBeats; first += batchBeats) {
    const int64_t beats = std::min(batchBeats, inputBeats-first);
    for (int64_t wave = first; wave < first+beats; wave += tileRows) {
      const int64_t tokenBlock = wave / (headBlocks*tileRows);
      const int64_t headBlock = (wave/tileRows) % headBlocks;
      const int64_t local = wave-first;
      const int64_t rawAddress = layout.ropeStagingAddress(kind,head,headBlock,tokenBlock,0);
      const int64_t packedAddress = placementBase(packedPlacement)+wave;
      for (int64_t hemisphere = 0; hemisphere < target.memory().hemispheres; ++hemisphere)
        for (int64_t stream = 0; stream < width; ++stream) {
          const int64_t rawSlice = rawSlices[(stream+2*headBlock)%width];
          const int64_t inputSlice = rawToPacked ? rawSlice : packedSlices[stream];
          emitMemDomain(rewriter,location,captureStart+local-readLatency(inputSlice),
              hemisphere*target.memory().slices_per_hemisphere+inputSlice,
              "read",rawToPacked ? rawAddress : packedAddress,sourceBase+stream,
              tileRows,1,1,"sram",-1,1,1,0,1,1,0,rawToPacked ? rawBank : packedBank);
          const int64_t outputSlice = rawToPacked ? packedSlices[stream] : rawSlice;
          emitMemDomain(rewriter,location,captureStart+local+1+writeLatency(outputSlice),
              hemisphere*target.memory().slices_per_hemisphere+outputSlice,
              "write",rawToPacked ? packedAddress : rawAddress,outputBase+stream,
              tileRows,1,1,"sram",-1,1,1,0,1,1,0,rawToPacked ? packedBank : rawBank);
        }
    }
    for (int64_t hemisphere = 0; hemisphere < target.memory().hemispheres; ++hemisphere) {
      emitSxm(rewriter,location,captureStart,hemisphere,"transpose",sourceStreams,
          transposeStreams,identityMap(target),"vector_columns",-1,-1,-1,beats,1);
      emitSxm(rewriter,location,captureStart+1,hemisphere,"permute",transposeStreams,
          outputStreams,blockDiagonalMap(0,target),"vector_columns",-1,-1,-1,
          beats+tileRows-1,1,1,1,target.throughput().lanes_per_tile);
    }
    end = captureStart+beats+std::max(tileRows,maxWriteLatency+1);
    captureStart = end+maxReadLatency+1;
  }
  return end;
}

} // namespace

int64_t AttentionScheduleEmitter::emitProjections() {
  const AttentionMemoryLayout layout(op_, target_);
  const auto elementType =
      llvm::cast<mlir::RankedTensorType>(op_.getInput().getType())
          .getElementType();
  const llvm::StringRef streamKind = lpu_16bit_stream_kind(elementType);
  const llvm::StringRef dataFormat = lpu_16bit_data_format(elementType);
  const int64_t tile = target_.throughput().mxm_rows;
  const int64_t projectionWeightSlotRows = tile / 8;
  const int64_t projectionWeightReductionRows = 2 * projectionWeightSlotRows;
  const int64_t tokenBlocks = (op_.getSeqLen() + tile - 1) / tile;
  const int64_t projectionRows = std::min(tile, op_.getSeqLen());
  // A one-token decode only occupies one physical MXM row.  Reusing the same
  // accumulator before its feedback result is available is illegal, but
  // waiting for the full 32-row tile leaves 26 idle issue slots after every
  // reduction.  Keep prefill at the tile cadence and use the actual feedback
  // dependency for decode, bounded by the physical weight ingress rate.
  // Ping-pong buffers hide latency; they do not provide a second load port.
  const int64_t projectionIssueInterval =
      op_.getSeqLen() == 1
          ? std::max({target_.throughput().mxm0_accumulator_latency,
                      target_.throughput().mxm1_accumulator_latency,
                      target_.supports_mxm_local_dequant()
                              && target_.throughput().mxm_prefill_weight_streams == 1
                          ? tile : target_.throughput().tile_rows})
          : tile;
  // RoPE and the legacy head layouts still operate on one 32-row logical
  // tile.  Keep that domain width separate from the reduced decode cadence.
  const int64_t projectionCycleSpan = tokenBlocks * tile;
  const int64_t cacheTokenBlock = op_.getPositionOffset() / tile;
  const int64_t currentTokens = op_.getCurrentLen();
  const auto validTokensInBlock = [&](int64_t tokenBlock) {
    return std::clamp(currentTokens - tokenBlock * tile, int64_t{0}, tile);
  };
  const int64_t hiddenBlocks = op_.getHidden() / tile;
  const int64_t projectionHeadBlocks = op_.getHeadDim() / tile;
  const auto rotaryDim = op_.query.getConfig().getAs<mlir::IntegerAttr>("rotary_dim");
  const auto rotaryTasks = {op_.query_rope, op_.key_rope};
  const bool compactPairStaging = projection_rope_overlap_enabled_ &&
      op_.query_rope->hasAttr("ftlpu.triton_rope_pair_pipeline") &&
      op_.key_rope->hasAttr("ftlpu.triton_rope_pair_pipeline");
  for (const auto [index, task] : llvm::enumerate(rotaryTasks)) {
    const auto group = task->getAttrOfType<mlir::IntegerAttr>("ftlpu.triton_rope_head_group");
    if (!group && !task->hasAttr("ftlpu.triton_rope_pair_pipeline")
        && !task->hasAttr("ftlpu.triton_rope_coefficient_reuse"))
      continue;
    const int64_t heads = index == 0 ? op_.getQueryHeads() : op_.getKvHeads();
    if (!group || group.getInt() != 2 || heads % group.getInt() || op_.getSeqLen() != 32
        || currentTokens != 32 || op_.getHeadDim() != 128 || !rotaryDim || rotaryDim.getInt() != 128
        || op_.getPositionOffset() != 0 || op_.getKvSeqLen() != op_.getSeqLen()
        || op_.hasQkNorm() || !(index == 0 ? op_.getQueryBias() : op_.getKeyBias())
        || target_.memory().hemispheres != 2 || target_.throughput().mxms_per_hemisphere != 1) {
      task->emitError("unsupported Triton RoPE placement or runtime shape");
      return -1;
    }
  }
  int64_t tritonTiles[3] = {};
  const auto projectionTasks = {op_.query, op_.key, op_.value};
  for (const auto [projection, task] : llvm::enumerate(projectionTasks)) {
    auto tileN = task->getAttrOfType<mlir::IntegerAttr>("ftlpu.attention_projection_tile_n");
    if (!tileN && projection == 2)
      tileN = task->getAttrOfType<mlir::IntegerAttr>("ftlpu.attention_v_tile_n");
    if (!tileN)
      continue;
    const int64_t blockN = tileN.getInt();
    const int64_t heads = projection == 0 ? op_.getQueryHeads() : op_.getKvHeads();
    if (projection_rope_overlap_enabled_ || op_.getSeqLen() != 32 || currentTokens != 32
        || op_.getPositionOffset() || op_.getKvSeqLen() != op_.getSeqLen() || tile != 32
        || target_.throughput().mxms_per_hemisphere != 1 || target_.memory().hemispheres != 2
        || target_.throughput().mxm_weight_buffers != 2
        || target_.throughput().mxm_accumulator_blocks < 2
        || (target_.memory().words_per_bank <= 1024 && (projection != 2 || op_.getValueBias()))
        || !target_.supports_mxm_local_dequant()
        || (blockN != 64 && blockN != 128 && blockN != 256)
        || (heads * op_.getHeadDim()) % std::max<int64_t>(128, blockN)) {
      task->emitError("unsupported Triton Attention projection tile or execution layout");
      return -1;
    }
    tritonTiles[projection] = blockN;
  }
  if (!projection_rope_overlap_enabled_ &&
      target_.throughput().mxms_per_hemisphere == 1) {
    const auto staging =
        op_.getMemoryPlan().getAs<mlir::DictionaryAttr>("rope_staging");
    const auto rows = staging
                          ? staging.getAs<mlir::IntegerAttr>("instruction_count")
                          : mlir::IntegerAttr{};
    const int64_t requiredRows =
        std::max(op_.getQueryHeads(), op_.getKvHeads()) *
        projectionHeadBlocks * layout.ropeStagingHeadStride();
    if (!rows || rows.getInt() < requiredRows) {
      op_.emitError("serial Q/K projection requires a full-head RoPE "
                    "staging allocation; rerun Kernel-to-Stream with "
                    "--projection-rope-overlap off");
      return -1;
    }
  }
  const int64_t weightToIw = target_.throughput().vxm_weight_to_iw_latency;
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
  const int64_t overlapActivationStreamBase =
      target_.throughput().mxm_activation_streams;
  const auto inputPlacement =
      op_.getMemoryPlan().getAs<mlir::DictionaryAttr>("input");
  const auto inputKind = inputPlacement.getAs<mlir::StringAttr>("kind");
  const bool inputDistributed16 =
      inputKind && inputKind.getValue() == "fp16_mxm_distributed_16";
  const int64_t inputBase =
      inputPlacement.getAs<mlir::IntegerAttr>("base_row").getInt();
  const auto inputStagingPlacement =
      inputDistributed16
          ? op_.getMemoryPlan().getAs<mlir::DictionaryAttr>("input_staging")
          : mlir::DictionaryAttr{};
  const bool directProjectionInput = inputStagingPlacement
      && inputStagingPlacement.getAs<mlir::StringAttr>("kind").getValue()
          == "fp16_mxm_distributed_16";
  const auto inputStagingPongPlacement =
      inputDistributed16
          ? op_.getMemoryPlan().getAs<mlir::DictionaryAttr>(
                "input_staging_pong")
          : mlir::DictionaryAttr{};
  llvm::SmallVector<int64_t, 16> inputSlices;
  for (mlir::Attribute value : inputPlacement.getAs<mlir::ArrayAttr>("slices"))
    inputSlices.push_back(llvm::cast<mlir::IntegerAttr>(value).getInt());
  const bool inputPairPlanar=inputKind && inputKind.getValue()=="fp16_pair_planar"
      && inputSlices.size()==2;
  if((inputDistributed16 && inputSlices.size()!=16)
      || (!inputDistributed16 && !inputPairPlanar && inputSlices.size()!=4)) {
    op_.emitError("attention projection input has an unsupported physical plane count");
    return -1;
  }
  if(inputPairPlanar && inputPlacement.getAs<mlir::StringAttr>("hemisphere").getValue()!="both") {
    op_.emitError("attention pair-planar projection input must be resident in both hemispheres");
    return -1;
  }
  llvm::SmallVector<int64_t, 2> inputStagingSlices;
  if (inputStagingPlacement)
    for (mlir::Attribute value :
         inputStagingPlacement.getAs<mlir::ArrayAttr>("slices"))
      inputStagingSlices.push_back(
          llvm::cast<mlir::IntegerAttr>(value).getInt());
  llvm::SmallVector<int64_t, 2> inputStagingPongSlices;
  if (inputStagingPongPlacement)
    for (mlir::Attribute value :
         inputStagingPongPlacement.getAs<mlir::ArrayAttr>("slices"))
      inputStagingPongSlices.push_back(
          llvm::cast<mlir::IntegerAttr>(value).getInt());
  const auto projectionActivationSlices =
      inputDistributed16
          ? inputStagingSlices
          : llvm::SmallVector<int64_t>(layout.activationSlices().begin(),
                                       layout.activationSlices().end());
  const int64_t activationLatency = *target_.transport_latency(
      target::StreamEndpoint::Mem, target::StreamEndpoint::MxmActivation,
      target::StreamDirection::East, directProjectionInput
          ? inputSlices.back() : projectionActivationSlices.front());
  const int64_t projectionHeads[] = {op_.getQueryHeads(), op_.getKvHeads(),
                                     op_.getKvHeads()};
  const mlir::Value projectionValues[] = {
      op_.getQueryWeight(), op_.getKeyWeight(), op_.getValueWeight()};
  const mlir::Value projectionBiases[] = {
      op_.getQueryBias(), op_.getKeyBias(), op_.getValueBias()};
  const auto weightScale = [&](llvm::StringRef name) {
    const auto value = op_.query.getConfig().getAs<mlir::FloatAttr>(name);
    return value ? static_cast<float>(value.getValueAsDouble()) : 1.0f;
  };
  const float projectionScales[] = {
      weightScale("query_weight_scale"),
      weightScale("key_weight_scale"),
      weightScale("value_weight_scale"),
  };
  int64_t phaseStart = 0;

  const auto readLatency = [&](int64_t slice) {
    return slice / target_.streams().mem_slices_per_register_group + 2;
  };
  const auto vxmInputReadLatency = [&](int64_t slice) {
    return target_
        .transport_latency(target::StreamEndpoint::Mem,
                           target::StreamEndpoint::VxmInput,
                           target::StreamDirection::West, slice)
        .value_or(readLatency(slice));
  };
  const auto weightReadLatency = [&](int64_t slice) {
    return target_
        .transport_latency(target::StreamEndpoint::Mem,
                           target::StreamEndpoint::MxmWeight,
                           target::StreamDirection::East, slice)
        .value_or(readLatency(slice));
  };
  const auto emitDequant = [&](int64_t cycle, int64_t hemisphere,
                               int64_t localMxm, mlir::Value weight,
                               float scale, int64_t repeatCount) {
    const char *hemi = hemisphere == 0 ? "east" : "west";
    for (int64_t lane = 0; lane < target_.throughput().lanes_per_tile; ++lane) {
      const int64_t multiplyColumn = hemisphere == 0
          ? lane : target_.throughput().vxm_alus - 1 - lane;
      const int64_t castColumn = hemisphere == 0
          ? 8 + lane : target_.throughput().vxm_alus - 1 - (8 + lane);
      emitVxmConfigured(rewriter_, op_.getLoc(), weight, cycle,
              multiplyColumn, "multiply", "stream_i8", 32 + lane, 0.0f,
              "immediate", 0, scale, "fp32", -1, hemi, hemi,
              functionArgumentIndex(weight), 8, repeatCount, 1);
      emitVxmConfigured(rewriter_, op_.getLoc(), weight, cycle + 1,
              castColumn, "cast", "alu", multiplyColumn, 0.0f,
              "immediate", 0, 0.0f, dataFormat,
              localMxm * 16 + lane * 2, hemi, hemi, -1, 8,
              repeatCount, 1);
    }
  };
  const auto emitRopeOrCast = [&](int64_t cycle, int64_t hemisphere, bool rope,
                                  mlir::Value value, int64_t repeatCount) {
    attention_detail::emitRopeOrCast(rewriter_, op_.getLoc(), target_, cycle,
                                     hemisphere, rope, value, elementType,
                                     repeatCount);
  };
  const auto placementBank = [&](llvm::StringRef name) {
    return op_.getMemoryPlan()
        .getAs<mlir::DictionaryAttr>(name)
        .getAs<mlir::IntegerAttr>("bank")
        .getInt();
  };
  const int64_t inputBank = placementBank("input");
  const int64_t inputStagingBank = inputDistributed16
                                       ? placementBank("input_staging")
                                       : inputBank;
  const int64_t inputStagingPongBank = inputStagingPongPlacement
                                          ? placementBank("input_staging_pong")
                                          : inputStagingBank;
  const int64_t projectionActivationBank =
      inputDistributed16 ? inputStagingBank : inputBank;
  const int64_t stagingBank = placementBank("rope_staging");
  const auto alternateStagingPlacement =
      op_.getMemoryPlan().getAs<mlir::DictionaryAttr>(
          "rope_staging_alternate");
  const int64_t alternateStagingBank = alternateStagingPlacement
      ? placementBankValue(alternateStagingPlacement) : stagingBank;
  const auto alternateStagingSlices = alternateStagingPlacement
      ? placementSlices(alternateStagingPlacement)
      : llvm::SmallVector<int64_t>{};
  const auto ropeStagingMirrorPlacement =
      op_.getMemoryPlan().getAs<mlir::DictionaryAttr>(
          "rope_staging_mirror");
  const auto ropeStagingMirrorSlices =
      ropeStagingMirrorPlacement
          ? placementSlices(ropeStagingMirrorPlacement)
          : llvm::SmallVector<int64_t>{};
  const int64_t ropeStagingBase = placementBase(
      op_.getMemoryPlan().getAs<mlir::DictionaryAttr>("rope_staging"));
  const int64_t alternateStagingBase = alternateStagingPlacement
      ? placementBase(alternateStagingPlacement) : ropeStagingBase;
  const int64_t ropeStagingMirrorBase = ropeStagingMirrorPlacement
      ? placementBase(ropeStagingMirrorPlacement)
      : ropeStagingBase;
  const int64_t ropeBank = placementBank("rope");
  const auto ropeMirrorPlacement =
      op_.getMemoryPlan().getAs<mlir::DictionaryAttr>("rope_mirror");
  const int64_t ropeMirrorBank = ropeMirrorPlacement
                                     ? ropeMirrorPlacement
                                           .getAs<mlir::IntegerAttr>("bank")
                                           .getInt()
                                     : ropeBank;
  const int64_t keyBank = placementBank("key");
  const int64_t productBank = placementBank("rope_product");
  const auto keyProductPlacement =
      op_.getMemoryPlan().getAs<mlir::DictionaryAttr>("rope_product_key");
  const int64_t keyProductBank = keyProductPlacement
                                     ? keyProductPlacement
                                           .getAs<mlir::IntegerAttr>("bank")
                                           .getInt()
                                     : productBank;
  const auto slicesOverlap = [](llvm::ArrayRef<int64_t> lhs,
                                 llvm::ArrayRef<int64_t> rhs) {
    return llvm::any_of(lhs, [&](int64_t slice) {
      return llvm::is_contained(rhs, slice);
    });
  };
  const auto productConflictsWithInput =
      [&](int64_t bank, llvm::ArrayRef<int64_t> slices) {
        return inputStagingBank == bank &&
               slicesOverlap(inputStagingSlices, slices);
      };
  const int64_t alternateProductBank =
      (productBank + 1) % target_.memory().banks_per_slice;
  const auto stagingPairRoutable = [&](llvm::ArrayRef<int64_t> slices) {
    return slices.size() >= 2 && llvm::all_of(slices, [&](int64_t slice) {
        return target_.transport_latency(
                   target::StreamEndpoint::Mem,
                   target::StreamEndpoint::MxmActivation,
                   target::StreamDirection::East, slice)
                   .has_value() &&
               target_.transport_latency(
                   target::StreamEndpoint::VxmResult,
                   target::StreamEndpoint::Mem,
                   target::StreamDirection::East, slice)
                   .has_value();
      });
  };
  const bool inputStagingRoutable =
      stagingPairRoutable(inputStagingSlices) &&
      stagingPairRoutable(inputStagingPongSlices);
  const bool hasQkBias = projectionBiases[0] || projectionBiases[1];
  // The ordinary 16-column SR can carry a value across the passive bridge,
  // but it cannot replay one timed RoPE table operand into both directions.
  // Keep the explicit SRAM replication schedule until the target exposes a
  // real broadcast/replay primitive.
  const bool crossFabricOperandBroadcast = false;
  const bool directRopeCapable =
      projection_rope_overlap_enabled_ && target_.uses_dedicated_slice_roles() &&
      target_.memory().banks_per_slice > 1 &&
      target_.activation_storage_slices().size() >= 20 &&
      crossFabricOperandBroadcast &&
      target_.throughput().vxm_alus >= 6 && !hasQkBias &&
      !op_.hasQkNorm() &&
      target_.memory().hemispheres == 2 && projectionHeadBlocks == 4;
  const bool projectionRopeOverlap =
      projection_rope_overlap_enabled_ && !directRopeCapable && inputDistributed16 &&
      inputStagingRoutable &&
      tokenBlocks == 1 &&
      overlapActivationStreamBase + 2 <=
          target_.streams().streams_per_direction &&
      !productConflictsWithInput(productBank,
                                 layout.ropeProductSlices()) &&
      !productConflictsWithInput(alternateProductBank,
                                 layout.ropeProductSlices()) &&
      !productConflictsWithInput(keyProductBank,
                                 layout.ropeProductKeySlices());
  const bool secondaryActivationOverlap =
      projectionRopeOverlap &&
      target_.streams().streams_per_direction >= 18;

  if (inputDistributed16 && !directProjectionInput) {
    const auto &stagingSlices = inputStagingSlices;
    if (inputSlices.size() != 16 || stagingSlices.size() < 2) {
      op_.emitError("distributed attention input requires 16 source slices "
                    "and one FP16 staging pair");
      return -1;
    }
    const int64_t stagingCycle = 16;
    const int64_t stagingBase =
        inputStagingPlacement.getAs<mlir::IntegerAttr>("base_row").getInt();
    emitDistributedActivationStagingReads(
        rewriter_, op_.getLoc(), target_, inputSlices, inputBase, inputBank,
        op_.getSeqLen(), hiddenBlocks, stagingCycle);

    // The VXM pass and staging writes advance over the flattened
    // reduction-by-token domain with unit cycle and address strides.
    const int64_t stagingItems = hiddenBlocks * op_.getSeqLen();
    emitVxmConfigured(rewriter_, op_.getLoc(), op_.getInput(),
                      stagingCycle - 1, 0, "pass", streamKind, 32, 0.0f,
                      "immediate", 0, 0.0f, "fp32", -1, "east", "east", -1,
                      2, stagingItems, 1);
    emitVxmConfigured(rewriter_, op_.getLoc(), op_.getInput(),
                      stagingCycle - 1, 1, "pass", "previous", 0, 0.0f,
                      "immediate", 0, 0.0f, dataFormat, 0, "east", "east", -1,
                      2, stagingItems, 1);
    int64_t lastWriteCycle = stagingCycle;
    for (int64_t hemisphere = 0;
         hemisphere < target_.memory().hemispheres; ++hemisphere) {
      for (int64_t byte = 0; byte < 2; ++byte) {
        const int64_t outputStream =
            (hemisphere == 0 ? int64_t{8} : int64_t{0}) + byte;
        const auto emitStagingCopy = [&](int64_t destinationSlice,
                                         int64_t destinationBank,
                                         int64_t destinationBase,
                                         bool preserveStream) {
          const int64_t destinationLatency = *target_.transport_latency(
              target::StreamEndpoint::VxmResult,
              target::StreamEndpoint::Mem,
              target::StreamDirection::East, destinationSlice);
          const int64_t vxmSrTraversal = 0;
          const int64_t writeCycle = stagingCycle + 1
              + destinationLatency + vxmSrTraversal;
          emitMemDomain(
              rewriter_, op_.getLoc(), writeCycle,
              hemisphere * target_.memory().slices_per_hemisphere +
                  destinationSlice,
              preserveStream ? "write_tap" : "write", destinationBase,
               outputStream, stagingItems, 1, 1,
              "sram", -1, 1, 1, 0, 1, 1, 0, destinationBank);
          lastWriteCycle =
              std::max(lastWriteCycle, writeCycle + stagingItems - 1);
        };
        // Slice 0/1 is upstream of slice 8/9 on this route.  Capture the pong
        // copy with WRITE_TAP so the same VXM result continues to the primary
        // staging pair.
        if (inputStagingPongPlacement &&
            inputStagingPongSlices.size() >= 2)
          emitStagingCopy(
              inputStagingPongSlices[byte], inputStagingPongBank,
              placementBase(inputStagingPongPlacement), true);
        emitStagingCopy(
            stagingSlices[byte], inputStagingBank, stagingBase, false);
      }
    }
    // The first MXM activation read is scheduled before its compute
    // issue. Keep that backwards read window beyond the final staging
    // write, not merely the first weight-load cycle.
    phaseStart = std::max(phaseStart, lastWriteCycle + activationLatency + 1);
  }

  if (const auto source=op_.getMemoryPlan().getAs<mlir::DictionaryAttr>("source_input")) {
    const int64_t ready=emitPlanarActivationStaging(rewriter_,op_.getLoc(),target_,
        source,inputPlacement,op_.getSeqLen(),op_.getHidden());
    if (ready<0) {
      op_.emitError("cannot stage planar attention input with independent MEM ICU queues");
      return -1;
    }
    phaseStart=std::max(phaseStart,ready);
  }

  if (target_.throughput().mxms_per_hemisphere == 1) {
    const auto module=op_.output->getParentOfType<mlir::ModuleOp>();
    const auto compactKvAttr=module
        ? module->getAttrOfType<mlir::BoolAttr>("ftlpu.mxm_compact_serial_kv")
        : mlir::BoolAttr{};
    const bool compactSerialKv=compactKvAttr && compactKvAttr.getValue();
    const auto compactQueryAttr=module
        ? module->getAttrOfType<mlir::IntegerAttr>("ftlpu.mxm_compact_serial_query_groups")
        : mlir::IntegerAttr{};
    const int64_t compactSerialQueryGroups=compactQueryAttr
        ? compactQueryAttr.getInt() : 0;
    if(compactSerialQueryGroups<0) {
      op_.emitError("compact serial Query group count must be non-negative");
      return -1;
    }
    if((compactSerialKv || compactSerialQueryGroups>0)
        && (tokenBlocks!=1 || projectionRows!=tile
        || !localDequant)) {
      op_.emitError("compact serial K/V requires one complete token tile and local weight dequantization");
      return -1;
    }
    const int64_t accumulatorCapacity = target_.throughput().mxm_accumulator_blocks * tile;
    if (tokenBlocks * tile > accumulatorCapacity) {
      op_.emitError("attention projection token window exceeds physical accumulator capacity");
      return -1;
    }
    // Halves execute all reductions and clear their final partials in order.
    // A long token window can reuse the complete accumulator after that clear,
    // rather than overlap two windows at a fixed half-capacity stride.
    const bool reuseAccumulatorWindow = tokenBlocks * tile > accumulatorCapacity / 2;
    const int64_t accumulatorHalfStride = reuseAccumulatorWindow ? 0 : accumulatorCapacity / 2;
    const int64_t conservativeComputeSpacing = projectionIssueInterval;
    int64_t projectionBlock = 0;
    int64_t postprocessReady = phaseStart;
    struct MemIcuInterval {
      int64_t hemisphere;
      int64_t slice;
      int64_t bank;
      int64_t begin;
      int64_t end;
    };
    llvm::SmallVector<MemIcuInterval, 64> previousRopeMemUses;

    // Value is consumed only by PV, while Key gates the immediately following
    // QK stage. Scheduling Q -> V -> K shortens Key's live range and releases
    // Value's weight residency early enough to hide a conflicting next-stage
    // page refill without adding an MXM bubble.
    const int64_t projectionOrder[] = {0, 2, 1};
    for (int64_t projectionPosition = 0; projectionPosition < 3;
         ++projectionPosition) {
      const int64_t projection = projectionOrder[projectionPosition];
      const auto kind = projectionKind(projection);
      // Resource fallback: keep the physical two-buffer MXM unchanged, but
      // use one weight buffer for K/V so its entire nonterminal K range is
      // one constant-policy Macro. Each next load waits for the preceding
      // compute to release that buffer, including the superlane skew.
      const bool serialEntireProjection=compactSerialKv
          && kind!=AttentionProjectionKind::Query;
      const bool hasSerialQueryGroups=kind==AttentionProjectionKind::Query
          && compactSerialQueryGroups>0;
      const int64_t selectedWeightBuffers=serialEntireProjection
          ? 1 : target_.throughput().mxm_weight_buffers;
      const int64_t projectionReductionInterval=serialEntireProjection
          ? weightLoadCycles+loadToIw
              +target_.mxm_result_window_cycles(projectionRows)
          : tokenBlocks*projectionIssueInterval;
      const mlir::Value projectionBias = projectionBiases[projection];
      const char *biasPlacementNames[] = {
          "query_bias", "key_bias", "value_bias"};
      const auto biasPlacement = projectionBias
          ? op_.getMemoryPlan().getAs<mlir::DictionaryAttr>(
                biasPlacementNames[projection])
          : mlir::DictionaryAttr {};
      llvm::SmallVector<int64_t, 8> biasSlices;
      int64_t biasBase = 0;
      int64_t biasBank = 0;
      if (projectionBias) {
        const auto biasKind = biasPlacement
            ? biasPlacement.getAs<mlir::StringAttr>("kind")
            : mlir::StringAttr {};
        if (!biasKind
            || biasKind.getValue() != "fp16_projection_bias_x4") {
          op_.emitError(
              "attention projection bias has no x4 physical placement");
          return -1;
        }
        for (mlir::Attribute slice :
             biasPlacement.getAs<mlir::ArrayAttr>("slices"))
          biasSlices.push_back(
              llvm::cast<mlir::IntegerAttr>(slice).getInt());
        if (biasSlices.size() != 4 && biasSlices.size() != 8) {
          op_.emitError(
              "attention projection bias requires four or eight MEM slices");
          return -1;
        }
        biasBase =
            biasPlacement.getAs<mlir::IntegerAttr>("base_row").getInt();
        biasBank = biasPlacement.getAs<mlir::IntegerAttr>("bank").getInt();
      }
      const int64_t biasPairs = biasSlices.size() / 2;
      const auto biasAddress = [&](int64_t outputBlock) {
        return biasBase + (outputBlock / (2 * biasPairs)) * 2
            + outputBlock % 2;
      };
      // External page completion is asynchronous. Compiler-authored page
      // SYNCs gate these consumers; never predict DDR latency in phaseStart.
      const int64_t projectionOutputBlocks =
          projectionHeads[projection] * projectionHeadBlocks;
      const int64_t projectionGroups = (projectionOutputBlocks + 3) / 4;
      if(module && kind==AttentionProjectionKind::Query && tokenBlocks==1
          && projectionRows==tile && localDequant) {
        const auto previous=module->getAttrOfType<mlir::IntegerAttr>(
            "ftlpu.mxm_compact_serial_query_group_limit");
        module->setAttr("ftlpu.mxm_compact_serial_query_group_limit",
            rewriter_.getI64IntegerAttr(std::max(projectionGroups,
                previous ? previous.getInt() : int64_t{0})));
      }
      const bool projectionCanOverlap =
          !serialEntireProjection && !hasSerialQueryGroups && projectionRopeOverlap &&
          (kind == AttentionProjectionKind::Query ||
           secondaryActivationOverlap);
      const bool pairPipeline = projection < 2 &&
          rotaryTasks.begin()[projection]->hasAttr("ftlpu.triton_rope_pair_pipeline");
      const bool reuseCoefficients = projection < 2 &&
          rotaryTasks.begin()[projection]->hasAttr("ftlpu.triton_rope_coefficient_reuse");
      if ((pairPipeline || reuseCoefficients) && !projectionCanOverlap) {
        op_.emitError("Triton RoPE requires the bounded projection/RoPE staging placement");
        return -1;
      }
      if (reuseCoefficients && (layout.ropeProductSlices().size() != 4 ||
          tritonTiles[projection] || projectionGroups % 2 ||
          layout.ropeProductKeySlices().size() != 4)) {
        op_.emitError("Triton coefficient reuse needs a pair of complete heads, compact products, and the native projection cadence");
        return -1;
      }
      if (reuseCoefficients)
        op_.query->getParentOfType<mlir::ModuleOp>()->setAttr(
            "ftlpu.triton_rope_coefficient_reuse", rewriter_.getUnitAttr());
      const bool commonProjectionPage =
          requestsRawMacroBarriers(op_.output.getOperation(), target_)
          && layout.weightPage(kind, 0) >= 0;
      if (!projection_rope_overlap_enabled_ || commonProjectionPage) {
        // phaseStart is the MXM weight ingress time. MEM reads issue earlier;
        // their page-ready SYNC must not split the preceding passive-SR copy.
        int64_t readLead = 0;
        for (int64_t hemisphere = 0;
             hemisphere < target_.memory().hemispheres; ++hemisphere)
          for (int64_t slice : layout.weightSlices(kind, hemisphere * 2))
            readLead = std::max(readLead, weightReadLatency(slice));
        phaseStart = std::max(phaseStart, postprocessReady + readLead);
        if (commonProjectionPage) {
          // Q, V and K can reuse SRAM. The whole-attention entry barrier
          // cannot guard a later projection whose page replaces Q weights.
          // Serial projection postprocessing has drained at this boundary.
          const int64_t page = layout.weightPage(kind, 0);
          const int64_t begin = phaseStart;
          const int64_t stop = begin + commonBarrierDrainCycles(target_);
          emitCommonBarrierCandidate(rewriter_, op_.getLoc(),
              functionArgumentIndex(projectionValues[projection]), page, begin, stop);
          // Unlike a general prefetch candidate, this boundary follows the
          // preceding projection's complete MEM/VXM postprocessing, plus a
          // full on-chip drain. Resident compute iMEM can therefore reload
          // here without splitting an ICU domain or retaining FU state.
          if (projection > 0)
            emitProjectionImemDrain(rewriter_, op_.getLoc(),
                functionArgumentIndex(projectionValues[projection]),
                page, begin, stop);
          phaseStart = stop + readLead;
        }
      }
      // With uninterrupted Q/K/V reductions, each output group occupies
      // exactly two 48-reduction halves.  Their weight queues have no
      // intervening work: flatten all halves into the third read domain counter
      // and use blocked-outer addressing for [group][half] physical layout.
      bool mergeProjectionWeightReads =
          !hasSerialQueryGroups &&
          !reuseCoefficients &&
          (projectionCanOverlap || !projection_rope_overlap_enabled_) &&
          tokenBlocks == 1 &&
          selectedWeightBuffers == 2 &&
          projectionOutputBlocks == projectionGroups * 4 &&
          projectionGroups > 1;
      // On a compact decode target the Value bias and the next output
      // group's activation use the same bank-0 MEM ICUs.  A merged weight /
      // activation / MXM domain cannot pause for the bias read; keep each
      // output group separate and place the next group after its predecessor
      // has drained.
      const bool serialValueBiasGroups =
          kind == AttentionProjectionKind::Value && projectionBias &&
          (tokenBlocks == 1 || directProjectionInput) &&
          target_.memory().words_per_bank <= 1024;
      if (serialValueBiasGroups)
        mergeProjectionWeightReads = false;
      // A half covers one 32-column result from each MXM. Form affine
      // weight-read domains only within a page, preserving its ready SYNC.
      const int64_t halfInterval = hiddenBlocks * projectionReductionInterval;
      const int64_t tritonTile = tritonTiles[projection];
      const auto weightBlockForHalf = [](int64_t index, int64_t hemisphere) {
        return index / 2 * 4 + hemisphere * 2 + index % 2;
      };
      const auto weightAddress = [&](int64_t index, int64_t hemisphere) {
        return layout.weightAddress(kind, weightBlockForHalf(index, hemisphere),
                                    0, index % 2, 0);
      };
      const auto weightPanelLength = [&](int64_t first, int64_t count) {
        for (int64_t hemisphere = 0; hemisphere < target_.memory().hemispheres;
             ++hemisphere) {
          const int64_t block = weightBlockForHalf(first, hemisphere);
          const auto slices = layout.weightSlices(kind, block);
          const int64_t bank = layout.weightBank(kind, block);
          const int64_t page = layout.weightPage(kind, block);
          const int64_t base = weightAddress(first, hemisphere);
          const int64_t halfStride = count > 1 ? weightAddress(first + 1, hemisphere) - base : 0;
          const int64_t groupStride = count > 2 ? weightAddress(first + 2, hemisphere) - base : 0;
          for (int64_t offset = 1; offset < count; ++offset) {
            const int64_t index = first + offset;
            const int64_t member = weightBlockForHalf(index, hemisphere);
            if (layout.weightSlices(kind, member) != slices
                || layout.weightBank(kind, member) != bank
                || layout.weightPage(kind, member) != page
                || weightAddress(index, hemisphere)
                    != base + offset / 2 * groupStride + offset % 2 * halfStride) {
              count = offset;
              break;
            }
          }
        }
        return count;
      };
      const auto emitWeightPanel = [&](int64_t first, int64_t count) {
        for (int64_t hemisphere = 0; hemisphere < target_.memory().hemispheres;
             ++hemisphere) {
          const int64_t block = weightBlockForHalf(first, hemisphere);
          const auto slices = layout.weightSlices(kind, block);
          const int64_t bank = layout.weightBank(kind, block);
          const int64_t page = layout.weightPage(kind, block);
          const int64_t base = weightAddress(first, hemisphere);
          const int64_t halfStride = count > 1 ? weightAddress(first + 1, hemisphere) - base : 0;
          const int64_t groupStride = count > 2 ? weightAddress(first + 2, hemisphere) - base : 0;
          for (int64_t stream = 0; stream < 8; ++stream) {
            const int64_t slice = slices[stream];
            emitMemDomain(rewriter_, op_.getLoc(),
                phaseStart + first * halfInterval - weightReadLatency(slice) + (columnLoad ? stream : 0),
                hemisphere * target_.memory().slices_per_hemisphere + slice,
                "read", base + (columnLoad ? weightReadRows - 1 : 0),
                weightStreamBase + (columnLoad ? 0 : stream), weightReadRows,
                columnLoad ? 8 : 1, columnLoad ? -1 : 1, "sram",
                functionArgumentIndex(projectionValues[projection]), hiddenBlocks,
                projectionReductionInterval, projectionWeightReductionRows,
                count, halfInterval, 0,
                tritonTile ? bank : layout.weightBank(kind),
                tritonTile ? page : layout.weightPage(kind), -1,
                count > 1 ? 2 : 1, halfStride, groupStride);
          }
        }
      };
      const int64_t halfCount = projectionGroups * 2;
      mergeProjectionWeightReads = mergeProjectionWeightReads
          && weightPanelLength(0, halfCount) == halfCount;
      // TTIR tiles describe logical output columns. The serial projection
      // issues every half at the same cadence, including across tile edges.
      // Encode its longest affine runs with the same physical placement.
      if (tritonTile) {
        for (int64_t first = 0; first < halfCount;) {
          const int64_t count = weightPanelLength(first, halfCount - first);
          emitWeightPanel(first, count);
          first += count;
        }
      } else if (mergeProjectionWeightReads) {
        emitWeightPanel(0, halfCount);
      }
      // In the serial policy all projection halves run before postprocessing.
      // Their activation reads revisit the same staging rows every
      // hiddenBlocks * seqLen cycles, so emit the whole [token][reduction]
      // [output half] domain directly as one read domain per physical MEM ICU.
      const bool mergeProjectionActivationReads =
          !projection_rope_overlap_enabled_ && mergeProjectionWeightReads &&
          inputDistributed16 && !directProjectionInput;
      // A serial projection has one uninterrupted reduction stream per MXM.
      // Keep the output-half axis in the hardware loop instead of creating a
      // new LOAD/DEQUANT/COMPUTE descriptor for every half.
      const bool mergeProjectionMxm =
          mergeProjectionActivationReads && localDequant;
      if (mergeProjectionActivationReads) {
        for (int64_t hemisphere = 0;
             hemisphere < target_.memory().hemispheres; ++hemisphere) {
          for (int64_t byte = 0; byte < 2; ++byte) {
            const int64_t slice = projectionActivationSlices[byte];
            const int64_t readToActivation =
                *target_.transport_latency(
                    target::StreamEndpoint::Mem,
                    target::StreamEndpoint::MxmActivation,
                    target::StreamDirection::East, slice);
            emitMemDomain(
                rewriter_, op_.getLoc(),
                phaseStart + weightLoadCycles + loadToIw - readToActivation,
                hemisphere * target_.memory().slices_per_hemisphere + slice,
                "read", placementBase(inputStagingPlacement), byte,
                projectionRows, 1,
                1, "sram", -1, hiddenBlocks, projectionReductionInterval,
                op_.getSeqLen(), projectionGroups * 2,
                hiddenBlocks * projectionReductionInterval, 0,
                projectionActivationBank);
          }
        }
      }
      // The serial policy first materializes every projection output group.
      // Q/K RoPE and V's cross-hemisphere packing run only after the complete
      // projection, leaving each activation and weight MEM queue uninterrupted.
      const bool deferPostprocess = !projection_rope_overlap_enabled_;
      const bool serialQueryProductsFirst =
          deferPostprocess && kind == AttentionProjectionKind::Query &&
          tokenBlocks == 1 && alternateStagingPlacement &&
          !op_.hasQkNorm() &&
          crossFabricOperandBroadcast &&
          target_.memory().hemispheres == 2 && projectionHeadBlocks == 4;
      llvm::SmallVector<int64_t> deferredRawWriteEnds(
          static_cast<std::size_t>(deferPostprocess ? projectionGroups : 0));
      const int64_t scheduleGroups =
          (deferPostprocess ? (serialQueryProductsFirst ? 3 : 2) : pairPipeline ? 2 : 1) *
          projectionGroups;
      struct PendingQueryIwWrite {
        int64_t cycle;
        int64_t queue;
        int64_t address;
        int64_t stream;
        int64_t bank;
        int64_t head;
        int64_t pairBlock;
      };
      llvm::SmallVector<PendingQueryIwWrite, 32> pendingQueryIwWrites;
      struct PendingQuerySourceRead {
        int64_t cycle;
        int64_t queue;
        int64_t address;
        int64_t stream;
        int64_t bank;
        int64_t head;
        int64_t pairBlock;
        int64_t phase;
      };
      llvm::SmallVector<PendingQuerySourceRead, 32> pendingQuerySourceReads;
      struct PendingQueryMirrorTable {
        int64_t cycle;
        int64_t queue;
        int64_t address;
        int64_t stream;
        int64_t bank;
        int64_t head;
        int64_t pairInterval;
      };
      llvm::SmallVector<PendingQueryMirrorTable, 96>
          pendingQueryMirrorTables;
      struct PendingQueryCombine {
        int64_t cycle;
        int64_t inputHemisphere;
        int64_t outputHemisphere;
      };
      llvm::SmallVector<PendingQueryCombine, 32> pendingQueryCombines;
      int64_t serialQueryProductBaseCycle = -1;
      int64_t serialQueryCombineBaseCycle = -1;
      for (int64_t scheduleGroup = 0; scheduleGroup < scheduleGroups;
           ++scheduleGroup) {
        if (deferPostprocess && scheduleGroup == projectionGroups) {
          // Postprocessing reads must follow the last raw output write, not
          // just the final MXM issue.
          int64_t maxReadLead = 0;
          for (int64_t slice : layout.ropeStagingSlices())
            maxReadLead = std::max(maxReadLead, readLatency(slice));
          for (int64_t slice : alternateStagingSlices)
            maxReadLead = std::max(maxReadLead, readLatency(slice));
          phaseStart = std::max(
              phaseStart,
              *std::max_element(deferredRawWriteEnds.begin(),
                                deferredRawWriteEnds.end()) +
                  maxReadLead + 1);
        }
        const bool emitProjectionPass =
            !deferPostprocess || scheduleGroup < projectionGroups;
        const bool emitQueryProducts =
            !serialQueryProductsFirst ||
            scheduleGroup < 2 * projectionGroups;
        const bool emitQueryCombine =
            !serialQueryProductsFirst ||
            scheduleGroup >= 2 * projectionGroups;
        // With both options enabled, project the same rotary block from two
        // adjacent heads before advancing to the other frequency block.
        const int64_t outputGroup = reuseCoefficients && pairPipeline
            ? scheduleGroup / 4 * 2 + scheduleGroup % 2
            : pairPipeline ? scheduleGroup / 2 : scheduleGroup % projectionGroups;
        const int64_t firstHalf = !pairPipeline ? 0 : reuseCoefficients
            ? (scheduleGroup / 2) % 2 : scheduleGroup % 2;
        const int64_t lastHalf = pairPipeline ? firstHalf + 1 : 2;
        const auto stagingRow = [&](int64_t head, int64_t headBlock) {
          if (reuseCoefficients && pairPipeline)
            return layout.ropeStagingAddress(kind, 0, (head % 2) * 2 + headBlock / 2, 0, 0);
          const int64_t physicalBlock = compactPairStaging && pairPipeline ? headBlock / 2 : headBlock;
          return layout.ropeStagingAddress(kind, head, physicalBlock, 0, 0);
        };
        const bool serialWeightBuffer=serialEntireProjection
            || (hasSerialQueryGroups && outputGroup<compactSerialQueryGroups);
        const int64_t selectedWeightBuffers=serialWeightBuffer
            ? 1 : target_.throughput().mxm_weight_buffers;
        const int64_t projectionReductionInterval=serialWeightBuffer
            ? weightLoadCycles+loadToIw
                +target_.mxm_result_window_cycles(projectionRows)
            : tokenBlocks*projectionIssueInterval;
        if (emitProjectionPass && outputGroup > 0
            && requestsRawMacroBarriers(op_.output.getOperation(), target_)) {
          const int64_t page = layout.weightPage(kind, outputGroup * 4);
          const int64_t previousPage = layout.weightPage(kind, (outputGroup - 1) * 4);
          if (page >= 0 && page != previousPage) {
            // A smaller weight pool may split a single projection into
            // several pages. Finish the preceding complete output group,
            // then rendezvous on this page before any of its MEM reads.
            // Only on-chip drain is static; actual C2C completion releases
            // the common barrier dynamically.
            int64_t readLead = 0;
            for (int64_t hemisphere = 0;
                 hemisphere < target_.memory().hemispheres; ++hemisphere)
              for (int64_t slice : layout.weightSlices(kind,
                       outputGroup * 4 + hemisphere * 2))
                readLead = std::max(readLead, weightReadLatency(slice));
            const int64_t previousDrain = deferPostprocess
                ? deferredRawWriteEnds[outputGroup - 1] : postprocessReady;
            const int64_t begin = std::max(phaseStart, previousDrain + 1);
            const int64_t stop = begin + commonBarrierDrainCycles(target_);
            emitCommonBarrierCandidate(rewriter_, op_.getLoc(),
                functionArgumentIndex(projectionValues[projection]), page, begin, stop);
            emitProjectionImemDrain(rewriter_, op_.getLoc(),
                functionArgumentIndex(projectionValues[projection]),
                page, begin, stop);
            phaseStart = stop + readLead;
          }
        }
        // The Q staging write and its first cross-hemisphere copy read visit
        // the same four SRAM rows with different issue rates. Keep their
        // common address domain until both times are known, then emit one
        // hardware read/write domain pair descriptor for each physical bank queue.
        const bool useQStagingMirror = projectionCanOverlap &&
            kind == AttentionProjectionKind::Query && !deferPostprocess &&
            !op_.hasQkNorm() && tokenBlocks == 1 && currentTokens == tile &&
            target_.memory().banks_per_slice > 1 &&
            ropeStagingMirrorSlices.size() ==
                layout.ropeStagingSlices().size() &&
            placementBankValue(ropeStagingMirrorPlacement) ==
                (stagingBank + 1) % target_.memory().banks_per_slice &&
            projectionHeadBlocks == 4 &&
            outputGroup * 4 + 3 < projectionOutputBlocks;
        const bool qWriteRead2D = useQStagingMirror && !pairPipeline && !reuseCoefficients;
        // The remote copy cannot use the raw bank while its single ICU
        // WRITE_READ context spans the two MXM halves and copy reads.
        const int64_t replicatedStagingBank = useQStagingMirror
            ? (stagingBank + 1) % target_.memory().banks_per_slice
            : stagingBank;
        const bool splitSerialQueryStaging =
            !projection_rope_overlap_enabled_ && alternateStagingPlacement
            && kind == AttentionProjectionKind::Query;
        // Serial Q and K rotary halves originate in opposite hemispheres.
        // Select the original streams at VXM rather than mirror staging SRAM.
        const bool directSplitRope =
            !projection_rope_overlap_enabled_ &&
            (kind == AttentionProjectionKind::Key ||
             splitSerialQueryStaging) &&
            !op_.hasQkNorm() &&
            crossFabricOperandBroadcast &&
            target_.memory().hemispheres == 2 && projectionHeadBlocks == 4;
        const auto stagingSliceFor = [&](int64_t sourceBlock,
                                         int64_t sourceSlice) {
          if (!splitSerialQueryStaging ||
              sourceBlock < projectionHeadBlocks / 2)
            return sourceSlice;
          const auto stagingSlices = layout.ropeStagingSlices();
          const auto it = std::find(stagingSlices.begin(),
                                    stagingSlices.end(), sourceSlice);
          return alternateStagingSlices[
              std::distance(stagingSlices.begin(), it)];
        };
        // Q activation uses eastbound SR streams 0..7, and Q weights use
        // 24..31. Keep the mirror in 8..23 while Q groups overlap. At the
        // final Q/V boundary, V activation takes 16/17 and no next Q group
        // needs 0..7, so switch only that group's mirror to 0..15.
        const int64_t replicateStreamBase =
            useQStagingMirror && scheduleGroup + 1 < scheduleGroups ? 8 : 0;
        const auto mirroredStagingSlice = [&](int64_t sourceSlice) {
          if (!useQStagingMirror)
            return sourceSlice;
          const auto stagingSlices = layout.ropeStagingSlices();
          const auto it = std::find(stagingSlices.begin(),
                                    stagingSlices.end(), sourceSlice);
          return ropeStagingMirrorSlices[
              std::distance(stagingSlices.begin(), it)];
        };
        const auto mirroredStagingAddress = [&](int64_t address) {
          return useQStagingMirror
              ? address + ropeStagingMirrorBase - ropeStagingBase
              : address;
        };
        const auto stagingBankFor = [&](int64_t sourceBlock,
                                        int64_t hemisphere) {
          if (splitSerialQueryStaging)
            return sourceBlock >= projectionHeadBlocks / 2
                ? alternateStagingBank : stagingBank;
          return useQStagingMirror && hemisphere != sourceBlock / 2
                     ? replicatedStagingBank
                     : stagingBank;
        };
        const auto stagingAddressFor = [&](int64_t sourceBlock,
                                           int64_t address) {
          return splitSerialQueryStaging
                     && sourceBlock >= projectionHeadBlocks / 2
              ? address + alternateStagingBase - ropeStagingBase
              : address;
        };
        struct PendingQWriteRead {
          int64_t writeCycle[2] = {-1, -1};
          int64_t writeAddress[2] = {-1, -1};
          int64_t writeStream[2] = {-1, -1};
          int64_t readCycle[2] = {-1, -1};
          int64_t readAddress[2] = {-1, -1};
          int64_t readStream[2] = {-1, -1};
        };
        std::array<std::array<PendingQWriteRead, 16>, 2> pendingQWriteRead{};
        llvm::SmallVector<MemIcuInterval, 64> currentRopeMemUses;
        const auto isActivationStagingQueue =
            [&](int64_t slice, int64_t bank) {
              return (bank == inputStagingBank &&
                      llvm::is_contained(inputStagingSlices, slice)) ||
                     (bank == inputStagingPongBank &&
                      llvm::is_contained(inputStagingPongSlices, slice));
            };
        const auto recordRopeMemDomain =
            [&](int64_t queue, int64_t bank, int64_t cycle,
                int64_t repeatCount, int64_t repeatInterval,
                int64_t waveCount, int64_t waveInterval,
                int64_t groupCount, int64_t groupInterval) {
              const int64_t hemisphere =
                  queue / target_.memory().slices_per_hemisphere;
              const int64_t slice =
                  queue % target_.memory().slices_per_hemisphere;
              if (!isActivationStagingQueue(slice, bank))
                return;
              // One MEM ICU executes one coarse instruction at a time.  Its
              // PC remains occupied across all loop-axis gaps, so reserve the
              // complete descriptor span rather than only its FU issue beats.
              const int64_t lastIssue =
                  cycle + (groupCount - 1) * groupInterval +
                  (waveCount - 1) * waveInterval +
                  (repeatCount - 1) * repeatInterval;
              currentRopeMemUses.push_back(
                  {hemisphere, slice, bank, cycle, lastIssue + 1});
            };
        struct PendingWeightReadDomain {
          bool valid = false;
          int64_t cycle = 0;
          int64_t queue = 0;
          int64_t address = 0;
          int64_t packedStream = 0;
          int64_t addressBinding = -1;
          int64_t bank = -1;
          int64_t weightPage = -1;
        };
        std::array<PendingWeightReadDomain, 16> pendingWeightReads{};
        const auto emitWeightReadDomain =
            [&](const PendingWeightReadDomain &domain, int64_t groupCount,
                int64_t groupInterval, int64_t groupAddressStride) {
              emitMemDomain(
                  rewriter_, op_.getLoc(), domain.cycle, domain.queue, "read",
                  domain.address + (columnLoad ? weightReadRows - 1 : 0), domain.packedStream, weightReadRows, columnLoad ? 8 : 1, columnLoad ? -1 : 1, "sram",
                  domain.addressBinding, hiddenBlocks,
                  projectionReductionInterval,
                  projectionWeightReductionRows,
                  groupCount, groupInterval, groupAddressStride, domain.bank,
                  domain.weightPage);
            };
        const auto flushPendingWeightRead =
            [&](PendingWeightReadDomain &domain) {
              if (!domain.valid)
                return;
              emitWeightReadDomain(domain, 1, 1, 0);
              domain.valid = false;
            };
        int64_t rawWriteEnd = emitProjectionPass
                                  ? phaseStart
                                  : deferredRawWriteEnds[outputGroup];
        if (emitProjectionPass) {
        // A half may be deferred only when the following half writes the
        // same physical MEM queues.  Serial Query fixes the staging-slice
        // rotation while it joins the two halves.  A full projection tile
        // visits every packed result lane, so both rotated halves also cover
        // the same queues.  A decode/tail block with fewer than eight rows
        // does not: Key keeps the head-block rotation and its halves land on
        // disjoint queues, so deferring half 0 there would leave the previous
        // Query value in SRAM.
        const bool rawHalvesShareQueues =
            serialQueryProductsFirst || projectionRows >= 8;
        const bool rawQkHalfDomain =
            !directRopeCapable && !pairPipeline &&
            kind != AttentionProjectionKind::Value &&
            projectionHeadBlocks == 4 &&
            outputGroup * 4 + 3 < projectionOutputBlocks &&
            rawHalvesShareQueues;
        llvm::SmallVector<int64_t, 64> firstRawWriteCycle[2];
        llvm::SmallVector<int64_t, 64> firstRawWriteAddress[2];
        for (int64_t hemisphere = 0;
             hemisphere < target_.memory().hemispheres; ++hemisphere) {
          firstRawWriteCycle[hemisphere].assign(
              target_.memory().slices_per_hemisphere, -1);
          firstRawWriteAddress[hemisphere].assign(
              target_.memory().slices_per_hemisphere, -1);
        }
        for (int64_t half = firstHalf; half < lastHalf; ++half) {
          if (reuseAccumulatorWindow && half != 0)
            phaseStart = std::max(phaseStart, rawWriteEnd + target_.throughput().tile_rows);
          int64_t nextWeightDomain = 0;
          int64_t nextActivationDomain = 0;
          int64_t nextComputeDomain = 0;
          for (int64_t reductionBlock = 0; reductionBlock < hiddenBlocks;
               ++reductionBlock) {
            const bool finalReduction = reductionBlock + 1 == hiddenBlocks;
            // Once a half starts underneath the preceding output group's RoPE
            // pipeline, keep the whole reduction domain on the disjoint MXM
            // activation stream pair.  MEM reads select between the two
            // activation-region staging copies below; MXM issue remains one
            // continuous reduction domain.
            const bool overlapsRopeProducts =
                projectionCanOverlap && phaseStart < postprocessReady;
            const int64_t activationStreamBase =
                overlapsRopeProducts
                    ? (secondaryActivationOverlap &&
                               kind != AttentionProjectionKind::Query
                           ? 16
                           : overlapActivationStreamBase)
                    : 0;
            const int64_t weightBuffer =
                projectionBlock % selectedWeightBuffers;
            const int64_t dequantStart = phaseStart;
            int64_t weightDomainCount = 0;
            if (selectedWeightBuffers > 2) {
              weightDomainCount = 1;
              nextWeightDomain = reductionBlock + 1;
            } else if (reductionBlock == nextWeightDomain) {
              weightDomainCount = 1;
              while (reductionBlock + weightDomainCount < hiddenBlocks)
                ++weightDomainCount;
              nextWeightDomain = reductionBlock + weightDomainCount;
            }
            int64_t activationDomainCount = 0;
            if (reductionBlock == nextActivationDomain) {
              activationDomainCount = nextWeightDomain - reductionBlock;
              if (tokenBlocks > 1 && reductionBlock + 1 < hiddenBlocks &&
                  reductionBlock + activationDomainCount == hiddenBlocks)
                --activationDomainCount;
              activationDomainCount =
                  std::max<int64_t>(1, activationDomainCount);
              nextActivationDomain =
                  reductionBlock + activationDomainCount;
            }
            int64_t computeDomainCount = 0;
            if (reductionBlock == nextComputeDomain) {
              computeDomainCount = nextWeightDomain - reductionBlock;
              if (selectedWeightBuffers > 2)
                computeDomainCount = 1;
              if (tokenBlocks > 1 && reductionBlock + 1 < hiddenBlocks &&
                  reductionBlock + computeDomainCount == hiddenBlocks)
                --computeDomainCount;
              computeDomainCount =
                  std::max<int64_t>(1, computeDomainCount);
              nextComputeDomain = reductionBlock + computeDomainCount;
            }
            for (int64_t hemisphere = 0;
                 hemisphere < target_.memory().hemispheres; ++hemisphere) {
              const int64_t outputBlock =
                  outputGroup * 4 + hemisphere * 2 + half;
              if (outputBlock >= projectionOutputBlocks)
                continue;
              const auto selectedWeightSlices =
                  layout.weightSlices(kind, outputBlock);
              if (weightDomainCount != 0) {
                for (int64_t stream = 0; stream < 8; ++stream) {
                  const int64_t slice = selectedWeightSlices[stream];
                  const int64_t readCycle =
                      dequantStart - weightReadLatency(slice) + (columnLoad ? stream : 0);
                  const PendingWeightReadDomain current{
                      true,
                      readCycle,
                      hemisphere * target_.memory().slices_per_hemisphere +
                          slice,
                      layout.weightAddress(kind, outputBlock, reductionBlock,
                                           half, 0),
                      weightStreamBase + (columnLoad ? 0 : stream),
                      functionArgumentIndex(projectionValues[projection]),
                      layout.weightBank(kind, outputBlock),
                      layout.weightPage(kind, outputBlock)};
                  const bool weightReadsEmitted = tritonTile || mergeProjectionWeightReads;
                  if (!weightReadsEmitted) {
                    auto &pending = pendingWeightReads[static_cast<std::size_t>(
                        hemisphere * 8 + stream)];
                    const bool completeReductionDomain =
                        reductionBlock == 0 &&
                        weightDomainCount == hiddenBlocks;
                    if (half == 0 && completeReductionDomain) {
                      // Keep the first complete half as an operator-domain
                      // coordinate.  If the second half has the same physical
                      // queue/stream/page/bank placement, both halves become
                      // the group dimension of one read domain instruction.
                      pending = current;
                    } else {
                      const int64_t groupInterval =
                          readCycle - pending.cycle;
                      const int64_t groupAddressStride =
                          current.address - pending.address;
                      const int64_t innerDomainLastOffset =
                          (hiddenBlocks - 1) * projectionReductionInterval + (columnLoad ? (weightReadRows - 1) * 8 : weightReadRows - 1);
                      const bool pairCompleteHalves =
                          half == 1 && completeReductionDomain && pending.valid &&
                          current.queue == pending.queue &&
                          current.packedStream == pending.packedStream &&
                          current.addressBinding == pending.addressBinding &&
                          current.bank == pending.bank &&
                          current.weightPage == pending.weightPage &&
                          groupAddressStride == projectionWeightSlotRows &&
                          groupInterval > innerDomainLastOffset;
                      if (pairCompleteHalves) {
                        emitWeightReadDomain(pending, 2, groupInterval,
                                             groupAddressStride);
                        pending.valid = false;
                      } else {
                        flushPendingWeightRead(pending);
                        emitMemDomain(
                            rewriter_, op_.getLoc(), current.cycle,
                            current.queue, "read", current.address + (columnLoad ? weightReadRows - 1 : 0),
                            current.packedStream, weightReadRows, columnLoad ? 8 : 1, columnLoad ? -1 : 1, "sram",
                            current.addressBinding, weightDomainCount,
                            projectionReductionInterval,
                            projectionWeightReductionRows, 1, 1, 0,
                            current.bank,
                            current.weightPage);
                      }
                    }
                  }
                }
                if (localDequant &&
                    (!mergeProjectionMxm ||
                     (outputGroup == 0 && half == 0)))
                  emitMxmDequantDomain(
                      rewriter_, op_.getLoc(), dequantStart, hemisphere,
                      projectionScales[projection], weightLoadCycles, 1, weightDomainCount,
                      projectionReductionInterval,
                      mergeProjectionMxm ? projectionGroups * 2 : 1,
                      mergeProjectionMxm
                          ? hiddenBlocks * projectionReductionInterval
                          : 1,
                      functionArgumentIndex(projectionValues[projection]));
              }
              if (!localDequant)
                emitDequant(dequantStart, hemisphere, 0,
                            projectionValues[projection],
                            projectionScales[projection], weightLoadCycles);
              if ((weightDomainCount != 0 ||
                   selectedWeightBuffers > 2) &&
                  (!mergeProjectionMxm ||
                   (outputGroup == 0 && half == 0))) {
                const int64_t loadGroupCount =
                    selectedWeightBuffers > 2
                        ? 1
                        : weightDomainCount;
                MxmDomain loadDomain;
                loadDomain.wave_count = weightLoadCycles;
                loadDomain.wave_interval = 1;
                loadDomain.wave_weight_column_stride = columnLoad ? 1 : -1;
                loadDomain.group_count = loadGroupCount;
                loadDomain.group_interval = projectionReductionInterval;
                if (loadGroupCount > 1 &&
                    selectedWeightBuffers == 2)
                  loadDomain.weight_buffer_mode = "toggle_dim2";
                if (mergeProjectionMxm) {
                  const projection_detail::ProjectionGemmSchedule gemm{
                      projectionRows, hiddenBlocks, projectionGroups * 2,
                      projectionReductionInterval,
                      hiddenBlocks * projectionReductionInterval};
                  gemm.emitLoad(rewriter_, op_.getLoc(), dequantStart + loadToIw,
                      {hemisphere, weightBuffer, 0, 0, 0, dataFormat},
                      weightLoadCycles, columnLoad,
                      localDequant ? "int8_dequant_bf16" : llvm::StringRef{},
                      localDequant ? weightStreamBase : -1);
                } else {
                  emitMxmDomain(
                      rewriter_, op_.getLoc(), dequantStart + loadToIw,
                      hemisphere, "iw", weightBuffer, columnLoad ? 0 : weightLoadCycles - 1, 0, 0, 0, 1, "stream",
                      true, columnLoad ? "vector" : "block", 0, dataFormat,
                      localDequant ? "int8_dequant_bf16" : llvm::StringRef{},
                      llvm::StringRef{}, loadDomain,
                      localDequant ? weightStreamBase : -1);
                }
              }
            }

            const int64_t firstCompute = dequantStart + weightLoadCycles + loadToIw;
            struct ActivationReadSegment {
              int64_t begin;
              int64_t count;
              bool pong;
            };
            llvm::SmallVector<ActivationReadSegment, 8>
                activationReadSegments;
            if (activationDomainCount != 0 && overlapsRopeProducts) {
              const auto pairIsFree =
                  [&](llvm::ArrayRef<int64_t> slices, int64_t bank,
                      int64_t consumeCycle) {
                    for (int64_t candidateHemisphere = 0;
                         candidateHemisphere < target_.memory().hemispheres;
                         ++candidateHemisphere) {
                      for (int64_t byte = 0; byte < 2; ++byte) {
                        const int64_t slice = slices[byte];
                        const int64_t issueCycle =
                            consumeCycle -
                            *target_.transport_latency(
                                target::StreamEndpoint::Mem,
                                target::StreamEndpoint::MxmActivation,
                                target::StreamDirection::East, slice);
                        if (llvm::any_of(
                                previousRopeMemUses,
                                [&](const MemIcuInterval &use) {
                                  return use.hemisphere == candidateHemisphere &&
                                         use.slice == slice &&
                                         use.bank == bank &&
                                         issueCycle >= use.begin &&
                                         issueCycle < use.end;
                                }))
                          return false;
                      }
                    }
                    return true;
                  };
              const int64_t flattenedRows =
                  activationDomainCount * projectionReductionInterval;
              for (int64_t flat = 0; flat < flattenedRows; ++flat) {
                const int64_t consumeCycle = firstCompute + flat;
                const bool primaryFree = pairIsFree(
                    inputStagingSlices, inputStagingBank, consumeCycle);
                const bool pongFree = pairIsFree(
                    inputStagingPongSlices, inputStagingPongBank,
                    consumeCycle);
                if (!primaryFree && !pongFree) {
                  op_.emitError(
                      "RoPE overlap has no conflict-free activation staging "
                      "copy for a continuous MXM reduction");
                  return -1;
                }
                const bool usePong = !primaryFree;
                if (activationReadSegments.empty() ||
                    activationReadSegments.back().pong != usePong) {
                  activationReadSegments.push_back({flat, 1, usePong});
                } else {
                  ++activationReadSegments.back().count;
                }
              }
            }
            const int64_t computeSpacing =
                finalReduction
                    ? tile + target_.throughput().accumulator_to_vxm_latency +
                          activationLatency + 16
                    : conservativeComputeSpacing;
            for (int64_t tokenBlock = 0; tokenBlock < tokenBlocks;
                 ++tokenBlock) {
              const int64_t computeCycle =
                  firstCompute + tokenBlock * computeSpacing;
              for (int64_t hemisphere = 0;
                   hemisphere < target_.memory().hemispheres; ++hemisphere) {
                const int64_t outputBlock =
                    outputGroup * 4 + hemisphere * 2 + half;
                if (outputBlock >= projectionOutputBlocks)
                  continue;
                const int64_t head = outputBlock / projectionHeadBlocks;
                const int64_t headBlock = outputBlock % projectionHeadBlocks;
                if (tokenBlock == 0 && activationDomainCount != 0 &&
                    !mergeProjectionActivationReads) {
                  if (directProjectionInput) {
                    const int64_t lanes = target_.throughput().mxm_block_rows;
                    // Value bias is consumed between token-tile activation
                    // reads on these same bank-0 ICUs. End the final-K domain
                    // at each token tile; an ICU cannot pause it for the bias.
                    const bool splitForValueBias = projectionBias
                        && kind == AttentionProjectionKind::Value && finalReduction;
                    for (int64_t block = 0; block < (splitForValueBias ? tokenBlocks : 1); ++block)
                    for (int64_t lane = 0; lane < std::min(lanes, projectionRows); ++lane)
                      for (int64_t byte = 0; byte < 2; ++byte) {
                        const int64_t slice = inputSlices[2 * lane + byte];
                        const int64_t latency = *target_.transport_latency(
                            target::StreamEndpoint::Mem,
                            target::StreamEndpoint::MxmActivation,
                            target::StreamDirection::East, slice);
                        emitMemDomain(rewriter_, op_.getLoc(),
                            firstCompute + block * computeSpacing + lane - latency,
                            hemisphere * target_.memory().slices_per_hemisphere + slice,
                            "read", inputBase + (reductionBlock + block * hiddenBlocks) * target_.throughput().tile_rows,
                            activationStreamBase + byte,
                            (projectionRows - lane + lanes - 1) / lanes, lanes, 1,
                            "sram", -1, splitForValueBias ? 1 : tokenBlocks, computeSpacing,
                            hiddenBlocks * target_.throughput().tile_rows,
                            activationDomainCount, projectionReductionInterval,
                            target_.throughput().tile_rows, inputBank);
                      }
                  } else if (overlapsRopeProducts) {
                    for (const ActivationReadSegment &segment :
                         activationReadSegments) {
                      const auto &slices = segment.pong
                                               ? inputStagingPongSlices
                                               : inputStagingSlices;
                      const int64_t bank = segment.pong
                                               ? inputStagingPongBank
                                               : inputStagingBank;
                      const int64_t base = segment.pong
                                               ? placementBase(
                                                     inputStagingPongPlacement)
                                               : placementBase(
                                                     inputStagingPlacement);
                      for (int64_t byte = 0; byte < 2; ++byte) {
                        const int64_t slice = slices[byte];
                        const int64_t readToActivation =
                            *target_.transport_latency(
                                target::StreamEndpoint::Mem,
                                target::StreamEndpoint::MxmActivation,
                                target::StreamDirection::East, slice);
                        emitMemDomain(
                            rewriter_, op_.getLoc(),
                            firstCompute + segment.begin - readToActivation,
                            hemisphere *
                                    target_.memory().slices_per_hemisphere +
                                slice,
                            "read",
                            base + layout.activationAddress(reductionBlock, 0) +
                                segment.begin,
                            activationStreamBase + byte, segment.count, 1, 1,
                            "sram", -1, 1, 1, 0, 1, 1, 0, bank);
                      }
                    }
                  } else {
                    const int64_t inputAddress =
                        layout.activationAddress(reductionBlock, 0) +
                        (inputDistributed16
                             ? placementBase(inputStagingPlacement)
                             : inputBase);
                    for (int64_t byte = 0;
                         byte < ((inputDistributed16 || inputPairPlanar) ? 2 : 4); ++byte) {
                      const int64_t slice = projectionActivationSlices[byte];
                      const int64_t readToActivation =
                          *target_.transport_latency(
                              target::StreamEndpoint::Mem,
                              target::StreamEndpoint::MxmActivation,
                              target::StreamDirection::East, slice);
                      emitMemDomain(
                          rewriter_, op_.getLoc(),
                          firstCompute - readToActivation,
                          hemisphere *
                                  target_.memory().slices_per_hemisphere +
                              slice,
                          "read", inputAddress, activationStreamBase + byte,
                          projectionRows, 1, 1, "sram", -1, tokenBlocks,
                          computeSpacing,
                          tile, activationDomainCount,
                          projectionReductionInterval,
                          op_.getSeqLen(), projectionActivationBank);
                    }
                  }
                }
                const bool computeDomainIncludesFinal =
                    computeDomainCount != 0 &&
                    reductionBlock + computeDomainCount == hiddenBlocks;
                const int64_t resultStreamBase =
                    computeDomainIncludesFinal && hemisphere == 1 &&
                            ((directRopeCapable &&
                              kind != AttentionProjectionKind::Value) ||
                             (kind == AttentionProjectionKind::Value &&
                              projectionBias))
                        ? target_.streams().streams_per_direction / 2
                        : 0;
                if (tokenBlock == 0 && computeDomainCount != 0 &&
                    (!mergeProjectionMxm ||
                     (outputGroup == 0 && half == 0))) {
                  const bool terminalDomain =
                      computeDomainIncludesFinal && computeDomainCount > 1;
                  MxmDomain computeDomain;
                  computeDomain.repeat_count = projectionRows;
                  computeDomain.repeat_accumulator_address_stride = 0;
                  computeDomain.wave_count = tokenBlocks;
                  computeDomain.wave_interval = computeSpacing;
                  computeDomain.wave_accumulator_address_stride = tile;
                  computeDomain.group_count = computeDomainCount;
                  computeDomain.group_interval = projectionReductionInterval;
                  if (computeDomainCount > 1 &&
                      selectedWeightBuffers == 2)
                    computeDomain.weight_buffer_mode = "toggle_dim2";
                  if (terminalDomain) {
                    computeDomain.terminal_dimension = 2;
                    computeDomain.terminal_accumulator_destination = "stream";
                    computeDomain.terminal_accumulator_clear = true;
                    computeDomain.terminal_accumulator_output_format =
                        dataFormat;
                  }
                  const bool finalOnly =
                      computeDomainIncludesFinal && computeDomainCount == 1;
                  if (mergeProjectionMxm) {
                    const projection_detail::ProjectionGemmSchedule gemm{
                        projectionRows, hiddenBlocks, projectionGroups * 2,
                        projectionReductionInterval,
                        hiddenBlocks * projectionReductionInterval};
                    gemm.emitCompute(rewriter_, op_.getLoc(), firstCompute,
                        {hemisphere, weightBuffer, activationStreamBase,
                         resultStreamBase, half * accumulatorHalfStride, dataFormat},
                        finalOnly);
                  } else {
                    emitMxmDomain(
                        rewriter_, op_.getLoc(), firstCompute, hemisphere,
                        "compute", weightBuffer, 0, activationStreamBase,
                        resultStreamBase, half * accumulatorHalfStride, 1,
                        finalOnly ? "stream" : "sram", finalOnly, "block",
                        0, dataFormat, llvm::StringRef{},
                        finalOnly ? dataFormat : "fp32", computeDomain);
                  }
                }
                if (!finalReduction)
                  continue;

                // On the bias-free Qwen2.5 path the final MXM reduction feeds
                // RoPE directly.  The table reads and the Q/K writes are
                // affine in the token coordinates, so form their MEM domains
                // here instead of emitting one schedule op per token and
                // relying on a later grouping pass.
                if (directRopeCapable &&
                    kind != AttentionProjectionKind::Value) {
                  if (hemisphere != 0)
                    continue;

                  const int64_t firstVxmInput =
                      computeCycle +
                      target_.throughput().accumulator_to_vxm_latency;
                  const int64_t configCycle = firstVxmInput - 1;
                  emitVxmConfigured(
                      rewriter_, op_.getLoc(), projectionValues[projection],
                      configCycle, 0, "multiply", streamKind, 32, 0.0f,
                      streamKind, 40, 0.0f, "fp32", -1, "east", "east", -1,
                      8, projectionRows, 1, "east", "east");
                  emitVxmConfigured(
                      rewriter_, op_.getLoc(), projectionValues[projection],
                      configCycle, 1, "multiply", streamKind, 32, 0.0f,
                      streamKind, 42, 0.0f, "fp32", -1, "east", "east", -1,
                      8, projectionRows, 1, "west", "east");
                  emitVxmConfigured(
                      rewriter_, op_.getLoc(), projectionValues[projection],
                      configCycle, 2, "subtract", "alu", 0, 0.0f,
                      "alu", 1, 0.0f, dataFormat, 0, "east", "east", -1,
                      8, projectionRows, 1);
                  emitVxmConfigured(
                      rewriter_, op_.getLoc(), projectionValues[projection],
                      configCycle, 3, "multiply", streamKind, 32, 0.0f,
                      streamKind, 40, 0.0f, "fp32", -1, "east", "east", -1,
                      8, projectionRows, 1, "west", "east");
                  emitVxmConfigured(
                      rewriter_, op_.getLoc(), projectionValues[projection],
                      configCycle, 4, "multiply", streamKind, 32, 0.0f,
                      streamKind, 42, 0.0f, "fp32", -1, "east", "east", -1,
                      8, projectionRows, 1, "east", "east");
                  emitVxmConfigured(
                      rewriter_, op_.getLoc(), projectionValues[projection],
                      configCycle, 5, "add", "alu", 3, 0.0f,
                      "alu", 4, 0.0f, dataFormat, 2, "east", "east", -1,
                      8, projectionRows, 1);

                  const bool useMirrorTable =
                      kind == AttentionProjectionKind::Key;
                  const auto ropeSlices = useMirrorTable
                                              ? layout.ropeMirrorSlices()
                                              : layout.ropeSlices();
                  const int64_t directRopeBank =
                      useMirrorTable ? layout.ropeMirrorBank()
                                     : layout.ropeBank();
                  for (int64_t byte = 0; byte < 2; ++byte) {
                    const int64_t cosineSlice = ropeSlices[byte];
                    emitMemDomain(
                        rewriter_, op_.getLoc(),
                        firstVxmInput - vxmInputReadLatency(cosineSlice),
                        cosineSlice, "read",
                        useMirrorTable
                            ? layout.ropeMirrorAddress(
                                  op_.getPositionOffset() + tokenBlock * tile,
                                  half)
                            : layout.ropeAddress(
                                  op_.getPositionOffset() + tokenBlock * tile,
                                  half),
                        40 + byte, projectionRows, 1, 1, "sram", -1, 1, 1,
                        0, 1, 1, 0,
                        directRopeBank);
                    const int64_t sineSlice = ropeSlices[2 + byte];
                    emitMemDomain(
                        rewriter_, op_.getLoc(),
                        firstVxmInput - vxmInputReadLatency(sineSlice),
                        sineSlice, "read",
                        useMirrorTable
                            ? layout.ropeMirrorAddress(
                                  op_.getPositionOffset() + tokenBlock * tile,
                                  half)
                            : layout.ropeAddress(
                                  op_.getPositionOffset() + tokenBlock * tile,
                                  half),
                        42 + byte, projectionRows, 1, 1, "sram", -1, 1, 1,
                        0, 1, 1, 0,
                        directRopeBank);
                  }

                  const int64_t blocks[] = {half, half + 2};
                  const int64_t validTokens =
                      validTokensInBlock(tokenBlock);
                  if (validTokens == 0)
                    continue;
                  for (int64_t outputHalf = 0; outputHalf < 2;
                       ++outputHalf) {
                    const int64_t reduction = blocks[outputHalf];
                    for (int64_t byte = 0; byte < 2; ++byte) {
                      if (kind == AttentionProjectionKind::Query) {
                        for (int64_t tokenLane = 0;
                             tokenLane < target_.throughput().mxm_block_rows;
                             ++tokenLane) {
                          const int64_t slice =
                              layout.queryIwSlices(reduction)
                                  [2 * tokenLane + byte];
                          const int64_t latency =
                              target_
                                  .transport_latency(
                                      target::StreamEndpoint::VxmResult,
                                      target::StreamEndpoint::Mem,
                                      target::StreamDirection::East, slice)
                                  .value_or(readLatency(slice));
                          const int64_t cycle =
                              firstVxmInput + 3 + tokenLane + latency;
                          for (int64_t destination = 0;
                               destination < target_.memory().hemispheres;
                               ++destination) {
                            const int64_t source = 1 - destination;
                            emitMemDomain(
                                rewriter_, op_.getLoc(), cycle,
                                destination *
                                        target_.memory().slices_per_hemisphere +
                                    slice,
                                "write",
                                layout.queryIwAddress(
                                    head, reduction, tokenBlock, 0),
                                source * 8 + outputHalf * 2 + byte,
                                target_.throughput().tile_rows,
                                target_.throughput().mxm_block_rows, 1,
                                "sram", -1, 1, 1, 0, 1, 1, 0,
                                layout.queryIwBank(reduction));
                          }
                          rawWriteEnd = std::max(
                              rawWriteEnd,
                              cycle +
                                  (target_.throughput().tile_rows - 1) *
                                      target_.throughput().mxm_block_rows +
                                  1);
                        }
                      } else {
                        const int64_t slice =
                            layout.keySlices(reduction)[byte];
                        const int64_t latency =
                            target_
                                .transport_latency(
                                    target::StreamEndpoint::VxmResult,
                                    target::StreamEndpoint::Mem,
                                    target::StreamDirection::East, slice)
                                .value_or(readLatency(slice));
                        const int64_t cycle = firstVxmInput + 3 + latency;
                        for (int64_t destination = 0;
                             destination < target_.memory().hemispheres;
                             ++destination) {
                          const int64_t source = 1 - destination;
                          emitMemDomain(
                              rewriter_, op_.getLoc(), cycle,
                              destination *
                                      target_.memory().slices_per_hemisphere +
                                  slice,
                              "write",
                              layout.keyAddress(
                                  head, reduction,
                                  cacheTokenBlock + tokenBlock),
                              source * 8 + outputHalf * 2 + byte,
                              validTokens, 1, 1, "sram", -1, 1, 1, 0, 1, 1, 0,
                              layout.keyBank(reduction));
                        }
                        rawWriteEnd =
                            std::max(rawWriteEnd, cycle + tile);
                      }
                    }
                  }
                  continue;
                }

                // A decode/tail block only issues projectionRows MXM rows.
                // Schedule writeback for exactly those rows: padding the MEM
                // domain to a full tile would make later slice queues consume
                // result slots that the MXM never produces.
                const int64_t validProjectionRows =
                    validTokensInBlock(tokenBlock);
                for (int64_t offset = 0; offset < validProjectionRows;
                     ++offset) {
                  const int64_t token = tokenBlock * tile + offset;
                  // One physical MEM queue owns one token lane modulo eight.
                  // Its repeated starts cover only the rows present for that
                  // lane in this (possibly partial) token block.
                  const int64_t packedRowCount =
                      (validProjectionRows - (offset % 8) + 7) / 8;
                  const int64_t resultCycle =
                      computeCycle + target_.mxm_first_result_latency() +
                      offset;
                  if (kind != AttentionProjectionKind::Value) {
                    const int64_t packedStream = (token % 8) * 2;
                    const int64_t row = (token % tile) / 8;
                    for (int64_t byte = 0; byte < 2; ++byte) {
                      const int64_t slice = stagingSliceFor(headBlock,
                          layout.ropeStagingSlices()
                              [(packedStream + byte +
                                (serialQueryProductsFirst ? 0
                                                          : 2 * headBlock)) %
                               16]);
                      const int64_t latency = *target_.transport_latency(
                          target::StreamEndpoint::MxmResult,
                          target::StreamEndpoint::Mem,
                          target::StreamDirection::West, slice);
                      if (tokenBlock == 0 && row == 0) {
                        const int64_t cycle = resultCycle + latency;
                        const int64_t address = stagingAddressFor(
                            headBlock, stagingRow(head, headBlock));
                        if (qWriteRead2D) {
                          auto &pending = pendingQWriteRead[hemisphere][slice];
                          pending.writeCycle[half] = cycle;
                          pending.writeAddress[half] = address;
                          pending.writeStream[half] = 32 + byte;
                        } else if (rawQkHalfDomain && half == 0) {
                          firstRawWriteCycle[hemisphere][slice] = cycle;
                          firstRawWriteAddress[hemisphere][slice] = address;
                        } else {
                          const bool pairHalves =
                              rawQkHalfDomain &&
                              firstRawWriteCycle[hemisphere][slice] >= 0;
                          const int64_t domainCycle = pairHalves
                              ? firstRawWriteCycle[hemisphere][slice]
                              : cycle;
                          const int64_t domainAddress = pairHalves
                              ? firstRawWriteAddress[hemisphere][slice]
                              : address;
                          const bool mergeWholeProjection =
                              mergeProjectionMxm && pairHalves;
                          const int64_t nextGroupAddress =
                              mergeWholeProjection
                                  ? stagingAddressFor(headBlock - 1,
                                        stagingRow(head + 1, headBlock - 1))
                                  : domainAddress;
                          if (!mergeWholeProjection || outputGroup == 0) {
                            // The two output halves form dimension 1; all
                            // heads form dimension 2. Each physical queue
                            // keeps its own half timing and address offset.
                            emitMemDomain(
                                rewriter_, op_.getLoc(), domainCycle,
                                hemisphere *
                                        target_.memory().slices_per_hemisphere +
                                    slice,
                                "write", domainAddress, 32 + byte,
                                packedRowCount, 8, 1,
                                "sram", -1,
                                mergeWholeProjection ? 2 : tokenBlocks,
                                mergeWholeProjection ? cycle - domainCycle
                                                     : computeSpacing,
                                mergeWholeProjection ? address - domainAddress
                                                     : tile,
                                mergeWholeProjection
                                    ? projectionGroups
                                    : (pairHalves ? 2 : 1),
                                mergeWholeProjection
                                    ? 2 * hiddenBlocks *
                                          projectionReductionInterval
                                    : (pairHalves ? cycle - domainCycle : 1),
                                mergeWholeProjection
                                    ? nextGroupAddress - domainAddress
                                    : (pairHalves ? address - domainAddress
                                                  : 0),
                                stagingBankFor(headBlock, hemisphere));
                          }
                        }
                        rawWriteEnd = std::max(
                            rawWriteEnd,
                            cycle + (packedRowCount - 1) * 8 +
                                (tokenBlocks - 1) * computeSpacing + 1);
                      }
                    }
                  } else {
                    const int64_t packedStream = (token % 8) * 2;
                    const int64_t row = (token % tile) / 8;
                    const auto slices = layout.valuePackSlices(headBlock);
                    if (projectionBias) {
                      const int64_t vxmInputCycle =
                          computeCycle +
                          target_.throughput().accumulator_to_vxm_latency +
                          offset;
                      if (offset == 0 && hemisphere == 0) {
                        emitVxmConfigured(rewriter_, op_.getLoc(), projectionBias,
                            vxmInputCycle - 1, 0, "add", streamKind, 32, 0,
                            streamKind, 34, 0, "fp32", -1, "east", "west", -1,
                            8, projectionRows, 1);
                        // The depth-8 tail uses E6/E14, clear of the E0/E2
                        // activation streams that remain live during projection.
                        for (int64_t stage = 1; stage < 8; ++stage)
                          emitVxmConfigured(rewriter_, op_.getLoc(), projectionBias,
                              vxmInputCycle - 1, stage, "pass", "previous", 0, 0,
                              "immediate", 0, 0, stage == 7 ? dataFormat : "fp32",
                              stage == 7 ? 6 : -1, "east", "west", -1,
                              8, projectionRows, 1);
                      }
                      const int64_t pair = (outputBlock / 2) % biasPairs;
                      for (int64_t byte = 0; byte < 2; ++byte) {
                        const int64_t slice = biasSlices[2 * pair + byte];
                        const bool mergeValueBias =
                            kind == AttentionProjectionKind::Value &&
                            mergeProjectionMxm && tokenBlocks == 1 &&
                            target_.uses_dedicated_slice_roles() &&
                            projectionOutputBlocks == projectionGroups * 4 &&
                            biasAddress(outputGroup * 4 + hemisphere * 2 + 1) -
                                    biasAddress(outputGroup * 4 +
                                                hemisphere * 2) ==
                                1 &&
                            biasAddress(outputGroup * 4 + hemisphere * 2 + 4) -
                                    biasAddress(outputGroup * 4 +
                                                hemisphere * 2) ==
                                2;
                        if (offset == 0 && (directProjectionInput || tokenBlock == 0) &&
                            (!mergeValueBias ||
                             (outputGroup == 0 && half == 0)))
                          emitMemDomain(
                              rewriter_, op_.getLoc(),
                              vxmInputCycle - vxmInputReadLatency(slice),
                              hemisphere *
                                      target_.memory().slices_per_hemisphere +
                                  slice,
                              "read", biasAddress(outputBlock),
                              34 + hemisphere * 16 + byte, projectionRows, 1,
                              0, "sram",
                              functionArgumentIndex(projectionBias),
                              directProjectionInput ? 1 : tokenBlocks, computeSpacing, 0,
                              mergeValueBias ? projectionGroups * 2 : 1,
                              mergeValueBias
                                  ? hiddenBlocks * projectionReductionInterval
                                  : 1,
                              mergeValueBias ? 1 : 0,
                              biasBank);
                      }
                      // Depth-8 emits on E6/E14, away from live activation
                      // streams. Eight one-cycle stages give latency seven
                      // relative to the input-issue cycle.
                      const int64_t valueTurnaroundLatency = 7;
                      // Bias and MXM data must enter on the same cycle. SR
                      // forwarding does not retain an early bias vector.
                      const int64_t outputCycle =
                          vxmInputCycle + valueTurnaroundLatency;
                      const int64_t outputStream =
                          hemisphere * 8 + 6;
                      for (int64_t byte = 0; byte < 2; ++byte) {
                        const int64_t slice = slices[packedStream + byte];
                        const int64_t latency =
                            target_
                                .transport_latency(
                                    target::StreamEndpoint::VxmResult,
                                    target::StreamEndpoint::Mem,
                                    target::StreamDirection::East, slice)
                                .value_or(readLatency(slice));
                        if (tokenBlock == 0 && row == 0) {
                          const int64_t cycle = outputCycle + latency;
                          if (!mergeProjectionMxm ||
                              (outputGroup == 0 && half == 0))
                            emitMemDomain(
                                rewriter_, op_.getLoc(), cycle,
                                (1 - hemisphere) *
                                        target_.memory()
                                            .slices_per_hemisphere +
                                    slice,
                                "write",
                                layout.valuePackAddress(
                                    head, headBlock, cacheTokenBlock, 0),
                                outputStream + byte,
                                packedRowCount, 8, 1,
                                "sram", -1,
                                mergeProjectionMxm ? 1 : tokenBlocks,
                                mergeProjectionMxm ? 1 : computeSpacing,
                                mergeProjectionMxm ? 0 : target_.throughput().tile_rows,
                                mergeProjectionMxm ? projectionGroups * 2 : 1,
                                mergeProjectionMxm
                                    ? hiddenBlocks * projectionReductionInterval
                                    : 1,
                                0, placementBank("value"), -1, -1,
                                mergeProjectionMxm ? 2 : 1,
                                mergeProjectionMxm
                                    ? layout.valuePackAddress(
                                          head, headBlock + 1,
                                          cacheTokenBlock, 0) -
                                          layout.valuePackAddress(
                                              head, headBlock,
                                              cacheTokenBlock, 0)
                                    : 0,
                                mergeProjectionMxm
                                    ? layout.valuePackAddress(
                                          (outputBlock + 4) / projectionHeadBlocks,
                                        (outputBlock + 4) % projectionHeadBlocks,
                                          cacheTokenBlock, 0) -
                                          layout.valuePackAddress(
                                              head, headBlock,
                                              cacheTokenBlock, 0)
                                    : inputBase);
                          rawWriteEnd = std::max(
                              rawWriteEnd,
                              cycle +
                                  (packedRowCount - 1) * 8 +
                                  (tokenBlocks - 1) * computeSpacing + 1);
                        }
                      }
                      continue;
                    }
                    for (int64_t byte = 0; byte < 2; ++byte) {
                      const int64_t slice = slices[packedStream + byte];
                      const int64_t latency = *target_.transport_latency(
                          target::StreamEndpoint::MxmResult,
                          target::StreamEndpoint::Mem,
                          target::StreamDirection::West, slice);
                      if (tokenBlock == 0 && row == 0) {
                        const int64_t cycle = resultCycle + latency;
                        if (!mergeProjectionMxm ||
                            (outputGroup == 0 && half == 0))
                          emitMemDomain(
                              rewriter_, op_.getLoc(), cycle,
                              hemisphere *
                                      target_.memory().slices_per_hemisphere +
                                  slice,
                              "write",
                              layout.valuePackAddress(
                                  head, headBlock, cacheTokenBlock, 0),
                              32 + byte, packedRowCount, 8, 1,
                              "sram", -1,
                              mergeProjectionMxm ? 1 : tokenBlocks,
                              mergeProjectionMxm ? 1 : computeSpacing,
                              mergeProjectionMxm ? 0 : target_.throughput().tile_rows,
                              mergeProjectionMxm ? projectionGroups * 2 : 1,
                              mergeProjectionMxm
                                  ? hiddenBlocks * projectionReductionInterval
                                  : 1,
                              0, placementBank("value"), -1, -1,
                              mergeProjectionMxm ? 2 : 1,
                              mergeProjectionMxm
                                  ? layout.valuePackAddress(
                                        head, headBlock + 1,
                                        cacheTokenBlock, 0) -
                                        layout.valuePackAddress(
                                            head, headBlock,
                                            cacheTokenBlock, 0)
                                  : 0,
                              mergeProjectionMxm
                                  ? layout.valuePackAddress(
                                        (outputBlock + 4) / projectionHeadBlocks,
                                        (outputBlock + 4) % projectionHeadBlocks,
                                        cacheTokenBlock, 0) -
                                        layout.valuePackAddress(
                                            head, headBlock,
                                            cacheTokenBlock, 0)
                                  : 0);
                        rawWriteEnd = std::max(
                            rawWriteEnd,
                            cycle + (packedRowCount - 1) * 8 +
                                (tokenBlocks - 1) * computeSpacing + 1);
                      }
                    }
                  }
                }
              }
            }
            // Double-buffer the next weight tile under the current 32-row
            // compute window. The next compute starts exactly when the last
            // issued row retires; result transport is tracked independently
            // by rawWriteEnd and may overlap a different accumulator window.
            const int64_t lastCompute = firstCompute
                + (tokenBlocks - 1) * computeSpacing;
            phaseStart = serialWeightBuffer
                ? dequantStart+projectionReductionInterval
                : lastCompute+projectionIssueInterval-(weightLoadCycles+loadToIw);
            ++projectionBlock;
          }
          if (serialValueBiasGroups && half == 0)
            phaseStart = std::max(phaseStart, rawWriteEnd + 1);
        }
        for (PendingWeightReadDomain &domain : pendingWeightReads)
          flushPendingWeightRead(domain);
        }

        if (deferPostprocess && emitProjectionPass) {
          deferredRawWriteEnds[outputGroup] = rawWriteEnd;
          if (serialValueBiasGroups)
            phaseStart = std::max(phaseStart, rawWriteEnd + 1);
          continue;
        }
        if (reuseCoefficients && outputGroup % 2 == 0)
          continue;

        const auto &memory = target_.memory();
        const int64_t blockRows = target_.throughput().mxm_block_rows;
        const int64_t tileRows = target_.throughput().tile_rows;
        // Tokens are striped over blockRows lanes, with consecutive rows of
        // one lane separated by blockRows logical tokens.  A decode tail must
        // describe only the populated lane/row rectangle; using the full
        // 8-lane x 4-row prefill tile makes MEM request results which VXM did
        // not produce.  The current decode contract is one token, so its
        // affine domain is exactly one lane by one row.
        const bool singletonRopeDomain =
            tokenBlocks == 1 && currentTokens == 1;
        const int64_t ropeLaneCount = singletonRopeDomain ? 1 : blockRows;
        const int64_t ropeRowsPerLane = singletonRopeDomain ? 1 : tileRows;
        // Replication must use the populated physical row extent too. In
        // decode each raw output block owns one staging row; copying the
        // padded four-row prefill extent overwrites subsequent raw blocks.
        const int64_t blockIssues = ropeRowsPerLane;
        const auto ropeTokenCycleOffset = [&](int64_t token) {
          const int64_t tokenBlock = token / tile;
          const int64_t tokenWithinBlock = token % tile;
          const int64_t tokenLane = tokenWithinBlock % blockRows;
          const int64_t row = tokenWithinBlock / blockRows;
          return tokenBlock * tile +
                 tokenLane * target_.throughput().tile_rows + row;
        };
        int64_t maxStagingReadLatency = 0;
        for (int64_t slice : layout.ropeStagingSlices())
          maxStagingReadLatency =
              std::max(maxStagingReadLatency, readLatency(slice));
        for (int64_t slice : alternateStagingSlices)
          maxStagingReadLatency =
              std::max(maxStagingReadLatency, readLatency(slice));
        int64_t firstOutputBlock = (outputGroup - static_cast<int64_t>(reuseCoefficients)) * 4;
        const int64_t lastOutputBlock =
            std::min<int64_t>(projectionOutputBlocks, (outputGroup + 1) * 4);

        if (kind == AttentionProjectionKind::Value) {
          int64_t copyCycle =
              std::max({phaseStart, postprocessReady,
                        rawWriteEnd + maxStagingReadLatency + 1});
          int64_t copyEnd = copyCycle;
          struct PendingValueCopy {
            int64_t cycle;
            int64_t queue;
            int64_t address;
            int64_t stream;
            int64_t bank;
            bool write;
          };
          llvm::SmallVector<PendingValueCopy, 64> pendingValueCopies;
          const bool mergeValueCopyPairs =
              tokenBlocks == 1 && projectionHeadBlocks == 4 &&
              memory.hemispheres == 2 &&
              lastOutputBlock - firstOutputBlock == 4;
          for (int64_t outputBlock = firstOutputBlock;
               outputBlock < lastOutputBlock; ++outputBlock) {
            const int64_t head = outputBlock / projectionHeadBlocks;
            const int64_t headBlock = outputBlock % projectionHeadBlocks;
            const int64_t sourceHemisphere = projectionBias
                ? 1 - (outputBlock % 4) / 2 : (outputBlock % 4) / 2;
            const int64_t destinationHemisphere = head % memory.hemispheres;
            if (sourceHemisphere == destinationHemisphere)
              continue;
            const auto slices = layout.valuePackSlices(headBlock);
            for (int64_t stream = 0; stream < 16; ++stream) {
              const int64_t slice = slices[stream];
              const int64_t address =
                  layout.valuePackAddress(
                      head, headBlock, cacheTokenBlock, 0);
              const int64_t readCycle = copyCycle - vxmInputReadLatency(slice);
              const int64_t readQueue =
                  sourceHemisphere * memory.slices_per_hemisphere + slice;
              const int64_t valueBank = layout.valuePackBank(headBlock);
              if (mergeValueCopyPairs)
                pendingValueCopies.push_back(
                    {readCycle, readQueue, address, 32 + stream,
                     valueBank, false});
              else
                emitMemDomain(rewriter_, op_.getLoc(), readCycle, readQueue,
                          "read", address, 32 + stream, blockIssues, 1, 1,
                          "sram", -1, tokenBlocks, blockIssues,
                          blockIssues, 1, 1, 0, valueBank);
              const int64_t latency =
                  target_
                      .transport_latency(
                          target::StreamEndpoint::VxmBridgeResult,
                          target::StreamEndpoint::Mem,
                          target::StreamDirection::East, slice)
                      .value_or(readLatency(slice));
              const int64_t writeCycle = copyCycle + latency;
              const int64_t writeQueue =
                  destinationHemisphere *
                      memory.slices_per_hemisphere +
                  slice;
              if (mergeValueCopyPairs)
                pendingValueCopies.push_back(
                    {writeCycle, writeQueue, address, stream,
                     valueBank, true});
              else
                emitMemDomain(rewriter_, op_.getLoc(), writeCycle, writeQueue,
                           "write", address, stream, blockIssues, 1, 1,
                          "sram", -1, tokenBlocks, blockIssues,
                          blockIssues, 1, 1, 0, valueBank);
              copyEnd = std::max(
                  copyEnd,
                  copyCycle + latency + tokenBlocks * blockIssues);
            }
            copyCycle += tokenBlocks * blockIssues;
            copyCycle =
                std::max(copyCycle, copyEnd + maxStagingReadLatency + 1);
          }
          if (mergeValueCopyPairs) {
            std::sort(pendingValueCopies.begin(), pendingValueCopies.end(),
                      [](const auto &a, const auto &b) {
                        return std::tie(a.queue, a.bank, a.write,
                                        a.stream, a.cycle) <
                               std::tie(b.queue, b.bank, b.write,
                                        b.stream, b.cycle);
                      });
            for (size_t first = 0; first < pendingValueCopies.size();) {
              size_t end = first + 1;
              while (end < pendingValueCopies.size() &&
                     pendingValueCopies[end].queue ==
                         pendingValueCopies[first].queue &&
                     pendingValueCopies[end].bank ==
                         pendingValueCopies[first].bank &&
                     pendingValueCopies[end].write ==
                         pendingValueCopies[first].write &&
                     pendingValueCopies[end].stream ==
                         pendingValueCopies[first].stream)
                ++end;
              const auto &base = pendingValueCopies[first];
              const bool affinePair =
                  end - first == 2 &&
                  pendingValueCopies[first + 1].cycle - base.cycle >=
                      blockIssues &&
                  pendingValueCopies[first + 1].address - base.address ==
                      blockIssues;
              if (affinePair) {
                emitMemDomain(rewriter_, op_.getLoc(), base.cycle, base.queue,
                          base.write ? "write" : "read", base.address,
                          base.stream, blockIssues, 1, 1, "sram", -1, 2,
                          pendingValueCopies[first + 1].cycle - base.cycle,
                          blockIssues, 1, 1, 0, base.bank);
              } else {
                for (size_t index = first; index < end; ++index) {
                  const auto &copy = pendingValueCopies[index];
                  emitMemDomain(rewriter_, op_.getLoc(), copy.cycle, copy.queue,
                            copy.write ? "write" : "read", copy.address,
                            copy.stream, blockIssues, 1, 1, "sram", -1, 1,
                            1, 0, 1, 1, 0, copy.bank);
                }
              }
              first = end;
            }
          }
          // The next group's MXM can run while the completed Value group is
          // copied, provided its activation stream pair is disjoint from the
          // preceding group's VXM result stream and the copy's SR links.
          postprocessReady =
              std::max({postprocessReady, copyCycle + 1, copyEnd});
          if (!projectionCanOverlap)
            phaseStart = std::max(phaseStart, postprocessReady);
          previousRopeMemUses.clear();
          continue;
        }

        if (directRopeCapable) {
          phaseStart = std::max(phaseStart, rawWriteEnd);
          postprocessReady = phaseStart;
          previousRopeMemUses.clear();
          continue;
        }

        // A 256-wide head spans two physical 128-column projection groups.
        // Retain both raw groups, then normalize/rotate the complete head once.
        if (op_.hasQkNorm() && projectionHeadBlocks > 4) {
          if (projection_rope_overlap_enabled_ || projectionHeadBlocks % 4) {
            op_.emitError("wide Q/K normalization requires serialized complete-head staging");
            return -1;
          }
          if (lastOutputBlock % projectionHeadBlocks != 0) continue;
          firstOutputBlock = lastOutputBlock - projectionHeadBlocks;
        }
        int64_t replicateCycle =
            std::max({phaseStart, postprocessReady,
                      rawWriteEnd + maxStagingReadLatency + 1});
        int64_t replicateEnd = replicateCycle;
        for (int64_t outputBlock = firstOutputBlock;
             outputBlock < lastOutputBlock && !directSplitRope;
             ++outputBlock) {
          if (pairPipeline && outputBlock % 2 != firstHalf)
            continue;
          const int64_t head = outputBlock / projectionHeadBlocks;
          const int64_t headBlock = outputBlock % projectionHeadBlocks;
          // Raw Q/K is written directly by MXM; bias is applied later in
          // the RoPE chain, so its owner is still the projection hemisphere.
          const int64_t sourceHemisphere = (outputBlock % 4) / 2;
          const int64_t destinationHemisphere = 1 - sourceHemisphere;
          const int64_t sourceStagingBank =
              stagingBankFor(headBlock, sourceHemisphere);
          const int64_t destinationStagingBank =
              stagingBankFor(headBlock, destinationHemisphere);
          for (int64_t stream = 0; stream < 2 * ropeLaneCount; ++stream) {
            const int64_t tokenLane = stream / 2;
            const auto emitCopyDomain = [&](int64_t cycle, int64_t queue,
                                             llvm::StringRef opcode,
                                             int64_t address, int64_t sr,
                                             int64_t bank) {
              if (currentTokens % tile == 0) {
                emitMemDomain(rewriter_, op_.getLoc(), cycle, queue, opcode,
                    address, sr, blockIssues, 1, 1, "sram", -1,
                    tokenBlocks, blockIssues, tile, 1, 1, 0, bank);
                return;
              }
              // Keep full tiles affine, but describe a partial tile by its
              // actual token-lane rows. A rounded row rectangle can destroy
              // the next output block when its staging stride is compact.
              for (int64_t tokenBlock = 0; tokenBlock < tokenBlocks; ++tokenBlock) {
                const auto count = packedTokenLaneRows(
                    validTokensInBlock(tokenBlock), tokenLane, blockRows);
                if (count == 0) continue;
                emitMemDomain(rewriter_, op_.getLoc(), cycle + tokenBlock * blockIssues,
                    queue, opcode, address + tokenBlock * tile, sr,
                    count, 1, 1, "sram", -1, 1, 1, 0, 1, 1, 0, bank);
              }
            };
            const int64_t sourceChannel =
                (stream + 2 * headBlock) % 16;
            const int64_t slice = stagingSliceFor(headBlock,
                layout.ropeStagingSlices()[sourceChannel]);
            const int64_t replicateStream = replicateStreamBase +
                (useQStagingMirror ? sourceChannel : stream);
            const int64_t address = stagingAddressFor(headBlock,
                stagingRow(head, headBlock));
            const int64_t copyReadCycle =
                replicateCycle - vxmInputReadLatency(slice);
            if (qWriteRead2D) {
              auto &pending = pendingQWriteRead[sourceHemisphere][slice];
              const int64_t half = outputBlock % 2;
              pending.readCycle[half] = copyReadCycle;
              pending.readAddress[half] = address;
              pending.readStream[half] = 32 + replicateStream;
              if (half == 1) {
                const int64_t writeOuter =
                    pending.writeCycle[1] - pending.writeCycle[0];
                const int64_t readOuter =
                    pending.readCycle[1] - pending.readCycle[0];
                const int64_t readStart =
                    pending.readCycle[0] - pending.writeCycle[0];
                const int64_t addressOuter =
                    pending.writeAddress[1] - pending.writeAddress[0];
                const int64_t streamOuter =
                    pending.readStream[1] - pending.readStream[0];
                const bool encodable = pending.writeCycle[0] >= 0 &&
                    pending.readCycle[0] >= 0 &&
                    pending.writeStream[0] == pending.writeStream[1] &&
                    pending.writeAddress[0] == pending.readAddress[0] &&
                    pending.writeAddress[1] == pending.readAddress[1] &&
                    writeOuter > 3 * 8 && readOuter > 3 &&
                    readStart > 0 && readStart < (int64_t{1} << 24) &&
                    writeOuter < (int64_t{1} << 24) &&
                    readOuter < (int64_t{1} << 24) &&
                    addressOuter >= -(int64_t{1} << 19) &&
                    addressOuter < (int64_t{1} << 19) &&
                    streamOuter >= -32 && streamOuter <= 31;
                if (encodable) {
                  mlir::OperationState state(
                      op_.getLoc(), MemWriteRead2DOp::getOperationName());
                  const auto attr = [&](llvm::StringRef name, int64_t value) {
                    state.addAttribute(name,
                                       rewriter_.getI64IntegerAttr(value));
                  };
                  attr("cycle", pending.writeCycle[0]);
                  attr("hemisphere", sourceHemisphere);
                  attr("slice", slice);
                  attr("bank", stagingBank);
                  attr("address", pending.writeAddress[0]);
                  attr("count0", target_.throughput().tile_rows);
                  attr("count1", 2);
                  attr("write_cycle_stride0",
                       target_.throughput().mxm_block_rows);
                  attr("write_cycle_stride1", writeOuter);
                  attr("read_cycle_stride0", 1);
                  attr("read_cycle_stride1", readOuter);
                  attr("read_start_offset", readStart);
                  attr("address_stride0", 1);
                  attr("address_stride1", addressOuter);
                  attr("write_stream", pending.writeStream[0]);
                  attr("read_stream_base", pending.readStream[0]);
                  attr("read_stream_outer_stride", streamOuter);
                  rewriter_.create(state);
                } else {
                  // Layouts with a different row or stream permutation stay
                  // on the ordinary direct MEM lowering path.
                  for (int64_t part = 0; part < 2; ++part) {
                    emitMemDomain(
                        rewriter_, op_.getLoc(), pending.writeCycle[part],
                        sourceHemisphere * memory.slices_per_hemisphere +
                            slice,
                        "write", pending.writeAddress[part],
                        pending.writeStream[part],
                        target_.throughput().tile_rows,
                        target_.throughput().mxm_block_rows, 1, "sram", -1,
                        1, 1, 0, 1, 1, 0, sourceStagingBank);
                    emitMemDomain(
                        rewriter_, op_.getLoc(), pending.readCycle[part],
                        sourceHemisphere * memory.slices_per_hemisphere +
                            slice,
                        "read", pending.readAddress[part],
                        pending.readStream[part], blockIssues, 1, 1,
                        "sram", -1, tokenBlocks, blockIssues, tile, 1, 1,
                        0, sourceStagingBank);
                  }
                }
              }
            } else {
              emitCopyDomain(copyReadCycle,
                  sourceHemisphere * memory.slices_per_hemisphere + slice,
                  "read", address, 32 + replicateStream, sourceStagingBank);
            }
            // A replicated Q/K block is injected at its local MEM boundary,
            // crosses the passive bridge, then returns to the destination
            // MEM group; it does not execute the eight ALU stages.
            const int64_t destinationSlice = mirroredStagingSlice(slice);
            const int64_t latency =
                1 +
                destinationSlice /
                    target_.streams().mem_slices_per_register_group;
            emitCopyDomain(replicateCycle + latency,
                destinationHemisphere * memory.slices_per_hemisphere +
                    destinationSlice,
                "write", mirroredStagingAddress(address),
                replicateStream, destinationStagingBank);
            replicateEnd = std::max(
                replicateEnd,
                replicateCycle + latency + tokenBlocks * blockIssues);
          }
          replicateCycle += tokenBlocks * blockIssues;
          replicateCycle = std::max(replicateCycle,
                                    replicateEnd + maxStagingReadLatency + 1);
        }

        if (op_.hasQkNorm()) {
          if (firstOutputBlock % projectionHeadBlocks != 0 ||
              lastOutputBlock - firstOutputBlock != projectionHeadBlocks) {
            op_.emitError("Q/K head RMSNorm requires one complete head per "
                          "projection output group");
            return -1;
          }
          const int64_t head = firstOutputBlock / projectionHeadBlocks;
          const char *normInputName =
              kind == AttentionProjectionKind::Query ? "query_norm_input"
                                                     : "key_norm_input";
          const char *normOutputName =
              kind == AttentionProjectionKind::Query ? "query_norm_output"
                                                     : "key_norm_output";
          const auto normInputPlacement =
              op_.getMemoryPlan().getAs<mlir::DictionaryAttr>(normInputName);
          const auto normOutputPlacement =
              op_.getMemoryPlan().getAs<mlir::DictionaryAttr>(normOutputName);
          const char *normWeightName =
              kind == AttentionProjectionKind::Query ? "query_norm_weight"
                                                     : "key_norm_weight";
          const auto normWeightPlacement =
              op_.getMemoryPlan().getAs<mlir::DictionaryAttr>(normWeightName);
          const mlir::Value normWeight =
              kind == AttentionProjectionKind::Query
                  ? op_.getQueryNormWeight()
                  : op_.getKeyNormWeight();
          const auto epsilonAttr = op_.query_rope.getConfig()
              .getAs<mlir::FloatAttr>("qk_norm_epsilon");
          if (!normInputPlacement || !normOutputPlacement ||
              !normWeightPlacement || !epsilonAttr) {
            op_.emitError("Q/K head RMSNorm is missing a placement or epsilon");
            return -1;
          }
          const int64_t normStart = std::max(
              replicateCycle, replicateEnd + maxStagingReadLatency + 1);
          const bool planarNorm=normInputPlacement.getAs<mlir::StringAttr>("kind").getValue()=="fp16_pair_planar";
          const auto normReplay=op_.getMemoryPlan().getAs<mlir::DictionaryAttr>(
              kind==AttentionProjectionKind::Query?"query_norm_replay":"key_norm_replay");
          if (planarNorm) {
            if (!normReplay) { op_.emitError("planar Q/K norm requires a replay allocation");return -1; }
            const auto inputEnd=emitRopeNormPlanarTransfer(rewriter_,op_.getLoc(),target_,layout,kind,
                head,op_.getSeqLen(),op_.getHeadDim(),stagingBank,normInputPlacement,true,normStart);
            const auto headType=mlir::RankedTensorType::get({op_.getSeqLen(),op_.getHeadDim()},elementType);
            // This is an internally produced head, not the external Q/K
            // weight. Giving the weight SSA value to the shared normalizer
            // would attach its paged binding to these activation reads and
            // relocate their bank during page lowering.
            int64_t headBindingIndex=0;
            op_.output->getParentOfType<mlir::func::FuncOp>().walk([&](BindingOp binding) {
              if (binding.getAccess()=="internal")
                headBindingIndex=std::max<int64_t>(headBindingIndex,binding.getIndex()+1);
            });
            mlir::OperationState headBindingState(op_.getLoc(),BindingOp::getOperationName());
            headBindingState.addTypes(headType);
            headBindingState.addAttributes({
                rewriter_.getNamedAttr("index",rewriter_.getI64IntegerAttr(headBindingIndex)),
                rewriter_.getNamedAttr("access",rewriter_.getStringAttr("internal")),
                rewriter_.getNamedAttr("role",rewriter_.getStringAttr("workspace")),
                rewriter_.getNamedAttr("bytes",rewriter_.getI64IntegerAttr(headType.getNumElements()*2)),
                rewriter_.getNamedAttr("placement",normInputPlacement),
                rewriter_.getNamedAttr("name",rewriter_.getStringAttr(
                    std::string("attention.")+normInputName+".head"+std::to_string(head)))});
            auto headBinding=llvm::cast<BindingOp>(rewriter_.create(headBindingState));
            const auto normEnd=emitStreamingPlanarNorm(rewriter_,op_.getLoc(),headBinding.getValue(),
                normWeight,headType,target_,normInputPlacement,normWeightPlacement,normReplay,
                normOutputPlacement,epsilonAttr.getValueAsDouble(),false,1.0f,inputEnd);
            const auto outputEnd=emitRopeNormPlanarTransfer(rewriter_,op_.getLoc(),target_,layout,kind,
                head,op_.getSeqLen(),op_.getHeadDim(),stagingBank,normOutputPlacement,false,normEnd);
            replicateCycle=outputEnd;replicateEnd=outputEnd;
          } else {
          const int64_t transposeEnd = emitRopeNormTranspose(
              rewriter_, op_.getLoc(), target_, layout, kind, head,
              op_.getSeqLen(), op_.getHeadDim(), stagingBank,
              normInputPlacement, true, normStart);
          const auto headType = mlir::RankedTensorType::get(
              {op_.getSeqLen(), op_.getHeadDim()}, elementType);
          const int64_t feedbackEnd = emitVxmFeedbackRmsNorm(
              rewriter_, op_.getLoc(), projectionValues[projection],
              normWeight, headType, epsilonAttr.getValueAsDouble(), target_,
              normInputPlacement, normWeightPlacement, normOutputPlacement,
              transposeEnd);
          const int64_t restoreEnd = emitRopeNormTranspose(
              rewriter_, op_.getLoc(), target_, layout, kind, head,
              op_.getSeqLen(), op_.getHeadDim(), stagingBank,
              normOutputPlacement, false, feedbackEnd);
          replicateCycle = restoreEnd;
          replicateEnd = restoreEnd;
          }
        }

        // Two depth-4 chains preserve the table operand in Auxiliary.
        // Bias is loaded once into C1/C5 before the token stream arrives.
        const int64_t productPipelineLatency = 4;
        const auto emitRopeProducts = [&](int64_t cycle,
                                          int64_t inputHemisphere,
                                          int64_t outputHemisphere,
                                          bool swapBiasHalves) {
          for (int64_t head : {int64_t{0}, int64_t{4}}) {
            if (projectionBias) {
              emitVxmConfigured(rewriter_, op_.getLoc(), projectionBias,
                  cycle - 10, head, "pass", streamKind, 32 + head * 2, 0,
                  "immediate", 0, 0, "fp32", -1, "east", "west", -1, 2, 1, 1);
              auto capture = emitVxmConfigured(rewriter_, op_.getLoc(), projectionBias,
                  cycle - 10, head + 1, "pass", "previous", 0, 0,
                  "immediate", 0, 0, "fp32", -1, "east", "west", -1, 2, 1, 1);
              capture->setAttr("local_scalar_write", rewriter_.getBoolAttr(true));
            }
            emitVxmConfigured(rewriter_, op_.getLoc(), projectionValues[projection],
                cycle, head, "pass", streamKind, 32 + head * 2, 0,
                streamKind, 34 + head * 2, 0, "fp32", -1,
                "east", "west", -1, 4, op_.getSeqLen(), 1);
            emitVxmConfigured(rewriter_, op_.getLoc(), projectionValues[projection],
                cycle, head + 1, projectionBias ? "add" : "pass", "previous", 0, 0,
                projectionBias ? "accumulator" : "immediate", 0, 0, "fp32", -1,
                "east", "west", -1, 4, op_.getSeqLen(), 1);
            emitVxmConfigured(rewriter_, op_.getLoc(), projectionValues[projection],
                cycle, head + 2, "pass", "previous", 0, 0, "immediate", 0, 0,
                "fp32", -1, "east", "west", -1, 4, op_.getSeqLen(), 1);
            emitVxmConfigured(rewriter_, op_.getLoc(), projectionValues[projection],
                cycle, head + 3, "multiply", "previous", 0, 0, "auxiliary", 0, 0,
                dataFormat, head + 2, "east", "west", -1, 4, op_.getSeqLen(), 1);
          }
        };
        const auto emitRopeCombine = [&](int64_t cycle, int64_t inputHemisphere,
                                         int64_t outputHemisphere,
                                         int64_t domainCount,
                                         int64_t domainInterval) {
          (void)inputHemisphere;
          (void)outputHemisphere;
          constexpr const char *input = "east";
          constexpr const char *output = "east";
          constexpr const char *mirrorInput = "west";
          constexpr const char *mirrorOutput = "west";
          const auto emitColumn = [&](int64_t queue, llvm::StringRef opcode,
                                      llvm::StringRef lhsKind,
                                      int64_t lhsIndex,
                                      llvm::StringRef rhsKind,
                                      int64_t rhsIndex,
                                      llvm::StringRef castTarget,
                                      int64_t outputStream) {
            emitVxmConfigured(
                rewriter_, op_.getLoc(), projectionValues[projection], cycle,
                queue, opcode, lhsKind, lhsIndex, 0.0f, rhsKind, rhsIndex,
                0.0f, castTarget, outputStream, input, output, -1, 2,
                op_.getSeqLen(), 1, {}, {}, domainCount, domainInterval);
          };
          emitColumn(0, "subtract", streamKind, 32, streamKind, 34,
                     "fp32", -1);
          emitColumn(1, "pass", "previous", 0, "immediate", 0,
                     dataFormat, 0);
          emitColumn(2, "add", streamKind, 36, streamKind, 38,
                     "fp32", -1);
          emitColumn(3, "pass", "previous", 0, "immediate", 0,
                     dataFormat, 2);
        };

        int64_t ropeEnd =
            std::max(replicateCycle, replicateEnd + maxStagingReadLatency + 1);
        const int64_t firstHead = firstOutputBlock / projectionHeadBlocks;
        const int64_t lastHead = (lastOutputBlock - 1) / projectionHeadBlocks;
        const int64_t queryHeadsPerKv = op_.getQueryHeads() / op_.getKvHeads();
        const auto baseProductSlices = layout.ropeProductSlices();
        int64_t maxProductWriteLatency = 0;
        int64_t maxProductReadLatency = 0;
        for (int64_t slice : baseProductSlices) {
          maxProductWriteLatency = std::max(
              maxProductWriteLatency,
              target_
                  .transport_latency(target::StreamEndpoint::VxmResult,
                                     target::StreamEndpoint::Mem,
                                     target::StreamDirection::East, slice)
                  .value_or(readLatency(slice)));
          maxProductReadLatency =
              std::max(maxProductReadLatency, vxmInputReadLatency(slice));
        }
        for (int64_t slice : layout.ropeProductKeySlices()) {
          maxProductWriteLatency = std::max(
              maxProductWriteLatency,
              target_
                  .transport_latency(target::StreamEndpoint::VxmResult,
                                     target::StreamEndpoint::Mem,
                                     target::StreamDirection::East, slice)
                  .value_or(readLatency(slice)));
          maxProductReadLatency =
              std::max(maxProductReadLatency, vxmInputReadLatency(slice));
        }
        // VXMResult-to-MEM covers only the system SR segment.  Results of
        // either physical half must first drain through the 17-column local
        // VXM fabric; reserve the longer west-side path in every RoPE slot.
        maxProductWriteLatency += target_.throughput().vxm_alus + 2;
        if (directSplitRope)
          maxProductWriteLatency += target_.throughput().vxm_alus - 2;
        if (reuseCoefficients) {
          // MEM presents a token's frequency vector once to each hemisphere.
          // C3/C7 capture it, then use their local scalar operands for both
          // heads. Bias uses Auxiliary, leaving the native FP32 add and BF16
          // product rounding unchanged. The stage below still performs the
          // native Combine and writes the existing QK/KV layout.
          const auto configure = [&](int64_t input, bool capture) {
            for (int64_t column : {int64_t{0}, int64_t{4}}) {
              const auto emit = [&](int64_t stage, llvm::StringRef opcode,
                                    llvm::StringRef lhs, int64_t lhsIndex,
                                    llvm::StringRef rhs, int64_t rhsIndex,
                                    llvm::StringRef cast, int64_t out) {
                return emitVxmConfigured(rewriter_, op_.getLoc(), projectionValues[projection],
                    input - 1, column + stage, opcode, lhs, lhsIndex, 0.0f,
                    rhs, rhsIndex, 0.0f, cast, out, "east", "west", -1, 4, 1, 1);
              };
              emit(0, "pass", streamKind, 32 + column * 2,
                   capture ? "immediate" : streamKind, capture ? 0 : 34 + column * 2, "fp32", -1);
              emit(1, capture ? "pass" : "add", "previous", 0,
                   capture ? "immediate" : "auxiliary", 0, "fp32", -1);
              emit(2, "pass", "previous", 0, "immediate", 0, "fp32", -1);
              auto tail = emit(3, capture ? "pass" : "multiply", "previous", 0,
                   capture ? "immediate" : "accumulator", 0,
                   capture ? llvm::StringRef("fp32") : dataFormat, capture ? -1 : column + 2);
              if (capture)
                tail->setAttr("local_scalar_write", rewriter_.getBoolAttr(true));
            }
          };
          const auto read = [&](int64_t input, int64_t hemisphere, int64_t slice, int64_t bank,
                                int64_t address, int64_t stream, int64_t binding) {
            emitMemDomain(rewriter_, op_.getLoc(), input - vxmInputReadLatency(slice),
                hemisphere * memory.slices_per_hemisphere + slice, "read", address, stream,
                1, 1, 0, "sram", binding, 1, 1, 0, 1, 1, 0, bank);
          };
          const int64_t firstPair = pairPipeline ? firstHalf : 0;
          const int64_t lastPair = pairPipeline ? lastHalf : projectionHeadBlocks / 2;
          constexpr int64_t headGap = 12;
          // Leave time for the last BF16 vector to clear the MEM write port
          // before the table/capture for the next position.
          const int64_t positionCycles =
              3 * headGap + productPipelineLatency + maxProductWriteLatency + maxStagingReadLatency;
          int64_t positionStart = ropeEnd + maxStagingReadLatency + 1;
          for (int64_t pair = firstPair; pair < lastPair; ++pair) {
            for (int64_t phase = 0; phase < 2; ++phase) {
              const auto tableSlices = phase == 0 ? layout.ropeSlices() : layout.ropeMirrorSlices();
              const int64_t tableBank = phase == 0 ? ropeBank : ropeMirrorBank;
              for (int64_t token = 0; token < op_.getSeqLen(); ++token) {
                const int64_t lane = token % blockRows;
                const int64_t row = token / blockRows;
                configure(positionStart, true);
                for (int64_t hemisphere = 0; hemisphere < memory.hemispheres; ++hemisphere)
                  for (int64_t byte = 0; byte < 4; ++byte) {
                    const int64_t position = op_.getPositionOffset() + token;
                    const int64_t address = phase == 0 ? layout.ropeAddress(position, pair)
                        : layout.ropeMirrorAddress(position, pair);
                    read(positionStart, hemisphere, tableSlices[byte], tableBank, address,
                         32 + 8 * (byte / 2) + byte % 2 + hemisphere * 16, -1);
                  }
                for (int64_t head = firstHead; head <= lastHead; ++head) {
                  const int64_t input = positionStart + (head - firstHead + 1) * headGap;
                  configure(input, false);
                  for (int64_t slot = 0; slot < 2; ++slot) {
                    const int64_t block = pair + (slot ^ phase) * (projectionHeadBlocks / 2);
                    const int64_t biasBlock = head * projectionHeadBlocks + block;
                    const int64_t biasPair = (biasBlock / 2) % biasPairs;
                    const int64_t product = 2 * phase + slot;
                    for (int64_t byte = 0; byte < 2; ++byte) {
                      const int64_t rawSlice = stagingSliceFor(block, layout.ropeStagingSlices()[
                          (2 * lane + byte + 2 * block) % 16]);
                      const int64_t productSlice = layout.ropeProductSlice(kind, product, token, byte);
                      const int64_t latency = target_.transport_latency(
                          target::StreamEndpoint::VxmResult, target::StreamEndpoint::Mem,
                          target::StreamDirection::East, productSlice).value_or(readLatency(productSlice));
                      for (int64_t hemisphere = 0; hemisphere < memory.hemispheres; ++hemisphere) {
                        const bool mirror = useQStagingMirror && hemisphere != block / 2;
                        const int64_t address = mirror ? mirroredStagingAddress(stagingRow(head, block))
                            : stagingAddressFor(block, stagingRow(head, block));
                        const int64_t stream = 32 + 8 * slot + byte + 16 * hemisphere;
                        read(input, hemisphere, mirror ? mirroredStagingSlice(rawSlice) : rawSlice,
                             stagingBankFor(block, hemisphere), address + row, stream, -1);
                        read(input, hemisphere, biasSlices[2 * biasPair + byte], biasBank,
                             biasAddress(biasBlock), stream + 2, functionArgumentIndex(projectionBias));
                        emitMemDomain(rewriter_, op_.getLoc(), input + productPipelineLatency + latency,
                            hemisphere * memory.slices_per_hemisphere + productSlice,
                            "write", layout.ropeProductAddress(kind, head, pair, product, token),
                            (1 - hemisphere) * 8 + 2 + slot * 4 + byte,
                            1, 1, 0, "sram", -1, 1, 1, 0, 1, 1, 0,
                            layout.ropeProductBank(kind, productBank, product));
                      }
                    }
                  }
                }
                positionStart += positionCycles;
              }
            }
          }
          ropeEnd = positionStart + maxProductReadLatency;
        }
        const int64_t serialQueryProductSlotCycles = std::max<int64_t>(
            5 * projectionCycleSpan,
            2 * projectionCycleSpan + 2 * productPipelineLatency +
                2 * maxProductWriteLatency + 2 * maxStagingReadLatency +
                maxProductReadLatency +
                target_.streams().system_register_columns + 8);
        const int64_t serialQueryCombineSlotCycles = std::max<int64_t>(
            2 * projectionCycleSpan +
                target_.streams().system_register_columns,
            serialQueryProductSlotCycles +
                2 * target_.throughput().mxm_block_rows);
        if (serialQueryProductsFirst && emitQueryProducts &&
            serialQueryProductBaseCycle < 0)
          serialQueryProductBaseCycle = ropeEnd;
        for (int64_t head = firstHead; head <= lastHead; ++head) {
          int64_t headEnd = ropeEnd;
          // A MEM ICU has one iMEM, FIFO, and PC for both reads and writes.
          // Most queues execute another command between rotary pair blocks,
          // so their domains must retire before the next pair. Serial Q's
          // east low-half result queues are idle across pairs and heads and
          // can be joined after all heads have been scheduled.
          const bool pairBlockDomain = false;
          // Serial Q keeps mirror-table and bias reads on dedicated slices.
          // Those two queues stay idle between rotary pairs, so their reads
          // can use one non-preemptible Macro sequence across both pairs even
          // though product and Query-IW queues cannot.
          const bool keyPairDomains =
              kind == AttentionProjectionKind::Key && !pairPipeline && tokenBlocks == 1 &&
              projectionHeadBlocks == 4 && !op_.hasQkNorm() &&
              layout.ropeMirrorSlices().size() == 4 &&
              biasSlices.size() == 4;
          const bool mirrorTablePairDomain =
              splitSerialQueryStaging || keyPairDomains;
          const bool projectionBiasPairDomain =
              splitSerialQueryStaging ||
              (keyPairDomains && projectionBias);
          int64_t firstPairProductOutput[2] = {-1, -1};
          int64_t firstPairBiasInput = -1;
          int64_t firstPairMirrorTableInput = -1;
          int64_t firstPairCombineInput = -1;
          struct PendingRopeSourceRead {
            int64_t cycle;
            int64_t queue;
            int64_t address;
            int64_t stream;
            int64_t bank;
            int64_t pairBlock;
            int64_t phase;
          };
          llvm::SmallVector<PendingRopeSourceRead, 32> pendingSourceReads;
          const auto emitPendingSourceReads =
              [&](int64_t pairCount, int64_t firstPair) {
                std::sort(pendingSourceReads.begin(), pendingSourceReads.end(),
                          [](const auto &a, const auto &b) {
                            return std::tie(a.queue, a.bank, a.pairBlock,
                                            a.phase) <
                                   std::tie(b.queue, b.bank, b.pairBlock,
                                            b.phase);
                          });
                for (size_t first = 0; first < pendingSourceReads.size();) {
                  size_t end = first + 1;
                  while (end < pendingSourceReads.size() &&
                         pendingSourceReads[end].queue ==
                             pendingSourceReads[first].queue &&
                         pendingSourceReads[end].bank ==
                             pendingSourceReads[first].bank)
                    ++end;
                  const auto &base = pendingSourceReads[first];
                  const bool fullDomain =
                      end - first == static_cast<size_t>(2 * pairCount);
                  const int64_t phaseCycleStride =
                      fullDomain
                          ? pendingSourceReads[first + 1].cycle - base.cycle
                          : 0;
                  const int64_t pairCycleStride =
                      fullDomain && pairCount > 1
                          ? pendingSourceReads[first + 2].cycle - base.cycle
                          : 1;
                  const int64_t pairAddressStride =
                      fullDomain && pairCount > 1
                          ? pendingSourceReads[first + 2].address -
                                base.address
                          : 0;
                  bool affine =
                      fullDomain &&
                      phaseCycleStride > ropeRowsPerLane - 1 &&
                      (pairCount == 1 ||
                       pairCycleStride > phaseCycleStride +
                                             ropeRowsPerLane - 1);
                  for (size_t index = first; affine && index < end; ++index) {
                    const auto &read = pendingSourceReads[index];
                    const int64_t pairOffset = read.pairBlock - firstPair;
                    affine = pairOffset >= 0 && pairOffset < pairCount &&
                             read.phase >= 0 && read.phase < 2 &&
                             read.stream == base.stream &&
                             read.cycle == base.cycle +
                                               pairOffset * pairCycleStride +
                                               read.phase * phaseCycleStride &&
                             read.address == base.address +
                                                 pairOffset * pairAddressStride;
                  }
                  if (affine) {
                    emitMemDomain(rewriter_, op_.getLoc(), base.cycle, base.queue,
                              "read", base.address, base.stream,
                              ropeRowsPerLane, 1, 1, "sram",
                              -1, 2, phaseCycleStride, 0, pairCount,
                              pairCycleStride, pairAddressStride, base.bank);
                  } else {
                    for (size_t index = first; index < end; ++index) {
                      const auto &read = pendingSourceReads[index];
                      emitMemDomain(rewriter_, op_.getLoc(), read.cycle,
                                read.queue, "read", read.address,
                                read.stream, ropeRowsPerLane,
                                1, 1, "sram", -1, 1, 1, 0, 1, 1, 0,
                                read.bank);
                    }
                  }
                  first = end;
                }
                pendingSourceReads.clear();
              };
          const int64_t firstPair = pairPipeline ? firstHalf : 0;
          const int64_t lastPair = pairPipeline ? lastHalf : projectionHeadBlocks / 2;
          for (int64_t pairBlock = firstPair; pairBlock < lastPair;
               ++pairBlock) {
            const int64_t blocks[] = {pairBlock,
                                      pairBlock + projectionHeadBlocks / 2};
            const int64_t highOutputBlock =
                head * projectionHeadBlocks + blocks[1];
            const int64_t inputHemisphere = (highOutputBlock % 4) / 2;
            const int64_t outputHemisphere =
                kind == AttentionProjectionKind::Query
                    ? (head / queryHeadsPerKv) % memory.hemispheres
                    : head % memory.hemispheres;
            const LPUResourceModel resourceModel(target_);
            const auto appendMemResources = [&](auto &windows, int64_t cycle,
                                                int64_t hemisphere,
                                                int64_t slice, int64_t bank,
                                                bool write) {
              windows.push_back(
                  {resourceModel.mem_icu(hemisphere, slice, bank), cycle, 1});
              windows.push_back(
                  {write ? resourceModel.mem_write_port(hemisphere, slice, bank)
                         : resourceModel.mem_read_port(hemisphere, slice, bank),
                   cycle, 1});
            };
            const auto ropeResourcesAreLegal =
                [&](llvm::ArrayRef<int64_t> candidateSlices) {
                  llvm::SmallVector<ResourceWindow, 0> windows;
                  const bool compactProductLayout =
                      candidateSlices.size() < 16;
                  const auto candidateProductSlice =
                      [&](int64_t product, int64_t token, int64_t byte) {
                        if (compactProductLayout)
                          return layout.ropeProductSlice(
                              kind, product, token, byte);
                        return candidateSlices[(token % 2) * 8 +
                                               product * 2 + byte];
                      };
                  const auto candidateProductBank = [&](int64_t product) {
                    return compactProductLayout
                               ? layout.ropeProductBank(
                                     kind, productBank, product)
                               : productBank;
                  };
                  const int64_t productAInputOffset = 1;
                  const int64_t productBConfigOffset =
                      productAInputOffset + 2 * projectionCycleSpan +
                      (productPipelineLatency - 1) +
                      maxProductWriteLatency + maxStagingReadLatency + 1;
                  const int64_t productBInputOffset =
                      productBConfigOffset + 1;
                  const int64_t combineConfigOffset =
                      productBInputOffset + projectionCycleSpan +
                      (productPipelineLatency - 1) +
                      maxProductWriteLatency + maxProductReadLatency + 1;
                  const int64_t combineInputOffset = combineConfigOffset + 1;

                  const auto appendProductPhase =
                      [&](int64_t inputOffset, int64_t firstProduct,
                          bool mirroredRopeTable) {
                        for (int64_t token = 0; token < op_.getSeqLen();
                             ++token) {
                          const int64_t tokenLane = token % blockRows;
                          const int64_t inputCycle =
                              inputOffset + ropeTokenCycleOffset(token);
                          for (int64_t half = 0; half < 2; ++half) {
                            const int64_t sourceBlock = blocks[half];
                            for (int64_t hemisphere = 0;
                                 hemisphere < memory.hemispheres;
                                 ++hemisphere) {
                              if (directSplitRope &&
                                  hemisphere != sourceBlock / 2)
                                continue;
                              for (int64_t byte = 0; byte < 2; ++byte) {
                                const int64_t stagingSlice =
                                    stagingSliceFor(sourceBlock,
                                        layout.ropeStagingSlices()
                                            [(2 * tokenLane + byte +
                                              (serialQueryProductsFirst
                                                   ? 0
                                                   : 2 * sourceBlock)) %
                                             16]);
                                const int64_t slice =
                                    useQStagingMirror &&
                                            hemisphere != sourceBlock / 2
                                        ? mirroredStagingSlice(stagingSlice)
                                        : stagingSlice;
                                appendMemResources(
                                    windows,
                                    inputCycle - vxmInputReadLatency(slice),
                                    hemisphere, slice,
                                    stagingBankFor(sourceBlock, hemisphere),
                                    false);
                              }
                            }
                          }
                          for (int64_t hemisphere = 0;
                               hemisphere < memory.hemispheres; ++hemisphere) {
                            for (int64_t byte = 0; byte < 4; ++byte) {
                              const int64_t slice = mirroredRopeTable
                                  ? layout.ropeMirrorSlices()[byte]
                                  : layout.ropeSlices()[byte];
                              appendMemResources(
                                  windows,
                                  inputCycle - vxmInputReadLatency(slice),
                                  hemisphere, slice,
                                  mirroredRopeTable ? ropeMirrorBank : ropeBank,
                                  false);
                            }
                          }
                          if (projectionBias) {
                            for (int64_t half = 0; half < 2; ++half) {
                              const int64_t outputBlock =
                                  head * projectionHeadBlocks + blocks[half];
                                  const int64_t pair = (outputBlock / 2) % biasPairs;
                              for (int64_t hemisphere = 0;
                                   hemisphere < memory.hemispheres;
                                   ++hemisphere) {
                                for (int64_t byte = 0; byte < 2; ++byte) {
                                  const int64_t slice =
                                      biasSlices[2 * pair + byte];
                                  appendMemResources(
                                      windows,
                                      inputCycle - vxmInputReadLatency(slice),
                                      hemisphere, slice, biasBank, false);
                                }
                              }
                            }
                          }
                          for (int64_t slot = 0; slot < 2; ++slot) {
                            const int64_t product = firstProduct + slot;
                            for (int64_t byte = 0; byte < 2; ++byte) {
                              const int64_t slice = candidateProductSlice(
                                  product, token, byte);
                              const int64_t latency =
                                  target_
                                      .transport_latency(
                                          target::StreamEndpoint::VxmResult,
                                          target::StreamEndpoint::Mem,
                                          target::StreamDirection::East,
                                          slice)
                                      .value_or(readLatency(slice));
                              for (int64_t destination = 0;
                                   destination < memory.hemispheres;
                                   ++destination) {
                                const int64_t source = 1 - destination;
                                const int64_t phase = firstProduct / 2;
                                const int64_t productSource =
                                    phase == 0 ? slot : 1 - slot;
                                const int64_t crossTraversal =
                                    directSplitRope && source != productSource
                                        ? target_.throughput().vxm_alus - 2 -
                                              2 * slot
                                        : 0;
                                appendMemResources(
                                    windows,
                                    inputCycle + productPipelineLatency +
                                        latency + crossTraversal,
                                    destination, slice,
                                    candidateProductBank(product), true);
                              }
                            }
                          }
                        }
                      };
                  appendProductPhase(productAInputOffset, 0, false);
                  appendProductPhase(productBInputOffset, 2, true);

                  for (int64_t token = 0; token < op_.getSeqLen(); ++token) {
                    const int64_t tokenLane = token % blockRows;
                    const int64_t inputCycle =
                        combineInputOffset + ropeTokenCycleOffset(token);
                    for (int64_t product = 0; product < 4; ++product) {
                      for (int64_t byte = 0; byte < 2; ++byte) {
                        const int64_t slice = candidateProductSlice(
                            product, token, byte);
                        for (int64_t hemisphere = 0;
                             hemisphere < memory.hemispheres; ++hemisphere)
                          appendMemResources(
                              windows,
                              inputCycle - vxmInputReadLatency(slice),
                              hemisphere, slice,
                              candidateProductBank(product), false);
                      }
                    }
                    // Each two-column combine chain is placed at the boundary
                    // nearest its input.  The second result starts two columns
                    // later and two columns closer to the opposite boundary,
                    // so every result reaches its MEM-facing boundary after
                    // the same full-fabric traversal.
                    for (int64_t half = 0; half < 2; ++half) {
                      const int64_t reductionBlock = blocks[half];
                      for (int64_t byte = 0; byte < 2; ++byte) {
                        const int64_t slice =
                            kind == AttentionProjectionKind::Query
                                ? layout.queryIwSlices(reductionBlock)
                                      [2 * tokenLane + byte]
                                : layout.keySlices(reductionBlock)[byte];
                        const int64_t latency =
                            target_
                                .transport_latency(
                                    target::StreamEndpoint::VxmResult,
                                    target::StreamEndpoint::Mem,
                                    target::StreamDirection::East, slice)
                                .value_or(readLatency(slice));
                        const int64_t bank =
                            kind == AttentionProjectionKind::Query
                                ? layout.queryIwBank(reductionBlock)
                                : layout.keyBank(reductionBlock);
                        for (int64_t destination = 0;
                             destination < memory.hemispheres; ++destination)
                          appendMemResources(
                                             windows,
                                             inputCycle +
                                                 target_.throughput().vxm_alus +
                                                 latency + 1,
                                             destination, slice, bank, true);
                      }
                    }
                  }
                  ResourceScheduler resources;
                  return resources.try_reserve_at(0, windows);
                };

            llvm::SmallVector<int64_t, 16> productSlices(
                baseProductSlices.begin(), baseProductSlices.end());
            if (!ropeResourcesAreLegal(productSlices)) {
              if (productSlices.size() < 16) {
                op_.emitError(
                    "compact RoPE product placement conflicts with a MEM "
                    "ICU/read-write resource");
                return -1;
              }
              llvm::SmallVector<int64_t, 16> interleaved;
              interleaved.reserve(productSlices.size());
              // Product storage uses two slices per BF16 pair. Group pairs
              // by token-lane parity so an II=1 product read cannot meet the
              // same Query-IW slice write from the opposite token parity.
              for (int64_t parity = 0; parity < 2; ++parity)
                for (std::size_t index = 0; index < productSlices.size();
                     ++index)
                  if (static_cast<int64_t>(index / 2) % 2 == parity)
                    interleaved.push_back(productSlices[index]);
              if (interleaved.empty() ||
                  !ropeResourcesAreLegal(interleaved)) {
                op_.emitError(
                    "cannot find a conflict-free MEM ICU schedule for RoPE "
                    "Product A/B/Combine");
                return -1;
              }
              productSlices = std::move(interleaved);
            }
            const bool compactProductLayout = productSlices.size() < 16;
            const auto productSlice = [&](int64_t product, int64_t token,
                                          int64_t byte) {
              if (compactProductLayout)
                return layout.ropeProductSlice(kind, product, token, byte);
              return productSlices[(token % 2) * 8 + product * 2 + byte];
            };
            const auto productStorageBank = [&](int64_t product) {
              return compactProductLayout
                         ? layout.ropeProductBank(kind, productBank, product)
                         : productBank;
            };
            const auto emitSourceDomain = [&](int64_t half, int64_t stream,
                                              int64_t inputCycle,
                                              int64_t phase) {
              const int64_t sourceBlock = blocks[half];
              for (int64_t tokenLane = 0; tokenLane < ropeLaneCount;
                   ++tokenLane) {
                for (int64_t hemisphere = 0;
                     hemisphere < memory.hemispheres; ++hemisphere) {
                  if (directSplitRope &&
                      hemisphere != sourceBlock / 2)
                    continue;
                  for (int64_t byte = 0; byte < 2; ++byte) {
                    const int64_t stagingSlice =
                        stagingSliceFor(sourceBlock,
                            layout.ropeStagingSlices()
                                [(2 * tokenLane + byte +
                                  (serialQueryProductsFirst
                                       ? 0
                                       : 2 * sourceBlock)) %
                                 16]);
                    const int64_t slice =
                        useQStagingMirror && hemisphere != sourceBlock / 2
                            ? mirroredStagingSlice(stagingSlice)
                            : stagingSlice;
                    const int64_t cycle =
                        inputCycle +
                        tokenLane * target_.throughput().tile_rows -
                        vxmInputReadLatency(slice);
                    const int64_t queue =
                        hemisphere * memory.slices_per_hemisphere + slice;
                    const int64_t address =
                        useQStagingMirror && hemisphere != sourceBlock / 2
                            ? mirroredStagingAddress(stagingRow(head, sourceBlock))
                            : stagingAddressFor(sourceBlock, stagingRow(head, sourceBlock));
                    const int64_t packedStream =
                        stream + hemisphere * 16 + byte;
                    const int64_t bank =
                        stagingBankFor(sourceBlock, hemisphere);
                    if (serialQueryProductsFirst) {
                      pendingQuerySourceReads.push_back(
                          {cycle, queue, address, packedStream, bank, head,
                           pairBlock, phase});
                    } else if (directSplitRope && tokenBlocks == 1) {
                      pendingSourceReads.push_back(
                          {cycle, queue, address, packedStream, bank,
                           pairBlock, phase});
                    } else {
                      // The two RoPE operands rotate through the same MEM
                      // queues within each token tile. A context spanning
                      // multiple tiles would retain the queue over the other
                      // operand's reads, even when its issue cycles are idle.
                      for (int64_t tokenBlock = 0; tokenBlock < tokenBlocks;
                           ++tokenBlock)
                        emitMemDomain(rewriter_, op_.getLoc(),
                                  cycle + tokenBlock * tile, queue,
                                  "read", address + tokenBlock * tile,
                                  packedStream, ropeRowsPerLane, 1, 1,
                                  "sram", -1, 1, 1, 0, 1, 1, 0, bank);
                    }
                  }
                }
              }
            };
            const auto emitRopeTableDomain = [&](int64_t inputCycle,
                                                 bool mirror) {
              if (mirrorTablePairDomain && mirror && pairBlock == 0) {
                firstPairMirrorTableInput = inputCycle;
                return;
              }
              const bool pairDomain =
                  mirrorTablePairDomain && mirror && pairBlock != 0;
              const int64_t domainPairBlock = pairDomain ? 0 : pairBlock;
              const int64_t domainInputCycle =
                  pairDomain ? firstPairMirrorTableInput : inputCycle;
              for (int64_t hemisphere = 0; hemisphere < memory.hemispheres;
                   ++hemisphere) {
                for (int64_t byte = 0; byte < 4; ++byte) {
                  const int64_t slice = mirror
                      ? layout.ropeMirrorSlices()[byte]
                      : layout.ropeSlices()[byte];
                  const int64_t stream =
                      (byte < 2 ? 34 + byte : 40 + byte) + hemisphere * 16;
                  const int64_t bank = mirror ? ropeMirrorBank : ropeBank;
                  const int64_t queue =
                      hemisphere * memory.slices_per_hemisphere + slice;
                  const int64_t domainCycle =
                      domainInputCycle - vxmInputReadLatency(slice);
                  if (serialQueryProductsFirst && mirror && pairDomain) {
                    pendingQueryMirrorTables.push_back(
                        {domainCycle, queue,
                         layout.ropeMirrorAddress(
                             op_.getPositionOffset(), domainPairBlock),
                         stream, bank, head,
                         inputCycle - firstPairMirrorTableInput});
                    continue;
                  }
                  emitMemDomain(
                      rewriter_, op_.getLoc(), domainCycle, queue,
                      "read",
                      mirror ? layout.ropeMirrorAddress(
                                   op_.getPositionOffset(), domainPairBlock)
                             : layout.ropeAddress(
                                   op_.getPositionOffset(), domainPairBlock),
                      stream, ropeRowsPerLane, 1, blockRows,
                      "sram", -1, ropeLaneCount,
                      target_.throughput().tile_rows, 1,
                      pairDomain ? 2 : tokenBlocks,
                      pairDomain
                          ? inputCycle - firstPairMirrorTableInput
                          : tile,
                      pairDomain ? op_.getSeqLen() : tile, bank);
                  recordRopeMemDomain(
                      queue, bank, domainCycle,
                      ropeRowsPerLane, 1,
                      ropeLaneCount, target_.throughput().tile_rows,
                      pairDomain ? 2 : tokenBlocks,
                      pairDomain ? inputCycle - firstPairMirrorTableInput
                                 : tile);
                }
              }
            };
            const auto emitProjectionBiasDomain = [&](int64_t inputCycle,
                                                       int64_t phaseInterval) {
              if (!projectionBias) return;
              for (int64_t phase = 0; phase < 2; ++phase)
                for (int64_t half = 0; half < 2; ++half) {
                  const auto sourceHalf = phase == 0 ? half : 1 - half;
                  const auto block = head * projectionHeadBlocks + blocks[sourceHalf];
                  const auto pair = (block / 2) % biasPairs;
                  for (int64_t hemisphere = 0; hemisphere < memory.hemispheres; ++hemisphere)
                    for (int64_t byte = 0; byte < 2; ++byte) {
                      const auto slice = biasSlices[2 * pair + byte];
                      emitMemDomain(rewriter_, op_.getLoc(),
                          inputCycle + phase * phaseInterval - 10 - vxmInputReadLatency(slice),
                          hemisphere * memory.slices_per_hemisphere + slice,
                          "read", biasAddress(block), 32 + hemisphere * 16 + half * 8 + byte,
                          1, 1, 0, "sram", functionArgumentIndex(projectionBias),
                          1, 1, 0, 1, 1, 0, biasBank);
                    }
                }
            };
            const auto emitProductWriteDomain = [&](int64_t firstProduct,
                                                    int64_t outputCycle) {
              const int64_t productPhase = firstProduct / 2;
              if (pairBlockDomain && pairBlock == 0) {
                firstPairProductOutput[productPhase] = outputCycle;
                return;
              }
              const int64_t domainPairBlock = pairBlockDomain ? 0 : pairBlock;
              const int64_t domainOutputCycle =
                  pairBlockDomain
                      ? firstPairProductOutput[productPhase]
                      : outputCycle;
              for (int64_t slot = 0; slot < 2; ++slot) {
                const int64_t product = firstProduct + slot;
                for (int64_t byte = 0; byte < 2; ++byte) {
                  const int64_t slice0 = productSlice(product, 0, byte);
                  const int64_t slice1 = op_.getSeqLen() > 1
                                             ? productSlice(product, 1, byte)
                                             : slice0;
                  const bool paritySplit = slice0 != slice1;
                  const int64_t parityCount = paritySplit ? 2 : 1;
                  for (int64_t parity = 0; parity < parityCount; ++parity) {
                    const int64_t slice = productSlice(product, parity, byte);
                    const int64_t latency =
                        target_
                            .transport_latency(
                                target::StreamEndpoint::VxmResult,
                                target::StreamEndpoint::Mem,
                                target::StreamDirection::East, slice)
                            .value_or(readLatency(slice));
                    const int64_t baseAddress = layout.ropeProductAddress(
                        kind, head, domainPairBlock, product, parity);
                    const int64_t laneStride = paritySplit ? 2 : 1;
                    const int64_t laneCount = paritySplit
                        ? std::max<int64_t>(
                              0, (ropeLaneCount - parity + 1) / 2)
                        : ropeLaneCount;
                    const int64_t rowAddressStride =
                        layout.ropeProductAddress(
                            kind, head, domainPairBlock, product,
                            parity + blockRows) -
                        baseAddress;
                    const int64_t laneAddressStride =
                        layout.ropeProductAddress(
                            kind, head, domainPairBlock, product,
                            parity + laneStride) -
                        baseAddress;
                    const int64_t groupAddressStride = pairBlockDomain
                        ? layout.ropeProductAddress(
                              kind, head, 1, product, parity) -
                              baseAddress
                        : layout.ropeProductAddress(
                              kind, head, pairBlock, product,
                              parity + tile) -
                              baseAddress;
                    // In the serial Q schedule every head/pair product slot
                    // starts at a fixed interval. Product A lives on the
                    // scratch bank separate from the RoPE table, so its MEM
                    // queues have no intervening table reads. Lower their
                    // complete head/pair domain directly to one Macro sequence.
                    const bool mergeSerialProductWrites =
                        serialQueryProductsFirst && compactProductLayout &&
                        !pairBlockDomain && tokenBlocks == 1 && product < 2 &&
                        productStorageBank(product) == productBank &&
                        productBank != ropeBank;
                    if (mergeSerialProductWrites && (head != 0 || pairBlock != 0))
                      continue;
                    const int64_t serialSlotAddressStride =
                        mergeSerialProductWrites
                            ? layout.ropeProductAddress(kind, 0, 1, product,
                                                        parity) -
                                  baseAddress
                            : 0;
                    for (int64_t destination = 0;
                         destination < memory.hemispheres; ++destination) {
                      const int64_t source = 1 - destination;
                      // The second product pair is launched two cycles later
                      // than the first and exits two columns closer to the
                      // boundary, so all four product streams arrive together.
                      // The target route latency is already added below.
                      const int64_t memoryGroup =
                          slice / target_.streams().mem_slices_per_register_group;
                      const int64_t boundaryLatency =
                          target_.throughput().vxm_alus + memoryGroup;
                      const int64_t vxmSrTraversal =
                          0;
                      const int64_t phase = firstProduct / 2;
                      const int64_t productSource =
                          phase == 0 ? slot : 1 - slot;
                      const int64_t crossTraversal =
                          directSplitRope && source != productSource
                              ? target_.throughput().vxm_alus - 2 - 2 * slot
                              : 0;
                      emitMemDomain(
                          rewriter_, op_.getLoc(),
                          domainOutputCycle +
                              parity * target_.throughput().tile_rows + latency +
                              vxmSrTraversal + crossTraversal,
                          destination * memory.slices_per_hemisphere + slice,
                          "write", baseAddress,
                          source * 8 + 2 + slot * 4 + byte,
                          ropeRowsPerLane, 1, rowAddressStride,
                          "sram", -1, laneCount,
                          laneStride * target_.throughput().tile_rows,
                          laneAddressStride,
                          mergeSerialProductWrites
                              ? op_.getQueryHeads() *
                                    (projectionHeadBlocks / 2)
                              : (pairBlockDomain ? 2 : tokenBlocks),
                          mergeSerialProductWrites
                              ? serialQueryProductSlotCycles
                              : (pairBlockDomain
                                     ? outputCycle -
                                           firstPairProductOutput[productPhase]
                                     : tile),
                          mergeSerialProductWrites
                              ? serialSlotAddressStride
                              : groupAddressStride,
                          productStorageBank(product));
                    }
                  }
                }
              }
            };

            if (serialQueryProductsFirst && emitQueryProducts) {
              const int64_t slot =
                  head * (projectionHeadBlocks / 2) + pairBlock;
              const int64_t scheduled =
                  serialQueryProductBaseCycle +
                  slot * serialQueryProductSlotCycles;
              if (headEnd > scheduled) {
                op_.emitError("serial Q RoPE product slot is too short");
                return -1;
              }
              headEnd = scheduled;
            }
            const int64_t productAConfig = headEnd + 16;
            const int64_t productAInput = productAConfig + 1;
            const int64_t productBConfig =
                productAInput + 2 * projectionCycleSpan +
                (productPipelineLatency - 1) +
                maxProductWriteLatency + maxStagingReadLatency + 1;
            const int64_t productBInput = productBConfig + 1;
            if (emitQueryProducts && !reuseCoefficients) {
              emitRopeProducts(productAConfig, inputHemisphere,
                               outputHemisphere, false);
              emitRopeTableDomain(productAInput, false);
              // Both product phases read the same projection bias vectors.
              emitProjectionBiasDomain(productAInput,
                                       productBInput - productAInput);
              emitProductWriteDomain(
                  0, productAInput + productPipelineLatency);
              emitSourceDomain(0, 32, productAInput, 0);
              emitSourceDomain(1, 40, productAInput, 0);

              emitRopeProducts(productBConfig, inputHemisphere,
                               outputHemisphere, true);
              emitRopeTableDomain(productBInput, true);
              emitProductWriteDomain(
                  2, productBInput + productPipelineLatency);
              emitSourceDomain(1, directSplitRope ? 36 : 32,
                               productBInput, 1);
              emitSourceDomain(0, directSplitRope ? 32 : 40,
                               productBInput, 1);
              if (kind == AttentionProjectionKind::Query &&
                  !serialQueryProductsFirst)
                emitPendingSourceReads(1, pairBlock);
            }
            if (!emitQueryCombine) {
              // Product SRAM has a separate address for every Q head/pair.
              // Finish all source reads before any Query-IW writeback.
              headEnd = std::max(
                  headEnd,
                   productBInput + projectionCycleSpan +
                      productPipelineLatency + maxProductWriteLatency +
                      std::max(maxStagingReadLatency,
                               maxProductReadLatency) + 1);
              continue;
            }

            if (serialQueryProductsFirst) {
              if (serialQueryCombineBaseCycle < 0)
                serialQueryCombineBaseCycle = headEnd;
              const int64_t slot =
                  head * (projectionHeadBlocks / 2) + pairBlock;
              const int64_t scheduled =
                  serialQueryCombineBaseCycle +
                  slot * serialQueryCombineSlotCycles;
              if (headEnd > scheduled) {
                op_.emitError("serial Q RoPE combine slot is too short")
                    << ": head_end=" << headEnd
                    << ", scheduled=" << scheduled
                    << ", slot=" << slot
                    << ", slot_cycles=" << serialQueryCombineSlotCycles;
                return -1;
              }
              headEnd = scheduled;
            }
            const int64_t combineConfig =
                reuseCoefficients ? headEnd :
                serialQueryProductsFirst
                    ? headEnd
                    : productBInput + projectionCycleSpan +
                          (productPipelineLatency - 1) +
                          maxProductWriteLatency +
                          maxProductReadLatency + 1;
            const int64_t combineInput = combineConfig + 1;
            if (pairBlockDomain && pairBlock == 0)
              firstPairCombineInput = combineInput;
            if (serialQueryProductsFirst)
              pendingQueryCombines.push_back(
                  {combineConfig, inputHemisphere, outputHemisphere});
            else
              emitRopeCombine(combineConfig, inputHemisphere,
                              outputHemisphere, 1, 1);
            for (int64_t product = 0; product < 4; ++product) {
              for (int64_t byte = 0; byte < 2; ++byte) {
                const int64_t slice0 = productSlice(product, 0, byte);
                const int64_t slice1 = op_.getSeqLen() > 1
                                           ? productSlice(product, 1, byte)
                                           : slice0;
                const bool paritySplit = slice0 != slice1;
                const int64_t parityCount = paritySplit ? 2 : 1;
                for (int64_t parity = 0; parity < parityCount; ++parity) {
                  const int64_t firstToken = paritySplit ? parity : 0;
                  const int64_t slice =
                      productSlice(product, firstToken, byte);
                  // Query's low products and all Key products use scratch
                  // read queues that are untouched between the two rotary
                  // pair-block combines.  Make pairBlock the outer MEM
                  // counter.  Query's high products share their queues with
                  // the next normal-table read and therefore stay split.
                  const bool pairCombineDomain =
                      pairBlockDomain &&
                      (kind == AttentionProjectionKind::Key || product < 2);
                  if (pairCombineDomain && pairBlock == 0)
                    continue;
                  const int64_t domainPairBlock =
                      pairCombineDomain ? 0 : pairBlock;
                  const int64_t domainCombineInput = pairCombineDomain
                      ? firstPairCombineInput
                      : combineInput;
                  const int64_t address = layout.ropeProductAddress(
                      kind, head, domainPairBlock, product, firstToken);
                  const int64_t laneStride = paritySplit ? 2 : 1;
                  const int64_t rowAddressStride =
                      layout.ropeProductAddress(
                          kind, head, domainPairBlock, product,
                          firstToken + blockRows) -
                      address;
                  const int64_t laneAddressStride =
                      layout.ropeProductAddress(
                          kind, head, domainPairBlock, product,
                          firstToken + laneStride) -
                      address;
                  const int64_t groupAddressStride = pairCombineDomain
                      ? layout.ropeProductAddress(
                            kind, head, 1, product, firstToken) -
                            address
                      : layout.ropeProductAddress(
                            kind, head, pairBlock, product,
                            firstToken + tile) -
                            address;
                  const int64_t laneCount = paritySplit
                      ? std::max<int64_t>(
                            0, (ropeLaneCount - parity + 1) / 2)
                      : ropeLaneCount;
                  // The serial Q combine now reserves one equal-sized slot
                  // per head/pair. All four product scratch banks are read
                  // after the product pass and have no intervening commands.
                  const bool mergeSerialProductReads =
                      serialQueryProductsFirst && compactProductLayout &&
                      !pairBlockDomain && tokenBlocks == 1;
                  if (mergeSerialProductReads &&
                      (head != 0 || pairBlock != 0))
                    continue;
                  const int64_t serialSlotAddressStride =
                      mergeSerialProductReads
                          ? layout.ropeProductAddress(kind, 0, 1, product,
                                                      firstToken) -
                                address
                          : 0;
                  for (int64_t hemisphere = 0;
                       hemisphere < memory.hemispheres; ++hemisphere)
                    emitMemDomain(
                        rewriter_, op_.getLoc(),
                        domainCombineInput + firstToken * tileRows -
                            vxmInputReadLatency(slice),
                        hemisphere * memory.slices_per_hemisphere + slice,
                        "read", address,
                        32 + hemisphere * 16 + product * 2 + byte,
                        ropeRowsPerLane,
                        1, rowAddressStride, "sram", -1, laneCount,
                        laneStride * tileRows, laneAddressStride,
                        mergeSerialProductReads
                            ? op_.getQueryHeads() *
                                  (projectionHeadBlocks / 2)
                            : (pairCombineDomain ? 2 : tokenBlocks),
                        mergeSerialProductReads
                            ? serialQueryCombineSlotCycles
                            : (pairCombineDomain
                                   ? combineInput - firstPairCombineInput
                                   : tile),
                        mergeSerialProductReads
                            ? serialSlotAddressStride
                            : groupAddressStride,
                        productStorageBank(product));
                }
              }
            }

            for (int64_t half = 0; half < 2; ++half) {
              const int64_t reductionBlock = blocks[half];
              const int64_t domainReductionBlock =
                  pairBlockDomain
                      ? half * (projectionHeadBlocks / 2)
                      : reductionBlock;
              for (int64_t byte = 0; byte < 2; ++byte) {
                if (kind == AttentionProjectionKind::Query) {
                  for (int64_t tokenLane = 0; tokenLane < ropeLaneCount;
                       ++tokenLane) {
                    const int64_t slice = layout.queryIwSlices(
                        domainReductionBlock)[2 * tokenLane + byte];
                    const int64_t latency =
                        target_
                            .transport_latency(
                                target::StreamEndpoint::VxmResult,
                                target::StreamEndpoint::Mem,
                                target::StreamDirection::East, slice)
                            .value_or(readLatency(slice));
                    const int64_t currentCycle =
                        combineInput + tokenLane * tileRows +
                        latency + 1;
                    if (!pairBlockDomain || pairBlock != 0) {
                      const int64_t domainCycle =
                          pairBlockDomain
                              ? firstPairCombineInput +
                                    tokenLane * tileRows +
                                    latency + 1
                              : currentCycle;
                      const int64_t baseAddress = layout.queryIwAddress(
                          head, domainReductionBlock, 0, 0);
                      const int64_t pairAddressStride = pairBlockDomain
                          ? layout.queryIwAddress(
                                head, domainReductionBlock + 1, 0, 0) -
                                baseAddress
                          : 0;
                      for (int64_t destination = 0;
                           destination < memory.hemispheres; ++destination) {
                        const int64_t source = 1 - destination;
                        const int64_t queue =
                            destination * memory.slices_per_hemisphere + slice;
                        const int64_t bank =
                            layout.queryIwBank(domainReductionBlock);
                        const int64_t groupCount =
                            pairBlockDomain ? 2 : 1;
                        const int64_t groupInterval = pairBlockDomain
                            ? combineInput - firstPairCombineInput
                            : 1;
                        // After all serial Q products have completed, every
                        // Query-IW queue stays idle between pair/head writes.
                        // Defer those writes to form one three-counter
                        // write domain per physical bank queue. The older serial
                        // path can only join east low-half queues.
                        if (directSplitRope &&
                            kind == AttentionProjectionKind::Query &&
                            tokenBlocks == 1 && !pairBlockDomain &&
                            (serialQueryProductsFirst ||
                             (destination == 0 &&
                              domainReductionBlock <
                                  projectionHeadBlocks / 2))) {
                          pendingQueryIwWrites.push_back(
                              {domainCycle, queue, baseAddress,
                               source * 8 + half * 2 + byte, bank, head,
                               pairBlock});
                        } else {
                          emitMemDomain(
                              rewriter_, op_.getLoc(), domainCycle, queue,
                              "write", baseAddress,
                               source * 8 + half * 2 + byte,
                              ropeRowsPerLane, 1, 1, "sram",
                              -1, tokenBlocks, tile,
                              target_.throughput().tile_rows, groupCount,
                              groupInterval, pairAddressStride, bank);
                          recordRopeMemDomain(
                              queue, bank, domainCycle,
                              ropeRowsPerLane, 1, tokenBlocks,
                              tile, groupCount, groupInterval);
                        }
                      }
                    }
                    headEnd = std::max(
                        headEnd,
                        currentCycle +
                            (ropeRowsPerLane - 1) +
                            (tokenBlocks - 1) * tile + 1);
                  }
                } else {
                  const int64_t slice =
                      layout.keySlices(domainReductionBlock)[byte];
                  const int64_t latency =
                      target_
                          .transport_latency(
                              target::StreamEndpoint::VxmResult,
                              target::StreamEndpoint::Mem,
                              target::StreamDirection::East, slice)
                          .value_or(readLatency(slice));
                  const int64_t currentCycle =
                      combineInput + latency + 1;
                  if (!pairBlockDomain || pairBlock != 0) {
                    const int64_t domainCycle = pairBlockDomain
                        ? firstPairCombineInput +
                              latency + 1
                        : currentCycle;
                    const int64_t baseAddress = layout.keyAddress(
                        head, domainReductionBlock, cacheTokenBlock);
                    const int64_t groupAddressStride = pairBlockDomain
                        ? layout.keyAddress(
                              head, domainReductionBlock + 1,
                              cacheTokenBlock) -
                              baseAddress
                        : tile;
                    for (int64_t destination = 0;
                         destination < memory.hemispheres; ++destination) {
                      const int64_t source = 1 - destination;
                      const int64_t queue =
                          destination * memory.slices_per_hemisphere + slice;
                      const int64_t stream =
                          source * 8 + half * 2 + byte;
                      const int64_t bank =
                          layout.keyBank(domainReductionBlock);
                      if (currentTokens < tile &&
                          tokenBlocks == 1 && !pairBlockDomain) {
                        const int64_t fullRows = currentTokens / blockRows;
                        const int64_t partialLanes =
                            currentTokens % blockRows;
                        const auto emitLaneDomain =
                            [&](int64_t firstLane, int64_t laneCount,
                                int64_t rowCount) {
                              if (laneCount <= 0 || rowCount <= 0)
                                return;
                              emitMemDomain(
                                  rewriter_, op_.getLoc(),
                                  domainCycle + firstLane * tileRows,
                                  queue, "write",
                                  baseAddress + firstLane, stream,
                                  rowCount, 1, blockRows, "sram", -1,
                                  laneCount, tileRows, 1,
                                  1, 1, 0, bank);
                            };
                        emitLaneDomain(0, partialLanes, fullRows + 1);
                        emitLaneDomain(partialLanes,
                                       blockRows - partialLanes,
                                       fullRows);
                      } else {
                        emitMemDomain(
                            rewriter_, op_.getLoc(), domainCycle,
                            queue, "write", baseAddress, stream,
                            tileRows, 1, blockRows, "sram", -1,
                            blockRows, tileRows, 1,
                            pairBlockDomain ? 2 : tokenBlocks,
                            pairBlockDomain
                                ? combineInput - firstPairCombineInput
                                : tile,
                            groupAddressStride, bank);
                      }
                    }
                  }
                  headEnd = std::max(headEnd,
                                     currentCycle + projectionCycleSpan);
                }
              }
            }
            headEnd =
                std::max(headEnd, combineInput + projectionCycleSpan + 1) +
                       maxStagingReadLatency + 1;
          }
          if (kind == AttentionProjectionKind::Key)
            emitPendingSourceReads(projectionHeadBlocks / 2, 0);
          ropeEnd = std::max(ropeEnd, headEnd);
        }
        if (serialQueryProductsFirst &&
            scheduleGroup + 1 == 2 * projectionGroups) {
          std::sort(pendingQueryMirrorTables.begin(),
                    pendingQueryMirrorTables.end(),
                    [](const auto &a, const auto &b) {
                      return std::tie(a.queue, a.bank, a.head) <
                             std::tie(b.queue, b.bank, b.head);
                    });
          for (size_t first = 0; first < pendingQueryMirrorTables.size();) {
            size_t end = first + 1;
            while (end < pendingQueryMirrorTables.size() &&
                   pendingQueryMirrorTables[end].queue ==
                       pendingQueryMirrorTables[first].queue &&
                   pendingQueryMirrorTables[end].bank ==
                       pendingQueryMirrorTables[first].bank)
              ++end;
            const auto &base = pendingQueryMirrorTables[first];
            const int64_t headCount = op_.getQueryHeads();
            const int64_t slot = serialQueryProductSlotCycles;
            const int64_t mergedEnd =
                base.cycle + (2 * headCount - 1) * slot +
                (ropeLaneCount - 1) * target_.throughput().tile_rows +
                ropeRowsPerLane;
            bool affine = end - first == static_cast<size_t>(headCount) &&
                          slot > ropeLaneCount *
                                     target_.throughput().tile_rows &&
                          layout.ropeMirrorAddress(
                              op_.getPositionOffset(), 1) - base.address ==
                              op_.getSeqLen();
            for (size_t index = first; affine && index < end; ++index) {
              const auto &table = pendingQueryMirrorTables[index];
              const int64_t headOffset =
                  static_cast<int64_t>(index - first);
              affine = table.head == headOffset &&
                       table.cycle == base.cycle + 2 * headOffset * slot &&
                       table.pairInterval == slot &&
                       table.address == base.address &&
                       table.stream == base.stream;
            }
            // A MEM ICU cannot switch commands inside this 24-pair domain.
            // Inspect every already emitted command on the physical queue,
            // including reads, writes, and combined write/read descriptors.
            const int64_t hemisphere =
                base.queue / memory.slices_per_hemisphere;
            const int64_t slice =
                base.queue % memory.slices_per_hemisphere;
            for (mlir::Operation &operation : *rewriter_.getInsertionBlock()) {
              if (!affine)
                break;
              auto opHemisphere = operation.getAttrOfType<mlir::IntegerAttr>(
                  "hemisphere");
              auto opSlice =
                  operation.getAttrOfType<mlir::IntegerAttr>("slice");
              auto opBank =
                  operation.getAttrOfType<mlir::IntegerAttr>("bank");
              auto opCycle =
                  operation.getAttrOfType<mlir::IntegerAttr>("cycle");
              if (!opHemisphere || !opSlice || !opCycle ||
                  opHemisphere.getInt() != hemisphere ||
                  opSlice.getInt() != slice ||
                  (opBank ? opBank.getInt() : 0) != base.bank)
                continue;
              const int64_t busyStart = opCycle.getInt();
              int64_t busyEnd = busyStart + 1;
              if (auto transfer = llvm::dyn_cast<MemTransferOp>(&operation)) {
                busyEnd +=
                    (transfer.getGroupCount().value_or(1) - 1) *
                        transfer.getGroupInterval().value_or(1) +
                    (transfer.getWaveCount().value_or(1) - 1) *
                        transfer.getWaveInterval().value_or(1) +
                    (transfer.getRepeatCount() - 1) *
                        transfer.getRepeatInterval();
              } else if (auto count0 =
                             operation.getAttrOfType<mlir::IntegerAttr>(
                                 "count0")) {
                const auto attr = [&](llvm::StringRef name) {
                  return operation
                      .getAttrOfType<mlir::IntegerAttr>(name)
                      .getInt();
                };
                const int64_t outer = count0.getInt() - 1;
                const int64_t inner = attr("count1") - 1;
                busyEnd = busyStart + 1 +
                    std::max(outer * attr("write_cycle_stride0") +
                                 inner * attr("write_cycle_stride1"),
                             attr("read_start_offset") +
                                 outer * attr("read_cycle_stride0") +
                                 inner * attr("read_cycle_stride1"));
              }
              affine = busyEnd <= base.cycle || busyStart >= mergedEnd;
            }
            if (affine) {
              emitMemDomain(rewriter_, op_.getLoc(), base.cycle, base.queue,
                        "read", base.address, base.stream,
                        ropeRowsPerLane, 1, blockRows,
                        "sram", -1, ropeLaneCount,
                        target_.throughput().tile_rows, 1,
                        2 * headCount, slot, 0, base.bank, -1, -1,
                        2, op_.getSeqLen(), 0);
            } else {
              for (size_t index = first; index < end; ++index) {
                const auto &table = pendingQueryMirrorTables[index];
                emitMemDomain(rewriter_, op_.getLoc(), table.cycle,
                          table.queue, "read", table.address,
                          table.stream,
                          ropeRowsPerLane, 1, blockRows,
                          "sram", -1, ropeLaneCount,
                          target_.throughput().tile_rows, 1, 2,
                          table.pairInterval, op_.getSeqLen(), table.bank);
              }
            }
            first = end;
          }
          pendingQueryMirrorTables.clear();
          std::sort(pendingQuerySourceReads.begin(),
                    pendingQuerySourceReads.end(),
                    [](const auto &a, const auto &b) {
                      return std::tie(a.queue, a.bank, a.head, a.pairBlock,
                                      a.phase) <
                             std::tie(b.queue, b.bank, b.head, b.pairBlock,
                                      b.phase);
                    });
          for (size_t first = 0; first < pendingQuerySourceReads.size();) {
            size_t end = first + 1;
            while (end < pendingQuerySourceReads.size() &&
                   pendingQuerySourceReads[end].queue ==
                       pendingQuerySourceReads[first].queue &&
                   pendingQuerySourceReads[end].bank ==
                       pendingQuerySourceReads[first].bank)
              ++end;
            const auto &base = pendingQuerySourceReads[first];
            const int64_t headCount = op_.getQueryHeads();
            const int64_t pairCount = projectionHeadBlocks / 2;
            const bool fullDomain =
                end - first ==
                static_cast<size_t>(headCount * pairCount * 2);
            const int64_t phaseCycleStride =
                fullDomain
                    ? pendingQuerySourceReads[first + 1].cycle - base.cycle
                    : 0;
            const int64_t pairCycleStride =
                fullDomain
                    ? pendingQuerySourceReads[first + 2].cycle - base.cycle
                    : 0;
            const int64_t pairAddressStride =
                fullDomain
                    ? pendingQuerySourceReads[first + 2].address -
                          base.address
                    : 0;
            const int64_t headAddressStride =
                fullDomain && headCount > 1
                    ? pendingQuerySourceReads[first + 2 * pairCount].address -
                          base.address
                    : 0;
            bool affine =
                fullDomain && pairCount == 2 &&
                phaseCycleStride > ropeRowsPerLane - 1 &&
                pairCycleStride > phaseCycleStride +
                                      ropeRowsPerLane - 1;
            for (size_t index = first; affine && index < end; ++index) {
              const auto &read = pendingQuerySourceReads[index];
              const int64_t flatPair = read.head * pairCount + read.pairBlock;
              affine = read.head >= 0 && read.head < headCount &&
                       read.pairBlock >= 0 && read.pairBlock < pairCount &&
                       read.phase >= 0 && read.phase < 2 &&
                       read.stream == base.stream &&
                       read.cycle == base.cycle +
                                         flatPair * pairCycleStride +
                                         read.phase * phaseCycleStride &&
                       read.address == base.address +
                                           read.head * headAddressStride +
                                           read.pairBlock * pairAddressStride;
            }
            if (affine) {
              emitMemDomain(
                  rewriter_, op_.getLoc(), base.cycle, base.queue,
                  "read", base.address, base.stream,
                  ropeRowsPerLane, 1, 1, "sram", -1,
                  2, phaseCycleStride, 0, headCount * pairCount,
                  pairCycleStride, 0, base.bank, -1, -1,
                  pairCount, pairAddressStride, headAddressStride);
            } else {
              for (size_t index = first; index < end; ++index) {
                const auto &read = pendingQuerySourceReads[index];
                emitMemDomain(rewriter_, op_.getLoc(), read.cycle, read.queue,
                          "read", read.address, read.stream,
                          ropeRowsPerLane, 1, 1, "sram", -1,
                          1, 1, 0, 1, 1, 0, read.bank);
              }
            }
            first = end;
          }
          pendingQuerySourceReads.clear();
        }
        if (scheduleGroup + 1 == scheduleGroups) {
          std::sort(pendingQueryIwWrites.begin(), pendingQueryIwWrites.end(),
                    [](const auto &a, const auto &b) {
                      return std::tie(a.queue, a.bank, a.head, a.pairBlock) <
                             std::tie(b.queue, b.bank, b.head, b.pairBlock);
                    });
          for (size_t first = 0; first < pendingQueryIwWrites.size();) {
            size_t end = first + 1;
            while (end < pendingQueryIwWrites.size() &&
                   pendingQueryIwWrites[end].queue ==
                       pendingQueryIwWrites[first].queue &&
                   pendingQueryIwWrites[end].bank ==
                       pendingQueryIwWrites[first].bank)
              ++end;
            const auto &base = pendingQueryIwWrites[first];
            const int64_t headCount = op_.getQueryHeads();
            const bool fullDomain =
                end - first == static_cast<size_t>(headCount * 2);
            const int64_t pairCycleStride =
                fullDomain ? pendingQueryIwWrites[first + 1].cycle - base.cycle
                           : 0;
            const int64_t pairAddressStride =
                fullDomain ? pendingQueryIwWrites[first + 1].address -
                                 base.address
                           : 0;
            const int64_t headCycleStride =
                fullDomain && headCount > 1
                    ? pendingQueryIwWrites[first + 2].cycle - base.cycle
                    : 1;
            const int64_t headAddressStride =
                fullDomain && headCount > 1
                    ? pendingQueryIwWrites[first + 2].address - base.address
                    : 0;
            bool affine =
                fullDomain &&
                pairCycleStride > ropeRowsPerLane - 1 &&
                (headCount == 1 ||
                 headCycleStride > pairCycleStride +
                                       ropeRowsPerLane - 1);
            for (size_t index = first; affine && index < end; ++index) {
              const auto &write = pendingQueryIwWrites[index];
              const int64_t headOffset = write.head;
              affine = write.pairBlock >= 0 && write.pairBlock < 2 &&
                       write.bank == base.bank && write.stream == base.stream &&
                       write.cycle == base.cycle +
                                          headOffset * headCycleStride +
                                          write.pairBlock * pairCycleStride &&
                       write.address == base.address +
                                            headOffset * headAddressStride +
                                            write.pairBlock * pairAddressStride;
            }
            if (affine) {
              emitMemDomain(rewriter_, op_.getLoc(), base.cycle, base.queue,
                        "write", base.address, base.stream,
                        ropeRowsPerLane, 1, 1, "sram", -1,
                        2, pairCycleStride, pairAddressStride, headCount,
                        headCycleStride, headAddressStride, base.bank);
              recordRopeMemDomain(
                  base.queue, base.bank, base.cycle,
                  ropeRowsPerLane, 1, 2, pairCycleStride,
                  headCount, headCycleStride);
            } else {
              for (size_t index = first; index < end; ++index) {
                const auto &write = pendingQueryIwWrites[index];
                emitMemDomain(rewriter_, op_.getLoc(), write.cycle, write.queue,
                          "write", write.address, write.stream,
                          ropeRowsPerLane, 1, 1, "sram", -1,
                          1, 1, 0, 1, 1, 0, write.bank);
                recordRopeMemDomain(write.queue, write.bank, write.cycle,
                                    ropeRowsPerLane, 1, 1, 1,
                                    1, 1);
              }
            }
            first = end;
          }
          // Query combine uses one fixed VXM body for each output
          // hemisphere. The head/pair plan is already timed, so lower each
          // affine hemisphere run directly as one launch domain command.
          std::sort(pendingQueryCombines.begin(),
                    pendingQueryCombines.end(),
                    [](const auto &lhs, const auto &rhs) {
                      return std::tie(lhs.outputHemisphere,
                                      lhs.inputHemisphere, lhs.cycle) <
                             std::tie(rhs.outputHemisphere,
                                      rhs.inputHemisphere, rhs.cycle);
                    });
          for (size_t first = 0; first < pendingQueryCombines.size();) {
            size_t end = first + 1;
            int64_t interval = 1;
            if (end < pendingQueryCombines.size()) {
              const auto &base = pendingQueryCombines[first];
              const auto &next = pendingQueryCombines[end];
              interval = next.cycle - base.cycle;
              if (base.inputHemisphere == next.inputHemisphere &&
                  base.outputHemisphere == next.outputHemisphere &&
                  interval >= op_.getSeqLen()) {
                ++end;
                while (end < pendingQueryCombines.size() &&
                       pendingQueryCombines[end].inputHemisphere ==
                           base.inputHemisphere &&
                       pendingQueryCombines[end].outputHemisphere ==
                           base.outputHemisphere &&
                       pendingQueryCombines[end].cycle -
                               pendingQueryCombines[end - 1].cycle ==
                           interval)
                  ++end;
              } else {
                interval = 1;
              }
            }
            const auto &base = pendingQueryCombines[first];
            emitRopeCombine(base.cycle, base.inputHemisphere,
                            base.outputHemisphere,
                            static_cast<int64_t>(end - first), interval);
            first = end;
          }
          pendingQueryCombines.clear();
        }
        postprocessReady =
            ropeEnd + target_.streams().system_register_columns;
        previousRopeMemUses = std::move(currentRopeMemUses);
        if (!projectionCanOverlap || reuseCoefficients) {
          phaseStart = std::max(phaseStart, postprocessReady);
        }
      }
    }
    return std::max(phaseStart, postprocessReady) + 16;
  }

  const int64_t dualWeightLoadCycles = 2 * weightLoadCycles;
  const int64_t weightLoadLead =
      target_.memory().hemispheres * dualWeightLoadCycles + loadToIw;
  int64_t projectionBlock = 0;
  const auto projectionHead = [&](int64_t, int64_t headBase,
                                  int64_t hemisphere) {
    return headBase + hemisphere;
  };
  for (int64_t projection = 0; projection < 3; ++projection) {
    const auto kind = projectionKind(projection);
    for (int64_t headBase = 0; headBase < projectionHeads[projection];
         headBase += 2) {
      for (int64_t reductionBlock = 0; reductionBlock < hiddenBlocks;
           ++reductionBlock) {
        const int64_t firstCompute =
            reductionBlock == 0
                ? phaseStart + readLatency(layout.weightSlices().back()) +
                      weightLoadLead
                : phaseStart;
        const int64_t dequantStart = firstCompute - weightLoadLead;
        const int64_t weightBuffer =
            projectionBlock % target_.throughput().mxm_weight_buffers;
        for (int64_t hemisphere = 0; hemisphere < 2; ++hemisphere) {
          const int64_t head = projectionHead(projection, headBase, hemisphere);
          if (head >= projectionHeads[projection])
            continue;
          for (int64_t pulse = 0; pulse < dualWeightLoadCycles; ++pulse) {
            const int64_t localMxm = pulse / weightLoadCycles;
            const int64_t column = weightLoadCycles - 1 - pulse % weightLoadCycles;
            const int64_t cycle = dequantStart + hemisphere * dualWeightLoadCycles + pulse;
            const int64_t address = layout.weightAddress(
                kind, head * projectionHeadBlocks + localMxm, reductionBlock,
                localMxm, pulse % weightLoadCycles);
            const int64_t outputBlock =
                head * projectionHeadBlocks + localMxm;
            const auto weightSlices = layout.weightSlices(kind, outputBlock);
            const int64_t weightBank = layout.weightBank(kind, outputBlock);
            const int64_t weightPage = layout.weightPage(kind, outputBlock);
            for (int64_t stream = 0; stream < 8; ++stream) {
              const int64_t slice = weightSlices[stream];
              emitMem(rewriter_, op_.getLoc(),
                      cycle - (localDequant
                                   ? weightReadLatency(slice)
                                   : readLatency(slice)),
                      hemisphere * target_.memory().slices_per_hemisphere +
                          slice,
                      "read", address,
                      (localDequant ? weightStreamBase : 32) + stream,
                      1, 1, 0, "sram",
                      functionArgumentIndex(projectionValues[projection]),
                      weightBank, weightPage);
            }
            if (pulse % weightLoadCycles == 0) {
              if (localDequant)
                emitMxmDequant(rewriter_, op_.getLoc(), cycle,
                    hemisphere * 2 + localMxm,
                    projectionScales[projection], weightLoadCycles, 1,
                    functionArgumentIndex(projectionValues[projection]));
              else
                emitDequant(cycle, hemisphere, localMxm,
                            projectionValues[projection],
                            projectionScales[projection], weightLoadCycles);
            }
            emitMxm(rewriter_, op_.getLoc(), cycle + loadToIw,
                    hemisphere * 2 + localMxm, "iw", weightBuffer, column, 0, 0,
                    1, 1, 0, 1, "stream", true, "block", 0, dataFormat,
                    localDequant ? "int8_dequant_bf16" : llvm::StringRef{},
                    {}, localDequant ? weightStreamBase : -1);
          }
        }

        const bool finalReduction = reductionBlock + 1 == hiddenBlocks;
        int64_t finalWriteEnd = firstCompute;
        // A final-reduction tile reaches MEM after ACC -> VXM and
        // projection-specific transport. The next token tile may
        // reuse those MEM slice ports for its activation read.
        int64_t writebackDelay = 0;
        if (kind == AttentionProjectionKind::Query) {
          for (int64_t reduction = 0; reduction < 2; ++reduction) {
            for (int64_t slice : target_.attention_query_iw_slices(reduction))
              writebackDelay = std::max(writebackDelay, 2 + slice / 4);
          }
        } else if (kind == AttentionProjectionKind::Key) {
          writebackDelay = 2;
        } else {
          for (int64_t reduction = 0; reduction < 2; ++reduction) {
            for (int64_t slice : layout.valuePackSlices(reduction))
              writebackDelay = std::max(
                  writebackDelay,
                  1 + slice / target_.streams().mem_slices_per_register_group);
          }
        }
        const int64_t computeBlockCycles =
            finalReduction
                ? std::max(target_.mxm_block_issue_interval() + tile,
                           target_.throughput().accumulator_to_vxm_latency +
                               tile + writebackDelay + activationLatency)
                : target_.mxm_block_issue_interval();
        for (int64_t tokenBlock = 0; tokenBlock < tokenBlocks; ++tokenBlock) {
          for (int64_t hemisphere = 0; hemisphere < 2; ++hemisphere) {
            const int64_t head = projectionHead(projection, headBase, hemisphere);
            if (head >= projectionHeads[projection])
              continue;
            const int64_t computeCycle =
                firstCompute + tokenBlock * computeBlockCycles;
            const int64_t inputAddress =
                layout.activationAddress(reductionBlock, tokenBlock) +
                (inputDistributed16 ? inputStagingPlacement
                                          .getAs<mlir::IntegerAttr>("base_row")
                                          .getInt()
                                    : 0);
            // The projection address is in MEM, while each MXM owns a much
            // smaller accumulator SRAM. Final reductions drain and clear the
            // token block before the next head reuses these rows.
            const int64_t accumulatorAddress = tokenBlock * tile;
            llvm::SmallVector<int64_t> segmentRows;
            llvm::SmallVector<int64_t> segmentStreams;
            const bool prefetchNextWeight =
                !localDequant && !finalReduction && tokenBlock + 1 == tokenBlocks;
            if (prefetchNextWeight) {
              const int64_t nextFirstCompute =
                  firstCompute + tokenBlocks * computeBlockCycles;
              const int64_t nextDequantStart =
                  nextFirstCompute - weightLoadLead;
              const int64_t switchRow =
                  nextDequantStart + hemisphere * dualWeightLoadCycles + loadToIw - computeCycle;
              if (switchRow > 0) {
                segmentRows.push_back(switchRow);
                segmentStreams.push_back(0);
              }
              const int64_t switchedRows = std::min<int64_t>(
                  target_.throughput().tile_rows, tile - switchRow);
              segmentRows.push_back(switchedRows);
              segmentStreams.push_back(
                  target_.throughput().mxm_load_streams_per_cycle);
              if (switchRow + switchedRows < tile) {
                segmentRows.push_back(tile - switchRow - switchedRows);
                segmentStreams.push_back(0);
              }
            } else {
              segmentRows.push_back(tile);
              segmentStreams.push_back(0);
            }
            const char *destination = finalReduction ? "stream" : "sram";
            int64_t rowOffset = 0;
            for (std::size_t segment = 0; segment < segmentRows.size();
                 ++segment) {
              const int64_t rows = segmentRows[segment];
              const int64_t streamBase = segmentStreams[segment];
              const int64_t segmentCycle = computeCycle + rowOffset;
              if (inputDistributed16 || inputPairPlanar) {
                for (int64_t byte = 0; byte < 2; ++byte) {
                  const auto latency=*target_.transport_latency(
                      target::StreamEndpoint::Mem,target::StreamEndpoint::MxmActivation,
                      target::StreamDirection::East,projectionActivationSlices[byte]);
                  emitMem(rewriter_, op_.getLoc(),
                          segmentCycle - latency,
                          hemisphere * target_.memory().slices_per_hemisphere +
                              projectionActivationSlices[byte],
                          "read", inputAddress + rowOffset, streamBase + byte,
                          rows, 1, 1, "sram", -1,
                          projectionActivationBank);
                }
              } else {
                for (int64_t byte = 0; byte < 4; ++byte) {
                  emitMem(rewriter_, op_.getLoc(),
                          segmentCycle - activationLatency,
                          hemisphere * target_.memory().slices_per_hemisphere +
                              layout.activationSlices()[byte],
                          "read", inputAddress + rowOffset, streamBase + byte,
                          rows, 1, 1, "sram", -1,
                          projectionActivationBank);
                }
              }
              emitMxm(rewriter_, op_.getLoc(), segmentCycle, hemisphere * 2,
                      "compute", weightBuffer, 0, streamBase, 0, rows, 1,
                      accumulatorAddress, 1, destination, true, "block", 0,
                      dataFormat);
              emitMxm(rewriter_, op_.getLoc(), segmentCycle, hemisphere * 2 + 1,
                      "compute", weightBuffer, 0,
                      streamBase + ((inputDistributed16 || inputPairPlanar) ? 0 : 2), 4, rows, 1,
                      accumulatorAddress, 1, destination, true, "block", 0,
                      dataFormat);
              rowOffset += rows;
            }
            if (!finalReduction)
              continue;

            for (int64_t offset = 0; offset < tile; ++offset) {
              const int64_t token = tokenBlock * tile + offset;
              const int64_t vxmCycle =
                  computeCycle +
                  target_.throughput().accumulator_to_vxm_latency + offset;
              if (kind != AttentionProjectionKind::Value) {
                const bool mirrorTable = kind == AttentionProjectionKind::Key;
                const auto tableSlices = mirrorTable
                    ? layout.ropeMirrorSlices() : layout.ropeSlices();
                for (int64_t byte = 0; byte < 4; ++byte) {
                  const int64_t slice = tableSlices[byte];
                  emitMem(
                      rewriter_, op_.getLoc(),
                      vxmCycle +
                          target_.throughput().mxm1_accumulator_latency -
                          readLatency(slice),
                      hemisphere * target_.memory().slices_per_hemisphere +
                          slice,
                      "read",
                      mirrorTable
                          ? layout.ropeMirrorAddress(op_.getPositionOffset() + token, 0)
                          : layout.ropeAddress(op_.getPositionOffset() + token),
                      40 + byte, 1, 1, 0,
                      "sram", -1, mirrorTable ? layout.ropeMirrorBank() : ropeBank);
                }
              }
              if (offset == 0)
                emitRopeOrCast(vxmCycle, hemisphere,
                               kind != AttentionProjectionKind::Value,
                               projectionValues[projection], tile);
              // Final casts turn onto the reverse SR direction and return
              // to the projection's own MEM hemisphere. Physical SR tests
              // place the two RoPE results at ingress+13/+15 (casts at
              // ingress+0/+2); ingress/egress commits add two cycles.
              const int64_t writeCycle =
                  vxmCycle +
                  target_.throughput().mxm1_accumulator_latency +
                  (kind == AttentionProjectionKind::Value ? 2 : 15);
              if (kind == AttentionProjectionKind::Query) {
                const int64_t phase = (token % tile) / 8;
                const int64_t localColumn = token % 8;
                for (int64_t reduction = 0; reduction < 2; ++reduction) {
                  const auto &slices =
                      target_.attention_query_iw_slices(reduction);
                  for (int64_t byte = 0; byte < 2; ++byte) {
                    const int64_t stream = reduction * 2 + byte;
                    const int64_t slice = slices[localColumn * 2 + byte];
                    emitMem(rewriter_, op_.getLoc(), writeCycle + 2 * reduction + slice / 4,
                            hemisphere *
                                    target_.memory().slices_per_hemisphere +
                                slice,
                            "write",
                            layout.queryIwAddress(head, reduction, tokenBlock,
                                                  phase),
                            stream, 1, 1, 0, "sram", -1,
                            layout.queryIwBank(reduction));
                    finalWriteEnd =
                        std::max(finalWriteEnd, writeCycle + 2 * reduction + slice / 4 + 1);
                  }
                }
              } else if (kind == AttentionProjectionKind::Key) {
                for (int64_t byte = 0; byte < 4; ++byte) {
                  const int64_t reduction = byte / 2;
                  const int64_t slice = layout.keySlices(reduction)[byte % 2];
                  const int64_t cycle = writeCycle + 2 * reduction
                      + slice / target_.streams().mem_slices_per_register_group;
                  emitMem(rewriter_, op_.getLoc(), cycle,
                          hemisphere * target_.memory().slices_per_hemisphere +
                              slice,
                          "write", layout.keyAddress(head, reduction,
                              cacheTokenBlock + tokenBlock) + offset, byte, 1, 1, 0,
                          "sram", -1, layout.keyBank(reduction));
                  finalWriteEnd = std::max(finalWriteEnd, cycle + 1);
                }
              } else {
                const int64_t packedStream = (token % 8) * 2;
                const int64_t row = (token % tile) / 8;
                for (int64_t reduction = 0; reduction < 2; ++reduction) {
                  const auto slices = layout.valuePackSlices(reduction);
                  for (int64_t byte = 0; byte < 2; ++byte) {
                    const int64_t slice = slices[packedStream + byte];
                    emitMem(
                        rewriter_, op_.getLoc(),
                        writeCycle + 2 * reduction +
                            slice /
                                target_.streams().mem_slices_per_register_group,
                        hemisphere * target_.memory().slices_per_hemisphere +
                            slice,
                        "write",
                        layout.valuePackAddress(head, reduction,
                                                cacheTokenBlock + tokenBlock,
                                                row),
                        reduction * 2 + byte, 1, 1, 0, "sram", -1,
                        layout.valuePackBank(reduction));
                    finalWriteEnd = std::max(
                        finalWriteEnd,
                        writeCycle + 2 * reduction +
                            slice / target_.streams()
                                        .mem_slices_per_register_group +
                            1);
                  }
                }
              }
            }
          }
        }
        phaseStart = firstCompute + tokenBlocks * computeBlockCycles;
        if (finalReduction)
          phaseStart = std::max(phaseStart, finalWriteEnd);
        ++projectionBlock;
      }
    }
  }

  const auto hemisphereName = [](int64_t hemisphere) {
    return hemisphere == 0 ? "east" : "west";
  };
  const int64_t groups = target_.streams().mem_slices_per_register_group;
  const int64_t headBlocks = op_.getHeadDim() / tile;

  // Projection alternates logical heads across hemispheres. GQA QK work is
  // placed beside the shared KV head, so copy only Q heads whose projection
  // home differs from that KV home.
  int64_t copyCycle = phaseStart + 16;
  const int64_t queryHeadsPerKv = op_.getQueryHeads() / op_.getKvHeads();
  for (int64_t queryHead = 0; queryHead < op_.getQueryHeads(); ++queryHead) {
    const int64_t kvHead = queryHead / queryHeadsPerKv;
    const int64_t source = queryHead % target_.memory().hemispheres;
    const int64_t destination = kvHead % target_.memory().hemispheres;
    if (source == destination)
      continue;
    for (int64_t queryBlock = 0; queryBlock < tokenBlocks; ++queryBlock) {
      for (int64_t reduction = 0; reduction < headBlocks; ++reduction) {
        const auto &slices = layout.queryIwSlices(reduction);
        const int64_t phases = target_.throughput().tile_rows;
        int64_t copyStride = phases;
        for (int64_t stream = 0; stream < static_cast<int64_t>(slices.size());
             ++stream) {
            const int64_t slice = slices[stream];
            // A cross-hemisphere copy keeps its stream direction and crosses
            // the entire VXM. Mirror west-origin queues so every byte enters
            // near its first VALU and has the same end-to-end path length.
            const int64_t bridgeColumn = source == 0
                ? stream : target_.throughput().vxm_alus - 1 - stream;
            emitMem(
                rewriter_, op_.getLoc(),
                copyCycle + 1 - readLatency(slice),
                source * target_.memory().slices_per_hemisphere + slice, "read",
                layout.queryIwAddress(queryHead, reduction, queryBlock, 0),
                32 + stream, phases, 1, 1, "sram", -1,
                layout.queryIwBank(reduction));
            emitVxmConfigured(rewriter_, op_.getLoc(), op_.getInput(),
                    copyCycle, bridgeColumn,
                    "pass", "stream_i8", 32 + stream, 0.0f, "immediate", 0,
                    0.0f, "i8", stream, hemisphereName(source),
                    hemisphereName(source), -1, 8, phases, 1);
            emitMem(
                rewriter_, op_.getLoc(),
                copyCycle + target_.throughput().vxm_alus + 2
                    + slice / groups,
                destination * target_.memory().slices_per_hemisphere + slice,
                "write",
                layout.queryIwAddress(queryHead, reduction, queryBlock, 0),
                stream, phases, 1, 1, "sram", -1,
                layout.queryIwBank(reduction));
            // The next block reuses this slice's sole MEM ICU. Its read may
            // start only after the current block's write run has drained.
            copyStride = std::max(copyStride,
                target_.throughput().vxm_alus + 2
                    + slice / groups + phases
                    + readLatency(slice));
        }
        copyCycle += copyStride;
      }
    }
    copyCycle += 20;
  }

  // K is already in its allocated cache slices. Both MXMs can observe the
  // same activation SR, so QK does not need unplanned copies on slices 0..7.
  return copyCycle + 16;
}

mlir::LogicalResult AttentionScheduleEmitter::emitQk(
    int64_t qkStart, int64_t qkWaveCycles,
    int64_t qkIwToComputeCycles, bool fusedSoftmax) {
  const AttentionMemoryLayout layout(op_, target_);
  const auto placementBank = [&](llvm::StringRef name) {
    const auto placement =
        op_.getMemoryPlan().getAs<mlir::DictionaryAttr>(name);
    const auto bank = placement ? placement.getAs<mlir::IntegerAttr>("bank")
                                : mlir::IntegerAttr{};
    return bank ? bank.getInt() : 0;
  };
  const auto elementType =
      llvm::cast<mlir::RankedTensorType>(op_.getInput().getType())
          .getElementType();
  const llvm::StringRef dataFormat = lpu_16bit_data_format(elementType);
  const int64_t tile = target_.throughput().mxm_rows;
  const int64_t keyBlocks = op_.getKvSeqLen() / tile;
  const int64_t headBlocks = op_.getHeadDim() / tile;
  const int64_t issue = target_.mxm_block_issue_interval();
  const bool wavefront = target_.supports_mxm_weight_activation_overlap() &&
                         target_.throughput().mxm_weight_buffers >= 2 &&
                         target_.throughput().mxms_per_hemisphere == 1;
  const auto reductionComputeCycle = [&](int64_t firstComputeCycle,
                                         int64_t reduction) {
    return firstComputeCycle + reduction * keyBlocks * issue;
  };
  const auto reductionIwCycle = [&](int64_t firstIwCycle,
                                    int64_t firstComputeCycle,
                                    int64_t localMxm, int64_t reduction) {
    const int64_t compute = reductionComputeCycle(firstComputeCycle, reduction);
    return wavefront
               ? compute - qkIwToComputeCycles -
                     localMxm * target_.throughput().tile_rows
               : firstIwCycle
                   + localMxm
                       * (layout.queryIwBank(0) == layout.queryIwBank(1)
                              ? headBlocks * (tile / 8) : 8)
                   + reduction * tile / 8;
  };
  const auto keyReadOwner = [&](std::size_t waveIndex, const auto& work) {
    int64_t owner = work.local_mxm;
    for (const auto& peer : stage_plan_.qk_waves[waveIndex].slots)
      if (peer && peer->hemisphere == work.hemisphere
          && peer->kv_head == work.kv_head)
        owner = std::min(owner, peer->local_mxm);
    return owner;
  };

  // Plan the complete QK input bundle before emitting any IR. Query-IW and
  // Key activation traffic use different MXM paths, but still share one MEM
  // ICU for each (hemisphere, slice, bank).
  ResourceScheduler qkResources;
  const LPUResourceModel resourceModel(target_);
  for (std::size_t waveIndex = 0; waveIndex < stage_plan_.qk_waves.size();
       ++waveIndex) {
    llvm::SmallVector<ResourceWindow, 256> windows;
    const int64_t waveStart =
        qkStart + static_cast<int64_t>(waveIndex) * qkWaveCycles;
    const int64_t firstIwCycle =
        waveStart + target_.throughput().mxm_earliest_iw_cycle +
        *target_.transport_latency(target::StreamEndpoint::Mem,
                                   target::StreamEndpoint::MxmWeight,
                                   target::StreamDirection::East, 0);
    const int64_t firstComputeCycle = firstIwCycle + qkIwToComputeCycles;
    const auto appendRead = [&](int64_t cycle, int64_t duration,
                                int64_t hemisphere, int64_t slice,
                                int64_t bank) {
      windows.push_back(
          {resourceModel.mem_icu(hemisphere, slice, bank), cycle, duration});
      windows.push_back({resourceModel.mem_read_port(
                             hemisphere, slice, bank),
                         cycle, duration});
    };
    for (const auto &work : stage_plan_.qk_waves[waveIndex].slots) {
      if (!work)
        continue;
      for (int64_t reduction = 0; reduction < headBlocks; ++reduction) {
        const int64_t iw = reductionIwCycle(
            firstIwCycle, firstComputeCycle, work->local_mxm, reduction);
        for (int64_t phase = 0; phase < tile / 8; ++phase) {
          for (int64_t slice : layout.queryIwSlices(reduction)) {
            const int64_t latency = *target_.transport_latency(
                target::StreamEndpoint::Mem,
                target::StreamEndpoint::MxmWeight,
                target::StreamDirection::East, slice);
            appendRead(iw + phase - latency, 1, work->hemisphere, slice,
                       layout.queryIwBank(reduction));
          }
        }
        if (keyReadOwner(waveIndex, *work) != work->local_mxm)
          continue;
        for (int64_t keyBlock = 0; keyBlock < keyBlocks; ++keyBlock) {
          const int64_t compute =
              reductionComputeCycle(firstComputeCycle, reduction) +
              keyBlock * issue;
          for (int64_t byte = 0; byte < 2; ++byte) {
            const int64_t slice = layout.keySlices(reduction)[byte];
            const int64_t latency = *target_.transport_latency(
                target::StreamEndpoint::Mem,
                target::StreamEndpoint::MxmActivation,
                target::StreamDirection::East, slice);
            appendRead(compute - latency, tile, work->hemisphere, slice,
                       layout.keyBank(reduction));
          }
        }
      }
    }
    if (!qkResources.try_reserve_at(0, windows)) {
      for (std::size_t lhs = 0; lhs < windows.size(); ++lhs)
        for (std::size_t rhs = lhs + 1; rhs < windows.size(); ++rhs)
          if (windows[lhs].resource == windows[rhs].resource
              && windows[lhs].offset
                  < windows[rhs].offset + windows[rhs].duration
              && windows[rhs].offset
                  < windows[lhs].offset + windows[lhs].duration) {
            op_.emitError("")
                << "QK conflicting resource " << windows[lhs].resource
                << " at [" << windows[lhs].offset << ", "
                << windows[lhs].offset + windows[lhs].duration
                << ") and [" << windows[rhs].offset << ", "
                << windows[rhs].offset + windows[rhs].duration
                << "), wave=" << waveIndex;
            return mlir::failure();
          }
      op_.emitError(
          "QK input placement has an overlapping MEM ICU/read-port bundle");
      return mlir::failure();
    }
  }

  struct PendingQkInputRead {
    int64_t cycle;
    int64_t queue;
    int64_t address;
    int64_t stream;
    int64_t bank;
    int64_t wave;
    int64_t innerCount;
    int64_t middleCount;
    int64_t middleInterval;
    int64_t innerAddressStride;
    int64_t middleAddressStride;
  };
  llvm::SmallVector<PendingQkInputRead, 128> pendingQueryIwReads;
  llvm::SmallVector<PendingQkInputRead, 64> pendingKeyActivationReads;
  const bool mergeQkInputWaves =
      keyBlocks == 1 && headBlocks == 4 &&
      target_.throughput().mxms_per_hemisphere == 1 &&
      stage_plan_.qk_waves.size() > 1;
  bool mergeQkMxmWaves =
      mergeQkInputWaves && wavefront &&
      target_.throughput().mxm_weight_buffers == 2 &&
      qkWaveCycles == headBlocks * issue;
  if (mergeQkMxmWaves) {
    for (const auto &wave : stage_plan_.qk_waves) {
      std::vector<int64_t> perHemisphere(
          static_cast<std::size_t>(target_.memory().hemispheres), 0);
      for (const auto &work : wave.slots) {
        if (!work)
          continue;
        if (work->hemisphere < 0 ||
            work->hemisphere >= target_.memory().hemispheres ||
            work->local_mxm != 0 ||
            layout.scoreAccumulatorAddress(work->query_head,
                                           work->query_block, 0) != 0) {
          mergeQkMxmWaves = false;
          break;
        }
        ++perHemisphere[static_cast<std::size_t>(work->hemisphere)];
      }
      if (!mergeQkMxmWaves ||
          llvm::any_of(perHemisphere,
                       [](int64_t count) { return count != 1; })) {
        mergeQkMxmWaves = false;
        break;
      }
    }
  }
  for (std::size_t waveIndex = 0; waveIndex < stage_plan_.qk_waves.size();
       ++waveIndex) {
    const int64_t waveStart =
        qkStart + static_cast<int64_t>(waveIndex) * qkWaveCycles;
    const int64_t firstIwCycle =
        waveStart + target_.throughput().mxm_earliest_iw_cycle +
        *target_.transport_latency(target::StreamEndpoint::Mem,
                                   target::StreamEndpoint::MxmWeight,
                                   target::StreamDirection::East, 0);
    const int64_t firstComputeCycle = firstIwCycle + qkIwToComputeCycles;
    for (const auto &work : stage_plan_.qk_waves[waveIndex].slots) {
      if (!work)
        continue;
      const int64_t mxm =
          work->hemisphere * target_.throughput().mxms_per_hemisphere +
          work->local_mxm;
      // Direct16 Q weights occupy E0..E15. Keep K activations on the
      // upper east streams so the next Q block can be loaded while the
      // current block computes.
      const int64_t keyOwner = keyReadOwner(waveIndex, *work);
      const int64_t activationStream = 16 + keyOwner * 2;
      const int64_t outputStream = work->local_mxm * 4;
      const int64_t phases = tile / 8;
      const int64_t firstSourcePhase = phases - 1;
      const int64_t firstReductionIw = reductionIwCycle(
          firstIwCycle, firstComputeCycle, work->local_mxm, 0);
      const int64_t iwReductionInterval =
          headBlocks > 1
              ? reductionIwCycle(firstIwCycle, firstComputeCycle,
                                 work->local_mxm, 1) -
                    firstReductionIw
              : 1;
      const int64_t blocksPerRotaryHalf =
          std::max<int64_t>(1, headBlocks / 2);
      for (int64_t reductionBase = 0; reductionBase < headBlocks;
           reductionBase += blocksPerRotaryHalf) {
        const int64_t reductionCount = std::min<int64_t>(
            blocksPerRotaryHalf, headBlocks - reductionBase);
        const auto iwSlices = layout.queryIwSlices(reductionBase);
        const int64_t reductionIw = firstReductionIw +
                                    reductionBase * iwReductionInterval;
        const int64_t queryAddress = layout.queryIwAddress(
            work->query_head, reductionBase, work->query_block,
            firstSourcePhase);
        const int64_t reductionAddressStride =
            reductionCount > 1
                ? layout.queryIwAddress(work->query_head, reductionBase + 1,
                                        work->query_block, firstSourcePhase) -
                      queryAddress
                : 0;
        for (int64_t stream = 0;
             stream < static_cast<int64_t>(iwSlices.size()); ++stream) {
          const int64_t slice = iwSlices[stream];
          const int64_t latency = *target_.transport_latency(
              target::StreamEndpoint::Mem, target::StreamEndpoint::MxmWeight,
              target::StreamDirection::East, slice);
          const int64_t queue =
              work->hemisphere * target_.memory().slices_per_hemisphere +
              slice;
          const int64_t packedStream =
              work->local_mxm * static_cast<int64_t>(iwSlices.size()) +
              stream;
          const int64_t cycle = reductionIw - latency;
          const int64_t bank = layout.queryIwBank(reductionBase);
          // Score results can write the same physical Query-IW queue between
          // waves. Such a queue cannot execute one non-preemptible read domain.
          // Only the first two scaled-score slices receive the MXM result;
          // the other layout slices are unused by this QK score writer.
          const auto scoreWriteSlices =
              layout.scaledScoreSlices(work->local_mxm);
          const bool scoreSharesQueue =
              !fusedSoftmax &&
              bank == placementBank(work->local_mxm == 0 ? "score"
                                                         : "score_mxm1") &&
              (slice == scoreWriteSlices[0] ||
               slice == scoreWriteSlices[1]);
          if (mergeQkInputWaves && reductionCount == 2 &&
              !scoreSharesQueue) {
            pendingQueryIwReads.push_back(
                {cycle, queue, queryAddress, packedStream, bank,
                 static_cast<int64_t>(waveIndex), phases, reductionCount,
                 iwReductionInterval, -1, reductionAddressStride});
          } else {
            emitMemDomain(rewriter_, op_.getLoc(), cycle, queue, "read",
                      queryAddress, packedStream, phases, 1, -1, "sram",
                      -1, reductionCount, iwReductionInterval,
                      reductionAddressStride, 1, 1, 0, bank);
          }
        }
      }

      if (target_.throughput().mxm_weight_buffers <= 2) {
        if (!mergeQkMxmWaves || waveIndex == 0) {
          MxmDomain iwDomain;
          if (mergeQkMxmWaves) {
            iwDomain.repeat_count = phases;
            iwDomain.repeat_interval = 1;
            iwDomain.repeat_weight_column_stride = -1;
            iwDomain.wave_count = headBlocks;
            iwDomain.wave_interval = iwReductionInterval;
            iwDomain.group_count =
                static_cast<int64_t>(stage_plan_.qk_waves.size());
            iwDomain.group_interval = qkWaveCycles;
            iwDomain.weight_buffer_mode = "toggle_dim1";
          } else {
            iwDomain.wave_count = phases;
            iwDomain.wave_interval = 1;
            iwDomain.wave_weight_column_stride = -1;
            iwDomain.group_count = headBlocks;
            iwDomain.group_interval = iwReductionInterval;
            if (headBlocks > 1 &&
                target_.throughput().mxm_weight_buffers == 2)
              iwDomain.weight_buffer_mode = "toggle_dim2";
          }
          emitMxmDomain(
              rewriter_, op_.getLoc(), firstReductionIw, mxm, "iw", 0,
              firstSourcePhase, 0, 0, 0, 1, "stream", true, "block", 0,
              dataFormat, llvm::StringRef{}, llvm::StringRef{}, iwDomain,
              work->local_mxm * 16);
        }
      } else {
        for (int64_t reduction = 0; reduction < headBlocks; ++reduction) {
          MxmDomain iwDomain;
          iwDomain.wave_count = phases;
          iwDomain.wave_interval = 1;
          iwDomain.wave_weight_column_stride = -1;
          emitMxmDomain(
              rewriter_, op_.getLoc(),
              firstReductionIw + reduction * iwReductionInterval, mxm, "iw",
              reduction % target_.throughput().mxm_weight_buffers,
              firstSourcePhase, 0, 0, 0, 1, "stream", true, "block", 0,
              dataFormat, llvm::StringRef{}, llvm::StringRef{}, iwDomain,
              work->local_mxm * 16);
        }
      }
      const int64_t computeReductionInterval = keyBlocks * issue;
      const int64_t keyReductionGroup =
          target_.throughput().mxms_per_hemisphere == 1
              ? blocksPerRotaryHalf
              : 1;
      for (int64_t reduction = 0; reduction < headBlocks;
           reduction += keyReductionGroup) {
        if (keyOwner != work->local_mxm) continue;
        const int64_t reductionCount =
            std::min<int64_t>(keyReductionGroup, headBlocks - reduction);
        const int64_t computeCycle = firstComputeCycle +
                                     reduction * computeReductionInterval;
        for (int64_t byte = 0; byte < 2; ++byte) {
          const int64_t slice = layout.keySlices(reduction)[byte];
          const int64_t latency = *target_.transport_latency(
              target::StreamEndpoint::Mem,
              target::StreamEndpoint::MxmActivation,
              target::StreamDirection::East, slice);
          const int64_t queue =
              work->hemisphere * target_.memory().slices_per_hemisphere +
              slice;
          const int64_t cycle = computeCycle - latency;
          const int64_t address =
              layout.keyAddress(work->kv_head, reduction, 0);
          const int64_t reductionAddressStride =
              reductionCount > 1
                  ? layout.keyAddress(work->kv_head, reduction + 1, 0) -
                        address
                  : 0;
          const int64_t bank = layout.keyBank(reduction);
          if (mergeQkInputWaves && reductionCount == 2) {
            pendingKeyActivationReads.push_back(
                {cycle, queue, address, activationStream + byte, bank,
                 static_cast<int64_t>(waveIndex), tile, reductionCount,
                 computeReductionInterval, 1, reductionAddressStride});
          } else {
            emitMemDomain(rewriter_, op_.getLoc(), cycle, queue, "read",
                      address, activationStream + byte, tile, 1, 1,
                      "sram", -1, keyBlocks, issue, tile,
                      reductionCount, computeReductionInterval,
                      reductionAddressStride, bank);
          }
        }
      }

      if (target_.throughput().mxm_weight_buffers <= 2) {
        if (!mergeQkMxmWaves || waveIndex == 0) {
          MxmDomain computeDomain;
          computeDomain.repeat_count = tile;
          computeDomain.repeat_accumulator_address_stride = 0;
          if (mergeQkMxmWaves) {
            computeDomain.wave_count = headBlocks;
            computeDomain.wave_interval = computeReductionInterval;
            computeDomain.group_count =
                static_cast<int64_t>(stage_plan_.qk_waves.size());
            computeDomain.group_interval = qkWaveCycles;
            computeDomain.weight_buffer_mode = "toggle_dim1";
            computeDomain.terminal_dimension = 1;
          } else {
            computeDomain.wave_count = keyBlocks;
            computeDomain.wave_interval = issue;
            computeDomain.wave_accumulator_address_stride = tile;
            computeDomain.group_count = headBlocks;
            computeDomain.group_interval = computeReductionInterval;
            if (headBlocks > 1 &&
                target_.throughput().mxm_weight_buffers == 2)
              computeDomain.weight_buffer_mode = "toggle_dim2";
            if (headBlocks > 1)
              computeDomain.terminal_dimension = 2;
          }
          if (headBlocks > 1) {
            computeDomain.terminal_accumulator_destination = "stream";
            computeDomain.terminal_accumulator_clear = true;
            computeDomain.terminal_accumulator_output_format = dataFormat;
          }
          emitMxmDomain(
              rewriter_, op_.getLoc(), firstComputeCycle, mxm, "compute", 0,
              0, activationStream, outputStream,
              layout.scoreAccumulatorAddress(work->query_head,
                                             work->query_block, 0),
              1, headBlocks == 1 ? "stream" : "sram", headBlocks == 1,
              "block", 0, dataFormat, llvm::StringRef{},
              headBlocks == 1 ? dataFormat : "fp32", computeDomain);
        }
      } else {
        for (int64_t reduction = 0; reduction < headBlocks; ++reduction) {
          const bool finalReduction = reduction + 1 == headBlocks;
          MxmDomain computeDomain;
          computeDomain.repeat_count = tile;
          computeDomain.repeat_accumulator_address_stride = 0;
          computeDomain.wave_count = keyBlocks;
          computeDomain.wave_interval = issue;
          computeDomain.wave_accumulator_address_stride = tile;
          emitMxmDomain(
              rewriter_, op_.getLoc(),
              firstComputeCycle + reduction * computeReductionInterval, mxm,
              "compute", reduction % target_.throughput().mxm_weight_buffers,
              0, activationStream, outputStream,
              layout.scoreAccumulatorAddress(work->query_head,
                                             work->query_block, 0),
              1, finalReduction ? "stream" : "sram", finalReduction,
              "block", 0, dataFormat, llvm::StringRef{},
              finalReduction ? dataFormat : "fp32", computeDomain);
        }
      }

      if (!fusedSoftmax) {
        const int64_t finalComputeCycle =
            firstComputeCycle + (headBlocks - 1) * computeReductionInterval;
        // Tail softmax consumes compact 16-bit scores. The final partial
        // converts in the accumulator and clears the row while streaming.
        for (int64_t byte = 0; byte < 2; ++byte) {
          const int64_t slice =
              layout.scaledScoreSlices(work->local_mxm)[byte];
          const auto latency = target_.transport_latency(
              target::StreamEndpoint::MxmResult,
              target::StreamEndpoint::Mem, target::StreamDirection::West,
              slice);
          if (!latency)
            continue;
          emitMemDomain(
              rewriter_, op_.getLoc(),
              finalComputeCycle + target_.mxm_first_result_latency() + *latency,
              work->hemisphere * target_.memory().slices_per_hemisphere + slice,
              "write",
              layout.scoreAddress(work->query_head, work->query_block, 0),
              32 + outputStream + byte, tile, 1, 1, "sram", -1, keyBlocks,
              issue, tile, 1, 1, 0,
              placementBank(work->local_mxm == 0 ? "score" : "score_mxm1"));
        }
      }
    }
  }
  // Each physical Query-IW or K-activation queue sees one input domain per
  // Each physical Query-IW or K-activation queue sees one input domain per
  // QK wave. The wave plan has already reserved the exact FU issue windows;
  // emit a single outer loop only when the whole per-queue sequence is
  // affine in both time and SRAM address.
  const auto emitPendingQkInputs = [&](auto &pending) {
    std::sort(pending.begin(), pending.end(), [](const auto &a, const auto &b) {
      return std::tie(a.queue, a.bank, a.wave) <
             std::tie(b.queue, b.bank, b.wave);
    });
    for (size_t first = 0; first < pending.size();) {
      size_t end = first + 1;
      while (end < pending.size() &&
             pending[end].queue == pending[first].queue &&
             pending[end].bank == pending[first].bank)
        ++end;
      const auto &base = pending[first];
      const int64_t waveCount =
          static_cast<int64_t>(stage_plan_.qk_waves.size());
      const bool fullDomain =
          end - first == static_cast<size_t>(waveCount);
      const int64_t outerAddressStride =
          fullDomain ? pending[first + 1].address - base.address : 0;
      bool affine = fullDomain && base.wave == 0 &&
                    base.middleCount == 2 && base.middleInterval > 0 &&
                    qkWaveCycles >= base.middleInterval * base.middleCount;
      for (size_t index = first; affine && index < end; ++index) {
        const auto &read = pending[index];
        const int64_t wave = static_cast<int64_t>(index - first);
        affine = read.wave == wave && read.stream == base.stream &&
                 read.innerCount == base.innerCount &&
                 read.middleCount == base.middleCount &&
                 read.middleInterval == base.middleInterval &&
                 read.innerAddressStride == base.innerAddressStride &&
                 read.middleAddressStride == base.middleAddressStride &&
                 read.cycle == base.cycle + wave * qkWaveCycles &&
                 read.address ==
                     base.address + wave * outerAddressStride;
      }
      if (affine) {
        emitMemDomain(rewriter_, op_.getLoc(), base.cycle, base.queue, "read",
                  base.address, base.stream, base.innerCount, 1,
                  base.innerAddressStride, "sram", -1, base.middleCount,
                  base.middleInterval, base.middleAddressStride,
                  waveCount, qkWaveCycles, outerAddressStride, base.bank);
      } else {
        for (size_t index = first; index < end; ++index) {
          const auto &read = pending[index];
          emitMemDomain(rewriter_, op_.getLoc(), read.cycle, read.queue, "read",
                    read.address, read.stream, read.innerCount, 1,
                    read.innerAddressStride, "sram", -1, read.middleCount,
                    read.middleInterval, read.middleAddressStride,
                    1, 1, 0, read.bank);
        }
      }
      first = end;
    }
  };
  emitPendingQkInputs(pendingQueryIwReads);
  emitPendingQkInputs(pendingKeyActivationReads);
  return mlir::success();
}

} // namespace ftlpu::compiler::schedule
