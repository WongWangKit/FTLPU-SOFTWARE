#include "ftlpu/compiler/Target/vxm_chain_lowering.hpp"
#include "ftlpu/compiler/Target/legacy_mxm_encoding.hpp"
#include "ftlpu/compiler/Target/native_w8_tile.hpp"
#include "ftlpu/vxm/program.hpp"
#include "ftlpu/compiler/Dialect/Command/IR/command_dialect.hpp"
#include "ftlpu/compiler/Dialect/Command/Transforms/macro_command_materializer.hpp"
#include "ftlpu/compiler/Dialect/Schedule/IR/schedule_dialect.hpp"
#include "ftlpu/compiler/Dialect/Stream/IR/stream_dialect.hpp"
#include "ftlpu/compiler/Support/float_format.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/compiler/Transforms/passes.hpp"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/DenseSet.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>

namespace ftlpu::compiler {
namespace {

constexpr int64_t kMaxRepeatCount = 1023;
constexpr int64_t kMaxRepeatInterval = 255;
constexpr int64_t kMinRepeatStride = -2048;
constexpr int64_t kMaxRepeatStride = 2047;

llvm::SmallVector<int64_t> placement_slices(mlir::DictionaryAttr placement)
{
    llvm::SmallVector<int64_t> result;
    for (mlir::Attribute attribute : placement.getAs<mlir::ArrayAttr>("slices"))
        result.push_back(llvm::cast<mlir::IntegerAttr>(attribute).getInt());
    return result;
}

int64_t placement_integer(mlir::DictionaryAttr placement, llvm::StringRef name)
{
    return placement.getAs<mlir::IntegerAttr>(name).getInt();
}

int64_t placement_integer_or(mlir::DictionaryAttr placement,
    llvm::StringRef name, int64_t fallback)
{
    if (auto value = placement.getAs<mlir::IntegerAttr>(name))
        return value.getInt();
    return fallback;
}

int64_t mem_queue(const target::LPUTargetModel& target,
    int64_t hemisphere, int64_t slice, int64_t bank)
{
    return hemisphere * target.memory().slices_per_hemisphere
            * target.memory().banks_per_slice
        + slice * target.memory().banks_per_slice + bank;
}

mlir::StringAttr placement_hemisphere(mlir::DictionaryAttr placement,
    mlir::DictionaryAttr address)
{
    if (auto hemisphere = placement.getAs<mlir::StringAttr>("hemisphere"))
        return hemisphere;
    return address.getAs<mlir::StringAttr>("hemisphere");
}

llvm::StringRef element_type_name(mlir::Type type)
{
    auto integer = llvm::dyn_cast<mlir::IntegerType>(type);
    // The binding transports opaque weight bytes. IW selects their interpretation.
    if (llvm::isa<mlir::Float8E4M3FNType>(type)) return "i8";
    if (integer && integer.getWidth() == 8) return "i8";
    if (integer && integer.getWidth() == 32) return "i32";
    if (type.isF16()) return "f16";
    if (type.isBF16()) return "bf16";
    if (type.isF32()) return "f32";
    return "unsupported";
}

int64_t element_type_bytes(mlir::Type type)
{
    if (llvm::isa<mlir::Float8E4M3FNType>(type)) return 1;
    if (auto integer = llvm::dyn_cast<mlir::IntegerType>(type))
        return (integer.getWidth() + 7) / 8;
    if (is_lpu_16bit_float(type)) return 2;
    if (type.isF32()) return 4;
    return 0;
}

std::optional<int64_t> source_binding_index(mlir::Value value)
{
    llvm::SmallVector<mlir::Value> pending {value};
    llvm::SmallDenseSet<mlir::Value, 16> visited;
    std::optional<int64_t> result;
    while (!pending.empty()) {
        mlir::Value current = pending.pop_back_val();
        if (!visited.insert(current).second) continue;
        if (auto argument = llvm::dyn_cast<mlir::BlockArgument>(current)) {
            const int64_t index = argument.getArgNumber();
            if (result && *result != index) return std::nullopt;
            result = index;
            continue;
        }
        mlir::Operation* defining = current.getDefiningOp();
        if (!defining) continue;
        if (auto binding = llvm::dyn_cast<schedule::BindingOp>(defining)) {
            if (binding.getAccess() != "input") continue;
            const int64_t index = binding.getIndex();
            if (result && *result != index) return std::nullopt;
            result = index;
            continue;
        }
        for (mlir::Value operand : defining->getOperands())
            pending.push_back(operand);
    }
    return result;
}

void create_binding(mlir::OpBuilder& builder, mlir::Location location,
    int64_t index, llvm::StringRef access, llvm::StringRef role,
    llvm::StringRef name, int64_t readyCycle, mlir::RankedTensorType type,
    int64_t bytes, mlir::DictionaryAttr placement,
    llvm::StringRef initializer = "none",
    mlir::DictionaryAttr initializerConfig = {})
{
    llvm::SmallVector<mlir::Attribute> shape;
    for (int64_t dimension : type.getShape())
        shape.push_back(builder.getI64IntegerAttr(dimension));
    mlir::OperationState state(location, command::BindingOp::getOperationName());
    state.addAttributes({
        builder.getNamedAttr("index", builder.getI64IntegerAttr(index)),
        builder.getNamedAttr("access", builder.getStringAttr(access)),
        builder.getNamedAttr("role", builder.getStringAttr(role)),
        builder.getNamedAttr("name", builder.getStringAttr(name)),
        builder.getNamedAttr(
            "ready_cycle", builder.getI64IntegerAttr(readyCycle)),
        builder.getNamedAttr(
            "initializer", builder.getStringAttr(initializer)),
        builder.getNamedAttr("initializer_config",
            initializerConfig
                ? initializerConfig
                : builder.getDictionaryAttr({})),
        builder.getNamedAttr("shape", builder.getArrayAttr(shape)),
        builder.getNamedAttr("element_type", builder.getStringAttr(element_type_name(type.getElementType()))),
        builder.getNamedAttr("bytes", builder.getI64IntegerAttr(bytes)),
        builder.getNamedAttr("placement", placement),
    });
    builder.create(state);
}

VxmLaneOperation parse_schedule_vxm_operation(llvm::StringRef value)
{
    if (value == "pass" || value == "bypass" || value == "cast")
        return VxmAluOpcode::Bypass;
    if (value == "add") return VxmAluOpcode::Add;
    if (value == "subtract") return VxmAluOpcode::Subtract;
    if (value == "multiply") return VxmAluOpcode::Multiply;
    if (value == "fma" || value == "fms")
        throw std::runtime_error(
            "VXM ISA has no FMA/FMS; lower to multiply plus add/subtract");
    if (value == "negate") return VxmAluOpcode::Negate;
    if (value == "max") return VxmAluOpcode::Max;
    if (value == "exp") return VxmSpecialAluOpcode::Exp;
    if (value == "reciprocal" || value == "divide")
        return VxmSpecialAluOpcode::Reciprocal;
    if (value == "rsqrt") return VxmSpecialAluOpcode::Rsqrt;
    if (value == "log") return VxmSpecialAluOpcode::Log;
    throw std::runtime_error(
        "Schedule IR VXM operation is not implemented by the current CModel");
}

std::size_t as_size(int64_t value, llvm::StringRef field)
{
    if (value < 0)
        throw std::runtime_error((field + " must be non-negative").str());
    return static_cast<std::size_t>(value);
}

AffineLoopDomain loop_3d(int64_t cycle, int64_t innerCount,
    int64_t innerInterval, int64_t middleCount = 1,
    int64_t middleInterval = 1, int64_t outerCount = 1,
    int64_t outerInterval = 1)
{
    // A zero stride is harmless for a singleton schedule dimension, but the
    // physical ICU packet reserves zero as an invalid encoding. Canonicalize
    // unused dimensions here instead of making each schedule emitter invent a
    // dummy interval.
    const auto encodedInterval = [](int64_t count, int64_t interval) {
        return count == 1 && interval == 0 ? int64_t {1} : interval;
    };
    return AffineLoopDomain {
        as_size(cycle, "start cycle"),
        {as_size(innerCount, "inner count"),
            as_size(middleCount, "middle count"),
            as_size(outerCount, "outer count")},
        {as_size(encodedInterval(innerCount, innerInterval),
             "inner interval"),
            as_size(encodedInterval(middleCount, middleInterval),
                "middle interval"),
            as_size(encodedInterval(outerCount, outerInterval),
                "outer interval")},
    };
}

MemAddressPattern mem_address_3d(mlir::Operation* operation,
    std::size_t baseAddress, int64_t innerStride, int64_t middleStride,
    int64_t affineOuterStride)
{
    const auto outerGroupSize =
        operation->getAttrOfType<mlir::IntegerAttr>("outer_group_size");
    if (!outerGroupSize)
        return MemAddressPattern::Affine(baseAddress,
            {innerStride, middleStride, affineOuterStride});
    const auto outerInnerStride =
        operation->getAttrOfType<mlir::IntegerAttr>("outer_inner_stride");
    const auto outerGroupStride =
        operation->getAttrOfType<mlir::IntegerAttr>("outer_group_stride");
    if (!outerInnerStride || !outerGroupStride)
        throw std::runtime_error(
            "blocked MEM address fields must be specified together");
    return MemAddressPattern::BlockedOuter(baseAddress, innerStride,
        middleStride,
        as_size(outerGroupSize.getInt(), "MEM outer group size"),
        outerInnerStride.getInt(), outerGroupStride.getInt());
}

MxmDataFormat mxm_data_format(llvm::StringRef value)
{
    if (value == "bf16") return MxmDataFormat::BFloat16;
    if (value == "fp16") return MxmDataFormat::Float16;
    throw std::runtime_error("MXM data format must be fp16 or bf16");
}

MxmAccumulatorOutputFormat mxm_accumulator_format(llvm::StringRef value)
{
    if (value == "bf16") return MxmAccumulatorOutputFormat::BFloat16;
    if (value == "fp32") return MxmAccumulatorOutputFormat::Float32;
    throw std::runtime_error("MXM accumulator format must be fp32 or bf16");
}

MxmAccumulatorDestination mxm_destination(llvm::StringRef value)
{
    return value == "stream"
        ? MxmAccumulatorDestination::Stream
        : MxmAccumulatorDestination::Sram;
}

MxmWeightInputMode mxm_weight_input_mode(llvm::StringRef value)
{
    if (value == "fp8_dequant_bf16") return MxmWeightInputMode::Fp8DequantBf16;
    if (value == "packed_fp4_ue8m0") return legacy_mxm_fp4_mode();
    return value == "int8_dequant_bf16"
        ? MxmWeightInputMode::Int8DequantBf16
        : MxmWeightInputMode::Direct16;
}

MxmBufferSelection mxm_buffer_mode(llvm::StringRef value)
{
    if (value.empty() || value == "fixed") return MxmBufferSelection::Fixed;
    if (value == "toggle_dim0") return MxmBufferSelection::ToggleDimension0;
    if (value == "toggle_dim1") return MxmBufferSelection::ToggleDimension1;
    if (value == "toggle_dim2") return MxmBufferSelection::ToggleDimension2;
    throw std::runtime_error(
        "MXM buffer mode must be fixed or toggle_dim0/1/2");
}

void require_materialized(mlir::LogicalResult result,
    llvm::StringRef unit, const std::string& error)
{
    if (mlir::failed(result))
        throw std::runtime_error(("invalid direct " + unit +
            " lowering: " + llvm::StringRef(error)).str());
}

VxmCastTarget parse_schedule_vxm_cast_target(llvm::StringRef value)
{
    if (value == "fp32") return VxmCastTarget::Float32;
    if (value == "fp16") return VxmCastTarget::Float16;
    if (value == "bf16") return VxmCastTarget::BFloat16;
    if (value == "i8") return VxmCastTarget::Int8;
    throw std::runtime_error("unsupported Schedule IR VXM cast target");
}

void create_vxm_command(mlir::OpBuilder& builder, schedule::VxmOp op)
{
    target::validateVxmChainControls(op);
    const auto contiguous = op.getRepeatInterval() == 1;
    const bool contiguousWaves = contiguous
        && op.getWaveInterval().value_or(1) == op.getRepeatCount();
    const int64_t runCount = contiguousWaves
        ? op.getRepeatCount() * op.getWaveCount().value_or(1) : op.getRepeatCount();
    const int64_t launches = contiguous ? 1 : op.getRepeatCount();
    for (int64_t wave = 0; wave < (contiguousWaves ? 1 : op.getWaveCount().value_or(1)); ++wave) {
        for (int64_t launch = 0; launch < launches; ++launch) {
            mlir::OperationState state(op.getLoc(), command::VxmOp::getOperationName());
            state.addAttributes(op->getAttrs());
            state.attributes.erase("wave_count");
            state.attributes.erase("wave_interval");
            state.attributes.set("cycle", builder.getI64IntegerAttr(op.getCycle()
                + wave * op.getWaveInterval().value_or(1)
                + launch * op.getRepeatInterval()));
            state.attributes.set("repeat_count", builder.getI64IntegerAttr(
                contiguous ? runCount : 1));
            state.attributes.set("repeat_interval", builder.getI64IntegerAttr(1));
            builder.create(state);
        }
    }
}

mlir::LogicalResult create_sxm_command(mlir::OpBuilder& builder,
    schedule::SxmOp op)
{
    SxmInstruction instruction {};
    if (op.getPermuteMap().size() != instruction.permute_map.size()) {
        op.emitError("SXM permute map has ") << op.getPermuteMap().size()
            << " lanes, but this CModel/compiler binary was built for "
            << instruction.permute_map.size() << " lanes";
        return mlir::failure();
    }
    instruction.opcode = op.getOpcode() == "transpose"
        ? SxmOpcode::Transpose : SxmOpcode::Permute;
    if (op.getOutputRow())
        instruction.output_row =
            static_cast<std::size_t>(*op.getOutputRow());
    if (op.getInputRow())
        instruction.input_row =
            static_cast<std::size_t>(*op.getInputRow());
    if (op.getOutputTile())
        instruction.output_tile =
            static_cast<std::size_t>(*op.getOutputTile());
    for (mlir::Attribute stream : op.getSourceStreams())
        instruction.src_streams.push_back(SxmStreamId {
            static_cast<std::size_t>(
                llvm::cast<mlir::IntegerAttr>(stream).getInt())});
    for (mlir::Attribute stream : op.getDestinationStreams())
        instruction.dst_streams.push_back(SxmStreamId {
            static_cast<std::size_t>(
                llvm::cast<mlir::IntegerAttr>(stream).getInt())});
    if (instruction.opcode == SxmOpcode::Permute) {
        for (std::size_t lane = 0;
             lane < instruction.permute_map.size(); ++lane) {
            const auto value = llvm::cast<mlir::IntegerAttr>(
                op.getPermuteMap()[lane]).getInt();
            instruction.permute_map[lane] = value < 0
                ? SxmInstruction::kZeroFill
                : static_cast<std::size_t>(value);
        }
    }
    const auto run = SxmLaunchDomain::Launch(
        static_cast<std::size_t>(op.getCycle()),
        {static_cast<std::size_t>(op.getRepeatCount().value_or(1)),
            static_cast<std::size_t>(op.getWaveCount().value_or(1))},
        {static_cast<std::size_t>(op.getRepeatInterval().value_or(1)),
            static_cast<std::size_t>(op.getWaveInterval().value_or(1))},
        std::move(instruction),
        static_cast<std::size_t>(op->getAttrOfType<mlir::IntegerAttr>(
            "permute_map_stride")
                ? op->getAttrOfType<mlir::IntegerAttr>(
                    "permute_map_stride").getInt()
                : 0));
    std::string error;
    if (mlir::failed(command::materializeSxmMacroCommand(builder,
            op.getLoc(), op.getOpcode() == "transpose",
            static_cast<std::size_t>(op.getHemisphere()), run, &error))) {
        op.emitError("cannot lower SXM launch domain: ") << error;
        return mlir::failure();
    }
    return mlir::success();
}

void create_mem_transfer_command(mlir::OpBuilder& builder,
    schedule::MemTransferOp op, const target::LPUTargetModel& target)
{
    const auto loop = loop_3d(op.getCycle(), op.getRepeatCount(),
        op.getRepeatInterval(), op.getWaveCount().value_or(1),
        op.getWaveInterval().value_or(1), op.getGroupCount().value_or(1),
        op.getGroupInterval().value_or(1));
    const auto address = mem_address_3d(op.getOperation(),
        as_size(op.getAddress(), "MEM address"),
        static_cast<int64_t>(op.getAddressStride()),
        static_cast<int64_t>(op.getWaveAddressStride().value_or(0)),
        static_cast<int64_t>(op.getGroupAddressStride().value_or(0)));
    const auto stream = StreamId::from_packed(
        as_size(op.getPackedStream(), "MEM stream"));
    auto instruction = op.getOpcode() == "read"
        ? MemAddressDomain::Read(loop, address, stream)
        : op.getOpcode() == "write_tap"
        ? MemAddressDomain::WriteTap(loop, address, stream)
        : MemAddressDomain::Write(loop, address, stream);
    if (op.getOpcode() == "gather") {
        instruction.opcode = MemDomainOperation::Gather;
        instruction.map_stream = op->getAttrOfType<mlir::IntegerAttr>("map_stream").getInt();
    }
    instruction.delay3 = op.getDelay3().value_or(false);
    std::string error;
    require_materialized(command::materializeMemMacroCommand(builder,
        op.getLoc(), as_size(mem_queue(target, op.getHemisphere(),
            op.getSlice(), op.getBank().value_or(0)), "MEM queue"),
        instruction, op.getAddressBinding().value_or(-1),
        op.getAddressBindingAccess().value_or(""), &error),
        "MEM cycle " + std::to_string(op.getCycle()) + " stream " +
            std::to_string(op.getPackedStream()), error);
}

void create_mem_write_read_2d_command(mlir::OpBuilder& builder,
    schedule::MemWriteRead2DOp op, const target::LPUTargetModel& target)
{
    MemTransferPairDomain instruction{};
    instruction.counts = {
        as_size(op.getCount0(), "MEM write/read inner count"),
        as_size(op.getCount1(), "MEM write/read outer count")};
    instruction.write_cycle_strides = {
        as_size(op.getWriteCycleStride0(), "MEM write stride 0"),
        as_size(op.getWriteCycleStride1(), "MEM write stride 1")};
    instruction.read_cycle_strides = {
        as_size(op.getReadCycleStride0(), "MEM read stride 0"),
        as_size(op.getReadCycleStride1(), "MEM read stride 1")};
    instruction.read_start_offset =
        as_size(op.getReadStartOffset(), "MEM read start offset");
    instruction.base_address = as_size(op.getAddress(), "MEM address");
    instruction.address_strides = {
        static_cast<int64_t>(op.getAddressStride0()),
        static_cast<int64_t>(op.getAddressStride1())};
    instruction.write_stream = as_size(op.getWriteStream(), "MEM write stream");
    instruction.read_stream_base =
        as_size(op.getReadStreamBase(), "MEM read stream base");
    instruction.read_stream_outer_stride =
        static_cast<int64_t>(op.getReadStreamOuterStride());
    const auto queue = mem_queue(target, op.getHemisphere(),
        op.getSlice(), op.getBank());
    std::string error;
    require_materialized(command::materializeMemTransferPair(builder,
        op.getLoc(), as_size(op.getCycle(), "MEM write/read cycle"),
        as_size(queue, "MEM write/read queue"), instruction, &error),
        "MEM write/read", error);
}

void create_mxm_issue_command(mlir::OpBuilder& builder, schedule::MxmIssueOp op)
{
    if (op.getOpcode() == "is_load_activation"
        || op.getOpcode() == "is_stream_compute") {
        // Keep the decode MXM fields explicit in Command IR. The final Macro
        // materializer consumes their affine schedule directly; the
        // binary lowering encodes this op directly and never reconstructs it
        // from per-cycle FU issues.
        mlir::OperationState state(op.getLoc(),
            command::MxmOp::getOperationName());
        state.addAttributes({
            builder.getNamedAttr("cycle", op.getCycleAttr()),
            builder.getNamedAttr("queue", op.getUnitIdAttr()),
            builder.getNamedAttr("opcode", op.getOpcodeAttr()),
            builder.getNamedAttr("weight_buffer", op.getWeightBufferAttr()),
            builder.getNamedAttr("weight_column", op.getWeightColumnAttr()),
            builder.getNamedAttr("activation_stream_base",
                op.getActivationStreamBaseAttr()),
            builder.getNamedAttr("output_stream_base",
                op.getOutputStreamBaseAttr()),
            builder.getNamedAttr("repeat_count", op.getRepeatCountAttr()),
            builder.getNamedAttr("repeat_interval",
                op.getRepeatIntervalAttr()),
            builder.getNamedAttr("accumulator_address",
                op.getAccumulatorAddressAttr()),
            builder.getNamedAttr("accumulator_row_stride",
                op.getAccumulatorRowStrideAttr()),
            builder.getNamedAttr("accumulator_destination",
                op.getAccumulatorDestinationAttr()),
            builder.getNamedAttr("accumulator_clear",
                op.getAccumulatorClearAttr()),
        });
        const auto copy = [&](llvm::StringRef name) {
            if (auto attr = op->getAttr(name)) state.addAttribute(name, attr);
        };
        copy("data_format");
        copy("accumulator_output_format");
        copy("weight_load_mode");
        copy("weight_inner_column");
        copy("weight_input_mode");
        copy("weight_stream_base");
        copy("is_mode");
        copy("wave_count");
        copy("wave_interval");
        copy("wave_weight_column_stride");
        copy("wave_accumulator_address_stride");
        copy("group_count");
        copy("group_interval");
        builder.create(state);
        return;
    }
    const auto loop = loop_3d(op.getCycle(), op.getRepeatCount(),
        op.getRepeatInterval(), op.getWaveCount().value_or(1),
        op.getWaveInterval().value_or(1), op.getGroupCount().value_or(1),
        op.getGroupInterval().value_or(1));
    const auto queue = as_size(op.getUnitId(), "MXM queue");
    std::string error;
    if (op.getOpcode() == "iw") {
        const bool columnLoad = op.getWeightLoadMode().value_or("block") == "vector";
        auto instruction = MxmLoadDomain::Load(loop,
            as_size(op.getWeightBuffer(), "weight buffer"),
            mxm_buffer_mode(op.getWeightBufferMode().value_or("fixed")),
            as_size(op.getWeightColumn(), "weight column"),
            {static_cast<int64_t>(
                 op.getRepeatWeightColumnStride().value_or(0)),
                static_cast<int64_t>(
                    op.getWaveWeightColumnStride().value_or(0)),
                static_cast<int64_t>(
                    op.getGroupWeightColumnStride().value_or(0))},
            as_size(op.getWeightStreamBase().value_or(0),
                "weight stream base"),
            mxm_weight_input_mode(
                op.getWeightInputMode().value_or("direct16")));
        if (columnLoad) {
            instruction.opcode = MxmLoadDomainOperation::LoadColumn;
            instruction.weight_column_base = instruction.weight_column_base * hw::kLanesPerTile
                + op.getWeightInnerColumn().value_or(0);
        }
        require_materialized(command::materializeMxmLoadMacroCommand(builder,
            op.getLoc(), queue, instruction, &error), "MXM load", error);
        return;
    }
    const auto destination = mxm_destination(op.getAccumulatorDestination());
    const auto outputFormat = mxm_accumulator_format(
        op.getAccumulatorOutputFormat().value_or("fp32"));
    if (op.getOpcode() == "accumulator_read") {
        auto instruction = MxmComputeDomain::AccumulatorRead(loop,
            as_size(op.getOutputStreamBase(), "MXM output stream"),
            as_size(op.getAccumulatorAddress(), "accumulator address"),
            {static_cast<int64_t>(
                 op.getRepeatAccumulatorAddressStride().value_or(0)),
                static_cast<int64_t>(
                    op.getWaveAccumulatorAddressStride().value_or(0)),
                static_cast<int64_t>(
                    op.getGroupAccumulatorAddressStride().value_or(0))},
            op.getAccumulatorClear(), outputFormat, destination);
        require_materialized(command::materializeMxmComputeMacroCommand(builder,
            op.getLoc(), queue, instruction, &error), "MXM accumulator read",
            error);
        return;
    }
    if (op.getOpcode() != "compute")
        throw std::runtime_error("unsupported direct MXM opcode");
    const MxmComputeMode mode {destination, op.getAccumulatorClear(),
        outputFormat};
    const MxmComputeMode terminalMode {
        mxm_destination(op.getTerminalAccumulatorDestination().value_or(
            op.getAccumulatorDestination())),
        op.getTerminalAccumulatorClear().value_or(op.getAccumulatorClear()),
        mxm_accumulator_format(
            op.getTerminalAccumulatorOutputFormat().value_or(
                op.getAccumulatorOutputFormat().value_or("fp32")))};
    auto instruction = MxmComputeDomain::Compute(loop,
        as_size(op.getWeightBuffer(), "weight buffer"),
        mxm_buffer_mode(op.getWeightBufferMode().value_or("fixed")),
        as_size(op.getActivationStreamBase(), "activation stream"),
        as_size(op.getOutputStreamBase(), "output stream"),
        as_size(op.getAccumulatorAddress(), "accumulator address"),
        {static_cast<int64_t>(
             op.getRepeatAccumulatorAddressStride().value_or(0)),
            static_cast<int64_t>(
                op.getWaveAccumulatorAddressStride().value_or(0)),
            static_cast<int64_t>(
                op.getGroupAccumulatorAddressStride().value_or(0))},
        as_size(op.getAccumulatorRowStride(), "accumulator row stride"),
        mxm_data_format(op.getDataFormat().value_or("fp16")), mode,
        static_cast<std::size_t>(op.getTerminalDimension().value_or(
            MxmComputeDomain::kNoTerminalDimension)), terminalMode);
    require_materialized(command::materializeMxmComputeMacroCommand(builder,
        op.getLoc(), queue, instruction, &error), "MXM compute", error);
}

void create_mxm_dequant_command(
    mlir::OpBuilder& builder, schedule::MxmDequantOp op)
{
    auto fu = MxmDequantInstruction::Scale(static_cast<float>(op.getScaleAttr().getValueAsDouble()));
    if(auto source=op->getAttrOfType<mlir::IntegerAttr>("scale_load_stream"))
        fu=legacy_scale_command(true, as_size(source.getInt(),"MXM scale stream"));
    else if(op->hasAttr("use_scale_register"))
        fu=legacy_scale_command(false);
    auto instruction = MxmDequantDomain::Dequant(
        loop_3d(op.getCycle(), op.getRepeatCount(), op.getRepeatInterval(),
            op.getWaveCount().value_or(1),
            op.getWaveInterval().value_or(1),
            op.getGroupCount().value_or(1),
            op.getGroupInterval().value_or(1)),
        fu);
    std::string error;
    require_materialized(command::materializeMxmDequantMacroCommand(builder,
        op.getLoc(), as_size(op.getUnitId(), "MXM dequant queue"),
        instruction, op.getScaleBinding().value_or(-1), &error),
        "MXM dequant", error);
}

void lower_native_w8_tiles(mlir::OpBuilder& builder, mlir::Location loc,
    llvm::ArrayRef<schedule::NativeW8TileOp> tiles)
{
    std::map<uint32_t, MxmProgram> programs;
    const auto bounded = [](uint64_t value, uint64_t limit) -> uint32_t {
        if (value > limit) throw std::invalid_argument("native W8 schedule field out of range");
        return static_cast<uint32_t>(value);
    };
    for (auto op : tiles) {
        MxmProgram route;
        route.unit = bounded(op.getUnitId(), hw::kMxmCount - 1);
        route.result_stream = bounded(op.getResultStream(), 63);
        route.weight_q_stream = bounded(op.getWeightStream(), 31);
        const auto params = op.getParameterStreams();
        if (params.size() != route.parameter_streams.size())
            throw std::invalid_argument("MXM requires five parameter stream bindings");
        std::copy(params.begin(), params.end(), route.parameter_streams.begin());
        auto [it, first] = programs.try_emplace(route.unit, route);
        auto& program = it->second;
        if (route.result_stream != program.result_stream || route.weight_q_stream != program.weight_q_stream ||
            route.parameter_streams != program.parameter_streams)
            throw std::invalid_argument("MXM stream bindings changed inside one invocation");
        const auto cycle = bounded(op.getCycle(), UINT32_MAX);
        const auto edge = [&](uint64_t offset) { return cycle + bounded(offset, UINT32_MAX - cycle); };
        rtl::BackendOperation backend;
        if (op.getBackend() == "direct_out") backend = rtl::BackendOperation::DirectOut;
        else if (op.getBackend() == "store") backend = rtl::BackendOperation::Store;
        else if (op.getBackend() == "acc_store") backend = rtl::BackendOperation::AccStore;
        else if (op.getBackend() == "acc_out") backend = rtl::BackendOperation::AccOut;
        else throw std::invalid_argument("unknown native MXM backend operation");
        const auto format = op->getAttrOfType<mlir::StringAttr>("weight_format");
        if (format && format.getValue() != "raw_bf16" && format.getValue() != "int8" &&
            format.getValue() != "fp8_e4m3fn")
            throw std::invalid_argument("unknown native WS weight format");
        const bool raw = format && format.getValue() == "raw_bf16";
        append_native_ws_tile(program, {raw ? 0u : cycle, edge(op.getLoadOffset()), edge(op.getComputeOffset()),
            bounded(op.getTokens(), UINT32_MAX), static_cast<uint8_t>(bounded(op.getActivationStream(), 63)),
            op.getBuffer(), backend, static_cast<uint16_t>(bounded(op.getAccumulatorRow(), UINT16_MAX)),
            op.getBf16Output(), raw ? rtl::WeightFormat::RawBf16 :
                format && format.getValue()=="fp8_e4m3fn" ? rtl::WeightFormat::Fp8E4M3Fn : rtl::WeightFormat::Int8});
    }
    for (const auto& [unit, program] : programs) {
        const auto words = encode_mxm_program_image({program, 1, false});
        llvm::SmallVector<int32_t> payload(words.begin(), words.end());
        mlir::OperationState state(loc, command::NativeMxmProgramOp::getOperationName());
        state.addAttribute("words", builder.getDenseI32ArrayAttr(payload));
        builder.create(state);
    }
}

void lower_native_vxm_frames(mlir::OpBuilder& builder, mlir::Location loc,
    llvm::ArrayRef<schedule::NativeVxmFramesOp> domains)
{
    if (domains.empty()) return;
    VxmProgram program;
    for (auto op : domains) {
        auto local = op.getLocalWords();
        auto immediate = op.getImmediateBits();
        const auto mask = op.getImmediateMask();
        if (op.getGlobalWord() > UINT16_MAX || op.getActiveMask() > UINT8_MAX ||
            mask > UINT8_MAX || local.size() != 8 || (immediate && immediate->size() != 8) ||
            (mask && !immediate))
            throw std::invalid_argument("invalid native VXM resident configuration");
        VxmCommand command;
        auto& config = command.resident.config;
        config.global = rtl::VxmGlobalConfig::decode(static_cast<uint16_t>(op.getGlobalWord()));
        for (unsigned q = 0; q < 8; ++q) {
            if (static_cast<uint32_t>(local[q]) > UINT8_MAX)
                throw std::invalid_argument("native VXM local word exceeds one byte");
            config.active[q] = (op.getActiveMask() >> q) & 1;
            config.words[q] = static_cast<uint8_t>(local[q]);
            if ((mask >> q) & 1) command.immediate[q] = static_cast<uint32_t>((*immediate)[q]);
        }
        auto repeat = op->getAttrOfType<mlir::IntegerAttr>("resident_count");
        auto spacing = op->getAttrOfType<mlir::IntegerAttr>("resident_interval");
        if (repeat || spacing || op->hasAttr("accumulate") || op->hasAttr("output_each")) {
            const bool reduce = op->hasAttrOfType<mlir::UnitAttr>("accumulate");
            const bool stream = op->hasAttrOfType<mlir::UnitAttr>("output_each");
            if (!repeat || !spacing || repeat.getInt()<1 || repeat.getInt()>1023 ||
                spacing.getInt()<1 || spacing.getInt()>255 || reduce == stream)
                throw std::invalid_argument("invalid resident VXM repeat domain");
            command.resident.count = repeat.getInt();
            command.resident.interval = spacing.getInt();
            command.resident.accumulate = reduce;
            command.resident.output_each = stream;
        }
        validate_vxm_command(command);
        const auto frames = op.getFrames(), interval = op.getFrameInterval(), start = op.getCycle();
        if (!frames || frames > kVxmProgramMaxRuns - program.runs.size())
            throw std::invalid_argument("independent VXM frames exceed one 4096-command native image; split at a drained boundary");
        if (!interval || start > UINT32_MAX || (frames - 1) > (UINT32_MAX - start) / interval)
            throw std::invalid_argument("invalid native VXM frame schedule");
        // Each outer frame accepts a fresh configuration. The inner domain
        // streams independent words or reduces them to a single result.
        for (uint64_t frame = 0; frame < frames; ++frame)
            program.runs.push_back({static_cast<uint32_t>(start + frame * interval), command, false});
    }
    llvm::sort(program.runs, [](const auto& a, const auto& b) { return a.start < b.start; });
    const auto words = encode_vxm_program_image(program);
    mlir::OperationState state(loc, command::NativeVxmProgramOp::getOperationName());
    state.addAttribute("words", builder.getDenseI32ArrayAttr(llvm::SmallVector<int32_t>(words.begin(), words.end())));
    builder.create(state);
}

class ScheduleToCommandPass final
    : public mlir::PassWrapper<ScheduleToCommandPass,
          mlir::OperationPass<mlir::func::FuncOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ScheduleToCommandPass)

    llvm::StringRef getArgument() const final { return "ftlpu-schedule-to-command"; }
    llvm::StringRef getDescription() const final
    {
        return "Lowers cycle-accurate Schedule IR to ICU queue Command IR";
    }

    void runOnOperation() final
    {
        mlir::func::FuncOp function = getOperation();
        bool has_commands = false;
        function.walk([&](command::NativeMxmProgramOp) { has_commands = true; });
        function.walk([&](command::NativeVxmProgramOp) { has_commands = true; });
        function.walk([&](command::MemOp) { has_commands = true; });
        function.walk([&](command::MemBundleOp) {
            has_commands = true;
        });
        function.walk([&](command::MxmOp) { has_commands = true; });
        function.walk([&](command::MxmDequantOp) {
            has_commands = true;
        });
        function.walk([&](command::VxmOp) { has_commands = true; });
        function.walk([&](command::SxmOp) { has_commands = true; });
        function.walk([&](command::MacroOp) { has_commands = true; });
        if (has_commands) {
            function.emitError("Command IR has already been generated");
            signalPassFailure();
            return;
        }

        llvm::SmallVector<schedule::MemReadOp> reads;
        llvm::SmallVector<schedule::MxmLoadOp> loads;
        llvm::SmallVector<schedule::MxmComputeOp> computes;
        llvm::SmallVector<schedule::MxmAccumulatorReadOp> accumulator_reads;
        llvm::SmallVector<schedule::VxmOp> vxms;
        llvm::SmallVector<schedule::SxmOp> sxms;
        llvm::SmallVector<schedule::MemTransferOp> mem_transfers;
        llvm::SmallVector<schedule::MemWriteRead2DOp> mem_write_reads;
        llvm::SmallVector<schedule::MxmIssueOp> mxm_issues;
        llvm::SmallVector<schedule::NativeW8TileOp> native_tiles;
        llvm::SmallVector<schedule::NativeVxmFramesOp> native_frames;
        function.walk([&](schedule::NativeVxmFramesOp op) { native_frames.push_back(op); });
        function.walk([&](schedule::NativeW8TileOp op) { native_tiles.push_back(op); });
        llvm::SmallVector<schedule::MxmDequantOp> mxm_dequants;
        llvm::SmallVector<schedule::BindingOp> bindings;
        llvm::SmallVector<schedule::TimelineOp> timelines;
        llvm::SmallVector<schedule::MemWriteOp> writes;
        llvm::SmallVector<schedule::MxmAccumulateOp> accumulates;
        function.walk([&](schedule::MemReadOp op) {
            reads.push_back(op);
        });
        function.walk([&](schedule::MxmLoadOp op) {
            loads.push_back(op);
        });
        function.walk([&](schedule::MxmComputeOp op) {
            computes.push_back(op);
        });
        function.walk([&](schedule::MxmAccumulatorReadOp op) {
            accumulator_reads.push_back(op);
        });
        function.walk([&](schedule::VxmOp op) {
            vxms.push_back(op);
        });
        function.walk([&](schedule::SxmOp op) {
            sxms.push_back(op);
        });
        function.walk([&](schedule::MemTransferOp op) {
            mem_transfers.push_back(op);
        });
        function.walk([&](schedule::MemWriteRead2DOp op) {
            mem_write_reads.push_back(op);
        });
        function.walk([&](schedule::MxmIssueOp op) {
            mxm_issues.push_back(op);
        });
        function.walk([&](schedule::MxmDequantOp op) {
            mxm_dequants.push_back(op);
        });
        function.walk([&](schedule::BindingOp op) {
            bindings.push_back(op);
        });
        function.walk([&](schedule::TimelineOp op) {
            timelines.push_back(op);
        });
        function.walk([&](schedule::MemWriteOp op) {
            writes.push_back(op);
        });
        function.walk([&](schedule::MxmAccumulateOp op) {
            accumulates.push_back(op);
        });
        if (reads.empty() && loads.empty() && computes.empty()
            && accumulator_reads.empty() && vxms.empty() && sxms.empty()
            && mem_transfers.empty() && mxm_issues.empty() && native_tiles.empty() && native_frames.empty()
            && mem_write_reads.empty()
            && mxm_dequants.empty()
            && bindings.empty() && timelines.empty() && writes.empty()
            && accumulates.empty()) {
            function.emitError("requires Schedule IR operations");
            signalPassFailure();
            return;
        }

        auto target_model =
            target::LPUTargetModel::from_operation(function);
        if (mlir::failed(target_model)) {
            signalPassFailure();
            return;
        }
        const target::LPUTargetModel& target = *target_model;
        mlir::OpBuilder builder(&getContext());
        builder.setInsertionPointToStart(&function.getBody().front());
        try {
            if (!native_frames.empty() && !vxms.empty())
                throw std::invalid_argument("one VXM cannot execute compact and native programs in the same image");
            lower_native_vxm_frames(builder, function.getLoc(), native_frames);
            lower_native_w8_tiles(builder, function.getLoc(), native_tiles);
        } catch (const std::exception& error) {
            function.emitError(error.what());
            signalPassFailure();
            return;
        }
        for (auto tile : native_tiles) tile.erase();
        for (auto frame : native_frames) frame.erase();
        llvm::SmallDenseSet<unsigned> bound_inputs;
        int64_t outputReadyCycle = 0;
        for (schedule::MemWriteOp write : writes)
            outputReadyCycle = std::max(
                outputReadyCycle,
                static_cast<int64_t>(
                    write.getCycle()
                    + (write.getGroupCount().value_or(1) - 1)
                        * write.getGroupInterval().value_or(1)
                    + (write.getWaveCount().value_or(1) - 1)
                        * write.getWaveInterval().value_or(1)
                    + write.getDuration()));
        for (schedule::BindingOp binding : bindings) {
            const auto placement = binding.getPlacement();
            const auto denseRole = placement.getAs<mlir::StringAttr>("dense_attention_role");
            const auto layoutKind = placement.getAs<mlir::StringAttr>("kind");
            if (binding.getAccess() == "internal"
                && binding.getInitializer().value_or("none") == "none"
                && denseRole && denseRole.getValue() == "query"
                && layoutKind && layoutKind.getValue() == "fp16_query_iw") {
                // Query IW is a compiler-owned view over explicit MEM
                // addresses, not a host-loadable tensor layout. Its native
                // Read/Write domains already encode every address. Keep
                // the SSA anchor until FU lowering, but do not invent a
                // runtime packing layout for this uninitialized workspace.
                bool runtimeReference = static_cast<bool>(placement.get("prefetch_ready_cycle"));
                function.walk([&](mlir::Operation* operation) {
                    if (auto index = operation->getAttrOfType<mlir::IntegerAttr>("address_binding"))
                        runtimeReference |= index.getInt() == binding.getIndex();
                });
                for (auto read : reads)
                    runtimeReference |= source_binding_index(read.getInput())
                        == std::optional<int64_t>(binding.getIndex());
                if (runtimeReference) {
                    binding.emitError("compiler-only Query IW view has a runtime binding reference");
                    signalPassFailure();
                    return;
                }
                continue;
            }
            if (binding.getAccess() == "input"
                && !bound_inputs.insert(binding.getIndex()).second)
                continue;
            auto type = llvm::cast<mlir::RankedTensorType>(
                binding.getValue().getType());
            create_binding(builder, binding.getLoc(), binding.getIndex(),
                binding.getAccess(), binding.getRole(),
                binding.getName().value_or(binding.getRole()),
                binding.getReadyCycle().value_or(
                    binding.getAccess() == "output"
                        ? outputReadyCycle : 0),
                type,
                binding.getBytes(), binding.getPlacement(),
                binding.getInitializer().value_or("none"),
                binding.getInitializerConfig().value_or(
                    builder.getDictionaryAttr({})));
        }
        for (schedule::TimelineOp timeline : timelines) {
            mlir::OperationState state(
                timeline.getLoc(), command::TimelineOp::getOperationName());
            state.addAttributes({
                builder.getNamedAttr("name", timeline.getNameAttr()),
                builder.getNamedAttr("start", timeline.getStartAttr()),
                builder.getNamedAttr("end", timeline.getEndAttr()),
            });
            builder.create(state);
        }
        struct WeightPageInterval {
            int64_t binding;
            int64_t page;
            int64_t bank;
            int64_t ready{std::numeric_limits<int64_t>::max()};
            int64_t release{0};
            bool runtimePrefetch{false};
            mlir::Location location;
            std::optional<int64_t> syncGroup;
        };
        std::map<std::tuple<int64_t, int64_t, int64_t>,
            WeightPageInterval> weightPages;
        // A future invocation's input has no FU consumer in this function.
        // Its compiler-declared deadline still authors MEM_WRITE_SYNC in the
        // idle bank; runtime supplies only DDR addresses and completion events.
        for (schedule::BindingOp binding : bindings) {
            const auto ready = binding.getPlacement().getAs<mlir::IntegerAttr>("prefetch_ready_cycle");
            if (!ready) continue;
            const auto bank = placement_integer_or(binding.getPlacement(), "bank", 0);
            weightPages.emplace(std::tuple{binding.getIndex(), int64_t{0}, bank},
                WeightPageInterval{static_cast<int64_t>(binding.getIndex()), 0, bank, ready.getInt(),
                    ready.getInt()+1, true, binding.getLoc()});
        }
        for (schedule::MemReadOp read : reads) {
            const auto page = read.getPlacement()
                .getAs<mlir::IntegerAttr>("weight_page");
            if (!page) continue;
            const auto binding = source_binding_index(read.getInput());
            if (!binding) {
                read.emitError(
                    "paged weight read must resolve to one input binding");
                signalPassFailure();
                return;
            }
            const int64_t bank = placement_integer_or(
                read.getPlacement(), "bank", 0);
            auto [position, inserted] = weightPages.try_emplace(
                std::tuple {*binding, page.getInt(), bank},
                WeightPageInterval {*binding, page.getInt(), bank,
                    std::numeric_limits<int64_t>::max(), 0,
                    false, read.getLoc()});
            auto& interval = position->second;
            if (const auto group = read.getPlacement()
                    .getAs<mlir::IntegerAttr>("weight_sync_group")) {
                if (interval.syncGroup && *interval.syncGroup != group.getInt()) {
                    read.emitError("one weight page spans inconsistent readiness groups");
                    signalPassFailure();
                    return;
                }
                interval.syncGroup = group.getInt();
            }
            if (const auto bindingPlacement = read.getPlacement()
                    .getAs<mlir::DictionaryAttr>("binding_placement"))
                if (const auto runtimePrefetch = bindingPlacement
                        .getAs<mlir::BoolAttr>("runtime_prefetch"))
                    interval.runtimePrefetch =
                        interval.runtimePrefetch
                        || runtimePrefetch.getValue();
            interval.ready = std::min<int64_t>(
                interval.ready, read.getCycle());
            interval.release = std::max<int64_t>(interval.release,
                read.getCycle()
                    + (read.getGroupCount().value_or(1) - 1)
                        * read.getGroupInterval().value_or(1)
                    + (read.getWaveCount().value_or(1) - 1)
                        * read.getWaveInterval().value_or(1)
                    + (read.getDuration() - 1) * read.getRepeatInterval().value_or(1) + 1);
        }
        for (schedule::MemTransferOp transfer : mem_transfers) {
            const auto page = transfer.getWeightPage();
            if (!page) continue;
            const auto binding = transfer.getAddressBinding();
            if (!binding) {
                transfer.emitError(
                    "paged weight transfer must resolve to one input binding");
                signalPassFailure();
                return;
            }
            const int64_t bindingIndex = static_cast<int64_t>(*binding);
            const int64_t pageIndex = static_cast<int64_t>(*page);
            const int64_t bank = transfer.getBank().value_or(0);
            auto [position, inserted] = weightPages.try_emplace(
                std::tuple {bindingIndex, pageIndex, bank},
                WeightPageInterval {bindingIndex, pageIndex, bank,
                    std::numeric_limits<int64_t>::max(), 0,
                    false, transfer.getLoc()});
            auto& interval = position->second;
            if (const auto policy = transfer->getAttrOfType<mlir::BoolAttr>("runtime_prefetch"))
                interval.runtimePrefetch |= policy.getValue();
            const int64_t endCycle = transfer.getCycle()
                + (transfer.getGroupCount().value_or(1) - 1)
                    * transfer.getGroupInterval().value_or(1)
                + (transfer.getWaveCount().value_or(1) - 1)
                    * transfer.getWaveInterval().value_or(1)
                + (transfer.getRepeatCount() - 1)
                    * transfer.getRepeatInterval()
                + 1;
            interval.ready = std::min<int64_t>(
                interval.ready, transfer->getAttrOfType<mlir::IntegerAttr>("weight_ready_cycle")
                    ? transfer->getAttrOfType<mlir::IntegerAttr>("weight_ready_cycle").getInt()
                    : transfer.getCycle());
            interval.release = std::max<int64_t>(
                interval.release, endCycle);
        }
        // Normalize a compiler-declared dependency group before authoring
        // SYNC/MEM_WRITE_SYNC. Runtime only waits for all transfers in that
        // epoch; it does not infer projection relationships or predict DDR.
        std::map<int64_t, int64_t> groupReady;
        for (const auto& [key, interval] : weightPages) {
            if (!interval.syncGroup) continue;
            auto [it, inserted] = groupReady.emplace(*interval.syncGroup, interval.ready);
            if (!inserted) it->second = std::min(it->second, interval.ready);
        }
        for (auto& [key, interval] : weightPages)
            if (interval.syncGroup) interval.ready = groupReady.at(*interval.syncGroup);
        builder.setInsertionPointToStart(&function.getBody().front());
        for (const auto& [key, interval] : weightPages) {
            (void)key;
            // Direct MEM_3D domains carry their address binding rather than
            // an SSA MemRead's binding_placement. Preserve the input binding's
            // prefetch policy for both forms of lowering.
            bool runtimePrefetch = interval.runtimePrefetch;
            for (schedule::BindingOp binding : bindings) {
                if (binding.getAccess() != "input"
                    || binding.getIndex() != interval.binding)
                    continue;
                if (const auto prefetch = binding.getPlacement()
                        .getAs<mlir::BoolAttr>("runtime_prefetch"))
                    runtimePrefetch = runtimePrefetch || prefetch.getValue();
            }
            mlir::OperationState state(interval.location,
                command::WeightPageOp::getOperationName());
            state.addAttributes({
                builder.getNamedAttr("binding_index",
                    builder.getI64IntegerAttr(interval.binding)),
                builder.getNamedAttr("page_index",
                    builder.getI64IntegerAttr(interval.page)),
                builder.getNamedAttr("bank",
                    builder.getI64IntegerAttr(interval.bank)),
                builder.getNamedAttr("ready_cycle",
                    builder.getI64IntegerAttr(interval.ready)),
                builder.getNamedAttr("release_cycle",
                    builder.getI64IntegerAttr(interval.release)),
            });
            if (runtimePrefetch)
                state.addAttribute("runtime_prefetch",
                    builder.getBoolAttr(true));
            builder.create(state);
        }
        for (schedule::MemReadOp read : reads) {
            // A closed-form schedule can read a value through route/write
            // aliases rather than directly from the function argument.  The
            // FU command still carries the original address binding, so the
            // runtime-visible binding table must use the same SSA source
            // resolution.  Requiring a unique source keeps intermediate
            // tensors (or values derived from multiple inputs) internal.
            const auto inputIndex = source_binding_index(read.getInput());
            if (!inputIndex
                || !bound_inputs.insert(*inputIndex).second)
                continue;
            auto type = llvm::cast<mlir::RankedTensorType>(
                read.getInput().getType());
            const int64_t bindingBytes = type.getNumElements()
                * element_type_bytes(type.getElementType());
            mlir::DictionaryAttr bindingPlacement =
                read.getPlacement().getAs<mlir::DictionaryAttr>(
                    "binding_placement");
            if (!bindingPlacement)
                bindingPlacement = read.getPlacement();
            create_binding(builder, read.getLoc(),
                *inputIndex, "input",
                *inputIndex == 0
                    ? "activation"
                    : "weight",
                "arg" + std::to_string(*inputIndex), 0,
                type, bindingBytes, bindingPlacement);
        }
        llvm::SmallDenseSet<mlir::Value> returnedValues;
        function.walk([&](mlir::func::ReturnOp op) {
            for (mlir::Value value : op.getOperands())
                returnedValues.insert(value);
        });
        int64_t outputIndex = 0;
        for (schedule::MemWriteOp write : writes) {
            if (!returnedValues.contains(write.getOutput()))
                continue;
            auto type = llvm::cast<mlir::RankedTensorType>(
                write.getOutput().getType());
            mlir::DictionaryAttr explicitBinding =
                write.getPlacement().getAs<mlir::DictionaryAttr>(
                    "binding_placement");
            mlir::NamedAttrList placement(explicitBinding
                    ? explicitBinding
                    : write.getPlacement());
            if (auto slices =
                    write.getPlacement().getAs<mlir::ArrayAttr>(
                        "binding_slices"))
                placement.set("slices", slices);
            if (auto count =
                    write.getPlacement().getAs<mlir::IntegerAttr>(
                        "binding_instruction_count"))
                placement.set("instruction_count", count);
            placement.set(
                "base_row", builder.getI64IntegerAttr(0));
            create_binding(builder, write.getLoc(), outputIndex++,
                "output", "result", "result",
                write.getCycle()
                    + (write.getGroupCount().value_or(1) - 1)
                        * write.getGroupInterval().value_or(1)
                    + (write.getWaveCount().value_or(1) - 1)
                        * write.getWaveInterval().value_or(1)
                    + write.getDuration(), type,
                type.getNumElements()
                    * element_type_bytes(type.getElementType()),
                placement.getDictionary(&getContext()));
        }
        llvm::SmallVector<int64_t> loadRepeatCounts;
        loadRepeatCounts.reserve(loads.size());
        for (schedule::MxmLoadOp load : loads) {
            int64_t repeatCount = load.getDuration();
            if (auto read =
                    load.getInput()
                        .getDefiningOp<schedule::MemReadOp>())
                repeatCount = placement_integer(
                    read.getPlacement(), "instruction_count");
            if (load.getWeightLoadMode().value_or("block") == "vector")
                repeatCount = load.getDuration();
            loadRepeatCounts.push_back(repeatCount);
        }
        for (schedule::MemTransferOp transfer : mem_transfers) {
            builder.setInsertionPointAfter(transfer);
            create_mem_transfer_command(builder, transfer, target);
            transfer.erase();
        }
        for (schedule::MemWriteRead2DOp transfer : mem_write_reads) {
            builder.setInsertionPointAfter(transfer);
            create_mem_write_read_2d_command(builder, transfer, target);
            transfer.erase();
        }
        for (schedule::MxmIssueOp mxm : mxm_issues) {
            builder.setInsertionPointAfter(mxm);
            create_mxm_issue_command(builder, mxm);
            mxm.erase();
        }
        for (schedule::MxmDequantOp dequant : mxm_dequants) {
            builder.setInsertionPointAfter(dequant);
            create_mxm_dequant_command(builder, dequant);
            dequant.erase();
        }
        for (schedule::VxmOp vxm : vxms) {
            builder.setInsertionPointAfter(vxm);
            create_vxm_command(builder, vxm);
        }
        for (schedule::SxmOp sxm : sxms) {
            builder.setInsertionPointAfter(sxm);
            if (mlir::failed(create_sxm_command(builder, sxm))) {
                signalPassFailure();
                return;
            }
        }
        for (schedule::MemReadOp read : reads) {
            const auto slices = placement_slices(read.getPlacement());
            const int64_t base_row = placement_integer(read.getPlacement(), "base_row");
            const int64_t count = placement_integer(read.getPlacement(), "instruction_count");
            const int64_t stride = placement_integer(read.getPlacement(), "address_stride");
            const int64_t bank = placement_integer_or(
                read.getPlacement(), "bank", 0);
            auto hemisphere = placement_hemisphere(read.getPlacement(), read.getAddress());
            if (!hemisphere || slices.empty()
                || (slices.size() != 1
                    && static_cast<int64_t>(slices.size()) != read.getStreamCount())) {
                read.emitError("MEM read placement does not match its producer streams");
                signalPassFailure();
                return;
            }
            const bool west_hemisphere = hemisphere.getValue() == "west";
            const bool west_stream = read.getDirection() == "west";
            const target::StreamDirection direction = west_stream
                ? target::StreamDirection::West
                : target::StreamDirection::East;
            const bool weightRead = read.getRole().starts_with("weight");
            const target::StreamEndpoint destination =
                weightRead
                ? target::StreamEndpoint::MxmWeight
                : read.getRole() == "activation"
                ? target::StreamEndpoint::MxmActivation
                : target::StreamEndpoint::VxmInput;
            int64_t max_latency = 0;
            for (int64_t slice : slices) {
                auto latency = target.transport_latency(
                    target::StreamEndpoint::Mem, destination,
                    direction, slice);
                if (!latency) {
                    read.emitError(
                        "target does not support the scheduled MEM route");
                    signalPassFailure();
                    return;
                }
                max_latency = std::max(max_latency, *latency);
            }
            const int64_t command_base = stride < 0
                && !(weightRead && target.throughput().mxm_prefill_weight_streams == 1)
                ? base_row - (count - 1) * stride : base_row;
            const int64_t addressBinding =
                source_binding_index(read.getInput()).value_or(-1);
            if (weightRead && addressBinding < 0) {
                read.emitError(
                    "weight MEM read must resolve to one input binding");
                signalPassFailure();
                return;
            }
            builder.setInsertionPointAfter(read);
            for (size_t index = 0; index < slices.size(); ++index) {
                const int64_t latency = *target.transport_latency(
                    target::StreamEndpoint::Mem, destination,
                    direction, slices[index]);
                const int64_t cycle = static_cast<int64_t>(read.getCycle())
                    + max_latency - latency;
                const int64_t queue = mem_queue(target,
                    west_hemisphere ? 1 : 0, slices[index], bank);
                const int64_t packedStream = (west_stream ? 32 : 0)
                    + static_cast<int64_t>(read.getStreamBase())
                    + static_cast<int64_t>(index);
                const auto loop = loop_3d(cycle, count, read.getRepeatInterval().value_or(1),
                    read.getWaveCount().value_or(1),
                    read.getWaveInterval().value_or(1),
                    read.getGroupCount().value_or(1),
                    read.getGroupInterval().value_or(1));
                const auto instruction = MemAddressDomain::Read(loop,
                    mem_address_3d(read.getOperation(),
                        as_size(command_base, "MEM read address"), stride,
                        static_cast<int64_t>(
                            read.getWaveAddressStride().value_or(0)),
                        static_cast<int64_t>(
                            read.getGroupAddressStride().value_or(0))),
                    StreamId::from_packed(as_size(packedStream,
                        "MEM read stream")));
                std::string error;
                require_materialized(command::materializeMemMacroCommand(
                    builder, read.getLoc(), as_size(queue, "MEM read queue"),
                    instruction, addressBinding,
                    addressBinding >= 0 ? "input" : "", &error),
                    "MEM read", error);
            }
        }

        for (std::size_t loadIndex = 0;
             loadIndex < loads.size(); ++loadIndex) {
            schedule::MxmLoadOp load = loads[loadIndex];
            builder.setInsertionPointAfter(load);
            const int64_t repeat_count =
                loadRepeatCounts[loadIndex];
            const bool columnLoad = load.getWeightLoadMode().value_or("block") == "vector";
            const int64_t columnsPerWave = columnLoad
                ? target.throughput().mxm_rows : target.throughput().tile_rows;
            const int64_t fullWaves = repeat_count / columnsPerWave;
            const int64_t tailColumns = repeat_count % columnsPerWave;
            const auto materializeLoadDomain = [&](int64_t startOffset,
                                                   int64_t innerCount,
                                                   int64_t waveCount) {
                // The compiler emits one rectangular full-wave domain and,
                // when needed, one tail domain instead of enumerating weight
                // columns. West-to-east pulses reach the column controls in
                // reverse physical order within each wave.
                const auto loop = loop_3d(load.getCycle() + startOffset,
                    innerCount, 1, waveCount, columnsPerWave,
                    load.getGroupCount().value_or(1),
                    load.getGroupInterval().value_or(1));
                auto instruction = MxmLoadDomain::Load(loop,
                    as_size(load.getWeightBuffer(), "weight buffer"),
                    mxm_buffer_mode(
                        load.getWeightBufferMode().value_or("fixed")),
                    as_size(columnLoad ? 0 : columnsPerWave - 1, "weight column"),
                    {columnLoad ? 1 : -1, 0, 0},
                    as_size(load.getStreamBase(), "weight stream base"),
                    mxm_weight_input_mode(
                        load.getWeightInputMode().value_or("direct16")));
                if (columnLoad) instruction.opcode = MxmLoadDomainOperation::LoadColumn;
                std::string error;
                require_materialized(
                    command::materializeMxmLoadMacroCommand(builder,
                        load.getLoc(), as_size(load.getUnitId(), "MXM queue"),
                        instruction, &error), "MXM load", error);
            };
            if (fullWaves > 0)
                materializeLoadDomain(0, columnsPerWave, fullWaves);
            if (tailColumns > 0)
                materializeLoadDomain(
                    fullWaves * columnsPerWave, tailColumns, 1);
        }
        for (schedule::MxmComputeOp compute : computes) {
            schedule::MxmAccumulateOp accumulator;
            for (mlir::Operation* user : compute.getResult().getUsers()) {
                if (auto candidate = llvm::dyn_cast<schedule::MxmAccumulateOp>(user)) {
                    if (accumulator) {
                        compute.emitError("must have exactly one accumulator consumer");
                        signalPassFailure();
                        return;
                    }
                    accumulator = candidate;
                }
            }
            if (!accumulator) {
                for (mlir::Operation* operation = compute->getNextNode();
                     operation; operation = operation->getNextNode()) {
                    auto candidate =
                        llvm::dyn_cast<schedule::MxmAccumulateOp>(
                            operation);
                    if (!candidate
                        || candidate.getStreamBase()
                            != compute.getOutputStreamBase()
                        || candidate.getUnitId() != compute.getUnitId())
                        continue;
                    accumulator = candidate;
                    break;
                }
            }
            if (!accumulator) {
                compute.emitError("requires an accumulator consumer");
                signalPassFailure();
                return;
            }
            builder.setInsertionPointAfter(compute);
            const auto destination = accumulator.getDestination() == "local"
                ? MxmAccumulatorDestination::Sram
                : MxmAccumulatorDestination::Stream;
            const auto outputFormat = mxm_accumulator_format(
                accumulator.getAccumulatorOutputFormat().value_or("fp32"));
            const MxmComputeMode mode {destination, true, outputFormat};
            const MxmComputeMode terminalMode {
                mxm_destination(compute
                    .getTerminalAccumulatorDestination()
                    .value_or(accumulator.getDestination() == "local"
                            ? "sram" : "stream")),
                compute.getTerminalAccumulatorClear().value_or(true),
                mxm_accumulator_format(compute
                    .getTerminalAccumulatorOutputFormat()
                    .value_or(accumulator
                        .getAccumulatorOutputFormat().value_or("fp32")))};
            const int64_t groupCount = compute.getGroupCount().value_or(
                accumulator.getGroupCount().value_or(1));
            const int64_t groupInterval = compute.getGroupInterval().value_or(
                accumulator.getGroupInterval().value_or(1));
            const int64_t groupAccumulatorStride =
                compute.getGroupAccumulatorAddressStride().value_or(
                    accumulator
                        .getGroupAccumulatorAddressStride().value_or(0));
            auto instruction = MxmComputeDomain::Compute(
                loop_3d(compute.getCycle(), compute.getDuration(), 1,
                    compute.getWaveCount().value_or(1),
                    compute.getWaveInterval().value_or(1), groupCount,
                    groupInterval),
                as_size(compute.getWeightBuffer(), "weight buffer"),
                mxm_buffer_mode(
                    compute.getWeightBufferMode().value_or("fixed")),
                as_size(compute.getActivationStreamBase(),
                    "activation stream"),
                as_size(compute.getOutputStreamBase(), "output stream"),
                as_size(accumulator.getAccumulatorAddress(),
                    "accumulator address"),
                {0, static_cast<int64_t>(compute
                        .getWaveAccumulatorAddressStride().value_or(0)),
                    groupAccumulatorStride},
                as_size(accumulator.getAccumulatorStride(),
                    "accumulator row stride"),
                mxm_data_format(compute.getDataFormat().value_or("fp16")),
                mode, static_cast<std::size_t>(
                    compute.getTerminalDimension().value_or(
                        MxmComputeDomain::kNoTerminalDimension)),
                terminalMode);
            std::string error;
            require_materialized(command::materializeMxmComputeMacroCommand(
                builder, compute.getLoc(),
                as_size(compute.getUnitId(), "MXM queue"), instruction,
                &error), "MXM compute", error);
        }
        for (schedule::MxmAccumulatorReadOp read : accumulator_reads) {
            builder.setInsertionPointAfter(read);
            auto instruction = MxmComputeDomain::AccumulatorRead(
                loop_3d(read.getCycle(), read.getRepeatCount().value_or(1),
                    read.getRepeatInterval().value_or(1),
                    read.getWaveCount().value_or(1),
                    read.getWaveInterval().value_or(1),
                    read.getGroupCount().value_or(1),
                    read.getGroupInterval().value_or(1)),
                as_size(read.getOutputStreamBase(), "output stream"),
                as_size(read.getAccumulatorAddress(), "accumulator address"),
                {static_cast<int64_t>(
                     read.getRepeatAccumulatorAddressStride().value_or(0)),
                    static_cast<int64_t>(
                        read.getWaveAccumulatorAddressStride().value_or(0)),
                    static_cast<int64_t>(
                        read.getGroupAccumulatorAddressStride().value_or(0))},
                read.getClear(),
                read.getDataFormat().value_or("fp32") == "bf16"
                    ? MxmAccumulatorOutputFormat::BFloat16
                    : MxmAccumulatorOutputFormat::Float32,
                MxmAccumulatorDestination::Stream);
            std::string error;
            require_materialized(command::materializeMxmComputeMacroCommand(
                builder, read.getLoc(),
                as_size(read.getUnitId(), "MXM queue"), instruction,
                &error), "MXM accumulator read", error);
        }
        for (schedule::MemWriteOp write : writes) {
            const auto slices = placement_slices(write.getPlacement());
            const int64_t base_row = placement_integer(write.getPlacement(), "base_row");
            const int64_t count = placement_integer(write.getPlacement(), "instruction_count");
            const int64_t stride = placement_integer(write.getPlacement(), "address_stride");
            const int64_t bank = placement_integer_or(
                write.getPlacement(), "bank", 0);
            auto hemisphere = placement_hemisphere(write.getPlacement(), write.getAddress());
            if (!hemisphere
                || static_cast<int64_t>(slices.size()) != write.getStreamCount()) {
                write.emitError("result write placement does not match its producer streams");
                signalPassFailure();
                return;
            }
            const bool west_hemisphere = hemisphere.getValue() == "west";
            const bool west_stream = write.getDirection() == "west";
            builder.setInsertionPointAfter(write);
            for (size_t index = 0; index < slices.size(); ++index) {
                const int64_t queue = mem_queue(target,
                    west_hemisphere ? 1 : 0, slices[index], bank);
                const int64_t packedStream = (west_stream ? 32 : 0)
                    + write.getStreamBase()
                    + static_cast<int64_t>(index);
                const auto instruction = MemAddressDomain::Write(
                    loop_3d(write.getCycle(), count, 1,
                        write.getWaveCount().value_or(1),
                        write.getWaveInterval().value_or(1),
                        write.getGroupCount().value_or(1),
                        write.getGroupInterval().value_or(1)),
                    mem_address_3d(write.getOperation(),
                        as_size(base_row, "MEM write address"), stride,
                        static_cast<int64_t>(
                            write.getWaveAddressStride().value_or(0)),
                        static_cast<int64_t>(
                            write.getGroupAddressStride().value_or(0))),
                    StreamId::from_packed(as_size(packedStream,
                        "MEM write stream")));
                std::string error;
                require_materialized(command::materializeMemMacroCommand(
                    builder, write.getLoc(), as_size(queue, "MEM write queue"),
                    instruction, -1, {}, &error), "MEM write", error);
            }
        }

        function.walk([](mlir::func::ReturnOp op) {
            op->setOperands(mlir::ValueRange {});
        });
        function.setType(mlir::FunctionType::get(
            &getContext(), function.getArgumentTypes(), mlir::TypeRange {}));
        // Preserve block order while collecting the complete lowered SSA
        // graph. Reverse deletion then removes Schedule consumers before the
        // Stream route aliases they consume, and aliases before bindings.
        llvm::SmallVector<mlir::Operation*> lowered_ops;
        function.walk([&](mlir::Operation* op) {
            if (llvm::isa<schedule::MemReadOp, schedule::MxmLoadOp,
                    schedule::MxmComputeOp,
                    schedule::MxmAccumulatorReadOp, schedule::VxmOp,
                    schedule::SxmOp,
                    schedule::MemTransferOp, schedule::MxmIssueOp,
                    schedule::MxmDequantOp,
                    schedule::MxmAccumulateOp, schedule::MemWriteOp,
                    schedule::BindingOp, schedule::TimelineOp,
                    stream::RouteOp, stream::DequantizeOp>(op))
                lowered_ops.push_back(op);
        });
        for (auto it = lowered_ops.rbegin(); it != lowered_ops.rend(); ++it) {
            if (!(*it)->use_empty()) {
                (*it)->emitError(
                    "lowered operation still has live users after Command lowering");
                signalPassFailure();
                return;
            }
            (*it)->erase();
        }
    }
};

} // namespace

std::unique_ptr<mlir::Pass> create_lower_schedule_to_command_pass()
{
    return std::make_unique<ScheduleToCommandPass>();
}

} // namespace ftlpu::compiler
