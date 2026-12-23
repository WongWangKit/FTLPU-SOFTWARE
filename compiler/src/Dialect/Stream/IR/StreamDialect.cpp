#include "ftlpu/compiler/Dialect/Stream/Analysis/projection_ports.hpp"
#include "ftlpu/compiler/Dialect/Stream/IR/stream_dialect.hpp"

#include "ftlpu/compiler/Support/float_format.hpp"
#include "ftlpu/compiler/Support/streaming_norm_ports.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"

#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/OpImplementation.h"

#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <cmath>

using namespace mlir;

#include "ftlpu/compiler/Dialect/Stream/IR/StreamOpsDialect.cpp.inc"

#define GET_OP_CLASSES
#include "ftlpu/compiler/Dialect/Stream/IR/StreamOps.cpp.inc"

namespace ftlpu::compiler::stream {
namespace {

std::optional<target::StreamEndpoint> parse_endpoint(StringRef name)
{
    if (name == "MEM") return target::StreamEndpoint::Mem;
    if (name == "MXM.activation") return target::StreamEndpoint::MxmActivation;
    if (name == "MXM.weight") return target::StreamEndpoint::MxmWeight;
    if (name == "MXM.result") return target::StreamEndpoint::MxmResult;
    if (name == "VXM.input") return target::StreamEndpoint::VxmInput;
    if (name == "VXM.result") return target::StreamEndpoint::VxmResult;
    return std::nullopt;
}

std::optional<target::StreamDirection> parse_direction(StringRef name)
{
    if (name == "east") return target::StreamDirection::East;
    if (name == "west") return target::StreamDirection::West;
    return std::nullopt;
}

} // namespace

ParseResult RouteOp::parse(OpAsmParser& parser, OperationState& result)
{
    OpAsmParser::UnresolvedOperand operand;
    const SMLoc operand_location = parser.getCurrentLocation();
    Type type;
    if (parser.parseOperand(operand) || parser.parseOptionalAttrDict(result.attributes)
        || parser.parseColonType(type) || parser.resolveOperand(operand, type, result.operands))
        return failure();
    result.addTypes(type);
    return success();
}

void RouteOp::print(OpAsmPrinter& printer)
{
    printer << " " << getInput() << " {";
    printer.increaseIndent();
    const auto print_attribute = [&](StringRef name, Attribute attribute, bool comma) {
        printer.printNewline();
        printer << name << " = ";
        printer.printAttribute(attribute);
        if (comma) printer << ',';
    };
    print_attribute("stream_base", getStreamBaseAttr(), true);
    print_attribute("stream_count", getStreamCountAttr(), true);
    print_attribute("register_id", getRegisterIdAttr(), true);
    print_attribute("direction", getDirectionAttr(), true);
    print_attribute("source", getSourceAttr(), true);
    print_attribute("destination", getDestinationAttr(), true);
    print_attribute("source_unit_id", getSourceUnitIdAttr(), true);
    print_attribute("destination_unit_id", getDestinationUnitIdAttr(), true);
    print_attribute("address", getAddressAttr(), true);
    print_attribute("placement", getPlacementAttr(), true);
    print_attribute("bytes", getBytesAttr(), true);
    print_attribute("transport_latency", getTransportLatencyAttr(), false);
    printer.decreaseIndent();
    printer.printNewline();
    printer << "} : " << getInput().getType();
}

LogicalResult RouteOp::verify()
{
    if (getInput().getType() != getOutput().getType())
        return emitOpError("input and output tensor types must match");
    const int64_t bytes = getBytesAttr().getInt();
    const int64_t latency = getTransportLatencyAttr().getInt();
    if (bytes <= 0 || latency <= 0)
        return emitOpError("requires positive size and latency");

    const auto source = parse_endpoint(getSource());
    const auto destination = parse_endpoint(getDestination());
    const auto direction = parse_direction(getDirection());
    const auto slice = getAddress().getAs<IntegerAttr>("slice");
    if (!source || !destination || !direction || !slice)
        return emitOpError("has an invalid endpoint, direction, or MEM address");

    auto target_model = target::LPUTargetModel::from_operation(getOperation());
    if (failed(target_model)) return failure();
    const target::LPUTargetModel& target = *target_model;
    const auto valid_unit = [&](target::StreamEndpoint endpoint, int64_t unit_id) {
        if (endpoint == target::StreamEndpoint::Mem) return unit_id == -1;
        if (endpoint == target::StreamEndpoint::VxmResult
            || endpoint == target::StreamEndpoint::VxmInput) return unit_id == 0;
        return target.is_valid_mxm_unit(unit_id);
    };
    if (!valid_unit(*source, getSourceUnitIdAttr().getInt())
        || !valid_unit(*destination, getDestinationUnitIdAttr().getInt()))
        return emitOpError("endpoint unit id does not match the LPU target");
    const auto expected_register = target.stream_register_id(
        *source, *destination, *direction, slice.getInt());
    const auto expected_latency = target.transport_latency(
        *source, *destination, *direction, slice.getInt());
    const auto expected_stream_count = target.route_stream_count(
        *source, *destination, *direction);
    if (!expected_register || !expected_latency || !expected_stream_count)
        return emitOpError("route is not supported by the LPU topology");
    const int64_t stream_base = getStreamBaseAttr().getInt();
    const int64_t stream_count = getStreamCountAttr().getInt();
    const auto placementKind =
        getPlacement().getAs<StringAttr>("kind");
    const bool localInt8Weight =
        *source == target::StreamEndpoint::Mem
        && *destination == target::StreamEndpoint::MxmWeight
        && getInput().getType().getElementType().isInteger(8)
        && target.supports_mxm_local_dequant()
        && stream_count
            == target.throughput().mxm_int8_load_streams_per_cycle;
    const bool validStreamCount =
        stream_count == *expected_stream_count
        || localInt8Weight;
    if (stream_base < 0 || !validStreamCount
        || stream_base + stream_count > target.streams().streams_per_direction
        || getRegisterId() != static_cast<uint64_t>(*expected_register)
        || latency != *expected_latency)
        return emitOpError("stream binding does not match the LPU target model")
            << " (base=" << stream_base << ", count=" << stream_count
            << ", expected_count=" << *expected_stream_count
            << ", placement="
            << (placementKind ? placementKind.getValue() : "<none>")
            << ", register=" << getRegisterId() << ", expected_register="
            << *expected_register << ")";
    return success();
}

LogicalResult MxmOp::verify()
{
    const auto lhs = getLhs().getType();
    const auto rhs = getRhs().getType();
    const auto result = getResult().getType();
    if (lhs.getRank() != 2 || rhs.getRank() != 2 || result.getRank() != 2)
        return emitOpError("requires rank-2 tensors");
    if (lhs.getDimSize(0) != getM() || lhs.getDimSize(1) != getK()
        || rhs.getDimSize(0) != getK() || rhs.getDimSize(1) != getN()
        || result.getDimSize(0) != getM() || result.getDimSize(1) != getN())
        return emitOpError("tensor shapes do not match m, n, and k");
    auto target_model = target::LPUTargetModel::from_operation(getOperation());
    if (failed(target_model)) return failure();
    const target::LPUTargetModel& target = *target_model;
    if (!target.is_valid_mxm_unit(getUnitId()))
        return emitOpError("unit_id must select MXM0 or MXM1");
    if (!target.is_valid_weight_buffer(getWeightBuffer()))
        return emitOpError("weight_buffer must select buffer 0 or 1");
    if (auto config=getConfigAttr()) {
        const auto scale=config.getAs<FloatAttr>("rhs_scale");
        auto memory=getMemoryPlanAttr();
        if (!memory || !memory.getAs<DictionaryAttr>("input") ||
            !memory.getAs<DictionaryAttr>("weight") || !memory.getAs<DictionaryAttr>("result") ||
            !scale || !std::isfinite(scale.getValueAsDouble()) || scale.getValueAsDouble()<=0 ||
            !is_lpu_16bit_float(lhs.getElementType()) || !rhs.getElementType().isInteger(8) ||
            (result.getElementType()!=lhs.getElementType() && !result.getElementType().isF32()) ||
            config.get("m")!=getMAttr() || config.get("n")!=getNAttr() || config.get("k")!=getKAttr())
            return emitOpError("invalid W8A16 physical MXM contract");
        if (getPortsAttr()!=projectionPorts(config,target))
            return emitOpError("MXM stream ports conflict with the selected overlap policy");
        return success();
    }
    if (getPortsAttr() || getMemoryPlanAttr())
        return emitOpError("routed MXM expects explicit route operands");
    auto lhs_route = getLhs().getDefiningOp<RouteOp>();
    auto rhs_route = getRhs().getDefiningOp<RouteOp>();
    if (!lhs_route || !rhs_route
        || lhs_route.getDestinationUnitId() != getUnitId()
        || rhs_route.getDestinationUnitId() != getUnitId())
        return emitOpError("operand routes must terminate at the selected MXM unit");
    return success();
}

void StreamDialect::initialize()
{
    addOperations<
#define GET_OP_LIST
#include "ftlpu/compiler/Dialect/Stream/IR/StreamOps.cpp.inc"
        >();
}

} // namespace ftlpu::compiler::stream
