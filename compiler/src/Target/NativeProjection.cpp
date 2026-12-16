#include "ftlpu/compiler/Target/native_projection.hpp"

#include "ftlpu/compiler/Dialect/Kernel/Analysis/ffn_graph.hpp"
#include "ftlpu/software/runtime/native_ffn.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/software/runtime/native_projection.hpp"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include <stdexcept>

namespace ftlpu::compiler::target {

std::optional<software::runtime::BinaryProgram>
lower_standalone_projection(mlir::ModuleOp module, std::uint32_t weight_bank,
                            software::runtime::OperatorMap *map)
{
    namespace rt = ftlpu::software::runtime;
    if (!llvm::hasSingleElement(module.getBody()->getOperations())) return std::nullopt;
    auto fn = llvm::dyn_cast<mlir::func::FuncOp>(&module.getBody()->front());
    if (!fn || !llvm::hasSingleElement(fn.getBody()) ||
        fn->hasAttr("ftlpu.logical_inputs"))
        return std::nullopt;
    auto& body = fn.getBody().front();
    auto ret = llvm::dyn_cast<mlir::func::ReturnOp>(body.getTerminator());
    if (!ret || ret.getNumOperands() != 1) return std::nullopt;
    auto op = ret.getOperand(0).getDefiningOp<kernel::MatmulOp>();
    if (!op) return std::nullopt;
    const auto supported_weight = [](mlir::Type type) {
        return type.isBF16() || (type.isInteger(8) && !type.isUnsignedInteger());
    };
    const auto supported_result = [](mlir::Type type) {
        return type.isF32() || type.isBF16();
    };
    if (fn.getNumArguments() != 2 && fn.getNumArguments() != 4) return std::nullopt;
    // The JSON profile may reserve one of the physical MXMs per hemisphere.
    // The page uses only West local unit 0. Require matching command ABI and
    // iMEM geometry, and retain the profile's active count in the executable.
    auto target = LPUTargetModel::from_operation(op.getOperation());
    if (mlir::failed(target)) throw std::invalid_argument("invalid NMX2 target");
    const auto active = target->throughput().mxms_per_hemisphere;
    const auto abi = target->abi_fingerprint();
    auto* ctx = module.getContext();
    // The compiled array and queue ABI must match. A target can reserve a
    // subset of the physical C2C ports and has its own external memory timing.
    rt::ExecutableHardwareConfig hardware;
    const auto ports = target->streams().c2c_streams_per_direction;
    if (active < 1 || active > std::int64_t(hw::kMxmsPerHemisphere) ||
        ports < 1 || ports > std::int64_t(hw::kC2cStreamsPerDirection))
        return std::nullopt;
    hardware.mxms_per_hemisphere = static_cast<std::uint32_t>(active);
    hardware.c2c_streams_per_direction = static_cast<std::uint32_t>(ports);
    const auto& memory = target->external_memory();
    hardware.lpu_clock_mhz = memory.lpu_clock_mhz;
    hardware.ddr_peak_bandwidth_mbytes_per_second = memory.ddr_peak_bandwidth_mbytes_per_second;
    hardware.ddr_scheduling_efficiency_percent = memory.ddr_scheduling_efficiency_percent;
    hardware.ddr_read_latency_cycles = memory.ddr_read_latency_cycles;
    hardware.ddr_write_latency_cycles = memory.ddr_write_latency_cycles;
    hardware.ddr_read_latency_jitter_cycles = memory.ddr_read_latency_jitter_cycles;
    hardware.ddr_write_latency_jitter_cycles = memory.ddr_write_latency_jitter_cycles;
    hardware.ddr_request_queue_depth = memory.ddr_request_queue_depth;
    hardware.ddr_latency_random_seed = memory.ddr_latency_random_seed;
    if (abi != rt::executable_target_abi(hardware) ||
        target->to_attribute(ctx).get("icu_memory") != LPUTargetModel{}.to_attribute(ctx).get("icu_memory"))
        return std::nullopt;
    const auto finish = [&](rt::BinaryProgram program) {
        program.target_name = target->name();
        program.hardware = hardware;
        program.target_abi = abi;
        for (auto& block : program.native_blocks) {
            block.target_name = program.target_name;
            block.hardware = program.hardware;
            block.target_abi = abi;
        }
        return program;
    };
    if (fn.getNumArguments() == 4) {
        if constexpr (hw::kTileRows != 4 || hw::kLanesPerTile != 8 || hw::kMemSliceColumns < 52)
            return std::nullopt;
        auto graph = kernel::match_ffn_graph(op);
        if (!graph || graph->gate.getLhs() != fn.getArgument(0)) return std::nullopt;
        const auto intermediate = graph->gate.getResult().getType();
        const auto output = op.getResult().getType().getElementType();
        if (!graph->gate.getLhs().getType().getElementType().isBF16() ||
            !supported_result(intermediate.getElementType()) || !supported_result(output) ||
            graph->up.getResult().getType() != intermediate || op.getLhs().getType() != intermediate)
            return std::nullopt;
        auto schedule = module->getAttrOfType<mlir::StringAttr>("ftlpu.ffn_schedule");
        rt::NativeFfn spec{intermediate.getDimSize(0), graph->gate.getLhs().getType().getDimSize(1),
                           intermediate.getDimSize(1), op.getResult().getType().getDimSize(1),
                           weight_bank, intermediate.getElementType().isBF16(), output.isBF16(),
                           !schedule || schedule.getValue() == "fused", {}, {}};
        auto expected_ops = graph->operations.size() + 1; // return
        unsigned i = 0;
        for (auto projection : {graph->gate, graph->up, op}) {
            mlir::Value weight = projection.getRhs();
            if (auto transpose = weight.getDefiningOp<kernel::TransposeOp>()) {
                if (transpose.getPermutation() != llvm::ArrayRef<int64_t>{1, 0}) return std::nullopt;
                weight = transpose.getInput();
                spec.transposed[i] = true;
                ++expected_ops;
            }
            auto type = projection.getRhs().getType().getElementType();
            if (weight != fn.getArgument(i + 1) || !supported_weight(type)) return std::nullopt;
            spec.int8_weight[i] = type.isInteger(8);
            spec.scale[i] = projection.getRhsScale().convertToFloat();
            ++i;
        }
        if (body.getOperations().size() != expected_ops) return std::nullopt;
        return finish(rt::build_native_ffn(spec, map));
    }

    mlir::Value lhs = op.getLhs(), rhs = op.getRhs();
    // Fold a sole RHS transpose into the host layout. No other operations
    // may be elided, even if their results are unused.
    auto transpose = rhs.getDefiningOp<kernel::TransposeOp>();
    if (transpose) {
        if (transpose.getPermutation() != llvm::ArrayRef<int64_t>{1, 0}) return std::nullopt;
        rhs = transpose.getInput();
    }
    if (body.getOperations().size() != (transpose ? 3u : 2u) ||
        lhs != fn.getArgument(0) || rhs != fn.getArgument(1))
        return std::nullopt;
    const auto x = op.getLhs().getType(), w = op.getRhs().getType(), y = op.getResult().getType();
    if (!x.getElementType().isBF16() || !supported_weight(w.getElementType()) ||
        !supported_result(y.getElementType()))
        return std::nullopt;
    rt::NativeProjection spec{x.getDimSize(0), x.getDimSize(1), y.getDimSize(1)};
    // Keep the activation pair disjoint from the result planes at [28,32).
    spec.activation.slice = hw::kMemSliceColumns - 2;
    spec.int8_weight = w.getElementType().isInteger(8);
    spec.rhs_scale = op.getRhsScale().convertToFloat();
    spec.weight.bank = weight_bank;
    spec.bf16_output = y.getElementType().isBF16();
    spec.rhs_transposed = static_cast<bool>(transpose);
    return finish(rt::build_native_projection(spec, true, {map}));
}

} // namespace ftlpu::compiler::target
