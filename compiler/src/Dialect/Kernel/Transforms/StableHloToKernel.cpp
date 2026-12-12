#include "ftlpu/compiler/Dialect/Kernel/IR/kernel_dialect.hpp"
#include "ftlpu/compiler/Support/float_format.hpp"
#include "ftlpu/compiler/Transforms/passes.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <array>
#include <cmath>
#include <optional>

namespace ftlpu::compiler {
namespace {

bool named(mlir::Operation* op, llvm::StringRef name)
{
    return op && op->getName().getStringRef() == name;
}

void collect_backward_slice(mlir::Value value,
    llvm::SmallPtrSetImpl<mlir::Operation*>& operations)
{
    mlir::Operation* operation = value.getDefiningOp();
    if (!operation || !operations.insert(operation).second) return;
    for (mlir::Value operand : operation->getOperands())
        collect_backward_slice(operand, operations);
}

mlir::Operation* find_backward(mlir::Value value, llvm::StringRef name,
    llvm::SmallPtrSetImpl<mlir::Operation*>& visited)
{
    mlir::Operation* operation = value.getDefiningOp();
    if (!operation || !visited.insert(operation).second) return nullptr;
    if (named(operation, name)) return operation;
    for (mlir::Value operand : operation->getOperands())
        if (mlir::Operation* found = find_backward(operand, name, visited))
            return found;
    return nullptr;
}

mlir::Operation* find_backward(mlir::Value value, llvm::StringRef name)
{
    llvm::SmallPtrSet<mlir::Operation*, 32> visited;
    return find_backward(value, name, visited);
}

bool backward_slice_contains(mlir::Value value, llvm::StringRef name)
{
    return find_backward(value, name) != nullptr;
}

struct AttentionMatch {
    mlir::Operation* output_dot;
    mlir::Value input;
    mlir::Value query_weight;
    mlir::Value key_weight;
    mlir::Value value_weight;
    mlir::Value output_weight;
    mlir::Value query_bias;
    mlir::Value key_bias;
    mlir::Value value_bias;
    mlir::Value query_norm_weight;
    mlir::Value key_norm_weight;
    float qk_norm_epsilon;
    float query_scale;
    float key_scale;
    float value_scale;
    float output_scale;
    int64_t seq_len;
    int64_t hidden;
    int64_t query_heads;
    int64_t kv_heads;
    int64_t head_dim;
    float rope_theta;
    int64_t rotary_dim;
    float rope_attention_factor;
    mlir::DenseFPElementsAttr rope_inverse_frequencies;
    bool causal;
    llvm::SmallPtrSet<mlir::Operation*, 32> operations;
};

std::optional<float> scalar_constant_value(mlir::Operation* operation)
{
    if (!named(operation, "stablehlo.constant")) return std::nullopt;
    const auto value =
        operation->getAttrOfType<mlir::DenseFPElementsAttr>("value");
    if (!value || !value.isSplat() || value.getNumElements() != 1)
        return std::nullopt;
    return value.getSplatValue<llvm::APFloat>().convertToFloat();
}

std::optional<float> match_rope_theta(mlir::Operation* qk_dot)
{
    mlir::Operation* power =
        find_backward(qk_dot->getOperand(0), "stablehlo.power");
    if (!power || power->getNumOperands() != 2) return std::nullopt;
    mlir::Operation* constant =
        find_backward(power->getOperand(0), "stablehlo.constant");
    const auto theta = scalar_constant_value(constant);
    if (theta && *theta > 1.0f) return theta;
    return std::nullopt;
}

mlir::Operation* unary_input(mlir::Operation* op, llvm::StringRef name)
{
    return named(op, name) && op->getNumOperands() == 1 && op->getNumResults() == 1
        ? op->getOperand(0).getDefiningOp() : nullptr;
}

struct SwigluMatch {
    mlir::Operation* final_convert;
    mlir::Operation* swiglu_mul;
    mlir::Operation* gated_mul;
    mlir::Operation* logistic;
    mlir::Operation* gate_convert;
    mlir::Operation* up_convert;
    mlir::Operation* gate_dot;
    mlir::Operation* up_dot;
};

struct FfnMatch {
    mlir::Operation* final_convert;
    mlir::Operation* down_dot;
    SwigluMatch swiglu;
};

struct W8A16FfnMatch {
    mlir::Operation* final_convert;
    mlir::Operation* down_dot;
    mlir::Operation* swiglu_mul;
    mlir::Operation* gated_mul;
    mlir::Operation* logistic;
    mlir::Operation* gate_dot;
    mlir::Operation* up_dot;
    mlir::Value input;
    mlir::Value gate_weight;
    mlir::Value up_weight;
    mlir::Value down_weight;
    float gate_scale;
    float up_scale;
    float down_scale;
};

struct RmsNormMatch {
    mlir::Operation* final_convert;
    mlir::Value input;
    mlir::Value weight;
    float epsilon;
    llvm::SmallPtrSet<mlir::Operation*, 16> operations;
};

mlir::Value converted_source(mlir::Value value)
{
    auto* op = value.getDefiningOp();
    return named(op, "stablehlo.convert") && op->getNumOperands() == 1
        ? op->getOperand(0) : mlir::Value{};
}

mlir::Operation* defining(mlir::Value value, llvm::StringRef name)
{
    mlir::Operation* operation = value.getDefiningOp();
    return named(operation, name) ? operation : nullptr;
}

mlir::Value strip_broadcast(mlir::Value value)
{
    mlir::Operation* operation = value.getDefiningOp();
    return named(operation, "stablehlo.broadcast_in_dim")
            && operation->getNumOperands() == 1
        ? operation->getOperand(0)
        : value;
}

std::optional<float> scalar_constant(mlir::Value value)
{
    value = strip_broadcast(value);
    mlir::Operation* operation = value.getDefiningOp();
    if (named(operation, "stablehlo.convert")
        && operation->getNumOperands() == 1)
        operation = operation->getOperand(0).getDefiningOp();
    if (!named(operation, "stablehlo.constant")) return std::nullopt;
    const auto elements =
        operation->getAttrOfType<mlir::DenseFPElementsAttr>("value");
    if (!elements || !elements.isSplat()) return std::nullopt;
    return elements.getSplatValue<llvm::APFloat>().convertToFloat();
}

struct ScaledWeight {
    mlir::Value storage;
    float scale;
};

std::optional<ScaledWeight> match_scaled_weight(mlir::Value value)
{
    if (mlir::Value storage = converted_source(value))
        return ScaledWeight {storage, 1.0f};
    auto* multiply = defining(value, "stablehlo.multiply");
    if (!multiply || multiply->getNumOperands() != 2) return std::nullopt;
    for (unsigned order = 0; order < 2; ++order) {
        mlir::Value storage =
            converted_source(multiply->getOperand(order));
        const auto scale =
            scalar_constant(multiply->getOperand(1 - order));
        if (storage && scale && std::isfinite(*scale) && *scale > 0.0f)
            return ScaledWeight {storage, *scale};
    }
    return std::nullopt;
}

mlir::Value match_projection_bias(mlir::Operation* dot)
{
    if (!dot || dot->getNumResults() != 1) return {};
    const auto resultType = llvm::dyn_cast<mlir::RankedTensorType>(
        dot->getResult(0).getType());
    if (!resultType || resultType.getRank() != 2) return {};
    for (mlir::Operation* user : dot->getResult(0).getUsers()) {
        if (!named(user, "stablehlo.add") || user->getNumOperands() != 2
            || user->getNumResults() != 1)
            continue;
        for (unsigned order = 0; order < 2; ++order) {
            if (user->getOperand(order) != dot->getResult(0)) continue;
            mlir::Value bias = strip_broadcast(user->getOperand(1 - order));
            const auto biasType = llvm::dyn_cast<mlir::RankedTensorType>(
                bias.getType());
            if (biasType && biasType.getRank() == 1
                && biasType.hasStaticShape()
                && biasType.getDimSize(0) == resultType.getDimSize(1)
                && biasType.getElementType() == resultType.getElementType())
                return bias;
        }
    }
    return {};
}

std::optional<RmsNormMatch> match_rms_norm(
    mlir::Operation* final_convert)
{
    if (!named(final_convert, "stablehlo.convert")
        || final_convert->getNumOperands() != 1
        || final_convert->getNumResults() != 1)
        return std::nullopt;
    auto resultType = llvm::dyn_cast<mlir::RankedTensorType>(
        final_convert->getResult(0).getType());
    if (!resultType || resultType.getRank() != 2) return std::nullopt;

    auto* outputMultiply =
        defining(final_convert->getOperand(0), "stablehlo.multiply");
    if (!outputMultiply || outputMultiply->getNumOperands() != 2)
        return std::nullopt;

    for (unsigned scaleOrder = 0; scaleOrder < 2; ++scaleOrder) {
        mlir::Value scaledValue = outputMultiply->getOperand(scaleOrder);
        mlir::Value weightValue =
            strip_broadcast(outputMultiply->getOperand(1 - scaleOrder));
        mlir::Value weight = converted_source(weightValue);
        if (!weight) weight = weightValue;
        auto weightType =
            llvm::dyn_cast<mlir::RankedTensorType>(weight.getType());
        auto* scaled = defining(scaledValue, "stablehlo.multiply");
        if (!scaled || !weightType || weightType.getRank() != 1)
            continue;

        for (unsigned inputOrder = 0; inputOrder < 2; ++inputOrder) {
            mlir::Value inputValue = scaled->getOperand(inputOrder);
            mlir::Value input = converted_source(inputValue);
            if (!input) continue;
            mlir::Value invBroadcast =
                scaled->getOperand(1 - inputOrder);
            mlir::Value invValue = strip_broadcast(invBroadcast);
            auto* rsqrt = defining(invValue, "stablehlo.rsqrt");
            if (!rsqrt || rsqrt->getNumOperands() != 1) continue;
            auto* epsilonAdd =
                defining(rsqrt->getOperand(0), "stablehlo.add");
            if (!epsilonAdd || epsilonAdd->getNumOperands() != 2)
                continue;

            mlir::Operation* mean = nullptr;
            std::optional<float> epsilon;
            for (unsigned meanOrder = 0; meanOrder < 2; ++meanOrder) {
                mean = defining(
                    epsilonAdd->getOperand(meanOrder), "stablehlo.divide");
                epsilon = scalar_constant(
                    epsilonAdd->getOperand(1 - meanOrder));
                if (mean && epsilon) break;
            }
            if (!mean || !epsilon || *epsilon <= 0.0f
                || mean->getNumOperands() != 2)
                continue;

            mlir::Operation* reduce = nullptr;
            for (mlir::Value operand : mean->getOperands()) {
                mlir::Value source = strip_broadcast(operand);
                reduce = defining(source, "stablehlo.reduce");
                if (reduce) break;
            }
            if (!reduce || reduce->getNumOperands() < 1) continue;
            auto* square =
                defining(reduce->getOperand(0), "stablehlo.multiply");
            if (!square || square->getNumOperands() != 2
                || square->getOperand(0) != inputValue
                || square->getOperand(1) != inputValue)
                continue;

            RmsNormMatch match {
                final_convert, input, weight, *epsilon, {}};
            const auto remember = [&](mlir::Operation* operation) {
                if (operation) match.operations.insert(operation);
            };
            remember(final_convert);
            remember(outputMultiply);
            remember(scaled);
            remember(inputValue.getDefiningOp());
            remember(outputMultiply->getOperand(1 - scaleOrder)
                         .getDefiningOp());
            remember(weightValue.getDefiningOp());
            remember(invBroadcast.getDefiningOp());
            remember(invValue.getDefiningOp());
            remember(rsqrt);
            remember(epsilonAdd);
            remember(mean);
            remember(reduce);
            remember(square);
            for (mlir::Value operand : reduce->getOperands())
                remember(operand.getDefiningOp());
            for (mlir::Value operand : epsilonAdd->getOperands())
                remember(operand.getDefiningOp());
            for (mlir::Value operand : mean->getOperands())
                remember(operand.getDefiningOp());
            return match;
        }
    }
    return std::nullopt;
}

std::optional<RmsNormMatch> match_rms_norm_between(
    mlir::Value value, mlir::Operation* boundary,
    llvm::SmallPtrSetImpl<mlir::Operation*>& visited)
{
    mlir::Operation* operation = value.getDefiningOp();
    if (!operation || operation == boundary
        || !visited.insert(operation).second)
        return std::nullopt;
    if (auto match = match_rms_norm(operation)) {
        if (find_backward(match->input, "stablehlo.dot_general") == boundary)
            return match;
    }
    for (mlir::Value operand : operation->getOperands())
        if (auto match = match_rms_norm_between(
                operand, boundary, visited))
            return match;
    return std::nullopt;
}

std::optional<RmsNormMatch> match_rms_norm_between(
    mlir::Value value, mlir::Operation* boundary)
{
    llvm::SmallPtrSet<mlir::Operation*, 32> visited;
    return match_rms_norm_between(value, boundary, visited);
}

std::optional<AttentionMatch> match_standard_attention(mlir::Operation* output_dot)
{
    if (!named(output_dot, "stablehlo.dot_general")
        || output_dot->getNumOperands() != 2 || output_dot->getNumResults() != 1)
        return std::nullopt;

    const auto result_type =
        llvm::dyn_cast<mlir::RankedTensorType>(output_dot->getResult(0).getType());
    const auto output_weight_type =
        llvm::dyn_cast<mlir::RankedTensorType>(output_dot->getOperand(1).getType());
    if (!result_type || !output_weight_type || result_type.getRank() != 2
        || output_weight_type.getRank() != 2)
        return std::nullopt;

    mlir::Operation* pv_dot =
        find_backward(output_dot->getOperand(0), "stablehlo.dot_general");
    if (!pv_dot || pv_dot->getNumOperands() != 2) return std::nullopt;
    mlir::Operation* qk_dot =
        find_backward(pv_dot->getOperand(0), "stablehlo.dot_general");
    mlir::Operation* value_dot =
        find_backward(pv_dot->getOperand(1), "stablehlo.dot_general");
    if (!qk_dot || !value_dot || qk_dot->getNumOperands() != 2)
        return std::nullopt;
    mlir::Operation* query_dot =
        find_backward(qk_dot->getOperand(0), "stablehlo.dot_general");
    mlir::Operation* key_dot =
        find_backward(qk_dot->getOperand(1), "stablehlo.dot_general");
    if (!query_dot || !key_dot || query_dot->getNumOperands() != 2
        || key_dot->getNumOperands() != 2 || value_dot->getNumOperands() != 2)
        return std::nullopt;

    mlir::Value input = query_dot->getOperand(0);
    if (key_dot->getOperand(0) != input || value_dot->getOperand(0) != input)
        return std::nullopt;
    const auto query_weight = match_scaled_weight(query_dot->getOperand(1));
    const auto key_weight = match_scaled_weight(key_dot->getOperand(1));
    const auto value_weight = match_scaled_weight(value_dot->getOperand(1));
    const auto output_weight = match_scaled_weight(output_dot->getOperand(1));
    if (!query_weight || !key_weight || !value_weight || !output_weight)
        return std::nullopt;

    const auto input_type = llvm::dyn_cast<mlir::RankedTensorType>(input.getType());
    const auto qk_lhs_type =
        llvm::dyn_cast<mlir::RankedTensorType>(qk_dot->getOperand(0).getType());
    const auto key_weight_storage =
        llvm::dyn_cast<mlir::RankedTensorType>(key_weight->storage.getType());
    if (!input_type || !qk_lhs_type || !key_weight_storage
        || input_type.getRank() != 2 || qk_lhs_type.getRank() != 3
        || key_weight_storage.getRank() != 2)
        return std::nullopt;

    const int64_t query_heads = qk_lhs_type.getDimSize(0);
    const int64_t head_dim = qk_lhs_type.getDimSize(2);
    if (query_heads <= 0 || head_dim <= 0
        || key_weight_storage.getDimSize(1) % head_dim != 0)
        return std::nullopt;

    const bool has_softmax =
        backward_slice_contains(pv_dot->getOperand(0), "stablehlo.exponential")
        && backward_slice_contains(pv_dot->getOperand(0), "stablehlo.reduce")
        && backward_slice_contains(pv_dot->getOperand(0), "stablehlo.divide");
    if (!has_softmax) return std::nullopt;
    const bool causal =
        backward_slice_contains(pv_dot->getOperand(0), "stablehlo.select")
        && backward_slice_contains(pv_dot->getOperand(0), "stablehlo.compare")
        && backward_slice_contains(pv_dot->getOperand(0), "stablehlo.iota");

    const auto query_norm = match_rms_norm_between(
        qk_dot->getOperand(0), query_dot);
    const auto key_norm = match_rms_norm_between(
        qk_dot->getOperand(1), key_dot);
    if (static_cast<bool>(query_norm) != static_cast<bool>(key_norm))
        return std::nullopt;
    if (query_norm && query_norm->epsilon != key_norm->epsilon)
        return std::nullopt;

    AttentionMatch match {
        output_dot,
        input,
        query_weight->storage,
        key_weight->storage,
        value_weight->storage,
        output_weight->storage,
        match_projection_bias(query_dot),
        match_projection_bias(key_dot),
        match_projection_bias(value_dot),
        query_norm ? query_norm->weight : mlir::Value {},
        key_norm ? key_norm->weight : mlir::Value {},
        query_norm ? query_norm->epsilon : 0.0f,
        query_weight->scale,
        key_weight->scale,
        value_weight->scale,
        output_weight->scale,
        input_type.getDimSize(0),
        input_type.getDimSize(1),
        query_heads,
        key_weight_storage.getDimSize(1) / head_dim,
        head_dim,
        100000.0f,
        head_dim,
        1.0f,
        {},
        causal,
        {},
    };
    collect_backward_slice(output_dot->getResult(0), match.operations);
    if (const auto theta = match_rope_theta(qk_dot))
        match.rope_theta = *theta;
    if (auto* cosine = find_backward(qk_dot->getOperand(0), "stablehlo.cosine")) {
        auto type = llvm::dyn_cast<mlir::RankedTensorType>(cosine->getResult(0).getType());
        if (type && type.getRank() == 2)
            match.rotary_dim = 2 * type.getDimSize(1);
        if (auto* angle = cosine->getOperand(0).getDefiningOp();
            named(angle, "stablehlo.multiply")) {
            for (auto operand : angle->getOperands()) {
                auto* constant = find_backward(operand, "stablehlo.constant");
                auto frequencies = constant ? constant->getAttrOfType<mlir::DenseFPElementsAttr>("value")
                                            : mlir::DenseFPElementsAttr {};
                if (frequencies && frequencies.getType().getRank() == 1
                    && frequencies.getNumElements() == match.rotary_dim / 2)
                    match.rope_inverse_frequencies = frequencies;
            }
        }
        for (auto* user : cosine->getResult(0).getUsers()) {
            if (!named(user, "stablehlo.multiply")) continue;
            for (auto operand : user->getOperands()) {
                if (operand == cosine->getResult(0)) continue;
                if (auto factor = scalar_constant_value(find_backward(operand, "stablehlo.constant")))
                    match.rope_attention_factor = *factor;
            }
        }
    }
    return match;
}

std::optional<W8A16FfnMatch> match_w8a16_ffn(mlir::Operation* final_convert)
{
    if (!named(final_convert, "stablehlo.convert") || final_convert->getNumOperands() != 1)
        return std::nullopt;
    auto result_type = llvm::dyn_cast<mlir::RankedTensorType>(final_convert->getResult(0).getType());
    if (!result_type
        || !is_lpu_16bit_float(result_type.getElementType()))
        return std::nullopt;
    auto* down_dot = final_convert->getOperand(0).getDefiningOp();
    if (!named(down_dot, "stablehlo.dot_general")) return std::nullopt;
    auto* swiglu_mul = down_dot->getOperand(0).getDefiningOp();
    if (!named(swiglu_mul, "stablehlo.multiply")) return std::nullopt;

    for (unsigned order = 0; order < 2; ++order) {
        auto* gated_mul = swiglu_mul->getOperand(order).getDefiningOp();
        auto* up_dot = swiglu_mul->getOperand(1 - order).getDefiningOp();
        if (!named(gated_mul, "stablehlo.multiply") || !named(up_dot, "stablehlo.dot_general"))
            continue;
        for (unsigned gate_order = 0; gate_order < 2; ++gate_order) {
            auto* gate_dot = gated_mul->getOperand(gate_order).getDefiningOp();
            auto* logistic = gated_mul->getOperand(1 - gate_order).getDefiningOp();
            if (!named(gate_dot, "stablehlo.dot_general") || !named(logistic, "stablehlo.logistic")
                || logistic->getOperand(0) != gate_dot->getResult(0))
                continue;
            mlir::Value input = converted_source(gate_dot->getOperand(0));
            mlir::Value up_input = converted_source(up_dot->getOperand(0));
            const auto gate_weight =
                match_scaled_weight(gate_dot->getOperand(1));
            const auto up_weight =
                match_scaled_weight(up_dot->getOperand(1));
            const auto down_weight =
                match_scaled_weight(down_dot->getOperand(1));
            if (!input || input != up_input || !gate_weight || !up_weight
                || !down_weight)
                continue;
            return W8A16FfnMatch {final_convert, down_dot, swiglu_mul, gated_mul,
                logistic, gate_dot, up_dot, input, gate_weight->storage,
                up_weight->storage, down_weight->storage, gate_weight->scale,
                up_weight->scale, down_weight->scale};
        }
    }
    return std::nullopt;
}

std::optional<SwigluMatch> match_swiglu(mlir::Operation* final_convert)
{
    if (!named(final_convert, "stablehlo.convert") || final_convert->getNumOperands() != 1)
        return std::nullopt;
    auto result_type = llvm::dyn_cast<mlir::RankedTensorType>(final_convert->getResult(0).getType());
    if (!result_type || !result_type.getElementType().isInteger(8)) return std::nullopt;
    auto* swiglu_mul = final_convert->getOperand(0).getDefiningOp();
    if (!named(swiglu_mul, "stablehlo.multiply") || swiglu_mul->getNumOperands() != 2)
        return std::nullopt;
    for (unsigned order = 0; order < 2; ++order) {
        auto* gated_mul = swiglu_mul->getOperand(order).getDefiningOp();
        auto* up_convert = swiglu_mul->getOperand(1 - order).getDefiningOp();
        if (!named(gated_mul, "stablehlo.multiply")
            || !named(up_convert, "stablehlo.convert")) continue;
        for (unsigned gate_order = 0; gate_order < 2; ++gate_order) {
            auto* gate_convert = gated_mul->getOperand(gate_order).getDefiningOp();
            auto* logistic = gated_mul->getOperand(1 - gate_order).getDefiningOp();
            if (!named(gate_convert, "stablehlo.convert")
                || !named(logistic, "stablehlo.logistic")
                || logistic->getOperand(0) != gate_convert->getResult(0)) continue;
            auto* gate_dot = gate_convert->getOperand(0).getDefiningOp();
            auto* up_dot = up_convert->getOperand(0).getDefiningOp();
            if (!named(gate_dot, "stablehlo.dot_general")
                || !named(up_dot, "stablehlo.dot_general")
                || gate_dot->getOperand(0) != up_dot->getOperand(0)) continue;
            if (!swiglu_mul->getResult(0).hasOneUse()
                || !gated_mul->getResult(0).hasOneUse()
                || !logistic->getResult(0).hasOneUse()
                || !up_convert->getResult(0).hasOneUse()
                || !gate_dot->getResult(0).hasOneUse()
                || !up_dot->getResult(0).hasOneUse()
                || !gate_convert->getResult(0).hasNUses(2))
                continue;
            return SwigluMatch {final_convert, swiglu_mul, gated_mul, logistic,
                gate_convert, up_convert, gate_dot, up_dot};
        }
    }
    return std::nullopt;
}

std::optional<FfnMatch> match_ffn(mlir::Operation* final_convert)
{
    if (!named(final_convert, "stablehlo.convert") || final_convert->getNumOperands() != 1)
        return std::nullopt;
    auto* down_dot = final_convert->getOperand(0).getDefiningOp();
    if (!named(down_dot, "stablehlo.dot_general") || down_dot->getNumOperands() != 2
        || !down_dot->getResult(0).hasOneUse())
        return std::nullopt;
    auto* hidden_convert = down_dot->getOperand(0).getDefiningOp();
    auto swiglu = match_swiglu(hidden_convert);
    if (!swiglu) return std::nullopt;
    return FfnMatch {final_convert, down_dot, *swiglu};
}

namespace hlo = mlir::stablehlo;

// Match the exact binary reducer/comparator body, including the order of its
// first operand pair. Stable sort then breaks score ties by original position.
mlir::Operation* ordered_binary_body(mlir::Region& region, llvm::StringRef name)
{
    auto& block = region.front();
    if (block.getNumArguments() < 2 || block.getOperations().size() != 2)
        return nullptr;
    auto* operation = &block.front();
    auto* ret = block.getTerminator();
    if (!named(operation, name) || operation->getNumOperands() != 2 ||
        operation->getOperand(0) != block.getArgument(0) ||
        operation->getOperand(1) != block.getArgument(1) ||
        !named(ret, "stablehlo.return") || ret->getNumOperands() != 1 ||
        ret->getOperand(0) != operation->getResult(0))
        return nullptr;
    return operation;
}

bool compare_body(hlo::SortOp sort, hlo::ComparisonDirection direction,
                  hlo::ComparisonType type)
{
    auto compare = llvm::dyn_cast_or_null<hlo::CompareOp>(
        ordered_binary_body(sort.getComparator(), "stablehlo.compare"));
    return compare && compare.getComparisonDirection() == direction &&
        (!compare.getCompareType() || *compare.getCompareType() == type);
}

mlir::Value match_top512(hlo::SortOp sorted_positions)
{
    if (sorted_positions.getDimension() != 0 ||
        sorted_positions->getNumOperands() != 1 ||
        !compare_body(sorted_positions, hlo::ComparisonDirection::LT,
                      hlo::ComparisonType::SIGNED))
        return {};
    auto slice = sorted_positions->getOperand(0).getDefiningOp<hlo::SliceOp>();
    if (!slice || slice.getStartIndices() != llvm::ArrayRef<int64_t>{0} ||
        slice.getStrides() != llvm::ArrayRef<int64_t>{1})
        return {};
    const auto index = llvm::dyn_cast<mlir::OpResult>(slice.getOperand());
    auto sort = slice.getOperand().getDefiningOp<hlo::SortOp>();
    if (!sort || !index || index.getResultNumber() != 1 ||
        sort->getNumOperands() != 2 || sort.getDimension() != 0 ||
        !sort.getIsStable() ||
        !compare_body(sort, hlo::ComparisonDirection::GT,
                      hlo::ComparisonType::FLOAT))
        return {};
    const auto scores = sort->getOperand(0);
    const auto shape = llvm::dyn_cast<mlir::RankedTensorType>(scores.getType());
    const auto ids = llvm::dyn_cast<mlir::RankedTensorType>(index.getType());
    auto iota = sort->getOperand(1).getDefiningOp<hlo::IotaOp>();
    if (!shape || !ids || !shape.hasStaticShape() || shape.getRank() != 1 ||
        shape.getDimSize(0) <= 0 || !shape.getElementType().isF32() ||
        !ids.getElementType().isInteger(32) || !iota ||
        iota.getIotaDimension() != 0 ||
        slice.getLimitIndices() != llvm::ArrayRef<int64_t>{
            std::min<int64_t>(512, shape.getDimSize(0))})
        return {};
    return scores;
}

std::optional<std::array<mlir::Value, 3>> match_indexer(hlo::ReduceOp reduce)
{
    if (reduce->getNumOperands() != 2 || reduce->getNumResults() != 1 ||
        reduce.getDimensions() != llvm::ArrayRef<int64_t>{1} ||
        scalar_constant(reduce->getOperand(1)) != 0.0f ||
        !ordered_binary_body(reduce.getBody(), "stablehlo.add"))
        return std::nullopt;
    auto* multiply = defining(reduce->getOperand(0), "stablehlo.multiply");
    if (!multiply) return std::nullopt;
    for (unsigned order : {0u, 1u}) {
        auto weights = multiply->getOperand(order)
            .getDefiningOp<hlo::BroadcastInDimOp>();
        auto* relu = defining(multiply->getOperand(1 - order), "stablehlo.maximum");
        if (!weights || weights.getBroadcastDimensions() != llvm::ArrayRef<int64_t>{1} ||
            !relu)
            continue;
        for (unsigned data : {0u, 1u}) {
            if (scalar_constant(relu->getOperand(1 - data)) != 0.0f) continue;
            auto dot = relu->getOperand(data).getDefiningOp<hlo::DotGeneralOp>();
            if (!dot || dot->getAttr("algorithm")) continue;
            const auto lhs = llvm::dyn_cast<mlir::RankedTensorType>(dot.getLhs().getType());
            const auto rhs = llvm::dyn_cast<mlir::RankedTensorType>(dot.getRhs().getType());
            if (!lhs || !rhs || !lhs.getElementType().isF32() ||
                !rhs.getElementType().isF32())
                continue;
            const auto dims = dot.getDotDimensionNumbers();
            if (!dims.getLhsBatchingDimensions().empty() ||
                !dims.getRhsBatchingDimensions().empty() ||
                dims.getLhsContractingDimensions() != llvm::ArrayRef<int64_t>{1} ||
                dims.getRhsContractingDimensions() != llvm::ArrayRef<int64_t>{1})
                continue;
            const auto keys = converted_source(dot.getLhs());
            const auto query = converted_source(dot.getRhs());
            const auto weight_type = llvm::dyn_cast<mlir::RankedTensorType>(
                weights.getOperand().getType());
            if (!keys || !query || !weight_type || !weight_type.hasStaticShape() ||
                weight_type.getRank() != 1 ||
                !weight_type.getElementType().isF32())
                continue;
            const auto key_type = llvm::dyn_cast<mlir::RankedTensorType>(keys.getType());
            const auto query_type = llvm::dyn_cast<mlir::RankedTensorType>(query.getType());
            const auto result = llvm::dyn_cast<mlir::RankedTensorType>(
                reduce->getResult(0).getType());
            if (!key_type || !query_type || !result ||
                !key_type.hasStaticShape() || !query_type.hasStaticShape() ||
                !result.hasStaticShape() || key_type.getRank() != 2 ||
                query_type.getRank() != 2 || result.getRank() != 1 ||
                !key_type.getElementType().isBF16() ||
                !query_type.getElementType().isBF16() ||
                !result.getElementType().isF32())
                continue;
            return std::array<mlir::Value, 3>{query, keys, weights.getOperand()};
        }
    }
    return std::nullopt;
}

void recognize_csa2(mlir::func::FuncOp function, mlir::IRRewriter& rewriter)
{
    llvm::SmallVector<hlo::SortOp> sorts;
    llvm::SmallVector<hlo::ReduceOp> reductions;
    llvm::SmallPtrSet<mlir::Operation*, 32> replaced_inputs;
    function.walk([&](hlo::SortOp sort) { sorts.push_back(sort); });
    function.walk([&](hlo::ReduceOp reduce) { reductions.push_back(reduce); });
    for (auto sort : llvm::reverse(sorts)) {
        const auto scores = match_top512(sort);
        if (!scores) continue;
        collect_backward_slice(sort->getOperand(0), replaced_inputs);
        rewriter.setInsertionPoint(sort);
        mlir::OperationState state(sort.getLoc(), kernel::Top512IndicesOp::getOperationName());
        state.addOperands(scores);
        state.addTypes(sort->getResultTypes());
        rewriter.replaceOp(sort, rewriter.create(state)->getResults());
    }
    for (auto reduce : reductions) {
        const auto operands = match_indexer(reduce);
        if (!operands) continue;
        for (auto operand : reduce->getOperands())
            collect_backward_slice(operand, replaced_inputs);
        rewriter.setInsertionPoint(reduce);
        mlir::OperationState state(reduce.getLoc(), kernel::IndexerScoreOp::getOperationName());
        state.addOperands(*operands);
        state.addTypes(reduce->getResultTypes());
        rewriter.replaceOp(reduce, rewriter.create(state)->getResults());
    }
    for (auto& block : function.getBody()) {
        for (auto iterator = block.rbegin(); iterator != block.rend();) {
            auto* operation = &*iterator++;
            if (replaced_inputs.contains(operation) && operation->use_empty() &&
                mlir::isMemoryEffectFree(operation))
                rewriter.eraseOp(operation);
        }
    }
}

class LowerStableHloToKernelPass final
    : public mlir::PassWrapper<LowerStableHloToKernelPass, mlir::OperationPass<mlir::func::FuncOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerStableHloToKernelPass)

    llvm::StringRef getArgument() const final { return "ftlpu-stablehlo-to-kernel"; }
    llvm::StringRef getDescription() const final
    {
        return "Lowers rank-2 stablehlo.dot_general operations to ftlpu.kernel.matmul";
    }

    void runOnOperation() final
    {
        mlir::IRRewriter rewriter(&getContext());
        recognize_csa2(getOperation(), rewriter);
        llvm::SmallVector<mlir::Operation*> attention_roots;
        getOperation().walk([&](mlir::Operation* operation) {
            if (named(operation, "stablehlo.dot_general"))
                attention_roots.push_back(operation);
        });
        llvm::SmallPtrSet<mlir::Operation*, 32> erased_attention_operations;
        for (mlir::Operation* root : llvm::reverse(attention_roots)) {
            if (erased_attention_operations.contains(root)) continue;
            if (!root->getBlock()) continue;
            const auto match = match_standard_attention(root);
            if (!match) continue;
            erased_attention_operations.insert(
                match->operations.begin(), match->operations.end());
            rewriter.setInsertionPoint(root);
            const auto result_type =
                llvm::cast<mlir::RankedTensorType>(root->getResult(0).getType());
            const mlir::Type element_type = result_type.getElementType();
            const int64_t query_width = match->query_heads * match->head_dim;
            const int64_t kv_width = match->kv_heads * match->head_dim;
            const auto tensor_type = [&](llvm::ArrayRef<int64_t> shape) {
                return mlir::RankedTensorType::get(shape, element_type);
            };
            const auto create_reshape = [&](mlir::Value input, mlir::Type type) {
                mlir::OperationState state(root->getLoc(),
                    kernel::ReshapeOp::getOperationName());
                state.addOperands(input);
                state.addTypes(type);
                return llvm::cast<kernel::ReshapeOp>(rewriter.create(state));
            };
            const auto create_transpose = [&](mlir::Value input, mlir::Type type) {
                mlir::OperationState state(root->getLoc(),
                    kernel::TransposeOp::getOperationName());
                state.addOperands(input);
                state.addTypes(type);
                state.addAttribute("permutation",
                    rewriter.getDenseI64ArrayAttr({1, 0, 2}));
                return llvm::cast<kernel::TransposeOp>(rewriter.create(state));
            };
            const auto create_rope = [&](mlir::Value input, int64_t heads) {
                mlir::OperationState state(root->getLoc(),
                    kernel::RopeOp::getOperationName());
                state.addOperands(input);
                state.addTypes(input.getType());
                state.addAttribute("heads", rewriter.getI64IntegerAttr(heads));
                state.addAttribute("head_dim",
                    rewriter.getI64IntegerAttr(match->head_dim));
                state.addAttribute("theta",
                    rewriter.getF32FloatAttr(match->rope_theta));
                state.addAttribute("rotary_dim", rewriter.getI64IntegerAttr(match->rotary_dim));
                state.addAttribute("attention_factor", rewriter.getF32FloatAttr(match->rope_attention_factor));
                if (match->rope_inverse_frequencies)
                    state.addAttribute("inverse_frequencies", match->rope_inverse_frequencies);
                return llvm::cast<kernel::RopeOp>(rewriter.create(state));
            };
            const auto create_head_norm = [&](mlir::Value input,
                                               mlir::Value weight,
                                               int64_t heads) {
                if (!weight)
                    return create_reshape(input, tensor_type(
                        {match->seq_len, heads, match->head_dim}));
                auto flattened = create_reshape(input, tensor_type(
                    {match->seq_len * heads, match->head_dim}));
                mlir::OperationState state(root->getLoc(),
                    kernel::RmsNormOp::getOperationName());
                state.addOperands({flattened.getResult(), weight});
                state.addTypes(flattened.getResult().getType());
                state.addAttribute("axis", rewriter.getI64IntegerAttr(-1));
                state.addAttribute("epsilon", rewriter.getF32FloatAttr(
                    match->qk_norm_epsilon));
                auto normalized = llvm::cast<kernel::RmsNormOp>(
                    rewriter.create(state));
                return create_reshape(normalized.getResult(), tensor_type(
                    {match->seq_len, heads, match->head_dim}));
            };
            const auto create_bias_add = [&](mlir::Value input,
                                              mlir::Value bias) -> mlir::Value {
                if (!bias) return input;
                mlir::OperationState state(root->getLoc(),
                    kernel::BiasAddOp::getOperationName());
                state.addOperands({input, bias});
                state.addTypes(input.getType());
                return rewriter.create(state)->getResult(0);
            };
            const auto create_gqa = [&](mlir::Value input) {
                mlir::OperationState state(root->getLoc(),
                    kernel::GqaBroadcastOp::getOperationName());
                state.addOperands(input);
                state.addTypes(tensor_type(
                    {match->seq_len, match->query_heads, match->head_dim}));
                state.addAttribute("query_heads",
                    rewriter.getI64IntegerAttr(match->query_heads));
                state.addAttribute("kv_heads",
                    rewriter.getI64IntegerAttr(match->kv_heads));
                return llvm::cast<kernel::GqaBroadcastOp>(rewriter.create(state));
            };
            const auto create_batch_matmul = [&](mlir::Value lhs, mlir::Value rhs,
                                                  mlir::Type type,
                                                  bool transpose_rhs,
                                                  llvm::StringRef role) {
                mlir::OperationState state(root->getLoc(),
                    kernel::BatchMatmulOp::getOperationName());
                state.addOperands({lhs, rhs});
                state.addTypes(type);
                state.addAttribute("transpose_rhs",
                    rewriter.getBoolAttr(transpose_rhs));
                state.addAttribute("role", rewriter.getStringAttr(role));
                return llvm::cast<kernel::BatchMatmulOp>(rewriter.create(state));
            };

            auto query_2d = rewriter.create<kernel::MatmulOp>(root->getLoc(),
                match->input, match->query_weight,
                tensor_type({match->seq_len, query_width}),
                match->seq_len, query_width, match->hidden);
            query_2d.setRhsScaleAttr(
                rewriter.getF32FloatAttr(match->query_scale));
            auto key_2d = rewriter.create<kernel::MatmulOp>(root->getLoc(),
                match->input, match->key_weight,
                tensor_type({match->seq_len, kv_width}),
                match->seq_len, kv_width, match->hidden);
            key_2d.setRhsScaleAttr(
                rewriter.getF32FloatAttr(match->key_scale));
            auto value_2d = rewriter.create<kernel::MatmulOp>(root->getLoc(),
                match->input, match->value_weight,
                tensor_type({match->seq_len, kv_width}),
                match->seq_len, kv_width, match->hidden);
            value_2d.setRhsScaleAttr(
                rewriter.getF32FloatAttr(match->value_scale));

            const mlir::Value biased_query = create_bias_add(
                query_2d.getResult(), match->query_bias);
            const mlir::Value biased_key = create_bias_add(
                key_2d.getResult(), match->key_bias);
            const mlir::Value biased_value = create_bias_add(
                value_2d.getResult(), match->value_bias);
            auto query_heads = create_head_norm(biased_query,
                match->query_norm_weight, match->query_heads);
            auto key_heads = create_head_norm(biased_key,
                match->key_norm_weight, match->kv_heads);
            auto value_heads = create_reshape(biased_value,
                tensor_type({match->seq_len, match->kv_heads, match->head_dim}));
            auto query_rope = create_rope(query_heads.getResult(), match->query_heads);
            auto key_rope = create_rope(key_heads.getResult(), match->kv_heads);
            auto key_gqa = create_gqa(key_rope.getResult());
            auto value_gqa = create_gqa(value_heads.getResult());
            const auto bhsd_type =
                tensor_type({match->query_heads, match->seq_len, match->head_dim});
            auto query_bhsd = create_transpose(query_rope.getResult(), bhsd_type);
            auto key_bhsd = create_transpose(key_gqa.getResult(), bhsd_type);
            auto value_bhsd = create_transpose(value_gqa.getResult(), bhsd_type);
            const auto score_type =
                tensor_type({match->query_heads, match->seq_len, match->seq_len});
            auto scores = create_batch_matmul(query_bhsd.getResult(),
                key_bhsd.getResult(), score_type, true, "qk");

            mlir::OperationState softmax_state(root->getLoc(),
                kernel::SoftmaxOp::getOperationName());
            softmax_state.addOperands(scores.getResult());
            softmax_state.addTypes(score_type);
            softmax_state.addAttribute("axis", rewriter.getI64IntegerAttr(-1));
            softmax_state.addAttribute("scale", rewriter.getF32FloatAttr(
                1.0f / std::sqrt(static_cast<float>(match->head_dim))));
            softmax_state.addAttribute("causal", rewriter.getBoolAttr(match->causal));
            auto probability = llvm::cast<kernel::SoftmaxOp>(
                rewriter.create(softmax_state));
            auto context_bhsd = create_batch_matmul(probability.getResult(),
                value_bhsd.getResult(), bhsd_type, false, "pv");
            auto context_shd = create_transpose(context_bhsd.getResult(),
                tensor_type({match->seq_len, match->query_heads, match->head_dim}));
            auto context = create_reshape(context_shd.getResult(),
                tensor_type({match->seq_len, query_width}));
            auto output = rewriter.create<kernel::MatmulOp>(root->getLoc(),
                context.getResult(), match->output_weight, result_type,
                match->seq_len, match->hidden, query_width);
            output.setRhsScaleAttr(
                rewriter.getF32FloatAttr(match->output_scale));
            rewriter.replaceOp(root, output.getResult());

            llvm::SmallVector<mlir::Operation*> block_operations;
            for (mlir::Operation& operation : getOperation().getBody().front())
                block_operations.push_back(&operation);
            for (mlir::Operation* operation : llvm::reverse(block_operations)) {
                if (match->operations.contains(operation) && operation->use_empty())
                    rewriter.eraseOp(operation);
            }
        }

        llvm::SmallVector<mlir::Operation*> converts;
        getOperation().walk([&](mlir::Operation* operation) {
            if (named(operation, "stablehlo.convert")) converts.push_back(operation);
        });
        for (mlir::Operation* convert : llvm::reverse(converts)) {
            if (!convert->getBlock()) continue;
            auto match = match_rms_norm(convert);
            if (!match) continue;
            rewriter.setInsertionPoint(convert);
            mlir::OperationState state(
                convert->getLoc(), kernel::RmsNormOp::getOperationName());
            state.addOperands({match->input, match->weight});
            state.addTypes(convert->getResult(0).getType());
            state.addAttribute("axis", rewriter.getI64IntegerAttr(-1));
            state.addAttribute(
                "epsilon", rewriter.getF32FloatAttr(match->epsilon));
            auto lowered =
                llvm::cast<kernel::RmsNormOp>(rewriter.create(state));
            rewriter.replaceOp(convert, lowered.getResult());
            llvm::SmallVector<mlir::Operation*> blockOperations;
            for (mlir::Operation& operation :
                getOperation().getBody().front())
                blockOperations.push_back(&operation);
            bool erased = true;
            while (erased) {
                erased = false;
                for (mlir::Operation*& operation :
                    llvm::reverse(blockOperations)) {
                    if (operation && match->operations.contains(operation)
                        && operation->getBlock()
                        && operation->use_empty()) {
                        rewriter.eraseOp(operation);
                        operation = nullptr;
                        erased = true;
                    }
                }
            }
        }
        converts.clear();
        getOperation().walk([&](mlir::Operation* operation) {
            if (named(operation, "stablehlo.convert"))
                converts.push_back(operation);
        });
        // Normalize each projection independently. A square Linear weight
        // still needs its RHS transpose when it contracts dimension one.
        const auto ffn_weight = [&](mlir::Operation* operation, mlir::Value weight) -> mlir::Value {
            auto dot = llvm::cast<hlo::DotGeneralOp>(operation);
            const auto dims = dot.getDotDimensionNumbers();
            auto type = llvm::dyn_cast<mlir::RankedTensorType>(weight.getType());
            if (!type || type.getRank() != 2 || !dims.getLhsBatchingDimensions().empty() ||
                !dims.getRhsBatchingDimensions().empty() ||
                dims.getLhsContractingDimensions() != llvm::ArrayRef<int64_t>{1} ||
                dims.getRhsContractingDimensions().size() != 1 || operation->getAttr("algorithm")) {
                operation->emitError("unsupported FFN matrix contraction or dot algorithm");
                return {};
            }
            if (dims.getRhsContractingDimensions().front() == 0) return weight;
            mlir::OperationState state(operation->getLoc(), kernel::TransposeOp::getOperationName());
            state.addOperands(weight);
            state.addTypes(mlir::RankedTensorType::get(
                {type.getDimSize(1), type.getDimSize(0)}, type.getElementType()));
            state.addAttribute("permutation", rewriter.getDenseI64ArrayAttr({1, 0}));
            return rewriter.create(state)->getResult(0);
        };
        const auto create_ffn_graph = [&](mlir::Location location,
                                          mlir::Value input,
                                          mlir::Value gate_weight,
                                          mlir::Value up_weight,
                                          mlir::Value down_weight,
                                          mlir::Type hidden_type,
                                          mlir::Type result_type,
                                          int64_t m, int64_t k,
                                          int64_t hidden, int64_t n,
                                          float gate_scale,
                                          float up_scale,
                                          float down_scale) {
            auto gate = rewriter.create<kernel::MatmulOp>(location,
                input, gate_weight, hidden_type, m, hidden, k);
            gate.setRhsScaleAttr(
                rewriter.getF32FloatAttr(gate_scale));
            auto up = rewriter.create<kernel::MatmulOp>(location,
                input, up_weight, hidden_type, m, hidden, k);
            up.setRhsScaleAttr(
                rewriter.getF32FloatAttr(up_scale));
            mlir::OperationState swish_state(location,
                kernel::SwishOp::getOperationName());
            swish_state.addOperands(gate.getResult());
            swish_state.addTypes(hidden_type);
            auto swish = llvm::cast<kernel::SwishOp>(
                rewriter.create(swish_state));
            mlir::OperationState multiply_state(location,
                kernel::ElementwiseOp::getOperationName());
            multiply_state.addOperands({swish.getResult(), up.getResult()});
            multiply_state.addTypes(hidden_type);
            multiply_state.addAttribute("kind",
                rewriter.getStringAttr("multiply"));
            auto gated = llvm::cast<kernel::ElementwiseOp>(
                rewriter.create(multiply_state));
            auto down = rewriter.create<kernel::MatmulOp>(location,
                gated.getResult(), down_weight, result_type, m, n, hidden);
            down.setRhsScaleAttr(
                rewriter.getF32FloatAttr(down_scale));
            return down;
        };
        for (mlir::Operation* convert : llvm::reverse(converts)) {
            if (!convert->getBlock()) continue;
            if (auto match = match_w8a16_ffn(convert)) {
                auto input_type = llvm::cast<mlir::RankedTensorType>(match->input.getType());
                auto result_type = llvm::cast<mlir::RankedTensorType>(convert->getResult(0).getType());
                rewriter.setInsertionPoint(convert);
                auto gate = ffn_weight(match->gate_dot, match->gate_weight);
                auto up = ffn_weight(match->up_dot, match->up_weight);
                auto down = ffn_weight(match->down_dot, match->down_weight);
                if (!gate || !up || !down) {
                    signalPassFailure();
                    return;
                }
                auto lowered = create_ffn_graph(convert->getLoc(),
                    match->input, gate, up, down, match->gate_dot->getResult(0).getType(),
                    result_type, input_type.getDimSize(0), input_type.getDimSize(1),
                    llvm::cast<mlir::RankedTensorType>(gate.getType()).getDimSize(1), result_type.getDimSize(1),
                    match->gate_scale, match->up_scale, match->down_scale);
                rewriter.replaceOp(convert, lowered.getResult());
                // The dead StableHLO sweep below runs after the convert walk.
                // Other conversions in the matched graph may still be in that
                // worklist, or feed another live use of a projection.
                continue;
            }
            if (auto match = match_ffn(convert)) {
                auto input_type = llvm::cast<mlir::RankedTensorType>(
                    match->swiglu.gate_dot->getOperand(0).getType());
                auto result_type = llvm::cast<mlir::RankedTensorType>(
                    match->final_convert->getResult(0).getType());
                rewriter.setInsertionPoint(match->final_convert);
                auto gate = ffn_weight(match->swiglu.gate_dot, match->swiglu.gate_dot->getOperand(1));
                auto up = ffn_weight(match->swiglu.up_dot, match->swiglu.up_dot->getOperand(1));
                auto down = ffn_weight(match->down_dot, match->down_dot->getOperand(1));
                if (!gate || !up || !down) {
                    signalPassFailure();
                    return;
                }
                auto lowered = create_ffn_graph(match->final_convert->getLoc(),
                    match->swiglu.gate_dot->getOperand(0), gate, up, down,
                    match->swiglu.gate_dot->getResult(0).getType(), result_type,
                    input_type.getDimSize(0), input_type.getDimSize(1),
                    llvm::cast<mlir::RankedTensorType>(gate.getType()).getDimSize(1), result_type.getDimSize(1),
                    1.0f, 1.0f, 1.0f);
                rewriter.replaceOp(match->final_convert, lowered.getResult());
                rewriter.eraseOp(match->down_dot);
                for (mlir::Operation* op : {match->swiglu.final_convert,
                         match->swiglu.swiglu_mul, match->swiglu.gated_mul,
                         match->swiglu.logistic, match->swiglu.gate_convert,
                         match->swiglu.up_convert, match->swiglu.gate_dot,
                         match->swiglu.up_dot})
                    rewriter.eraseOp(op);
                continue;
            }
            auto match = match_swiglu(convert);
            if (!match) continue;
            auto input_type = llvm::dyn_cast<mlir::RankedTensorType>(
                match->gate_dot->getOperand(0).getType());
            auto weight_type = llvm::dyn_cast<mlir::RankedTensorType>(
                match->gate_dot->getOperand(1).getType());
            auto result_type = llvm::dyn_cast<mlir::RankedTensorType>(
                match->final_convert->getResult(0).getType());
            if (!input_type || !weight_type || !result_type) continue;
            rewriter.setInsertionPoint(match->final_convert);
            auto lowered = rewriter.create<kernel::SwigluOp>(match->final_convert->getLoc(),
                match->gate_dot->getOperand(0), match->gate_dot->getOperand(1),
                match->up_dot->getOperand(1), result_type,
                input_type.getDimSize(0), weight_type.getDimSize(1), input_type.getDimSize(1),
                1.0f, 1.0f, 1.0f, 0);
            rewriter.replaceOp(match->final_convert, lowered.getResult());
            for (mlir::Operation* op : {match->swiglu_mul, match->gated_mul,
                     match->logistic, match->gate_convert, match->up_convert,
                     match->gate_dot, match->up_dot})
                rewriter.eraseOp(op);
        }

        // Quantized StableHLO represents runtime weights as convert followed
        // by a scalar multiply. Composite attention/FFN lowering replaces the
        // dots with scaled Kernel IR, so remove the now-dead scale subgraphs
        // before generic elementwise lowering sees them.
        bool erased_dead_stablehlo = true;
        while (erased_dead_stablehlo) {
            erased_dead_stablehlo = false;
            llvm::SmallVector<mlir::Operation*> operations;
            for (mlir::Operation& operation :
                 getOperation().getBody().front())
                operations.push_back(&operation);
            for (mlir::Operation* operation : llvm::reverse(operations)) {
                if (operation->getName().getDialectNamespace()
                        != "stablehlo"
                    || !operation->use_empty()
                    || operation->hasTrait<
                        mlir::OpTrait::IsTerminator>())
                    continue;
                rewriter.eraseOp(operation);
                erased_dead_stablehlo = true;
            }
        }

        llvm::SmallVector<mlir::Operation*> dot_generals;
        getOperation().walk([&](mlir::Operation* operation) {
            if (llvm::isa<hlo::DotGeneralOp, hlo::DotOp>(operation)) {
                dot_generals.push_back(operation);
            }
        });

        for (mlir::Operation* dot_general : dot_generals) {
            if (dot_general->getNumOperands() != 2 || dot_general->getNumResults() != 1) {
                dot_general->emitError("expected two operands and one result");
                signalPassFailure();
                return;
            }
            const auto lhs = llvm::dyn_cast<mlir::RankedTensorType>(dot_general->getOperand(0).getType());
            const auto rhs = llvm::dyn_cast<mlir::RankedTensorType>(dot_general->getOperand(1).getType());
            const auto result = llvm::dyn_cast<mlir::RankedTensorType>(dot_general->getResult(0).getType());
            // For Linear, the RHS contracts dimension 1. Preserve that
            // orientation even for square weights where shapes alone match.
            bool transposeRhs = false;
            if (auto dot = llvm::dyn_cast<hlo::DotGeneralOp>(dot_general)) {
                const auto dims = dot.getDotDimensionNumbers();
                if (!dims.getLhsBatchingDimensions().empty() || !dims.getRhsBatchingDimensions().empty() ||
                    dims.getLhsContractingDimensions() != llvm::ArrayRef<int64_t>{1} ||
                    dims.getRhsContractingDimensions().size() != 1 || dot->getAttr("algorithm")) {
                    dot->emitError("unsupported matrix contraction or dot algorithm");
                    signalPassFailure();
                    return;
                }
                transposeRhs = dims.getRhsContractingDimensions().front() == 1;
            }
            if (!lhs || !rhs || !result || lhs.getRank() != 2 || rhs.getRank() != 2 || result.getRank() != 2
                || lhs.getDimSize(1) != rhs.getDimSize(transposeRhs ? 1 : 0)
                || lhs.getDimSize(0) != result.getDimSize(0)
                || rhs.getDimSize(transposeRhs ? 0 : 1) != result.getDimSize(1)) {
                dot_general->emitError("only well-formed rank-2 matrix multiplication is supported");
                signalPassFailure();
                return;
            }

            mlir::Value loweredRhs = dot_general->getOperand(1);
            if (auto transpose = loweredRhs.getDefiningOp<hlo::TransposeOp>()) {
                auto permutation = transpose->getAttrOfType<mlir::DenseI64ArrayAttr>("permutation");
                if (permutation && permutation.asArrayRef() == llvm::ArrayRef<int64_t>{1, 0}) {
                    loweredRhs = transpose->getOperand(0);
                    transposeRhs = !transposeRhs;
                }
            }
            float rhsScale = 1.0f;
            if (const auto scaledWeight = match_scaled_weight(loweredRhs)) {
                const auto storageType =
                    llvm::dyn_cast<mlir::RankedTensorType>(
                        scaledWeight->storage.getType());
                if (storageType
                    && storageType.getElementType().isInteger(8)
                    && is_lpu_16bit_float(lhs.getElementType())
                    && (is_lpu_16bit_float(result.getElementType()) ||
                        (lhs.getElementType().isBF16() && result.getElementType().isF32()))) {
                    loweredRhs = scaledWeight->storage;
                    rhsScale = scaledWeight->scale;
                }
            }
            rewriter.setInsertionPoint(dot_general);
            if (transposeRhs) {
                mlir::OperationState state(dot_general->getLoc(), kernel::TransposeOp::getOperationName());
                state.addOperands(loweredRhs);
                state.addTypes(mlir::RankedTensorType::get(
                    {lhs.getDimSize(1), result.getDimSize(1)},
                    llvm::cast<mlir::RankedTensorType>(loweredRhs.getType()).getElementType()));
                state.addAttribute("permutation", rewriter.getDenseI64ArrayAttr({1, 0}));
                loweredRhs = rewriter.create(state)->getResult(0);
            }
            const auto lowered = rewriter.create<kernel::MatmulOp>(dot_general->getLoc(),
                dot_general->getOperand(0), loweredRhs, result,
                lhs.getShape()[0], result.getShape()[1], lhs.getShape()[1]);
            lowered->setAttr(
                "rhs_scale", rewriter.getF32FloatAttr(rhsScale));
            rewriter.replaceOp(dot_general, lowered->getResult(0));
        }

        bool erasedDeadStablehlo = true;
        while (erasedDeadStablehlo) {
            erasedDeadStablehlo = false;
            llvm::SmallVector<mlir::Operation*> operations;
            for (mlir::Operation& operation :
                 getOperation().getBody().front())
                operations.push_back(&operation);
            for (mlir::Operation* operation :
                 llvm::reverse(operations)) {
                if (operation->getName().getDialectNamespace()
                        != "stablehlo"
                    || !operation->use_empty()
                    || operation->hasTrait<
                        mlir::OpTrait::IsTerminator>())
                    continue;
                rewriter.eraseOp(operation);
                erasedDeadStablehlo = true;
            }
        }

        llvm::SmallVector<mlir::Operation*> elementwiseOperations;
        getOperation().walk([&](mlir::Operation* operation) {
            if (named(operation, "stablehlo.add")
                || named(operation, "stablehlo.multiply"))
                elementwiseOperations.push_back(operation);
        });
        for (mlir::Operation* operation :
            llvm::reverse(elementwiseOperations)) {
            if (!operation->getBlock() || operation->getNumOperands() != 2
                || operation->getNumResults() != 1)
                continue;
            const auto lhs = llvm::dyn_cast<mlir::RankedTensorType>(
                operation->getOperand(0).getType());
            const auto rhs = llvm::dyn_cast<mlir::RankedTensorType>(
                operation->getOperand(1).getType());
            const auto result = llvm::dyn_cast<mlir::RankedTensorType>(
                operation->getResult(0).getType());
            if (!lhs || lhs != rhs || lhs != result || lhs.getRank() != 2)
                continue;
            rewriter.setInsertionPoint(operation);
            mlir::OperationState state(operation->getLoc(),
                kernel::ElementwiseOp::getOperationName());
            auto operands = llvm::SmallVector<mlir::Value>(operation->getOperands());
            if (named(operation, "stablehlo.multiply")) {
                auto immediate = scalar_constant(operands[1]);
                if (!immediate) {
                    immediate = scalar_constant(operands[0]);
                    if (immediate) std::swap(operands[0], operands[1]);
                }
                if (immediate) {
                    state.addAttribute("rhs_immediate", rewriter.getF32FloatAttr(*immediate));
                    // The scalar is carried by the VXM instruction, so it
                    // needs neither an activation allocation nor a MEM read.
                    operands[1] = operands[0];
                }
            }
            state.addOperands(operands);
            state.addTypes(result);
            state.addAttribute("kind", rewriter.getStringAttr(
                named(operation, "stablehlo.add") ? "add" : "multiply"));
            auto lowered =
                llvm::cast<kernel::ElementwiseOp>(rewriter.create(state));
            rewriter.replaceOp(operation, lowered.getResult());
        }

        llvm::SmallVector<mlir::Operation*> deadConstants;
        getOperation().walk([&](mlir::Operation* operation) {
            if (named(operation, "stablehlo.constant")
                && operation->use_empty())
                deadConstants.push_back(operation);
        });
        for (mlir::Operation* operation : llvm::reverse(deadConstants))
            rewriter.eraseOp(operation);
    }
};

} // namespace

std::unique_ptr<mlir::Pass> create_lower_stablehlo_to_kernel_pass()
{
    return std::make_unique<LowerStableHloToKernelPass>();
}

void recognize_csa2_kernels(mlir::func::FuncOp function)
{
    mlir::IRRewriter rewriter(function.getContext());
    recognize_csa2(function, rewriter);
}

void register_ftlpu_passes()
{
    register_plan_passes();
    static mlir::PassRegistration<LowerStableHloToKernelPass> registration;
    (void)registration;
}

} // namespace ftlpu::compiler
