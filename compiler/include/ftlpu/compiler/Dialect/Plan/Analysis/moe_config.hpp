#pragma once
#include "ftlpu/compiler/Dialect/Plan/Analysis/moe_matmul.hpp"
#include "ftlpu/compiler/Native/moe_tile_program.hpp"
#include <stdexcept>

namespace ftlpu::compiler::plan {
// Kernel and Tensor carry the same routing semantics. Neither importer
// nor the executable writer is responsible for selecting page geometry.
template<class Op>
native::MoeTileConfig moeConfig(Op moe) {
    if (moe.getScoreFunction() != "softmax" || moe.getGroupReduce() != "none" ||
        moe.getChoiceBias() || !moe.getNormalize() ||
        moe.getRoutedScale().convertToDouble() != 1.0 ||
        moe.getSharedExpert() != "sigmoid")
        throw std::runtime_error("MoE backend currently supports normalized softmax with a sigmoid-gated shared expert");
    const auto hidden = moe.getHidden().getType();
    const auto experts = moe.getRouter().getType().getDimSize(0);
    const auto k = moe.getKAttr().getInt();
    const auto sharedDown = llvm::cast<mlir::RankedTensorType>(
        moe.getRoutingParameters()[1].getType());
    constexpr auto width = ftlpu::software::runtime::kMoeTileWidth;
    const auto intermediate = moe.getDown().getType().getDimSize(2);
    const auto h = hidden.getDimSize(1);
    if (!hidden.getElementType().isBF16() || h <= 0 || h % width || h > UINT32_MAX ||
        hidden.getDimSize(0) > width || sharedDown.getDimSize(1) != intermediate ||
        experts <= 0 || experts > std::int64_t(ftlpu::RoutingConfig::max_experts) ||
        k <= 0 || k >= std::int64_t(ftlpu::RoutingConfig::max_k))
        throw std::runtime_error("MoE requires BF16 H in full 32-column panels, T<=32, equal routed/shared F, E within RCU capacity and one free Top-K slot for the shared expert");
    if (intermediate <= 0 || intermediate % width || intermediate > UINT32_MAX)
        throw std::runtime_error("NMX2 expert F requires full 32-column panels");
    ftlpu::compiler::native::MoeTileConfig config{
        static_cast<unsigned>(hidden.getDimSize(0)), static_cast<unsigned>(experts),
        static_cast<unsigned>(k), true, true, true};
    config.expert_width = static_cast<unsigned>(intermediate);
    config.hidden_width = static_cast<unsigned>(h);
    return config;
}

native::MoeTilePlan readMoeMatmuls(mlir::DictionaryAttr attr, const native::MoeTileConfig &config);
} // namespace ftlpu::compiler::plan
