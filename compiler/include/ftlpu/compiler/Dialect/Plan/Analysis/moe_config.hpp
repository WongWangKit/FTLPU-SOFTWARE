#pragma once
#include "ftlpu/compiler/Dialect/Plan/Analysis/moe_matmul.hpp"
#include "ftlpu/compiler/Native/moe_tile_program.hpp"
#include <stdexcept>

namespace ftlpu::compiler::plan {
// Kernel and Tensor carry the same routing semantics. Neither importer
// nor the executable writer is responsible for selecting page geometry.
inline native::MoeTileConfig moeConfig(mlir::Operation *op, mlir::DictionaryAttr attrs) {
    if(op->getNumOperands()<6)throw std::runtime_error("missing expert ports");
    auto type=[&](unsigned index){return llvm::cast<mlir::RankedTensorType>(op->getOperand(index).getType());};
    for(auto key:{"score_function","group_reduce","shared_expert"})
        if(!attrs.getAs<mlir::StringAttr>(key))throw std::runtime_error("missing expert policy");
    if(!attrs.getAs<mlir::BoolAttr>("choice_bias") || !attrs.getAs<mlir::BoolAttr>("normalize") ||
       !attrs.getAs<mlir::FloatAttr>("routed_scale") || !attrs.getAs<mlir::IntegerAttr>("k"))
        throw std::runtime_error("incomplete expert policy");
    if (attrs.getAs<mlir::StringAttr>("score_function").getValue()!="softmax" ||
        attrs.getAs<mlir::StringAttr>("group_reduce").getValue()!="none" ||
        attrs.getAs<mlir::BoolAttr>("choice_bias").getValue() ||
        !attrs.getAs<mlir::BoolAttr>("normalize").getValue() ||
        attrs.getAs<mlir::FloatAttr>("routed_scale").getValueAsDouble()!=1.0 ||
        attrs.getAs<mlir::StringAttr>("shared_expert").getValue()!="sigmoid")
        throw std::runtime_error("MoE backend currently supports normalized softmax with a sigmoid-gated shared expert");
    const auto hidden=type(0);
    const auto experts=type(1).getDimSize(0);
    const auto k=attrs.getAs<mlir::IntegerAttr>("k").getInt();
    const auto sharedDown=type(5);
    constexpr auto width = ftlpu::software::runtime::kMoeTileWidth;
    const auto intermediate = type(3).getDimSize(2);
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

template<class Op>
native::MoeTileConfig moeConfig(Op moe) {
    return moeConfig(moe.getOperation(),moe->getAttrDictionary());
}

native::MoeTilePlan readMoeMatmuls(mlir::DictionaryAttr attr, const native::MoeTileConfig &config);
} // namespace ftlpu::compiler::plan
