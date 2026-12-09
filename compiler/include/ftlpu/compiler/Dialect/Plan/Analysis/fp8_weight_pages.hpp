#pragma once

#include "ftlpu/compiler/Dialect/Kernel/IR/kernel_dialect.hpp"
#include "ftlpu/compiler/Target/graph_weight_paging.hpp"
#include "ftlpu/compiler/Target/weight_page_plan.hpp"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace ftlpu::compiler::plan {

// These operators use only parameter identity and logical dimensions to plan.
// Other operators may still require a bound checkpoint to analyze their graph.
inline bool canPlanUnboundProjection(mlir::func::FuncOp f) {
    if (!f.getBody().hasOneBlock()) return false;
    bool hasProjection=false;
    for (auto &op:f.front()) {
        mlir::Value weight, scales;
        if (auto proj=llvm::dyn_cast<kernel::BlockFp8ProjectionOp>(op)) {
            auto groups=op.getAttrOfType<mlir::IntegerAttr>("groups");
            if (groups && groups.getInt()!=1) return false;
            weight=proj.getWeights(); scales=proj.getWeightScales();
        } else if (auto product=llvm::dyn_cast<kernel::BlockFp8MatmulOp>(op)) {
            auto q=product.getLhs().getDefiningOp<kernel::BlockFp8QuantizeOp>();
            if (!q || q.getScales()!=product.getLhsScales()) return false;
            weight=product.getWeights(); scales=product.getWeightScales();
        } else if (auto q=llvm::dyn_cast<kernel::BlockFp8QuantizeOp>(op)) {
            if (!llvm::all_of(q.getValues().getUses(),[&](mlir::OpOperand &u) {
                auto p=llvm::dyn_cast<kernel::BlockFp8MatmulOp>(u.getOwner());
                return p && u.getOperandNumber()==0 && p.getLhsScales()==q.getScales();
            }) || llvm::range_size(q.getValues().getUses())!=llvm::range_size(q.getScales().getUses()))
                return false;
        } else if (!llvm::isa<kernel::RmsNormOp,kernel::BlockFp8QdqOp,mlir::func::ReturnOp>(op))
            return false;
        if (weight) {
            if (!llvm::isa<mlir::BlockArgument>(weight) || !llvm::isa<mlir::BlockArgument>(scales)) return false;
            hasProjection=true;
        }
    }
    return hasProjection;
}

// One item supplies an N tile per hemisphere, across the full K reduction.
// Both weight bytes [N,K] and scale bytes [N/32,K/32] are row-major in DDR.
inline int64_t fp8PageItemCapacity(const target::LPUTargetModel &model,
                                   int64_t k, int64_t slotRows) {
    const auto tile=model.throughput().mxm_rows;
    const int64_t stripes=model.attention_output_weight_slices().size();
    if (tile!=32 || stripes<=0 || tile%stripes || k<=0 || k%tile) return 0;
    return target::weight_pages::itemsPerGroup({slotRows,model.memory().banks_per_slice,1},
                                               {(k/tile)*(tile/stripes)});
}

inline mlir::RankedTensorType fp8PageWeights(mlir::Operation *op) {
    if (auto product=llvm::dyn_cast<kernel::BlockFp8MatmulOp>(op)) return product.getWeights().getType();
    if (auto projection=llvm::dyn_cast<kernel::BlockFp8ProjectionOp>(op)) return projection.getWeights().getType();
    return {};
}

inline mlir::DictionaryAttr planFp8WeightPages(mlir::Operation *op,
        const target::LPUTargetModel &model, int64_t slotRows) {
    auto w=fp8PageWeights(op);
    if (!w) return {};
    const auto groups=op->getAttrOfType<mlir::IntegerAttr>("groups");
    const int64_t groupCount=groups?groups.getInt():1;
    const int64_t n=w.getDimSize(0)/groupCount, k=w.getDimSize(1);
    const int64_t item=model.memory().hemispheres*model.throughput().mxm_rows;
    const int64_t capacity=fp8PageItemCapacity(model,k,slotRows);
    if (!capacity || item<=0) throw std::runtime_error("FP8 weight slot cannot hold a complete K reduction");
    const int64_t columns=std::min(capacity,(n-1)/item+1)*item;
    mlir::Builder b(op->getContext());
    return b.getDictionaryAttr({
        b.getNamedAttr("groups",b.getI64IntegerAttr(groupCount)),
        b.getNamedAttr("group_columns",b.getI64IntegerAttr(n)),
        b.getNamedAttr("k",b.getI64IntegerAttr(k)),
        b.getNamedAttr("columns_per_page",b.getI64IntegerAttr(columns)),
        b.getNamedAttr("pages_per_group",b.getI64IntegerAttr((n-1)/columns+1)),
        b.getNamedAttr("weight_row_bytes",b.getI64IntegerAttr(k)),
        b.getNamedAttr("scale_row_bytes",b.getI64IntegerAttr(k/32))});
}

inline bool validFp8PageShape(mlir::DictionaryAttr page) {
    if (!page) return false;
    for (const char *key:{"groups","group_columns","k","columns_per_page",
                          "pages_per_group","weight_row_bytes","scale_row_bytes"}) {
        auto value=page.getAs<mlir::IntegerAttr>(key);
        if (!value || !value.getType().isInteger(64) || value.getInt()<=0) return false;
    }
    const auto get=[&](const char *key){return page.getAs<mlir::IntegerAttr>(key).getInt();};
    return get("k")%32==0 && get("group_columns")%32==0 && get("columns_per_page")%32==0 &&
        get("weight_row_bytes")==get("k") && get("scale_row_bytes")==get("k")/32 &&
        get("pages_per_group")==1+(get("group_columns")-1)/get("columns_per_page");
}
} // namespace ftlpu::compiler::plan
