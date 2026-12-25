#pragma once
#include "ftlpu/compiler/Native/native_matmul.hpp"

#include "ftlpu/compiler/Dialect/Kernel/IR/kernel_dialect.hpp"
#include "ftlpu/compiler/Target/graph_weight_paging.hpp"
#include "ftlpu/compiler/Target/weight_page_plan.hpp"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "ftlpu/mxm/program.hpp"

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

// A quantized native tile issues Parameter, Load, Dequant, Compute and
// Backend. DeviceTaskImages counts these streams per physical MXM.
inline constexpr int64_t fp8RunsPerItem(int64_t kTiles) {
    return compiler::matmul::run_count(compiler::matmul::Scale::TileBf16) * kTiles;
}

// One item supplies an N tile per hemisphere, across the full K reduction.
// Both weight bytes [N,K] and scale bytes [N/32,K/32] are row-major in DDR.
inline int64_t fp8PageItemCapacity(const target::LPUTargetModel &model,
                                   int64_t k, int64_t slotRows) {
    const auto tile=model.throughput().mxm_rows;
    const int64_t stripes=model.attention_output_weight_slices().size();
    if (tile<=0 || tile%32 || stripes<=0 || tile%stripes || k<=0 || k%32) return 0;
    // The shift loader stays continuous. Each additional 32-column
    // group adds one Parameter and one Dequant run.
    const int64_t blocks=1+(k-1)/tile;
    const auto runs=fp8RunsPerItem(blocks)+2*(tile/32-1)*blocks;
    const int64_t imageItems=(ftlpu::kMxmProgramMaxRuns/runs)
        * model.throughput().mxms_per_hemisphere;
    if (slotRows <= 0 || model.memory().banks_per_slice <= 0) return 0;
    const compiler::matmul::WeightLayout item({1, blocks*tile, tile, tile}, stripes);
    return item.panel_capacity(slotRows, imageItems);
}

inline mlir::RankedTensorType fp8PageWeights(mlir::Operation *op) {
    if (auto product=llvm::dyn_cast<kernel::BlockFp8MatmulOp>(op)) return product.getWeights().getType();
    if (auto projection=llvm::dyn_cast<kernel::BlockFp8ProjectionOp>(op)) return projection.getWeights().getType();
    return {};
}

inline bool validFp8PageShape(mlir::DictionaryAttr page) {
    if (!page) return false;
    for (const char *key:{"groups","group_columns","k","columns_per_page",
                          "pages_per_group","weight_row_bytes","scale_row_bytes"}) {
        auto value=page.getAs<mlir::IntegerAttr>(key);
        if (!value || !value.getType().isInteger(64) || value.getInt()<=0) return false;
    }
    const auto get=[&](const char *key){return page.getAs<mlir::IntegerAttr>(key).getInt();};
    if (get("k")%32 || get("group_columns")%32 || get("columns_per_page")%32 ||
        get("weight_row_bytes")!=get("k") || get("scale_row_bytes")!=get("k")/32) return false;
    if (auto attr=page.get("page_widths")) {
        auto widths=llvm::dyn_cast<mlir::DenseI64ArrayAttr>(attr);
        if (!widths || widths.size()!=get("pages_per_group")) return false;
        auto remaining=get("group_columns");
        for (auto w:widths.asArrayRef()) {
            if (w<=0 || w%32 || w>remaining || w>get("columns_per_page")) return false;
            remaining-=w;
        }
        return remaining==0;
    }
    return get("pages_per_group")==1+(get("group_columns")-1)/get("columns_per_page");
}
} // namespace ftlpu::compiler::plan
