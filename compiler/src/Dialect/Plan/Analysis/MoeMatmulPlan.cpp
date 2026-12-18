#include "ftlpu/compiler/Dialect/Plan/Analysis/moe_config.hpp"
#include "ftlpu/compiler/Dialect/Kernel/IR/kernel_dialect.hpp"
#include "mlir/IR/Builders.h"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"

namespace ftlpu::compiler::plan {
using namespace mlir;
namespace {
unsigned dimension(DictionaryAttr dict, StringRef key) {
    const auto value = dict.getAs<IntegerAttr>(key);
    if (!value || !value.getType().isInteger(64) || value.getInt() <= 0 ||
        value.getInt() > UINT32_MAX)
        throw std::invalid_argument("missing or invalid MoE Plan dimension " + key.str());
    return static_cast<unsigned>(value.getInt());
}
void applyExpertRows(kernel::MoeOp op, native::MoeTileConfig &config) {
    if (auto rows=op->getAttrOfType<IntegerAttr>("ftlpu.triton_expert_rows")) {
        if (rows.getInt() != 2 && rows.getInt() != 4)
            throw std::invalid_argument("unsupported NMX2 expert reuse shape");
        config.gate_weight_reuse = rows.getInt() == 4;
    }
}
} // namespace

DictionaryAttr planMoeMatmuls(func::FuncOp f) {
    auto ops = f.getOps<kernel::MoeOp>();
    if (ops.empty()) return {};
    if (!llvm::hasSingleElement(ops))
        throw std::invalid_argument("expected one isolated MoE task");
    auto config = moeConfig(*ops.begin());
    applyExpertRows(*ops.begin(),config);
    auto model = target::LPUTargetModel::from_operation(f);
    if (failed(model)) throw std::invalid_argument("invalid MoE target");
    config.router_buffer_limit = static_cast<unsigned>(model->throughput().mxm_weight_buffers);
    const auto selected = native::plan_moe_tile(config);
    Builder b(f.getContext());
    return b.getDictionaryAttr({
        b.getNamedAttr("tokens", b.getI64IntegerAttr(config.tokens)),
        b.getNamedAttr("experts", b.getI64IntegerAttr(config.experts)),
        b.getNamedAttr("top_k", b.getI64IntegerAttr(config.k)),
        b.getNamedAttr("hidden", b.getI64IntegerAttr(config.hidden_width)),
        b.getNamedAttr("intermediate", b.getI64IntegerAttr(config.expert_width)),
        b.getNamedAttr("task_rows", b.getI64IntegerAttr(selected.task_rows)),
        b.getNamedAttr("group_tokens", b.getI64IntegerAttr(selected.group_tokens)),
        b.getNamedAttr("max_page_columns", b.getI64IntegerAttr(selected.max_page_columns)),
        b.getNamedAttr("router_weight_buffers", b.getI64IntegerAttr(selected.router_weight_buffers)),
        b.getNamedAttr("grouped", b.getBoolAttr(selected.grouped))});
}

native::MoeTilePlan readMoeMatmuls(DictionaryAttr attr, const native::MoeTileConfig &config) {
    if (!attr || attr.size() != 10 || dimension(attr, "tokens") != config.tokens ||
        dimension(attr, "experts") != config.experts || dimension(attr, "top_k") != config.k ||
        dimension(attr, "hidden") != config.hidden_width ||
        dimension(attr, "intermediate") != config.expert_width || !attr.getAs<BoolAttr>("grouped"))
        throw std::invalid_argument("MoE MatMul Plan does not match the Kernel");
    native::MoeTilePlan result{dimension(attr, "task_rows"), dimension(attr, "group_tokens"),
                               dimension(attr, "max_page_columns"), attr.getAs<BoolAttr>("grouped").getValue(),
                               dimension(attr, "router_weight_buffers")};
    native::verify_moe_tile(config, result);
    return result;
}

void checkMoeKernel(Operation *op, DictionaryAttr selected) {
    auto config = moeConfig(llvm::cast<kernel::MoeOp>(op));
    applyExpertRows(llvm::cast<kernel::MoeOp>(op),config);
    if (config.gate_weight_reuse != (dimension(selected, "task_rows") == 4))
        throw std::invalid_argument("MoE Plan requires replanning for expert reuse");
    auto model = target::LPUTargetModel::from_operation(op);
    if (failed(model)) throw std::invalid_argument("invalid MoE target");
    config.router_buffer_limit = static_cast<unsigned>(model->throughput().mxm_weight_buffers);
    (void)readMoeMatmuls(selected, config);
}

LogicalResult verifyMoeMatmuls(ModuleOp module) {
    const auto roles = module->getAttrOfType<ArrayAttr>("ftlpu.plan.fixed_port_roles");
    const bool routed = roles && llvm::is_contained(roles, StringAttr::get(module.getContext(), "router_hidden"));
    auto attr = module->getAttrOfType<DictionaryAttr>(moe_plan_key);
    if (!routed && !module->hasAttr(moe_plan_key)) return success();
    if (!routed || !attr) return module.emitError("missing or misplaced MoE MatMul Plan");
    try {
        native::MoeTileConfig config{dimension(attr, "tokens"), dimension(attr, "experts"),
                                     dimension(attr, "top_k"), true, true, true};
        config.hidden_width = dimension(attr, "hidden");
        config.expert_width = dimension(attr, "intermediate");
        (void)readMoeMatmuls(attr, config);
    } catch (const std::exception &e) {
        return module.emitError(e.what());
    }
    return success();
}
} // namespace ftlpu::compiler::plan
