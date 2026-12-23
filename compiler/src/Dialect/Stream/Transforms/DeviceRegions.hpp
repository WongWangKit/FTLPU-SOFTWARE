#pragma once
#include "ftlpu/compiler/Dialect/Stream/IR/stream_dialect.hpp"
#include "ftlpu/compiler/Dialect/Tensor/IR/tensor_dialect.hpp"
#include "ftlpu/compiler/Dialect/Tensor/IR/fixed_task_ports.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/resident_matmul.hpp"
#include "ftlpu/compiler/Native/resident_matmul_ports.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"

namespace ftlpu::compiler {
#if FTLPU_HAS_NMX2_PROJECTION
namespace target { mlir::DictionaryAttr attentionStreamBindings(mlir::func::FuncOp f); }
#endif

// Fixed device programs own their internal schedule (including dynamic expert
// dispatch). Publish their port ABI and actual producer edges before emission.
inline bool routeDeviceRegions(mlir::func::FuncOp fn) {
    using namespace mlir;
    IRRewriter r(fn.getContext());
    const bool attention=fn->hasAttr("ftlpu.bound_nmx2_attention");
    const bool resident=fn->hasAttr("ftlpu.bound_resident_matmuls");
    if(!resident && !attention && !llvm::isa<tensor::MoeTileTaskOp,tensor::PackedFp4PageTaskOp,
        tensor::IndexerScoreTaskOp,tensor::Top512TaskOp>(fn.front().front()))return false;
    unsigned index=0;
    auto region=[&](Operation *op,StringRef impl,ValueRange inputs,TypeRange results,
                    ArrayAttr in,ArrayAttr out,ArrayAttr routes,DictionaryAttr config) {
        OperationState s(op->getLoc(),stream::RegionOp::getOperationName());
        s.addOperands(inputs);
        s.addTypes(results);
        s.addAttribute("tile_name",r.getStringAttr("device_"+std::to_string(index++)));
        s.addAttribute("implementation",r.getStringAttr(impl));
        s.addAttribute("input_ports",in);
        s.addAttribute("output_ports",out);
        s.addAttribute("scratch",r.getArrayAttr({}));
        s.addAttribute("routes",routes);
        s.addAttribute("config",config);
        s.addRegion()->emplaceBlock();
        return r.create(s);
    };
    if(attention) {
#if FTLPU_HAS_NMX2_PROJECTION
        auto config=target::attentionStreamBindings(fn);
        auto plans=fn->getAttrOfType<ArrayAttr>("ftlpu.bound_nmx2_attention");
        auto *ret=fn.front().getTerminator();
        auto *last=ret->getPrevNode();
        r.setInsertionPoint(ret);
        NamedAttrList ports, policy(config);
        for (auto key : {"weights","bias","input","pre_gamma","post_gamma","query_gamma","key_gamma"})
            ports.set(key, policy.erase(key));
        auto *result=region(ret,"resident_attention",fn.getArguments(),fn.getResultTypes(),
            r.getArrayAttr({ports.getDictionary(fn.getContext())}),r.getArrayAttr({}),plans,
            policy.getDictionary(fn.getContext()));
        ret->setOperands(result->getResults());
        while(last) {
            auto *prev=last->getPrevNode();
            r.eraseOp(last);
            last=prev;
        }
        fn->removeAttr("ftlpu.bound_nmx2_attention");
#else
        throw std::runtime_error("resident attention unavailable");
#endif
    } else for(auto &op:llvm::make_early_inc_range(fn.front())) {
        if(llvm::isa<func::ReturnOp>(op))continue;
        r.setInsertionPoint(&op);
        auto in=r.getArrayAttr({}),out=in,routes=in;
        auto config=op.getAttrDictionary();
        StringRef impl;
        if(auto mm=llvm::dyn_cast<tensor::MatmulTaskOp>(op)) {
            impl="resident_mxm";
            config=mm.getConfig();
            in=r.getArrayAttr({mm.getLhsAllocations(),mm.getRhsAllocations()});
            out=mm.getResultAllocations();
            NamedAttrList stage(config);
            auto ports=stage.erase("mxm_streams");
            if (!ports) throw std::runtime_error("missing resident MXM routing");
            config=stage.getDictionary(fn.getContext());
            routes=r.getArrayAttr({r.getDictionaryAttr({r.getNamedAttr("mxm_streams",ports)})});
        } else if(auto sw=llvm::dyn_cast<tensor::SwishTaskOp>(op)) {
            impl="resident_silu";
            config=sw.getConfig();
        } else if(auto product=llvm::dyn_cast<tensor::ElementwiseTaskOp>(op)) {
            if(product.getKind()!="multiply")throw std::runtime_error("invalid resident product");
            impl="resident_product";
            config=product.getConfig();
            in=r.getArrayAttr({product.getLhsAllocations(),product.getRhsAllocations()});
            out=product.getResultAllocations();
        } else {
            if(llvm::isa<tensor::MoeTileTaskOp>(op))impl="expert_dispatch";
            else if(llvm::isa<tensor::PackedFp4PageTaskOp>(op))impl="packed_page";
            else if(llvm::isa<tensor::IndexerScoreTaskOp>(op))impl="indexer";
            else if(llvm::isa<tensor::Top512TaskOp>(op))impl="radix";
            else throw std::runtime_error("unrecognized device region");
            auto ports=op.getAttrOfType<DictionaryAttr>("physical_ports");
            if(!ports)throw std::runtime_error("device task missing physical ports");
            routes=r.getArrayAttr({ports});
            NamedAttrList attrs(config);
            attrs.erase("physical_ports");
            config=attrs.getDictionary(fn.getContext());
        }
        auto *flow=region(&op,impl,op.getOperands(),op.getResultTypes(),in,out,routes,config);
        r.replaceOp(&op,flow->getResults());
    }
    fn->removeAttr("ftlpu.bound_native_tensor");
    fn->setAttr("ftlpu.stream_device",r.getUnitAttr());
    return true;
}

inline mlir::LogicalResult verifyDeviceRegions(mlir::func::FuncOp fn) {
    using namespace mlir;
    Builder b(fn.getContext());
    auto targetModel = target::LPUTargetModel::from_operation(fn);
    if (failed(targetModel)) return failure();
    const auto count = unsigned(targetModel->streams().streams_per_direction);
    bool overlap = false;
    auto ret = dyn_cast<func::ReturnOp>(fn.front().getTerminator());
    if (!ret || ret.getNumOperands()==0) return fn.emitError("missing device outputs");
    for (auto &op : fn.front().without_terminator()) {
        auto region = dyn_cast<stream::RegionOp>(op);
        if (!region || region.getNumResults()==0 || region->use_empty())
            return op.emitOpError("unconnected device region");
        if (region.getImplementation()=="resident_product") {
            auto cfg=op.getAttrOfType<DictionaryAttr>("config");
            if (!cfg || !cfg.getAs<BoolAttr>("overlap_swiglu"))
                return op.emitOpError("missing resident product policy");
            overlap=cfg.getAs<BoolAttr>("overlap_swiglu").getValue();
        }
    }
    for (auto value : ret.getOperands())
        if (!value.getDefiningOp<stream::RegionOp>()) return ret.emitOpError("unbound device output");
    for (auto op : fn.getOps<stream::RegionOp>()) {
        auto kind=op.getImplementation();
        auto routes=op.getRoutes();
        auto inputs=op.getInputPorts();
        auto config=op->getAttrOfType<DictionaryAttr>("config");
        auto invalid=[&]() -> LogicalResult { return op.emitOpError("invalid device ports or routing"); };
        if (kind=="resident_attention" || kind=="resident_mxm") {
            bool attention=kind=="resident_attention";
            if (attention) {
                if (inputs.size()!=1 || !llvm::equal(op.getOperands(),fn.getArguments()) ||
                    !llvm::equal(ret.getOperands(),op.getResults()) ||
                    !fn->getAttrOfType<IntegerAttr>("ftlpu.nmx2_weight_bank")) return invalid();
                auto ports=dyn_cast<DictionaryAttr>(inputs[0]);
                if (!ports || !ports.getAs<DenseI64ArrayAttr>("weights") ||
                    !ports.getAs<DenseI32ArrayAttr>("bias") ||
                    ports.getAs<DenseI32ArrayAttr>("bias").size()!=3) return invalid();
                for (auto key : {"input","pre_gamma","post_gamma","query_gamma","key_gamma"}) {
                    auto arg=ports.getAs<IntegerAttr>(key);
                    if (!arg || arg.getInt() < (StringRef(key)=="input" ? 0 : -1) ||
                        arg.getInt()>=int64_t(fn.getNumArguments())) return invalid();
                }
                for (auto i : ports.getAs<DenseI32ArrayAttr>("bias").asArrayRef())
                    if (i < -1 || i>=int64_t(fn.getNumArguments())) return invalid();
                for (auto i : ports.getAs<DenseI64ArrayAttr>("weights").asArrayRef())
                    if (i < 0 || i>=fn.getNumArguments()) return invalid();
                for (auto key : {"heads","kv_heads","dim","capacity","past","query_group","key_group"})
                    if (!config.getAs<IntegerAttr>(key)) return invalid();
                for (auto key : {"theta","factor","score_scale","pre_epsilon","post_epsilon","query_epsilon","key_epsilon"})
                    if (!config.getAs<FloatAttr>(key)) return invalid();
            } else if (routes.size()!=1 || inputs.size()!=2 || op.getNumOperands()!=2 ||
                       !llvm::isa<ArrayAttr>(inputs[0]) || !llvm::isa<ArrayAttr>(inputs[1]) ||
                       op.getOutputPorts().empty() || config.get("mxm_streams")) return invalid();
            unsigned projections=0;
            for (auto item : routes) {
                auto record=dyn_cast<DictionaryAttr>(item);
                if (!record) return invalid();
                try {
                    plan::resident::streams(record).verify(count,
                        attention ? plan::resident::flag(record,"overlap_swiglu") : overlap);
                } catch (const std::exception &e) {
                    return op.emitOpError(e.what());
                }
                if (attention) {
                    auto stages=record.getAs<ArrayAttr>("stages");
                    if (!stages || (stages.size()!=1 && stages.size()!=3)) return invalid();
                    for (auto stage : stages) if (!llvm::isa<DictionaryAttr>(stage)) return invalid();
                    projections+=stages.size();
                }
            }
            if (attention && ((projections!=4 && projections!=7) ||
                projections!=cast<DictionaryAttr>(inputs[0]).getAs<DenseI64ArrayAttr>("weights").size()))
                return invalid();
        } else if (kind=="resident_product" || kind=="resident_silu") {
            if (!routes.empty() || op.getNumOperands()!=(kind=="resident_product"?2:1)) return invalid();
        } else {
            DictionaryAttr expected;
            if (kind=="expert_dispatch") expected=tensor::expertTilePorts(b);
            else if (kind=="packed_page") expected=tensor::packedPagePorts(b);
            else if (kind=="indexer" || kind=="radix") expected=tensor::csa2Ports(b,kind=="indexer");
            if (!expected || routes.size()!=1 || routes[0]!=expected) return invalid();
        }
    }
    return success();
}
} // namespace ftlpu::compiler
