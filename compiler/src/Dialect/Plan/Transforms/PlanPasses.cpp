#include "ftlpu/compiler/Dialect/Plan/IR/plan_dialect.hpp"
#include "ftlpu/compiler/Transforms/logical_kernel_graph.hpp"
#include "ftlpu/compiler/Transforms/connected_pipeline.hpp"
#include "ftlpu/compiler/Transforms/passes.hpp"
#include "mlir/IR/OperationSupport.h"
#include <map>
#include <mutex>
#include <cstdlib>
#include "ftlpu/compiler/Dialect/Plan/Analysis/kernel_regions.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/fp8_weight_pages.hpp"
#include "../../Kernel/Transforms/BlockFp8ActivationLowering.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Transforms/stream_schedule_emitters.hpp"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Parser/Parser.h"
#if FTLPU_HAS_NMX2_PROJECTION
#include "ftlpu/compiler/Dialect/Plan/Analysis/resident_matmul.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/moe_matmul.hpp"
#include "ftlpu/compiler/Target/native_projection.hpp"
#endif
#include "mlir/Pass/Pass.h"
#include "llvm/Support/raw_ostream.h"

namespace ftlpu::compiler {
mlir::LogicalResult prepare_native_kernel(mlir::func::FuncOp function);
namespace {
namespace fs = std::filesystem;
using Function = mlir::func::FuncOp;

mlir::DictionaryAttr residentMatmuls(Function f, const PlanPassOptions& options) {
#if FTLPU_HAS_NMX2_PROJECTION
    if (options.io == PlanPassOptions::Io::Resident)
        return plan::planResidentMatmuls(f, options);
#endif
    return {};
}

mlir::DictionaryAttr savedResidentMatmuls(Function f,mlir::ModuleOp saved, const PlanPassOptions& options) {
#if FTLPU_HAS_NMX2_PROJECTION
    if (auto selected=saved->getAttrOfType<mlir::DictionaryAttr>(plan::resident_plan_key)) {
        if (options.io == PlanPassOptions::Io::Scheduled)
            throw std::runtime_error("incompatible resident Plan for requested execution policy");
        plan::checkResidentKernel(f,selected,options);
        return selected;
    }
    if (residentMatmuls(f,options))
        throw std::runtime_error("missing resident MatMul decision in saved Plan");
#endif
    return {};
}

void requireKernelInput(Function f) {
    if (f->hasAttr("ftlpu.bound_native_tensor") || f->hasAttr("ftlpu.bound_tensor_graph") || f->hasAttr("ftlpu.connected_graph_schedule"))
        throw std::runtime_error("expected Kernel IR before memory planning");
    auto requireSymbolicField=[](mlir::NamedAttribute field, llvm::StringRef owner) {
        auto key=field.getName().getValue();
        if (key=="acc_reduction")
            throw std::runtime_error("MXM accumulator ownership is assigned by Kernel -> Plan");
        if (key=="ftlpu.delta_rule_geometry")
            throw std::runtime_error("generated GDN geometry on Kernel input: "+owner.str());
        if (key=="ftlpu.fp8_scale_parameter" || key=="ftlpu.fp8_scale_first_row" ||
            key=="planned_page_columns" || key=="planned_page_widths")
            throw std::runtime_error("generated FP8 page metadata on Kernel input: "+owner.str()+" "+key.str());
        if (key=="physical_ports" || key=="memory_plan" || key.ends_with("_allocations") ||
            key.ends_with("_placement") || plan::containsPhysicalPlacement(field))
            throw std::runtime_error("physical port already assigned on Kernel input: "+
                                     owner.str()+" "+key.str());
    };
    for (unsigned i=0; i<f.getNumArguments(); ++i)
        if (auto attrs=f.getArgAttrDict(i))
            for (auto field:attrs) requireSymbolicField(field,"function argument");
    for (unsigned i=0; i<f.getNumResults(); ++i)
        if (auto attrs=f.getResultAttrDict(i))
            for (auto field:attrs) requireSymbolicField(field,"function result");
    f.walk([&](mlir::Operation *op) {
        auto name=op->getName().getStringRef();
        if (name.starts_with("ftlpu.kernel."))
            for (auto field:op->getAttrs()) requireSymbolicField(field,name);
        if (name.starts_with("ftlpu.plan.") || name.starts_with("ftlpu.tensor.") ||
            name.starts_with("ftlpu.stream.") || name.starts_with("ftlpu.schedule.") ||
            name.starts_with("ftlpu.command."))
            throw std::runtime_error("expected Kernel IR before memory planning, found "+name.str());
    });
}

bool usesLocalPlan(Function f, PlanPassOptions::Io io=PlanPassOptions::Io::FromPlan) {
    for (auto m:f.getOps<mlir::ModuleOp>())
        if (auto kind=m->getAttrOfType<mlir::StringAttr>("ftlpu.plan.entry"))
            return kind.getValue()=="native";
    if (!f.getOps<kernel::IndexerScoreOp>().empty() || !f.getOps<kernel::Top512IndicesOp>().empty()) return true;
    if (!f->hasAttr("ftlpu.logical_inputs")) return !plan::canPlanUnboundProjection(f);
#if FTLPU_HAS_NMX2_PROJECTION
    if (io==PlanPassOptions::Io::Resident &&
        (plan::hasResidentWeightInputs(f) || target::has_resident_attention(f))) return true;
#endif
    return f.getBody().hasOneBlock() && f.front().getOperations().size()==2 &&
        llvm::isa<kernel::MoeOp,kernel::PackedFp4ProjectionOp>(f.front().front());
}

fs::path artifactDirectory(Function f) {
    auto attr = f->getAttrOfType<mlir::StringAttr>("ftlpu.artifact_directory");
    if (!attr) throw std::runtime_error("connected Kernel graph needs an artifact directory");
    return fs::absolute(attr.getValue().str());
}

// The explicit code and scale pair may feed several matrix products. Preserve
// that fanout as one BF16 QDQ before the ordinary paged projection lowering.
void foldQuantizedProducts(Function f) {
    mlir::IRRewriter rewriter(f.getContext());
    for (auto quant:llvm::make_early_inc_range(f.getOps<kernel::BlockFp8QuantizeOp>())) {
        if (quant->use_empty()) { rewriter.eraseOp(quant); continue; }
        llvm::SmallVector<kernel::BlockFp8MatmulOp> products;
        for (auto &use:quant.getValues().getUses()) {
            auto product=llvm::dyn_cast<kernel::BlockFp8MatmulOp>(use.getOwner());
            if (!product || use.getOperandNumber()!=0 || product.getLhsScales()!=quant.getScales()) {
                products.clear();
                break;
            }
            products.push_back(product);
        }
        if (products.empty() || llvm::range_size(quant.getScales().getUses())!=products.size()) continue;
        rewriter.setInsertionPoint(quant);
        mlir::OperationState qdq(quant.getLoc(),kernel::BlockFp8QdqOp::getOperationName());
        qdq.addOperands(quant.getInput());
        qdq.addTypes(quant.getInput().getType());
        auto activation=rewriter.create(qdq)->getResult(0);
        for (auto product:products) {
            rewriter.setInsertionPoint(product);
            mlir::OperationState projection(product.getLoc(),kernel::BlockFp8ProjectionOp::getOperationName());
            projection.addOperands({activation,product.getWeights(),product.getWeightScales()});
            projection.addTypes(product.getResult().getType());
            projection.addAttributes(product->getAttrs());
            projection.attributes.set("quantize_activation",rewriter.getBoolAttr(false));
            rewriter.replaceOp(product,rewriter.create(projection)->getResults());
        }
        rewriter.eraseOp(quant);
    }
}

void normalizePlanningKernel(Function f) {
    if (!usesLocalPlan(f)) foldQuantizedProducts(f);
    mlir::IRRewriter rewriter(f.getContext());
    for (auto scale : llvm::make_early_inc_range(f.getOps<kernel::BlockFp8ScaleOp>()))
        kernel::expandBlockFp8Arithmetic(scale.getOperation(), scale.getInput(), false, rewriter);
}

// Both invocations expand the same semantic Kernel graph before resolving SSA IDs.
// Planning uses a clone so the graph passed on to allocation remains untouched.
struct KernelToPlan final : mlir::PassWrapper<KernelToPlan,mlir::OperationPass<Function>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(KernelToPlan)
    KernelToPlan() = default;
    KernelToPlan(std::string file, PlanPassOptions opts) : output(std::move(file)), options(opts) {}
    llvm::StringRef getArgument() const final { return "ftlpu-kernel-to-plan"; }
    llvm::StringRef getDescription() const final { return "Select symbolic handoffs before MEM allocation"; }
    void runOnOperation() final {
        auto f=getOperation();
        try {
            requireKernelInput(f);
            if (usesLocalPlan(f,options.io)) {
                if (f.isDeclaration()) return;
                mlir::OwningOpRef<Function> source=mlir::cast<Function>(f->clone());
                mlir::OwningOpRef<mlir::ModuleOp> scope=mlir::ModuleOp::create(f.getLoc());
                (*scope)->setAttrs(f->getParentOfType<mlir::ModuleOp>()->getAttrs());
                auto normalized=source.release();
                scope->push_back(normalized);
                normalizePlanningKernel(normalized);
                if (mlir::failed(prepare_native_kernel(normalized))) { signalPassFailure(); return; }
                auto plan=plan::planNativeFunction(normalized,residentMatmuls(normalized,options));
#if FTLPU_HAS_NMX2_PROJECTION
                if (auto attention=target::plan_attention(normalized,options))
                    (*plan)->setAttr(target::attention_plan_key,attention);
                if (auto moe = plan::planMoeMatmuls(normalized))
                    (*plan)->setAttr(plan::moe_plan_key, moe);
#endif
                if (mlir::failed(plan::verifySymbolicPlan(*plan)) ||
                    mlir::failed(plan::verifyResolvedHandoffs(*plan))) { signalPassFailure(); return; }
                if (output.empty()) {
                    auto *terminator=f.front().getTerminator();
                    f.front().getOperations().insert(terminator->getIterator(),plan.release().getOperation());
                } else {
                    auto path=fs::absolute(output); fs::create_directories(path.parent_path());
                    std::error_code ec; llvm::raw_fd_ostream file(path.string(),ec);
                    if (ec) throw std::runtime_error(ec.message());
                    plan->print(file); file.close();
                    if (file.has_error()) throw std::runtime_error("could not write native Kernel Plan");
                }
                return;
            }
            auto parent=f->getParentOfType<mlir::ModuleOp>();
            if (!llvm::hasSingleElement(parent.getOps<Function>()))
                throw std::runtime_error("expected one connected Kernel function");
            fs::path path;
            if (!output.empty()) path=fs::absolute(output);
            else if (f->hasAttr("ftlpu.artifact_directory")) path=artifactDirectory(f)/"plan.mlir";
            mlir::OwningOpRef<mlir::ModuleOp> clone=parent.clone();
            normalizePlanningKernel(*clone->getOps<Function>().begin());
            auto plan=plan_connected_kernel(*clone,path);
            if (output.empty()) {
                auto *end=f.front().getTerminator();
                f.front().getOperations().insert(end->getIterator(),plan.release().getOperation());
            }
        } catch (const std::exception &e) { f.emitError(e.what()); signalPassFailure(); }
    }
    std::string output;
    PlanPassOptions options;
};

// Shared only by the two explicitly paired passes, never by unrelated
// compilations. MLIR may clone a nested pass for each worker.
class TensorHandoff {
    struct Entry {
        mlir::DictionaryAttr parentAttrs;
        mlir::OwningOpRef<Function> tensor;
        std::unique_ptr<PreparedSchedule> proof;
    };
    std::mutex lock;
    std::map<mlir::Operation *, Entry> pending;
public:
    void publish(Function f,std::unique_ptr<PreparedSchedule> proof) {
        if (!proof) throw std::runtime_error("missing physical Tensor placement proof");
        auto attrs=f->getParentOfType<mlir::ModuleOp>()->getAttrDictionary();
        Entry entry{attrs,f.clone(),std::move(proof)};
        std::lock_guard guard(lock);
        if (!pending.emplace(f.getOperation(),std::move(entry)).second)
            throw std::runtime_error("duplicate physical Tensor handoff");
    }

    std::unique_ptr<PreparedSchedule> consume(Function f) {
        auto entry=[&] {
            std::lock_guard guard(lock);
            return pending.extract(f.getOperation());
        }();
        if (!entry) throw std::runtime_error("no placement proof for this Tensor");
        auto &saved=entry.mapped();
        if (f->getParentOfType<mlir::ModuleOp>()->getAttrDictionary()!=saved.parentAttrs ||
            !mlir::OperationEquivalence::isEquivalentTo(f.getOperation(),saved.tensor->getOperation(),
                mlir::OperationEquivalence::Flags::IgnoreLocations))
            throw std::runtime_error("physical Tensor or source changed after placement");
        if (std::getenv("FTLPU_GRAPH_PROGRESS"))
            llvm::errs()<<"graph: scheduling verified Tensor without replanning\n";
        return std::move(saved.proof);
    }
};

struct PlanToTensor final : mlir::PassWrapper<PlanToTensor,mlir::OperationPass<Function>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PlanToTensor)
    std::shared_ptr<TensorHandoff> handoff;
    PlanToTensor() = default;
    PlanToTensor(std::string file,int64_t bank,PlanPassOptions opts)
        : input(std::move(file)),weightBank(bank),options(opts) {}
    llvm::StringRef getArgument() const final { return "ftlpu-plan-to-tensor"; }
    llvm::StringRef getDescription() const final { return "Bind symbolic handoffs to Tensor storage and lower the physical graph"; }
    void runOnOperation() final {
        auto f=getOperation();
        if (f.isDeclaration()) return;
        try {
            auto *ctx=f.getContext();
            ctx->getOrLoadDialect<plan::PlanDialect>();
            const bool local=usesLocalPlan(f,options.io);
            mlir::OwningOpRef<mlir::ModuleOp> saved;
            if (!input.empty()) {
                saved=mlir::parseSourceFile<mlir::ModuleOp>(input,ctx);
                if (!saved) throw std::runtime_error("could not parse input Plan: "+input);
            }
            for (auto attached:llvm::make_early_inc_range(f.getOps<mlir::ModuleOp>())) {
                if (!attached->hasAttr("ftlpu.plan.entry")) continue;
                if (saved) throw std::runtime_error("multiple Plans for one Kernel function");
                attached->remove();
                saved=attached;
            }
            requireKernelInput(f);
            if (!saved || mlir::failed(plan::verifySymbolicPlan(*saved)) ||
                mlir::failed(plan::verifyResolvedHandoffs(*saved)))
                throw std::runtime_error("Tensor allocation requires the verified Plan from Kernel planning");
            if (local) {
                normalizePlanningKernel(f);
                auto model=target::LPUTargetModel::from_operation(f);
                if (mlir::failed(model) || mlir::failed(prepare_native_kernel(f))) {
                    signalPassFailure();
                    return;
                }
#if FTLPU_HAS_NMX2_PROJECTION
                if (auto resident=savedResidentMatmuls(f,*saved,options)) {
                    plan::bindNativeFunction(*saved,f,resident);
                    tensor::bindResidentMatmuls(f,resident,weightBank);
                    f->setAttr("ftlpu.bound_native_tensor",mlir::UnitAttr::get(ctx));
                    return;
                }
                auto selected=(*saved)->getAttr(target::attention_plan_key);
                auto policy=options;
                if (selected && policy.io==PlanPassOptions::Io::FromPlan)
                    policy.io=PlanPassOptions::Io::Resident;
                auto attention=target::plan_attention(f,policy);
                if (selected || attention) {
                    if (attention!=selected)
                        throw std::runtime_error("saved NMX2 attention tiles or policy require replanning");
                    plan::bindNativeFunction(*saved,f);
                    f->setAttr("ftlpu.bound_native_tensor",mlir::UnitAttr::get(ctx));
                    f->setAttr("ftlpu.bound_nmx2_attention",attention);
                    f->setAttr("ftlpu.nmx2_weight_bank",
                               mlir::Builder(f.getContext()).getI64IntegerAttr(weightBank < 0 ? 0 : weightBank));
                    return;
                }
#endif
                if (mlir::failed(plan::allocateNativeFunction(f,*saved,weightBank)) ||
                    mlir::failed(schedule::planVectorAluMemory(f,*model))) {
                    signalPassFailure();
                    return;
                }
                f->setAttr("ftlpu.bound_native_tensor",mlir::UnitAttr::get(ctx));
                return;
            }
            if (!f->hasAttr("ftlpu.logical_inputs") && plan::canPlanUnboundProjection(f))
                throw std::runtime_error("Plan -> Tensor needs the Kernel parameter payloads: supply "
                                         "--logical-input-list FILE in argument order");
            fs::path directory=artifactDirectory(f);
            auto parent=f->getParentOfType<mlir::ModuleOp>();
            normalizePlanningKernel(f);
            mlir::OwningOpRef<mlir::ModuleOp> source=parent.clone();
            std::unique_ptr<PreparedSchedule> proof;
            // The detached source survives replacement of f's body. Keep
            // the accepted Plan and source attached until emission finishes.
            auto physical=handoff
                ? prepare_connected_plan(*source,*saved,directory,input.empty(),proof)
                : allocate_connected_plan(parent,*saved,directory,input.empty());
            auto accepted=physical->getOps<mlir::ModuleOp>();
            if (!llvm::hasSingleElement(accepted)) throw std::runtime_error("allocation lost its accepted Plan");
            auto selected=*accepted.begin();
            selected->remove();
            saved=selected;
            auto generated=*physical->getOps<Function>().begin();
            f.getBody().takeBody(generated.getBody());
            f.setType(generated.getFunctionType());
            f->removeAttr("arg_attrs");
            f->removeAttr("res_attrs");
            f->removeAttr("ftlpu.logical_inputs");
            f->setAttr("ftlpu.bound_peer_relays",generated->getAttr("ftlpu.bound_peer_relays"));
            f->setAttr("ftlpu.bound_output_allocations",generated->getAttr("ftlpu.bound_output_allocations"));
            f->setAttr("ftlpu.bound_memory_version",generated->getAttr("ftlpu.bound_memory_version"));
            if(auto readers=generated->getAttr("ftlpu.bound_half_readers"))
                f->setAttr("ftlpu.bound_half_readers",readers);
            else
                f->removeAttr("ftlpu.bound_half_readers");
            f->setAttr("ftlpu.bound_tensor_graph",mlir::UnitAttr::get(ctx));
            auto *end=f.front().getTerminator();
            for (auto [kind,m]:{std::pair<llvm::StringRef,mlir::ModuleOp>{"kernel",source.release()},
                                {"plan",saved.release()}}) {
                m->setAttr("ftlpu.tensor.replay_kind",mlir::StringAttr::get(ctx,kind));
                f.front().getOperations().insert(end->getIterator(),m.getOperation());
            }
            if (handoff) handoff->publish(f,std::move(proof));
        } catch (const std::exception &e) { f.emitError(e.what()); signalPassFailure(); }
    }
    std::string input;
    int64_t weightBank=-1;
    PlanPassOptions options;
};

struct TensorToConnectedSchedule final : mlir::PassWrapper<TensorToConnectedSchedule,mlir::OperationPass<Function>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TensorToConnectedSchedule)
    std::shared_ptr<TensorHandoff> handoff;
    llvm::StringRef getArgument() const final { return "ftlpu-schedule-bound-tensor"; }
    llvm::StringRef getDescription() const final { return "Schedule and verify the placed connected Tensor graph"; }
    void runOnOperation() final {
        auto f=getOperation();
        if (!f->hasAttr("ftlpu.bound_tensor_graph")) return;
        try {
            auto directory=artifactDirectory(f);
            auto *ctx=f.getContext();
            mlir::ModuleOp source,saved;
            for (auto m:f.getOps<mlir::ModuleOp>()) {
                auto kind=m->getAttrOfType<mlir::StringAttr>("ftlpu.tensor.replay_kind");
                if (!kind) continue;
                if (kind.getValue()=="kernel" && !source) source=m;
                else if (kind.getValue()=="plan" && !saved) saved=m;
                else throw std::runtime_error("ambiguous bound Tensor replay input");
            }
            if (!source || !saved || mlir::failed(plan::verifySymbolicPlan(saved)) ||
                mlir::failed(plan::verifyResolvedHandoffs(saved)))
                throw std::runtime_error("bound Tensor requires its verified Plan and Kernel");
            auto parent=f->getParentOfType<mlir::ModuleOp>();
            auto physical=handoff ? handoff->consume(f)->emit(f)
                                  : schedule_bound_tensor(f,source,saved,directory);
            auto generated=*physical->getOps<Function>().begin();
            f.getBody().takeBody(generated.getBody());
            f.setType(generated.getFunctionType());
            f->removeAttr("ftlpu.bound_tensor_graph");
            f->removeAttr("ftlpu.bound_memory_version");
            f->removeAttr("ftlpu.bound_output_allocations");
            f->removeAttr("ftlpu.bound_half_readers");
            f->removeAttr("ftlpu.bound_peer_relays");
            f->setAttr("ftlpu.connected_graph_schedule",mlir::UnitAttr::get(ctx));
            for (auto a:(*physical)->getAttrs()) parent->setAttr(a.getName(),a.getValue());
            std::error_code ec;
            llvm::raw_fd_ostream schedule((directory/"decoder_layer.schedule.mlir").string(),ec);
            if (ec) throw std::runtime_error(ec.message());
            parent.print(schedule);
            schedule.close();
            if (schedule.has_error()) throw std::runtime_error("could not write physical schedule");
        } catch (const std::exception &e) { f.emitError(e.what()); signalPassFailure(); }
    }
};
} // namespace
std::unique_ptr<mlir::Pass> create_kernel_to_plan_pass(std::string output) {
    return create_kernel_to_plan_pass(std::move(output),{});
}
std::unique_ptr<mlir::Pass> create_kernel_to_plan_pass(std::string output,PlanPassOptions options) {
    return std::make_unique<KernelToPlan>(std::move(output),options);
}
std::unique_ptr<mlir::Pass> create_plan_to_tensor_pass(std::string input,int64_t weightBank) {
    return create_plan_to_tensor_pass(std::move(input),weightBank,{});
}
std::unique_ptr<mlir::Pass> create_plan_to_tensor_pass(std::string input,int64_t weightBank,PlanPassOptions options) {
    return std::make_unique<PlanToTensor>(std::move(input),weightBank,options);
}
ConnectedTensorPasses create_connected_tensor_passes(
    std::string inputPlan, int64_t weightBank, PlanPassOptions options) {
    auto allocation=std::make_unique<PlanToTensor>(std::move(inputPlan),weightBank,options);
    auto schedule=std::make_unique<TensorToConnectedSchedule>();
    allocation->handoff=schedule->handoff=std::make_shared<TensorHandoff>();
    return {std::move(allocation),std::move(schedule)};
}
std::unique_ptr<mlir::Pass> create_schedule_bound_tensor_pass() {
    return std::make_unique<TensorToConnectedSchedule>();
}
mlir::LogicalResult plan::verifyPlanSource(mlir::ModuleOp selected,mlir::ModuleOp module) {
    auto functions=module.getOps<Function>();
    if (!llvm::hasSingleElement(functions)) return module.emitError("Plan requires one source Kernel");
    auto f=*functions.begin();
    if (!f.getBody().hasOneBlock()) return f.emitError("expected a single-block source Kernel");
    try {
        requireKernelInput(f);
        normalizePlanningKernel(f);
        if (usesLocalPlan(f,(selected->hasAttr("ftlpu.plan.resident_matmuls") ||
                            selected->hasAttr("ftlpu.plan.nmx2_attention"))
                ? PlanPassOptions::Io::Resident : PlanPassOptions::Io::FromPlan)) {
            if (mlir::failed(prepare_native_kernel(f))) return mlir::failure();
            plan::bindNativeFunction(selected,f,savedResidentMatmuls(f,selected,{}));
            return mlir::success();
        }
        auto model=target::LPUTargetModel::from_operation(f);
        if (mlir::failed(model)) return f.emitError("invalid source target");
        prepare_window_cache_abi(module,f,model->throughput().mxm_rows,{});
        plan::readConnectedRegions(selected,f);
        return verify_kernel_normalization_plan(selected,module);
    } catch (const std::exception &e) { return f.emitError(e.what()); }
}
void register_plan_passes() {
    static mlir::PassRegistration<KernelToPlan> planning;
    static mlir::PassRegistration<PlanToTensor> allocation;
    static mlir::PassRegistration<TensorToConnectedSchedule> scheduling;
}
} // namespace ftlpu::compiler
