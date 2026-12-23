#include "ftlpu/compiler/Dialect/Plan/Analysis/kernel_regions.hpp"
#include "ftlpu/compiler/Dialect/Stream/Transforms/physical_graph.hpp"
#include "ftlpu/compiler/Dialect/Stream/Analysis/projection_ports.hpp"
#include "TensorToStreamLowering.hpp"
#include "SequenceBuilder.hpp"
#include "DeviceRegions.hpp"

#include "ftlpu/compiler/Transforms/passes.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"

namespace ftlpu::compiler {
namespace {
using namespace stream_lowering;

mlir::LogicalResult lower_linear_projection(
    tensor::ProjectionTaskOp op, LoweringContext& context)
{
    if (op.getKind() != "linear") return mlir::success();
    mlir::IRRewriter& rewriter = context.rewriter;
    const auto plan = op.getMemoryPlan();
    const auto input =
        plan.getAs<mlir::DictionaryAttr>("input");
    const auto weight =
        plan.getAs<mlir::DictionaryAttr>("weight");
    const auto result =
        plan.getAs<mlir::DictionaryAttr>("result");
    if (!input || !weight || !result) {
        op.emitError("linear projection requires input/weight/result memory plans");
        return mlir::failure();
    }
    const auto config=op.getConfig();
    rewriter.setInsertionPoint(op);
    mlir::OperationState state(op.getLoc(),stream::MxmOp::getOperationName());
    state.addOperands({op.getInput(),op.getWeight()});
    state.addTypes(op.getResult().getType());
    for(auto key:{"m","n","k"})state.addAttribute(key,config.get(key));
    state.addAttribute("unit_id",rewriter.getI64IntegerAttr(0));
    state.addAttribute("weight_buffer",rewriter.getI64IntegerAttr(0));
    state.addAttribute("config",config);
    state.addAttribute("memory_plan",plan);
    state.addAttribute("ports",stream::projectionPorts(config,context.target));
    rewriter.replaceOp(op,rewriter.create(state)->getResults());
    return mlir::success();
}

mlir::LogicalResult lowerNative(mlir::func::FuncOp fn, const target::LPUTargetModel &target) {
    mlir::IRRewriter r(fn.getContext());
    stream::StreamAllocator allocator(target);
    int64_t stage=0;
    LoweringContext context{target,allocator,r,stage};
    llvm::SmallVector<kernel::VectorAluOp> vectors;
    for(auto v:fn.getOps<kernel::VectorAluOp>()) vectors.push_back(v);
    for(size_t i=0;i<vectors.size();) {
        auto head=vectors[i];
        auto packed=head->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_packed");
        if(!packed)return head.emitOpError("missing bound vector ports");
        auto columns=head->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.vector_issue_columns");
        if(!columns) {
            auto selected=schedule::vectorIssueColumns(llvm::ArrayRef(vectors).drop_front(i),packed.getValue());
            columns=r.getDenseI64ArrayAttr(selected);
            head->setAttr("ftlpu.vector_issue_columns",columns);
        }
        if(columns.empty() || columns.size()>vectors.size()-i)return head.emitOpError("invalid VXM chain");
        i+=columns.size();
    }
    for(auto &op:llvm::make_early_inc_range(fn.front())) {
        if(llvm::isa<mlir::func::ReturnOp>(op))continue;
        if(auto v=llvm::dyn_cast<kernel::VectorAluOp>(op)) {
            r.setInsertionPoint(v);
            mlir::OperationState state(v.getLoc(),stream::VxmOp::getOperationName());
            state.addOperands(v->getOperands());
            state.addTypes(v->getResultTypes());
            state.addAttributes(v->getAttrs());
            r.replaceOp(v,r.create(state)->getResults());
        } else if(auto projection=llvm::dyn_cast<tensor::ProjectionTaskOp>(op)) {
            if(projection.getKind()!="linear")return op.emitOpError("expected a planned MXM tile");
            if(mlir::failed(lower_linear_projection(projection,context)))return mlir::failure();
        } else if(auto matmul=llvm::dyn_cast<tensor::MatmulOp>(op)) {
            if(mlir::failed(lower_matmul(matmul,context)))return mlir::failure();
        } else if(auto scan=llvm::dyn_cast<tensor::GatedDeltaRuleTaskOp>(op)) {
            SequenceBuilder(r,&op,target).recurrent(scan);
        } else if(auto conv=llvm::dyn_cast<tensor::DepthwiseConv1DTaskOp>(op)) {
            SequenceBuilder(r,&op,target).convolution(conv);
        } else return op.emitOpError("missing physical dataflow, use the public connected Kernel lowering");
    }
    fn->removeAttr("ftlpu.bound_native_tensor");
    return mlir::success();
}
} // namespace

static mlir::ArrayAttr streamHandoffs(mlir::ArrayAttr inputs,mlir::Builder &b) {
    llvm::SmallVector<mlir::Attribute> routes;
    for(auto [port,value]:llvm::enumerate(inputs)) {
        auto input=llvm::cast<mlir::DictionaryAttr>(value);
        auto placed=input.getAs<mlir::BoolAttr>("input_already_resident");
        mlir::NamedAttrList route;
        route.set("target_port",b.getI64IntegerAttr(port));
        route.set("delivery",b.getStringAttr(placed && placed.getValue() ? "resident" :
            input.contains("external_index") ? "ingress" : "transfer"));
        if(auto regions=input.get("regions"))route.set("sources",regions);
        for(auto key:{"source_offset_elements","source_view"})
            if(auto attr=input.get(key))route.set(key,attr);
        if(auto source=input.get("external_index"))route.set("external_index",source);
        routes.push_back(route.getDictionary(b.getContext()));
    }
    return b.getArrayAttr(routes);
}

mlir::LogicalResult routeBoundTiles(mlir::func::FuncOp fn) {
    mlir::IRRewriter r(fn.getContext());
    auto model=target::LPUTargetModel::from_operation(fn);
    if(mlir::failed(model))return mlir::failure();
    for(auto &op:llvm::make_early_inc_range(fn.front())) {
        if(llvm::isa<mlir::func::ReturnOp,mlir::ModuleOp>(op))continue;
        auto tile=llvm::dyn_cast<tensor::BoundTileOp>(op);
        if(!tile && !llvm::isa<tensor::BoundResultViewOp>(op))
            return op.emitOpError("unexpected operation in bound Tensor");
        r.setInsertionPoint(&op);
        mlir::OperationState state(op.getLoc(),tile ? stream::RegionOp::getOperationName() :
            stream::WriteOp::getOperationName());
        state.addOperands(op.getOperands());
        state.addTypes(op.getResultTypes());
        state.addAttributes(op.getAttrs());
        if(tile) {
            state.addAttribute("routes",streamHandoffs(tile.getInputPorts(),r));
            llvm::SmallVector<mlir::Attribute> ports;
            for(auto input:tile.getInputPorts()) {
                mlir::NamedAttrList port(llvm::cast<mlir::DictionaryAttr>(input));
                for(auto key:{"regions","external_index","source_offset_elements","source_view","input_already_resident"})
                    port.erase(key);
                ports.push_back(port.getDictionary(fn.getContext()));
            }
            state.attributes.set("input_ports",r.getArrayAttr(ports));
            for(auto module:tile.getBody().front().getOps<mlir::ModuleOp>())
                for(auto native:module.getOps<mlir::func::FuncOp>())
                    if(!native.isDeclaration() && mlir::failed(lowerNative(native,*model)))return mlir::failure();
            state.addRegion()->takeBody(tile.getBody());
        }
        r.replaceOp(&op,r.create(state)->getResults());
    }
    // Direct BF16 weights use the dedicated hardware pair. The NMX2 image
    // still has one quantized route and one return route for the whole unit.
    bool projections=false;
    fn.walk([&](stream::MxmOp){projections=true;});
    if(projections)fn.walk([&](stream::VxmOp op){
        if(op->hasAttr("mxm_precision"))op->setAttr("ftlpu.shared_mxm_route",r.getUnitAttr());
    });
    fn->removeAttr("ftlpu.bound_tensor_graph");
    fn->setAttr("ftlpu.stream_graph",r.getUnitAttr());
    return mlir::success();
}

mlir::LogicalResult verifyStreamGraph(mlir::func::FuncOp fn) {
    if(!fn.getBody().hasOneBlock())return fn.emitError("expected one Stream block");
    const bool graph=fn->hasAttr("ftlpu.stream_graph");
    mlir::Builder b(fn.getContext());
    auto status=fn.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
        auto fail=[&](llvm::StringRef reason) {
            op->emitOpError(reason);
            return mlir::WalkResult::interrupt();
        };
        auto name=op->getName().getStringRef();
        if(name.starts_with("ftlpu.schedule.") || name.starts_with("ftlpu.command.") || op->hasAttr("cycle"))
            return fail("timed operation at the Stream boundary");
        if(auto m=llvm::dyn_cast<mlir::ModuleOp>(op)) {
            if(!llvm::isa<stream::RegionOp>(op->getParentOp()))return fail("unexpected nested module");
        } else if(auto region=llvm::dyn_cast<stream::RegionOp>(op)) {
            if(fn->hasAttr("ftlpu.stream_device")) {
                if(graph || op->getParentOp()!=fn.getOperation() || !region.getBody().front().empty() ||
                   !region->getAttrOfType<mlir::DictionaryAttr>("config"))
                    return fail("invalid fixed device Stream region");
                return mlir::WalkResult::advance();
            }
            if(!graph || op->getParentOp()!=fn.getOperation() ||
               region.getOutputPorts().size()!=op->getNumResults() ||
               region.getRoutes().size()!=region.getInputPorts().size())
                return fail("inconsistent Stream port or handoff");
            llvm::SmallVector<bool> consumed(op->getNumOperands(),false);
            for(auto [index,item]:llvm::enumerate(region.getRoutes())) {
                auto route=llvm::dyn_cast<mlir::DictionaryAttr>(item);
                if(!route || route.get("target_port")!=b.getI64IntegerAttr(index))
                    return fail("invalid Stream destination port");
                auto delivery=route.getAs<mlir::StringAttr>("delivery");
                auto sources=route.getAs<mlir::ArrayAttr>("sources");
                auto external=route.getAs<mlir::IntegerAttr>("external_index");
                if(!delivery || bool(sources)==bool(external) ||
                   (delivery.getValue()!="resident" && delivery.getValue()!=(external?"ingress":"transfer")))
                    return fail("invalid Stream delivery");
                if(sources)for(auto attr:sources) {
                    auto source=llvm::dyn_cast<mlir::DictionaryAttr>(attr);
                    auto id=source ? source.getAs<mlir::IntegerAttr>("operand") : mlir::IntegerAttr{};
                    if(!id || id.getInt()<0 || id.getInt()>=op->getNumOperands() ||
                       !source.getAs<mlir::DenseI64ArrayAttr>("element_runs"))
                        return fail("invalid Stream source operand");
                    consumed[id.getInt()]=true;
                }
            }
            if(llvm::is_contained(consumed,false))return fail("unused Stream producer edge");
            for(auto src:op->getOperands())
                if(!src.getDefiningOp<stream::RegionOp>())return fail("unbound Stream producer");
        } else if(auto write=llvm::dyn_cast<stream::WriteOp>(op)) {
            if(!graph || op->getParentOp()!=fn.getOperation())return fail("unbound Stream output");
        } else if(auto seq=llvm::dyn_cast<stream::SequenceOp>(op)) {
            if(seq.getInputs().size()!=op->getNumOperands() || seq.getOutputs().size()!=op->getNumResults() ||
               seq.getBody().front().empty() || !op->getAttrOfType<mlir::StringAttr>("label"))
                return fail("incomplete Stream sequence");
        } else if(auto step=llvm::dyn_cast<stream::StepOp>(op)) {
            auto lut=step.getLut();
            if(!llvm::isa<stream::SequenceOp>(op->getParentOp()) || !step.getRows() ||
               step.getPortsAttr()!=stream::vectorPorts(b,lut==3 || lut==7 ? 4 : 2))
                return fail("invalid paired VXM binding");
        } else if(auto v=llvm::dyn_cast<stream::VxmOp>(op)) {
            if(!op->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_packed"))
                return fail("missing VXM packing");
            for(auto key:{"ftlpu.vector_lhs_placement","ftlpu.vector_rhs_placement","ftlpu.vector_result_placement"})
                if(!op->getAttrOfType<mlir::DictionaryAttr>(key))return fail("missing VXM placement");
        } else if(!llvm::isa<mlir::func::FuncOp,mlir::func::ReturnOp,stream::RouteOp,stream::MxmOp>(op))
            return fail("expected physical Stream IR");
        return mlir::WalkResult::advance();
    });
    if(status.wasInterrupted())return mlir::failure();
    if(fn->hasAttr("ftlpu.stream_device"))return verifyDeviceRegions(fn);
    if(graph && !fn->getAttrOfType<mlir::DictionaryAttr>("ftlpu.physical_graph"))return fn.emitError("missing physical graph");
    return mlir::success();
}

namespace {
class LowerTensorToStreamPass final
    : public mlir::PassWrapper<LowerTensorToStreamPass,
          mlir::OperationPass<mlir::func::FuncOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerTensorToStreamPass)

    llvm::StringRef getArgument() const final
    {
        return "ftlpu-tensor-to-stream";
    }
    llvm::StringRef getDescription() const final
    {
        return "Routes MEM tensors through allocated LPU streams and MXM endpoints";
    }

    void runOnOperation() final
    {
        mlir::func::FuncOp function = getOperation();
        try {
            if(!function.getBody().hasOneBlock())throw std::runtime_error("expected one Tensor block");
            if(routeDeviceRegions(function)) {
                if(mlir::failed(verifyStreamGraph(function)))signalPassFailure();
            } else if(function->hasAttr("ftlpu.bound_tensor_graph")) {
                if(mlir::failed(routeBoundTiles(function)) || mlir::failed(verifyStreamGraph(function)))signalPassFailure();
            } else {
                auto model=target::LPUTargetModel::from_operation(function);
                if(mlir::failed(model) || mlir::failed(lowerNative(function,*model)) || mlir::failed(verifyStreamGraph(function)))signalPassFailure();
            }
        } catch(const std::exception &e) {
            function.emitError(e.what());
            signalPassFailure();
        }
    }
};
} // namespace

std::unique_ptr<mlir::Pass> create_lower_tensor_to_stream_pass()
{
    return std::make_unique<LowerTensorToStreamPass>();
}

} // namespace ftlpu::compiler
