#include "KernelToTensorLowering.hpp"
#include "ftlpu/compiler/Support/float_format.hpp"

namespace ftlpu::compiler::tensor_lowering {

mlir::LogicalResult lower_l2_norm(kernel::L2NormOp op,
    const target::LPUTargetModel& target, FunctionMemoryPlanner& planner,
    mlir::IRRewriter& rewriter)
{
    const auto type = op.getInput().getType();
    const int64_t rows = type.getDimSize(0), width = type.getDimSize(1);
    const int64_t tile = target.throughput().mxm_rows;
    const int64_t lanes = target.throughput().lanes_per_tile;
    const int64_t physicalRows = rows;
    if (!is_lpu_16bit_float(type.getElementType()) || physicalRows % tile
        || width % tile || tile != 32 || lanes != 8)
        return op.emitError("L2Norm feedback requires tile-aligned 16-bit tensors and 32x8 geometry");
    auto resources=op->getAttrOfType<mlir::DictionaryAttr>("ftlpu.l2_port_geometry");
    if (!resources) return op.emitError("L2Norm needs the input, output and feedback geometry from Plan");
    auto rowsFor=[&](llvm::StringRef role) {
        return resources.getAs<mlir::DictionaryAttr>(role).getAs<mlir::IntegerAttr>("words").getInt();
    };
    auto ingress=resources.getAs<mlir::DictionaryAttr>("input_allocations");
    if(ingress.getAs<mlir::StringAttr>("kind").getValue()=="fp16_pair_planar") {
        // One logical reduction tile uses ordinary pair-planar x, replay,
        // and output. The graph tiles larger row domains before this pass.
        const auto storage=target.activation_storage_slices();
        if(storage.size()<2)return op.emitError("planar L2Norm needs a legal MEM slice pair");
        auto input=fixed_allocation(PlacementKind::Activation,{storage[0],storage[1]},
            0,rowsFor("input_allocations"),rows*width*2,"fp16_pair_planar","both",0);
        const auto producer=get_value_task_allocations(op.getInput());
        if(mlir::succeeded(producer) && !producer->empty()) {
            const auto p=llvm::cast<mlir::DictionaryAttr>((*producer)[0]).getAs<mlir::DictionaryAttr>("placement");
            const auto ids=p.getAs<mlir::ArrayAttr>("slices");
            if(p.getAs<mlir::StringAttr>("kind").getValue()!="fp16_pair_planar"
                || ids.size()!=2 || p.getAs<mlir::StringAttr>("hemisphere").getValue()!="both")
                return op.emitError("wide planar L2Norm requires a mirrored ordinary two-plane producer");
            llvm::SmallVector<int64_t> sourceSlices;
            for(auto id:ids)sourceSlices.push_back(llvm::cast<mlir::IntegerAttr>(id).getInt());
            input=fixed_allocation(PlacementKind::Activation,sourceSlices,
                p.getAs<mlir::IntegerAttr>("base_row").getInt(),
                p.getAs<mlir::IntegerAttr>("instruction_count").getInt(),rows*width*2,
                "fp16_pair_planar","both",p.getAs<mlir::IntegerAttr>("bank").getInt());
        }
        const auto placement=[&](const Allocation& a) {
            return make_profile_placement(rewriter,a,a.layout,a.hemisphere);
        };
        auto replay=planar_buffer(op,target,"l2norm.replay",PlacementKind::VxmResult,
            rowsFor("replay"),rowsFor("replay")*tile*2,0,{placement(input)},rewriter);
        if(mlir::failed(replay))return mlir::failure();
        auto result=planar_buffer(op,target,"l2norm.result",PlacementKind::FinalResult,
            rowsFor("result_allocations"),rows*width*2,1,{placement(input),placement(*replay)},rewriter);
        if(mlir::failed(result))return mlir::failure();
        if(mlir::failed(planner.bind(op.getInput(),input))
            || mlir::failed(planner.bind(op.getResult(),*result)))
            return op.emitError("planar L2Norm conflicts with the global memory plan");
        const auto allocations=[&](const Allocation& a) {
            return make_task_allocations(rewriter,{make_task_allocation(rewriter,a,placement(a))});
        };
        rewriter.setInsertionPoint(op);
        mlir::OperationState state(op.getLoc(),tensor::L2NormTaskOp::getOperationName());
        state.addOperands(op.getInput());state.addTypes(op.getResult().getType());
        state.addAttributes({
            rewriter.getNamedAttr("axis",op.getAxisAttr()),
            rewriter.getNamedAttr("epsilon",op.getEpsilonAttr()),
            rewriter.getNamedAttr("scale",op.getScaleAttr()),
            rewriter.getNamedAttr("input_allocations",allocations(input)),
            rewriter.getNamedAttr("scratch_allocations",allocations(*replay)),
            rewriter.getNamedAttr("result_allocations",allocations(*result)),
            rewriter.getNamedAttr("config",rewriter.getDictionaryAttr({
                rewriter.getNamedAttr("planar_streaming",rewriter.getBoolAttr(true))}))});
        auto lowered=llvm::cast<tensor::L2NormTaskOp>(rewriter.create(state));
        planner.replace_value(op.getResult(),lowered.getResult());
        rewriter.replaceOp(op,lowered.getResult());return mlir::success();
    }
    const auto slices = target.mxm_distributed_activation_slices();
    if (slices.size() != 16 || target.memory().banks_per_slice < 2)
        return op.emitError("L2Norm feedback requires 16 activation slices and two banks");
    const int64_t dataRows = rowsFor("input_allocations");
    // The square-sum scalar lives after the transposed feedback input.
    const int64_t feedbackRows = rowsFor("replay");
    if (3 * dataRows > target.memory().words_per_bank
        || feedbackRows > target.memory().words_per_bank)
        return op.emitError("L2Norm distributed input and reduction scalars exceed a bank");
    const auto input = fixed_allocation(PlacementKind::Activation, slices,
        0, dataRows, rows * width * 2,
        "fp16_mxm_distributed_16", "both", 0);
    const auto headPolicy = op->getParentOfType<mlir::func::FuncOp>()->getAttrOfType<mlir::BoolAttr>("ftlpu.l2_head_partition");
    const bool partitionHeads = headPolicy && headPolicy.getValue();
    const auto feedbackInput = fixed_allocation(PlacementKind::VxmResult, slices,
        0, feedbackRows, (rows * width + rows) * 2,
        "fp16_vxm_distributed_16", "both", partitionHeads ? 0 : 1);
    const auto feedbackOutput = fixed_allocation(PlacementKind::VxmResult1, slices,
        dataRows, dataRows, rows * width * 2,
        "fp16_vxm_distributed_16", "both", partitionHeads ? 1 : 0);
    const auto result = fixed_allocation(PlacementKind::FinalResult, slices,
        2 * dataRows, dataRows, rows * width * 2,
        "fp16_mxm_distributed_16", "both", 1);
    if (mlir::failed(planner.bind(op.getInput(), input))
        || mlir::failed(planner.bind(op.getResult(), result)))
        return op.emitError("L2Norm physical layout conflicts with the memory plan");
    const auto allocations = [&](const Allocation& a) {
        return make_task_allocations(rewriter,
            {make_task_allocation(rewriter, a, make_placement_attr(rewriter, a))});
    };
    rewriter.setInsertionPoint(op);
    mlir::OperationState state(op.getLoc(), tensor::L2NormTaskOp::getOperationName());
    state.addOperands(op.getInput());
    state.addTypes(op.getResult().getType());
    state.addAttributes({
        rewriter.getNamedAttr("axis", op.getAxisAttr()),
        rewriter.getNamedAttr("epsilon", op.getEpsilonAttr()),
        rewriter.getNamedAttr("scale", op.getScaleAttr()),
        rewriter.getNamedAttr("input_allocations", allocations(input)),
        rewriter.getNamedAttr("scratch_allocations", make_task_allocations(rewriter, {
            make_task_allocation(rewriter, feedbackInput, make_placement_attr(rewriter, feedbackInput)),
            make_task_allocation(rewriter, feedbackOutput, make_placement_attr(rewriter, feedbackOutput))})),
        rewriter.getNamedAttr("result_allocations", allocations(result)),
    });
    auto lowered = llvm::cast<tensor::L2NormTaskOp>(rewriter.create(state));
    planner.replace_value(op.getResult(), lowered.getResult());
    rewriter.replaceOp(op, lowered.getResult());
    return mlir::success();
}
} // namespace ftlpu::compiler::tensor_lowering
