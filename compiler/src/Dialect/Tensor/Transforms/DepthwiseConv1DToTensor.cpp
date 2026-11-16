#include "KernelToTensorLowering.hpp"
#include "ftlpu/compiler/Dialect/Tensor/Analysis/physical_memory_allocator.hpp"
#include "ftlpu/compiler/Target/graph_weight_paging.hpp"

#include <set>

namespace ftlpu::compiler::tensor_lowering {

mlir::LogicalResult lower_depthwise_conv1d(kernel::DepthwiseConv1DOp op,
    EastMemoryAllocator& allocator, AllocateValueFn allocateValue,
    mlir::IRRewriter& rewriter)
{
    const auto customPlan = [&](mlir::Value value, PlacementKind kind,
                                llvm::ArrayRef<int64_t> slices,
                                llvm::StringRef layout,
                                int64_t instructionCount,
                                llvm::StringRef hemisphere)
        -> mlir::FailureOr<mlir::ArrayAttr> {
        if (auto existing = get_value_task_allocations(value);
            mlir::succeeded(existing))
            return *existing;
        auto allocation = allocateValue(value, kind);
        if (mlir::failed(allocation)) return mlir::failure();
        allocation->slices.assign(slices.begin(), slices.end());
        allocation->layout = layout.str();
        allocation->hemisphere = hemisphere.str();
        allocation->instruction_count = instructionCount;
        allocation->address_stride = 1;
        return make_task_allocations(rewriter,
            {make_task_allocation(rewriter, *allocation,
                make_placement_attr(rewriter, *allocation))});
    };
    const auto resultType = llvm::cast<mlir::RankedTensorType>(
        op.getResult().getType());
    const int64_t tokens = resultType.getDimSize(0);
    const int64_t channels = resultType.getDimSize(1);
    const int64_t featureBlocks = (channels + 31) / 32;
    auto input = customPlan(op.getInput(), PlacementKind::Activation,
        {32, 33}, "fp16_pair_planar", tokens * featureBlocks,
        resultType.getElementType().isBF16() ? "west" : "east");
    // Keep fixed-chain coefficients off the projection result pair so the
    // two operands can be read concurrently without an ingress copy.
    const llvm::SmallVector<int64_t> weightSlices = resultType.getElementType().isBF16()
        ? llvm::SmallVector<int64_t>{24, 25, 26, 27, 28, 29, 30, 31}
        : llvm::SmallVector<int64_t>{0, 1, 2, 3, 4, 5, 6, 7};
    auto weight = customPlan(op.getWeight(), PlacementKind::Weight,
        weightSlices, "fp16_depthwise_kernel4",
        op.getKernelSize() * featureBlocks, "west");
    const auto function = op->getParentOfType<mlir::func::FuncOp>();
    const auto distributed = function->getAttrOfType<mlir::BoolAttr>(
        "ftlpu.depthwise_conv_distributed_output");
    const bool distributedOutput = distributed && distributed.getValue();
    llvm::SmallVector<int64_t> resultSlices;
    if (distributedOutput) {
        for (int64_t slice = 8; slice < 24; ++slice)
            resultSlices.push_back(slice);
    } else {
        resultSlices = {48, 49};
    }
    auto result = customPlan(op.getResult(), PlacementKind::FinalResult,
        resultSlices,
        distributedOutput ? "fp16_mxm_distributed_16" : "fp16_pair_planar",
        distributedOutput ? tokens * featureBlocks / 8
                          : tokens * featureBlocks,
        "west");
    auto bytes = get_static_tensor_bytes(op.getResult().getType());
    if (mlir::failed(input) || mlir::failed(weight)
        || mlir::failed(result) || mlir::failed(bytes))
        return op.emitError("cannot allocate depthwise Conv1D buffers");

    const int64_t paddedBytes =
        (resultType.getDimSize(0) + op.getKernelSize() - 1)
        * resultType.getDimSize(1) * 2;
    llvm::SmallVector<mlir::Attribute, 4> scratch;
    for (int64_t index = 0; index < 3; ++index) {
        auto allocation = allocator.allocate(
            index == 0 ? PlacementKind::Activation
                       : index == 1 ? PlacementKind::VxmResult
                       : index == 2 ? PlacementKind::VxmResult1
                                    : PlacementKind::Result,
            index == 0 ? paddedBytes : *bytes);
        if (mlir::failed(allocation))
            return op.emitError("cannot allocate depthwise Conv1D scratch");
        if (index == 0) {
            // Four independent read ports feed the four tap multipliers.
            // Replicate the padded input via non-consuming MEM write taps.
            allocation->slices = {34, 35, 36, 37, 38, 39, 40, 41};
            allocation->layout = "bf16_causal_padded";
            allocation->bytes = 4 * paddedBytes;
            allocation->instruction_count =
                (tokens + op.getKernelSize() - 1) * featureBlocks;
            allocation->address_stride = 1;
            allocation->hemisphere = "west";
        } else {
            const int64_t first = 42 + 2 * (index - 1);
            allocation->slices = {first, first + 1};
            allocation->layout = "fp16_pair_planar";
            allocation->instruction_count = tokens * featureBlocks;
            allocation->address_stride = 1;
            // The fixed chain drains across hemispheres. Expose that scratch
            // home to the shared planner instead of changing it in emission.
            allocation->hemisphere = index == 1 && resultType.getElementType().isBF16()
                ? "east" : "west";
        }
        scratch.push_back(make_task_allocation(rewriter, *allocation,
            make_placement_attr(rewriter, *allocation)));
    }

    const auto target = target::LPUTargetModel::from_operation(op);
    if (mlir::failed(target)) return mlir::failure();
    const auto getPlacement = [](mlir::Attribute allocation) {
        return llvm::cast<mlir::DictionaryAttr>(allocation)
            .getAs<mlir::DictionaryAttr>("placement");
    };
    const auto legal = [&](mlir::DictionaryAttr p) {
        const auto row = p.getAs<mlir::IntegerAttr>("base_row").getInt();
        const auto rows = p.getAs<mlir::IntegerAttr>("instruction_count").getInt();
        const auto bank = p.getAs<mlir::IntegerAttr>("bank").getInt();
        return row >= 0 && rows > 0 && row <= target->memory().sram_depth_rows
            && rows <= target->memory().sram_depth_rows-row
            && bank >= 0 && bank < target->memory().banks_per_slice
            && llvm::all_of(p.getAs<mlir::ArrayAttr>("slices"), [&](mlir::Attribute a) {
                const auto slice = llvm::cast<mlir::IntegerAttr>(a).getInt();
                return slice >= 0 && slice < target->memory().slices_per_hemisphere;
            });
    };
    // The fixed BF16 chain does not use the legacy second SiLU image. Do not
    // invent storage for an unused, out-of-range compatibility descriptor.
    // Keep existing legal descriptors unchanged for established targets.
    if (resultType.getElementType().isBF16() && !legal(getPlacement(scratch.back())))
        scratch.pop_back();
    if (llvm::any_of(scratch, [&](mlir::Attribute a) { return !legal(getPlacement(a)); })) {
        // Historical homes are preferences. A smaller target must allocate
        // real private queues before the graph plans its live public values.
        // Preserve every already legal private home; avoid operand and C2C
        // queues while assigning only the out-of-range requests.
        tensor::PhysicalMemoryAllocator physical(*target);
        std::set<std::pair<int64_t,int64_t>> occupied;
        const auto protect = [&](mlir::DictionaryAttr p) {
            if (!legal(p)) return; // public graph roles may still be prototypes
            const auto bank = p.getAs<mlir::IntegerAttr>("bank").getInt();
            for (auto a : p.getAs<mlir::ArrayAttr>("slices"))
                occupied.emplace(bank,llvm::cast<mlir::IntegerAttr>(a).getInt());
        };
        for (auto a : *input) protect(getPlacement(a));
        for (auto a : *weight) protect(getPlacement(a));
        for (auto a : *result) protect(getPlacement(a));
        for (auto a : scratch) protect(getPlacement(a));
        auto module = op->getParentOfType<mlir::ModuleOp>();
        if (module && module->hasAttr("ftlpu.weight_paging_policy")) {
            const auto pages = target::GraphWeightPaging::resolve(*target,module->getAttrDictionary());
            if (pages.overlap)
                for (int64_t bank=0;bank<target->memory().banks_per_slice;++bank)
                    for (int64_t slice=pages.slice_base;slice<pages.slice_base+pages.slice_count;++slice)
                        occupied.emplace(bank,slice);
        }
        for (auto [bank,slice] : occupied)
            if (mlir::failed(physical.reserve({"conv.live",{slice},0,
                    target->memory().sram_depth_rows,0,1,true,bank})))
                return op.emitError("invalid Conv private workspace reservation");
        llvm::SmallVector<int64_t> candidates;
        for (int64_t slice=0;slice<target->memory().slices_per_hemisphere;++slice)
            candidates.push_back(slice);
        for (size_t index=0;index<scratch.size();++index) {
            auto p=getPlacement(scratch[index]);
            if (legal(p)) continue;
            const auto count=p.getAs<mlir::ArrayAttr>("slices").size();
            const auto rows=p.getAs<mlir::IntegerAttr>("instruction_count").getInt();
            const auto preferred=p.getAs<mlir::IntegerAttr>("bank").getInt();
            llvm::SmallVector<int64_t> banks{preferred};
            for (int64_t bank=0;bank<target->memory().banks_per_slice;++bank)
                if (bank!=preferred) banks.push_back(bank);
            auto chosen=physical.allocate({"conv.scratch"+std::to_string(index),
                int64_t(count),0,rows,0,1,candidates,true,banks,{}});
            if (mlir::failed(chosen))
                return op.emitError("Conv private workspace cannot fit independent MEM/C2C queues");
            llvm::SmallVector<mlir::Attribute> ids;
            for (auto slice:chosen->slices) ids.push_back(rewriter.getI64IntegerAttr(slice));
            mlir::NamedAttrList home(p);
            home.set("slices",rewriter.getArrayAttr(ids));
            home.set("bank",rewriter.getI64IntegerAttr(chosen->bank));
            home.set("base_row",rewriter.getI64IntegerAttr(chosen->base_row));
            mlir::NamedAttrList allocation(llvm::cast<mlir::DictionaryAttr>(scratch[index]));
            allocation.set("placement",home.getDictionary(rewriter.getContext()));
            if (auto address=allocation.get("address")) {
                mlir::NamedAttrList fields(llvm::cast<mlir::DictionaryAttr>(address));
                fields.set("hemisphere",home.get("hemisphere"));
                fields.set("slice",rewriter.getI64IntegerAttr(chosen->slices.front()));
                fields.set("bank",rewriter.getI64IntegerAttr(chosen->bank));
                fields.set("word",rewriter.getI64IntegerAttr(chosen->base_row));
                allocation.set("address",fields.getDictionary(rewriter.getContext()));
            }
            scratch[index]=allocation.getDictionary(rewriter.getContext());
        }
    }

    rewriter.setInsertionPoint(op);
    mlir::OperationState state(
        op.getLoc(), tensor::DepthwiseConv1DTaskOp::getOperationName());
    state.addOperands({op.getInput(), op.getWeight()});
    state.addTypes(op.getResult().getType());
    state.addAttributes({
        rewriter.getNamedAttr("kernel_size", op.getKernelSizeAttr()),
        rewriter.getNamedAttr("causal", op.getCausalAttr()),
        rewriter.getNamedAttr("activation", op.getActivationAttr()),
        rewriter.getNamedAttr("input_allocations", *input),
        rewriter.getNamedAttr("weight_allocations", *weight),
        rewriter.getNamedAttr(
            "scratch_allocations", rewriter.getArrayAttr(scratch)),
        rewriter.getNamedAttr("result_allocations", *result),
        rewriter.getNamedAttr("config", rewriter.getDictionaryAttr({
            rewriter.getNamedAttr("lowering",
                rewriter.getStringAttr("direct_closed_form")),
        })),
    });
    auto lowered = llvm::cast<tensor::DepthwiseConv1DTaskOp>(
        rewriter.create(state));
    rewriter.replaceOp(op, lowered.getResult());
    return mlir::success();
}

} // namespace ftlpu::compiler::tensor_lowering
