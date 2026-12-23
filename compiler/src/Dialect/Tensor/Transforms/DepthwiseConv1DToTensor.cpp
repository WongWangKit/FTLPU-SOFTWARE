#include "KernelToTensorLowering.hpp"
#include "ftlpu/compiler/Dialect/Tensor/Analysis/physical_memory_allocator.hpp"
#include "ftlpu/compiler/Target/graph_weight_paging.hpp"

#include <set>

namespace ftlpu::compiler::tensor_lowering {

mlir::LogicalResult lower_depthwise_conv1d(kernel::DepthwiseConv1DOp op,
    EastMemoryAllocator& allocator, AllocateValueFn allocateValue,
    mlir::IRRewriter& rewriter)
{
    auto geometry=op->getAttrOfType<mlir::DictionaryAttr>("ftlpu.depthwise_geometry");
    if (!geometry) return op.emitError("Conv1D requires planned port geometry");
    auto port=[&](llvm::StringRef name) { return geometry.getAs<mlir::DictionaryAttr>(name); };
    const auto customPlan = [&](mlir::Value value, PlacementKind kind,
                                llvm::ArrayRef<int64_t> slices,
                                mlir::DictionaryAttr descriptor)
        -> mlir::FailureOr<mlir::ArrayAttr> {
        if (auto existing = get_value_task_allocations(value);
            mlir::succeeded(existing))
            return *existing;
        auto allocation = allocateValue(value, kind);
        if (mlir::failed(allocation)) return mlir::failure();
        allocation->slices.assign(slices.begin(), slices.end());
        if (int64_t(slices.size())!=descriptor.getAs<mlir::IntegerAttr>("word_planes").getInt())
            return mlir::failure();
        allocation->layout = descriptor.getAs<mlir::StringAttr>("kind").getValue().str();
        allocation->hemisphere = descriptor.getAs<mlir::StringAttr>("hemisphere").getValue().str();
        allocation->instruction_count = descriptor.getAs<mlir::IntegerAttr>("words").getInt();
        allocation->address_stride = 1;
        return make_task_allocations(rewriter,
            {make_task_allocation(rewriter, *allocation,
                make_placement_attr(rewriter, *allocation))});
    };


    auto input = customPlan(op.getInput(), PlacementKind::Activation,
        {32, 33}, port("input_allocations"));
    auto weight = customPlan(op.getWeight(), PlacementKind::Weight,
        {24,25,26,27,28,29,30,31}, port("weight_allocations"));
    const llvm::SmallVector<int64_t> resultSlices{34,35};
    auto result = customPlan(op.getResult(), PlacementKind::FinalResult,
        resultSlices, port("result_allocations"));
    auto bytes = get_static_tensor_bytes(op.getResult().getType());
    if (mlir::failed(input) || mlir::failed(weight)
        || mlir::failed(result) || mlir::failed(bytes))
        return op.emitError("cannot allocate depthwise Conv1D buffers");

    llvm::SmallVector<mlir::Attribute, 4> scratch;
    for (int64_t index = 0; index < 3; ++index) {
        auto descriptor=port(index==0?"sum":index==1?"product":"temporary");
        const int64_t first=8+4*index;
        const auto count=descriptor.getAs<mlir::IntegerAttr>("words").getInt();
        auto allocation = std::make_optional(fixed_allocation(PlacementKind::Result,
            {first,first+1,first+2,first+3},0,count,2*(*bytes),"fp32_quad_planar","both",0));
        allocation->address_stride=1;
        allocation->layout=descriptor.getAs<mlir::StringAttr>("kind").getValue().str();
        allocation->hemisphere=descriptor.getAs<mlir::StringAttr>("hemisphere").getValue().str();
        allocation->instruction_count=descriptor.getAs<mlir::IntegerAttr>("words").getInt();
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
