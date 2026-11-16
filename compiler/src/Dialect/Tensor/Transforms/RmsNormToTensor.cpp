#include "KernelToTensorLowering.hpp"

#include "ftlpu/compiler/Support/float_format.hpp"
#include "ftlpu/compiler/Analysis/memory_resource_attrs.hpp"

#include <algorithm>
#include <map>
#include <vector>

namespace ftlpu::compiler::tensor_lowering {

// Plan ordinary planar buffers against real producer placements and live
// SSA results. Current operands and resident norm gamma own their MEM ICU
// queues; other retained values only reserve their actual rows. Mirrored
// storage is conservatively reserved on both fabrics.
mlir::FailureOr<Allocation> planar_buffer(mlir::Operation* current,
    const target::LPUTargetModel& target, llvm::StringRef name,
    PlacementKind kind, int64_t rows, int64_t bytes, int64_t preferredBank,
    llvm::ArrayRef<mlir::DictionaryAttr> active, mlir::OpBuilder& builder)
{
    analysis::MemoryResourcePlanner resources(analysis::memoryResourceLimits(target));
    bool valid=true;
    const auto protect=[&](mlir::DictionaryAttr p,bool queue) {
        if(p)valid &= analysis::addMemoryPlacementConstraint(resources,target,p,
            queue?"planar.active_queue":"planar.live",0,1,queue);
    };
    for(auto p:active)protect(p,true);
    for(auto &prior:*current->getBlock()) {
        if(&prior==current)break;
        for(auto value:prior.getResults()) {
            const bool live=llvm::any_of(value.getUsers(),[&](mlir::Operation* user) {
                return user==current || user->getBlock()!=current->getBlock() || current->isBeforeInBlock(user);
            });
            if(!live)continue;
            auto allocations=get_value_task_allocations(value);
            if(mlir::succeeded(allocations))for(auto item:*allocations)
                protect(llvm::cast<mlir::DictionaryAttr>(item).getAs<mlir::DictionaryAttr>("placement"),false);
        }
        // Gamma bindings may share queues with later norms at distinct rows.
        // A residual retained across that norm must leave those queues free.
        if(auto norm=llvm::dyn_cast<tensor::RmsNormTaskOp>(&prior))
            for(auto item:norm.getWeightAllocations())
                protect(llvm::cast<mlir::DictionaryAttr>(item).getAs<mlir::DictionaryAttr>("placement"),true);
    }
    if(!valid) {
        current->emitError("invalid retained planar allocation");return mlir::failure();
    }
    const auto candidates=target.activation_storage_slices();
    llvm::SmallVector<int64_t> banks{preferredBank};
    for(int64_t bank=0;bank<target.memory().banks_per_slice;++bank)
        if(bank!=preferredBank)banks.push_back(bank);
    analysis::MemoryResourceRequest request;
    request.name=name.str();request.rows=rows;request.reserve_queue=true;request.search_rows=true;
    for(auto bank:banks)for(size_t first=0;first+2<=candidates.size();++first)
        if(candidates[first+1]==candidates[first]+1)
            request.candidates.push_back({{candidates[first],candidates[first+1]},{bank},3,0});
    const auto allocation=resources.allocate(request);
    if(!allocation) {
        current->emitError("no planar buffer outside live storage/operand queues: ")<<name;
        return mlir::failure();
    }
    return fixed_allocation(kind,allocation->slices,allocation->base_row,rows,bytes,
        "fp16_pair_planar","both",allocation->banks.front());
}

static int64_t distributed_row_span(int64_t rows, int64_t columns,
    const target::LPUTargetModel& target)
{
    return ((rows + target.throughput().mxm_rows - 1)
               / target.throughput().mxm_rows)
        * (columns / target.memory().bytes_per_word)
        * target.throughput().tile_rows;
}

mlir::LogicalResult lower_rms_norm(kernel::RmsNormOp op,
    const target::LPUTargetModel& target,
    int64_t feedbackWeightBaseRow,
    int64_t feedbackWeightSliceBase,
    int64_t feedbackWeightBank, int64_t weightBank,
    int64_t feedbackWeightSegmentRows,
    FunctionMemoryPlanner& planner,
    mlir::IRRewriter& rewriter)
{
    const auto inputType = op.getInput().getType();
    const auto weightType = op.getWeight().getType();
    const int64_t rows = inputType.getDimSize(0);
    const int64_t hidden = inputType.getDimSize(1);
    const int64_t tile = target.throughput().mxm_rows;
    const bool singleTokenDecode = rows == 1;
    const int64_t physicalRows = singleTokenDecode ? tile : rows;
    if (!is_lpu_16bit_float(inputType.getElementType())
        || weightType.getElementType()
            != inputType.getElementType()
        || op.getResult().getType().getElementType()
            != inputType.getElementType()
        || (!singleTokenDecode && rows % tile != 0)
        || hidden % tile != 0) {
        op.emitError(
            "RMSNorm lowering requires tile-aligned matching "
            "16-bit float tensors");
        return mlir::failure();
    }

    const auto& memory = target.memory();
    const auto& throughput = target.throughput();
    const auto module=op->getParentOfType<mlir::ModuleOp>();
    const auto wide=module->getAttrOfType<mlir::BoolAttr>("ftlpu.sxm_wide");
    const auto legacy=module->getAttrOfType<mlir::BoolAttr>("ftlpu.norm_distributed16");
    if (wide && wide.getValue() && !(legacy && legacy.getValue())
        && tile == 32 && throughput.tile_rows == 4 && throughput.lanes_per_tile == 8
        && memory.bytes_per_word == 32 && rows == tile && memory.banks_per_slice >= 2
        && hidden + 1 <= memory.words_per_bank) {
        // A 32-token tile is ordinary feature-block-major planar storage.
        // SXM supplies token lanes to VXM; only its replay is retained.
        const auto storage=target.activation_storage_slices();
        if(storage.size()<8)return op.emitError("planar RMSNorm needs four legal MEM slice pairs");
        const int64_t words=rows*hidden/tile;
        const auto alloc=[&](PlacementKind kind,int pair,int64_t count,int64_t bytes,int bank,
                             llvm::StringRef layout="fp16_pair_planar") {
            return fixed_allocation(kind,{storage[pair*2],storage[pair*2+1]},0,count,bytes,
                layout,"both",bank);
        };
        auto input=alloc(PlacementKind::Activation,0,words,rows*hidden*2,0);
        const auto producer=get_value_task_allocations(op.getInput());
        if(mlir::succeeded(producer) && !producer->empty()) {
            const auto p=llvm::cast<mlir::DictionaryAttr>((*producer)[0]).getAs<mlir::DictionaryAttr>("placement");
            const auto ids=p.getAs<mlir::ArrayAttr>("slices");
            if(p.getAs<mlir::StringAttr>("kind").getValue()!="fp16_pair_planar" ||
               ids.size()!=2 || p.getAs<mlir::StringAttr>("hemisphere").getValue()!="both")
                return op.emitError("wide planar RMSNorm requires a mirrored ordinary two-plane producer");
            llvm::SmallVector<int64_t> slices;
            for(auto id:ids)slices.push_back(llvm::cast<mlir::IntegerAttr>(id).getInt());
            input=fixed_allocation(PlacementKind::Activation,slices,
                p.getAs<mlir::IntegerAttr>("base_row").getInt(),
                p.getAs<mlir::IntegerAttr>("instruction_count").getInt(),rows*hidden*2,
                "fp16_pair_planar","both",p.getAs<mlir::IntegerAttr>("bank").getInt());
        }
        // Consume the function planner's exact resident gamma placement.
        // A compact gamma is split over two byte-plane pairs, each holding
        // segmentRows features. The shared feedback emitter already reads
        // those segments directly; substituting an unrelated pair here makes
        // attention's constant reservations disagree with the real binding.
        const int64_t segmentRows=feedbackWeightSegmentRows>0
            ? feedbackWeightSegmentRows : hidden;
        llvm::SmallVector<int64_t> gammaSlices;
        if(feedbackWeightSliceBase>=0)
            for(int64_t segment=0;segment*segmentRows<hidden;++segment) {
                gammaSlices.push_back(feedbackWeightSliceBase+2*segment);
                gammaSlices.push_back(feedbackWeightSliceBase+2*segment+1);
            }
        if(feedbackWeightSliceBase>=0 && gammaSlices.size()!=2 && gammaSlices.size()!=4)
            return op.emitError("planar RMSNorm gamma requires one or two planned byte-plane pairs");
        const auto weight=feedbackWeightSliceBase>=0
            ? fixed_allocation(PlacementKind::Weight,gammaSlices,feedbackWeightBaseRow,
                std::min(hidden,segmentRows),hidden*2,"fp16_vxm_gamma_broadcast","both",feedbackWeightBank)
            : alloc(PlacementKind::Weight,3,hidden,hidden*2,1,"fp16_vxm_gamma_broadcast");
        const auto inputPlacement=make_profile_placement(rewriter,input,input.layout,"both");
        auto gammaPlacement=make_profile_placement(rewriter,weight,weight.layout,"both");
        // Gamma is a resident activation-region constant, not a paged MXM
        // matrix. Preserve its allocator-selected bank when the later
        // --weight-bank pass assigns projection weights. Otherwise both its
        // binding and reads move into RoPE/KV storage after allocation checks.
        mlir::NamedAttrList gammaAttributes(gammaPlacement);
        gammaAttributes.set("bank_locked",rewriter.getBoolAttr(true));
        gammaPlacement=gammaAttributes.getDictionary(rewriter.getContext());
        auto replayPlan=planar_buffer(op,target,"rmsnorm.replay",PlacementKind::VxmResult,
            hidden+1,(hidden+1)*tile*2,0,{inputPlacement,gammaPlacement},rewriter);
        if(mlir::failed(replayPlan))return mlir::failure();
        const auto replay=*replayPlan;
        auto resultPlan=planar_buffer(op,target,"rmsnorm.result",PlacementKind::FinalResult,
            words,rows*hidden*2,1,{inputPlacement,gammaPlacement,
                make_profile_placement(rewriter,replay,replay.layout,"both")},rewriter);
        if(mlir::failed(resultPlan))return mlir::failure();
        const auto result=*resultPlan;
        if(mlir::failed(planner.bind(op.getInput(),input))
            || mlir::failed(planner.bind(op.getWeight(),weight))
            || mlir::failed(planner.bind(op.getResult(),result)))
            return op.emitError("planar RMSNorm conflicts with the global memory plan");
        const auto allocations=[&](const Allocation& a) {
            return make_task_allocations(rewriter,{make_task_allocation(rewriter,a,
                make_profile_placement(rewriter,a,a.layout,a.hemisphere))});
        };
        rewriter.setInsertionPoint(op);
        mlir::OperationState state(op.getLoc(),tensor::RmsNormTaskOp::getOperationName());
        state.addOperands({op.getInput(),op.getWeight()});
        state.addTypes(op.getResult().getType());
        state.addAttributes({
            rewriter.getNamedAttr("axis",op.getAxisAttr()),
            rewriter.getNamedAttr("epsilon",op.getEpsilonAttr()),
            rewriter.getNamedAttr("input_allocations",allocations(input)),
            rewriter.getNamedAttr("weight_allocations",make_task_allocations(rewriter,
                {make_task_allocation(rewriter,weight,gammaPlacement)})),
            rewriter.getNamedAttr("scratch_allocations",allocations(replay)),
            rewriter.getNamedAttr("result_allocations",allocations(result)),
            rewriter.getNamedAttr("config",rewriter.getDictionaryAttr({
                rewriter.getNamedAttr("strategy",rewriter.getStringAttr("vxm_feedback")),
                rewriter.getNamedAttr("planar_streaming",rewriter.getBoolAttr(true)),
                rewriter.getNamedAttr("materialize_gamma",rewriter.getBoolAttr(false)),
                rewriter.getNamedAttr("reduction_width",rewriter.getI64IntegerAttr(tile))}))});
        auto lowered=llvm::cast<tensor::RmsNormTaskOp>(rewriter.create(state));
        planner.replace_value(op.getResult(),lowered.getResult());
        rewriter.replaceOp(op,lowered.getResult());
        return mlir::success();
    }
    const auto headPolicy=module->getAttrOfType<mlir::BoolAttr>("ftlpu.l2_head_partition");
    const bool headScratch = rows==tile && wide && wide.getValue()
        && headPolicy && headPolicy.getValue() && target.uses_dedicated_slice_roles()
        && op->getParentOfType<mlir::func::FuncOp>()->hasAttr("ftlpu.norm_retained_matrix_input");
    const int64_t workingBank = weightBank >= 0
        ? (weightBank + 1) % memory.banks_per_slice : 0;
    const bool preservesInput = llvm::any_of(
        op.getInput().getUses(), [&](mlir::OpOperand& use) {
            return use.getOwner() != op.getOperation();
        });
    const int64_t matrixBytes = rows * hidden * 2;
    auto existingInput = planner.lookup(op.getInput());
    const auto distributedInputSlices =
        target.mxm_distributed_activation_slices();
    if (distributedInputSlices.size() != 16) {
        op.emitError(
            "target does not provide 16 non-weight MXM activation slices");
        return mlir::failure();
    }
    const bool existingInputIsDistributed =
        mlir::succeeded(existingInput)
        && existingInput->layout == "fp16_mxm_distributed_16";
    const Allocation input =
        existingInputIsDistributed
            ? *existingInput
            : fixed_allocation(PlacementKind::Activation,
                  distributedInputSlices,
                  target.uses_dedicated_slice_roles() ? 0 : 4096,
                  distributed_row_span(rows, hidden, target), matrixBytes,
                  "fp16_mxm_distributed_16", "both", workingBank);
    const int64_t inputBank = input.bank;
    const int64_t resultBank = memory.banks_per_slice > 1
        ? (inputBank + 1) % memory.banks_per_slice : inputBank;
    auto producerInput =
        get_value_task_allocations(op.getInput());
    llvm::SmallVector<int64_t, 16> effectiveInputSlices(
        input.slices.begin(), input.slices.end());
    if (mlir::succeeded(producerInput) && !producerInput->empty()) {
        const auto placement =
            llvm::cast<mlir::DictionaryAttr>((*producerInput)[0])
                .getAs<mlir::DictionaryAttr>("placement");
        effectiveInputSlices.clear();
        for (mlir::Attribute slice :
            placement.getAs<mlir::ArrayAttr>("slices"))
            effectiveInputSlices.push_back(
                llvm::cast<mlir::IntegerAttr>(slice).getInt());
    }
    llvm::SmallVector<int64_t, 16> feedbackInputSlices;
    if (target.uses_dedicated_slice_roles()) {
        feedbackInputSlices.assign(distributedInputSlices.begin(),
            distributedInputSlices.end());
    } else {
        for (int64_t slice = 0;
             slice < memory.slices_per_hemisphere
             && feedbackInputSlices.size() < 16;
             ++slice) {
            if (!llvm::is_contained(effectiveInputSlices, slice))
                feedbackInputSlices.push_back(slice);
        }
    }
    if (feedbackInputSlices.size() != 16) {
        op.emitError(
            "target does not provide 16 VXM feedback slices disjoint "
            "from the RMSNorm input");
        return mlir::failure();
    }
    llvm::SmallVector<int64_t, 16> distributedWeightBindingSlices;
    const int64_t gammaSegmentRows = feedbackWeightSegmentRows > 0
        ? feedbackWeightSegmentRows : memory.words_per_bank;
    const bool segmentedGamma = target.uses_dedicated_slice_roles()
        && hidden > gammaSegmentRows;
    const auto validGammaSlice = [&](int64_t slice) {
        return target.is_activation_storage_slice(slice)
            || (singleTokenDecode && segmentedGamma
                && memory.words_per_bank <= 1024
                && target.is_weight_storage_slice(slice));
    };
    if (target.uses_dedicated_slice_roles()) {
        if (feedbackWeightSliceBase < 0
            || !validGammaSlice(feedbackWeightSliceBase)
            || !validGammaSlice(feedbackWeightSliceBase + 1)) {
            op.emitError(
                "feedback RMSNorm gamma is not assigned to a legal slice pair");
            return mlir::failure();
        }
        distributedWeightBindingSlices.push_back(feedbackWeightSliceBase);
        distributedWeightBindingSlices.push_back(
            feedbackWeightSliceBase + 1);
        if (segmentedGamma) {
            if (!validGammaSlice(feedbackWeightSliceBase + 2)
                || !validGammaSlice(feedbackWeightSliceBase + 3)) {
                op.emitError("segmented gamma needs a second legal slice pair");
                return mlir::failure();
            }
            distributedWeightBindingSlices.push_back(feedbackWeightSliceBase + 2);
            distributedWeightBindingSlices.push_back(feedbackWeightSliceBase + 3);
        }
    } else {
        for (int64_t slice = 0;
             slice < memory.slices_per_hemisphere
             && distributedWeightBindingSlices.size() < 16;
             ++slice) {
            if (!llvm::is_contained(effectiveInputSlices, slice)
                && !llvm::is_contained(feedbackInputSlices, slice))
                distributedWeightBindingSlices.push_back(slice);
        }
    }
    if (distributedWeightBindingSlices.size()
            != (target.uses_dedicated_slice_roles()
                    ? segmentedGamma ? 4u : 2u : 16u)) {
        op.emitError(
            "target does not provide the required gamma slice layout");
        return mlir::failure();
    }
    const Allocation weight = fixed_allocation(PlacementKind::Activation,
        distributedWeightBindingSlices, feedbackWeightBaseRow,
        target.uses_dedicated_slice_roles()
            ? std::min(hidden, gammaSegmentRows)
            : hidden / throughput.lanes_per_tile,
        hidden * 2,
        target.uses_dedicated_slice_roles()
            ? "fp16_vxm_gamma_broadcast"
            : "fp16_vxm_distributed_16",
        "both", target.uses_dedicated_slice_roles()
            ? (headScratch ? 0 : feedbackWeightBank)
            : std::max<int64_t>(0, weightBank));
    const bool materializeGamma = feedbackWeightSegmentRows > 0;
    llvm::SmallVector<Allocation, 4> scratch;
    const auto canonicalResultSlices =
        target.mxm_distributed_activation_slices();
    llvm::SmallVector<int64_t, 16> normalizedSlices;
    if (target.uses_dedicated_slice_roles()) {
        normalizedSlices.assign(canonicalResultSlices.begin(),
            canonicalResultSlices.end());
    } else {
        for (int64_t slice = 0;
             slice < memory.slices_per_hemisphere
             && normalizedSlices.size() < 16;
             ++slice) {
            if (std::find(canonicalResultSlices.begin(),
                    canonicalResultSlices.end(), slice)
                == canonicalResultSlices.end())
                normalizedSlices.push_back(slice);
        }
    }
    if (normalizedSlices.size() != 16) {
        op.emitError(
            "target does not provide 16 normalized scratch slices "
            "disjoint from canonical MXM output");
        return mlir::failure();
    }
    // Independent head normalization runs after its projection/matvec.
    // Use disjoint bank-0 queues for replay and normalized output, leaving
    // bank-1 retained recurrent matrices intact throughout the graph.
    if(headScratch) {
        normalizedSlices.clear();
        for(int64_t i=0;i<16;++i)
            normalizedSlices.push_back(memory.w8a16_weight_slice_base+i);
    }
    const int64_t distributedRows =
        physicalRows * hidden / (tile * throughput.lanes_per_tile);
    const int64_t tokenBlocks = physicalRows / tile;
    const int64_t firstScratchBase =
        target.uses_dedicated_slice_roles() ? 0 : 4608;
    const int64_t normalizedScratchBase =
        target.uses_dedicated_slice_roles()
            ? preservesInput
                ? input.base_row >= distributedRows
                    ? 0 : input.base_row + input.row_span
                : 0
            : 5632;
    if (normalizedScratchBase + distributedRows
        > memory.words_per_bank) {
        op.emitError(
            "RMSNorm normalized scratch does not fit after the live input");
        return mlir::failure();
    }
    // The feedback pass reads its input throughout normalization. Keep its
    // result in the opposite bank even for targets without dedicated roles:
    // disjoint addresses do not allow two domains to share one MEM ICU.
    scratch.push_back(fixed_allocation(PlacementKind::VxmResult,
        feedbackInputSlices, firstScratchBase,
        distributedRows + tokenBlocks,
        physicalRows * hidden * 2 + physicalRows * 2,
        "fp16_vxm_distributed_16", "both",
        headScratch ? 0 : resultBank));
    scratch.push_back(fixed_allocation(PlacementKind::VxmResult1,
        normalizedSlices, normalizedScratchBase,
        distributedRows, physicalRows * hidden * 2,
        "fp16_vxm_distributed_16", "both",
        inputBank));
    if (materializeGamma) {
        const auto storage = target.activation_storage_slices();
        if (storage.size() < 20 || hidden > memory.words_per_bank)
            return op.emitError("compact gamma materialization does not fit");
        scratch.push_back(fixed_allocation(PlacementKind::Weight,
            {storage[16], storage[17]}, memory.words_per_bank - hidden,
            hidden, hidden * 2, "fp16_vxm_gamma_broadcast", "both", inputBank));
    }
    const auto distributedResultSlices =
        target.mxm_distributed_activation_slices();
    const Allocation result = fixed_allocation(PlacementKind::FinalResult,
        distributedResultSlices,
        target.uses_dedicated_slice_roles() ? 0 : 5632,
        distributed_row_span(rows, hidden, target), matrixBytes,
        "fp16_mxm_distributed_16", "both",
        resultBank);
    if (mlir::failed(planner.bind(op.getInput(), input))
        || mlir::failed(planner.bind(op.getWeight(), weight))
        || mlir::failed(planner.bind(op.getResult(), result))) {
        op.emitError("RMSNorm physical layout conflicts with the global memory plan");
        return mlir::failure();
    }

    const auto inputPlacement = make_profile_placement(rewriter, input,
        input.layout, input.hemisphere);
    auto weightPlacement = make_profile_placement(rewriter, weight,
        weight.layout, "both");
    if (target.uses_dedicated_slice_roles()) {
        mlir::NamedAttrList attributes(weightPlacement);
        attributes.set("bank_locked", rewriter.getBoolAttr(true));
        weightPlacement = attributes.getDictionary(rewriter.getContext());
    }
    const auto resultPlacement = make_profile_placement(rewriter, result,
        result.layout, "both");
    const auto inputAllocations = mlir::succeeded(producerInput)
        ? *producerInput
        : make_task_allocations(rewriter,
            {make_task_allocation(rewriter, input, inputPlacement)});
    const auto weightAllocations = make_task_allocations(rewriter,
        {make_task_allocation(rewriter, weight, weightPlacement)});
    llvm::SmallVector<mlir::Attribute> scratchAttrs;
    for (const Allocation& allocation : scratch) {
        const auto placement = make_profile_placement(rewriter, allocation,
            allocation.layout, allocation.hemisphere);
        scratchAttrs.push_back(
            make_task_allocation(rewriter, allocation, placement));
    }
    const auto scratchAllocations = rewriter.getArrayAttr(scratchAttrs);
    const auto resultAllocations = make_task_allocations(rewriter,
        {make_task_allocation(rewriter, result, resultPlacement)});

    rewriter.setInsertionPoint(op);
    mlir::OperationState state(
        op.getLoc(), tensor::RmsNormTaskOp::getOperationName());
    state.addOperands({op.getInput(), op.getWeight()});
    state.addTypes(op.getResult().getType());
    state.addAttributes({
        rewriter.getNamedAttr("axis", op.getAxisAttr()),
        rewriter.getNamedAttr("epsilon", op.getEpsilonAttr()),
        rewriter.getNamedAttr("input_allocations", inputAllocations),
        rewriter.getNamedAttr("weight_allocations", weightAllocations),
        rewriter.getNamedAttr("scratch_allocations", scratchAllocations),
        rewriter.getNamedAttr("result_allocations", resultAllocations),
        rewriter.getNamedAttr("config", rewriter.getDictionaryAttr({
            rewriter.getNamedAttr("strategy",
                rewriter.getStringAttr("vxm_feedback")),
            rewriter.getNamedAttr("materialize_gamma",
                rewriter.getBoolAttr(materializeGamma)),
            rewriter.getNamedAttr("reduction_width",
                rewriter.getI64IntegerAttr(tile)),
        })),
    });
    const mlir::Value oldResult = op.getResult();
    auto lowered =
        llvm::cast<tensor::RmsNormTaskOp>(rewriter.create(state));
    planner.replace_value(oldResult, lowered.getResult());
    rewriter.replaceOp(op, lowered.getResult());
    return mlir::success();
}

mlir::LogicalResult lower_elementwise(kernel::ElementwiseOp op,
    const target::LPUTargetModel& target,
    EastMemoryAllocator& allocator, AllocateValueFn allocateValue,
    int64_t weightBank, mlir::IRRewriter& rewriter)
{
    const auto allocationPlan =
        [&](mlir::Value value) -> mlir::FailureOr<mlir::ArrayAttr> {
        if (auto existing = get_value_task_allocations(value);
            mlir::succeeded(existing))
            return *existing;
        auto allocation =
            allocateValue(value, PlacementKind::Activation);
        if (mlir::failed(allocation)) return mlir::failure();
        return make_task_allocations(rewriter,
            {make_task_allocation(rewriter, *allocation,
                make_placement_attr(rewriter, *allocation))});
    };
    auto lhsPlan = allocationPlan(op.getLhs());
    auto rhsPlan = allocationPlan(op.getRhs());
    if (mlir::failed(lhsPlan) || mlir::failed(rhsPlan)) {
        op.emitError("cannot resolve elementwise operand layouts");
        return mlir::failure();
    }
    mlir::ArrayAttr resultPlan;
    const auto resultType =
        llvm::cast<mlir::RankedTensorType>(op.getResult().getType());
    const auto module=op->getParentOfType<mlir::ModuleOp>();
    const auto wide=module?module->getAttrOfType<mlir::BoolAttr>("ftlpu.sxm_wide"):mlir::BoolAttr{};
    if(wide && wide.getValue() && resultType.getRank()==2 &&
       resultType.getDimSize(0)==target.throughput().mxm_rows &&
       target.memory().bytes_per_word==32 && resultType.getDimSize(1)%32==0 &&
       is_lpu_16bit_float(resultType.getElementType()) &&
       (op.getKind()=="add" || op->hasAttr("rhs_immediate"))) {
        const auto lhs=llvm::cast<mlir::DictionaryAttr>((*lhsPlan)[lhsPlan->size()-1]).getAs<mlir::DictionaryAttr>("placement");
        const auto rhs=llvm::cast<mlir::DictionaryAttr>((*rhsPlan)[rhsPlan->size()-1]).getAs<mlir::DictionaryAttr>("placement");
        const auto elements=resultType.getNumElements();
        auto result=planar_buffer(op,target,"residual.result",PlacementKind::FinalResult,
            elements/target.memory().bytes_per_word,elements*2,
            1-lhs.getAs<mlir::IntegerAttr>("bank").getInt(),{lhs,rhs},rewriter);
        if(mlir::failed(result))return mlir::failure();
        resultPlan=make_task_allocations(rewriter,{make_task_allocation(rewriter,*result,
            make_profile_placement(rewriter,*result,result->layout,"both"))});
    } else if ((op.getKind() == "add" || op->hasAttr("rhs_immediate"))
        && is_lpu_16bit_float(resultType.getElementType())
        && resultType.getRank() == 2
        && resultType.getDimSize(1) % 64 == 0) {
        const int64_t rows = resultType.getDimSize(0);
        const int64_t columns = resultType.getDimSize(1);
        bool feedsFeedbackRmsNorm = false;
        for (mlir::OpOperand& use : op.getResult().getUses()) {
            auto rmsNorm =
                llvm::dyn_cast<kernel::RmsNormOp>(use.getOwner());
            feedsFeedbackRmsNorm |= rmsNorm
                && use.getOperandNumber() == 0;
        }
        llvm::SmallVector<int64_t, 32> occupiedSlices;
        const auto collectSlices =
            [&](mlir::ArrayAttr plan) {
                for (mlir::Attribute allocation : plan) {
                    const auto placement =
                        llvm::cast<mlir::DictionaryAttr>(allocation)
                            .getAs<mlir::DictionaryAttr>("placement");
                    for (mlir::Attribute slice :
                        placement.getAs<mlir::ArrayAttr>("slices"))
                        occupiedSlices.push_back(
                            llvm::cast<mlir::IntegerAttr>(slice)
                                .getInt());
                }
            };
        collectSlices(*lhsPlan);
        collectSlices(*rhsPlan);
        for (int64_t index = 0;
             index < target.throughput().mxm_result_streams; ++index)
            occupiedSlices.push_back(
                target.memory().w8a16_result_slice_base + index);
        for (int64_t slice : target.attention_result_slices())
            occupiedSlices.push_back(slice);
        llvm::SmallVector<int64_t, 16> distributedSlices;
        llvm::SmallVector<int64_t, 64> placementCandidates;
        bool reusesLhsStorage = false;
        if (target.uses_dedicated_slice_roles()) {
            const auto activation = target.activation_storage_slices();
            placementCandidates.append(
                activation.begin(), activation.end());
        } else {
            for (int64_t slice = 0;
                 slice < target.memory().slices_per_hemisphere; ++slice)
                placementCandidates.push_back(slice);
        }
        for (int64_t slice : placementCandidates) {
            if (distributedSlices.size() == 16) break;
            if (std::find(occupiedSlices.begin(),
                    occupiedSlices.end(), slice)
                == occupiedSlices.end())
                distributedSlices.push_back(slice);
        }
        if (feedsFeedbackRmsNorm && distributedSlices.size() != 16
            && op.getRhs().hasOneUse()) {
            const auto rhsPlacement =
                llvm::cast<mlir::DictionaryAttr>((*rhsPlan)[0])
                    .getAs<mlir::DictionaryAttr>("placement");
            const auto rhsKind =
                rhsPlacement.getAs<mlir::StringAttr>("kind");
            const auto rhsSlices =
                rhsPlacement.getAs<mlir::ArrayAttr>("slices");
            if (rhsKind && rhsSlices && rhsSlices.size() == 16
                && rhsKind.getValue() == "fp16_mxm_distributed_16") {
                distributedSlices.clear();
                for (mlir::Attribute slice : rhsSlices)
                    distributedSlices.push_back(
                        llvm::cast<mlir::IntegerAttr>(slice)
                            .getInt());
            }
        }
        if (feedsFeedbackRmsNorm && distributedSlices.size() != 16
            && target.uses_dedicated_slice_roles()
            && target.memory().banks_per_slice > 1) {
            const auto lhsPlacement =
                llvm::cast<mlir::DictionaryAttr>((*lhsPlan)[0])
                    .getAs<mlir::DictionaryAttr>("placement");
            const auto lhsKind =
                lhsPlacement.getAs<mlir::StringAttr>("kind");
            const auto lhsSlices =
                lhsPlacement.getAs<mlir::ArrayAttr>("slices");
            if (lhsKind && lhsSlices && lhsSlices.size() == 16
                && lhsKind.getValue() == "fp16_mxm_distributed_16") {
                distributedSlices.clear();
                for (mlir::Attribute slice : lhsSlices)
                    distributedSlices.push_back(
                        llvm::cast<mlir::IntegerAttr>(slice).getInt());
                reusesLhsStorage = true;
            }
        }
        if (feedsFeedbackRmsNorm && distributedSlices.size() != 16)
            return op.emitError(
                "target does not provide 16 ping-pong residual slices");
        const bool feedsRmsNorm = llvm::any_of(
            op.getResult().getUses(), [](mlir::OpOperand& use) {
                return llvm::isa<kernel::RmsNormOp>(use.getOwner())
                    && use.getOperandNumber() == 0;
            });
        const bool survivesFeedbackRmsNorm = feedsFeedbackRmsNorm
            && llvm::any_of(op.getResult().getUses(),
                [](mlir::OpOperand& use) {
                    return !llvm::isa<kernel::RmsNormOp>(use.getOwner());
                });
        const bool isFunctionResult = llvm::any_of(
            op.getResult().getUses(), [](mlir::OpOperand& use) {
                return llvm::isa<mlir::func::ReturnOp>(use.getOwner());
            });
        const bool usesPersistentActivationAbi = isFunctionResult;
        const int64_t workingBank = weightBank >= 0
            ? (weightBank + 1) % target.memory().banks_per_slice : 0;
        const auto lhsPlacement = llvm::cast<mlir::DictionaryAttr>(
            (*lhsPlan)[0]).getAs<mlir::DictionaryAttr>("placement");
        const auto lhsBankAttr = lhsPlacement
            ? lhsPlacement.getAs<mlir::IntegerAttr>("bank")
            : mlir::IntegerAttr{};
        const int64_t lhsBank = lhsBankAttr ? lhsBankAttr.getInt() : 0;
        const int64_t resultBank = reusesLhsStorage
            ? lhsBank
            : target.memory().banks_per_slice > 1
            ? (lhsBank + 1) % target.memory().banks_per_slice : lhsBank;
        const int64_t plannedResultBank = target.uses_dedicated_slice_roles()
            ? resultBank : workingBank;
        const llvm::SmallVector<int64_t, 4> planarResultSlices =
            target.uses_dedicated_slice_roles()
            ? llvm::SmallVector<int64_t, 4>(
                  distributedSlices.begin(), distributedSlices.begin() + 4)
            : llvm::SmallVector<int64_t, 4>({16, 17, 18, 19});
        llvm::SmallVector<int64_t, 4> pairResultSlices =
            target.uses_dedicated_slice_roles()
            ? planarResultSlices
            : llvm::SmallVector<int64_t, 4>({32, 33, 34, 35});
        if (op->hasAttr("rhs_immediate") && target.uses_dedicated_slice_roles()) {
            pairResultSlices.clear();
            const auto hiddenSlices = target.mxm_distributed_activation_slices();
            for (int64_t slice : target.activation_storage_slices()) {
                if (!llvm::is_contained(hiddenSlices, slice))
                    pairResultSlices.push_back(slice);
                if (pairResultSlices.size() == 4) break;
            }
            if (pairResultSlices.size() != 4)
                return op.emitError("scalar residual requires four separate temporary slices");
            const auto inputSlices = lhsPlacement.getAs<mlir::ArrayAttr>("slices");
            const bool inputUsesTemporary = llvm::any_of(inputSlices, [&](mlir::Attribute slice) {
                return llvm::is_contained(pairResultSlices,
                    llvm::cast<mlir::IntegerAttr>(slice).getInt());
            });
            if (inputUsesTemporary) {
                // The persistent attention residual occupies the temporary
                // slice group during FFN. Keep the scaled Down result on
                // another pair group for the final residual add.
                pairResultSlices.assign(hiddenSlices.begin() + 4, hiddenSlices.begin() + 8);
            }
        }
        const int64_t feedbackResultBase =
            target.uses_dedicated_slice_roles() ? 0 : 4096;
        const Allocation result = usesPersistentActivationAbi
            ? fixed_allocation(PlacementKind::FinalResult,
                target.mxm_distributed_activation_slices(),
                feedbackResultBase,
                std::max(rows * columns / 128,
                    distributed_row_span(rows, columns, target)),
                rows * columns * 2,
                "fp16_mxm_distributed_16", "both",
                target.uses_dedicated_slice_roles() ? resultBank : 0)
            : feedsFeedbackRmsNorm
            ? fixed_allocation(PlacementKind::FinalResult,
                distributedSlices, feedbackResultBase,
                distributed_row_span(rows, columns, target),
                rows * columns * 2,
                "fp16_mxm_distributed_16", "both", plannedResultBank)
            : feedsRmsNorm
            ? fixed_allocation(PlacementKind::FinalResult,
                planarResultSlices, 0, rows * columns / 32,
                rows * columns * 2,
                "fp16_mxm_activation_planar", "both", plannedResultBank)
            : fixed_allocation(PlacementKind::FinalResult,
                pairResultSlices, 0, rows * columns / 64,
                rows * columns * 2,
                "fp16_pair_planar", "both", plannedResultBank);
        llvm::SmallVector<mlir::Attribute, 2> resultAllocations;
        resultAllocations.push_back(make_task_allocation(rewriter, result,
            make_placement_attr(rewriter, result)));
        if (survivesFeedbackRmsNorm) {
            llvm::SmallVector<int64_t, 4> persistentSlices;
            for (int64_t slice : target.activation_storage_slices()) {
                if (!llvm::is_contained(distributedSlices, slice))
                    persistentSlices.push_back(slice);
                if (persistentSlices.size() == 4) break;
            }
            if (persistentSlices.size() != 4)
                return op.emitError(
                    "feedback RMSNorm residual requires four persistent "
                    "activation slices");
            const int64_t persistentBase = 0;
            int64_t persistentBank = plannedResultBank;
            int64_t persistentRows = rows * columns / 64;
            const auto gateTemps = target.ffn_gate_temp_slices();
            const auto upTemps = target.ffn_up_temp_slices();
            const bool aliasesFfnTemps = llvm::any_of(persistentSlices,
                [&](int64_t slice) {
                    return llvm::is_contained(gateTemps, slice)
                        || llvm::is_contained(upTemps, slice);
                });
            if (target.uses_dedicated_slice_roles()
                && target.throughput().mxms_per_hemisphere == 2
                && target.memory().banks_per_slice > 1
                && aliasesFfnTemps) {
                // Gate/Up occupy these slices in the temporary bank until
                // SwiGLU finishes. Retain the residual in the other bank;
                // dual-MXM Down then reuses the dead temporary bank, giving
                // the final add two independent input ICU queues.
                persistentBank = (plannedResultBank + 1)
                    % target.memory().banks_per_slice;
                const int64_t pairWidth = 4 * target.throughput().mxm_rows;
                persistentRows = ((columns + pairWidth - 1) / pairWidth) * rows;
                int64_t cacheTail = 0;
                if (auto module = op->getParentOfType<mlir::ModuleOp>())
                    if (auto capacity = module->getAttrOfType<mlir::IntegerAttr>(
                            "ftlpu.kv_cache_capacity"))
                        cacheTail = capacity.getInt();
                if (persistentRows > target.memory().words_per_bank - cacheTail)
                    return op.emitError(
                        "persistent residual does not fit below KV cache");
            }
            const Allocation persistent = fixed_allocation(
                PlacementKind::FinalResult, persistentSlices, persistentBase,
                persistentRows, rows * columns * 2,
                "fp16_pair_planar", "both", persistentBank);
            resultAllocations.push_back(make_task_allocation(
                rewriter, persistent, make_placement_attr(rewriter,
                    persistent)));
        }
        resultPlan = rewriter.getArrayAttr(resultAllocations);
    } else {
        auto resultBytes =
            get_static_tensor_bytes(op.getResult().getType());
        auto result = mlir::succeeded(resultBytes)
            ? allocator.allocate(PlacementKind::FinalResult, *resultBytes)
            : mlir::FailureOr<Allocation>(mlir::failure());
        if (mlir::failed(result)) {
            op.emitError("cannot allocate elementwise result");
            return mlir::failure();
        }
        resultPlan = make_task_allocations(rewriter,
            {make_task_allocation(rewriter, *result,
                make_placement_attr(rewriter, *result))});
    }
    rewriter.setInsertionPoint(op);
    mlir::OperationState state(
        op.getLoc(), tensor::ElementwiseTaskOp::getOperationName());
    state.addOperands({op.getLhs(), op.getRhs()});
    state.addTypes(op.getResult().getType());
    llvm::SmallVector<mlir::NamedAttribute> elementwiseConfig;
    if (auto immediate = op->getAttr("rhs_immediate"))
        elementwiseConfig.push_back(rewriter.getNamedAttr("rhs_immediate", immediate));
    state.addAttributes({
        rewriter.getNamedAttr("kind", op.getKindAttr()),
        rewriter.getNamedAttr("lhs_allocations", *lhsPlan),
        rewriter.getNamedAttr("rhs_allocations", *rhsPlan),
        rewriter.getNamedAttr("result_allocations", resultPlan),
        rewriter.getNamedAttr(
            "config", rewriter.getDictionaryAttr(elementwiseConfig)),
    });
    auto lowered =
        llvm::cast<tensor::ElementwiseTaskOp>(rewriter.create(state));
    rewriter.replaceOp(op, lowered.getResult());
    return mlir::success();
}

} // namespace ftlpu::compiler::tensor_lowering
