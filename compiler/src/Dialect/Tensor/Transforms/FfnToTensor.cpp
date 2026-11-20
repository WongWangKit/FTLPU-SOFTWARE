#include "KernelToTensorLowering.hpp"

#include "ftlpu/compiler/Dialect/Tensor/Analysis/ffn_weight_tile_plan.hpp"
#include "ftlpu/compiler/Dialect/Tensor/Analysis/physical_memory_allocator.hpp"
#include "ftlpu/compiler/Support/float_format.hpp"
#include "ftlpu/compiler/Target/mxm_execution_strategy.hpp"

#include "llvm/ADT/STLExtras.h"
#include <map>
#include <set>
#include <vector>

namespace ftlpu::compiler::tensor_lowering {

// Merge aliases before reserving the values retained across an FFN. Passive
// values occupy their rows; actively streamed operands and C2C pages own their
// entire MEM ICU queue until the corresponding stage drains.
static mlir::FailureOr<tensor::PhysicalMemoryAllocator> ffn_resources(
    mlir::Operation* op, const target::LPUTargetModel& target,
    llvm::ArrayRef<mlir::DictionaryAttr> retained,
    llvm::ArrayRef<mlir::DictionaryAttr> active,
    llvm::ArrayRef<int64_t> weightSlices)
{
    using Range=std::pair<int64_t,int64_t>;
    std::map<std::pair<int64_t,int64_t>,std::vector<Range>> occupied;
    std::set<std::pair<int64_t,int64_t>> queues;
    const auto protect=[&](mlir::DictionaryAttr p,bool port) {
        if(!p)return;
        const auto ids=p.getAs<mlir::ArrayAttr>("slices");
        const auto bank=p.getAs<mlir::IntegerAttr>("bank");
        const auto base=p.getAs<mlir::IntegerAttr>("base_row");
        const auto count=p.getAs<mlir::IntegerAttr>("instruction_count");
        if(!ids || !bank || !base || !count)return;
        for(auto id:ids) {
            const auto key=std::make_pair(bank.getInt(),llvm::cast<mlir::IntegerAttr>(id).getInt());
            occupied[key].push_back(port?Range{0,target.memory().sram_depth_rows}
                :Range{base.getInt(),base.getInt()+count.getInt()});
            if(port)queues.insert(key);
        }
    };
    for(auto p:retained)protect(p,false);
    for(auto p:active)protect(p,true);
    for(int64_t bank=0;bank<target.memory().banks_per_slice;++bank)
        for(int64_t slice:weightSlices) {
            occupied[{bank,slice}]={{0,target.memory().sram_depth_rows}};
            queues.insert({bank,slice});
        }
    tensor::PhysicalMemoryAllocator result(target);
    for(auto &[key,ranges]:occupied) {
        llvm::sort(ranges);
        std::vector<Range> merged;
        for(auto range:ranges)
            if(!merged.empty() && range.first<=merged.back().second)
                merged.back().second=std::max(merged.back().second,range.second);
            else merged.push_back(range);
        for(auto [begin,end]:merged)
            if(mlir::failed(result.reserve({"ffn.live",{key.second},begin,end-begin,
                0,1,queues.count(key)!=0,key.first}))) {
                op->emitError("invalid live allocation in FFN resource plan");return mlir::failure();
            }
    }
    return result;
}

mlir::LogicalResult lower_ffn(kernel::FfnGraph& graph,
    const target::LPUTargetModel& target, EastMemoryAllocator& allocator,
    AllocateValueFn allocate_value, int64_t weight_bank,
    bool follows_paged_attention,
    mlir::IRRewriter& rewriter)
{
    kernel::MatmulOp op = graph.output;
    const int64_t m = graph.gate.getM();
    const int64_t k = graph.gate.getK();
    const int64_t hidden = graph.gate.getN();
    const int64_t n = graph.output.getN();
    const mlir::Value input_value = graph.gate.getLhs();
    const mlir::Value gate_weight = graph.gate.getRhs();
    const mlir::Value up_weight = graph.up.getRhs();
    const mlir::Value down_weight = graph.output.getRhs();
    const bool w8a16 = is_w8a16_ffn(graph, target);
    auto executionPolicy =
        target::mxm_execution_policy_from_operation(op);
    if (mlir::failed(executionPolicy)) {
        op.emitError("invalid MXM execution policy");
        return mlir::failure();
    }
    bool native4 = false;
    if (w8a16) {
        auto strategy = target::plan_mxm_execution_strategy(
            {m, n, hidden,
                llvm::cast<mlir::RankedTensorType>(
                    input_value.getType())
                    .getElementType()
                    .isBF16(),
                true, true, true},
            target, *executionPolicy);
        if (mlir::failed(strategy)) {
            op.emitError(
                "cannot select an MXM execution strategy for FFN");
            return mlir::failure();
        }
        native4 = strategy->decode_native4;
        if (native4 && hw::kMxmIsColumns != hw::kMxmSupercellsPerPlane) {
            op.emitError("IS FFN output layout currently requires all physical columns; "
                         "reduced IS columns are supported by primitive MXM instructions");
            return mlir::failure();
        }
    }
    const auto& memory = target.memory();
    const auto& throughput = target.throughput();
    llvm::SmallVector<int64_t, 32> gate_weight_slices;
    llvm::SmallVector<int64_t, 32> up_weight_slices;
    llvm::SmallVector<int64_t, 32> down_weight_slices;
    if (native4) {
        for (int64_t slice = 20;
             slice < 20 + throughput.mxm_columns; ++slice) {
            gate_weight_slices.push_back(slice);
            up_weight_slices.push_back(slice);
            down_weight_slices.push_back(slice);
        }
    }
    llvm::SmallVector<int64_t> activation_slices;
    llvm::SmallVector<int64_t> hidden_slices = target.ffn_hidden_slices();
    llvm::SmallVector<int64_t> result_slices;
    for (int64_t index = 0;
         index < (native4 ? 2 : throughput.mxm_activation_streams); ++index) {
        activation_slices.push_back(
            memory.w8a16_activation_slice_base + index);
    }
    for (int64_t index = 0;
         index < (native4 ? 4 : throughput.mxm_activation_streams); ++index) {
        result_slices.push_back(
            memory.w8a16_result_slice_base + index);
    }
    // Large prefill inputs use the same distributed token layout as RMSNorm.
    // Standalone/connected FFNs must not require an oversized planar staging
    // allocation merely because their producer is lowered in another region.
    const bool distributedInput = w8a16 && !native4
        && m * k / throughput.mxm_rows > memory.sram_depth_rows;
    if (distributedInput)
        activation_slices = target.mxm_distributed_activation_slices();
    const int64_t inputRows = m * k / (throughput.mxm_rows
        * (distributedInput ? throughput.mxm_block_rows : 1));
    const llvm::StringRef inputKind = distributedInput
        ? "fp16_mxm_distributed_16" : "fp16_mxm_activation_planar";
    const int64_t hidden_pass_bytes = w8a16
        ? m * hidden * 2
        : m * 320;
    const bool singleMxmVector = w8a16
        && throughput.mxms_per_hemisphere == 1;
    const int64_t nativeWaveColumns = 2 * throughput.mxm_columns;
    if (native4 && (nativeWaveColumns <= 0
            || hidden % nativeWaveColumns != 0
            || n % nativeWaveColumns != 0
            || k % (2 * throughput.mxm_rows) != 0
            || hidden % (2 * throughput.mxm_rows) != 0)) {
        op.emitError(
            "Native4 FFN shape is not aligned to the physical MXM waves");
        return mlir::failure();
    }
    const int64_t gate_rows = native4
        ? (hidden / nativeWaveColumns) * (k / throughput.mxm_rows)
        : w8a16
        ? k * hidden
            / ((singleMxmVector ? memory.hemispheres : 1)
                * memory.w8a16_weight_slice_count
                * throughput.tile_rows * throughput.lanes_per_tile)
        : 0;
    const int64_t down_wave_columns = memory.hemispheres
        * (singleMxmVector
                ? 2 : throughput.mxms_per_hemisphere)
        * throughput.tile_rows * throughput.lanes_per_tile;
    const int64_t down_rows = native4
        ? (n / nativeWaveColumns) * (hidden / throughput.mxm_rows)
        : w8a16
        ? ((n + down_wave_columns - 1) / down_wave_columns)
            * (hidden / throughput.mxm_rows)
            * memory.w8a16_weight_slice_count
        : 0;
    const int64_t nativeProjectionReductions =
        k / throughput.mxm_rows;
    const int64_t nativeDownReductions =
        hidden / throughput.mxm_rows;
    if (native4 && (nativeProjectionReductions <= 0
            || nativeDownReductions <= 0
            || nativeProjectionReductions > memory.sram_depth_rows
            || nativeDownReductions > memory.sram_depth_rows)) {
        op.emitError("one Native4 output wave exceeds one SRAM bank")
            << ": Gate/Up=" << nativeProjectionReductions
            << " rows, Down=" << nativeDownReductions
            << " rows, bank=" << memory.sram_depth_rows << " rows";
        return mlir::failure();
    }
    const bool nativePaged = native4
        && std::max(gate_rows, down_rows) > memory.sram_depth_rows;
    const bool requiresWeightPaging = w8a16 && !native4
        && std::max(gate_rows, down_rows) > memory.sram_depth_rows;
    const bool pagedWeights = weight_bank >= 0 || requiresWeightPaging;
    // The complete attention epoch occupies weight_bank. Start Gate in the
    // opposite bank, then continue Gate B -> Up A -> Down B ping-pong.
    const int64_t initialWeightBank = follows_paged_attention
            && weight_bank >= 0 && memory.banks_per_slice > 1
        ? (weight_bank + 1) % memory.banks_per_slice
        : std::max<int64_t>(0, weight_bank);
    const int64_t alternateWeightBank = memory.banks_per_slice > 1
        ? (initialWeightBank + 1) % memory.banks_per_slice
        : initialWeightBank;
    std::optional<tensor::FfnWeightTilePlan> weightTilePlan;
    // An earlier paged attention stage owns the same weight-storage slices.
    // Even when each FFN matrix fits by itself, it cannot stay resident across
    // those attention page loads, so give the FFN explicit C2C page lifetimes.
    // Logical graph execution explicitly requests runtime pages even when
    // this FFN is its first region. Do not treat its weights as immutable
    // resident bindings just because there are no earlier attention pages.
    const auto module = op->getParentOfType<mlir::ModuleOp>();
    const bool graphWeightPages = module && module->hasAttr("ftlpu.runtime_weight_pages");
    const bool requiresLifetimePaging = weight_bank >= 0
        && (follows_paged_attention || graphWeightPages);
    const bool compactWeightPool = target.uses_dedicated_slice_roles()
        && target.paged_weight_storage_slices().size() == static_cast<size_t>(memory.w8a16_weight_slice_count);
    if (compactWeightPool && weight_bank < 0)
        return op.emitError("compact weight pool requires paged weights");
    if (!native4 && (requiresWeightPaging || requiresLifetimePaging || compactWeightPool)) {
        auto planned = tensor::planFfnWeightTiles(
            {m, k, hidden, n}, target, initialWeightBank,
            requiresLifetimePaging);
        if (mlir::failed(planned)) {
            op.emitError("cannot tile FFN weights into the configured SRAM banks");
            return mlir::failure();
        }
        weightTilePlan = std::move(*planned);
        if (weightTilePlan->minimum_hidden_slices
            > static_cast<int64_t>(hidden_slices.size()))
            hidden_slices = target.mxm_distributed_activation_slices();
    }
    const bool tiledWeights = weightTilePlan.has_value();
    if (tiledWeights) {
        // Runtime pages describe the actual bank/group lifetimes. They can
        // reuse the weight pool after an earlier consumer has drained; do not
        // first require three permanently disjoint Gate/Up/Down planes.
        // Keep the base placement consistent with the first physical page;
        // withWeightPaging below records every subsequent bank/group/row.
        const auto& storage = weightTilePlan->storage_slices;
        const auto firstPageSlices = [&](tensor::FfnWeightTileKind kind,
                                         auto& slices) {
            for (const auto& page : weightTilePlan->pages)
                for (const auto& span : page.spans) {
                    if (span.kind != kind) continue;
                    const int64_t begin = span.slice_group_begin
                        * weightTilePlan->weight_load_slice_count;
                    const int64_t end = begin
                        + weightTilePlan->weight_load_slice_count;
                    if (begin < 0 || end > static_cast<int64_t>(storage.size()))
                        return false;
                    slices.assign(storage.begin() + begin, storage.begin() + end);
                    return true;
                }
            return false;
        };
        if (!firstPageSlices(tensor::FfnWeightTileKind::Gate, gate_weight_slices)
            || !firstPageSlices(tensor::FfnWeightTileKind::Up, up_weight_slices)
            || !firstPageSlices(tensor::FfnWeightTileKind::Down, down_weight_slices)) {
            op.emitError("FFN weight page exceeds the configured weight slice pool");
            return mlir::failure();
        }
    } else if (!native4) {
        const auto gateSelected = target.ffn_projection_weight_slices(
            target::FfnProjectionKind::Gate);
        const auto upSelected = target.ffn_projection_weight_slices(
            target::FfnProjectionKind::Up);
        const auto downSelected = target.ffn_down_projection_weight_slices();
        gate_weight_slices.assign(gateSelected.begin(), gateSelected.end());
        up_weight_slices.assign(upSelected.begin(), upSelected.end());
        down_weight_slices.assign(downSelected.begin(), downSelected.end());
    }
    const int64_t planarHiddenRows = m * hidden / throughput.mxm_rows;
    const bool planarHiddenExceedsSram =
        memory.w8a16_hidden_base_row + planarHiddenRows
        > memory.sram_depth_rows;
    if (planarHiddenExceedsSram)
        hidden_slices = target.mxm_distributed_activation_slices();
    const auto ffnSchedule = module
        ? module->getAttrOfType<mlir::StringAttr>("ftlpu.ffn_schedule") : mlir::StringAttr{};
    // Streaming SwiGLU writes must not occupy the activation read queues.
    // The output slices are unused until Down, whose result bank is chosen
    // below to remain independent of this live hidden tensor.
    if (ffnSchedule && ffnSchedule.getValue() == "fused"
        && throughput.vxm_alus == 16 && singleMxmVector
        && m <= throughput.mxm_rows
        && !planarHiddenExceedsSram && hidden_slices.size() == 4
        && target.uses_dedicated_slice_roles())
        hidden_slices = result_slices;
    bool hiddenDistributed16 = tiledWeights
        && hidden_slices.size() == 16;
    const int64_t distributedElementsPerRow =
        throughput.mxm_rows * throughput.mxm_block_rows;
    const int64_t distributedHiddenRows =
        m * hidden / distributedElementsPerRow;
    const auto inheritedInputPlacement = get_value_placement(input_value);
    const auto inheritedInputBank = mlir::succeeded(inheritedInputPlacement)
        ? inheritedInputPlacement->getAs<mlir::IntegerAttr>("bank")
        : mlir::IntegerAttr{};
    const int64_t inputBank = inheritedInputBank
        ? inheritedInputBank.getInt() : 0;
    const auto wide = module ? module->getAttrOfType<mlir::BoolAttr>("ftlpu.sxm_wide") : mlir::BoolAttr{};
    const bool planOrdinaryResources = w8a16 && !native4 && wide && wide.getValue()
        && throughput.vxm_alus == 16 && !hiddenDistributed16;
    llvm::SmallVector<mlir::DictionaryAttr> retainedAcrossFfn;
    if(planOrdinaryResources)for(auto &prior:*op->getBlock()) {
        if(&prior==op.getOperation())break;
        for(auto value:prior.getResults()) {
            if(!llvm::any_of(value.getUsers(),[&](mlir::Operation* user) {
                return user->getBlock()!=op->getBlock() || op->isBeforeInBlock(user);
            }))continue;
            auto allocations=get_value_task_allocations(value);
            if(mlir::succeeded(allocations))for(auto item:*allocations)
                if(auto p=llvm::cast<mlir::DictionaryAttr>(item).getAs<mlir::DictionaryAttr>("placement"))
                    retainedAcrossFfn.push_back(p);
        }
    }
    const int64_t workingBank = target.uses_dedicated_slice_roles()
        && memory.banks_per_slice > 1
        ? (inputBank + 1) % memory.banks_per_slice
        : pagedWeights
            ? (initialWeightBank + 1) % memory.banks_per_slice : 0;
    auto gateTempSlices = target.ffn_gate_temp_slices();
    auto upTempSlices = target.ffn_up_temp_slices();
    const bool hiddenOverlapsTempSlices = llvm::any_of(hidden_slices,
        [&](int64_t hiddenSlice) {
            return llvm::is_contained(gateTempSlices, hiddenSlice)
                || llvm::is_contained(upTempSlices, hiddenSlice);
        });
    // With two banks and overlapping temporary/hidden slice roles, keep the
    // completed hidden tensor beside the input and put Gate/Up temporaries in
    // the other bank.  Tail Swish starts after projection has drained, so the
    // input and hidden values do not contend for the shared ICU in time.
    const bool isolateNonPagedTemporaries = !tiledWeights
        && target.uses_dedicated_slice_roles()
        && memory.banks_per_slice > 1
        && hiddenOverlapsTempSlices;
    int64_t hiddenBank = tiledWeights || isolateNonPagedTemporaries
        ? inputBank : workingBank;
    int64_t hiddenBaseRow = memory.w8a16_hidden_base_row;
    int64_t liveInputEndRow = 0;
    if (hiddenBank == inputBank) {
        int64_t inputBaseRow = 0;
        int64_t inputRowCount = inputRows;
        bool hiddenOverlapsInputSlices = llvm::any_of(hidden_slices,
            [&](int64_t hiddenSlice) {
                return llvm::is_contained(
                    activation_slices, hiddenSlice);
            });
        if (mlir::succeeded(inheritedInputPlacement)) {
            if (const auto base = inheritedInputPlacement
                    ->getAs<mlir::IntegerAttr>("base_row"))
                inputBaseRow = base.getInt();
            if (const auto count = inheritedInputPlacement
                    ->getAs<mlir::IntegerAttr>("instruction_count"))
                inputRowCount = count.getInt();
            if (const auto slices = inheritedInputPlacement
                    ->getAs<mlir::ArrayAttr>("slices")) {
                hiddenOverlapsInputSlices = llvm::any_of(
                    slices, [&](mlir::Attribute attribute) {
                        const int64_t inputSlice =
                            llvm::cast<mlir::IntegerAttr>(attribute)
                                .getInt();
                        return llvm::is_contained(
                            hidden_slices, inputSlice);
                    });
            }
        }
        // Gate continues to consume the normalized activation while fused
        // Swish starts producing hidden blocks. Keep both values resident in
        // the same bank/slices without allowing the first hidden block to
        // overwrite later Gate reduction inputs.
        if (hiddenOverlapsInputSlices)
            hiddenBaseRow = std::max(
                hiddenBaseRow, inputBaseRow + inputRowCount);
        liveInputEndRow = inputBaseRow + inputRowCount;
    }
    int64_t hiddenRowCount = hiddenDistributed16
        ? distributedHiddenRows : planarHiddenRows;
    if (hiddenBaseRow + hiddenRowCount > memory.sram_depth_rows
        && tiledWeights && !hiddenDistributed16 && !planOrdinaryResources) {
        // Some dense models have a smaller input width but a large FFN
        // intermediate (for example Llama-3.2 2048 -> 8192). The planar
        // hidden value fits in an empty bank, yet not above the still-live
        // normalized input. Move it to the normal distributed activation
        // slices instead of rejecting an otherwise tileable FFN.
        hidden_slices = target.mxm_distributed_activation_slices();
        hiddenDistributed16 = hidden_slices.size() == 16;
        hiddenRowCount = hiddenDistributed16
            ? distributedHiddenRows : planarHiddenRows;
        if (hiddenBank == inputBank)
            hiddenBaseRow = std::max(
                memory.w8a16_hidden_base_row, liveInputEndRow);
    }
    if (hiddenBaseRow + hiddenRowCount > memory.sram_depth_rows && !planOrdinaryResources) {
        op.emitError(
            "FFN hidden allocation cannot remain disjoint from its live input")
            << ": bank_rows=" << memory.sram_depth_rows
            << ", hidden_base=" << hiddenBaseRow
            << ", hidden_rows=" << hiddenRowCount
            << ", input_end=" << liveInputEndRow;
        return mlir::failure();
    }
    int64_t plannedTempBank=-1,gateTempBaseRow=0,upTempBaseRow=0;
    int64_t tempResidentRows=0;
    llvm::SmallVector<int64_t> resourceWeightSlices;
    if(tiledWeights)resourceWeightSlices.assign(weightTilePlan->storage_slices.begin(),weightTilePlan->storage_slices.end());
    else for(auto ids:{llvm::ArrayRef<int64_t>(gate_weight_slices),llvm::ArrayRef<int64_t>(up_weight_slices),llvm::ArrayRef<int64_t>(down_weight_slices)})
        for(auto slice:ids)if(!llvm::is_contained(resourceWeightSlices,slice))resourceWeightSlices.push_back(slice);
    llvm::SmallVector<int64_t> resourceCandidates;
    for(int64_t slice=0;slice<memory.slices_per_hemisphere;++slice)resourceCandidates.push_back(slice);
    if(planOrdinaryResources) {
        const auto inputPlacement=mlir::succeeded(inheritedInputPlacement)?*inheritedInputPlacement:
            make_profile_placement(rewriter,fixed_allocation(PlacementKind::Activation,activation_slices,
                0,inputRows,m*k*2,inputKind,"both",inputBank),inputKind,"both");
        auto resources=ffn_resources(op,target,retainedAcrossFfn,{inputPlacement},resourceWeightSlices);
        if(mlir::failed(resources))return mlir::failure();
        llvm::SmallVector<int64_t> banks{hiddenBank};
        for(int64_t bank=0;bank<memory.banks_per_slice;++bank)if(bank!=hiddenBank)banks.push_back(bank);
        auto h=resources->allocate({"ffn.hidden",static_cast<int64_t>(hidden_slices.size()),
            hiddenBaseRow,hiddenRowCount,0,1,hidden_slices,true,banks,{},true});
        if(mlir::failed(h))h=resources->allocate({"ffn.hidden",static_cast<int64_t>(hidden_slices.size()),
            0,hiddenRowCount,0,1,resourceCandidates,true,banks,{},true});
        if(mlir::failed(h))return op.emitError("FFN hidden has no storage outside live values, input and C2C queues");
        hidden_slices.assign(h->slices.begin(),h->slices.end());hiddenBank=h->bank;hiddenBaseRow=h->base_row;
        const int64_t pairs=hidden/((throughput.mxms_per_hemisphere==1?memory.hemispheres:1)*throughput.mxm_rows);
        tempResidentRows=pairs*((m+throughput.mxm_rows-1)/throughput.mxm_rows)*std::min(m,throughput.mxm_rows);
        llvm::SmallVector<int64_t> tempBanks{workingBank};
        for(int64_t bank=0;bank<memory.banks_per_slice;++bank)if(bank!=workingBank)tempBanks.push_back(bank);
        for(int64_t bank:tempBanks) {
            auto trial=*resources;
            auto gate=trial.allocate({"ffn.gate_temp",4,0,tempResidentRows,0,1,gateTempSlices,true,{bank},{},true});
            if(mlir::failed(gate))gate=trial.allocate({"ffn.gate_temp",4,0,tempResidentRows,0,1,resourceCandidates,true,{bank},{},true});
            if(mlir::failed(gate))continue;
            auto up=trial.allocate({"ffn.up_temp",2,0,tempResidentRows,0,1,upTempSlices,true,{bank},{},true});
            if(mlir::failed(up))up=trial.allocate({"ffn.up_temp",2,0,tempResidentRows,0,1,resourceCandidates,true,{bank},{},true});
            if(mlir::failed(up))continue;
            gateTempSlices.assign(gate->slices.begin(),gate->slices.end());gateTempBaseRow=gate->base_row;
            upTempSlices.assign(up->slices.begin(),up->slices.end());upTempBaseRow=up->base_row;
            plannedTempBank=bank;break;
        }
        if(plannedTempBank<0)return op.emitError("FFN projection temporaries have no independent live/C2C queues");
    }
    const bool resultOverlapsHidden = llvm::any_of(result_slices,
        [&](int64_t resultSlice) {
            return llvm::is_contained(hidden_slices, resultSlice);
        });
    const bool reuseDualMxmTemps = throughput.mxms_per_hemisphere == 2
        && llvm::any_of(result_slices, [&](int64_t slice) {
            return llvm::is_contained(gateTempSlices, slice)
                || llvm::is_contained(upTempSlices, slice);
        });
    // Prefer the input bank so the following residual add can read its two
    // operands from independent bank ICU queues. Only switch banks when the
    // target places final-result and hidden tiles on the same physical slices,
    // where Down result streaming would otherwise collide with hidden reads.
    // Dual-MXM temporaries also occupy the persistent-residual slice group.
    // The residual is retained in the input bank, so Down must use the dead
    // Gate/Up bank after SwiGLU has drained.
    int64_t resultBank = target.uses_dedicated_slice_roles()
        && memory.banks_per_slice > 1
        && (resultOverlapsHidden || reuseDualMxmTemps)
        ? workingBank : inputBank;
    // The final residual can have a retained pair-planar copy in addition to
    // its RMSNorm input layout. Keep Down away from that live allocation and
    // give the following add independent MEM ICU queues. Derive this from the
    // actual consumer operands instead of assuming a particular MXM count or
    // the bank chosen by an earlier normalization strategy.
    llvm::SmallVector<mlir::DictionaryAttr> retainedResiduals;
    for (auto* user : op.getResult().getUsers()) {
        auto add = llvm::dyn_cast<kernel::ElementwiseOp>(user);
        if (!add || add.getKind() != "add") continue;
        const auto other = add.getLhs() == op.getResult()
            ? add.getRhs() : add.getLhs();
        const auto allocations = get_value_task_allocations(other);
        if (mlir::failed(allocations) || allocations->empty()) continue;
        const auto last = llvm::cast<mlir::DictionaryAttr>(
            (*allocations)[allocations->size() - 1]);
        if (const auto placement = last.getAs<mlir::DictionaryAttr>("placement"))
            retainedResiduals.push_back(placement);
    }
    const auto resultQueueAvailable = [&](int64_t bank) {
        if (bank == hiddenBank && resultOverlapsHidden) return false;
        for (const auto placement : retainedResiduals) {
            const auto retainedBank = placement.getAs<mlir::IntegerAttr>("bank");
            const auto slices = placement.getAs<mlir::ArrayAttr>("slices");
            if (!retainedBank || !slices || retainedBank.getInt() != bank) continue;
            if (llvm::any_of(slices, [&](mlir::Attribute slice) {
                    return llvm::is_contained(result_slices,
                        llvm::cast<mlir::IntegerAttr>(slice).getInt());
                })) return false;
        }
        return true;
    };
    int64_t resultBaseRow=0;
    if(planOrdinaryResources) {
        llvm::SmallVector<mlir::DictionaryAttr> active(retainedResiduals);
        active.push_back(make_profile_placement(rewriter,
            fixed_allocation(PlacementKind::VxmResult,hidden_slices,hiddenBaseRow,hiddenRowCount,
                hidden_pass_bytes,"fp16_mxm_activation_planar","both",hiddenBank),
            "fp16_mxm_activation_planar","both"));
        auto resources=ffn_resources(op,target,retainedAcrossFfn,active,resourceWeightSlices);
        if(mlir::failed(resources))return mlir::failure();
        llvm::SmallVector<int64_t> banks{resultBank};
        for(int64_t bank=0;bank<memory.banks_per_slice;++bank)if(bank!=resultBank)banks.push_back(bank);
        const int64_t resultRows=((n+down_wave_columns-1)/down_wave_columns)*m;
        auto selected=resources->allocate({"ffn.down.result",static_cast<int64_t>(result_slices.size()),
            0,resultRows,0,1,result_slices,true,banks,{},true});
        if(mlir::failed(selected))selected=resources->allocate({"ffn.down.result",static_cast<int64_t>(result_slices.size()),
            0,resultRows,0,1,resourceCandidates,true,banks,{},true});
        if(mlir::failed(selected))return op.emitError("FFN Down has no storage outside retained values, hidden and C2C queues");
        result_slices.assign(selected->slices.begin(),selected->slices.end());
        resultBank=selected->bank;resultBaseRow=selected->base_row;
    } else if (w8a16 && !retainedResiduals.empty() && !resultQueueAvailable(resultBank)) {
        bool found = false;
        for (int64_t bank = 0; bank < memory.banks_per_slice; ++bank) {
            if (!resultQueueAvailable(bank)) continue;
            resultBank = bank;
            found = true;
            break;
        }
        if (!found) {
            tensor::PhysicalMemoryAllocator results(target);
            tensor::PhysicalAllocation liveHidden{
                "ffn.down.live_hidden", {}, hiddenBaseRow, hiddenRowCount,
                0, 1, true, hiddenBank};
            liveHidden.slices.assign(hidden_slices.begin(), hidden_slices.end());
            if (mlir::failed(results.reserve(std::move(liveHidden))))
                return op.emitError("invalid FFN Down hidden allocation");
            for (const auto placement : retainedResiduals) {
                tensor::PhysicalAllocation residual{
                    "ffn.down.live_residual", {},
                    placement.getAs<mlir::IntegerAttr>("base_row").getInt(),
                    placement.getAs<mlir::IntegerAttr>("instruction_count").getInt(),
                    0, 1, true, placement.getAs<mlir::IntegerAttr>("bank").getInt()};
                for (const auto slice : placement.getAs<mlir::ArrayAttr>("slices"))
                    residual.slices.push_back(llvm::cast<mlir::IntegerAttr>(slice).getInt());
                if (mlir::failed(results.reserve(std::move(residual))))
                    return op.emitError("FFN hidden and retained residual allocations overlap");
            }
            // Gate/Up and SwiGLU have drained when Down begins, so their
            // activation-region queues are reusable. Weight-page queues are
            // excluded by construction, even if a page is not resident yet.
            const auto candidates = target.activation_storage_slices();
            llvm::SmallVector<int64_t> banks{workingBank};
            if (workingBank != inputBank) banks.push_back(inputBank);
            const auto replacement = results.allocate({"ffn.down.result",
                static_cast<int64_t>(result_slices.size()), 0,
                ((n + down_wave_columns - 1) / down_wave_columns) * m,
                0, 1, candidates, true, banks, {}});
            if (mlir::failed(replacement))
                return op.emitError("FFN Down result has no queues independent of live hidden and residual buffers");
            result_slices.assign(replacement->slices.begin(), replacement->slices.end());
            resultBank = replacement->bank;
        }
    }
    const bool largeSramProfile =
        memory.banks_per_slice * memory.words_per_bank >= 17000;
    const int64_t ffnWeightBase = pagedWeights
        ? 0 : largeSramProfile ? 10000 : 0;
    auto input = w8a16
        ? mlir::FailureOr<Allocation>(fixed_allocation(PlacementKind::Activation,
            activation_slices, 0, inputRows,
            m * k * 2, inputKind,
            "both", inputBank))
        : allocate_value(input_value, PlacementKind::Activation);
    auto gate = w8a16
        ? mlir::FailureOr<Allocation>(fixed_allocation(PlacementKind::Weight,
            gate_weight_slices, ffnWeightBase,
            (tiledWeights || nativePaged) ? memory.sram_depth_rows : gate_rows,
            k * hidden, {}, native4 ? "both" : "east",
            initialWeightBank))
        : allocate_value(gate_weight, PlacementKind::Weight);
    auto up = w8a16
        ? mlir::FailureOr<Allocation>(fixed_allocation(PlacementKind::Weight,
            up_weight_slices, ffnWeightBase,
            (tiledWeights || nativePaged) ? memory.sram_depth_rows : gate_rows,
            k * hidden, {}, native4 ? "both" : "east",
            native4 ? alternateWeightBank : initialWeightBank))
        : allocate_value(up_weight, PlacementKind::Weight);
    auto down = w8a16
        ? mlir::FailureOr<Allocation>(fixed_allocation(PlacementKind::Weight,
            down_weight_slices, ffnWeightBase,
            (tiledWeights || nativePaged) ? memory.sram_depth_rows : down_rows,
            hidden * n, {}, native4 ? "both" : "east",
            initialWeightBank))
        : allocate_value(down_weight, PlacementKind::Weight);
    auto hidden0 = w8a16
        ? mlir::FailureOr<Allocation>(fixed_allocation(PlacementKind::VxmResult,
            hidden_slices, hiddenBaseRow, hiddenRowCount,
            hidden_pass_bytes,
            hiddenDistributed16 ? "fp16_mxm_distributed_16" : "", "both",
            hiddenBank))
        : allocator.allocate(PlacementKind::VxmResult, hidden_pass_bytes);
    auto hidden1 = w8a16
        ? mlir::FailureOr<Allocation>(fixed_allocation(PlacementKind::VxmResult1,
            hidden_slices, hiddenBaseRow, hiddenRowCount,
            hidden_pass_bytes,
            hiddenDistributed16 ? "fp16_mxm_distributed_16" : "", "both",
            hiddenBank))
        : allocator.allocate(PlacementKind::VxmResult1, hidden_pass_bytes);
    const auto result_bytes =
        get_static_tensor_bytes(graph.output.getResult().getType());
    const auto result = w8a16 && mlir::succeeded(result_bytes)
        ? mlir::FailureOr<Allocation>(fixed_allocation(PlacementKind::FinalResult,
            result_slices, resultBaseRow,
            ((n + down_wave_columns - 1) / down_wave_columns) * m,
            *result_bytes, {},
            "both", target.uses_dedicated_slice_roles()
                ? resultBank
                : pagedWeights ? workingBank : 0))
        : mlir::succeeded(result_bytes)
        ? allocator.allocate(PlacementKind::FinalResult, *result_bytes)
        : mlir::FailureOr<Allocation>(mlir::failure());
    if (mlir::failed(input) || mlir::failed(gate) || mlir::failed(up)
        || mlir::failed(down) || mlir::failed(hidden0) || mlir::failed(hidden1)
        || mlir::failed(result)) {
        op.emitError("cannot allocate complete FFN storage");
        return mlir::failure();
    }
    rewriter.setInsertionPoint(op);
    const auto input_placement = w8a16
        ? make_profile_placement(rewriter, *input,
            inputKind,
            "both")
        : make_placement_attr(rewriter, *input);
    const int64_t projectionPageCount = tiledWeights
        ? (weightTilePlan->projection_wave_count
              + weightTilePlan->projection_waves_per_page - 1)
            / weightTilePlan->projection_waves_per_page
        : 0;
    const int64_t downPageCount = tiledWeights
        ? static_cast<int64_t>(weightTilePlan->pages.size())
            - projectionPageCount
        : 0;
    llvm::SmallVector<mlir::Attribute> weightStorageSliceAttrs;
    if (tiledWeights || native4) {
        // Both owners outlive this view. Use the actual paging window rather
        // than reserving unused physical tail slices in every binding.
        const llvm::ArrayRef<int64_t> weightStorageSlices = native4
            ? llvm::ArrayRef<int64_t>(gate_weight_slices)
            : llvm::ArrayRef<int64_t>(weightTilePlan->storage_slices);
        for (int64_t slice : weightStorageSlices)
            weightStorageSliceAttrs.push_back(
                rewriter.getI64IntegerAttr(slice));
    }
    const auto withWeightPaging = [&](mlir::DictionaryAttr placement,
                                      int64_t pageCount,
                                      int64_t pageGranularity,
                                      int64_t pageRoleGroupBase,
                                      int64_t pageRoleGroupCount,
                                      int64_t itemsPerSliceGroup,
                                      tensor::FfnWeightTileKind kind) {
        if (native4) {
            mlir::NamedAttrList attrs(placement);
            const int64_t reductions = kind == tensor::FfnWeightTileKind::Down
                ? nativeDownReductions : nativeProjectionReductions;
            const int64_t totalWaves = kind == tensor::FfnWeightTileKind::Down
                ? n / nativeWaveColumns : hidden / nativeWaveColumns;
            const int64_t wavesPerPage = std::max<int64_t>(1,
                memory.sram_depth_rows / reductions);
            const int64_t nativePageCount =
                (totalWaves + wavesPerPage - 1) / wavesPerPage;
            const auto pageBank = placement.getAs<mlir::IntegerAttr>("bank");
            const int64_t firstBank = pageBank
                ? pageBank.getInt() : initialWeightBank;
            llvm::SmallVector<mlir::Attribute> pageBanks;
            llvm::SmallVector<mlir::Attribute> pageGroupBases;
            llvm::SmallVector<mlir::Attribute> pageGroupCounts;
            llvm::SmallVector<mlir::Attribute> pageBaseRows;
            llvm::SmallVector<mlir::Attribute> pageRowCounts;
            for (int64_t page = 0; page < nativePageCount; ++page) {
                const int64_t waves = std::min(
                    wavesPerPage, totalWaves - page * wavesPerPage);
                pageBanks.push_back(rewriter.getI64IntegerAttr(
                    (firstBank + page) % memory.banks_per_slice));
                pageGroupBases.push_back(rewriter.getI64IntegerAttr(0));
                pageGroupCounts.push_back(rewriter.getI64IntegerAttr(1));
                pageBaseRows.push_back(rewriter.getI64IntegerAttr(0));
                pageRowCounts.push_back(
                    rewriter.getI64IntegerAttr(waves * reductions));
            }
            attrs.set("paged_weight", rewriter.getBoolAttr(true));
            attrs.set("page_count", rewriter.getI64IntegerAttr(nativePageCount));
            attrs.set("page_rows",
                rewriter.getI64IntegerAttr(memory.sram_depth_rows));
            attrs.set("page_granularity",
                rewriter.getI64IntegerAttr(wavesPerPage));
            attrs.set("page_role_group_base", rewriter.getI64IntegerAttr(0));
            attrs.set("page_role_group_count", rewriter.getI64IntegerAttr(1));
            attrs.set("page_items_per_slice_group",
                rewriter.getI64IntegerAttr(1));
            attrs.set("page_storage_slices",
                rewriter.getArrayAttr(weightStorageSliceAttrs));
            attrs.set("page_bank_count",
                rewriter.getI64IntegerAttr(memory.banks_per_slice));
            attrs.set("page_banks", rewriter.getArrayAttr(pageBanks));
            attrs.set("page_slice_group_bases",
                rewriter.getArrayAttr(pageGroupBases));
            attrs.set("page_slice_group_counts",
                rewriter.getArrayAttr(pageGroupCounts));
            attrs.set("page_base_rows", rewriter.getArrayAttr(pageBaseRows));
            attrs.set("page_row_counts", rewriter.getArrayAttr(pageRowCounts));
            return attrs.getDictionary(rewriter.getContext());
        }
        if (!tiledWeights) return placement;
        mlir::NamedAttrList attrs(placement);
        // Independent MXMs already own disjoint slice groups. Do not retain
        // the other MXM's row slots inside those groups: holes fragment every
        // C2C page into tile-sized transfers.
        const bool denseSplitDown = kind == tensor::FfnWeightTileKind::Down
            && target.throughput().mxms_per_hemisphere == 2
            && target.uses_dedicated_slice_roles()
            && weightTilePlan->slice_group_count >= 4
            && llvm::all_of(weightTilePlan->pages, [&](const auto& page) {
                return llvm::all_of(page.spans, [&](const auto& span) {
                    return span.kind != tensor::FfnWeightTileKind::Down
                        || span.slice_group_begin + span.slice_group_count
                            <= weightTilePlan->slice_group_count / 2;
                });
            });
        if (denseSplitDown)
            attrs.set("kind", rewriter.getStringAttr(
                "w8a16_mxm_weight_wave_split_dense"));
        attrs.set("paged_weight", rewriter.getBoolAttr(true));
        attrs.set("page_count", rewriter.getI64IntegerAttr(pageCount));
        attrs.set("page_rows",
            rewriter.getI64IntegerAttr(memory.sram_depth_rows));
        attrs.set("page_granularity",
            rewriter.getI64IntegerAttr(pageGranularity));
        attrs.set("page_role_group_base",
            rewriter.getI64IntegerAttr(pageRoleGroupBase));
        attrs.set("page_role_group_count",
            rewriter.getI64IntegerAttr(pageRoleGroupCount));
        attrs.set("page_items_per_slice_group",
            rewriter.getI64IntegerAttr(itemsPerSliceGroup));
        attrs.set("page_storage_slices",
            rewriter.getArrayAttr(weightStorageSliceAttrs));
        attrs.set("page_bank_count",
            rewriter.getI64IntegerAttr(memory.banks_per_slice));
        llvm::SmallVector<mlir::Attribute> pageBanks;
        llvm::SmallVector<mlir::Attribute> pageSliceGroupBases;
        llvm::SmallVector<mlir::Attribute> pageSliceGroupCounts;
        llvm::SmallVector<mlir::Attribute> pageBaseRows;
        llvm::SmallVector<mlir::Attribute> pageRowCounts;
        for (const tensor::FfnWeightTilePage& page :
             weightTilePlan->pages) {
            const auto span = llvm::find_if(page.spans,
                [&](const tensor::FfnWeightTileSpan& candidate) {
                    return candidate.kind == kind;
                });
            if (span == page.spans.end()) continue;
            pageBanks.push_back(rewriter.getI64IntegerAttr(span->bank));
            pageSliceGroupBases.push_back(
                rewriter.getI64IntegerAttr(span->slice_group_begin));
            pageSliceGroupCounts.push_back(
                rewriter.getI64IntegerAttr(span->slice_group_count));
            pageBaseRows.push_back(
                rewriter.getI64IntegerAttr(span->page_base_row));
            pageRowCounts.push_back(
                rewriter.getI64IntegerAttr(span->rows_per_slice));
        }
        if (static_cast<int64_t>(pageBanks.size()) == pageCount) {
            attrs.set("page_banks", rewriter.getArrayAttr(pageBanks));
            attrs.set("page_slice_group_bases",
                rewriter.getArrayAttr(pageSliceGroupBases));
            attrs.set("page_slice_group_counts",
                rewriter.getArrayAttr(pageSliceGroupCounts));
            attrs.set("page_base_rows",
                rewriter.getArrayAttr(pageBaseRows));
            attrs.set("page_row_counts",
                rewriter.getArrayAttr(pageRowCounts));
        }
        return attrs.getDictionary(rewriter.getContext());
    };
    auto gate_placement = withWeightPaging(w8a16
        ? make_profile_placement(rewriter, *gate,
            native4 ? "w8a16_is_weight" : singleMxmVector
                ? "w8a16_mxm_weight_wave_striped"
                : "w8a16_mxm_weight_replicated",
            "both")
        : make_placement_attr(rewriter, *gate), projectionPageCount,
        tiledWeights ? weightTilePlan->projection_waves_per_page : 0,
        tiledWeights ? weightTilePlan->projection_gate_slice_group_base : 0,
        tiledWeights ? weightTilePlan->projection_slice_groups_per_role : 0,
        tiledWeights ? weightTilePlan->projection_waves_per_slice_group : 0,
        tensor::FfnWeightTileKind::Gate);
    if (follows_paged_attention && (tiledWeights || native4)) {
        mlir::NamedAttrList attrs(gate_placement);
        attrs.set("runtime_prefetch", rewriter.getBoolAttr(true));
        gate_placement = attrs.getDictionary(rewriter.getContext());
    }
    auto up_placement = withWeightPaging(w8a16
        ? make_profile_placement(rewriter, *up,
            native4 ? "w8a16_is_weight" : singleMxmVector
                ? "w8a16_mxm_weight_wave_striped"
                : "w8a16_mxm_weight_replicated",
            "both")
        : make_placement_attr(rewriter, *up), projectionPageCount,
        tiledWeights ? weightTilePlan->projection_waves_per_page : 0,
        tiledWeights ? weightTilePlan->projection_up_slice_group_base : 0,
        tiledWeights ? weightTilePlan->projection_slice_groups_per_role : 0,
        tiledWeights ? weightTilePlan->projection_waves_per_slice_group : 0,
        tensor::FfnWeightTileKind::Up);
    if (graphWeightPages && (tiledWeights || native4)) {
        mlir::NamedAttrList attrs(up_placement);
        attrs.set("runtime_prefetch", rewriter.getBoolAttr(true));
        up_placement = attrs.getDictionary(rewriter.getContext());
    }
    const auto down_placement = withWeightPaging(w8a16
        ? make_profile_placement(rewriter, *down,
            native4 ? "w8a16_is_weight"
                    : "w8a16_mxm_weight_wave_striped",
            "both")
        : make_placement_attr(rewriter, *down), downPageCount,
        tiledWeights ? weightTilePlan->down_items_per_page : 0,
        0, tiledWeights ? weightTilePlan->slice_group_count : 0,
        tiledWeights
            ? weightTilePlan->down_items_per_slice_group : 0,
        tensor::FfnWeightTileKind::Down);
    const auto hidden0_placement = w8a16
        ? make_profile_placement(rewriter, *hidden0,
            hiddenDistributed16 ? "fp16_mxm_distributed_16"
                       : "fp16_mxm_activation_planar",
            hiddenDistributed16 ? "both" : "west")
        : make_placement_attr(rewriter, *hidden0);
    const auto hidden1_placement = w8a16
        ? make_profile_placement(rewriter, *hidden1,
            hiddenDistributed16 ? "fp16_mxm_distributed_16"
                       : "fp16_mxm_activation_planar",
            hiddenDistributed16 ? "both" : "east")
        : make_placement_attr(rewriter, *hidden1);
    const auto result_placement = w8a16
        ? make_profile_placement(rewriter, *result,
            "fp16_pair_planar",
            "both")
        : make_placement_attr(rewriter, *result);

    auto inheritedInputAllocations =
        get_value_task_allocations(input_value);
    const auto input_allocations =
        mlir::succeeded(inheritedInputAllocations)
        ? *inheritedInputAllocations
        : make_task_allocations(rewriter,
            {make_task_allocation(rewriter, *input, input_placement)});
    const auto gate_allocations = make_task_allocations(rewriter,
        {make_task_allocation(rewriter, *gate, gate_placement)});
    const auto up_allocations = make_task_allocations(rewriter,
        {make_task_allocation(rewriter, *up, up_placement)});
    const auto down_allocations = make_task_allocations(rewriter,
        {make_task_allocation(rewriter, *down, down_placement)});
    const auto hidden_allocations = make_task_allocations(rewriter, {
        make_task_allocation(rewriter, *hidden0, hidden0_placement),
        make_task_allocation(rewriter, *hidden1, hidden1_placement),
    });
    const auto result_allocations = make_task_allocations(rewriter,
        {make_task_allocation(rewriter, *result, result_placement)});
    const auto transient = rewriter.getArrayAttr({});
    const auto empty_config = rewriter.getDictionaryAttr({});
    const auto unit_scale = rewriter.getF32FloatAttr(1.0f);
    const auto down_scale = graph.output.getRhsScaleAttr();
    const auto zero_point = rewriter.getI64IntegerAttr(0);
    const auto projectionConfig = [&](kernel::MatmulOp projection) {
        mlir::NamedAttrList attrs;
        attrs.set("rhs_scale", projection.getRhsScaleAttr());
        if (const auto tile = projection->getAttr("ftlpu.output_tile_n")) {
            attrs.set("output_tile_n", tile);
            if (const auto chosen = projection->getAttr("ftlpu.triton_kernel"))
                attrs.set("triton_kernel", chosen);
        }
        if (tiledWeights) {
            attrs.set("weight_page_count",
                rewriter.getI64IntegerAttr(projectionPageCount));
            attrs.set("weight_page_rows",
                rewriter.getI64IntegerAttr(memory.sram_depth_rows));
            attrs.set("output_waves_per_page", rewriter.getI64IntegerAttr(
                weightTilePlan->projection_waves_per_page));
        }
        return attrs.getDictionary(rewriter.getContext());
    };
    const auto downConfig = [&] {
        mlir::NamedAttrList attrs;
        attrs.set("lhs_scale", unit_scale);
        attrs.set("rhs_scale", down_scale);
        attrs.set("output_scale", unit_scale);
        attrs.set("output_zero_point", zero_point);
        if (const auto tile = op->getAttr("ftlpu.output_tile_n")) {
            attrs.set("output_tile_n", tile);
            if (const auto chosen = op->getAttr("ftlpu.triton_kernel"))
                attrs.set("triton_kernel", chosen);
        }
        if (tiledWeights) {
            attrs.set("weight_page_count",
                rewriter.getI64IntegerAttr(downPageCount));
            attrs.set("weight_page_rows",
                rewriter.getI64IntegerAttr(memory.sram_depth_rows));
            attrs.set("reduction_blocks_per_page",
                rewriter.getI64IntegerAttr(
                    weightTilePlan->down_reduction_blocks_per_page));
        }
        return attrs.getDictionary(rewriter.getContext());
    };
    const mlir::Type projection_element_type = w8a16
        ? mlir::Type(rewriter.getF32Type())
        : mlir::Type(rewriter.getI32Type());
    const mlir::Type hidden_element_type = w8a16
        ? llvm::cast<mlir::RankedTensorType>(
              input_value.getType()).getElementType()
        : mlir::Type(rewriter.getI8Type());
    const auto projection_type = mlir::RankedTensorType::get(
        {m, hidden},
        projection_element_type);
    const auto hidden_type = mlir::RankedTensorType::get(
        {m, hidden},
        hidden_element_type);

    auto create_matmul_task = [&](mlir::Value lhs, mlir::Value rhs,
                                  mlir::Type result_type, int64_t m,
                                  int64_t n, int64_t k,
                                  mlir::ArrayAttr lhs_plan,
                                  mlir::ArrayAttr rhs_plan,
                                  mlir::ArrayAttr result_plan,
                                  mlir::DictionaryAttr config) {
        mlir::OperationState task_state(op.getLoc(),
            tensor::MatmulTaskOp::getOperationName());
        task_state.addOperands({lhs, rhs});
        task_state.addTypes(result_type);
        task_state.addAttributes({
            rewriter.getNamedAttr("m", rewriter.getI64IntegerAttr(m)),
            rewriter.getNamedAttr("n", rewriter.getI64IntegerAttr(n)),
            rewriter.getNamedAttr("k", rewriter.getI64IntegerAttr(k)),
            rewriter.getNamedAttr("lhs_allocations", lhs_plan),
            rewriter.getNamedAttr("rhs_allocations", rhs_plan),
            rewriter.getNamedAttr("result_allocations", result_plan),
            rewriter.getNamedAttr("config", config),
        });
        return llvm::cast<tensor::MatmulTaskOp>(rewriter.create(task_state));
    };

    auto gate_task = create_matmul_task(input_value, gate_weight,
        projection_type, m, hidden, k,
        input_allocations, gate_allocations, transient,
        projectionConfig(graph.gate));
    auto up_task = create_matmul_task(input_value, up_weight,
        projection_type, m, hidden, k,
        input_allocations, up_allocations, transient,
        projectionConfig(graph.up));

    // SR SwiGLU retains Gate (two copies) and Up in fixed SRAM while the
    // projections drain their accumulators. These are graph workspaces, even
    // though the matmul SSA results are transient ACC values. Publish them
    // before graph allocation so a sum retained across FFN batches cannot be
    // placed in a later batch's temporary storage.
    if (w8a16 && !native4 && throughput.vxm_alus == 16) {
        const int64_t tile = throughput.mxm_rows;
        const int64_t pairs = hidden
            / ((throughput.mxms_per_hemisphere == 1
                    ? memory.hemispheres : 1) * tile);
        const int64_t residentRows = pairs
            * ((m + tile - 1) / tile) * std::min(m, tile);
        if (residentRows > memory.sram_depth_rows
            || gateTempSlices.size() < 4 || upTempSlices.size() < 2) {
            op.emitError("SR SwiGLU temporary workspace exceeds SRAM; "
                         "split the FFN output channels before lowering");
            return mlir::failure();
        }
        const int64_t tempBank = plannedTempBank>=0?plannedTempBank:memory.banks_per_slice > 1
                && (tiledWeights || hiddenOverlapsTempSlices)
            ? (hiddenBank + 1) % memory.banks_per_slice : hiddenBank;
        const auto tempPlacement = [&](llvm::ArrayRef<int64_t> slices,int64_t baseRow) {
            mlir::NamedAttrList attrs(hidden0_placement);
            attrs.set("kind", rewriter.getStringAttr("bf16_swiglu_temp_byte"));
            attrs.set("hemisphere", rewriter.getStringAttr("both"));
            llvm::SmallVector<mlir::Attribute> sliceAttrs;
            for (int64_t slice : slices)
                sliceAttrs.push_back(rewriter.getI64IntegerAttr(slice));
            attrs.set("slices", rewriter.getArrayAttr(sliceAttrs));
            attrs.set("bank", rewriter.getI64IntegerAttr(tempBank));
            attrs.set("base_row", rewriter.getI64IntegerAttr(baseRow));
            attrs.set("instruction_count", rewriter.getI64IntegerAttr(residentRows));
            return attrs.getDictionary(rewriter.getContext());
        };
        const bool chainRetainsGate =
            gate_task.getConfig().getAs<mlir::StringAttr>("triton_kernel")
            && memory.hemispheres == 2;
        // Keep the second pair if the temporary spills into a second slice
        // group. It then holds original tiles, rather than a duplicate.
        const auto gateSlicesUsed = chainRetainsGate
                && residentRows <= memory.sram_depth_rows ? 2 : 4;
        gate_task->setAttr("temporary_workspace", tempPlacement(
            llvm::ArrayRef<int64_t>(gateTempSlices).take_front(gateSlicesUsed),gateTempBaseRow));
        up_task->setAttr("temporary_workspace", tempPlacement(
            llvm::ArrayRef<int64_t>(upTempSlices).take_front(2),upTempBaseRow));
    }

    mlir::OperationState swish_state(op.getLoc(),
        tensor::SwishTaskOp::getOperationName());
    swish_state.addOperands(gate_task.getResult());
    swish_state.addTypes(projection_type);
    swish_state.addAttributes({
        rewriter.getNamedAttr("result_allocations", transient),
        rewriter.getNamedAttr("config", empty_config),
    });
    auto swish = llvm::cast<tensor::SwishTaskOp>(rewriter.create(swish_state));

    mlir::OperationState multiply_state(op.getLoc(),
        tensor::ElementwiseTaskOp::getOperationName());
    multiply_state.addOperands({swish.getResult(), up_task.getResult()});
    multiply_state.addTypes(hidden_type);
    multiply_state.addAttributes({
        rewriter.getNamedAttr("kind", rewriter.getStringAttr("multiply")),
        rewriter.getNamedAttr("lhs_allocations", transient),
        rewriter.getNamedAttr("rhs_allocations", transient),
        rewriter.getNamedAttr("result_allocations", hidden_allocations),
        rewriter.getNamedAttr("config", rewriter.getDictionaryAttr({
            rewriter.getNamedAttr("output_scale", unit_scale),
            rewriter.getNamedAttr("output_zero_point", zero_point),
        })),
    });
    auto multiply =
        llvm::cast<tensor::ElementwiseTaskOp>(rewriter.create(multiply_state));

    auto down_task = create_matmul_task(multiply.getResult(),
        down_weight, graph.output.getResult().getType(), m, n,
        hidden, hidden_allocations, down_allocations,
        result_allocations, downConfig());
    mlir::Operation* output_operation = graph.output.getOperation();
    rewriter.replaceOp(graph.output, down_task.getResult());
    for (mlir::Operation* operation : llvm::reverse(graph.operations)) {
        if (operation != output_operation && operation->use_empty())
            rewriter.eraseOp(operation);
    }
    return mlir::success();
}

} // namespace ftlpu::compiler::tensor_lowering
