#include "KernelToTensorLowering.hpp"
#include "ftlpu/compiler/Analysis/native_gdn_workspace.hpp"

namespace ftlpu::compiler::tensor_lowering {

mlir::LogicalResult lower_gated_delta_rule(kernel::GatedDeltaRuleOp op,
    EastMemoryAllocator&, AllocateValueFn, mlir::IRRewriter& rewriter)
{
    auto choice=op->getAttrOfType<mlir::DictionaryAttr>("ftlpu.delta_rule_geometry");
    if (!choice) return op.emitError("GDN requires a verified recurrence Plan");
    auto ports=choice.getAs<mlir::DictionaryAttr>("ports");
    auto strategy=choice.getAs<mlir::StringAttr>("strategy").getValue();
    const bool native=strategy=="native_chunkwise_bf16";
    const bool narrowReload=strategy=="decode_bf16_reload";
    auto model=target::LPUTargetModel::from_operation(op);
    if (mlir::failed(model)) return op.emitError("invalid GDN target");
    tensor::PhysicalMemoryAllocator storage(*model);
    llvm::SmallVector<int64_t> allSlices;
    for (int64_t i=0;i<model->memory().slices_per_hemisphere;++i) allSlices.push_back(i);
    const auto module=op->getParentOfType<mlir::ModuleOp>();
    auto stateBank=module->getAttrOfType<mlir::IntegerAttr>("ftlpu.gdn_state_bank");
    auto bind=[&](llvm::StringRef role, mlir::Value value, PlacementKind kind,
                  llvm::ArrayRef<int64_t> preferred, bool arena=false) -> mlir::FailureOr<mlir::DictionaryAttr> {
        auto port=ports.getAs<mlir::DictionaryAttr>(role);
        if (!port) return op.emitError("missing GDN Plan buffer ") << role;
        const auto planes=port.getAs<mlir::IntegerAttr>("word_planes").getInt();
        const auto rows=port.getAs<mlir::IntegerAttr>("words").getInt();
        auto layout=port.getAs<mlir::StringAttr>("kind"),side=port.getAs<mlir::StringAttr>("hemisphere");
        const int64_t bank=native?(arena?0:1):role=="initial_state" && stateBank?stateBank.getInt():0;
        auto reserveNext=[&](const tensor::PhysicalAllocation &current) {
            if (role!="initial_state" || !choice.getAs<mlir::BoolAttr>("prefetch_next_state").getValue())
                return mlir::success();
            auto next=current;
            next.name="next_state";
            next.bank=1-current.bank;
            return storage.reserve(next);
        };
        if (value) {
            if (auto existing=get_value_task_allocations(value); mlir::succeeded(existing)) {
                auto entry=llvm::cast<mlir::DictionaryAttr>((*existing)[0]);
                auto placed=entry.getAs<mlir::DictionaryAttr>("placement");
                llvm::SmallVector<int64_t,16> slices;
                for (auto id:placed.getAs<mlir::ArrayAttr>("slices"))
                    slices.push_back(llvm::cast<mlir::IntegerAttr>(id).getInt());
                auto bankAttr=placed.getAs<mlir::IntegerAttr>("bank");
                const int64_t existingBank=bankAttr?bankAttr.getInt():0;
                tensor::PhysicalAllocation current{role.str(),slices,placed.getAs<mlir::IntegerAttr>("base_row").getInt(),
                                                   rows,0,1,true,existingBank};
                if (placed.get("kind")!=layout || placed.get("hemisphere")!=side || int64_t(slices.size())!=planes ||
                    placed.getAs<mlir::IntegerAttr>("instruction_count").getInt()!=rows ||
                    ((native || (role=="initial_state" && stateBank)) && existingBank!=bank) ||
                    mlir::failed(storage.reserve(current)) || mlir::failed(reserveNext(current)))
                    return op.emitError("producer placement conflicts with GDN Plan for ") << role;
                return entry;
            }
        }
        const auto allocate=[&](llvm::ArrayRef<int64_t> candidates) {
            return storage.allocate({role.str(),planes,0,rows,0,1,candidates,true,{bank},{}});
        };
        auto home=allocate(preferred);
        if (mlir::failed(home) && !arena) home=allocate(allSlices);
        if (mlir::failed(home))
            return op.emitError("cannot bind GDN Plan buffer ") << role << " (" << planes << " planes, "
                << rows << " rows, bank " << bank << "); replan the region";
        if (mlir::failed(reserveNext(*home)))
            return op.emitError("cannot reserve the alternate GDN prefetch bank");
        const int64_t bytes=value?llvm::cast<mlir::RankedTensorType>(value.getType()).getNumElements()*
            (llvm::cast<mlir::RankedTensorType>(value.getType()).getElementType().getIntOrFloatBitWidth()/8)
            :rows*planes*model->memory().bytes_per_word;
        auto allocation=fixed_allocation(kind,home->slices,home->base_row,rows,bytes,
                                         layout.getValue(),side.getValue(),bank);
        return make_task_allocation(rewriter,allocation,make_placement_attr(rewriter,allocation));
    };
    auto pub=[&](llvm::StringRef role,mlir::Value value,PlacementKind kind,llvm::ArrayRef<int64_t> slices)
        -> mlir::FailureOr<mlir::ArrayAttr> {
        auto entry=bind(role,value,kind,slices);
        if (mlir::failed(entry)) return mlir::failure();
        return make_task_allocations(rewriter,{*entry});
    };
    auto query=pub("query",op.getQuery(),PlacementKind::Activation,{0,1});
    auto key=pub("key",op.getKey(),PlacementKind::Activation,{2,3});
    auto value=pub("value",op.getValue(),PlacementKind::Activation,{4,5});
    auto decay=pub("decay",op.getDecay(),PlacementKind::Activation,{6,7,8,9});
    auto beta=pub("beta",op.getBeta(),PlacementKind::Activation,{10,11,12,13});
    auto state=pub("initial_state",op.getInitialState(),PlacementKind::Activation,{16,17,18,19});
    auto output=pub("output",op.getOutput(),PlacementKind::FinalResult,{42,43});
    auto finalState=pub("final_state",op.getFinalState(),PlacementKind::FinalResult,{44,45,46,47});
    if (mlir::failed(query) || mlir::failed(key) || mlir::failed(value) || mlir::failed(decay) ||
        mlir::failed(beta) || mlir::failed(state) || mlir::failed(output) || mlir::failed(finalState))
        return mlir::failure();

    llvm::SmallVector<mlir::Attribute> scratch;
    if (native) {
        std::string unavailable;
        if (!analysis::native_gdn_workspace_fits(*model,unavailable))
            return op.emitError("native GDN workspace unavailable: ") << unavailable;
        for (auto [id,request]:llvm::enumerate(analysis::native_gdn_workspace())) {
            auto entry=bind("arena_"+std::to_string(id),{},PlacementKind::Result,request.slices,true);
            if (mlir::failed(entry)) return mlir::failure();
            scratch.push_back(*entry);
        }
    } else {
        struct Scratch { const char *role; int64_t first; PlacementKind kind; };
        for (const Scratch &item : {Scratch{"decayed",20,PlacementKind::Result},{"product",24,PlacementKind::Result},
                  {"remembered",28,PlacementKind::VxmResult},{"delta",34,PlacementKind::VxmResult1}}) {
            auto first=item.first;
            auto entry=bind(item.role,{},item.kind,{first,first+1,first+2,first+3});
            if (mlir::failed(entry)) return mlir::failure();
            scratch.push_back(*entry);
        }
    }
    rewriter.setInsertionPoint(op);
    mlir::OperationState task(
        op.getLoc(), tensor::GatedDeltaRuleTaskOp::getOperationName());
    task.addOperands({op.getQuery(), op.getKey(), op.getValue(),
        op.getDecay(), op.getBeta(), op.getInitialState()});
    task.addTypes({op.getOutput().getType(),
        op.getFinalState().getType()});
    task.addAttributes({
        rewriter.getNamedAttr("heads", op.getHeadsAttr()),
        rewriter.getNamedAttr("key_dim", op.getKeyDimAttr()),
        rewriter.getNamedAttr("value_dim", op.getValueDimAttr()),
        rewriter.getNamedAttr("query_allocations", *query),
        rewriter.getNamedAttr("key_allocations", *key),
        rewriter.getNamedAttr("value_allocations", *value),
        rewriter.getNamedAttr("decay_allocations", *decay),
        rewriter.getNamedAttr("beta_allocations", *beta),
        rewriter.getNamedAttr("state_allocations", *state),
        rewriter.getNamedAttr("scratch_allocations",
            rewriter.getArrayAttr(scratch)),
        rewriter.getNamedAttr("output_allocations", *output),
        rewriter.getNamedAttr("final_state_allocations", *finalState),
        rewriter.getNamedAttr("config", rewriter.getDictionaryAttr({
            rewriter.getNamedAttr("lowering",
                rewriter.getStringAttr(native ? "native_chunkwise_bf16" : "direct_recurrent_scan")),
            rewriter.getNamedAttr("partition_heads",choice.get("partition_heads")),
            rewriter.getNamedAttr("mxm_retrieval",choice.get("mxm_retrieval")),
            rewriter.getNamedAttr("prefetch_next_state",choice.get("prefetch_next_state")),
            rewriter.getNamedAttr("state_precision",
                rewriter.getStringAttr(native ? "bf16" : "fp32")),
            rewriter.getNamedAttr("ingress_conversion",
                rewriter.getStringAttr((native || narrowReload) ? "fp32_upper16_truncate" : "none")),
        })),
    });
    auto lowered = llvm::cast<tensor::GatedDeltaRuleTaskOp>(
        rewriter.create(task));
    rewriter.replaceOp(op,
        {lowered.getOutput(), lowered.getFinalState()});
    return mlir::success();
}

} // namespace ftlpu::compiler::tensor_lowering
