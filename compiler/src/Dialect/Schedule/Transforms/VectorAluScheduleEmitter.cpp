#include "ftlpu/compiler/Dialect/Stream/IR/stream_dialect.hpp"
#include "ftlpu/compiler/Native/vxm_capabilities.hpp"
#include "ftlpu/compiler/Dialect/Kernel/Analysis/matmul_epilogue.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/vector_capture.hpp"
#include "ftlpu/software/runtime/sxm_timing.hpp"
#include "ftlpu/compiler/Analysis/planar_access_attrs.hpp"
#include "ftlpu/compiler/Analysis/planar_graph_scratch.hpp"
#include "ftlpu/compiler/Dialect/Tensor/Analysis/physical_memory_allocator.hpp"
#include "ftlpu/compiler/Dialect/Tensor/Analysis/planar_word_binding.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Transforms/stream_schedule_emitters.hpp"
#include "ftlpu/compiler/Dialect/Kernel/IR/kernel_dialect.hpp"
#include "ftlpu/compiler/Dialect/Schedule/IR/schedule_dialect.hpp"
#include "ftlpu/compiler/Support/float_format.hpp"
#include "ftlpu/compiler/Target/graph_weight_paging.hpp"
#include "ftlpu/compiler/Target/projection_ws_timing.hpp"
#include "ftlpu/compiler/Dialect/Schedule/IR/native_matmul.hpp"
#include "ftlpu/core/stream.hpp"
#include "DirectDomainEmitterUtils.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Transforms/resident_vector_domain.hpp"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/APFloat.h"
#include <algorithm>
#include <array>
#include <set>

#include <bit>
namespace ftlpu::compiler::schedule {
namespace {
mlir::DictionaryAttr placement(mlir::IRRewriter& r,
    mlir::RankedTensorType type, int64_t slice, llvm::StringRef hemisphere,
    int64_t bank, bool packed, int64_t wordElements)
{
    llvm::SmallVector<mlir::Attribute> slices;
    const int64_t bytes = type.getElementType().isF32() ? 4 : 2;
    for (int64_t i = 0; i < bytes; ++i)
        slices.push_back(r.getI64IntegerAttr(slice + i));
    return r.getDictionaryAttr({
        r.getNamedAttr("kind", r.getStringAttr(packed ? (bytes == 4 ? "fp32_quad_planar" : "fp16_pair_planar") : (bytes == 4
            ? "fp32_scalar_broadcast_planar" : "fp16_scalar_broadcast_planar"))),
        r.getNamedAttr("slices", r.getArrayAttr(slices)),
        r.getNamedAttr("base_row", r.getI64IntegerAttr(0)),
        r.getNamedAttr("bank", r.getI64IntegerAttr(bank)),
        r.getNamedAttr("instruction_count", r.getI64IntegerAttr(packed
            ? type.getDimSize(0) * ((type.getDimSize(1) + wordElements - 1) / wordElements)
            : type.getNumElements())),
        r.getNamedAttr("address_stride", r.getI64IntegerAttr(1)),
        r.getNamedAttr("hemisphere", r.getStringAttr(hemisphere)),
    });
}

mlir::LogicalResult validateNativePlacement(mlir::Operation *op,
    mlir::DictionaryAttr p,llvm::StringRef name,const target::LPUTargetModel& target)
{
    if(!p)return op->emitError("missing native buffer: ")<<name;
    const auto ids=p.getAs<mlir::ArrayAttr>("slices");
    const auto bank=p.getAs<mlir::IntegerAttr>("bank"),base=p.getAs<mlir::IntegerAttr>("base_row"),
        rows=p.getAs<mlir::IntegerAttr>("instruction_count");
    if(!ids || ids.empty() || !bank || bank.getInt()<0 || bank.getInt()>=target.memory().banks_per_slice ||
        !base || base.getInt()<0 || !rows || rows.getInt()<=0 ||
        base.getInt()>target.memory().sram_depth_rows || rows.getInt()>target.memory().sram_depth_rows-base.getInt())
        return op->emitError("native buffer exceeds MEM capacity: ")<<name;
    for(auto value:ids) {
        const auto slice=llvm::dyn_cast<mlir::IntegerAttr>(value);
        if(!slice || slice.getInt()<0 || slice.getInt()>=target.memory().slices_per_hemisphere)
            return op->emitError("native buffer slice exceeds target: ")<<name;
    }
    return mlir::success();
}

// All workspace requests in a fused native region coexist conservatively.
// Operand/result queues and prefetched weight queues are unavailable even if
// a row-disjoint allocation would fit. The same allocator also serves graph
// transport and Attention, keeping SRAM capacity and queue rules in one place.
mlir::LogicalResult planNativeVectorWorkspaces(mlir::func::FuncOp function,
    const target::LPUTargetModel& target, bool relocateGraphPreferences = false)
{
    struct Request { mlir::Operation *op; std::string name; mlir::DictionaryAttr p; };
    llvm::SmallVector<Request> requests;
    std::set<std::pair<int64_t,int64_t>> occupied;
    bool hasGraphPreferences = false;
    if(function->hasAttr("ftlpu.native_workspaces_planned"))return mlir::success();
    for(auto &operation:function.front()) {
      auto *op=&operation;
      if(!llvm::isa<kernel::VectorAluOp,kernel::ScaledMatvecOp>(op))continue;
      const bool contraction=llvm::isa<kernel::ScaledMatvecOp>(op);
      const bool graphPreferences=contraction && op->hasAttr("ftlpu.graph_role_prototypes");
      hasGraphPreferences |= graphPreferences;
      for(auto attr:op->getAttrs()) {
        auto p=llvm::dyn_cast<mlir::DictionaryAttr>(attr.getValue());
        if(!p || !p.get("slices") || !p.get("instruction_count"))continue;
        auto name=attr.getName().strref();
        if(name.starts_with("ftlpu.vector_") || (contraction && name.ends_with("_placement"))) {
            if(mlir::failed(validateNativePlacement(op,p,name,target)))return mlir::failure();
            // These public roles will be assigned by whole-graph liveness.
            // A provisional address must not prevent private workspaces from
            // fitting before that allocation has even run. The graph reserves
            // the chosen private queues and verifies final public placements.
            if (relocateGraphPreferences && graphPreferences) continue;
            const int64_t bank=p.getAs<mlir::IntegerAttr>("bank").getInt();
            for(auto v:p.getAs<mlir::ArrayAttr>("slices")) {
                const int64_t slice=llvm::cast<mlir::IntegerAttr>(v).getInt();
                occupied.insert({bank,slice});
                if(p.get("bank_tile_rows"))
                    for(int64_t b=0;b<target.memory().banks_per_slice;++b)occupied.insert({b,slice});
            }
        } else if(name.starts_with("solve") || name.starts_with("gram_scale.") || name=="weighted_gram.r_table" ||
            (contraction && (name=="scale_table" || name=="coefficient_table" ||
                name=="correction_table" || name=="correction_table_alt")))
            requests.push_back({op,name.str(),p});
      }
    }
    if(requests.empty())return mlir::success();
    auto module=function->getParentOfType<mlir::ModuleOp>();
    if(module && module->hasAttr("ftlpu.weight_paging_policy")) {
        auto pages=target::GraphWeightPaging::resolve(target,module->getAttrDictionary());
        if(pages.overlap)for(int64_t bank=0;bank<target.memory().banks_per_slice;++bank)
            for(int64_t s=pages.slice_base;s<pages.slice_base+pages.slice_count;++s)occupied.insert({bank,s});
    }
    tensor::PhysicalMemoryAllocator allocator(target);
    for(auto [bank,slice]:occupied)
        if(mlir::failed(allocator.reserve({"native.live",{slice},0,target.memory().sram_depth_rows,0,1,true,bank})))
            return function.emitError("invalid native live buffer queue");
    llvm::SmallVector<int64_t> all;
    for(int64_t slice=0;slice<target.memory().slices_per_hemisphere;++slice)all.push_back(slice);
    mlir::Builder b(function.getContext());
    for(const auto& request:requests) {
        const auto p=request.p;
        const int64_t bank=p.getAs<mlir::IntegerAttr>("bank").getInt();
        const int64_t rows=p.getAs<mlir::IntegerAttr>("instruction_count").getInt();
        llvm::SmallVector<int64_t> preferred;
        for(auto v:p.getAs<mlir::ArrayAttr>("slices"))preferred.push_back(llvm::cast<mlir::IntegerAttr>(v).getInt());
        auto chosen=allocator.allocate({request.name,int64_t(preferred.size()),0,rows,0,1,preferred,true,{bank},{}});
        if(mlir::failed(chosen))chosen=allocator.allocate({request.name,int64_t(preferred.size()),0,rows,0,1,all,true,{bank},{}});
        // ScaledMatvec's two correction images need independent MEM ICU
        // queues, not a fixed tail slice or bank number. The emitter obtains
        // each buffer's bank and route from its placement. Preserve its old
        // preferred bank when feasible, then use any other physical bank.
        if(mlir::failed(chosen) && llvm::isa<kernel::ScaledMatvecOp>(request.op)) {
            llvm::SmallVector<int64_t> otherBanks;
            for(int64_t b=0;b<target.memory().banks_per_slice;++b)if(b!=bank)otherBanks.push_back(b);
            if(!otherBanks.empty())chosen=allocator.allocate({request.name,int64_t(preferred.size()),0,rows,0,1,all,true,otherBanks,{}});
        }
        if(mlir::failed(chosen)) {
            if (!relocateGraphPreferences && hasGraphPreferences)
                return planNativeVectorWorkspaces(function,target,true);
            return request.op->emitError("native workspace cannot fit outside live/C2C queues: ")<<request.name;
        }
        llvm::SmallVector<mlir::Attribute> ids;
        for(auto slice:chosen->slices)ids.push_back(b.getI64IntegerAttr(slice));
        mlir::NamedAttrList planned(p);planned.set("slices",b.getArrayAttr(ids));
        planned.set("base_row",b.getI64IntegerAttr(chosen->base_row));
        planned.set("bank",b.getI64IntegerAttr(chosen->bank));
        request.op->setAttr(request.name,planned.getDictionary(function.getContext()));
    }
    function->setAttr("ftlpu.native_workspaces_planned",b.getUnitAttr());
    return mlir::success();
}

struct Storage {
    int64_t slice = 0;
    int64_t bank = 0;
    bool west = false;
    int64_t base = 0;
    bool both = false;
    bool tokenPartition = false;
    int64_t broadcastRowRepeat = 0;
    int64_t broadcastHeadBase = 0;
    int64_t broadcastHeadStride = 1;
    std::optional<analysis::PlanarReadPlan> access;
    int64_t broadcastTailStart = 0;
    int64_t physicalRows = 0;
};

// A matrix word carries 32 independent value components. Only the row
// coefficient is replicated across its lanes, in one physical word per row.
bool packedUpdate(mlir::func::FuncOp function)
{
    auto policy=function->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_packed_update");
    return policy && policy.getValue();
}

template<class Op> bool reduceAlongRows(Op op)
{
    auto axis=op->template getAttrOfType<mlir::IntegerAttr>("reduction_axis");
    return op.getReduce() && axis && axis.getInt()==0;
}

Storage storageOf(mlir::DictionaryAttr p)
{
    return {llvm::cast<mlir::IntegerAttr>(p.getAs<mlir::ArrayAttr>("slices")[0]).getInt(),
        p.getAs<mlir::IntegerAttr>("bank").getInt(),
        p.getAs<mlir::StringAttr>("hemisphere").getValue() == "west",
        p.getAs<mlir::IntegerAttr>("base_row").getInt(),
        p.getAs<mlir::StringAttr>("hemisphere").getValue() == "both",
        p.getAs<mlir::StringAttr>("kind").getValue() == "token_partition_planar",
        p.getAs<mlir::IntegerAttr>("broadcast_row_repeat") ? p.getAs<mlir::IntegerAttr>("broadcast_row_repeat").getInt() : 0,
        p.getAs<mlir::IntegerAttr>("broadcast_head_base") ? p.getAs<mlir::IntegerAttr>("broadcast_head_base").getInt() : 0,
        p.getAs<mlir::IntegerAttr>("broadcast_head_stride") ? p.getAs<mlir::IntegerAttr>("broadcast_head_stride").getInt() : 1,
        analysis::decodePlanarRead(p),
        p.getAs<mlir::IntegerAttr>("broadcast_tail_start") ? p.getAs<mlir::IntegerAttr>("broadcast_tail_start").getInt() : 0,
        p.getAs<mlir::IntegerAttr>("instruction_count") ? p.getAs<mlir::IntegerAttr>("instruction_count").getInt() : 0};
}

#include "PlanarAccessEmitter.hpp"
#include "NativeHeadMatmul.hpp"
#include "VectorFusionEmitter.hpp"
#include "ScaledMatvecEmitter.hpp"
#include "ResidentVectorStream.hpp"
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
#include "VxmColumnEmitter.hpp"
#endif
#include "PackedRowScaleEmitter.hpp"

#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
// Check the same quantization and single-use boundaries during Kernel
// planning and when replaying the physical Stream independently.
template <class Op>
bool isColumnGateProduct(llvm::ArrayRef<Op> ops) {
    if (ops.size()!=2)
        return false;
    auto head=ops.front(), tail=ops.back();
    auto func=head->template getParentOfType<mlir::func::FuncOp>();
    return func && func->template hasAttrOfType<mlir::UnitAttr>("ftlpu.column_swiglu") &&
        head.getKind()=="silu" && head.getUseImmediate() && head.getLhs()==head.getRhs() &&
        !head.getReduce() && head.getResult().hasOneUse() && tail.getLhs()==head.getResult() &&
        tail.getKind()=="multiply" && !tail.getUseImmediate() && !tail.getReduce() &&
        head.getLhs().getType()==tail.getResult().getType() && tail.getRhs().getType()==head.getLhs().getType() &&
        head.getResult().getType()==head.getLhs().getType() && head.getLhs().getType().getElementType().isBF16();
}
#endif

// One streamed head followed by immediate operations. Keep multi-use values
// and quantizing edges as boundaries. This plan also determines SRAM lifetimes:
// a head operand remains live until the entire chain has drained.
llvm::SmallVector<int64_t> chainColumns(llvm::ArrayRef<kernel::VectorAluOp> ops,
                                      bool packed)
{
    const auto columnFor = [](kernel::VectorAluOp op, int64_t first) {
        const auto kind = op.getKind();
        const int64_t residue = kind == "exp" ? 1
            : kind == "reciprocal" || kind == "rsqrt" || kind == "log" ? 3 : -1;
        while (residue >= 0 && first % 4 != residue) ++first;
        return first;
    };
    auto head = ops.front();
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
    if (packed && head->getParentOfType<mlir::func::FuncOp>()->hasAttrOfType<mlir::UnitAttr>("ftlpu.column_rows")) {
        llvm::SmallVector<int64_t> cols;
        for (auto stage:ops)
            cols.push_back(columnFor(stage,cols.empty()?0:cols.back()+1));
        return cols;
    }
    if (packed && isColumnGateProduct(ops))
        return {0,1};
#endif
    if (packed && ops.size()==2 && head->getParentOfType<mlir::func::FuncOp>()->hasAttr("ftlpu.resident_narrow_product") &&
        head.getKind()=="cast" && head.getResult().getType().getElementType().isBF16() &&
        kernel::VectorAluOp(ops[1]).getKind()=="multiply" && kernel::VectorAluOp(ops[1]).getLhs()==head.getResult() && head.getResult().hasOneUse())
        return {0,1};
    if(packed && ops.size()>=2 && (matchScaleAdd(head,ops[1]) || matchAddScale(head,ops[1]) || matchSquareSum(head,ops[1]) || matchProductSum(head,ops[1])))
        return {0,1};
    if(packed)if(auto fold=matchPointwiseFold(ops);!fold.columns.empty())return fold.columns;
    if(ops.size()>=2 && kernel::isNativeMatmulAdd(head,ops[1]))
        return ops.size()>=3 && kernel::isNativeMatmulCast(ops[1],ops[2])?
            llvm::SmallVector<int64_t>{0,1,2}:llvm::SmallVector<int64_t>{0,1};
    const auto function=head->getParentOfType<mlir::func::FuncOp>();
    const bool fixed = function->hasAttr("ftlpu.vector_bf16_spill") || function->hasAttr("ftlpu.vector_fixed_ports");
    const auto tokenPolicy=head->getParentOfType<mlir::ModuleOp>()->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_bf16_token_halves");
    const bool fixedPointwise=fixed && head->hasAttr("ftlpu.vector_require_fp32") && !head.getReduce();
    const bool originalChain=fixed && ((tokenPolicy && tokenPolicy.getValue()) || fixedPointwise);
    const auto fp32Policy=head->getParentOfType<mlir::ModuleOp>()->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_fp32_ingress");
    const bool fixedPorts=fixed || head->hasAttr("ftlpu.vector_scalar_fixed_io") || (fp32Policy && fp32Policy.getValue()) ||
        head->hasAttr("ftlpu.vector_require_fp32");
    llvm::SmallVector<int64_t> columns{columnFor(head,
        fixedPorts && !head.getUseImmediate() && head.getLhs()==head.getRhs()?1:0)};
    if (head.getKind()=="cumsum_rows" || head.getKind()=="causal_exp_difference" || head.getKind()=="weighted_gram" || (head.getKind()=="unit_lower_solve" || head.getKind()=="unit_lower_solve_blocked") || head.getKind()=="head_scale" || head.getKind()=="unit_lower_inverse" || head.getKind()=="head_matmul") return columns;
    while (packed && !head.getReduce() && columns.size() < ops.size()) {
        auto prior = ops[columns.size() - 1];
        auto next = ops[columns.size()];
        const int64_t column = columnFor(next, columns.back() + 1);
        if (column >= (fixed ? 8 : 7) || next.getReduce() || next.getKind()=="cumsum_rows" || next.getKind()=="causal_exp_difference" || (next.getKind()=="weighted_gram" || next.getKind()=="cross_gram") || (next.getKind()=="unit_lower_solve" || next.getKind()=="unit_lower_solve_blocked") || next.getKind()=="head_scale" || next.getKind()=="unit_lower_inverse" || next.getKind()=="head_matmul"
            || (!next.getUseImmediate() && !(originalChain && next.getRhs()==head.getLhs()))
            || next.getLhs() != prior.getResult()
            || !prior.getResult().getType().getElementType().isF32()
            || !llvm::all_of(prior.getResult().getUsers(), [&](auto *user) {
                   return user == next.getOperation();
               })) break;
        columns.push_back(column);
    }
    return columns;
}

#include "ResidentActivationEmitter.hpp"

mlir::LogicalResult lowerOne(mlir::IRRewriter& r, stream::VxmOp op,
    const target::LPUTargetModel& target, Storage lhsStorage,
    Storage rhsStorage, Storage outStorage, bool packed,
    llvm::ArrayRef<stream::VxmOp> chain)
{
    if(op.getKind()=="head_matmul") {
        if(chain.size()!=1)
            return op.emitError("head_matmul epilogue requires a separate NVX1 region");
        return emitNativeHeadMatmul(r,op,target);
    }
    const bool squareSum=chain.size()==2 && matchSquareSum(op,chain[1]);
    const bool residentSquare=op->getParentOfType<mlir::func::FuncOp>()->hasAttr("ftlpu.resident_square_sum");
    if (residentSquare) {
        auto stream=op->getParentOfType<mlir::ModuleOp>()->getAttrOfType<mlir::BoolAttr>("ftlpu.vxm_output_each");
        if (!squareSum || !packed || !stream || !stream.getValue() ||
            !op.getLhs().getType().getElementType().isBF16() ||
            op.getLhs().getType().getDimSize(1)!=target.memory().bytes_per_word)
            return op.emitError("expected a packed resident BF16 square and FP32 row sum");
    }
    const auto lhsType = op.getLhs().getType();
    const auto rhsType = op.getRhs().getType();
    auto tail = chain.back();
    const auto outType = tail.getResult().getType();
    const int64_t wordElements = target.memory().bytes_per_word;
    const int64_t packedColumns = (lhsType.getDimSize(1) + wordElements - 1) / wordElements;
    const bool update=packedUpdate(op->getParentOfType<mlir::func::FuncOp>());
    const bool rowCoefficient=update && rhsType.getDimSize(1)==1;
    const int64_t storageWords = packed ? lhsType.getDimSize(0) * packedColumns : lhsType.getNumElements();
    if (storageWords > target.memory().sram_depth_rows)
        return op.emitError("vector scalar-broadcast storage exceeds SRAM; tile the vector before lowering");
    r.setInsertionPoint(op);
    const auto bind = [&](mlir::Value value, mlir::RankedTensorType type,
                          int64_t index, llvm::StringRef access,
                          Storage storage) {
        mlir::OperationState state(op.getLoc(), BindingOp::getOperationName());
        if (value) state.addOperands(value);
        state.addTypes(type);
        state.addAttributes({
            r.getNamedAttr("index", r.getI64IntegerAttr(index)),
            r.getNamedAttr("access", r.getStringAttr(access)),
            r.getNamedAttr("role", r.getStringAttr(access == "input" ? "activation" : "result")),
            r.getNamedAttr("name", r.getStringAttr("vector_alu")),
            r.getNamedAttr("bytes", r.getI64IntegerAttr(type.getNumElements()
                * (type.getElementType().isF32() ? 4 : 2))),
            r.getNamedAttr("placement", [&] {
                const bool wordPacked=packed && !(rowCoefficient && value==op.getRhs());
                mlir::NamedAttrList a(placement(r, type, storage.slice, storage.both ? "both" : storage.west ? "west" : "east", storage.bank, wordPacked, wordElements));
                a.set("base_row", r.getI64IntegerAttr(storage.base));
                if(storage.broadcastTailStart)
                    a.set("instruction_count",r.getI64IntegerAttr(storage.physicalRows));
                else if(storage.broadcastRowRepeat)
                    a.set("instruction_count",r.getI64IntegerAttr(storage.broadcastHeadBase+
                        (type.getDimSize(0)/storage.broadcastRowRepeat-1)*storage.broadcastHeadStride+1));
                if(storage.tokenPartition) a.set("kind",r.getStringAttr("token_partition_planar"));
                return a.getDictionary(r.getContext());
            }()),
        });
        return llvm::cast<BindingOp>(r.create(state));
    };
    const auto bindInput = [&](mlir::Value value, mlir::RankedTensorType type, Storage storage) {
        const auto argument = llvm::dyn_cast<mlir::BlockArgument>(value);
        if (!argument) return;
        for (auto binding : op->getBlock()->getOps<BindingOp>())
            if (binding.getAccess() == "input" && binding->getNumOperands() == 1
                && binding->getOperand(0) == value) return;
        bind(value, type, argument.getArgNumber(), "input", storage);
    };
    bindInput(op.getLhs(), lhsType, lhsStorage);
    if (op.getRhs() != op.getLhs())
        bindInput(op.getRhs(), rhsType, rhsStorage);
    const bool narrowProduct = chain.size()==2 && op.getKind()=="cast" && tail.getKind()=="multiply" &&
        tail.getLhs()==op.getResult() && !tail.getUseImmediate() && !tail.getReduce() &&
        op->getParentOfType<mlir::func::FuncOp>()->hasAttr("ftlpu.resident_narrow_product");
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
    if (op->getParentOfType<mlir::func::FuncOp>()->hasAttrOfType<mlir::UnitAttr>("ftlpu.column_rows")) {
        if(!packed || packedColumns!=1) return op.emitError("NVX2 row geometry");
        bool products=op->getParentOfType<mlir::func::FuncOp>()->hasAttr("ftlpu.column_products");
        if(products || op->getParentOfType<mlir::func::FuncOp>()->hasAttrOfType<mlir::UnitAttr>("ftlpu.column_adds")) {
            for(auto stage:chain.drop_front()) {
                for(auto [port,v]:llvm::enumerate(stage->getOperands())) {
                    if(!llvm::isa<mlir::BlockArgument>(v))continue;
                    auto plan=stage->getAttrOfType<mlir::DictionaryAttr>(
                        port?"ftlpu.vector_rhs_placement":"ftlpu.vector_lhs_placement");
                    if(!plan)return stage.emitError("missing column input placement");
                    bindInput(v,llvm::cast<mlir::RankedTensorType>(v.getType()),storageOf(plan));
                }
            }
        }
        if(mlir::failed(emitColumnRows(r,chain,target,lhsStorage,rhsStorage,outStorage)))
            return mlir::failure();
        auto result=bind({},outType,0,"output",outStorage);
        r.replaceOp(tail,result.getValue());
        for(int64_t i=int64_t(chain.size())-2;i>=0;--i) r.eraseOp(chain[i]);
        return mlir::success();
    }
#endif
    if (op->getParentOfType<mlir::func::FuncOp>()->hasAttr("ftlpu.column_swiglu")) {
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
        if (!packed || packedColumns!=1 || !isColumnGateProduct(chain))
            return op.emitError("expected one BF16 SiLU with a single BF16 multiply consumer");
        rhsStorage=storageOf(tail->getAttrOfType<mlir::DictionaryAttr>("ftlpu.vector_rhs_placement"));
        bindInput(tail.getRhs(),tail.getRhs().getType(),rhsStorage);
        if(mlir::failed(emitColumnGateProduct(r,op,target,lhsStorage,rhsStorage,outStorage)))
            return mlir::failure();
        auto result=bind({},outType,0,"output",outStorage);
        r.replaceOp(tail,result.getValue());
        r.eraseOp(op);
        return mlir::success();
#else
        return op.emitError("VXM column target required");
#endif
    }
    if (narrowProduct) {
        rhsStorage=storageOf(tail->getAttrOfType<mlir::DictionaryAttr>("ftlpu.vector_rhs_placement"));
        bindInput(tail.getRhs(),tail.getRhs().getType(),rhsStorage);
    }
    auto module=op->getParentOfType<mlir::ModuleOp>();
    auto streaming=module->getAttrOfType<mlir::BoolAttr>("ftlpu.vxm_output_each");
    if (streaming && streaming.getValue()) {
        auto rne=module->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_bf16_rne_spill");
        if ((!packed && lhsType.getDimSize(1)!=1) ||
            (outType.getElementType().isBF16() && (!rne || rne.getValue())))
            return op.emitError("resident vector stream needs word-aligned rows and explicit truncating BF16 spills");
        if (mlir::failed(emitResidentVectorStream(r,chain,target,lhsStorage,rhsStorage,outStorage,packedColumns,residentSquare)))
            return mlir::failure();
        auto result=bind({},outType,0,"output",outStorage);
        // A retained projected add stores only the first quarter in its
        // primary home. The other quarters stay on the three scratch ports
        // validated by emitResidentVectorStream. Keep the column stride M.
        auto function=op->getParentOfType<mlir::func::FuncOp>();
        const int64_t rows=outType.getDimSize(0);
        if(rows>wordElements && packed && packedColumns==2 && outStorage.both &&
           outType==lhsType && outType==rhsType && outType.getElementType().isF32() &&
           outType.getDimSize(1)==2*wordElements && chain.size()==1 && op.getKind()=="add" &&
           function->hasAttr("ftlpu.keep_row_chain_output") &&
           function->hasAttr("ftlpu.projected_row_rhs")) {
            auto plan=tail->getAttrOfType<mlir::DictionaryAttr>("ftlpu.vector_result_placement");
            auto count=plan.getAs<mlir::IntegerAttr>("instruction_count");
            if(count && count.getInt()!=2*rows) {
                auto ports=function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
                mlir::NamedAttrList physical(result.getPlacement());
                physical.set("instruction_count",r.getI64IntegerAttr(rows+rows/4));
                if(!target::NativeProjectionTiming::supportsLongSweep(target,rows) ||
                   !ports || ports.size()!=9 || physical.getDictionary(r.getContext())!=plan)
                    return op.emitError("invalid retained FP32 quarter output placement");
                result->setAttr("placement",plan);
            }
        }
        r.replaceOp(tail,result.getValue());
        for(int64_t i=int64_t(chain.size())-2;i>=0;--i) r.eraseOp(chain[i]);
        return mlir::success();
    }
    const bool residentSilu = op.getKind()=="silu" && lhsType.getElementType().isBF16() && outType.getElementType().isF32();
    const bool residentCast = op.getKind()=="cast" && lhsType.getElementType().isF32() && outType.getElementType().isBF16();
    const bool residentProduct = op.getKind()=="multiply" && !op.getUseImmediate() && lhsType==rhsType &&
        lhsType.getElementType().isBF16() && outType==lhsType;
    const bool pairedOperands = packed && lhsStorage.both &&
        (!(residentProduct || narrowProduct) || rhsStorage.both) &&
        !lhsStorage.tokenPartition && !rhsStorage.tokenPartition && !outStorage.tokenPartition;
    if (target.throughput().native_vxm_activations && (residentSilu || narrowProduct) && !pairedOperands)
        return op.emitError("resident VXM activation requires paired planar input words");
    if (target.throughput().native_vxm_activations && pairedOperands &&
        (chain.size()==1 || narrowProduct) && !op.getReduce() && (residentSilu || residentCast || residentProduct)) {
        if (mlir::failed(emitResidentActivation(r,op,target,lhsStorage,rhsStorage,outStorage,packedColumns,narrowProduct)))
            return mlir::failure();
        auto result = bind({},outType,0,"output",outStorage);
        r.replaceOp(tail,result.getValue());
        if (narrowProduct) r.eraseOp(op);
        return mlir::success();
    }
    return op.emitOpError("no NVX1 frame for this operand layout; replan using mirrored planar words");
}
} // namespace

llvm::SmallVector<int64_t> vectorIssueColumns(llvm::ArrayRef<kernel::VectorAluOp> ops,bool packed) {
    return chainColumns(ops,packed);
}

template<class Ops> static mlir::LogicalResult verifyVectorPorts(const Ops &ops,
                                             const target::LPUTargetModel &target) {
    for (auto op : ops) {
        const auto packed = op->template getAttrOfType<mlir::BoolAttr>("ftlpu.vector_packed");
        if (!packed) return op.emitError("incomplete vector memory plan: missing packing policy");
        for (const auto name : {"ftlpu.vector_lhs_placement", "ftlpu.vector_rhs_placement", "ftlpu.vector_result_placement"}) {
            const auto p = op->template getAttrOfType<mlir::DictionaryAttr>(name);
            if (!p) return op.emitError("incomplete vector memory plan");
            const auto ids = p.template getAs<mlir::ArrayAttr>("slices");
            const auto bank = p.template getAs<mlir::IntegerAttr>("bank");
            const auto base = p.template getAs<mlir::IntegerAttr>("base_row");
            const auto count = p.template getAs<mlir::IntegerAttr>("instruction_count");
            const auto hemi = p.template getAs<mlir::StringAttr>("hemisphere");
            if (!ids || ids.empty() || !bank || !base || !count || !hemi ||
                (hemi.getValue() != "east" && hemi.getValue() != "west" && hemi.getValue() != "both") ||
                bank.getInt() < 0 || bank.getInt() >= target.memory().banks_per_slice ||
                base.getInt() < 0 || count.getInt() <= 0 ||
                base.getInt() + count.getInt() > target.memory().sram_depth_rows)
                return op.emitError("invalid vector memory plan bounds");
            int64_t prior = -1;
            for (auto id : ids) {
                const auto slice = llvm::dyn_cast<mlir::IntegerAttr>(id);
                if (!slice)
                    return op.emitError("vector memory plan slice must be an integer");
                if (slice.getInt() < 0 || slice.getInt() >= target.memory().slices_per_hemisphere)
                    return op.emitError("vector memory plan slice is outside the target hemisphere: ")
                        << slice.getInt() << " not in [0, "
                        << target.memory().slices_per_hemisphere << ") in " << name;
                if (prior >= 0 && slice.getInt() != prior + 1)
                    return op.emitError("vector memory plan requires consecutive byte-plane slices");
                prior = slice.getInt();
            }
        }
    }
    return mlir::success();
}

mlir::LogicalResult planVectorAluMemory(mlir::func::FuncOp function,
    const target::LPUTargetModel& target, bool graphPrototypes)
{
    if (mlir::failed(planScaledMatvecMemory(function,target,graphPrototypes))) return mlir::failure();
    llvm::SmallVector<kernel::VectorAluOp> ops;
    function.walk([&](kernel::VectorAluOp op) { ops.push_back(op); });
    if (ops.empty()) return planNativeVectorWorkspaces(function,target);
    plan::recordVectorCaptureArguments(function,ops);
    // A graph-level plan is authoritative; repeated lowering must not reset it.
    if (llvm::any_of(ops, [](auto op) { return op->hasAttr("ftlpu.vector_result_placement"); })) {
        return verifyVectorPorts(ops,target);
    }
    mlir::IRRewriter r(function.getContext());
    const bool update=packedUpdate(function);
    const bool timeReduction=llvm::any_of(ops, [](auto op){return reduceAlongRows(op);});
    auto layout=function->getAttrOfType<mlir::StringAttr>("ftlpu.vector_operand_layout");
    if (!layout || (layout.getValue()!="channel_words" && layout.getValue()!="broadcast_elements"))
        return function.emitError("VXM allocation requires a selected operand layout from Kernel -> Plan");
    const bool packed=layout.getValue()=="channel_words";
    // Quantize only existing spill boundaries, not values kept inside an ALU
    // chain. A fixed BF16 input port must consume an actual RNE output rather
    // than silently dropping the low planes of a stored FP32 intermediate.
    const auto rneSpills = function->getParentOfType<mlir::ModuleOp>()
        ->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_bf16_rne_spill");
    auto chainPlan=function->getAttrOfType<mlir::ArrayAttr>("ftlpu.vector_chain_geometry");
    if (chainPlan) {
        if (chainPlan.size()!=ops.size()) return function.emitError("missing VXM chain stage");
        size_t remaining = 0;
        size_t index = 0;
        for (auto [stage,chosen]:llvm::zip(ops,chainPlan)) {
            auto descriptor = llvm::dyn_cast<mlir::DictionaryAttr>(chosen);
            auto columns = descriptor ? descriptor.getAs<mlir::DenseI64ArrayAttr>("columns") : mlir::DenseI64ArrayAttr{};
            auto round = descriptor ? descriptor.getAs<mlir::BoolAttr>("round_bf16") : mlir::BoolAttr{};
            if (!columns || !round || (remaining ? !columns.empty() : columns.empty()) ||
                size_t(columns.size()) > ops.size() - index)
                return stage.emitError("invalid bound VXM chain descriptor");
            if (!remaining) remaining = columns.size();
            --remaining;
            ++index;
            if (round.getValue()) {
                auto type=stage.getResult().getType();
                stage.getResult().setType(mlir::RankedTensorType::get(type.getShape(),r.getBF16Type()));
            }
            stage->setAttr("ftlpu.vector_issue_columns",columns);
            if (descriptor.get("fixed_scalar_io"))
                stage->setAttr("ftlpu.vector_scalar_fixed_io",r.getUnitAttr());
        }
    } else if (function->hasAttr("ftlpu.vector_bf16_spill") && rneSpills && rneSpills.getValue()) {
        for (std::size_t first=0; first<ops.size();) {
            const auto columns=chainColumns(llvm::ArrayRef(ops).drop_front(first),packed);
            auto value=ops[first+columns.size()-1].getResult();
            const bool returned=llvm::any_of(value.getUsers(),[](auto *user) {
                return llvm::isa<mlir::func::ReturnOp>(user);
            });
            auto type=llvm::cast<mlir::RankedTensorType>(value.getType());
            if (!returned && type.getElementType().isF32() &&
                !value.getDefiningOp()->hasAttr("ftlpu.vector_require_fp32"))
                value.setType(mlir::RankedTensorType::get(type.getShape(),r.getBF16Type()));
            first+=columns.size();
        }
    }
    // Liveness and register-only results must use the same chain boundaries
    // that the emitter reads. An intermediate at a saved boundary needs MEM.
    auto groupSize = [&](size_t first) -> size_t {
        if (!chainPlan) return chainColumns(llvm::ArrayRef(ops).drop_front(first), packed).size();
        return ops[first]->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.vector_issue_columns").size();
    };
    llvm::DenseMap<mlir::Value, Storage> storage;
    llvm::DenseMap<mlir::Value, int64_t> lastUse;
    for (auto [index, op] : llvm::enumerate(ops)) {
        lastUse[op.getLhs()] = index;
        if (!op.getUseImmediate()) lastUse[op.getRhs()] = index;
    }
    for (std::size_t first = 0; first < ops.size();) {
        const auto count = groupSize(first);
        const int64_t end = first + count - 1;
        for (auto value : {ops[first].getLhs(), ops[first].getRhs()})
            lastUse[value] = std::max(lastUse.lookup(value), end);
        first = end + 1;
    }
    function.walk([&](mlir::func::ReturnOp ret) {
        for (auto value : ret.getOperands()) lastUse[value] = ops.size();
    });
    int64_t inputSlot = 0;
    for (auto op : ops)
        for (auto value : {op.getLhs(), op.getRhs()}) {
            if (!llvm::isa<mlir::BlockArgument>(value) || storage.contains(value)) continue;
            // A fifth argument of a normalized affine chain or ordered sum
            // has its own bank and its own pair of input streams. The
            // normal scratch search below excludes that occupied bank.
            const bool fifth=inputSlot==4 && packed && target.memory().banks_per_slice>1 &&
                (function->hasAttrOfType<mlir::UnitAttr>("ftlpu.channel_affine") ||
                 function->hasAttrOfType<mlir::UnitAttr>("ftlpu.column_adds")) &&
                function->hasAttrOfType<mlir::UnitAttr>("ftlpu.column_rows") &&
                function.getNumArguments()==5 && value==function.getArgument(4);
            if (inputSlot >= 4 && !fifth)
                return op.emitError("vector graph currently supports at most four external inputs");
            storage[value] = ops.size() == 1
                ? Storage{inputSlot == 0 ? 0 : 8, 0, false}
                : fifth ? Storage{0,1,true} : Storage{4 * inputSlot, 0, true};
            ++inputSlot;
        }
    auto previousResult=function->getAttrOfType<mlir::IntegerAttr>("ftlpu.previous_vector_result");
    if (previousResult) {
        const auto id=previousResult.getInt();
        if (id<0 || uint64_t(id)>=function.getNumArguments() || !packed ||
            !storage.contains(function.getArgument(id)) || ops.size()<2)
            return function.emitError("unsupported cross-task vector ingress");
        storage[function.getArgument(id)]={planar_graph_scratch_slice(target),0,true};
    }
    struct Live { int64_t slot; int64_t end; };
    const int64_t slotsPerBank = (target.memory().slices_per_hemisphere - 16) / 4;
    llvm::SmallVector<Storage> scratchSlots;
    // Preserve the roomy-target ordering, then use unoccupied ingress banks.
    // Reserve actual inputs, not all banks in the entire 16-slice prefix.
    for (int64_t bank = 0; bank < target.memory().banks_per_slice; ++bank)
        for (int64_t slot = 0; slot < slotsPerBank; ++slot)
            scratchSlots.push_back({16 + slot * 4, bank, true});
    for (int64_t bank = 0; bank < target.memory().banks_per_slice; ++bank)
        for (int64_t slice = 0; slice < std::min<int64_t>(16, target.memory().slices_per_hemisphere); slice += 4) {
            const bool occupied = llvm::any_of(storage, [&](const auto& entry) {
                const auto& input = entry.second;
                return input.bank == bank && slice < input.slice + 4 && input.slice < slice + 4;
            });
            if (!occupied) scratchSlots.push_back({slice, bank, true});
        }
    // Concurrent DMA/producer queues are unavailable in every bank, even
    // when a private vector scratch value would occupy different SRAM rows.
    if(auto excluded=function->getAttrOfType<mlir::ArrayAttr>("ftlpu.vector_excluded_mem_slices")) {
        llvm::SmallVector<int64_t> ids;
        for(auto value:excluded) {
            auto id=llvm::dyn_cast<mlir::IntegerAttr>(value);
            if(!id || id.getInt()<0 || id.getInt()>=target.memory().slices_per_hemisphere)
                return function.emitError("invalid excluded vector MEM slice");
            ids.push_back(id.getInt());
        }
        llvm::erase_if(scratchSlots,[&](const Storage &st) {
            return llvm::any_of(ids,[&](int64_t id){return st.slice<=id && id<st.slice+4;});
        });
    }
    if (previousResult) {
        const auto src=storage.lookup(function.getArgument(previousResult.getInt()));
        llvm::erase_if(scratchSlots,[&](const Storage& s) {
            return s.bank==src.bank && s.slice<src.slice+4 && src.slice<s.slice+4;
        });
    }
    const int64_t capacity = scratchSlots.size();
    if (!capacity) return function.emitError("no vector graph scratch slice groups");
    // The ordinary ALU chain only writes its tail to MEM. Under pressure,
    // do not charge SRAM slots for values carried by its Previous connection.
    // Keep the existing placement when it fits, so larger targets retain
    // their validated addresses. Specialized multi-output fusions are not
    // treated as register-only chains here.
    llvm::SmallVector<bool> registerOnly(ops.size(),false);
    for(std::size_t first=0;first<ops.size();) {
        const auto count=groupSize(first);
        const auto chain=llvm::ArrayRef(ops).slice(first,count);
        const bool ordinary=llvm::all_of(chain,[](auto op) {
            const auto kind=op.getKind();
            return !op.getReduce() && (kind=="add" || kind=="subtract" || kind=="multiply" ||
                kind=="negate" || kind=="max" || kind=="min" || kind=="exp" || kind=="log" ||
                kind=="reciprocal" || kind=="rsqrt" || kind=="bypass" || kind=="cast");
        });
        if(ordinary)for(std::size_t i=0;i+1<chain.size();++i) {
            auto stage=chain[i];
            registerOnly[first+i]=llvm::all_of(stage.getResult().getUsers(),[&](auto *user) {
                return llvm::any_of(chain,[&](auto candidate){return candidate.getOperation()==user;});
            });
        }
        first+=chain.size();
    }
    llvm::SmallVector<Storage> outputs;
    const auto allocateOutputs=[&](bool compact) {
        auto homes=storage;
        llvm::SmallVector<Live> live;
        outputs.clear();
        for(auto [index,op]:llvm::enumerate(ops)) {
            llvm::erase_if(live,[&](const Live &item){return item.end<static_cast<int64_t>(index);});
            if(compact && registerOnly[index]) {
                // A shape-compatible descriptor is kept for IR bookkeeping;
                // the emitter does not issue a read or write for this value.
                outputs.push_back(homes.lookup(op.getLhs()));
            } else {
                int64_t slot=0;
                for(;slot<capacity;++slot)
                    if(llvm::none_of(live,[&](const Live &item){return item.slot==slot;}))break;
                if(slot==capacity)return false;
                outputs.push_back(ops.size()==1?Storage{planar_graph_scratch_slice(target),0,true}:scratchSlots[slot]);
                live.push_back({slot,lastUse.lookup(op.getResult())});
            }
            homes[op.getResult()]=outputs.back();
        }
        return true;
    };
    bool compact=false;
    if(!allocateOutputs(false)) {
        compact=true;
        if(!allocateOutputs(true))return function.emitError("vector graph live values exceed MEM capacity after register-chain allocation");
        function->setAttr("ftlpu.vector_register_temporaries",r.getUnitAttr());
    }
    const bool requireFp32 = llvm::any_of(ops, [](auto alu) {
        return alu->hasAttr("ftlpu.vector_require_fp32");
    });
    auto chosenPorts=function->getAttrOfType<mlir::DictionaryAttr>("ftlpu.vector_port_geometry");
    const auto plan = [&](mlir::Value value, Storage st, llvm::StringRef role) {
        if (chosenPorts) {
            auto geometry=chosenPorts.getAs<mlir::DictionaryAttr>(role);
            const int64_t planes=geometry.getAs<mlir::IntegerAttr>("word_planes").getInt();
            llvm::SmallVector<int64_t> ids;
            for (int64_t i=0;i<planes;++i) ids.push_back(st.slice+i);
            return tensor::bindPlanarWordPort(r,geometry,ids,st.bank,0);
        }
        const auto ingress=function->getParentOfType<mlir::ModuleOp>()->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_fp32_ingress");
        const bool fixedScalar = !packed && (requireFp32 || (ingress && ingress.getValue()));
        const auto type=llvm::cast<mlir::RankedTensorType>(value.getType());
        const bool wordPacked=packed && !(update && type.getDimSize(1)==1);
        return placement(r, type,
            st.slice, (fixedScalar || update || timeReduction || function->hasAttr("ftlpu.vector_bf16_spill") ||
                function->hasAttr("ftlpu.vector_fixed_ports")) ? "both" : st.west ? "west" : "east", st.bank, wordPacked, target.memory().bytes_per_word);
    };
    for (auto [index, op] : llvm::enumerate(ops)) {
        if (chainPlan) chosenPorts=llvm::cast<mlir::DictionaryAttr>(chainPlan[index]).getAs<mlir::DictionaryAttr>("ports");
        if (auto geometry=op->getAttrOfType<mlir::DictionaryAttr>("ftlpu.mxm_k_tile_geometry"))
            chosenPorts=geometry;
        if (!storage.contains(op.getLhs()) || !storage.contains(op.getRhs()))
            return op.emitError("vector graph operand has no storage plan");
        const Storage output = outputs[index];
        if(compact && registerOnly[index])op->setAttr("ftlpu.vector_register_result",r.getUnitAttr());
        op->setAttr("ftlpu.vector_lhs_placement", plan(op.getLhs(), storage.lookup(op.getLhs()),"ftlpu.vector_lhs_placement"));
        op->setAttr("ftlpu.vector_rhs_placement", plan(op.getRhs(), storage.lookup(op.getRhs()),"ftlpu.vector_rhs_placement"));
        op->setAttr("ftlpu.vector_result_placement", plan(op.getResult(), output,"ftlpu.vector_result_placement"));
        if(!chosenPorts && (op.getKind()=="head_last_row_scale_transpose" || op.getKind()=="head_cross_product")) {
            for(auto name:{"ftlpu.vector_lhs_placement","ftlpu.vector_rhs_placement","ftlpu.vector_result_placement"}) {
                mlir::NamedAttrList p(op->getAttrOfType<mlir::DictionaryAttr>(name));
                p.set("hemisphere",r.getStringAttr("both"));
                if(op.getKind()=="head_cross_product")
                    p.set("kind",r.getStringAttr(llvm::StringRef(name)=="ftlpu.vector_rhs_placement"?"token_partition_east_first_planar":"token_partition_planar"));
                if(op.getKind()=="head_cross_product" && llvm::StringRef(name)=="ftlpu.vector_result_placement")
                    p.set("instruction_count",r.getI64IntegerAttr(op.getResult().getType().getNumElements()/64));
                op->setAttr(name,p.getDictionary(r.getContext()));
            }
        }
        if(op.getKind()=="gram_row_scale" || op.getKind()=="head_mask" || op.getKind()=="weighted_gram" || op.getKind()=="cross_gram" ||
           (op.getKind()=="multiply" && op.getLhs().getDefiningOp<kernel::VectorAluOp>() &&
            op.getLhs().getDefiningOp<kernel::VectorAluOp>().getKind()=="cross_gram")) {
            mlir::NamedAttrList result(op->getAttrOfType<mlir::DictionaryAttr>("ftlpu.vector_result_placement"));
            // Return native head groups [even heads, odd heads]. Logical
            // consumers can express the interleave as a tensor view rather
            // than requiring a physical output archive.
            result.set("kind",r.getStringAttr("token_partition_east_first_planar"));
            op->setAttr("ftlpu.vector_result_placement",result.getDictionary(r.getContext()));
            if(op.getKind()=="weighted_gram" && !op.getRhs().getType().getElementType().isBF16()) {
                auto table=mlir::RankedTensorType::get({1024,32},r.getBF16Type());
                op->setAttr("weighted_gram.r_table",placement(r,table,48,"both",0,true,32));
            }
        }
        if(op.getKind()=="gram_row_scale") {
            op->setAttr("gram_scale.heads",placement(r,mlir::RankedTensorType::get({op.getLhs().getType().getDimSize(0),32},r.getF32Type()),28,"both",0,true,32));
            op->setAttr("gram_scale.masked",placement(r,mlir::RankedTensorType::get({op.getLhs().getType().getDimSize(0),32},r.getF32Type()),24,"both",1,true,32));
            op->setAttr("gram_scale.broadcast",placement(r,mlir::RankedTensorType::get({op.getLhs().getType().getDimSize(0),32},r.getF32Type()),24,"both",0,true,32));
        }
        const auto bindScratch=[&](llvm::StringRef role,mlir::RankedTensorType type,int64_t slice,int64_t bank) {
            if (!chosenPorts) return placement(r,type,slice,"both",bank,true,32);
            auto geometry=chosenPorts.getAs<mlir::DictionaryAttr>(role);
            if (!geometry) throw std::runtime_error("missing planned workspace "+role.str());
            const auto planes=geometry.getAs<mlir::IntegerAttr>("word_planes").getInt();
            llvm::SmallVector<int64_t> ids;
            for (int64_t i=0;i<planes;++i) ids.push_back(slice+i);
            return tensor::bindPlanarWordPort(r,geometry,ids,bank,0);
        };
        if((op.getKind()=="unit_lower_solve" || op.getKind()=="unit_lower_solve_blocked") || op.getKind()=="head_scale") {
            const bool solve=(op.getKind()=="unit_lower_solve" || op.getKind()=="unit_lower_solve_blocked");
            auto table=mlir::RankedTensorType::get({32,32},r.getF32Type());
            // Head scaling uses bank ping-pong near the SR midpoint, keeping
            // local and bridged byte planes close enough for a 32-cycle II.
            int64_t coefficientSlice=24;
            const auto module=function->getParentOfType<mlir::ModuleOp>();
            // The operator requests four independent coefficient byte planes.
            // Graph policy supplies reserved page queues; no model/test branch
            // is responsible for moving this scratch when overlap is enabled.
            if(solve && module->hasAttr("ftlpu.weight_paging_policy"))
                coefficientSlice=target::GraphWeightPaging::resolve(target,module->getAttrDictionary())
                    .scratchSlice(coefficientSlice,4,target.memory().slices_per_hemisphere);
            op->setAttr("solve.coefficients",bindScratch("solve.coefficients",table,coefficientSlice,0));
            op->setAttr("solve.coefficients_alternate",bindScratch("solve.coefficients_alternate",table,coefficientSlice,1));
            if(solve) {
                if (!chosenPorts) for(auto name:{"ftlpu.vector_lhs_placement","ftlpu.vector_rhs_placement"}) {
                    mlir::NamedAttrList input(op->getAttrOfType<mlir::DictionaryAttr>(name));
                    input.set("kind",r.getStringAttr(llvm::StringRef(name)=="ftlpu.vector_lhs_placement"?"token_partition_east_first_planar":"token_partition_planar"));
                    op->setAttr(name,input.getDictionary(r.getContext()));
                }
                auto feedback=mlir::RankedTensorType::get({32,op.getRhs().getType().getDimSize(1)},r.getF32Type());
                op->setAttr("solve.feedback",bindScratch("solve.feedback",feedback,36,0));
                if(op.getKind()=="unit_lower_solve_blocked") {
                    auto tile=mlir::RankedTensorType::get({32,32},r.getBF16Type());
                    auto product=mlir::RankedTensorType::get({16,op.getRhs().getType().getDimSize(1)},r.getF32Type());
                    op->setAttr("solve_block.weight_tile",bindScratch("solve_block.weight_tile",tile,40,0));
                    op->setAttr("solve_block.product",bindScratch("solve_block.product",product,44,0));
                }
            }
            if (!chosenPorts) {
            mlir::NamedAttrList out(op->getAttrOfType<mlir::DictionaryAttr>("ftlpu.vector_result_placement"));
            out.set("kind",r.getStringAttr(solve?"token_partition_east_first_planar":"token_partition_planar"));
            op->setAttr("ftlpu.vector_result_placement",out.getDictionary(r.getContext()));
            }
        }
        // Saved BF16 MXM tile ports already describe both operands and the drain.
        // Only other native operators infer these layouts during compatibility lowering.
        const bool plannedMxmTile=op->hasAttr("ftlpu.mxm_k_tile_geometry");
        if(!plannedMxmTile && (op.getKind()=="unit_lower_inverse" || op.getKind()=="head_matmul")) {
            const bool inverse=op.getKind()=="unit_lower_inverse";
            const bool sharedWeight=!inverse && llvm::any_of(op.getRhs().getUsers(),[](mlir::Operation *user) {
                auto other=llvm::dyn_cast<kernel::VectorAluOp>(user);
                return other && other.getKind()=="head_cross_product";
            });
            if (!chosenPorts) for(auto name:{"ftlpu.vector_lhs_placement","ftlpu.vector_rhs_placement","ftlpu.vector_result_placement"}) {
                mlir::NamedAttrList p(op->getAttrOfType<mlir::DictionaryAttr>(name));
                const bool result=llvm::StringRef(name)=="ftlpu.vector_result_placement";
                p.set("kind",r.getStringAttr((sharedWeight?!result:(inverse!=result))?"token_partition_east_first_planar":"token_partition_planar"));
                // Long native K contractions keep two ordinary mirrored
                // operand matrices; the result alone is partitioned. This
                // also gives C2C the normal finite planar allocation path.
                if(!inverse && !result && op.getLhs().getType().getDimSize(1)>32)
                    p.set("kind",r.getStringAttr("fp16_pair_planar"));
                p.set("hemisphere",r.getStringAttr("both"));
                op->setAttr(name,p.getDictionary(r.getContext()));
            }
            const auto precision=op->getAttrOfType<mlir::StringAttr>("mxm_precision");
            if(inverse || !precision || precision.getValue()!="bf16") {
            auto tile=mlir::RankedTensorType::get({32,32},r.getBF16Type());
            op->setAttr("solve_mxm.weight_tile",bindScratch("solve_mxm.weight_tile",tile,40,0));
            auto residualType=mlir::RankedTensorType::get({32,32},r.getF32Type());
            op->setAttr("solve_mxm.a1",bindScratch("solve_mxm.a1",residualType,24,0));
            op->setAttr("solve_mxm.a2",bindScratch("solve_mxm.a2",residualType,24,1));
            op->setAttr("solve_mxm.b1",bindScratch("solve_mxm.b1",residualType,28,0));
            op->setAttr("solve_mxm.b2",bindScratch("solve_mxm.b2",residualType,28,1));
            op->setAttr("solve_mxm.residual_bridge",bindScratch("solve_mxm.residual_bridge",residualType,36,1));
            }
            if(inverse) {
                auto matrix=mlir::RankedTensorType::get({32,32},r.getF32Type());
                op->setAttr("solve_mxm.t0",bindScratch("solve_mxm.t0",matrix,16,0));
                op->setAttr("solve_mxm.t1",bindScratch("solve_mxm.t1",matrix,16,1));
                op->setAttr("solve_mxm.p0",bindScratch("solve_mxm.p0",matrix,20,0));
                op->setAttr("solve_mxm.p1",bindScratch("solve_mxm.p1",matrix,20,1));
            }
        }
        if(auto product=op.getLhs().getDefiningOp<kernel::VectorAluOp>(); !plannedMxmTile && kernel::isNativeMatmulAdd(product,op)) {
            // The previous FP32 partial sum remains a real input. The new
            // MXM product feeds C0 directly and therefore needs no MEM home.
            mlir::NamedAttrList prior(op->getAttrOfType<mlir::DictionaryAttr>("ftlpu.vector_rhs_placement"));
            prior.set("kind",r.getStringAttr("fp32_quad_planar"));
            prior.set("hemisphere",r.getStringAttr("both"));
            op->setAttr("ftlpu.vector_rhs_placement",prior.getDictionary(r.getContext()));
            mlir::NamedAttrList result(op->getAttrOfType<mlir::DictionaryAttr>("ftlpu.vector_result_placement"));
            result.set("kind",product->getAttrOfType<mlir::DictionaryAttr>("ftlpu.vector_result_placement").get("kind"));
            result.set("hemisphere",r.getStringAttr("both"));
            op->setAttr("ftlpu.vector_result_placement",result.getDictionary(r.getContext()));
        }
        if(auto sum=op.getLhs().getDefiningOp<kernel::VectorAluOp>(); !plannedMxmTile && sum &&
            kernel::isNativeMatmulAdd(sum.getLhs().getDefiningOp<kernel::VectorAluOp>(),sum) && kernel::isNativeMatmulCast(sum,op)) {
            mlir::NamedAttrList result(op->getAttrOfType<mlir::DictionaryAttr>("ftlpu.vector_result_placement"));
            result.set("kind",sum->getAttrOfType<mlir::DictionaryAttr>("ftlpu.vector_result_placement").get("kind"));
            result.set("hemisphere",r.getStringAttr("both"));
            op->setAttr("ftlpu.vector_result_placement",result.getDictionary(r.getContext()));
        }
        op->setAttr("ftlpu.vector_packed", r.getBoolAttr(packed));
        storage[op.getResult()] = output;
    }
    return planNativeVectorWorkspaces(function,target);
}

mlir::LogicalResult lowerVectorAluSchedules(mlir::IRRewriter& r,
    mlir::func::FuncOp function, const target::LPUTargetModel& target)
{
    llvm::SmallVector<stream::VxmOp> placed;
    function.walk([&](stream::VxmOp op) { placed.push_back(op); });
    if (mlir::failed(verifyVectorPorts(placed,target))) return mlir::failure();
    for (auto op : function.getOps<kernel::ScaledMatvecOp>())
        return op.emitOpError("scaled contraction requires a native NMX2/NVX1 plan");
    if(function->hasAttr("native_packed_update_lhs"))
        return emitNativePackedUpdate(r,function,target);
    llvm::SmallVector<stream::VxmOp> ops;
    function.walk([&](stream::VxmOp op) { ops.push_back(op); });
    for (std::size_t index = 0; index < ops.size();) {
        auto op = ops[index];
        const bool packed = op->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_packed").getValue();
        llvm::SmallVector<int64_t> columns;
        if (auto saved=op->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.vector_issue_columns")) {
            if (saved.empty() || saved.size()>ops.size()-index) return op.emitError("invalid bound VXM chain");
            columns.append(saved.asArrayRef().begin(),saved.asArrayRef().end());
        } else return op.emitOpError("missing routed VXM chain");
        const auto chain = llvm::ArrayRef(ops).slice(index, columns.size());
        const auto count = chain.size();
        auto *before = op->getPrevNode();
        if (mlir::failed(lowerOne(r, op, target,
            storageOf(op->getAttrOfType<mlir::DictionaryAttr>("ftlpu.vector_lhs_placement")),
            storageOf(op->getAttrOfType<mlir::DictionaryAttr>("ftlpu.vector_rhs_placement")),
            storageOf(chain.back()->getAttrOfType<mlir::DictionaryAttr>("ftlpu.vector_result_placement")),
            packed, chain))) return mlir::failure();
        const auto mirror = function->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_mirror");
        if (mirror && mirror.getValue()) {
            // Reflect the closed-form hardware domains, including the operand
            // references. No FU trace expansion or model-specific operation.
            const auto flip = [&](llvm::StringRef value) {
                return r.getStringAttr(value == "east" ? "west" : "east");
            };
            auto* generated = before ? before->getNextNode()
                                                 : &function.front().front();
            for (; generated; generated = generated->getNextNode()) {
                if (auto mem = llvm::dyn_cast<MemTransferOp>(generated)) {
                    mem->setAttr("hemisphere", r.getI64IntegerAttr(1 - mem.getHemisphere()));
                } else if (auto bind = llvm::dyn_cast<BindingOp>(generated)) {
                    mlir::NamedAttrList attributes(bind.getPlacement());
                    attributes.set("hemisphere", flip(bind.getPlacement()
                        .getAs<mlir::StringAttr>("hemisphere").getValue()));
                    bind->setAttr("placement", attributes.getDictionary(r.getContext()));
                    if (bind.getAccess() == "output") break;
                }
            }
        }
        auto *inserted = before ? before->getNextNode() : &function.front().front();
        for (; inserted; inserted = inserted->getNextNode()) {
            inserted->setAttr("ftlpu.schedule_stage", r.getI64IntegerAttr(index));
            if (auto binding = llvm::dyn_cast<BindingOp>(inserted))
                if (binding.getAccess() == "output") break;
        }
        index += count;
    }
    return mlir::success();
}
} // namespace ftlpu::compiler::schedule
