#include "ftlpu/compiler/Dialect/Plan/Analysis/resident_matmul.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/compiler/Native/resident_ffn_schedule.hpp"
#include "ftlpu/compiler/Native/resident_matmul_ports.hpp"
#include "ftlpu/compiler/Dialect/Kernel/Analysis/ffn_graph.hpp"
#include "ftlpu/compiler/Target/native_projection.hpp"
#include "mlir/IR/Builders.h"
#include "ftlpu/c2c/axi_profile.hpp"
#include "ftlpu/compiler/Transforms/passes.hpp"

namespace ftlpu::compiler::plan {
using namespace mlir;
using target::LPUTargetModel;
namespace rt = ftlpu::software::runtime;
namespace mm = ftlpu::compiler::matmul;
namespace {
// Recognize the caller's binding contract. Every matrix in the group uses the
// same resource planner as a standalone MatMul, including padded K and N.
struct Group {
    SmallVector<kernel::MatmulOp,3> ops;
    int64_t rows;
    bool fused;
};
// Normalize both selector encodings into the same physical traversal.
// BLOCK_M is an upper bound: a West-only port must hold all live N panels
// in its own accumulator, even on a target with two hemispheres.
DictionaryAttr tritonTile(kernel::MatmulOp op, Builder &b) {
    if (auto tile=op->getAttrOfType<DictionaryAttr>("ftlpu.triton_linear_tiling"))
        return tile;
    if (auto n=op->getAttrOfType<IntegerAttr>("ftlpu.output_tile_n"))
        return b.getDictionaryAttr({
            b.getNamedAttr("block_m",op.getMAttr()),
            b.getNamedAttr("block_n",n),
            b.getNamedAttr("block_k",b.getI64IntegerAttr(mm::tile)),
            b.getNamedAttr("loop_order",b.getStringAttr("mnk")),
            b.getNamedAttr("reuse_weights",b.getBoolAttr(false))});
    return {};
}

int64_t tritonRows(DictionaryAttr tile,int64_t m,int64_t k,int64_t n) {
    using namespace resident;
    const auto bm=number(tile,"block_m"), bn=number(tile,"block_n"), bk=number(tile,"block_k");
    auto order=tile.getAs<StringAttr>("loop_order");
    if (!order || order.getValue()!="mnk" || flag(tile,"reuse_weights"))
        throw std::invalid_argument("NMX2 resident Triton projection requires mnk without cross-M weight reuse");
    if (bm<=0 || m%bm || (bn!=64 && bn!=128 && bn!=256) || n%bn ||
        (bk!=32 && bk!=64 && bk!=128) || k%bk || bn%mm::tile || bk%mm::tile)
        throw std::invalid_argument("incompatible NMX2 Triton tile geometry");
    return std::min<int64_t>(bm,hw::kMxmAccumulatorRows/(bn/mm::tile));
}
std::optional<Group> matchGroup(func::FuncOp f, const LPUTargetModel& model) {
    auto module=f->getParentOfType<ModuleOp>();
    if (!llvm::hasSingleElement(module.getBody()->getOperations()) ||
        !f.getBody().hasOneBlock() ||
        module->hasAttr("ftlpu.linear_weight_bank_reservation") ||
        module->hasAttr("ftlpu.vector_bf16_spill") ||
        (f.getNumArguments()!=2 && f.getNumArguments()!=4)) return {};
    auto ret=dyn_cast<func::ReturnOp>(f.front().getTerminator());
    if (!ret || ret.getNumOperands()!=1) return {};
    auto out=ret.getOperand(0).getDefiningOp<kernel::MatmulOp>();
    if (!out || out.getMAttr().getInt()<=0) return {};
    auto hwConfig=target::residentHardware(model);
    if (hwConfig.mxms_per_hemisphere<1 || hwConfig.mxms_per_hemisphere>hw::kMxmsPerHemisphere ||
        hwConfig.c2c_streams_per_direction<1 || hwConfig.c2c_streams_per_direction>hw::kC2cStreamsPerDirection ||
        model.abi_fingerprint()!=rt::executable_target_abi(hwConfig) ||
        model.to_attribute(f.getContext()).get("icu_memory")!=LPUTargetModel{}.to_attribute(f.getContext()).get("icu_memory"))
        return {};
    Group group{{out},out.getMAttr().getInt(),false};
    size_t expected=2;
    if (f.getNumArguments()==4) {
        // Each MEM word carries one full physical row. Mirrored inputs
        // require W16..19. Allocation checks the per-side planar queues.
        if (model.streams().streams_per_direction < 20) return {};
        auto graph=kernel::match_ffn_graph(out);
        if (!graph || graph->gate.getResult().getType()!=graph->up.getResult().getType() ||
            graph->gate.getResult().getType()!=out.getLhs().getType() ||
            graph->up.getLhs()!=f.getArgument(0)) return {};
        group.ops={graph->gate,graph->up,out};
        expected=graph->operations.size()+1;
    }
    if (group.ops.front().getLhs()!=f.getArgument(0) ||
        !group.ops.front().getLhs().getType().getElementType().isBF16()) return {};
    for (auto [i,op]:llvm::enumerate(group.ops)) {
        Value weight=op.getRhs();
        if (auto transpose=weight.getDefiningOp<kernel::TransposeOp>()) {
            if (transpose.getPermutation()!=llvm::ArrayRef<int64_t>{1,0}) return {};
            weight=transpose.getInput();
            ++expected;
        }
        auto type=op.getRhs().getType().getElementType();
        auto result=op.getResult().getType().getElementType();
        if (weight!=f.getArgument(i+1) || (!type.isBF16() && !(type.isInteger(8) && !type.isUnsignedInteger())) ||
            (!result.isBF16() && !result.isF32())) return {};
    }
    if (f.front().getOperations().size()!=expected) return {};
    if (group.ops.size()==3) {
        const auto hidden=out.getKAttr().getInt();
        if (hidden<=0 || hidden%mm::tile || group.ops.front().getK()%mm::tile)
            throw std::invalid_argument("NMX2 FFN requires tile-aligned input and hidden dimensions");
        group.rows=std::min<int64_t>(group.rows,model.memory().words_per_bank/(hidden/mm::tile));
        if (!group.rows) throw std::invalid_argument("NMX2 activation exceeds resident SRAM capacity");
    }
    return group;
}

} // namespace

// A graph export may attach a list of logical tensor files to an otherwise
// standalone W8A16 projection or FFN. Only these exact groups have the
// caller-owned ABI. Connected operators and graph-specific ports stay put.
bool hasResidentWeightInputs(func::FuncOp f) {
    if (!f->hasAttr("ftlpu.logical_inputs") || f.getOps<kernel::MatmulOp>().empty()) return false;
    auto model=LPUTargetModel::from_operation(f);
    if (failed(model)) return false;
    auto group=matchGroup(f,*model);
    if (!group) return false;
    return llvm::all_of(group->ops,[](kernel::MatmulOp op) {
        return op.getRhs().getType().getElementType().isInteger(8) &&
            !op->hasAttr("rhs_block_scales") && !op->hasAttr("ftlpu.fp8_scale_parameter");
    });
}

native::ResidentMxmPorts resident::streams(DictionaryAttr record) {
    const auto ports = record.getAs<DictionaryAttr>("mxm_streams");
    if (!ports) throw std::invalid_argument("missing resident MatMul stream groups");
    auto index = [&](StringRef key) {
        const auto value = number(ports, key);
        if (value < 0 || value >= int64_t(hw::kStreamsPerDirection))
            throw std::invalid_argument("resident MatMul stream out of range");
        return unsigned(value);
    };
    return {index("activation_e"), index("weight_e"), index("parameter_e"), index("result_w")};
}

mlir::DictionaryAttr planResidentMatmuls(mlir::func::FuncOp f, const PlanPassOptions& options) {
    if (f.getOps<kernel::MatmulOp>().empty()) return {};
    auto model=LPUTargetModel::from_operation(f);
    if (failed(model)) throw std::invalid_argument("invalid NMX2 target");
    auto group=matchGroup(f,*model);
    if (!group) return {};
    const auto depth=model->memory().words_per_bank;
    const bool ffn=group->ops.size()==3;
    Builder b(f.getContext());
    SmallVector<Attribute> tasks;
    for (auto [i,op]:llvm::enumerate(group->ops)) {
        const bool gateUp=ffn && i<2;
        const int64_t rows=gateUp ? group->rows : op.getMAttr().getInt();
        const mm::WeightLayout layout({rows,op.getKAttr().getInt(),op.getNAttr().getInt(),mm::tile});
        const bool quant=op.getRhs().getType().getElementType().isInteger(8);
        if (quant && op.getKAttr().getInt()%mm::tile)
            throw std::invalid_argument("NMX2 requires positive M,K,N and K divisible by "+std::to_string(mm::tile));
        if (op.getMAttr().getInt()>depth || layout.shape.k_tiles()>depth/(i==2?group->rows:op.getMAttr().getInt()) ||
            layout.shape.n_tiles()>depth/(gateUp?group->rows:op.getMAttr().getInt()))
            throw std::invalid_argument("NMX2 activation exceeds resident SRAM capacity");
        mm::Constraints limits;
        limits.packing=ffn ? mm::Packing::FullPanels : mm::Packing::Balanced;
        limits.consumer_rows=gateUp ? mm::swiglu_capacity(rows) : 0;
        limits.max_rows=rows;
        auto tile=tritonTile(op,b);
        if (tile) {
            if (!quant) throw std::invalid_argument("Triton W8A16 tile requires INT8 weights");
            limits.max_rows=std::min(rows,tritonRows(tile,op.getM(),op.getK(),op.getN()));
        }
        // A contiguous resident port provides one independent weight route.
        const auto plan=mm::plan(layout,{depth,depth,hw::kMxmAccumulatorRows},limits);
        NamedAttrList stage;
        if (tile) stage.set("triton_tile",tile);
        auto field=[&](StringRef k,int64_t v){stage.set(k,b.getI64IntegerAttr(v));};
        field("m",op.getMAttr().getInt()); field("k",op.getKAttr().getInt()); field("n",op.getNAttr().getInt());
        field("page_rows",plan.page_rows); field("pages",plan.page_count());
        // For long chains, overlap the back of the cold page with its front.
        // Preserve full N panels unless the existing plan owns a split-K ACC.
        // A two-page chain already has just one lookahead, avoid an extra load.
        if (quant && AxiProfile::distributed && plan.page_count() > 2) {
            const auto unit=plan.split_k ? int64_t(mm::tile) : layout.panel_rows();
            const auto prefix=plan.page_rows/(2*unit)*unit;
            if (prefix) field("dma_prefix_rows",prefix);
        }
        field("stripe_rows",plan.row_capacity); field("k_tiles_per_page",plan.k_tiles_per_page);
        field("local_units",plan.local_units);
        const auto panels=plan.page_rows/mm::tile;
        field("weight_buffers",std::min<int64_t>({2,panels,model->throughput().mxm_weight_buffers}));
        stage.set("role",b.getStringAttr(!ffn?"matmul":i==0?"gate":i==1?"up":"down"));
        stage.set("weight_layout",b.getStringAttr(op.getRhs().getDefiningOp<kernel::TransposeOp>()?"nk":"kn"));
        stage.set("rhs_scale",op.getRhsScaleAttr());
        stage.set("quantized",b.getBoolAttr(quant));
        stage.set("bf16_output",b.getBoolAttr(op.getResult().getType().getElementType().isBF16()));
        stage.set("split_k",b.getBoolAttr(plan.split_k));
        stage.set("keep_acc",b.getBoolAttr(plan.keep_acc));
        stage.set("lhs",b.getStringAttr(i==2?"swiglu_bf16":"activation"));
        stage.set("result",b.getStringAttr(gateUp?(i==0?"gate_result":"up_result"):"result"));
        tasks.push_back(stage.getDictionary(f.getContext()));
    }
    unsigned batch = 0;
    bool overlap = false;
    StringRef reason = "single resident weight route, retain FP32 accumulator across K pages";
    if (ffn) {
        using namespace resident;
        const auto gate = cast<DictionaryAttr>(tasks[0]);
        const auto up = cast<DictionaryAttr>(tasks[1]);
        const auto k = number(gate,"k");
        const auto groups = std::max<int64_t>(1, number(gate,"page_rows") / k);
        const auto rows = number(gate,"stripe_rows");
        const bool enoughStreams = model->streams().streams_per_direction >= native::ResidentMxmPorts::overlap_streams;
        if (options.ffn) {
            group->fused = *options.ffn == FfnScheduleStrategy::Fused;
            batch = group->fused ? 1 : unsigned(groups);
            reason = "explicit FFN schedule, consume Gate and Up in place, narrow once before Down";
        } else {
            const native::ResidentGateUp cost{unsigned(rows), unsigned(k/mm::tile), unsigned(groups),
                flag(gate,"quantized"), flag(up,"quantized"), flag(gate,"bf16_output"),
                model->throughput().mxm_weight_buffers > 1, enoughStreams};
            batch = cost.choose_batch();
            group->fused = batch < groups;
            reason = group->fused
                ? "overlap panel batches to hide MXM service behind the previous SwiGLU"
                : "batch all complete panels in this page to amortize activation setup";
        }
        if (!options.ffn) {
            if (auto tile=gate.getAs<DictionaryAttr>("triton_tile")) {
                batch=unsigned(std::min(groups,number(tile,"block_n")/mm::tile));
                group->fused=batch<groups;
                reason="Triton Gate/Up N tile, consume each panel batch before Down";
            }
        }
        overlap = enoughStreams && batch < groups;
        // A single K tile within a one-panel batch cannot ping-pong.
        if (batch == 1 && k == mm::tile)
            for (unsigned i=0; i<2; ++i) {
                NamedAttrList stage(cast<DictionaryAttr>(tasks[i]));
                stage.set("weight_buffers", b.getI64IntegerAttr(1));
                tasks[i] = stage.getDictionary(f.getContext());
            }
    }
    const auto ports = native::ResidentMxmPorts::choose(overlap);
    ports.verify(unsigned(model->streams().streams_per_direction), overlap);
    auto streamPlan = b.getDictionaryAttr({
        b.getNamedAttr("activation_e", b.getI64IntegerAttr(ports.activation)),
        b.getNamedAttr("weight_e", b.getI64IntegerAttr(ports.weight)),
        b.getNamedAttr("parameter_e", b.getI64IntegerAttr(ports.parameters)),
        b.getNamedAttr("result_w", b.getI64IntegerAttr(ports.result))});
    return b.getDictionaryAttr({
        b.getNamedAttr("mxm_streams", streamPlan),
        b.getNamedAttr("panel_batch",b.getI64IntegerAttr(batch)),
        b.getNamedAttr("overlap_swiglu",b.getBoolAttr(overlap)),
        b.getNamedAttr("stages",b.getArrayAttr(tasks)),
        b.getNamedAttr("scratch_rows",b.getI64IntegerAttr(group->rows)),
        b.getNamedAttr("fused",b.getBoolAttr(group->fused)),
        b.getNamedAttr("layout",b.getStringAttr("west_planar")),
        b.getNamedAttr("reason",b.getStringAttr(reason))});
}


// Verification of a serialized choice is independent of the cost model. In
// particular, a legal smaller page must survive replay even if the planner
// would now select a wider page.
LogicalResult verifyResidentMatmuls(ModuleOp module, Attribute attr) {
    using namespace resident;
    auto plan=dyn_cast<DictionaryAttr>(attr);
    Builder b(module.getContext());
    if (!plan || module->getAttr("ftlpu.plan.entry")!=b.getStringAttr("native") ||
        module->getAttr("ftlpu.plan.word_lanes")!=b.getI64IntegerAttr(mm::tile) ||
        plan.get("layout")!=b.getStringAttr("west_planar") ||
        !plan.getAs<BoolAttr>("fused") || !plan.getAs<StringAttr>("reason") ||
        plan.getAs<StringAttr>("reason").getValue().empty())
        return module.emitError("invalid resident MatMul interface");
    auto stages=plan.getAs<ArrayAttr>("stages");
    if (!stages || (stages.size()!=1 && stages.size()!=3))
        return module.emitError("resident MatMul expects a projection or Gate/Up/Down");
    const bool ffn=stages.size()==3;
    try {
        auto scratch=number(plan,"scratch_rows");
        streams(plan).verify(hw::kStreamsPerDirection, flag(plan,"overlap_swiglu"));
        const auto batch = number(plan,"panel_batch");
        if (scratch<1 || (ffn ? batch<1 : batch!=0) || (!ffn && flag(plan,"fused")) ||
            (flag(plan,"overlap_swiglu") && !flag(plan,"fused")))
            return module.emitError("invalid resident scratch or fusion choice");
        for (auto [i,item]:llvm::enumerate(stages)) {
            auto stage=dyn_cast<DictionaryAttr>(item);
            if (!stage) return module.emitError("invalid resident MatMul stage");
            const auto m=number(stage,"m"), k=number(stage,"k"), n=number(stage,"n");
            const auto page=number(stage,"page_rows"), stripe=number(stage,"stripe_rows");
            const auto split=flag(stage,"split_k"), quant=flag(stage,"quantized");
            if (stage.get("triton_tile")) {
                auto tile=stage.getAs<DictionaryAttr>("triton_tile");
                if (!quant || !tile || stripe>tritonRows(tile,m,k,n))
                    return module.emitError("invalid NMX2 Triton tile or accumulator stripe");
            }
            const auto buffers=number(stage,"weight_buffers");
            const auto orientation=stage.getAs<StringAttr>("weight_layout");
            const auto scale=stage.getAs<FloatAttr>("rhs_scale");
            const bool gateUp=ffn && i<2;
            if (stage.get("role")!=b.getStringAttr(!ffn?"matmul":i==0?"gate":i==1?"up":"down") ||
                stage.get("lhs")!=b.getStringAttr(i==2?"swiglu_bf16":"activation") ||
                stage.get("result")!=b.getStringAttr(gateUp?(i?"up_result":"gate_result"):"result") ||
                !orientation || (orientation.getValue()!="nk" && orientation.getValue()!="kn") ||
                !stage.getAs<BoolAttr>("bf16_output") || !scale || !scale.getType().isF32())
                return module.emitError("invalid resident MatMul ports or precision");
            if (!scale.getValue().isFinite() || scale.getValueAsDouble()<=0)
                return module.emitError("NMX2 requires a finite positive rhs_scale");
            if (!quant && scale.getValueAsDouble()!=1.0)
                return module.emitError("NMX2 BF16 direct weights require unit rhs_scale");
            const mm::WeightLayout layout({m,k,n,mm::tile});
            if (auto cold=stage.getAs<IntegerAttr>("dma_prefix_rows")) {
                const auto unit=split ? int64_t(mm::tile) : layout.panel_rows();
                if (!quant || !AxiProfile::distributed || unit<=0 || cold.getInt()<=0 ||
                    cold.getInt()>=page || cold.getInt()%unit || number(stage,"pages")<=2)
                    return module.emitError("invalid resident DMA prefix");
            }
            if (buffers<1 || buffers>2 || scratch>m || (!ffn && scratch!=m) || number(stage,"local_units")!=1 ||
                (quant && k%mm::tile) || page<=0 || page%mm::tile || page>layout.weight_rows() ||
                number(stage,"pages")!=1+(layout.weight_rows()-1)/page ||
                stripe<=0 || stripe>(gateUp?scratch:m) || stripe>int64_t(hw::kMxmAccumulatorRows) ||
                number(stage,"k_tiles_per_page")!=(split?page/mm::tile:layout.shape.k_tiles()) ||
                split!=(page<layout.panel_rows()) || flag(stage,"keep_acc")!=split ||
                (!split && page%layout.panel_rows()) ||
                (gateUp && !split && stripe>mm::swiglu_capacity(stripe)/(page/layout.panel_rows())))
                return module.emitError("invalid resident MatMul page or accumulator geometry");
            if (gateUp) {
                const auto groups = std::max<int64_t>(1, page / k);
                if (batch > groups || (!flag(plan,"fused") && batch != groups) ||
                    (flag(plan,"overlap_swiglu") && batch >= groups))
                    return module.emitError("invalid resident Gate/Up panel batch");
            }
            if (i) {
                auto gate=cast<DictionaryAttr>(stages[0]);
                if (m!=number(gate,"m") || (i==2 && k!=number(gate,"n")) ||
                    (i==1 && (k!=number(gate,"k") || n!=number(gate,"n") ||
                    page!=number(gate,"page_rows") || stripe!=number(gate,"stripe_rows") ||
                    stage.get("triton_tile")!=gate.get("triton_tile") ||
                    flag(stage,"bf16_output")!=flag(gate,"bf16_output"))))
                    return module.emitError("resident SwiGLU producer/consumer mismatch");
            }
        }
    } catch (const std::exception& e) { return module.emitError(e.what()); }
    return success();
}

// Kernel identity and target fingerprint are checked by bindNativeFunction.
// Here only check applicability of the saved strategy, never rerun plan().
void checkResidentKernel(func::FuncOp f, DictionaryAttr selected, const PlanPassOptions& options) {
    using namespace resident;
    auto model=LPUTargetModel::from_operation(f);
    if (failed(model)) throw std::invalid_argument("invalid NMX2 target");
    auto group=matchGroup(f,*model);
    auto tasks=selected.getAs<ArrayAttr>("stages");
    streams(selected).verify(unsigned(model->streams().streams_per_direction), flag(selected,"overlap_swiglu"));
    const bool fused = options.ffn == FfnScheduleStrategy::Fused;
    const int64_t scratch=number(selected,"scratch_rows");
    if (!group || tasks.size()!=group->ops.size() || scratch>group->rows ||
        (flag(selected,"overlap_swiglu") &&
         model->streams().streams_per_direction < native::ResidentMxmPorts::overlap_streams) ||
        (options.ffn && tasks.size()==3 &&
         (fused!=flag(selected,"fused") || (fused && number(selected,"panel_batch")!=1))))
        throw std::runtime_error("Plan -> Tensor requires replanning: incompatible resident MatMul group or schedule");
    const int64_t depth=model->memory().words_per_bank;
    Builder b(f.getContext());
    for (auto [i,op]:llvm::enumerate(group->ops)) {
        auto s=cast<DictionaryAttr>(tasks[i]);
        if (s.get("triton_tile")!=tritonTile(op,b))
            throw std::runtime_error("Plan -> Tensor requires replanning: Triton tile mismatch");
        const auto m=number(s,"m"), k=number(s,"k"), n=number(s,"n");
        const auto layout=s.getAs<StringAttr>("weight_layout").getValue();
        const mm::Shape shape{m,k,n,mm::tile};
        if (number(s,"weight_buffers")>model->throughput().mxm_weight_buffers ||
            m!=op.getMAttr().getInt() || n!=op.getNAttr().getInt() || k!=op.getKAttr().getInt() ||
            (layout=="nk")!=bool(op.getRhs().getDefiningOp<kernel::TransposeOp>()) ||
            flag(s,"quantized")!=op.getRhs().getType().getElementType().isInteger(8) ||
            flag(s,"bf16_output")!=op.getResult().getType().getElementType().isBF16() ||
            s.get("rhs_scale")!=op.getRhsScaleAttr() || number(s,"page_rows")>depth ||
            shape.k_tiles()>depth/(i==2?scratch:m) ||
            shape.n_tiles()>depth/(tasks.size()==3 && i<2?scratch:m))
            throw std::runtime_error("Plan -> Tensor requires replanning: incompatible resident MatMul precision, shape or SRAM");
    }
}
} // namespace ftlpu::compiler::plan
