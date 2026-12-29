#include "ftlpu/compiler/Dialect/Plan/Analysis/resident_matmul.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/compiler/Native/matmul_plan.hpp"
#include "ftlpu/compiler/Dialect/Kernel/IR/kernel_dialect.hpp"
#include "ftlpu/compiler/Dialect/Tensor/IR/tensor_dialect.hpp"
#include "ftlpu/compiler/Analysis/memory_resource_planner.hpp"
#include "mlir/IR/Verifier.h"
#include "mlir/IR/PatternMatch.h"
#include <numeric>
#include "ftlpu/software/runtime/nmx2_page.hpp"

namespace ftlpu::compiler::tensor {
using namespace mlir;
using target::LPUTargetModel;
using namespace plan::resident;
namespace mm = ftlpu::compiler::matmul;
namespace {
// The shared allocator checks bank capacity, lifetime and queue ownership.
// Rank candidates by endpoint and group alignment; do not encode any address
// in Plan. All byte planes of one resident port must be contiguous.
struct Ports {
    const LPUTargetModel& model;
    Builder b;
    analysis::MemoryResourcePlanner allocator;
    explicit Ports(const LPUTargetModel& model,MLIRContext* ctx)
        : model(model),b(ctx),allocator({model.memory().slices_per_hemisphere,
              model.memory().banks_per_slice,model.memory().words_per_bank}) {}
    ArrayAttr allocate(StringRef name,int64_t planes,int64_t rows,int64_t preferred,
                       int64_t bank=0,bool east=false,bool weight=false) {
        const auto& mem=model.memory();
        const int64_t count=mem.slices_per_hemisphere;
        analysis::MemoryResourceRequest request;
        request.name=name.str();
        request.rows=rows;
        request.reserve_queue=true;
        for (int64_t j=0;j<count;++j) {
            const auto first=(preferred+j)%count;
            if (first<0 || first+planes>count) continue;
            if (mem.dedicated_slice_roles && (weight ? first<mem.w8a16_weight_slice_base :
                first+planes>mem.w8a16_weight_slice_base)) continue;
            std::vector<int64_t> slices(planes);
            std::iota(slices.begin(),slices.end(),first);
            request.candidates.push_back({std::move(slices),{bank},east?1u:2u,0});
        }
        auto port=allocator.allocate(request);
        if (!port) throw std::runtime_error("Plan -> Tensor requires replanning: no contiguous resident SRAM queues for "+
            name.str()+" ("+std::to_string(planes)+" planes, "+std::to_string(rows)+" words)");
        auto integer=[&](StringRef key,int64_t v){return b.getNamedAttr(key,b.getI64IntegerAttr(v));};
        auto address=b.getDictionaryAttr({integer("device",0),integer("slice",port->slices.front()),
            integer("bank",port->banks.front()),integer("word",port->base_row),integer("byte",0),
            b.getNamedAttr("hemisphere",b.getStringAttr(east?"east":"west"))});
        auto placement=b.getDictionaryAttr({b.getNamedAttr("kind",b.getStringAttr("planar")),
            b.getNamedAttr("slices",b.getDenseI64ArrayAttr(port->slices)),integer("base_row",port->base_row),
            integer("instruction_count",rows),integer("address_stride",1)});
        return b.getArrayAttr({b.getDictionaryAttr({b.getNamedAttr("address",address),
            b.getNamedAttr("placement",placement),b.getNamedAttr("role",b.getStringAttr(name)),
            integer("bytes",rows*planes*mem.bytes_per_word)})});
    }
};
} // namespace

void bindResidentMatmuls(mlir::func::FuncOp f,mlir::DictionaryAttr selected,int64_t weightBank) {
    auto model=LPUTargetModel::from_operation(f);
    if (failed(model)) throw std::runtime_error("invalid Tensor target");
    const auto stages=selected.getAs<ArrayAttr>("stages");
    const auto count=stages.size();
    const bool ffn=count==3;
    const int64_t scratch=number(selected,"scratch_rows");
    const auto& mem=model->memory();
    const int64_t weightStart=mem.dedicated_slice_roles ? mem.w8a16_weight_slice_base : 0;
    const int64_t columns=mem.dedicated_slice_roles ? weightStart : mem.slices_per_hemisphere;
    const auto stride=int64_t(hw::kMemSlicesPerGroup);
    const auto midpoint=((columns/2+stride-1)/stride)*stride;
    const auto first=cast<DictionaryAttr>(stages[0]);
    const auto last=cast<DictionaryAttr>(stages[count-1]);
    const auto m=number(first,"m");
    const auto tiles=[](int64_t n){return 1+(n-1)/mm::tile;};
    IRRewriter b(f.getContext());
    Ports ports(*model,f.getContext());
    auto input=ports.allocate("activation",2,m*tiles(number(first,"k")),columns-2);
    auto output=ports.allocate("result",flag(last,"bf16_output")?2:4,m*tiles(number(last,"n")),midpoint);
    ArrayAttr gate,up,hidden;
    NamedAttrList glue;
    if (ffn) {
        const int64_t words=scratch*tiles(number(first,"n"));
        const int64_t planes=flag(first,"bf16_output")?2:4;
        gate=ports.allocate("gate_result",planes,words,midpoint+stride);
        up=ports.allocate("up_result",planes,words,midpoint+2*stride);
        hidden=ports.allocate("swiglu_bf16",2,words,columns-4);
        glue.set("product",ports.allocate("swiglu_product",4,words,midpoint+3*stride,0,true));
        glue.set("mirror",ports.allocate("swiglu_mirror",8,1,midpoint+stride,0,true));
        glue.set("cast_zero",ports.allocate("swiglu_cast_zero",4,1,std::max<int64_t>(0,midpoint-2*stride)));
        glue.set("scratch_rows",selected.get("scratch_rows"));
        glue.set("fused",selected.get("fused"));
        glue.set("panel_batch",selected.get("panel_batch"));
        glue.set("overlap_swiglu",selected.get("overlap_swiglu"));
    }
    // Fold logical NK transposes into the binding. The host still supplies
    // the original shape and the weight packer sees the saved orientation.
    for (auto op:llvm::make_early_inc_range(f.getOps<kernel::TransposeOp>())) {
        op.getInput().setType(op.getResult().getType());
        b.replaceOp(op,op.getInput());
    }
    f.setType(b.getFunctionType(f.getBody().front().getArgumentTypes(),f.getResultTypes()));
    SmallVector<kernel::MatmulOp> products;
    for (auto op:f.getOps<kernel::MatmulOp>()) products.push_back(op);
    for (auto op:products) {
        const auto index=cast<BlockArgument>(op.getRhs()).getArgNumber()-1;
        auto stage=cast<DictionaryAttr>(stages[index]);
        const auto role=stage.getAs<StringAttr>("role").getValue();
        constexpr auto width=software::runtime::Nmx2Page::max_slices;
        const bool buffered=number(stage,"pages")>1 && flag(stage,"quantized") &&
            mem.banks_per_slice>=2 &&
            mem.slices_per_hemisphere-weightStart>=int64_t(2*width*count) &&
            software::runtime::nmx2_prefetch_routes(model->streams().c2c_streams_per_direction).size()==width;
        const auto bank=std::max<int64_t>(weightBank,0);
        auto w=ports.allocate((role+"_weight").str(),buffered?2*width:flag(stage,"quantized")?1:2,
            number(stage,"page_rows"),weightStart+(buffered?2*width:2)*index,bank,false,true);
        NamedAttrList config(stage);
        if (buffered) config.set("weight_page_slices",b.getI64IntegerAttr(width));
        config.set("mxm_streams",selected.get("mxm_streams"));
        if (flag(stage,"quantized"))
            config.set("scale",ports.allocate((role+"_scale").str(),4,1,
                weightStart+(ffn?2*(count+1)+4*index:2),buffered?1-bank:0,false,true));
        config.set("unit",b.getI64IntegerAttr(mm::UnitMap{hw::kMxmsPerHemisphere,
            number(stage,"local_units")}.unit(1)));
        b.setInsertionPoint(op);
        OperationState state(op.getLoc(),tensor::MatmulTaskOp::getOperationName());
        state.addOperands(op->getOperands());
        state.addTypes(op.getResult().getType());
        for (const auto* dim:{"m","k","n"}) state.addAttribute(dim,stage.get(dim));
        state.addAttribute("lhs_allocations",index==2?hidden:input);
        state.addAttribute("rhs_allocations",w);
        state.addAttribute("result_allocations",!ffn || index==2?output:index==0?gate:up);
        state.addAttribute("config",config.getDictionary(f.getContext()));
        b.replaceOp(op,b.create(state)->getResults());
    }
    if (ffn) {
        auto swish=*f.getOps<kernel::SwishOp>().begin();
        auto multiply=*f.getOps<kernel::ElementwiseOp>().begin();
        b.setInsertionPoint(swish);
        OperationState s(swish.getLoc(),tensor::SwishTaskOp::getOperationName());
        s.addOperands(swish->getOperands()); s.addTypes(swish->getResultTypes());
        s.addAttribute("result_allocations",b.getArrayAttr({}));
        s.addAttribute("config",b.getDictionaryAttr({b.getNamedAttr("in_chain",b.getBoolAttr(true))}));
        b.replaceOp(swish,b.create(s)->getResults());
        b.setInsertionPoint(multiply);
        OperationState e(multiply.getLoc(),tensor::ElementwiseTaskOp::getOperationName());
        e.addOperands(multiply->getOperands()); e.addTypes(multiply->getResultTypes());
        e.addAttribute("kind",b.getStringAttr("multiply"));
        for (unsigned i=0;i<2;++i)
            e.addAttribute(i?"rhs_allocations":"lhs_allocations",
                multiply->getOperand(i).getDefiningOp<tensor::SwishTaskOp>()?b.getArrayAttr({}):up);
        e.addAttribute("result_allocations",hidden);
        e.addAttribute("config",glue.getDictionary(f.getContext()));
        b.replaceOp(multiply,b.create(e)->getResults());
    }
    f->setAttr("ftlpu.bound_resident_matmuls",b.getUnitAttr());
    if (failed(verify(f))) throw std::runtime_error("invalid resident Tensor graph");
}

} // namespace ftlpu::compiler::tensor
