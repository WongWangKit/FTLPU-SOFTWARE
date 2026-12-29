#include "ftlpu/compiler/Dialect/Schedule/Transforms/device_task.hpp"
#include "ftlpu/compiler/Dialect/Stream/IR/stream_dialect.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/resident_matmul.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/compiler/Native/matmul_plan.hpp"
#include "ftlpu/compiler/Target/native_projection.hpp"
#include "ftlpu/compiler/Native/native_ffn.hpp"
#include "ftlpu/compiler/Dialect/Tensor/IR/tensor_dialect.hpp"
#include "ftlpu/compiler/Dialect/Kernel/Analysis/decoder_graph.hpp"
#include "ftlpu/compiler/Target/attention_program.hpp"
#include "ftlpu/compiler/Target/command_binary.hpp"
#include "ftlpu/compiler/Transforms/passes.hpp"
#include "ftlpu/software/runtime/nmx2_page.hpp"
#include "ftlpu/c2c/axi_profile.hpp"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Builders.h"

namespace ftlpu::compiler::target {
using namespace mlir;
using namespace plan::resident;
namespace rt = ftlpu::software::runtime;
namespace mm = ftlpu::compiler::matmul;
using U = uint32_t;

rt::ExecutableHardwareConfig residentHardware(const LPUTargetModel& model) {
    rt::ExecutableHardwareConfig hardware;
    hardware.mxms_per_hemisphere = model.throughput().mxms_per_hemisphere;
    hardware.c2c_streams_per_direction = model.streams().c2c_streams_per_direction;
    const auto& memory = model.external_memory();
    hardware.lpu_clock_mhz = memory.lpu_clock_mhz;
    hardware.ddr_peak_bandwidth_mbytes_per_second = memory.ddr_peak_bandwidth_mbytes_per_second;
    hardware.ddr_scheduling_efficiency_percent = memory.ddr_scheduling_efficiency_percent;
    hardware.ddr_read_latency_cycles = memory.ddr_read_latency_cycles;
    hardware.ddr_write_latency_cycles = memory.ddr_write_latency_cycles;
    hardware.ddr_read_latency_jitter_cycles = memory.ddr_read_latency_jitter_cycles;
    hardware.ddr_write_latency_jitter_cycles = memory.ddr_write_latency_jitter_cycles;
    hardware.ddr_request_queue_depth = memory.ddr_request_queue_depth;
    hardware.ddr_latency_random_seed = memory.ddr_latency_random_seed;
    return hardware;
}

namespace {
native::ProjectionPlacement placement(ArrayAttr ports) {
    auto a=cast<DictionaryAttr>(ports[0]).getAs<DictionaryAttr>("address");
    return {U(number(a,"slice")),U(number(a,"bank")),U(number(a,"word"))};
}

native::ProjectionTask decodeStage(DictionaryAttr cfg, native::ResidentMxmPorts ports, U unit) {
    native::NativeProjection p{number(cfg,"m"),number(cfg,"k"),number(cfg,"n")};
    p.streams=ports;
    if (auto tile=cfg.getAs<DictionaryAttr>("triton_tile")) {
        p.n_panels=U(number(tile,"block_n")/mm::tile);
        p.k_panels=U(number(tile,"block_k")/mm::tile);
    }
    p.int8_weight=flag(cfg,"quantized");
    p.ping_pong=number(cfg,"weight_buffers")==2;
    if (auto cold=cfg.getAs<IntegerAttr>("dma_prefix_rows"))
        p.dma_prefix_rows=U(cold.getInt());
    p.rhs_transposed=cfg.getAs<StringAttr>("weight_layout").getValue()=="nk";
    p.bf16_output=flag(cfg,"bf16_output");
    p.rhs_scale=cfg.getAs<FloatAttr>("rhs_scale").getValue().convertToFloat();
    mm::WeightLayout layout({p.m,p.k,p.n,mm::tile});
    const auto pageRows=number(cfg,"page_rows");
    const auto packing=cfg.getAs<StringAttr>("role").getValue()=="matmul"?
        mm::Packing::Balanced:mm::Packing::FullPanels;
    mm::PhysicalPlan plan{layout,number(cfg,"local_units"),mm::tile,
        pageRows/layout.panel_rows()*mm::tile,pageRows,number(cfg,"stripe_rows"),
        number(cfg,"k_tiles_per_page"),p.n,false,false,flag(cfg,"split_k"),flag(cfg,"keep_acc"),packing};
    return {p,plan,unit};
}
native::ProjectionTask decode(device::TaskView op) {
    if(!op || op.getImplementation()!="resident_mxm" || op.getInputPorts().size()!=2 ||
       op.getRoutes().size()!=1 || op.getNumOperands()!=2)
        throw std::invalid_argument("invalid resident MXM Stream region");
    auto cfg=op->getAttrOfType<DictionaryAttr>("config");
    if(!cfg || !llvm::isa<DictionaryAttr>(op.getRoutes()[0]))
        throw std::invalid_argument("invalid resident MXM route");
    auto result=decodeStage(cfg,streams(cast<DictionaryAttr>(op.getRoutes()[0])),U(number(cfg,"unit")));
    auto &p=result.spec;
    p.activation=placement(cast<ArrayAttr>(op.getInputPorts()[0]));
    auto rhs=cast<ArrayAttr>(op.getInputPorts()[1]);
    p.weight=placement(rhs);
    if (auto width=cfg.getAs<IntegerAttr>("weight_page_slices")) {
        const auto slices=cast<DictionaryAttr>(rhs[0]).getAs<DictionaryAttr>("placement")
            .getAs<DenseI64ArrayAttr>("slices");
        if (!slices || width.getInt()!=rt::Nmx2Page::max_slices ||
            slices.size()!=2*width.getInt() || result.plan.page_count()<2 || !AxiProfile::distributed)
            throw std::invalid_argument("invalid resident MatMul DMA buffers");
        for (unsigned i=0;i<slices.size();++i)
            if (slices[i]!=p.weight.slice+i)
                throw std::invalid_argument("non-contiguous resident MatMul buffers");
        p.page_slices=U(width.getInt());
        p.alternate_slice=p.weight.slice+p.page_slices;
    }
    p.result=placement(op.getOutputPorts());
    if (p.int8_weight) p.scale=placement(cfg.getAs<ArrayAttr>("scale"));
    return result;
}

rt::BinaryProgram emitResidentProgram(func::FuncOp f,rt::OperatorMap *map) {
    using Task=device::TaskView;
    auto result=cast<func::ReturnOp>(f.front().getTerminator()).getOperand(0).getDefiningOp<Task>();
    auto output=decode(result);
    if (auto product=result.getOperand(0).getDefiningOp<Task>()) {
        if(product.getImplementation()!="resident_product" || product.getNumOperands()!=2)
            throw std::invalid_argument("invalid resident product");
        auto cfg=product->getAttrOfType<DictionaryAttr>("config");
        auto first=product.getOperand(0).getDefiningOp<Task>();
        const bool lhs=first && first.getImplementation()=="resident_silu";
        auto swish=product->getOperand(lhs?0:1).getDefiningOp<Task>();
        if(!swish || swish.getImplementation()!="resident_silu" || swish.getNumOperands()!=1)
            throw std::invalid_argument("invalid resident activation");
        auto gate=decode(swish.getOperand(0).getDefiningOp<Task>());
        auto up=decode(product->getOperand(lhs?1:0).getDefiningOp<Task>());
        native::SwiGLUPorts ports{gate.spec.result,up.spec.result,output.spec.activation,
            placement(cfg.getAs<ArrayAttr>("product")),placement(cfg.getAs<ArrayAttr>("cast_zero")),
            placement(cfg.getAs<ArrayAttr>("mirror"))};
        return native::emit_ffn({gate,up,output,ports,U(number(cfg,"scratch_rows")),
            U(number(cfg,"panel_batch")),flag(cfg,"overlap_swiglu")},map);
    }
    return native::emit_projection(output,{map});
}
} // namespace

#include "NativeAttentionPlan.inc"

std::optional<rt::BinaryProgram> instantiate_resident_tasks(ModuleOp module,rt::OperatorMap *map) {
    auto functions=module.getOps<func::FuncOp>();
    if (!llvm::hasSingleElement(functions)) return {};
    auto f=*functions.begin();
    if(!f->hasAttr("ftlpu.device_schedule") && !f->hasAttr("ftlpu.device_commands"))return {};
    auto root=dyn_cast<device::TaskView>(f.front().front());
    if(!root)throw std::invalid_argument("missing native Stream region");
    auto attention=root.getImplementation()=="resident_attention" ? root.getRoutes() : ArrayAttr{};
    if (!attention && !f->hasAttr("ftlpu.bound_resident_matmuls")) return {};
    auto model=LPUTargetModel::from_operation(f);
    if (failed(model)) throw std::invalid_argument("invalid NMX2 target");
    auto program=attention ? emitAttentionProgram(f,attention,map) : emitResidentProgram(f,map);
    const auto hardware=residentHardware(*model);
    if (auto barrier=module->getAttrOfType<BoolAttr>("ftlpu.common_barrier_protocol");
        barrier && barrier.getValue()) {
        if (!program.native_blocks.empty())
            throw std::invalid_argument("common barrier cannot span paged native MatMul blocks");
        if (hardware.common_barrier_encoding_version!=1 || !hardware.common_barrier_capacity)
            throw std::invalid_argument("target does not support common barriers");
        program.common_barrier_protocol=true;
    }
    auto stamp=[&](rt::BinaryProgram& binary) {
        binary.target_name=model->name();
        binary.hardware=hardware;
        binary.target_abi=model->abi_fingerprint();
    };
    stamp(program);
    for (auto& block:program.native_blocks) stamp(block);
    if (attention && module->hasAttr("ftlpu.kv_cache_capacity"))
        emit_native_state_readback(program);
    return program;
}
} // namespace ftlpu::compiler::target
