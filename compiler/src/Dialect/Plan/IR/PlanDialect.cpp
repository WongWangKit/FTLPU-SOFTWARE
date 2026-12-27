#include "ftlpu/compiler/Dialect/Plan/IR/plan_dialect.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/reader_layout.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/fp8_weight_pages.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/flash_tile_resources.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/dense_attention_resources.hpp"

#if FTLPU_HAS_NMX2_PROJECTION
#include "ftlpu/compiler/Dialect/Plan/Analysis/resident_matmul.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/moe_matmul.hpp"
#endif
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/MathExtras.h"
#include <array>
#include <cstdlib>
#include <map>
#include <tuple>

using namespace mlir;

#include "ftlpu/compiler/Dialect/Plan/IR/PlanOpsDialect.cpp.inc"
#define GET_OP_CLASSES
#include "ftlpu/compiler/Dialect/Plan/IR/PlanOps.cpp.inc"

namespace ftlpu::compiler::plan {
void PlanDialect::initialize() {
    addOperations<
#define GET_OP_LIST
#include "ftlpu/compiler/Dialect/Plan/IR/PlanOps.cpp.inc"
    >();
}

// Placement is selected by the consumer of this dialect. Check nested view
// and port attributes too, so a concrete address cannot enter via a dictionary.
static bool containsPlacement(Attribute attr) {
    if (auto dict = dyn_cast<DictionaryAttr>(attr)) {
        return llvm::any_of(dict, containsPhysicalPlacement);
    } else if (auto list = dyn_cast<ArrayAttr>(attr)) {
        return llvm::any_of(list, containsPlacement);
    }
    return false;
}

bool containsPhysicalPlacement(NamedAttribute field) {
    return llvm::StringSwitch<bool>(field.getName().getValue())
               .Case("slice", true).Case("slices", true).Case("bank", true)
               .Case("base_row", true).Case("address", true)
               .Default(false) || containsPlacement(field.getValue());
}

LogicalResult PlanRegionOp::verify() {
    if ((*this)->hasAttr("residual_channel_tile") || (*this)->hasAttr("residual_lane_axis")) {
        auto width=(*this)->getAttrOfType<IntegerAttr>("residual_channel_tile");
        auto axis=(*this)->getAttrOfType<StringAttr>("residual_lane_axis");
        if (!axis || (axis.getValue()!="channel" && axis.getValue()!="token") ||
            !width || !width.getType().isInteger(64) || width.getInt()<=0 ||
            getMembers().size()!=1 || getStrategy()!="connected")
            return emitOpError("expected a positive i64 residual channel tile on one connected Kernel operation");
    }
    if ((*this)->hasAttr("fp8_weight_pages") &&
        (!validFp8PageShape((*this)->getAttrOfType<DictionaryAttr>("fp8_weight_pages")) || getMembers().size()!=1))
        return emitOpError("invalid FP8 weight and scale page domain");
    if (getIdAttr().getInt() < 0 || getMembers().empty() ||
        (getStrategy() != "connected" && getStrategy() != "operator" &&
         getStrategy() != "attention" && getStrategy() != "ffn"))
        return emitOpError("requires a group ID, implementation strategy and Kernel members");
    if (getStrategy() == "operator" && getMembers().size() != 1)
        return emitOpError("an operator region requires exactly one Kernel operation");
    if (llvm::any_of(getMembers(), [](int64_t id) { return id < 0; }) ||
        containsPlacement((*this)->getAttrDictionary()))
        return emitOpError("requires symbolic nonnegative member IDs");
    return success();
}

LogicalResult PlanBufferOp::verify() {
    if (auto scope=(*this)->getAttr("scope"))
        if (scope!=StringAttr::get(getContext(),"kernel_ssa"))
            return emitOpError("unrecognized symbolic buffer scope");
    if (getProducer().empty() || getOutputAttr().getInt() < 0 || getLayout().empty() ||
        getHemisphere().empty() || !getBuffer().getType().hasStaticShape())
        return emitOpError("requires a named result, static region, layout and hemisphere policy");
    if (containsPlacement((*this)->getAttrDictionary()))
        return emitOpError("contains a concrete MEM placement");
    if (auto attr=(*this)->getAttr("c2c_ingress")) {
        auto shape=dyn_cast<DictionaryAttr>(attr);
        if (!shape || shape.get("layout")!=getLayoutAttr() || shape.get("hemisphere")!=getHemisphereAttr() ||
            (getLayout()!="fp16_pair_planar" && getLayout()!="fp16_scalar_broadcast_planar" &&
             getLayout()!="token_partition_east_first_planar" && getLayout()!="fp32_quad_planar") ||
            (getHemisphere()!="east" && getHemisphere()!="west" && getHemisphere()!="both"))
            return emitOpError("invalid C2C ingress layout or ownership");
        auto pairs=shape.getAs<IntegerAttr>("word_groups"), rows=shape.getAs<IntegerAttr>("rows_per_group");
        if (!pairs || (pairs.getInt()!=1 && pairs.getInt()!=2) || !rows || rows.getInt()<1 ||
            (getLayout()=="fp32_quad_planar" ? (!getBuffer().getType().getElementType().isF32() ||
             pairs.getInt()!=1) : !getBuffer().getType().getElementType().isBF16()))
            return emitOpError("C2C ingress requires matching word geometry, precision and positive rows");
        if (getLayout()=="fp16_scalar_broadcast_planar" &&
            (pairs.getInt()!=1 || rows.getInt()!=getBuffer().getType().getNumElements()))
            return emitOpError("scalar BF16 ingress requires one physical word per logical element");
    }
    for (auto field:{"rotary_source_word","normalization_source_word"}) if (auto attr=(*this)->getAttr(field)) {
        auto word=dyn_cast<IntegerAttr>(attr);
        if (!word || word.getInt()!=getOutputAttr().getInt() || getHemisphere()!="opposite_source_word" ||
            getLayout()!="fp16_pair_planar" || !getBuffer().getType().getElementType().isBF16())
            return emitOpError("word drain requires the opposite side of its source word");
    }
    if (auto ownership=(*this)->getAttr("row_ownership"))
        if (ownership!=StringAttr::get(getContext(),"opposite_local_sxm_reader") ||
            (getLayout()!="token_partition_planar" && getLayout()!="planar_words") || getHemisphere()!="both")
            return emitOpError("local normalization result requires the opposite hemisphere's token rows");
    if (auto writer=(*this)->getAttr("writer_constrained"))
        if (!llvm::isa<UnitAttr>(writer) ||
            (getHemisphere()!="both" && !((getLayout()=="fp16_pair_planar" ||
              (getLayout()=="fp16_scalar_broadcast_planar" && getBuffer().getType().getElementType().isBF16()) ||
              (getLayout()=="fp32_scalar_broadcast_planar" && getBuffer().getType().getRank()==2 &&
               getBuffer().getType().getDimSize(1)==1 && getBuffer().getType().getElementType().isF32()) ||
              (getLayout()=="fp32_quad_planar" && getBuffer().getType().getElementType().isF32())) &&
              (getHemisphere()=="east" || getHemisphere()=="west"))) ||
            (getLayout()!="fp32_quad_planar" && getLayout()!="fp16_hemisphere_pair_planar" &&
             !(getLayout()=="mxm_accumulator" && getHemisphere()=="both" &&
               getBuffer().getType().getRank()==2 && getBuffer().getType().getElementType().isF32() &&
               getBuffer().use_empty()) &&
             !(getLayout()=="fp32_hemisphere_pair_planar" && getHemisphere()=="both" &&
               getBuffer().getType().getRank()==2 && getBuffer().getType().getElementType().isF32()) &&
             getLayout()!="fp16_pair_planar" && getLayout()!="fp32_scalar_broadcast_planar" &&
             !(getLayout()=="column_partition_planar" && getHemisphere()=="both" &&
               (getBuffer().getType().getElementType().isBF16() || getBuffer().getType().getElementType().isF16())) &&
             !(getLayout()=="fp16_scalar_broadcast_planar" && getBuffer().getType().getElementType().isBF16()) &&
             !((getLayout()=="token_partition_planar" || getLayout()=="token_partition_east_first_planar") &&
               (getBuffer().getType().getElementType().isF32() || getBuffer().getType().getElementType().isBF16()))) ||
            (*this)->hasAttr("reader_constrained"))
            return emitOpError("invalid fixed native writer layout at ") << getProducer() << ": " << getLayout();
    if (auto pin=(*this)->getAttr("reader_constrained")) {
        auto required=fixedReaderLayout(*this);
        if (failed(required) || !llvm::isa<UnitAttr>(pin) || !required->has_value() ||
            getLayout()!=**required || getHemisphere()!="both")
            return emitOpError("saved writer layout does not satisfy its direct readers");
    }
    if (auto writers=(*this)->getAttr("mxm_write_ports")) {
        if (writers!=StringAttr::get(getContext(),"alternate_column_pair_banks") ||
            getLayout()!="fp32_hemisphere_pair_planar" || getHemisphere()!="both" ||
            getBuffer().use_empty())
            return emitOpError("requires an internal paired FP32 buffer for independent MXM writers");
        for (auto *user:getBuffer().getUsers()) {
            auto edge=dyn_cast<PlanHandoffOp>(user);
            if (!edge || edge.getKind()!="direct_read" ||
                edge.getView().get("kind")!=StringAttr::get(getContext(),"fp32_page_sum_pair"))
                return emitOpError("result bank striping requires a bank-aware page-sum reader on every use");
        }
    }
    return success();
}

static LogicalResult verifyWordResources(ModuleOp module, Attribute entry, bool localSide = false, bool striped = false, bool denseAttention = false) {
    auto table=dyn_cast_or_null<DictionaryAttr>(entry);
    if (!table || table.empty()) return module.emitError("expected a nonempty logical port table");
    for (auto role:table) {
        auto port=dyn_cast<DictionaryAttr>(role.getValue());
        if (!port) return module.emitError("expected logical buffer geometry for ") << role.getName();
        auto words=port.getAs<IntegerAttr>("words"), planes=port.getAs<IntegerAttr>("word_planes");
        if (auto phase=port.get("last_use_before_pv")) {
            const auto name=role.getName().getValue();
            if (!denseAttention || !isa<UnitAttr>(phase) || !lastUseBeforePv(name))
                return module.emitError("invalid dense-attention queue phase for ") << role.getName();
        }
        auto layout=port.getAs<StringAttr>("kind"), hemisphere=port.getAs<StringAttr>("hemisphere");
        if (!words || words.getInt()<=0 || !planes || (planes.getInt()!=2 && planes.getInt()!=4 && !(striped && planes.getInt()==16) &&
            !(denseAttention && (planes.getInt()==8 || planes.getInt()==16 || planes.getInt()==32))) ||
            !layout || layout.getValue().empty() || !hemisphere || (hemisphere.getValue()!="both" &&
                !(localSide && (hemisphere.getValue()=="east" || hemisphere.getValue()=="west"))))
            return module.emitError("invalid planar word geometry for ") << role.getName();
    }
    return success();
}

DictionaryAttr peerRelayContract(Builder &b) {
    return b.getDictionaryAttr({
        b.getNamedAttr("layout", b.getStringAttr("planar_byte_planes")),
        b.getNamedAttr("word_planes", b.getDenseI64ArrayAttr({1, 2, 3, 4})),
        b.getNamedAttr("cross_side_unpack", b.getStringAttr("unpack_on_source_then_copy")),
        b.getNamedAttr("unpack_excludes", b.getStringAttr("source_mem_queues")),
        b.getNamedAttr("when", b.getStringAttr("overlapping_copy_or_no_local_sr_hop")),
        b.getNamedAttr("hemisphere", b.getStringAttr("opposite_both_endpoints")),
        b.getNamedAttr("lifetime", b.getStringAttr("one_drained_tile_transfer"))});
}

LogicalResult verifySymbolicPlan(ModuleOp module) {
#if FTLPU_HAS_NMX2_PROJECTION
    if (failed(verifyMoeMatmuls(module))) return failure();
#endif
    if (auto resident=module->getAttr("ftlpu.plan.resident_matmuls")) {
#if FTLPU_HAS_NMX2_PROJECTION
        if (failed(verifyResidentMatmuls(module,resident))) return failure();
#else
        return module.emitError("resident MatMul is unavailable for this target");
#endif
    }
    if (auto relay = module->getAttr("ftlpu.plan.peer_relay")) {
        Builder b(module.getContext());
        if (relay != peerRelayContract(b))
            return module.emitError("invalid planar peer relay contract");
    }
    if (auto ports=module->getAttr("ftlpu.plan.vector_ports"); ports && failed(verifyWordResources(module,ports,true)))
        return failure();
    if (auto ports=module->getAttr("ftlpu.plan.mxm_k_tile_ports")) {
        auto stages=dyn_cast<ArrayAttr>(ports);
        if (!stages || stages.empty() || stages.size()>3) return module.emitError("invalid MXM K-tile stages");
        for (auto stage:stages)
            if (failed(verifyWordResources(module,stage))) return failure();
    }
    if (auto dense=module->getAttr("ftlpu.plan.dense_attention_resources"); dense && failed(verifyWordResources(module,dense,false,false,true)))
        return failure();
    if (auto flash=module->getAttr("ftlpu.plan.flash_resources"); flash && failed(verifyWordResources(module,flash)))
        return failure();
    if (auto field=module->getAttr("ftlpu.plan.delta_rule_resources")) {
        auto choices=dyn_cast<ArrayAttr>(field);
        if (!choices || choices.empty()) return module.emitError("expected per-GDN strategies");
        for (auto item:choices) {
            auto choice=dyn_cast<DictionaryAttr>(item);
            auto strategy=choice?choice.getAs<StringAttr>("strategy"):StringAttr{};
            if (!strategy || !choice.getAs<BoolAttr>("partition_heads") || !choice.getAs<BoolAttr>("mxm_retrieval") ||
                !choice.getAs<BoolAttr>("prefetch_next_state")) return module.emitError("invalid GDN policy");
            if (strategy.getValue()=="native_chunkwise_bf16") {
                if (failed(verifyWordResources(module,choice.get("ports"),true))) return failure();
                continue;
            }
            if (strategy.getValue()!="fixed_port_scan" && strategy.getValue()!="decode_bf16_reload")
                return module.emitError("unknown GDN strategy");
            if (failed(verifyWordResources(module,choice.get("ports")))) return failure();
        }
    }
    if (auto field=module->getAttr("ftlpu.plan.rms_resources")) {
        auto choices=dyn_cast<ArrayAttr>(field);
        if (!choices || choices.empty()) return module.emitError("expected per-RMSNorm strategies");
        for (auto item:choices) {
            auto choice=dyn_cast<DictionaryAttr>(item);
            auto strategy=choice?choice.getAs<StringAttr>("strategy"):StringAttr{};
            if (!strategy || (strategy.getValue()!="wide_planar" && strategy.getValue()!="feedback"))
                return module.emitError("invalid RMSNorm strategy");
            if (strategy.getValue()=="wide_planar" && failed(verifyWordResources(module,choice.get("ports"))))
                return failure();
        }
    }
    if (auto field=module->getAttr("ftlpu.plan.l2_resources")) {
        auto tables=dyn_cast<ArrayAttr>(field);
        if (!tables || tables.empty()) return module.emitError("expected per-L2Norm logical port tables");
        for (auto table:tables) if (failed(verifyWordResources(module,table,false,true))) return failure();
    }
    if (auto field=module->getAttr("ftlpu.plan.scaled_matvec_resources")) {
        auto tables=dyn_cast<ArrayAttr>(field);
        if (!tables || tables.empty()) return module.emitError("expected per-contraction logical port tables");
        for (auto table:tables) if (failed(verifyWordResources(module,table))) return failure();
    }
    auto lanes=module->getAttrOfType<IntegerAttr>("ftlpu.plan.word_lanes");
    if (!lanes || lanes.getInt()<=0 || containsPlacement(module->getAttrDictionary()))
        return module.emitOpError("requires symbolic storage and a positive word width");
    for (auto &op:*module.getBody()) {
        if (auto nested=dyn_cast<ModuleOp>(op)) {
            auto entry=nested->getAttrOfType<StringAttr>("ftlpu.plan.entry");
            if (!entry || entry.getValue()!="native" || !nested->hasAttr("ftlpu.plan.tile") ||
                module->hasAttr("ftlpu.plan.tile"))
                return nested.emitOpError("expected one native tile subplan");
            if (failed(verifySymbolicPlan(nested))) return failure();
        } else if (!isa<PlanRegionOp,PlanBufferOp,PlanHandoffOp>(op))
            return op.emitOpError("is not part of the symbolic graph plan");
    }
    if (failed(mlir::verify(module))) return failure();
    llvm::SmallDenseSet<int64_t> ids, members;
    for (auto region : module.getOps<PlanRegionOp>()) {
        if (!ids.insert(region.getIdAttr().getInt()).second)
            return region.emitOpError("duplicate region ID");
        for (int64_t member : region.getMembers())
            if (!members.insert(member).second)
                return region.emitOpError("Kernel operation belongs to multiple regions");
    }
    // Each edge proves only its own producer bounds. When several buffers
    // supply one operand, their destination runs must partition that operand.
    // Check the saved Plan itself, before consulting a Kernel or assigning MEM.
    struct OperandRuns {
        int64_t elements;
        SmallVector<std::pair<int64_t,int64_t>> intervals;
        PlanHandoffOp first;
    };
    std::map<std::tuple<StringRef,int64_t,int64_t>,OperandRuns> operands;
    using Pair=std::array<PlanHandoffOp,2>;
    std::map<std::pair<StringRef,int64_t>,std::map<int64_t,Pair>> sums;
    for (auto edge:module.getOps<PlanHandoffOp>()) {
        auto kind=edge.getView().getAs<StringAttr>("kind");
        if (kind && kind.getValue()=="element_runs") {
            const auto index=edge->getAttrOfType<IntegerAttr>("consumer_index");
            const auto key=std::make_tuple(edge.getConsumer(),index ? index.getInt() : -1,
                                           edge.getInputAttr().getInt());
            const auto elements=edge.getView().getAs<IntegerAttr>("elements").getInt();
            auto &operand=operands[key];
            if (!operand.first) {
                operand.first=edge;
                operand.elements=elements;
            } else if (operand.elements!=elements) {
                return edge.emitOpError("producer views disagree on consumer operand size");
            }
            auto runs=edge.getView().getAs<DenseI64ArrayAttr>("runs").asArrayRef();
            for (size_t j=0;j<runs.size();j+=4)
                operand.intervals.emplace_back(runs[j],runs[j]+runs[j+2]);
        }
        if (!kind || kind.getValue()!="fp32_page_sum_pair") continue;
        const auto index=edge->getAttrOfType<IntegerAttr>("consumer_index").getInt();
        const auto group=edge.getView().getAs<IntegerAttr>("consumer_pair").getInt();
        auto &port=sums[{edge.getConsumer(),index}][group][edge.getInputAttr().getInt()];
        if (port) return edge.emitOpError("duplicate partial-sum operand for this word pair");
        port=edge;
    }
    for (auto &[port,operand]:operands) {
        llvm::sort(operand.intervals);
        int64_t next=0;
        for (const auto &[begin,end]:operand.intervals) {
            if (begin!=next)
                return operand.first.emitOpError("gap or overlap in producer views of ")
                    << std::get<0>(port) << " input " << std::get<2>(port) << " at element " << std::min(begin,next);
            next=end;
        }
        if (next!=operand.elements)
            return operand.first.emitOpError("incomplete producer views of ")
                << std::get<0>(port) << " input " << std::get<2>(port) << " from element " << next;
    }
    for (auto &[consumer,groups]:sums) {
        int64_t expected=0;
        for (auto &[group,ports]:groups) {
            auto lhs=ports[0],rhs=ports[1];
            if (group!=expected++ || !lhs || !rhs)
                return module.emitError("missing partial-sum pair or independent operand");
            if (lhs.getView().getAs<IntegerAttr>("pair_count").getInt()!=static_cast<int64_t>(groups.size()) ||
                lhs.getView().get("pair_count")!=rhs.getView().get("pair_count") ||
                lhs.getView().get("rows")!=rhs.getView().get("rows") ||
                lhs.getPorts().get("inactive_head")!=rhs.getPorts().get("inactive_head") ||
                (lhs.getPorts().get("inactive_head") && group!=groups.rbegin()->first))
                return lhs.emitOpError("partial-sum operands disagree on their active region");
        }
    }
    return success();
}

LogicalResult verifyResolvedHandoffs(ModuleOp module) {
    size_t edges=0, buffers=0, probes=0;
    PlanHandoffOp firstEdge;
    PlanBufferOp firstBuffer;
    ModuleOp firstProbe;
    module.walk([&](PlanHandoffOp edge) {
        if (edge.getKind()=="existing_lowering" && ++edges==1) firstEdge=edge;
    });
    module.walk([&](PlanBufferOp buffer) {
        if (buffer.getLayout()=="existing_lowering" && ++buffers==1) firstBuffer=buffer;
    });
    module.walk([&](ModuleOp tile) {
        if (tile->hasAttr("ftlpu.plan.legacy_port_probe") && ++probes==1) firstProbe=tile;
    });
    if (!edges && !buffers && !probes) return success();
    if (std::getenv("FTLPU_GRAPH_PROGRESS")) {
        module.walk([&](PlanBufferOp buffer) {
            if (buffer.getLayout()=="existing_lowering")
                llvm::errs()<<"unresolved Plan buffer "<<buffer.getProducer()<<" output "
                            <<buffer.getOutputAttr().getInt()<<" "<<buffer.getBuffer().getType()<<"\n";
        });
        module.walk([&](PlanHandoffOp edge) {
            if (edge.getKind()!="existing_lowering") return;
            auto owner=edge.getBuffer().getDefiningOp<PlanBufferOp>();
            if (owner) llvm::errs()<<"unresolved Plan handoff "<<owner.getProducer()<<" ["<<owner.getLayout()
                <<"] -> "<<edge.getConsumer()<<" input "<<edge.getInputAttr().getInt()<<"\n";
        });
    }
    auto error=module.emitError("Plan still delegates ");
    error << edges << " handoffs, " << buffers << " buffer layouts and "
          << probes << " native tile port interfaces";
    if (firstEdge) {
        auto owner=firstEdge.getBuffer().getDefiningOp<PlanBufferOp>();
        error << "\nfirst unresolved handoff: " << (owner ? owner.getProducer() : StringRef("unknown"))
              << " -> " << firstEdge.getConsumer() << " input " << firstEdge.getInputAttr().getInt();
    }
    if (firstBuffer) error << "\nfirst unresolved output layout: " << firstBuffer.getProducer();
    if (firstProbe) {
        auto name=firstProbe->getAttrOfType<StringAttr>("ftlpu.plan.tile");
        error.attachNote(firstProbe.getLoc()) << "physical allocation was consulted for port geometry in "
            << (name?name.getValue():llvm::StringRef("unnamed region"));
    }
    return failure();
}

LogicalResult PlanHandoffOp::verify() {
    if (auto scope=getPorts().get("scope"))
        if (scope!=StringAttr::get(getContext(),"kernel_ssa"))
            return emitOpError("unrecognized handoff scope");
    if (!getBuffer().getDefiningOp<PlanBufferOp>() || getConsumer().empty() ||
        getInputAttr().getInt() < 0 || getReason().empty())
        return emitOpError("requires a symbolic producer buffer, consumer, port and reason");
    if (!llvm::StringSwitch<bool>(getKind())
             .Case("direct_read",true).Case("sr_forward",true).Case("copy",true)
             .Case("public_output",true).Case("external_load",true)
             .Case("region_input",true).Case("region_internal",true).Case("logical_view",true)
             .Case("existing_lowering", true).Default(false))
        return emitOpError("has an unknown handoff kind");
    if (getKind()=="logical_view" &&
        (getPorts().get("scope")!=StringAttr::get(getContext(),"kernel_ssa") ||
         getPorts().get("contract")!=StringAttr::get(getContext(),"native_channel_order")))
        return emitOpError("logical channel view requires a native channel order contract");
    auto variant=getView().getAs<StringAttr>("kind");
    if (auto field=getPorts().get("wide_scalar_pack")) {
        const auto route=dyn_cast<StringAttr>(field);
        auto owner=getBuffer().getDefiningOp<PlanBufferOp>();
        const auto contract=getPorts().getAs<StringAttr>("contract");
        if (!route || (route.getValue()!="writer_local" && route.getValue()!="writer_then_peer" &&
            route.getValue()!="writer_then_mirror") || !owner || !contract || !contract.getValue().starts_with("gather_") ||
            getKind()!="copy" || !variant || variant.getValue()!="element_runs" ||
            (owner.getHemisphere()!="east" && owner.getHemisphere()!="west") ||
            (owner.getLayout()!="fp16_scalar_broadcast_planar" && owner.getLayout()!="fp32_scalar_broadcast_planar"))
            return emitOpError("wide scalar pack requires a local scalar writer and an explicit gather");
    }
    if (auto contract=getPorts().getAs<StringAttr>("contract")) {
        if ((contract.getValue()=="gather_aligned_word" || contract.getValue()=="gather_broadcast_word") &&
            (getKind()!="copy" || !variant || variant.getValue()!="element_runs" ||
             joinedChannelWord(getBuffer().getDefiningOp<PlanBufferOp>(),getView(),"fp32_quad_planar",32)!=contract.getValue()))
            return emitOpError("word gather conflicts with its saved FP32 producer lanes");
        if (contract.getValue()=="gather_scalar_columns" || contract.getValue()=="gather_scalar_word_lanes" ||
            contract.getValue()=="gather_vector_row_words" ||
            contract.getValue()=="gather_vector_lane_broadcasts" || contract.getValue()=="read_contiguous_vector_rows") {
            auto owner=getBuffer().getDefiningOp<PlanBufferOp>();
            if (!owner || !variant || variant.getValue()!="element_runs")
                return emitOpError("vector row transfer requires saved source lanes");
            const bool direct=contract.getValue()=="read_contiguous_vector_rows";
            const bool scalar=contract.getValue()=="gather_scalar_columns" || contract.getValue()=="gather_scalar_word_lanes";
            const bool fp32=owner.getBuffer().getType().getElementType().isF32();
            const auto layout=scalar?(fp32?"fp32_scalar_broadcast_planar":"fp16_scalar_broadcast_planar"):
                                     (fp32?"fp32_quad_planar":"fp16_pair_planar");
            auto available=vectorRowTransfer(owner,getView(),layout,32);
            const bool staged=available=="read_contiguous_vector_rows" && contract.getValue()=="gather_vector_row_words";
            if (getKind()!=(direct?"direct_read":"copy") ||
                (!staged && available!=contract.getValue()) ||
                (direct && !getPorts().getAs<DenseI64ArrayAttr>("distinct_from_inputs")))
                return emitOpError("vector row transfer conflicts with its producer or reader ports");
        }
        auto name=contract.getValue();
        const int64_t port=getInputAttr().getInt();
        auto owner=getBuffer().getDefiningOp<PlanBufferOp>();
        if (name=="read_fifo_east_words" || name=="read_fifo_west_words" || name=="gather_fifo_capture_words") {
            const bool direct=name!="gather_fifo_capture_words";
            if (!owner || port!=0 || !variant || variant.getValue()!="element_runs" ||
                getKind()!=(direct?"direct_read":"copy") ||
                !owner.getBuffer().getType().getElementType().isBF16() ||
                (direct && (owner.getBuffer().getType().getRank()!=2 ||
                 (owner.getLayout()!="fp16_pair_planar" && owner.getLayout()!="fp16_hemisphere_pair_planar" &&
                  owner.getLayout()!="token_partition_planar") ||
                 (owner.getHemisphere()!="both" && owner.getHemisphere()!=(name=="read_fifo_east_words"?"east":"west")))))
                return emitOpError("FIFO capture requires BF16 source lanes on its selected side, or an explicit gather");
            if (direct && owner.getLayout()=="token_partition_planar") {
                auto sides=owner->getAttrOfType<DenseI64ArrayAttr>("packed_result_sides");
                auto module=(*this)->getParentOfType<ModuleOp>();
                auto lanes=module ? module->getAttrOfType<IntegerAttr>("ftlpu.plan.word_lanes") : IntegerAttr{};
                auto runs=getView().getAs<DenseI64ArrayAttr>("runs");
                auto type=owner.getBuffer().getType();
                if (!lanes || lanes.getInt()<=0 || !sides || sides.size()!=type.getDimSize(0) ||
                    owner.getHemisphere()!="both" || type.getDimSize(1)<=0 || type.getDimSize(1)%lanes.getInt() ||
                    !runs || runs.empty() || runs.size()%4)
                    return emitOpError("partitioned FIFO capture needs word-aligned rows and explicit row owners");
                for (size_t j=0;j<runs.size();j+=4) {
                    auto dst=runs[j],src=runs[j+1],count=runs[j+2];
                    if (dst%lanes.getInt() || src<0 || src%lanes.getInt() || count<=0 ||
                        count%lanes.getInt() || runs[j+3]!=1 || count>type.getNumElements()-src)
                        return emitOpError("partitioned FIFO capture must read complete contiguous words");
                    for (auto row=src/type.getDimSize(1);row<=(src+count-1)/type.getDimSize(1);++row)
                        if (sides[row]!=(name=="read_fifo_west_words"))
                            return emitOpError("partitioned FIFO capture reads a row on the opposite hemisphere");
                }
            }
        }
        if (name=="read_serial_vector_words" || name=="read_mirrored_matrix_words" || name=="read_mxm_weight_columns") {
            auto geometry=getPorts().getAs<DictionaryAttr>("planar_read");
            if (!geometry || getKind()!="direct_read" || !variant || variant.getValue()!="element_runs" ||
                (name=="read_mxm_weight_columns" && (port!=1 || !owner.getBuffer().getType().getElementType().isBF16())))
                return emitOpError("direct word reader requires relative planar word geometry");
            for (const auto *field:{"rows","columns","offset","row_chunk","row_stride","group_stride","column_stride"})
                if (!geometry.getAs<IntegerAttr>(field)) return emitOpError("missing planar word field ") << field;
            auto value=[&](const char *key){return geometry.getAs<IntegerAttr>(key).getInt();};
            if (value("rows")<=0 || value("columns")<=0 || value("row_chunk")<=0 ||
                value("rows")%value("row_chunk") || value("offset")<0)
                return emitOpError("invalid relative planar word domain");
        }
        if (name=="stream_transpose_words" && (getKind()!="sr_forward" || port!=0 ||
            !variant || variant.getValue()!="element_runs" || !owner.getBuffer().getType().getElementType().isBF16()))
            return emitOpError("streamed transpose requires a BF16 producer and SR forwarding to port zero");
        if (name=="gather_single_side_projection_input" &&
            (getKind()!="copy" || port!=0 || !variant || variant.getValue()!="element_runs" ||
             !owner->hasAttr("materialized_region") || owner.getLayout()!="fp16_pair_planar" ||
             (owner.getHemisphere()!="east" && owner.getHemisphere()!="west")))
            return emitOpError("dual MXM ports require a copy from a single-sided planar producer");
        if (name=="read_segmented_mxm_rhs") {
            auto rows=getPorts().getAs<IntegerAttr>("k_rows_per_head");
            auto runs=getView().getAs<DenseI64ArrayAttr>("runs");
            auto elements=getView().getAs<IntegerAttr>("elements");
            auto shape=owner.getBuffer().getType().getShape();
            if (!rows || rows.getInt()<=32 || rows.getInt()%32 || !elements ||
                elements.getInt()%64 || elements.getInt()/64!=rows.getInt() ||
                getKind()!="direct_read" || port!=1 || !variant || variant.getValue()!="element_runs" ||
                !getPorts().getAs<UnitAttr>("distinct_from_mxm_ports") || !runs || !runs.size() ||
                runs.size()%4 || shape.size()!=2 || shape[1]!=32 ||
                !owner.getBuffer().getType().getElementType().isBF16())
                return emitOpError("segmented MXM RHS requires mirrored BF16 K32 words on independent queues");
            for (int64_t at=0;at<runs.size();at+=4)
                if (!isMxmRhsRun(runs.asArrayRef().slice(at,4),32))
                    return emitOpError("segmented MXM RHS must preserve complete K32 tiles");
        }
        if (name=="gather_dense_query_iw" || name=="gather_dense_key_halves" || name=="gather_dense_value_x16") {
            const int expected=name=="gather_dense_query_iw"?0:name=="gather_dense_key_halves"?1:2;
            if (port!=expected || getKind()!="copy" || !variant || variant.getValue()!="element_runs" ||
                !owner.getBuffer().getType().getElementType().isBF16())
                return emitOpError("dense attention ingress requires BF16 source ranges on its matching port");
        }
        if (name=="read_flash_query_words" || name=="gather_flash_query_tile") {
            if (port!=0 || !variant || variant.getValue()!="element_runs" ||
                !owner.getBuffer().getType().getElementType().isBF16())
                return emitOpError("Flash Q requires BF16 relative producer ranges on port zero");
            if (name=="read_flash_query_words") {
                auto rule=getPorts().getAs<DictionaryAttr>("local_read");
                auto kind=rule?rule.getAs<StringAttr>("kind"):StringAttr{};
                bool compatible=kind && ((kind.getValue()=="alternating_channel_words" &&
                    owner.getLayout()=="fp16_hemisphere_pair_planar" && owner.getHemisphere()=="both") ||
                    (kind.getValue()=="mirrored_channel_words" && owner.getLayout()=="fp16_pair_planar" &&
                    owner.getHemisphere()=="both" && owner->hasAttr("materialized_region")) ||
                    (kind.getValue()=="rotary_result_side" && owner.getLayout()=="fp16_pair_planar" &&
                    owner.getHemisphere()=="opposite_source_word"));
                if (getKind()!="direct_read" || !compatible || !getPorts().getAs<UnitAttr>("exclude_flash_workspaces"))
                    return emitOpError("native Flash Q requires writer ownership and independent workspace queues");
            } else if (getKind()!="copy") return emitOpError("unaligned Flash Q requires a gathered tile");
        }
        if (name=="gather_flash_kv_tile" || name=="read_resident_flash_kv") {
            const bool reuse=name=="read_resident_flash_kv";
            auto from=getPorts().getAs<IntegerAttr>("resident_from");
            auto index=(*this)->getAttrOfType<IntegerAttr>("consumer_index");
            if ((port!=1 && port!=2) || !variant || variant.getValue()!="element_runs" ||
                !owner.getBuffer().getType().getElementType().isBF16() ||
                getKind()!=(reuse?"direct_read":"copy") ||
                getPorts().get("lane_axis")!=StringAttr::get(getContext(),flashKvLayout(port).laneAxis) ||
                getPorts().get("even_head_side")!=StringAttr::get(getContext(),flashKvLayout(port).evenHeadSide) ||
                (reuse ? (!index || index.getInt()<=0 || !from || from.getInt()!=index.getInt()-1)
                       : bool(getPorts().get("resident_from"))))
                return emitOpError("Flash K/V requires matching lane order, head ownership and resident predecessor");
        }
    }
    if (auto preference=getPorts().get("scale_ingress"))
        if (getKind()!="external_load" || getInputAttr().getInt()!=0 ||
            preference!=StringAttr::get(getContext(),"prefer_separate_slices"))
            return emitOpError("invalid block scale ingress preference");
    if (auto contract=getPorts().getAs<StringAttr>("contract");
        contract && contract.getValue()=="local_sxm_word_input") {
        auto replay=getPorts().getAs<BoolAttr>("requires_independent_replay");
        if (getKind()!="direct_read" || !variant || variant.getValue()!="source_word_runs" ||
            !replay || !replay.getValue())
            return emitOpError("local SXM input requires source word runs and an independent replay port");
    }
    if (auto contract=getPorts().getAs<StringAttr>("contract");
        contract && (contract.getValue()=="gather_projection_peer_words" || contract.getValue()=="read_mirrored_projection_words")) {
        auto owner=getBuffer().getDefiningOp<PlanBufferOp>();
        auto family=getPorts().getAs<IntegerAttr>("replica_family");
        auto rule=getPorts().getAs<DictionaryAttr>("local_read");
        auto kind=rule ? rule.getAs<StringAttr>("kind") : StringAttr{};
        bool validOwner=false;
        if (contract.getValue()=="read_mirrored_projection_words") {
            auto ingress=owner->getAttrOfType<DictionaryAttr>("c2c_ingress");
            if (!kind || kind.getValue()!="mirrored_channel_words" || !ingress || owner.getLayout()!="fp16_pair_planar" ||
                owner.getHemisphere()!="both" || !family || family.getInt()<0 || getKind()!="direct_read" ||
                getInputAttr().getInt()!=0 || !variant || variant.getValue()!="element_runs" || getPorts().get("peer_copy"))
                return emitOpError("mirrored MXM activation must be directly readable on both hemispheres");
        } else {
        if (kind && kind.getValue()=="alternating_channel_words")
            validOwner=owner.getLayout()=="fp16_hemisphere_pair_planar" && owner.getHemisphere()=="both";
        else if (kind && kind.getValue()=="rotary_result_side")
            validOwner=owner.getLayout()=="fp16_pair_planar" && owner.getHemisphere()=="opposite_source_word";
        else if (kind && kind.getValue()=="flash_kv_head_parity") {
            auto dim=rule.getAs<IntegerAttr>("head_dim"), group=rule.getAs<IntegerAttr>("query_heads_per_kv");
            validOwner=owner.getLayout()=="fp16_pair_planar" && owner.getHemisphere()=="both" &&
                dim && dim.getInt()>0 && group && group.getInt()>0;
        }
        if (getKind()!="copy" || getInputAttr().getInt()!=0 || !variant || variant.getValue()!="element_runs" ||
            !validOwner || !family || family.getInt()<0 ||
            getPorts().get("peer_copy")!=StringAttr::get(getContext(),"once_per_family"))
            return emitOpError("striped MXM activation requires local words and one peer replica per page family");
        }
    }
    if (variant && variant.getValue()=="element_runs") {
        auto domain=getView().getAs<IntegerAttr>("elements");
        auto runs=getView().getAs<DenseI64ArrayAttr>("runs");
        if (!domain || domain.getInt()<=0 || !runs || runs.empty() || runs.size()%4)
            return emitOpError("requires a nonempty relative element domain");
        int64_t previous=0;
        const auto size=getBuffer().getType().getNumElements();
        for (size_t j=0;j<runs.size();j+=4) {
            auto dst=runs[j],src=runs[j+1],count=runs[j+2],step=runs[j+3];
            int64_t delta,end;
            if (dst<previous || count<=0 || count>domain.getInt() || dst>domain.getInt()-count ||
                src<0 || src>=size || llvm::MulOverflow(count-1,step,delta) ||
                llvm::AddOverflow(src,delta,end) || end<0 || end>=size)
                return emitOpError("relative element run exceeds its buffer or operand");
            previous=dst+count;
        }
    } else if (variant && variant.getValue()=="fp32_page_sum_pair") {
        auto owner=getBuffer().getDefiningOp<PlanBufferOp>();
        auto ty=getBuffer().getType();
        auto module=(*this)->getParentOfType<ModuleOp>();
        auto lanes=module ? module->getAttrOfType<IntegerAttr>("ftlpu.plan.word_lanes") : IntegerAttr{};
        auto row=getView().getAs<IntegerAttr>("source_row"),col=getView().getAs<IntegerAttr>("source_column");
        auto rows=getView().getAs<IntegerAttr>("rows"),group=getView().getAs<IntegerAttr>("consumer_pair");
        auto count=getView().getAs<IntegerAttr>("pair_count");
        auto other=getPorts().getAs<IntegerAttr>("distinct_from_input");
        auto id=(*this)->getAttrOfType<IntegerAttr>("consumer_index");
        auto heads=getPorts().getAs<StringAttr>("read_heads"),out=getPorts().getAs<StringAttr>("result_heads");
        if (getKind()!="direct_read" || ty.getRank()!=2 || !ty.getElementType().isF32() ||
            owner.getLayout()!="fp32_hemisphere_pair_planar" || owner.getHemisphere()!="both" ||
            !lanes || lanes.getInt()<=0 || lanes.getInt()>ty.getDimSize(1)/2 ||
            !id || id.getInt()<0 || !row || !col || !rows || !group || !count ||
            !other || getInputAttr().getInt()>1 || other.getInt()!=1-getInputAttr().getInt() ||
            !heads || heads.getValue()!="east_and_west_local" || !out || out.getValue()!="opposite")
            return emitOpError("requires a native FP32 pair and two independent local read ports");
        int64_t pair=2*lanes.getInt();
        if (row.getInt()<0 || rows.getInt()<=0 || rows.getInt()>ty.getDimSize(0)-row.getInt() ||
            group.getInt()<0 || group.getInt()>=count.getInt() ||
            col.getInt()<0 || col.getInt()%pair || ty.getDimSize(1)%pair ||
            col.getInt()>ty.getDimSize(1)-pair)
            return emitOpError("partial-sum region exceeds its symbolic producer");
        auto inactive=getPorts().getAs<StringAttr>("inactive_head");
        auto replay=getPorts().getAs<IntegerAttr>("inactive_replays_pair");
        if (bool(inactive)!=bool(replay) || (inactive && (replay.getInt()!=0 ||
            (inactive.getValue()!="east" && inactive.getValue()!="west"))))
            return emitOpError("invalid inactive partial-sum head or replay pair");
    } else if (getKind()=="direct_read" && variant && variant.getValue()=="paired_channel_regions") {
        const auto ty=getBuffer().getType();
        auto ranges=getView().getAs<ArrayAttr>("ranges");
        if(ty.getRank()!=2 || !ranges || ranges.empty())
            return emitOpError("requires a rank-two source and nonempty paired channel regions");
        const int64_t width=ty.getDimSize(1);
        int64_t end=0;
        for(auto entry:ranges) {
            auto r=dyn_cast<DictionaryAttr>(entry);
            if(!r || !r.getAs<IntegerAttr>("begin") || !r.getAs<IntegerAttr>("count") ||
               !r.getAs<IntegerAttr>("head_width"))return emitOpError("malformed paired channel region");
            const int64_t start=r.getAs<IntegerAttr>("begin").getInt(),count=r.getAs<IntegerAttr>("count").getInt();
            const int64_t head=r.getAs<IntegerAttr>("head_width").getInt();
            if(head<=32 || head%32 || head>width/2 || count!=2*head || start<end ||
               start%count || start>width-count)return emitOpError("overlapping, unaligned or out-of-bounds paired channel region");
            end=start+count;
        }
    } else if(getKind()=="direct_read" && variant && variant.getValue()=="source_word_runs") {
        auto domain=getView().getAs<IntegerAttr>("logical_words");
        auto runs=getView().getAs<DenseI64ArrayAttr>("runs");
        const int64_t elements=getBuffer().getType().getNumElements();
        if(!domain || domain.getInt()<=0 || !runs || runs.size()==0 || runs.size()%4 ||
           elements<=0 || elements%32)return emitOpError("malformed planar source word domain");
        const int64_t words=elements/32,limit=domain.getInt();
        int64_t end=0;
        for(int64_t i=0;i<static_cast<int64_t>(runs.size());i+=4) {
            const int64_t out=runs[i],in=runs[i+1],n=runs[i+2],stride=runs[i+3];
            if(out<end || n<=0 || n>limit || out>limit-n || in<0 || in>=words ||
               (n>1 && (stride>(words-1-in)/(n-1) || stride< -(in/(n-1)))))
                return emitOpError("overlapping or out-of-bounds planar word run");
            end=out+n;
        }
    } else if (getKind() == "direct_read" && !getView().empty()) {
        for (auto key : {"rows", "columns", "offset", "row_chunk", "row_stride", "group_stride", "column_stride"})
            if (!getView().getAs<IntegerAttr>(key)) return emitOpError("incomplete affine word view");
        const auto number=[&](StringRef key){ return getView().getAs<IntegerAttr>(key).getInt(); };
        if (number("rows") <= 0 || number("columns") <= 0 || number("offset") < 0 ||
            number("row_chunk") <= 0 || number("rows") % number("row_chunk"))
            return emitOpError("invalid affine word domain");
        if (variant && variant.getValue()=="affine_word_view") {
            auto peers=getPorts().getAs<ArrayAttr>("distinct_from_inputs");
            if (!peers) return emitOpError("requires the concurrent read port set");
            llvm::SmallDenseSet<int64_t,4> seen;
            for (Attribute peer:peers) {
                auto index=dyn_cast<IntegerAttr>(peer);
                if (!index || !index.getType().isInteger(64) || index.getInt()<0 ||
                    index.getInt()==getInputAttr().getInt() || !seen.insert(index.getInt()).second)
                    return emitOpError("invalid independent read port in affine word view");
            }
            auto module=(*this)->getParentOfType<ModuleOp>();
            auto lanes=module ? module->getAttrOfType<IntegerAttr>("ftlpu.plan.word_lanes") : IntegerAttr{};
            auto shape=getBuffer().getType();
            if (!lanes || lanes.getInt()<=0 || shape.getRank()!=2 ||
                shape.getDimSize(0)<=0 || shape.getDimSize(1)<=0)
                return emitOpError("requires a nonempty planar matrix and target word width");
            int64_t words;
            if (llvm::MulOverflow(shape.getDimSize(0),1+(shape.getDimSize(1)-1)/lanes.getInt(),words))
                return emitOpError("symbolic buffer size overflows");
            int64_t lo=number("offset"), hi=lo;
            const auto axis=[&](int64_t count,int64_t stride) {
                int64_t delta;
                if (llvm::MulOverflow(count-1,stride,delta)) return false;
                auto &bound=delta<0 ? lo : hi;
                return !llvm::AddOverflow(bound,delta,bound);
            };
            if (!axis(number("rows")/number("row_chunk"),number("group_stride")) ||
                !axis(number("row_chunk"),number("row_stride")) ||
                !axis(number("columns"),number("column_stride")) || lo<0 || hi>=words)
                return emitOpError("affine read exceeds its symbolic buffer");
        }
    }
    if (containsPlacement((*this)->getAttrDictionary()))
        return emitOpError("contains a concrete MEM placement");
    return success();
}
} // namespace ftlpu::compiler::plan
