#include "ftlpu/compiler/Native/vxm_capabilities.hpp"
#include "ftlpu/compiler/Analysis/csa2_graph.hpp"
#include "ftlpu/compiler/Analysis/native_gdn_workspace.hpp"
#include "ftlpu/compiler/Dialect/Kernel/Analysis/matmul_epilogue.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/kernel_regions.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/fp8_weight_pages.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/projection_transfer.hpp"
#include "ftlpu/compiler/Target/projection_ws_timing.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/compiler/Target/mxm_execution_strategy.hpp"
#include "llvm/ADT/SmallPtrSet.h"
#include "ftlpu/compiler/Dialect/Plan/Analysis/flash_tile_resources.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/dense_attention_resources.hpp"
#include "llvm/Support/MathExtras.h"
#include "ftlpu/compiler/Support/float_format.hpp"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/SHA256.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Builders.h"
#include "ftlpu/software/runtime/csa2_geometry.hpp"
#include <algorithm>
#include <limits>
#include <set>
#include <optional>
#include <stdexcept>

namespace ftlpu::compiler::plan {
using namespace mlir;
using Function = func::FuncOp;
namespace {
struct ProjectionPageClock {
    int64_t slotFree[2]{}, dmaFree=0, consumerFree=0, issued=0;
    int64_t exposedPages=0;
    int64_t usedRuns=0;
    int64_t nextTransfer() const { return std::max(dmaFree,slotFree[issued % 2]); }
    // Scale payload size is fixed, but each additional page also creates
    // a separate scale input. Charge one read setup for that binding. Neither
    // this nor the jitter allowance changes the physical issue schedule.
    int64_t score(const target::LPUTargetModel &model) const {
        const auto &ddr=model.external_memory();
        return consumerFree + exposedPages * ddr.ddr_read_latency_jitter_cycles +
               (usedRuns ? issued * ddr.ddr_read_latency_cycles : 0);
    }
};

// Single-M-tile estimate. Keep the clock across adjacent projections to
// account for the previous consumer and both physical weight slots.
// One ordered transport services both hemispheres. Schedule -> Command
// derives the executable release from the last issue on all weight MEM queues.
int64_t estimateProjectionPages(const target::LPUTargetModel &model,
        llvm::ArrayRef<int64_t> widths, int64_t k, bool releaseOnRead, mlir::Builder &b,
        llvm::SmallVectorImpl<mlir::Attribute> *timeline = nullptr,
        ProjectionPageClock *carry = nullptr, bool continuation = false) {
    const auto &mxm = model.throughput();
    const auto &mem = model.memory();
    const int64_t stripes = mem.w8a16_weight_slice_count;
    const int64_t kTiles = k / mxm.mxm_rows;
    // Connected graph placement uses consecutive weight slices. Their SR
    // distances determine the first IW and the final striped MEM issue.
    llvm::SmallVector<int64_t> latencies;
    for (int64_t s = 0; s < stripes; ++s) {
        auto latency = model.transport_latency(target::StreamEndpoint::Mem,
            target::StreamEndpoint::MxmWeight, target::StreamDirection::East,
            mem.w8a16_weight_slice_base + s);
        if (!latency) throw std::runtime_error("missing projection weight route");
        latencies.push_back(*latency);
    }
    const auto weightLead = *std::max_element(latencies.begin(), latencies.end());
    const auto timing = target::ProjectionWsTiming::get(model, mxm.mxm_rows, kTiles, stripes, weightLead);
    using WS = target::NativeProjectionTiming;
    const bool native = WS::fits(model);
    // Before graph allocation the activation prototype occupies the low
    // planes. Predict the allocator's first ordinary BF16 scratch pair.
    const int64_t resultSlice = WS::graphResultBase + 2 <= mem.slices_per_hemisphere
        ? WS::graphResultBase : (mem.slices_per_hemisphere >= 10 ? 8 : 0);
    int64_t lastReadEnd = 0;
    for (int64_t s = 0; s < stripes; ++s) {
        if (native) {
            // Native IW shifts columns in reverse order. Its clock origin
            // is the initial scale read from the low activation slice group.
            const auto sweep = compiler::matmul::native_weight_sweep(mxm.mxm_rows, stripes, s);
            const auto last = WS::loadOffset + sweep.first_beat +
                int64_t(sweep.rows - 1) * sweep.interval - WS::hop(mem.w8a16_weight_slice_base + s);
            const auto firstRead = WS::launch - WS::hop(0);
            lastReadEnd = std::max(lastReadEnd, last + 1 - firstRead);
            continue;
        }
        const auto first = weightLead - latencies[s] + (timing.columnLoad ? s : 0);
        lastReadEnd = std::max(lastReadEnd, first + (timing.rowsPerLoad - 1) *
            (timing.columnLoad ? stripes : 1) + 1);
    }
    const auto ingress = target::GraphWeightPaging::pageIngress(model);
    ProjectionPageClock local;
    auto &clock=carry ? *carry : local;
    auto &[slotFree,dmaFree,consumerFree,issued,exposedPages,usedRuns]=clock;
    // The single-MXM placement is known before physical scheduling. For
    // multiple local MXMs the per-unit distribution is decided later.
    const bool taskAware = native && mxm.mxms_per_hemisphere == 1;
    int64_t col=0;
    for (int64_t columns:widths) {
        const int64_t items = llvm::divideCeil(columns,mem.hemispheres * mxm.mxm_rows);
        const int64_t bytes = items * mem.hemispheres * mxm.mxm_rows * k;
        const auto transfer = estimateProjectionTransferCycles(model, bytes);
        const int64_t slot = issued % 2;
        const int64_t runs = taskAware ? items * fp8RunsPerItem(kTiles,model.throughput().mxm_rows) : 0;
        const bool restart = taskAware && usedRuns + runs > int64_t(ftlpu::kMxmProgramMaxRuns);
        const bool taskStart = taskAware && (!usedRuns || restart);
        const auto launch = target::GraphWeightPaging::graph_launch_cycles;
        // Only a fully drained page can terminate an instruction image.
        // The next invocation cannot fetch while the previous task runs.
        // Its graph launch and page ingress can overlap the new transfer.
        if (restart) {
            dmaFree = std::max(dmaFree,consumerFree);
            usedRuns = 0;
        }
        usedRuns += runs;
        const int64_t start = clock.nextTransfer();
        const int64_t ready = start + transfer;
        // Within one projection the native end already covers the drain.
        // The first page of a new projection still crosses the graph linker.
        // Native paged writes carry their own terminal drain. The linker
        // retains just the second iMEM cut allowance between projections.
        const auto boundary = !continuation && col == 0 ?
            (native ? 1 : 2) * target::GraphWeightPaging::graph_drain_cycles : 0;
        const int64_t demand = issued ? consumerFree + ingress + boundary + (restart ? launch : 0)
                                      : (taskStart ? launch + ingress : 0);
        const int64_t begin = std::max(demand, ready);
        if (ready > demand) ++exposedPages;
        const int64_t compute = items * kTiles * mxm.mxm_rows;
        const auto page = native ? WS::fp8Page(model, timing, kTiles, items, resultSlice)
            : WS::Page{timing.drainedEnd(weightLead,items),
                       (items - 1) * timing.groupPeriod + (kTiles - 1) * timing.period};
        consumerFree = begin + page.end;
        dmaFree = ready;
        slotFree[slot] = releaseOnRead && timing.pingPong
            ? begin + page.lastParameter + lastReadEnd + mxm.tile_rows : consumerFree;
        if (timeline) {
            mlir::NamedAttrList event;
            auto put = [&](llvm::StringRef key,int64_t v) { event.set(key,b.getI64IntegerAttr(v)); };
            put("first_column",col); put("columns",columns); put("relative_slot",slot);
            if (taskAware) {
                put("mxm_runs",runs); put("task_start",taskStart);
                put("task_launch_cycles",restart ? launch : 0);
                put("task_wait",taskStart ? std::max<int64_t>(0,ready-demand) : 0);
            }
            put("transfer_bytes",bytes); put("earliest_launch",start); put("ready",ready);
            put("transfer_cycles",transfer);
            put("transfer_lower_bound",projectionTransferLowerBound(model,bytes));
            put("transfer_guard_cycles",projectionTransferGuardCycles(model,bytes));
            put("page_gap_cycles",page.end - compute + ingress);
            put("consumer_demand",demand); put("wait",std::max<int64_t>(0,ready-demand));
            put("compute_cycles",compute); put("slot_reusable",slotFree[slot]); put("output_ready",consumerFree);
            timeline->push_back(event.getDictionary(b.getContext()));
        }
        col+=columns;
        ++issued;
    }
    return consumerFree;
}

// A task starts with both weight slots free. Search one complete MXM image
// and its final partial image, then rescore the assembled sequence alongside
// the uniform and edge-only candidates. For each prefix retain both the path
// that finishes earliest and the one that can start its next DMA earliest.
static llvm::SmallVector<int64_t> imagePageWidths(const target::LPUTargetModel &model,
        int64_t n,int64_t k,int64_t item,int64_t maxColumns,Builder &builder) {
    const int64_t capacity=ftlpu::kMxmProgramMaxRuns /
        fp8RunsPerItem(k/model.throughput().mxm_rows,model.throughput().mxm_rows);
    const int64_t total=n/item;
    if (capacity<=0 || total<=capacity) return {};
    struct Path {
        ProjectionPageClock clock;
        llvm::SmallVector<int64_t> widths;
    };
    struct Prefix { Path finish, transfer; };
    std::vector<Prefix> prefixes(capacity+1);
    for (int64_t end=1;end<=capacity;++end) {
        auto &dst=prefixes[end];
        auto priority=[&](const ProjectionPageClock &c,bool dma) {
            return c.score(model)-(dma ? c.consumerFree-c.nextTransfer() : 0);
        };
        for (int64_t groups=1;groups<=std::min(end,maxColumns/item);++groups) {
            const auto &prev=prefixes[end-groups];
            const int64_t width=groups*item;
            for (auto *path:{&prev.finish,&prev.transfer}) {
                if (path==&prev.transfer && prev.finish.widths==prev.transfer.widths) continue;
                auto clock=path->clock;
                estimateProjectionPages(model,{width},k,true,builder,nullptr,&clock,true);
                auto keep=[&](Path &best,bool dma) {
                    if (!best.widths.empty() && priority(best.clock,dma)<=priority(clock,dma)) return;
                    best.clock=clock;
                    best.widths=path->widths;
                    best.widths.push_back(width);
                };
                keep(dst.finish,false);
                keep(dst.transfer,true);
            }
        }
    }
    llvm::SmallVector<int64_t> result;
    for (int64_t left=total;left>0;left-=capacity)
        llvm::append_range(result,prefixes[std::min(left,capacity)].finish.widths);
    return result;
}

mlir::DictionaryAttr planFp8WeightPages(mlir::Operation *op,
        const target::LPUTargetModel &model, int64_t slotRows) {
    auto w=fp8PageWeights(op);
    if (!w) return {};
    const auto groups=op->getAttrOfType<mlir::IntegerAttr>("groups");
    const int64_t groupCount=groups?groups.getInt():1;
    const int64_t n=w.getDimSize(0)/groupCount, k=w.getDimSize(1);
    const int64_t item=model.memory().hemispheres*model.throughput().mxm_rows;
    const auto tile=model.throughput().mxm_rows;
    auto capacity=fp8PageItemCapacity(model,k,slotRows);
    int64_t reduction=k;
    if (!capacity && tile>32 && item>0) {
        // A single native panel owns the same accumulator for every K page.
        auto projection=llvm::dyn_cast<kernel::BlockFp8ProjectionOp>(op);
        if (projection && !projection.getQuantizeActivation().value_or(true) &&
            projection.getInput().getType().getDimSize(0)<=tile &&
            target::NativeProjectionTiming::fits(model)) {
            const int64_t stripes=model.attention_output_weight_slices().size();
            if (stripes<=0 || tile%stripes)
                throw std::runtime_error("invalid FP8 weight stripe geometry");
            reduction=slotRows/(tile/stripes)*tile;
            if (reduction>0 && reduction<k && fp8PageItemCapacity(model,reduction,slotRows))
                capacity=1;
        }
    }
    if (!capacity || item<=0) throw std::runtime_error("FP8 weight slot cannot hold a legal K reduction");
    const int64_t maxColumns=std::min(capacity,(n-1)/item+1)*item;
    int64_t columns=maxColumns;
    mlir::Builder b(op->getContext());
    mlir::NamedAttrList attrs;
    auto module=op->getParentOfType<mlir::ModuleOp>();
    auto policy=module->getAttrOfType<mlir::StringAttr>("ftlpu.projection_paging");
    auto input=mlir::cast<mlir::RankedTensorType>(op->getOperand(0).getType());
    if (reduction!=k) attrs.set("k_per_page",b.getI64IntegerAttr(reduction));
    // Estimate a full M tile only. Short inputs still use exact capacity planning.
    // Other traversals have different activation lifetimes or repeated reads.
    auto projection=llvm::dyn_cast<kernel::BlockFp8ProjectionOp>(op);
    if (projection && !projection.getQuantizeActivation().value_or(true) &&
        policy && (policy.getValue()=="bandwidth" || policy.getValue()=="bandwidth-local" ||
                   policy.getValue()=="bandwidth-uniform") && input.getRank()==2 &&
        input.getDimSize(0)==model.throughput().mxm_rows && reduction==k &&
        input.getElementType().isBF16() && n%item==0 &&
        target::GraphWeightPaging::resolve(model,module->getAttrDictionary()).overlap) {
        llvm::SmallVector<mlir::Attribute> candidates, scores, timeline;
        // Keep the estimator choice visible in Plan, including the bounded
        // fallback for targets too slow or too large for the two DMA probes.
        attrs.set("transfer_model", b.getStringAttr(projection_transfer::readCurve(model).shortBytes
            ? "finite_striped_dma" : "analytic"));
        int64_t best=std::numeric_limits<int64_t>::max();
        const bool edges=policy.getValue()!="bandwidth-uniform";
        llvm::SmallVector<int64_t> chosen, trial;
        auto makePages=[&](int64_t width,int64_t head,int64_t tail) {
            trial.clear();
            trial.push_back(head);
            for (int64_t remaining=n-head-tail;remaining>0;remaining-=width)
                trial.push_back(std::min(remaining,width));
            if (tail) trial.push_back(tail);
        };
        auto consider=[&](int64_t width) {
            ProjectionPageClock clock;
            const auto cycles=estimateProjectionPages(model,trial,k,edges,b,nullptr,&clock);
            const auto score=clock.score(model);
            if (score<best || (score==best && trial.size()<chosen.size())) {
                best=score; columns=width; chosen=trial;
            }
            return std::make_pair(cycles,score);
        };
        for (int64_t width=maxColumns;width>=item;width-=item) {
            makePages(width,width,0);
            const auto [cycles,score]=consider(width);
            candidates.push_back(b.getDenseI64ArrayAttr({width,cycles}));
            scores.push_back(b.getDenseI64ArrayAttr({width,score}));
        }
        // Preserve the uniform cadence for transport-bound projections
        // unless a complete-image candidate improves on it.
        llvm::SmallVector<mlir::Attribute> firstPage;
        estimateProjectionPages(model,llvm::ArrayRef<int64_t>(chosen).take_front(1),k,edges,b,&firstPage);
        auto event=mlir::cast<mlir::DictionaryAttr>(firstPage.front());
        const auto compute = event.getAs<mlir::IntegerAttr>("compute_cycles").getInt();
        const auto gap = event.getAs<mlir::IntegerAttr>("page_gap_cycles").getInt();
        const bool dmaBound = event.getAs<mlir::IntegerAttr>("transfer_cycles").getInt() > compute ||
            event.getAs<mlir::IntegerAttr>("transfer_guard_cycles").getInt() > compute + gap;
        attrs.set("page_shape_policy",b.getStringAttr(!edges ? "uniform_requested" :
            dmaBound ? "uniform_transport_limited" : "variable_edges"));
        for (int64_t width=maxColumns;edges && !dmaBound && width>=item;width-=item) {
            auto evaluate=[&](int64_t head,int64_t tail) {
                makePages(width,head,tail);
                consider(width);
            };
            // Include natural edge tiles as well as successively shorter
            // prologues/epilogues without a cubic search over tile counts.
            llvm::SmallVector<int64_t> sizes{width,item};
            if (n%width) sizes.push_back(n%width);
            for (int64_t count=width/item;count>1;) {
                count=(count+1)/2;
                sizes.push_back(count*item);
            }
            llvm::sort(sizes);
            sizes.erase(std::unique(sizes.begin(),sizes.end()),sizes.end());
            for (auto head:sizes) {
                if (head!=width) evaluate(head,0);
                for (auto tail:sizes)
                    if (tail<width && tail<=n-head) evaluate(head,tail);
            }
        }
        if (edges && target::NativeProjectionTiming::fits(model) &&
            model.throughput().mxms_per_hemisphere==1) {
            trial=imagePageWidths(model,n,k,item,maxColumns,b);
            if (!trial.empty()) {
                consider(*std::max_element(trial.begin(),trial.end()));
                if (chosen==trial)
                    attrs.set("page_shape_policy",b.getStringAttr("native_mxm_images"));
            }
        }
        estimateProjectionPages(model,chosen,k,edges,b,&timeline);
        if (edges) attrs.set("page_widths",b.getDenseI64ArrayAttr(chosen));
        attrs.set("candidate_width_cycles",b.getArrayAttr(candidates));
        attrs.set("candidate_width_scores",b.getArrayAttr(scores));
        attrs.set("estimated_pages",b.getArrayAttr(timeline));
    }
    attrs.append(llvm::ArrayRef<mlir::NamedAttribute>{
        b.getNamedAttr("groups",b.getI64IntegerAttr(groupCount)),
        b.getNamedAttr("group_columns",b.getI64IntegerAttr(n)),
        b.getNamedAttr("k",b.getI64IntegerAttr(k)),
        b.getNamedAttr("columns_per_page",b.getI64IntegerAttr(columns)),
        b.getNamedAttr("pages_per_group",b.getI64IntegerAttr(attrs.get("page_widths") ?
            mlir::cast<mlir::DenseI64ArrayAttr>(attrs.get("page_widths")).size() : (n-1)/columns+1)),
        b.getNamedAttr("weight_row_bytes",b.getI64IntegerAttr(k)),
        b.getNamedAttr("scale_row_bytes",b.getI64IntegerAttr(k/32))});
    return attrs.getDictionary(b.getContext());
}

struct Operations {
    llvm::SmallVector<Operation *> ordered;
    llvm::DenseMap<Operation *, int64_t> index;
    explicit Operations(Function f) {
        for (auto &op : f.front()) {
            index[&op] = ordered.size();
            ordered.push_back(&op);
        }
    }
};

// Hash the semantic operations with stable, function-local SSA numbering.
// Checkpoint filenames and artifact_directory belong to the execution invocation.
std::string signature(Function f) {
    // Generated page tiles identify checkpoint scales by parameter and relative
    // scale row. Binding the bytes cannot change their saved port contract.
    mlir::OwningOpRef<Function> symbolic;
    if (llvm::any_of(f.getOps<kernel::MatmulOp>(),[](auto op) {
            return op->hasAttr("ftlpu.fp8_scale_parameter") && op->hasAttr("rhs_block_scales");
        })) {
        symbolic=mlir::cast<Function>(f->clone());
        f=*symbolic;
        for (auto op:f.getOps<kernel::MatmulOp>())
            if (op->hasAttr("ftlpu.fp8_scale_parameter")) op->removeAttr("rhs_block_scales");
    }
    llvm::SHA256 hash;
    AsmState state(f, OpPrintingFlags().useLocalScope());
    std::string text;
    llvm::raw_string_ostream stream(text);
    f.getFunctionType().print(stream);
    hash.update(text);
    for (auto &op : f.front()) {
        text.clear();
        op.print(stream, state);
        hash.update(text);
    }
    return llvm::toHex(hash.final(), true);
}

void addRegion(OpBuilder &b, const Operations &ops, int64_t id,
               StringRef strategy, ArrayRef<Operation *> members) {
    llvm::SmallVector<int64_t> indices;
    for (auto *op : members) indices.push_back(ops.index.lookup(op));
    OperationState state(b.getUnknownLoc(), PlanRegionOp::getOperationName());
    state.addAttribute("id", b.getI64IntegerAttr(id));
    state.addAttribute("strategy", b.getStringAttr(strategy));
    state.addAttribute("members", b.getDenseI64ArrayAttr(indices));
    b.create(state);
}

void stamp(ModuleOp plan, Function f, StringRef entry) {
    Builder b(f.getContext());
    plan->setAttr("ftlpu.plan.entry", b.getStringAttr(entry));
    plan->setAttr("ftlpu.plan.kernel_sha256", b.getStringAttr(signature(f)));
    auto target = target::LPUTargetModel::from_operation(f);
    if (failed(target)) throw std::runtime_error("invalid Kernel target");
    plan->setAttr("ftlpu.plan.word_lanes", b.getI64IntegerAttr(target->memory().bytes_per_word));
    std::string config;
    llvm::raw_string_ostream os(config);
    target->to_attribute(f.getContext()).print(os);
    plan->setAttr("ftlpu.plan.target_sha256", b.getStringAttr(
        llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(config)),true)));
}

void verifySource(ModuleOp plan, Function f, StringRef entry) {
    // Check constraints before resolving any member IDs or allocating a row.
    OwningOpRef<ModuleOp> expected = ModuleOp::create(f.getLoc());
    stamp(*expected, f, entry);
    for (auto key : {"ftlpu.plan.entry", "ftlpu.plan.word_lanes", "ftlpu.plan.kernel_sha256", "ftlpu.plan.target_sha256"})
        if (plan->getAttr(key) != (*expected)->getAttr(key))
            throw std::runtime_error(std::string("Plan -> Tensor requires replanning: ") +
                (StringRef(key).ends_with("word_lanes") ? "symbolic word width disagrees with the target" : key));
}

KernelRegions readGroups(ModuleOp plan, Function f, bool connected) {
    verifySource(plan, f, connected ? "connected" : "native");
    Operations ops(f);
    KernelRegions groups;
    std::set<Operation *> seen;
    for (auto region : plan.getOps<PlanRegionOp>()) {
        if (connected != (region.getStrategy() == "connected"))
            throw std::runtime_error("Plan region has the wrong implementation strategy");
        auto page=region->getAttrOfType<DictionaryAttr>("fp8_weight_pages");
        auto members=region.getMembers();
        auto *root=members.size()==1 && members[0]>=0 && size_t(members[0])<ops.ordered.size()
                   ? ops.ordered[members[0]] : nullptr;
        auto post=root ? dyn_cast<kernel::HcPostOp>(root) : kernel::HcPostOp{};
        auto width=region->getAttrOfType<IntegerAttr>("residual_channel_tile");
        auto axis=region->getAttrOfType<StringAttr>("residual_lane_axis");
        if (bool(width)!=bool(connected && post) || bool(axis)!=bool(width))
            throw std::runtime_error("mHC Post channel tile does not match its Kernel region; regenerate the Plan");
        if (width) {
            auto model=target::LPUTargetModel::from_operation(f);
            const auto hidden=post.getResidual().getType().getDimSize(2);
            if (failed(model)) throw std::runtime_error("invalid mHC Post target");
            const auto &mem=model->memory();
            const bool channel=axis.getValue()=="channel";
            if ((!channel && axis.getValue()!="token") || width.getInt()<1 || width.getInt()>hidden ||
                (channel && (post.getResidual().getType().getDimSize(0)!=1 || width.getInt()!=hidden ||
                             hidden%mem.bytes_per_word || hidden/mem.bytes_per_word>mem.words_per_bank)) ||
                (!channel && (width.getInt()>mem.words_per_bank ||
                 (width.getInt()<hidden && width.getInt()%mem.bytes_per_word))))
                throw std::runtime_error("mHC Post channel tile exceeds the Kernel or target geometry");
        }
        auto weights=root ? fp8PageWeights(root) : RankedTensorType{};
        if (bool(weights)!=bool(page))
            throw std::runtime_error("FP8 weight page contract does not match its Kernel region; regenerate the Plan");
        if (page) {
            auto groupsAttr=root->getAttrOfType<IntegerAttr>("groups");
            const auto g=groupsAttr?groupsAttr.getInt():1;
            if (!validFp8PageShape(page) || page.getAs<IntegerAttr>("groups").getInt()!=g ||
                page.getAs<IntegerAttr>("k").getInt()!=weights.getDimSize(1) ||
                page.getAs<IntegerAttr>("group_columns").getInt()!=weights.getDimSize(0)/g)
                throw std::runtime_error("FP8 weight page geometry disagrees with Kernel");
            auto model=target::LPUTargetModel::from_operation(f);
            if (failed(model)) throw std::runtime_error("invalid FP8 weight page target");
            auto policy=f->getParentOfType<ModuleOp>()->getAttrDictionary();
            NamedAttrList attrs(policy);
            if (auto rows=f->getAttr("ftlpu.weight_page_rows")) attrs.set("ftlpu.weight_page_rows",rows);
            int64_t slotRows=target::GraphWeightPaging::resolve(*model,attrs.getDictionary(f.getContext())).rows;
            const int64_t width=page.getAs<IntegerAttr>("columns_per_page").getInt();
            const int64_t item=model->memory().hemispheres*model->throughput().mxm_rows;
            if (auto widths=page.getAs<DenseI64ArrayAttr>("page_widths"))
                if (item<=0 || llvm::any_of(widths.asArrayRef(),[&](auto w){return w%item!=0;}))
                    throw std::runtime_error("unaligned explicit FP8 weight pages");
            const auto kPage=page.getAs<IntegerAttr>("k_per_page");
            if (page.get("k_per_page")) {
                auto expected=planFp8WeightPages(root,*model,slotRows);
                if (!kPage || kPage!=expected.get("k_per_page") || width!=item || page.get("page_widths"))
                    throw std::runtime_error("invalid FP8 accumulator page contract; regenerate the Plan");
            }
            if (!item || width%item || width/item>fp8PageItemCapacity(*model,kPage?kPage.getInt():weights.getDimSize(1),slotRows))
                throw std::runtime_error("FP8 page exceeds the target weight slot; regenerate the Plan");

        }
        auto &group = groups[region.getIdAttr().getInt()];
        if (!group.empty()) throw std::runtime_error("duplicate Plan region");
        for (auto id : region.getMembers()) {
            if (id < 0 || size_t(id) >= ops.ordered.size()) throw std::runtime_error("invalid Kernel region member ID");
            auto *op = ops.ordered[id];
            if (isa<func::ReturnOp>(op) || (connected && isa<kernel::IndexedViewOp>(op)) || !seen.insert(op).second)
                throw std::runtime_error("invalid or duplicate Kernel region member at " + std::to_string(id));
            group.push_back(op);
        }
    }
    for (auto *op : ops.ordered)
        if (!isa<func::ReturnOp>(op) && !(connected && isa<kernel::IndexedViewOp>(op)) && !seen.count(op))
            throw std::runtime_error("incomplete Plan: missing region for " + op->getName().getStringRef().str() +
                                     " at Kernel operation " + std::to_string(ops.index.lookup(op)));
    return groups;
}
} // namespace

KernelRegions chooseConnectedRegions(mlir::func::FuncOp function, kernel::DecoderGraph &graph,
    const target::LPUTargetModel &model, bool columnStreams,
    llvm::function_ref<bool(kernel::AttentionGraph &)> canFuseAttention) {
  using I=int64_t;
  KernelRegions groups;
  llvm::DenseMap<mlir::Operation*,I> groupOf;
  I nextGroup = 0;
  for (auto &op : function.front())
    if (!llvm::isa<kernel::IndexedViewOp, mlir::func::ReturnOp>(op)) {
      auto declared=op.getAttrOfType<mlir::IntegerAttr>("ftlpu.logical_region");
      I group=declared ? declared.getInt() : nextGroup;
      nextGroup = std::max(nextGroup,group+1); groupOf[&op] = group; groups[group].push_back(&op);
    }
  for (auto &ffn : graph.ffns) {
    I group = nextGroup++;
    for (auto *op : ffn.operations) {
      auto &old = groups[groupOf.find(op)->second]; llvm::erase(old,op);
      groupOf[op] = group;
    }
    groups[group].assign(ffn.operations.begin(),ffn.operations.end());
  }
  for(auto &attention:graph.attentions) {
    if(!canFuseAttention(attention))continue;
    I group=nextGroup++;
    for(auto *op:attention.operations) {
      auto &old=groups[groupOf.find(op)->second];llvm::erase(old,op);groupOf[op]=group;
    }
    groups[group].assign(attention.operations.begin(),attention.operations.end());
    // Matcher membership is not topological (head norms/output gates are
    // appended after recognition). Clone in SSA order before regional lowering.
    llvm::sort(groups[group],[](auto *lhs,auto *rhs){return lhs->isBeforeInBlock(rhs);});
  }
  // Preserve the BF16 SiLU boundary while letting the product consume it
  // at the native multiplier input. A public or shared activation stays live.
  if (model.throughput().native_vxm_activations || columnStreams)
    for (auto silu : function.front().getOps<kernel::VectorAluOp>()) {
      if (silu.getKind()!="silu" || !silu.getResult().hasOneUse() ||
          !silu.getLhs().getType().getElementType().isBF16() ||
          silu.getResult().getType()!=silu.getLhs().getType()) continue;
      auto mul=llvm::dyn_cast<kernel::VectorAluOp>(*silu.getResult().getUsers().begin());
      if (!mul || mul.getKind()!="multiply" || mul.getUseImmediate() || mul.getReduce() ||
          mul.getLhs()==mul.getRhs() || mul.getLhs().getType()!=silu.getResult().getType() ||
          mul.getRhs().getType()!=silu.getResult().getType() || mul.getResult().getType()!=silu.getResult().getType()) continue;
      const auto a=groupOf.lookup(silu), b=groupOf.lookup(mul);
      if (a==b || groups[a].size()!=1 || groups[b].size()!=1) continue;
      groups[a].push_back(mul); groups[b].clear(); groupOf[mul]=a;
    }
  // Two independent narrow projections share X and fit one MXM output word
  // per hemisphere. Preserve each INT8 scale rather than requantizing either
  // checkpoint matrix to a common scale.
  llvm::SmallVector<kernel::MatmulOp> narrow;
  for(auto op:function.getOps<kernel::MatmulOp>()) {
    if(op.getM()!=model.throughput().mxm_rows || op.getN()>model.throughput().mxm_rows ||
       op.getN()==0 || !op.getRhs().getType().getElementType().isInteger(8) ||
       !op.getLhs().getType().getElementType().isBF16() ||
       groups[groupOf.lookup(op.getOperation())].size()!=1 ||
       !llvm::all_of(op.getResult().getUsers(),[](mlir::Operation *user){return llvm::isa<kernel::VectorAluOp>(user);})) continue;
    auto policy=target::mxm_execution_policy_from_operation(op.getOperation());
    if(mlir::failed(policy)) continue;
    auto strategy=target::plan_mxm_execution_strategy(
        {I(op.getM()),2*I(model.throughput().mxm_rows),I(op.getK()),true,true,true,true},model,*policy);
    if(mlir::failed(strategy) || !strategy->uses_local_dequant()) continue;
    auto found=llvm::find_if(narrow,[&](auto prior){return prior.getLhs()==op.getLhs() && prior.getK()==op.getK();});
    if(found==narrow.end()) {narrow.push_back(op);continue;}
    I from=groupOf.lookup(found->getOperation()),to=groupOf.lookup(op.getOperation());
    groups[from].push_back(op.getOperation());groups[to].clear();groupOf[op.getOperation()]=from;narrow.erase(found);
  }
  // Consume each spatial window tile in MXM and VXM before expanding the
  // next tile. The history is an independent result of the same region.
  for (auto windows:function.getOps<kernel::CausalVideoWindowsOp>()) {
    if (!windows.getWindows().hasOneUse()) continue;
    auto mm=llvm::dyn_cast<kernel::MatmulOp>(*windows.getWindows().getUsers().begin());
    if (!mm || mm.getLhs()!=windows.getWindows() || !mm.getResult().hasOneUse() ||
        (mm.getM()<model.memory().bytes_per_word && !windows->hasAttr("ftlpu.gather_windows")) ||
        !mm.getRhs().getType().getElementType().isInteger(8) ||
        !mm.getResult().getType().getElementType().isF32() ||
        !llvm::isa<mlir::BlockArgument>(mm.getRhs())) continue;
    auto bias=llvm::dyn_cast<kernel::BiasAddOp>(*mm.getResult().getUsers().begin());
    if (!bias || bias.getInput()!=mm.getResult() || !bias.getResult().getType().getElementType().isBF16() ||
        !llvm::isa<mlir::BlockArgument>(bias.getBias())) continue;
    auto w=groupOf.lookup(windows.getOperation()),m=groupOf.lookup(mm.getOperation()),b=groupOf.lookup(bias.getOperation());
    if (w==m || m==b || w==b || groups[w].size()!=1 || groups[m].size()!=1 || groups[b].size()!=1)
      continue;
    groups[w].push_back(mm.getOperation());
    groups[w].push_back(bias.getOperation());
    groups[m].clear(); groups[b].clear();
    groupOf[mm.getOperation()]=groupOf[bias.getOperation()]=w;
  }
  // Logical importer regions are not hardware barriers. A unary pointwise
  // consumer can join its pointwise producer before memory planning. Keep
  // externally used producer results as region returns; a private result
  // (e.g. multiply -> exp) then needs neither a spill nor a linker copy.
  // Row scans and specialized vector kernels are not pointwise, even when
  // reduce=false: their full-token layout cannot inherit token-half placement.
  auto isPointwise = [](kernel::VectorAluOp op) {
    if (!op || op.getReduce()) return false;
    auto kind = op.getKind();
    return kind == "add" || kind == "subtract" || kind == "multiply" ||
           kind == "max" || kind == "negate" || kind == "cast" ||
           kind == "exp" || kind == "reciprocal" || kind == "rsqrt" ||
           kind == "log" || kind == "sigmoid" || kind == "softplus";
  };
  for (auto &operation : function.front()) {
    auto unary=llvm::dyn_cast<kernel::VectorAluOp>(operation);
    if(!isPointwise(unary) || !unary.getUseImmediate()) continue;
    auto producer=unary.getLhs().getDefiningOp<kernel::VectorAluOp>();
    if(!isPointwise(producer)) continue;
    I from=groupOf.lookup(producer.getOperation()),to=groupOf.lookup(&operation);
    if(from==to || groups[to].size()!=1) continue;
    // An imported unary suffix may share an NVX3 frame only in a
    // supported secondary slot. Keep general arithmetic, especially a
    // narrowing result, in its own region before allocating planar words.
    const bool lutSuffix = native::lutSuffix(unary.getKind()) && native::basicVxm(producer.getKind());
    const bool positiveZero = producer.getKind()=="multiply" && !producer.getUseImmediate() &&
        unary.getKind()=="add" && unary.getImmediate().isPosZero() &&
        producer.getLhs().getType().getElementType().isF32() &&
        producer.getRhs().getType().getElementType().isF32();
    if (groups[from].size()!=1 || (!lutSuffix && !positiveZero) ||
        !producer.getResult().getType().getElementType().isF32() ||
        !unary.getResult().getType().getElementType().isF32()) continue;
    if(!llvm::all_of(groups[from],[&](mlir::Operation *op) {
        return isPointwise(llvm::dyn_cast<kernel::VectorAluOp>(op));
      })) continue;
    groups[from].push_back(&operation);groups[to].clear();groupOf[&operation]=from;
  }
  return groups;
}

// Estimate row fragmentation while the mirrored residual and the incoming
// and outgoing FP32 partial are live. A wide tile uses only floor(depth/D)
// slots per physical plane. Balance the last two tiles when a split is needed.
static int64_t residualChannelTile(kernel::HcPostOp op, const target::LPUTargetModel &model) {
    const auto shape=op.getResidual().getType().getShape();
    const auto &mem=model.memory();
    const auto lanes=mem.bytes_per_word, depth=mem.words_per_bank;
    const auto slices=model.uses_dedicated_slice_roles() ? mem.w8a16_weight_slice_base : mem.slices_per_hemisphere;
    const auto columns=std::max<int64_t>(1,slices*mem.banks_per_slice);
    const auto residualPlanes=llvm::divideCeil(shape[0],lanes)*shape[1]*2;
    const int64_t sharing=llvm::divideCeil(residualPlanes+8,columns);
    const int64_t capacity=std::max(lanes,depth/sharing/lanes*lanes);
    if (shape[2]<=capacity) return shape[2];
    const int64_t tiles=llvm::divideCeil(shape[2],capacity);
    return llvm::alignTo(llvm::divideCeil(shape[2],tiles),lanes);
}

// Preserve interior pages. Only the predecessor's final two and the
// successor's first two pages can be refilled across this boundary.
using PageWidths = llvm::SmallVector<int64_t>;
static std::vector<PageWidths> boundaryOptions(ArrayRef<int64_t> original,
        bool atHead, int64_t item, int64_t capacity) {
    std::vector<PageWidths> options{PageWidths(original)};
    if (original.size()<2) return options;
    const size_t index=atHead ? 0 : original.size()-2;
    const int64_t total=original[index]+original[index+1];
    auto add=[&](int64_t first) {
        const int64_t second=total-first;
        if (first<item || first>capacity || second<0 || second>capacity) return;
        PageWidths shape(original.take_front(index));
        shape.push_back(first);
        if (second) shape.push_back(second);
        llvm::append_range(shape,original.drop_front(index+2));
        if (!llvm::is_contained(options,shape)) options.push_back(std::move(shape));
    };
    add(total);
    add(total/2/item*item);
    add(std::min(capacity,total-item));
    add(std::max(item,total-capacity));
    return options;
}

static void planProjectionHandoff(Operation &from, Operation &to,
        const target::LPUTargetModel &model, int64_t slotRows) {
    auto left=from.getAttrOfType<DictionaryAttr>("fp8_weight_pages");
    auto right=to.getAttrOfType<DictionaryAttr>("fp8_weight_pages");
    if (!left || !right) return;
    auto lhs=left.getAs<DenseI64ArrayAttr>("page_widths");
    auto rhs=right.getAs<DenseI64ArrayAttr>("page_widths");
    if (!lhs || !rhs) return;
    const int64_t item=model.memory().hemispheres*model.throughput().mxm_rows;
    const int64_t a=left.getAs<IntegerAttr>("k").getInt();
    const int64_t b=right.getAs<IntegerAttr>("k").getInt();
    const auto tails=boundaryOptions(lhs.asArrayRef(),false,item,item*fp8PageItemCapacity(model,a,slotRows));
    const auto heads=boundaryOptions(rhs.asArrayRef(),true,item,item*fp8PageItemCapacity(model,b,slotRows));
    Builder builder(to.getContext());
    // A full instruction image is available only after command packing. Guard
    // against an intervening reload by also scoring a serialized handoff in
    // which no next-projection DMA starts before the preceding output.
    auto score=[&](const PageWidths &tail,const PageWidths &head) {
        ProjectionPageClock clock;
        estimateProjectionPages(model,tail,a,true,builder,nullptr,&clock);
        auto stalled=clock;
        stalled.dmaFree=std::max(stalled.dmaFree,stalled.consumerFree);
        return std::make_pair(estimateProjectionPages(model,head,b,true,builder,nullptr,&clock),
            estimateProjectionPages(model,head,b,true,builder,nullptr,&stalled));
    };
    const auto seed=score(tails.front(),heads.front());
    auto best=seed;
    const PageWidths *chosenTail=&tails.front(), *chosenHead=&heads.front();
    for (const auto &tail:tails) for (const auto &head:heads) {
        const auto cost=score(tail,head);
        if (cost.second<=seed.second && cost.first<best.first) {
            best=cost; chosenTail=&tail; chosenHead=&head;
        }
    }
    auto save=[&](Operation &region,DictionaryAttr pages,const PageWidths &shape,int64_t k,
                  int64_t incomingRuns) {
        NamedAttrList attrs(pages);
        auto put=[&](StringRef key,int64_t value){attrs.set(key,builder.getI64IntegerAttr(value));};
        llvm::SmallVector<Attribute> timeline;
        // Reports have projection-local timestamps but adjacent projections
        // occupy the same instruction image until its budget is exhausted.
        ProjectionPageClock local;
        local.usedRuns=incomingRuns;
        estimateProjectionPages(model,shape,k,true,builder,&timeline,&local);
        if (incomingRuns) put("incoming_mxm_runs",incomingRuns);
        attrs.set("estimated_pages",builder.getArrayAttr(timeline));
        attrs.set("page_widths",builder.getDenseI64ArrayAttr(shape));
        put("columns_per_page",*std::max_element(shape.begin(),shape.end()));
        put("pages_per_group",shape.size());
        region.setAttr("fp8_weight_pages",attrs.getDictionary(builder.getContext()));
        return local.usedRuns;
    };
    if (best!=seed || (target::NativeProjectionTiming::fits(model) &&
                       model.throughput().mxms_per_hemisphere==1)) {
        auto remaining=save(from,left,*chosenTail,a,0);
        save(to,right,*chosenHead,b,remaining);
    }
    to.setAttr("projection_handoff",builder.getDictionaryAttr({
        builder.getNamedAttr("from_region",from.getAttr("id")),
        builder.getNamedAttr("independent_widths_cycles",builder.getI64IntegerAttr(seed.first)),
        builder.getNamedAttr("selected_cycles",builder.getI64IntegerAttr(best.first)),
        builder.getNamedAttr("serialized_boundary_before",builder.getI64IntegerAttr(seed.second)),
        builder.getNamedAttr("serialized_boundary_after",builder.getI64IntegerAttr(best.second))}));
}

// The final reduction may use its VXM output packer for a private narrowing.
// A public FP32 result or any second reader requires the original FP32 words.
static Operation *privateProjectionCast(Operation *root) {
    auto mm=dyn_cast<kernel::MatmulOp>(root);
    if (!mm || !mm.getRhs().getType().getElementType().isInteger(8) ||
        !mm.getResult().getType().getElementType().isF32() || mm.getResult().use_empty())
        return nullptr;
    auto cast=dyn_cast<kernel::VectorAluOp>(*mm.getResult().getUsers().begin());
    if (!cast || cast.getKind()!="cast" || !cast.getUseImmediate() || cast.getReduce() ||
        cast.getLhs()!=mm.getResult() || !cast.getResult().getType().getElementType().isBF16() ||
        cast.getResult().getType().getShape()!=mm.getResult().getType().getShape() ||
        !llvm::all_of(mm.getResult().getUsers(),[&](Operation *user){return user==cast.getOperation();}))
        return nullptr;
    return cast.getOperation();
}

void saveConnectedRegions(ModuleOp plan, Function f, const KernelRegions &groups, const target::LPUTargetModel &model, int64_t slotRows) {
    stamp(plan, f, "connected");
    Operations ops(f);
    OpBuilder b(f.getContext()); b.setInsertionPointToEnd(plan.getBody());
    const auto paging=f->getParentOfType<ModuleOp>()->getAttrOfType<StringAttr>("ftlpu.projection_paging");
    for (const auto &[id, group] : groups)
        if (!group.empty()) {
            addRegion(b, ops, id, "connected", group);
            if (group.size()==1) {
                if (auto *cast=privateProjectionCast(group.front())) {
                    for (const auto &[consumerId,consumer]:groups)
                        if (consumer.size()==1 && consumer.front()==cast) {
                            plan.getBody()->back().setAttr("final_sum_bf16_reader",b.getI64IntegerAttr(consumerId));
                            break;
                        }
                }
                if (auto post=dyn_cast<kernel::HcPostOp>(group.front())) {
                    const auto shape=post.getResidual().getType().getShape();
                    const auto &mem=model.memory();
                    const bool channel=shape[0]==1 && shape[2]%mem.bytes_per_word==0 &&
                                       shape[2]/mem.bytes_per_word<=mem.words_per_bank;
                    plan.getBody()->back().setAttr("residual_lane_axis",b.getStringAttr(channel?"channel":"token"));
                    plan.getBody()->back().setAttr("residual_channel_tile",
                        b.getI64IntegerAttr(channel?shape[2]:residualChannelTile(post,model)));
                }
                if (auto pages=planFp8WeightPages(group.front(),model,slotRows)) {
                    auto &region=plan.getBody()->back();
                    region.setAttr("fp8_weight_pages",pages);
                    auto *prev=region.getPrevNode();
                    // Pair adjacent singleton projections in both Kernel and
                    // Plan order. Do not revisit a boundary in a longer chain.
                    if (paging && paging.getValue()=="bandwidth" && prev && !prev->hasAttr("projection_handoff")) {
                        auto members=prev->getAttrOfType<DenseI64ArrayAttr>("members");
                        if (members && members.size()==1 &&
                            ops.ordered[members[0]]==group.front()->getPrevNode())
                            planProjectionHandoff(*prev,region,model,slotRows);
                    }
                }
            }
        }
}

KernelRegions readConnectedRegions(ModuleOp plan, Function f) {
    auto groups=readGroups(plan,f,true);
    for (auto region:plan.getOps<PlanRegionOp>()) {
        if (!region->hasAttr("final_sum_bf16_reader")) continue;
        auto reader=region->getAttrOfType<IntegerAttr>("final_sum_bf16_reader");
        const auto &from=groups.at(region.getIdAttr().getInt());
        auto to=reader ? groups.find(reader.getInt()) : groups.end();
        if (from.size()!=1 || to==groups.end() || to->second.size()!=1 ||
            privateProjectionCast(from.front())!=to->second.front())
            throw std::runtime_error("Plan -> Tensor requires replanning: final BF16 page sum requires its sole cast reader");
    }
    llvm::DenseMap<Operation *, int64_t> owner;
    for (auto &[id, members] : groups)
        for (auto *op : members) owner[op]=id;
    std::map<int64_t,std::set<int64_t>> dependencies;
    for (auto &[id,members] : groups) {
        llvm::SmallPtrSet<Operation *,32> emitted;
        for (auto *op : members) {
            llvm::SmallVector<Value> pending(op->operand_begin(),op->operand_end());
            llvm::SmallPtrSet<Operation *,8> views;
            while (!pending.empty()) {
                auto *source=pending.pop_back_val().getDefiningOp();
                if (!source) continue;
                if (isa<kernel::IndexedViewOp>(source)) {
                    if (views.insert(source).second) llvm::append_range(pending,source->getOperands());
                    continue;
                }
                const auto src=owner.find(source);
                if (src==owner.end()) throw std::runtime_error("Plan region depends on an unplanned operation");
                if (src->second!=id) dependencies[id].insert(src->second);
                else if (!emitted.contains(source))
                    throw std::runtime_error("Plan region member precedes its producer");
            }
            emitted.insert(op);
        }
    }
    std::map<int64_t,unsigned> visited;
    auto visit=[&](auto &self,int64_t id)->void {
        if (visited[id]==1) throw std::runtime_error("cyclic dependencies between saved Plan regions");
        if (visited[id]==2) return;
        visited[id]=1;
        for (auto predecessor : dependencies[id]) self(self,predecessor);
        visited[id]=2;
    };
    for (const auto &[id,members] : groups) visit(visit,id);
    return groups;
}

static bool isWeightArgument(BlockArgument argument) {
    return llvm::any_of(argument.getUses(), [](OpOperand &u) {
        auto *op=u.getOwner(); auto port=u.getOperandNumber();
        return (isa<kernel::BlockFp8MatmulOp>(op) && (port==2 || port==3)) ||
               (isa<kernel::BlockFp8ProjectionOp>(op) && (port==1 || port==2)) ||
               (isa<kernel::PackedFp4ProjectionOp>(op) && (port==1 || port==2)) ||
               (isa<kernel::MoeOp>(op) && port>=1 && port<=3) ||
               (isa<kernel::MatmulOp,kernel::DepthwiseConv1DOp>(op) && port==1) ||
               (isa<kernel::SwigluOp>(op) && (port==1 || port==2));
    });
}

static bool usesWideNorm(Function f,RankedTensorType input,const target::LPUTargetModel &model) {
    auto module=f->getParentOfType<ModuleOp>();
    auto wide=module->getAttrOfType<BoolAttr>("ftlpu.sxm_wide");
    auto old=module->getAttrOfType<BoolAttr>("ftlpu.norm_distributed16");
    const auto &hw=model.throughput(); const auto &mem=model.memory();
    return wide && wide.getValue() && !(old && old.getValue()) && hw.mxm_rows==32 && hw.tile_rows==4 &&
        hw.lanes_per_tile==8 && mem.bytes_per_word==32 && mem.banks_per_slice>=2 &&
        input.getDimSize(0)==32 && input.getDimSize(1)<mem.words_per_bank;
}

bool isW8A16Ffn(kernel::FfnGraph& graph,
    const target::LPUTargetModel& target)
{
    return is_lpu_16bit_float(
               graph.gate.getLhs().getType().getElementType())
        && graph.gate.getRhs().getType().getElementType().isInteger(8)
        && graph.up.getRhs().getType().getElementType().isInteger(8)
        && graph.output.getRhs().getType().getElementType().isInteger(8)
        && is_lpu_16bit_float(
            graph.output.getResult().getType().getElementType())
        && target.supports_w8a16_ffn_shape(graph.gate.getM(),
            graph.gate.getK(), graph.gate.getN(), graph.output.getN());
}

static DictionaryAttr ffnInterface(kernel::FfnGraph &g,const target::LPUTargetModel &target) {
    if (!isW8A16Ffn(g,target)) return {};
    auto policy=target::mxm_execution_policy_from_operation(g.output);
    if (failed(policy)) throw std::runtime_error("invalid FFN execution policy");
    const int64_t m=g.gate.getM(), hidden=g.gate.getN(), k=g.gate.getK(), n=g.output.getN();
    auto strategy=target::plan_mxm_execution_strategy(
        {m,n,hidden,g.gate.getLhs().getType().getElementType().isBF16(),true,true,true},target,*policy);
    if (failed(strategy)) throw std::runtime_error("unsupported FFN execution policy");
    const auto &hw=target.throughput();
    int64_t size;
    if (llvm::MulOverflow(m,k,size)) throw std::runtime_error("FFN activation size overflow");
    const auto rows=size/hw.mxm_rows;
    const bool distributed=!strategy->decode_native4 && rows>target.memory().sram_depth_rows;
    const auto wave=target.memory().hemispheres*(hw.mxms_per_hemisphere==1?2:hw.mxms_per_hemisphere)*hw.tile_rows*hw.lanes_per_tile;
    Builder b(g.output.getContext());
    auto port=[&](StringRef layout,int64_t words,int64_t planes) {
        return b.getDictionaryAttr({b.getNamedAttr("kind",b.getStringAttr(layout)),
            b.getNamedAttr("word_planes",b.getI64IntegerAttr(planes)),
            b.getNamedAttr("words",b.getI64IntegerAttr(words)),b.getNamedAttr("hemisphere",b.getStringAttr("both"))});
    };
    int64_t resultWords;
    if (wave<=0 || llvm::MulOverflow(m,1+(n-1)/wave,resultWords)) throw std::runtime_error("invalid FFN drain width");
    NamedAttrList interface;
    interface.set("decode_native4",b.getBoolAttr(strategy->decode_native4));
    interface.set("down_wave_columns",b.getI64IntegerAttr(wave));
    interface.set("activation",port(distributed?"fp16_mxm_distributed_16":"fp16_mxm_activation_planar",
        rows/(distributed?hw.mxm_block_rows:1),distributed?target.mxm_distributed_activation_slices().size():
            strategy->decode_native4?2:hw.mxm_activation_streams));
    interface.set("result",port("fp16_pair_planar",resultWords,strategy->decode_native4?4:hw.mxm_activation_streams));
    int64_t gateRows, downRows;
    const bool native4 = strategy->decode_native4;
    const bool singleMxm = hw.mxms_per_hemisphere == 1;
    const int64_t planes = native4 ? hw.mxm_columns : target.memory().w8a16_weight_slice_count;
    StringRef gateLayout, downLayout;
    if (native4) {
        const int64_t columns = 2 * hw.mxm_columns;
        if (columns <= 0 || hidden % columns || n % columns || k % (2 * hw.mxm_rows) ||
            hidden % (2 * hw.mxm_rows) ||
            llvm::MulOverflow(hidden / columns, k / hw.mxm_rows, gateRows) ||
            llvm::MulOverflow(n / columns, hidden / hw.mxm_rows, downRows))
            throw std::runtime_error("Native4 FFN weight shape is not aligned to the physical MXM waves");
        gateLayout = downLayout = "w8a16_is_weight";
    } else {
        const int64_t replicas = singleMxm ? target.memory().hemispheres : 1;
        const int64_t rowWidth = replicas * planes * hw.tile_rows * hw.lanes_per_tile;
        int64_t gateElements, downItems;
        if (rowWidth <= 0 || llvm::MulOverflow(k, hidden, gateElements) ||
            llvm::MulOverflow(1 + (n - 1) / wave, hidden / hw.mxm_rows, downItems) ||
            llvm::MulOverflow(downItems, planes, downRows))
            throw std::runtime_error("invalid FFN weight shape");
        gateRows = gateElements / rowWidth;
        downLayout = "w8a16_mxm_weight_wave_striped";
        gateLayout = singleMxm ? downLayout : "w8a16_mxm_weight_replicated";
    }
    auto projection = port(gateLayout, gateRows, planes);
    interface.set("gate_weight", projection);
    interface.set("up_weight", projection);
    interface.set("down_weight", port(downLayout, downRows, planes));
    return interface.getDictionary(b.getContext());
}

// Share the logical projection descriptor with the Tensor binder. In particular
// FP8 scales and paired-column order belong to the Kernel and never encode MEM addresses.
mlir::DictionaryAttr linearProjectionConfig(kernel::MatmulOp op,int64_t tile,bool replicated) {
    Builder b(op.getContext());
    NamedAttrList flags;
    flags.set("m",b.getI64IntegerAttr(op.getM()));
    flags.set("n",b.getI64IntegerAttr(op.getN()));
    flags.set("k",b.getI64IntegerAttr(op.getK()));
    flags.set("rhs_scale",op.getRhsScaleAttr());
    if (auto tiling=op->getAttr("ftlpu.triton_linear_tiling")) flags.set("linear_tiling",tiling);
    if (auto columns=op->getAttrOfType<IntegerAttr>("ftlpu.output_tile_n")) {
        flags.set("output_groups_per_tile",b.getI64IntegerAttr(columns.getInt()/(2*tile)));
        if (op->hasAttr("ftlpu.triton_overlap_weights")) flags.set("overlap_weights",b.getBoolAttr(true));
    }
    if (isa<Float8E4M3FNType>(op.getRhs().getType().getElementType()) || op->hasAttr("rhs_block_scales"))
        for (const char *key:{"rhs_scale_west","rhs_block_scales","rhs_scale_split","rhs_second_scales","graph_live_output_columns","graph_pair_order_reversed","acc_reduction"})
            if (auto value=op->getAttr(key)) flags.set(key,value);
    if (replicated || op->hasAttr("ftlpu.replicated_narrow_pair")) flags.set("replicated_result",b.getBoolAttr(true));
    if (op->hasAttr("ftlpu.replicated_narrow_pair"))
        if (auto scale=op->getAttr("rhs_scale_west")) flags.set("rhs_scale_west",scale);
    return flags.getDictionary(b.getContext());
}

static bool nativeProjectionTypes(kernel::MatmulOp op) {
    auto lhs=op.getLhs().getType().getElementType(),rhs=op.getRhs().getType().getElementType();
    auto out=op.getResult().getType().getElementType();
    return (lhs.isBF16() || lhs.isF16()) && (rhs.isInteger(8) || isa<Float8E4M3FNType>(rhs)) &&
           (out.isBF16() || out.isF16() || out.isF32());
}

static DictionaryAttr linearProjectionPorts(Function f,const target::LPUTargetModel &model) {
    const auto ops=f.getOps<kernel::MatmulOp>();
    if (f.front().getOperations().size()!=2 || !llvm::hasSingleElement(ops)) return {};
    auto op=*ops.begin();
    if (!nativeProjectionTypes(op)) return {};
    auto out=op.getResult().getType().getElementType();
    const int64_t tile=model.throughput().mxm_rows,m=op.getM(),n=op.getN(),k=op.getK();
    auto lhs=op.getLhs().getType().getElementType(),rhs=op.getRhs().getType().getElementType();
    const bool longSweep=lhs.isBF16() && rhs.isInteger(8) && (out.isBF16() || out.isF32()) &&
        op->hasAttr("rhs_block_scales") && op->hasAttr("acc_reduction") &&
        target::NativeProjectionTiming::supportsLongSweep(model,m);
    if (tile<8 || tile%8 || m<=0 || n<=0 || k<=0 || (m>tile && m%tile && !longSweep) ||
        n%(2*tile) || k%tile)
        throw std::runtime_error("unaligned W8A16 projection port shape");
    const bool paired=op->hasAttr("ftlpu.replicated_narrow_pair");
    Builder b(f.getContext());
    NamedAttrList ports;
    auto add=[&](StringRef name,StringRef kind,int64_t planes,int64_t outer,int64_t inner) {
        int64_t words;
        if (llvm::MulOverflow(outer,inner,words)) throw std::runtime_error("projection port size overflow");
        ports.set(name,b.getDictionaryAttr({b.getNamedAttr("kind",b.getStringAttr(kind)),
            b.getNamedAttr("hemisphere",b.getStringAttr("both")),b.getNamedAttr("word_planes",b.getI64IntegerAttr(planes)),
            b.getNamedAttr("words",b.getI64IntegerAttr(words))}));
    };
    add("input","fp16_pair_planar",2,m,k/tile);
    add("weight","w8a16_mxm_weight_striped",8,n/(2*tile),k/8);
    add("result",paired?"fp16_pair_planar":out.isF32()?"fp32_hemisphere_pair_planar":"fp16_hemisphere_pair_planar",
        paired || out.isF32()?4:2,m,paired?1:n/(2*tile));
    return ports.getDictionary(b.getContext());
}

// A word carries one target-width group of neighbouring channels. Scratch is private to a
// tile, but its fan-out and the direction of each drain are part of the ABI.
static ArrayAttr depthwiseResources(Function f,const target::LPUTargetModel &model) {
    Builder b(f.getContext());
    SmallVector<Attribute> tables;
    auto legacy=f->getAttrOfType<BoolAttr>("ftlpu.depthwise_conv_distributed_output");
    for (auto conv:f.getOps<kernel::DepthwiseConv1DOp>()) {
        auto type=conv.getResult().getType();
        const int64_t tokens=type.getDimSize(0),channels=type.getDimSize(1);
        const bool bf16=type.getElementType().isBF16(), distributed=legacy && legacy.getValue();
        if (tokens<=0 || channels<=0) throw std::runtime_error("expected static Conv1D tile");
        const int64_t blocks=1+(channels-1)/model.memory().bytes_per_word, taps=conv.getKernelSize();
        int64_t words,paddedWords,weightWords;
        if (taps<=0 || llvm::MulOverflow(tokens,blocks,words) ||
            llvm::MulOverflow(taps,blocks,weightWords) ||
            llvm::AddOverflow(words,weightWords-blocks,paddedWords))
            throw std::runtime_error("invalid Conv1D port geometry");
        NamedAttrList ports;
        auto add=[&](StringRef name,StringRef kind,StringRef side,int64_t planes,int64_t rows) {
            ports.set(name,b.getDictionaryAttr({b.getNamedAttr("kind",b.getStringAttr(kind)),
                b.getNamedAttr("hemisphere",b.getStringAttr(side)),b.getNamedAttr("word_planes",b.getI64IntegerAttr(planes)),
                b.getNamedAttr("words",b.getI64IntegerAttr(rows))}));
        };
        if (distributed || !bf16)
            throw std::runtime_error("NVX3 Conv1D requires planar BF16");
        add("input_allocations","fp16_pair_planar","both",2,words);
        add("weight_allocations","fp16_depthwise_kernel4","both",8,weightWords);
        add("result_allocations","fp16_pair_planar","both",2,words);
        for (auto key:{"sum","product","temporary"})
            add(key,"fp32_quad_planar","both",4,words);
        tables.push_back(ports.getDictionary(b.getContext()));
    }
    return tables.empty()?ArrayAttr{}:b.getArrayAttr(tables);
}

static ArrayAttr rmsNormResources(Function f,const target::LPUTargetModel &model) {
    Builder b(f.getContext());
    SmallVector<Attribute> choices;
    for (auto norm:f.getOps<kernel::RmsNormOp>()) {
        const auto input=norm.getInput().getType();
        bool wide=usesWideNorm(f,input,model);
        NamedAttrList choice;
        choice.set("strategy",b.getStringAttr(wide?"wide_planar":"feedback"));
        auto module=f->getParentOfType<ModuleOp>();
        auto sxm=module->getAttrOfType<BoolAttr>("ftlpu.sxm_wide");
        auto heads=module->getAttrOfType<BoolAttr>("ftlpu.l2_head_partition");
        choice.set("head_scratch",b.getBoolAttr(!wide && input.getDimSize(0)==model.throughput().mxm_rows &&
            sxm && sxm.getValue() && heads && heads.getValue() && model.uses_dedicated_slice_roles() &&
            f->hasAttr("ftlpu.norm_retained_matrix_input")));
        if (wide) {
            const int64_t words=input.getDimSize(1);
            NamedAttrList roles;
            auto add=[&](StringRef name,StringRef kind,int64_t count) {
                roles.set(name,b.getDictionaryAttr({b.getNamedAttr("kind",b.getStringAttr(kind)),
                    b.getNamedAttr("hemisphere",b.getStringAttr("both")),
                    b.getNamedAttr("word_planes",b.getI64IntegerAttr(2)),
                    b.getNamedAttr("words",b.getI64IntegerAttr(count))}));
            };
            add("input_allocations","fp16_pair_planar",words);
            add("weight_allocations","fp16_vxm_gamma_broadcast",words);
            add("result_allocations","fp16_pair_planar",words);
            add("replay","fp16_pair_planar",words+1);
            choice.set("ports",roles.getDictionary(b.getContext()));
        }
        choices.push_back(choice.getDictionary(b.getContext()));
    }
    return choices.empty()?ArrayAttr{}:b.getArrayAttr(choices);
}


// Record which native unit owns each ingress, including shared arguments.
// Row addresses and the choice of a free MEM slice remain allocation decisions.
static ArrayAttr argumentPorts(BlockArgument arg, Function f, const target::LPUTargetModel &model) {
    Builder b(f.getContext());
    llvm::SmallVector<Attribute> roles;
    const auto add=[&](StringRef role){roles.push_back(b.getStringAttr(role));};
    const auto uses=[&](auto predicate){return llvm::any_of(arg.getUses(),predicate);};
    for (auto &use:arg.getUses()) {
        const auto i=use.getOperandNumber();
        if (isa<kernel::IndexerScoreOp>(use.getOwner())) {
            constexpr const char *ports[]={"direct16_query","direct16_keys","head_weights"};
            add(ports[i]);
        } else if (isa<kernel::Top512IndicesOp>(use.getOwner())) {
            add("west_fp32_candidate_words");
        } else if (isa<kernel::PackedFp4ProjectionOp>(use.getOwner())) {
            constexpr const char *ports[]={"page_activation","packed_e2m1_weight","e8m0_block_scale"};
            add(ports[i]);
        } else if (isa<kernel::MoeOp>(use.getOwner())) {
            constexpr const char *ports[]={"hidden","router_weight","expert_gate_up_weight","expert_down_weight"};
            add(i<4?ports[i]:"routing_parameter");
        }
    }
    const auto type=dyn_cast<RankedTensorType>(arg.getType());
    if (type && type.getRank()==2 && (type.getElementType().isBF16() || type.getElementType().isF16()) &&
        type.getDimSize(1)%model.throughput().mxm_rows==0) {
        if (uses([](OpOperand &u){return isa<kernel::RmsNormOp>(u.getOwner()) && u.getOperandNumber()==0;})) {
            const bool planar=usesWideNorm(f,type,model);
            add(planar ? "streaming_norm_ingress" : "feedback_norm_ingress");
        } else add("native_16bit_ingress");
    }
    if (uses([](OpOperand &u){return isa<kernel::RmsNormOp>(u.getOwner()) && u.getOperandNumber()==1;}))
        add("norm_gain");
    if (uses([](OpOperand &u){return isa<kernel::GatedDeltaRuleOp>(u.getOwner());}))
        add("delta_rule_port");
    if (!arg.use_empty() && llvm::all_of(arg.getUses(),[](OpOperand &u) {
            auto m=dyn_cast<kernel::MatmulOp>(u.getOwner());
            return m && nativeProjectionTypes(m);
        })) add("w8a16_projection_port");
    if (!arg.use_empty() && llvm::all_of(arg.getUses(),[](OpOperand &u){
            return isa<kernel::VectorAluOp,kernel::ScaledMatvecOp>(u.getOwner());
        })) add("vxm_operand");
    return b.getArrayAttr(roles);
}

mlir::DictionaryAttr flashTileResources(mlir::Builder &b, mlir::DictionaryAttr config,
                                        const target::LPUTargetModel &model) {
    auto strategy=config.getAs<mlir::StringAttr>("attention_strategy");
    if (!strategy || strategy.getValue()!="flash_tile") return {};
    const auto integer=[&](StringRef key) {
        auto a=config.getAs<IntegerAttr>(key);
        if (!a) throw std::runtime_error("Flash Plan is missing "+key.str());
        return a.getInt();
    };
    const auto times=[](int64_t a,int64_t b) {
        int64_t result;
        if (llvm::MulOverflow(a,b,result)) throw std::runtime_error("Flash tile dimensions overflow");
        return result;
    };
    const int64_t q=integer("seq_len"),h=integer("query_heads"),kh=integer("kv_heads"),d=integer("head_dim");
    if (q<=0 || kh<=0 || h<=0 || h%kh || d<=0) throw std::runtime_error("invalid Flash tile dimensions");
    const int64_t rows=times(q,h/kh), pairs=kh/2, tiles=rows/32;
    if (model.throughput().mxm_rows!=32 || model.throughput().mxms_per_hemisphere!=1 ||
        model.memory().hemispheres!=2 || model.memory().banks_per_slice<2 || kh%2 || rows%32 ||
        integer("kv_seq_len")!=32 || integer("actual_kv_len")!=32 || d%32 ||
        model.throughput().mxm_weight_buffers<2 || !model.supports_mxm_weight_activation_overlap())
        throw std::runtime_error("Flash tile geometry is incompatible with the target or attention shape");
    NamedAttrList resources;
    auto add=[&](StringRef name,int64_t planes,int64_t words,StringRef role={}) {
        NamedAttrList p;
        p.set("kind",b.getStringAttr(name=="causal_mask" ? "fp16_causal_mask_tile" :
                                    planes==4 ? "fp32_quad_planar" : "fp16_pair_planar"));
        p.set("hemisphere",b.getStringAttr("both"));
        p.set("word_planes",b.getI64IntegerAttr(planes));
        p.set("words",b.getI64IntegerAttr(words));
        if (!role.empty()) {
            const bool query=role=="flash_query" || role=="flash_context";
            p.set("dense_attention_role",b.getStringAttr(role));
            p.set("heads",b.getI64IntegerAttr(query?h:kh));
            p.set("head_dim",b.getI64IntegerAttr(d));
            p.set("token_stride",b.getI64IntegerAttr(query?q:32));
            p.set("query_heads_per_kv",b.getI64IntegerAttr(h/kh));
            p.set("flash_query_rows",b.getI64IntegerAttr(rows));
            if (auto major=config.getAs<BoolAttr>("query_head_major")) p.set("query_head_major",major);
        }
        resources.set(name,p.getDictionary(b.getContext()));
    };
    add("query",2,times(times(pairs,rows),d/32),"flash_query");
    add("key",2,times(pairs,d),"flash_key");
    add("value",2,times(pairs,d),"flash_value");
    add("score",2,32); add("score_alt",2,32); add("scaled",2,32);
    add("causal_mask",2,31); add("exp",4,32); add("inverse",4,1);
    add("context",2,times(times(pairs,tiles),d),"flash_context");
    if (auto sink=config.getAs<BoolAttr>("has_sink_tensor");sink && sink.getValue())
        add("sink",4,times(2*pairs,tiles));
    return resources.getDictionary(b.getContext());
}

// State, contraction and epilogue ports share a channel-word layout. Keep
// the temporary broadcast tables in the same resource list as the SSA ports.
// The direct scan uses the fixed C0/C1 chain on mirrored local MEM. Record
// the persistent state, controls and reduction scratch before choosing slices.
static ArrayAttr deltaRuleResources(Function f, const target::LPUTargetModel &model) {
    Builder b(f.getContext());
    SmallVector<Attribute> choices;
    auto module=f->getParentOfType<ModuleOp>();
    auto flag=[&](StringRef name) {
        auto field=module->getAttrOfType<BoolAttr>(name);
        return field && field.getValue();
    };
    for (auto op:f.getOps<kernel::GatedDeltaRuleOp>()) {
        NamedAttrList choice,ports;
        auto q=op.getQuery().getType(), state=op.getInitialState().getType();
        const int64_t tokens=q.getDimSize(0), heads=op.getHeads(), kd=op.getKeyDim(), vd=op.getValueDim();
        const bool native=op->hasAttr("native_chunkwise_bf16");
        const bool reload=!native && tokens==1 && flag("ftlpu.vector_bf16_spill");
        const bool partition=!native && heads%2==0 && flag("ftlpu.gdn_partition_heads");
        choice.set("strategy",b.getStringAttr(native?"native_chunkwise_bf16":reload?"decode_bf16_reload":"fixed_port_scan"));
        const bool mxmRetrieval=reload && flag("ftlpu.gdn_decode_retrieval_mxm");
        const bool prefetch=!native && flag("ftlpu.gdn_prefetch_next_state");
        if (mxmRetrieval && (partition || kd!=128))
            throw std::runtime_error("GDN MXM retrieval requires mirrored 128-wide heads");
        if (prefetch && (!partition || f.getNumArguments()!=7 || f.getArgument(6).getType()!=state))
            throw std::runtime_error("GDN next-state prefetch requires partitioned heads and a matching seventh input");
        choice.set("mxm_retrieval",b.getBoolAttr(mxmRetrieval));
        choice.set("prefetch_next_state",b.getBoolAttr(prefetch));
        choice.set("partition_heads",b.getBoolAttr(partition));
        auto port=[&](StringRef role,StringRef kind,StringRef side,int64_t planes,int64_t words) {
            if (words<=0 || words>model.memory().sram_depth_rows)
                throw std::runtime_error("GDN Plan exceeds MEM row capacity for "+role.str());
            ports.set(role,b.getDictionaryAttr({
                b.getNamedAttr("kind",b.getStringAttr(kind)),b.getNamedAttr("hemisphere",b.getStringAttr(side)),
                b.getNamedAttr("word_planes",b.getI64IntegerAttr(planes)),b.getNamedAttr("words",b.getI64IntegerAttr(words))}));
        };
        if (!native) {
            const int64_t word=model.memory().bytes_per_word;
            // K uses scalar broadcasts. Only V occupies packed words; the
            // last partial word must not contain lanes from another head.
            if (word<=0 || (heads>1 && vd%word) || tokens<=0 ||
                !state.getElementType().isF32() || !q.getElementType().isBF16())
                throw std::runtime_error("fixed-port GDN requires BF16 vectors, FP32 state and independently addressable V heads");
            const int64_t columns=(vd+word-1)/word;
            auto add=[&](StringRef role,StringRef kind,int64_t planes,int64_t words) {
                port(role,kind,"both",planes,words);
            };
            const int64_t localHeads=partition?heads/2:heads;
            const int64_t vectorWords=localHeads*columns,stateWords=vectorWords*kd;
            add("query","fp16_scalar_broadcast_planar",2,q.getNumElements());
            add("key","fp16_scalar_broadcast_planar",2,q.getNumElements());
            add("value","fp16_pair_planar",2,tokens*heads*columns);
            add("decay","fp32_scalar_broadcast_planar",4,tokens*heads);
            add("beta","fp32_scalar_broadcast_planar",4,tokens*heads);
            for (StringRef role:{"initial_state","final_state"})
                add(role,partition?"token_partition_planar":"fp32_quad_planar",4,stateWords);
            add("output",partition?"column_partition_planar":"fp16_pair_planar",2,tokens*vectorWords);
            for (StringRef role:{"decayed","product","remembered","delta"})
                add(role,"fp32_quad_planar",4,(role=="decayed" || role=="product")?stateWords:vectorWords);
        } else {
            // The existing chunk kernel has a mirrored scratch ABI and single-sided public edges.
            for (StringRef role:{"query","key"}) port(role,"fp16_pair_planar","east",2,tokens*heads*(kd/32));
            for (StringRef role:{"value","output"}) port(role,"fp16_pair_planar","east",2,tokens*heads*(vd/32));
            for (StringRef role:{"decay","beta"}) port(role,"fp32_scalar_broadcast_planar","east",4,tokens*heads);
            port("initial_state","fp32_quad_planar","east",4,heads*kd*(vd/32));
            port("final_state","fp32_quad_planar","west",4,heads*kd*(vd/32));
            for (auto [id,request]:llvm::enumerate(analysis::native_gdn_workspace()))
                port("arena_"+std::to_string(id),"fp16_pair_planar","both",2,request.rows);
        }
        choice.set("ports",ports.getDictionary(b.getContext()));
        choices.push_back(choice.getDictionary(b.getContext()));
    }
    return choices.empty()?ArrayAttr{}:b.getArrayAttr(choices);
}

static DictionaryAttr scaledMatvecResources(kernel::ScaledMatvecOp op,
                                            const target::LPUTargetModel &model) {
    Builder b(op.getContext());
    NamedAttrList resources;
    const auto m=op.getMatrix().getType(), d=op.getScale().getType();
    const auto k=op.getVector().getType(), p=op.getProduct().getType();
    const int64_t lanes=model.memory().bytes_per_word;
    if (lanes!=32 || model.throughput().mxm_weight_buffers<2)
        throw std::runtime_error("scaled_matvec requires 32 lanes and two weight buffers");
    auto add=[&](StringRef role,RankedTensorType type) {
        const int64_t planes=type.getElementType().isF32()?4:2;
        const int64_t cols=type.getDimSize(1);
        int64_t words;
        if (cols<=0 || type.getDimSize(0)<=0 ||
            llvm::MulOverflow(type.getDimSize(0),1+(cols-1)/lanes,words))
            throw std::runtime_error("invalid scaled_matvec tile size for "+role.str());
        resources.set(role,b.getDictionaryAttr({
            b.getNamedAttr("kind",b.getStringAttr(planes==4?"fp32_quad_planar":"fp16_pair_planar")),
            b.getNamedAttr("hemisphere",b.getStringAttr("both")),
            b.getNamedAttr("word_planes",b.getI64IntegerAttr(planes)),
            b.getNamedAttr("words",b.getI64IntegerAttr(words))}));
    };
    add("matrix_placement",m); add("scale_placement",d); add("vector_placement",k);
    add("scaled_placement",m); add("product_placement",p);
    auto broadcast=RankedTensorType::get({d.getDimSize(1),lanes},d.getElementType());
    add("scale_table",broadcast);
    if (!op.getEpilogue().empty()) {
        add("value_placement",cast<RankedTensorType>(op.getEpilogue()[0].getType()));
        add("coefficient_placement",d); add("correction_placement",p); add("coefficient_table",broadcast);
        if (op.getCorrection().size()>=2) {
            add("updated_placement",m);
            auto ingress=op->getParentOfType<ModuleOp>()->getAttrOfType<BoolAttr>("ftlpu.vector_fp32_ingress");
            const bool full=ingress && ingress.getValue() && m.getElementType().isF32();
            auto rows=RankedTensorType::get({p.getDimSize(1),lanes},full?b.getF32Type():b.getBF16Type());
            add("correction_table",rows);
            if (k.getDimSize(0)>1) add("correction_table_alt",rows);
            if (op.getEpilogue().size()==3) {
                add("query_placement",k); add("readout_placement",p);
            }
        }
    }
    return resources.getDictionary(b.getContext());
}
static ArrayAttr contractionResources(Function f,const target::LPUTargetModel &model) {
    SmallVector<Attribute> resources;
    for (auto op:f.getOps<kernel::ScaledMatvecOp>()) resources.push_back(scaledMatvecResources(op,model));
    return resources.empty()?ArrayAttr{}:ArrayAttr::get(f.getContext(),resources);
}

DictionaryAttr denseAttentionResources(Builder &b, DictionaryAttr config, const target::LPUTargetModel &model) {
    auto get=[&](StringRef name) {
        auto field=config.getAs<IntegerAttr>(name);
        if (!field) throw std::runtime_error("missing dense attention dimension "+name.str());
        return field.getInt();
    };
    const auto q=get("seq_len"), k=get("kv_seq_len"), h=get("query_heads"), kv=get("kv_heads"), d=get("head_dim");
    const auto &hw=model.throughput();
    if (hw.mxm_rows!=32 || hw.lanes_per_tile!=8 || hw.tile_rows!=4 ||
        model.memory().hemispheres!=2 || model.memory().banks_per_slice<2 || q<=0 || (q!=1 && q%32) ||
        k<=0 || k%32 || h<=0 || kv<=0 || h%kv || (d!=32 && d!=64 && d!=128 && d!=512))
        throw std::runtime_error("unsupported dense attention port geometry");
    auto product=[](std::initializer_list<int64_t> factors) {
        int64_t value=1;
        for (auto f:factors) if (llvm::MulOverflow(value,f,value))
            throw std::runtime_error("dense attention port size overflows");
        return value;
    };
    const int64_t blocks=d/32, half=std::max<int64_t>(1,blocks/2), queryTiles=q==1 ? 1 : q/32;
    const int64_t stride=queryTiles*32, contextWords=product({h,q,blocks});
    const bool paired=contextWords<=model.memory().sram_depth_rows/2;
    NamedAttrList ports;
    auto add=[&](StringRef name,StringRef kind,int64_t planes,int64_t words,int64_t heads,int64_t tokenStride,
                 StringRef role={}) {
        NamedAttrList port;
        port.set("kind",b.getStringAttr(kind)); port.set("dtype",b.getStringAttr("bf16"));
        port.set("hemisphere",b.getStringAttr("both"));
        port.set("words",b.getI64IntegerAttr(words)); port.set("word_planes",b.getI64IntegerAttr(planes));
        port.set("heads",b.getI64IntegerAttr(heads)); port.set("head_dim",b.getI64IntegerAttr(d));
        port.set("query_heads_per_kv",b.getI64IntegerAttr(h/kv)); port.set("token_stride",b.getI64IntegerAttr(tokenStride));
        if (!role.empty()) port.set("dense_attention_role",b.getStringAttr(role));
        // Conventional attention finishes QK, softmax and the probability
        // transpose before PV begins. These ports have no queue use in PV.
        if (lastUseBeforePv(name))
            port.set("last_use_before_pv",b.getUnitAttr());
        if (name=="query" || name=="key") port.set("reduction_split",b.getI64IntegerAttr(half));
        if (name=="context") {
            port.set("mirrored",b.getBoolAttr(true)); port.set("head_block_packed",b.getBoolAttr(paired));
            port.set("hemisphere_paired",b.getBoolAttr(paired));
        }
        ports.set(name,port.getDictionary(b.getContext()));
    };
    add("query","fp16_query_iw",16,product({h,half,queryTiles,4}),h,stride,"query");
    add("key","fp16_head_planar",4,product({kv,half,k}),kv,k,"key");
    add("value","fp16_value_x16",32,product({kv,blocks,k/32,4}),kv,k,"value");
    for (StringRef name:{"score","score_mxm1","exp","exp_mxm1"})
        add(name,"fp16_score_block",4,product({h,queryTiles,k}),h,stride);
    for (StringRef name:{"causal_mask","causal_mask_mxm1"}) add(name,"fp16_causal_mask_tile",2,31,h,stride);
    add("probability_pack","fp16_probability_x16",16,product({h,queryTiles,k/8}),h,stride);
    add("probability_diagonal","fp16_probability_diagonal",16,product({h,queryTiles,k/32,4}),h,stride);
    add("context",paired?"fp16_pair_planar":"fp16_head_planar",paired?2*std::min<int64_t>(kv,2):2*blocks,paired?contextWords:h*q,h,q,"context");
    return ports.getDictionary(b.getContext());
}

static DictionaryAttr nativeDenseResources(Function f,const target::LPUTargetModel &model) {
    auto cores=f.getOps<kernel::AttentionCoreOp>();
    if (!llvm::hasSingleElement(cores)) return {};
    auto core=*cores.begin();
    auto strategy=core.getConfig().getAs<StringAttr>("attention_strategy");
    if (strategy && strategy.getValue()=="flash_tile") return {};
    Builder b(f.getContext());
    return denseAttentionResources(b,core.getConfig(),model);
}

static DictionaryAttr nativeFlashResources(Function f, const target::LPUTargetModel &model) {
    auto cores=f.getOps<kernel::AttentionCoreOp>();
    if (!llvm::hasSingleElement(cores)) return {};
    Builder b(f.getContext());
    return flashTileResources(b,(*cores.begin()).getConfig(),model);
}

// Select the existing L2 implementation and describe all of its buffers before
// the Tensor binder chooses slices, bank numbers or rows.
static ArrayAttr l2Resources(Function f,const target::LPUTargetModel &model) {
    Builder b(f.getContext());
    SmallVector<Attribute> tables;
    auto module=f->getParentOfType<ModuleOp>();
    auto wide=module->getAttrOfType<BoolAttr>("ftlpu.sxm_wide");
    auto legacy=module->getAttrOfType<BoolAttr>("ftlpu.norm_distributed16");
    for (auto op:f.getOps<kernel::L2NormOp>()) {
        const auto type=op.getInput().getType();
        const int64_t rows=type.getDimSize(0), width=type.getDimSize(1);
        const auto &hw=model.throughput();
        if (hw.mxm_rows!=32 || hw.lanes_per_tile!=8 || rows<=0 || rows%32 || width<=0 || width%32)
            throw std::runtime_error("L2Norm requires tile-aligned rows and width on a 32x8 target");
        const bool planar=wide && wide.getValue() && !(legacy && legacy.getValue()) && rows==32 &&
            hw.tile_rows==4 && model.memory().bytes_per_word==32 && width<model.memory().words_per_bank;
        int64_t elements;
        if (llvm::MulOverflow(rows,width,elements)) throw std::runtime_error("L2Norm domain overflows");
        const int64_t words=planar?width:elements/(32*8);
        const auto publicLayout=planar?"fp16_pair_planar":"fp16_mxm_distributed_16";
        const auto replayLayout=planar?"fp16_pair_planar":"fp16_vxm_distributed_16";
        NamedAttrList roles;
        auto add=[&](StringRef name,StringRef layout,int64_t n) {
            roles.set(name,b.getDictionaryAttr({b.getNamedAttr("kind",b.getStringAttr(layout)),
                b.getNamedAttr("hemisphere",b.getStringAttr("both")),
                b.getNamedAttr("word_planes",b.getI64IntegerAttr(planar?2:16)),
                b.getNamedAttr("words",b.getI64IntegerAttr(n))}));
        };
        add("input_allocations",publicLayout,words);
        add("result_allocations",publicLayout,words);
        add("replay",replayLayout,words+rows/32);
        if (!planar) add("feedback_output",replayLayout,words);
        tables.push_back(roles.getDictionary(b.getContext()));
    }
    return tables.empty()?ArrayAttr{}:b.getArrayAttr(tables);
}

// Select the native VXM operand layout from SSA shapes. Allocation consumes
// this choice after the tile's argument and result ports have been verified.
static StringAttr vectorOperandLayout(Function f) {
    auto ops=f.getOps<kernel::VectorAluOp>();
    if (ops.empty()) return {};
    auto scalar=f->getAttrOfType<BoolAttr>("ftlpu.vector_scalar_layout");
    auto update=f->getAttrOfType<BoolAttr>("ftlpu.vector_packed_update");
    auto canPack=[](kernel::VectorAluOp op) {
        auto axis=op->getAttrOfType<IntegerAttr>("reduction_axis");
        if (op.getReduce() && axis && axis.getInt()==0) return true;
        if (llvm::StringSwitch<bool>(op.getKind())
                .Case("head_last_row_scale_transpose",true).Case("head_cross_product",true).Case("gram_row_scale",true)
                .Case("head_mask",true).Case("cross_gram",true).Case("weighted_gram",true).Case("unit_lower_solve",true)
                .Case("unit_lower_solve_blocked",true).Case("head_scale",true).Case("unit_lower_inverse",true).Case("head_matmul",true)
                .Default(false)) return true;
        const auto lhs=op.getLhs().getType(),rhs=op.getRhs().getType();
        return !op.getReduce() && (op.getUseImmediate() ||
            (lhs.getDimSize(1)==rhs.getDimSize(1) && (lhs.getDimSize(0)==rhs.getDimSize(0) || rhs.getDimSize(0)==1)));
    };
    const bool packed=!(scalar && scalar.getValue()) && ((update && update.getValue()) || llvm::all_of(ops,canPack));
    return StringAttr::get(f.getContext(),packed ? "channel_words" : "broadcast_elements");
}

// A scalar row reduction needs an accumulator issue to reset the row and
// a timed drain. The same chain descriptor drives a standalone dot product
// and a reduction that is part of a longer vector program.
static bool standaloneScalarReduction(Function f) {
    const auto stages=f.getOps<kernel::VectorAluOp>();
    if (f.front().getOperations().size()!=2 || !llvm::hasSingleElement(stages)) return false;
    auto op=*stages.begin();
    auto axis=op->getAttrOfType<IntegerAttr>("reduction_axis");
    return op.getReduce() && (op.getKind()=="multiply" || op.getKind()=="reduce_sum") &&
           (!axis || axis.getInt()==1) && vectorOperandLayout(f).getValue()!="channel_words";
}

// Select issue chains and RNE spill boundaries on a logical copy. Each stage
// exposes both operand ports, including any external value shared by stages.
static ArrayAttr ordinaryVectorChains(Function f, const target::LPUTargetModel &model,
                                      std::optional<ArrayAttr> saved = std::nullopt) {
    auto original=f.getOps<kernel::VectorAluOp>();
    const auto count=std::distance(original.begin(),original.end());
    const bool nativeSilu = model.throughput().native_vxm_activations && count==1 && (*original.begin()).getKind()=="silu";
    if ((count<2 && !nativeSilu && !standaloneScalarReduction(f)) || size_t(count+1)!=f.front().getOperations().size()) return {};
    const bool weightedProduct=(*original.begin()).getKind()=="head_last_row_scale_transpose";
    if (weightedProduct) {
        SmallVector<kernel::VectorAluOp> stages(original.begin(),original.end());
        auto wide=f->getParentOfType<ModuleOp>()->getAttrOfType<BoolAttr>("ftlpu.sxm_wide");
        if (count>3 || !wide || !wide.getValue() || model.memory().bytes_per_word!=32 ||
            vectorOperandLayout(f).getValue()!="channel_words" ||
            schedule::vectorIssueColumns(stages,true).size()!=stages.size()) return {};
    }
    for (auto op:original)
        if (!weightedProduct && !nativeSilu &&
            !(f->hasAttrOfType<UnitAttr>("ftlpu.column_swiglu") && op.getKind()=="silu") &&
            !llvm::StringSwitch<bool>(op.getKind())
                .Case("add",true).Case("subtract",true).Case("multiply",true).Case("negate",true)
                .Case("max",true).Case("min",true).Case("exp",true).Case("log",true)
                .Case("reciprocal",true).Case("rsqrt",true).Case("bypass",true).Case("cast",true)
                .Case("reduce_sum",true).Default(false))
            return {};
    auto module=f->getParentOfType<ModuleOp>();
    OwningOpRef<ModuleOp> scope=ModuleOp::create(f.getLoc());
    (*scope)->setAttrs(module->getAttrs());
    Function work=f.clone();
    scope->push_back(work);
    SmallVector<kernel::VectorAluOp> ops;
    for (auto op:work.getOps<kernel::VectorAluOp>()) ops.push_back(op);
    Builder b(f.getContext());
    const bool packed=vectorOperandLayout(f).getValue()=="channel_words";
    auto flag=[](Operation *o,StringRef name){auto a=o->getAttrOfType<BoolAttr>(name);return a && a.getValue();};
    const bool update=flag(f,"ftlpu.vector_packed_update");
    bool both=update || f->hasAttr("ftlpu.vector_bf16_spill") || f->hasAttr("ftlpu.vector_fixed_ports") ||
              (!packed && flag(module,"ftlpu.vector_fp32_ingress"));
    for (auto stage:ops) {
        auto axis=stage->getAttrOfType<IntegerAttr>("reduction_axis");
        both |= (stage.getReduce() && axis && axis.getInt()==0) || (!packed && stage->hasAttr("ftlpu.vector_require_fp32"));
    }
    // These scalar chains used a variable first/last accumulator control.
    // The fixed-port ISA resets on its own issue and drains the last value
    // with a timed MEM write. Its two input fabrics are mirrored; a terminal
    // result can still keep the single West home used by the graph.
    const bool fixedScalar=!packed && !both &&
        llvm::any_of(ops,[](auto stage) { return stage.getReduce(); });
    if (fixedScalar)
        for (auto stage:ops) stage->setAttr("ftlpu.vector_scalar_fixed_io",b.getUnitAttr());
    if (saved && (!*saved || saved->size() != ops.size()))
        throw std::runtime_error("saved VXM chain stages conflict with Kernel stage count");
    // An independently supplied Plan can legally stop a chain before the next
    // operation. Validate the chosen group in isolation, without considering
    // later stages when checking its ALU ports and Previous dependencies.
    auto groupColumns = [&](size_t first) {
        auto candidates = llvm::ArrayRef(ops).drop_front(first);
        if (!saved) return schedule::vectorIssueColumns(candidates, packed);
        auto descriptor = dyn_cast<DictionaryAttr>((*saved)[first]);
        auto columns = descriptor ? descriptor.getAs<DenseI64ArrayAttr>("columns") : DenseI64ArrayAttr{};
        if (!columns || columns.empty() || size_t(columns.size()) > candidates.size() ||
            (weightedProduct && size_t(columns.size()) != candidates.size()))
            throw std::runtime_error("saved VXM chain stages conflict with Kernel group length");
        auto legal = schedule::vectorIssueColumns(candidates.take_front(columns.size()), packed);
        if (!llvm::equal(legal, columns.asArrayRef()))
            throw std::runtime_error("saved VXM chain stages conflict with ALU or operand ports");
        return legal;
    };
    SmallVector<bool> rounded(ops.size(),false);
    if (f->hasAttr("ftlpu.vector_bf16_spill") && flag(module,"ftlpu.vector_bf16_rne_spill")) {
        for (size_t i=0;i<ops.size();) {
            i+=groupColumns(i).size();
            auto stage=ops[i-1]; auto result=stage.getResult(); auto type=result.getType();
            if (type.getElementType().isF32() && !stage->hasAttr("ftlpu.vector_require_fp32") &&
                llvm::none_of(result.getUsers(),[](Operation *use){return isa<func::ReturnOp>(use);})) {
                rounded[i-1]=true;
                result.setType(RankedTensorType::get(type.getShape(),b.getBF16Type()));
            }
        }
    }
    const int64_t lanes=model.memory().bytes_per_word;
    auto port=[&](RankedTensorType t, StringRef partition={}, bool halfRows=false, bool terminal=false) {
        int64_t cols=t.getDimSize(1),words;
        const int64_t planes=t.getElementType().isF32()?4:2;
        const bool channels=packed && !(update && cols==1);
        if (cols<=0 || lanes<=0 || t.getDimSize(0)<=0 ||
            llvm::MulOverflow(t.getDimSize(0),channels?1+(cols-1)/lanes:cols,words))
            throw std::runtime_error("invalid VXM chain width");
        return b.getDictionaryAttr({b.getNamedAttr("kind",b.getStringAttr(!partition.empty()?partition:channels?
            (planes==4?"fp32_quad_planar":"fp16_pair_planar"):(planes==4?"fp32_scalar_broadcast_planar":"fp16_scalar_broadcast_planar"))),
            b.getNamedAttr("hemisphere",b.getStringAttr((weightedProduct || both || (fixedScalar && !terminal))?"both":"west")),b.getNamedAttr("word_planes",b.getI64IntegerAttr(planes)),
            b.getNamedAttr("words",b.getI64IntegerAttr(halfRows ? words/2 : words))});
    };
    SmallVector<Attribute> result;
    for (size_t first=0;first<ops.size();) {
        auto columns=groupColumns(first);
        for (size_t j=0;j<columns.size();++j) {
            auto stage=ops[first+j];
            const bool cross=weightedProduct && stage.getKind()=="head_cross_product";
            const bool readout=weightedProduct && stage.getKind()=="head_matmul";
            StringRef lhsLayout=cross?"token_partition_planar":readout?"token_partition_east_first_planar":"";
            StringRef rhsLayout=(cross || readout)?"token_partition_east_first_planar":"";
            StringRef drainLayout=(cross || readout)?"token_partition_planar":"";
            auto ports=b.getDictionaryAttr({b.getNamedAttr("ftlpu.vector_lhs_placement",port(stage.getLhs().getType(),lhsLayout)),
                b.getNamedAttr("ftlpu.vector_rhs_placement",port(stage.getRhs().getType(),rhsLayout)),
                b.getNamedAttr("ftlpu.vector_result_placement",port(stage.getResult().getType(),drainLayout,cross,
                   llvm::all_of(stage.getResult().getUsers(),[](Operation *user){return isa<func::ReturnOp>(user);})))});
            NamedAttrList descriptor({b.getNamedAttr("ports",ports),
                b.getNamedAttr("columns",b.getDenseI64ArrayAttr(j?llvm::ArrayRef<int64_t>{}:llvm::ArrayRef<int64_t>(columns))),
                b.getNamedAttr("round_bf16",b.getBoolAttr(rounded[first+j]))});
            if (fixedScalar) descriptor.set("fixed_scalar_io",b.getUnitAttr());
            result.push_back(descriptor.getDictionary(b.getContext()));
        }
        first+=columns.size();
    }
    return b.getArrayAttr(result);
}

// Long BF16 K tiles have two mirrored matrix ports, a partitioned FP32
// drain, and optionally a VXM add fed by the MXM product and the old sum.
static ArrayAttr kTilePorts(Function f,const target::LPUTargetModel &model) {
    auto ops=f.getOps<kernel::VectorAluOp>();
    auto count=std::distance(ops.begin(),ops.end());
    if (count<1 || count>3 || size_t(count+1)!=f.front().getOperations().size()) return {};
    auto product=*ops.begin();
    auto precision=product->getAttrOfType<StringAttr>("mxm_precision");
    auto lhs=product.getLhs().getType(), rhs=product.getRhs().getType(), dst=product.getResult().getType();
    const int64_t lanes=model.memory().bytes_per_word;
    if (product.getKind()!="head_matmul" || !precision || precision.getValue()!="bf16" ||
        lanes!=32 || model.throughput().mxm_rows!=lanes || lhs.getRank()!=2 || rhs.getRank()!=2 ||
        dst.getRank()!=2 || !lhs.getElementType().isBF16() || !rhs.getElementType().isBF16() ||
        !(dst.getElementType().isF32() || (count==1 && lhs.getDimSize(1)>lanes &&
                                          dst.getElementType().isBF16()))) return {};
    const auto k=lhs.getDimSize(1);
    const auto columns=rhs.getDimSize(1);
    if (k<lanes || k%lanes || k>std::numeric_limits<int64_t>::max()/2 ||
        lhs.getDimSize(0)!=2*lanes || rhs.getDimSize(0)!=2*k ||
        dst.getDimSize(0)!=2*lanes || dst.getDimSize(1)!=columns) return {};
    // One K32 PV product reads head-partitioned operands. A longer K
    // contraction reads mirrored operands and can fold the previous sum.
    if (k==lanes) {
        if (columns!=lanes && columns!=2*lanes) return {};
    } else if (columns!=lanes) return {};
    if (count>=2) {
        auto sum=*std::next(ops.begin());
        if (!kernel::isNativeMatmulAdd(product,sum)) return {};
        if (count==3 && !kernel::isNativeMatmulCast(sum,*std::next(ops.begin(),2))) return {};
    }
    Builder b(f.getContext());
    auto port=[&](RankedTensorType t,StringRef kind) {
        return b.getDictionaryAttr({b.getNamedAttr("kind",b.getStringAttr(kind)),
            b.getNamedAttr("hemisphere",b.getStringAttr("both")),
            b.getNamedAttr("word_planes",b.getI64IntegerAttr(t.getElementType().isF32()?4:2)),
            b.getNamedAttr("words",b.getI64IntegerAttr(t.getDimSize(0)*(t.getDimSize(1)/lanes)))});
    };
    SmallVector<Attribute> stages;
    for (auto op:ops) {
        auto inputKind=op!=product?"fp32_quad_planar":
            k==lanes?"token_partition_planar":"fp16_pair_planar";
        stages.push_back(b.getDictionaryAttr({
            b.getNamedAttr("ftlpu.vector_lhs_placement",port(op.getLhs().getType(),inputKind)),
            b.getNamedAttr("ftlpu.vector_rhs_placement",port(op.getRhs().getType(),inputKind)),
            b.getNamedAttr("ftlpu.vector_result_placement",port(op.getResult().getType(),"token_partition_east_first_planar"))}));
    }
    return b.getArrayAttr(stages);
}

// The weighted BF16 keys feed the MXM activation stream within the fused
// head product. This intermediate has no consumer-visible SRAM address.
static bool forwardsWeightedKeys(Value value, Operation *consumer, ModuleOp plan) {
    auto scale=value.getDefiningOp<kernel::VectorAluOp>();
    auto product=dyn_cast<kernel::VectorAluOp>(consumer);
    return scale && product && scale.getKind()=="head_last_row_scale_transpose" &&
        product.getKind()=="head_cross_product" && product.getLhs()==value && value.hasOneUse() &&
        plan->hasAttr("ftlpu.plan.vector_chains");
}
static DictionaryAttr weightedKeyPorts(Builder &b) {
    return b.getDictionaryAttr({
        b.getNamedAttr("source",b.getStringAttr("vxm_bf16_result")),
        b.getNamedAttr("destination",b.getStringAttr("mxm_activation"))});
}

// The score producer and radix reader have one supported FP32 ABI. Keep
// page geometry and the dynamic compaction threshold in the saved contract.
static bool csa2ScoreEdge(Value value, Operation *consumer) {
    return value.getDefiningOp<kernel::IndexerScoreOp>() && isa<kernel::Top512IndicesOp>(consumer);
}
static StringRef csa2ValueLayout(Value value) {
    if (value.getDefiningOp<kernel::IndexerScoreOp>()) return "fp32_quad_planar";
    if (value.getDefiningOp<kernel::Top512IndicesOp>()) return "radix_index_rows";
    for (auto &use : value.getUses()) {
        if (isa<kernel::Top512IndicesOp>(use.getOwner())) return "fp32_quad_planar";
        if (isa<kernel::IndexerScoreOp>(use.getOwner())) {
            constexpr const char *layouts[]{"direct16_query_words", "direct16_key_columns", "fp32_head_broadcast"};
            return layouts[use.getOperandNumber()];
        }
    }
    return {};
}
static DictionaryAttr scoreWordDomain(Value value, Builder &b) {
    auto n = cast<RankedTensorType>(value.getType()).getDimSize(0);
    return b.getDictionaryAttr({
        b.getNamedAttr("relative_word_offset", b.getI64IntegerAttr(0)),
        b.getNamedAttr("word_count", b.getI64IntegerAttr(n / software::runtime::csa2::lanes)),
        b.getNamedAttr("byte_planes", b.getI64IntegerAttr(4))});
}
static DictionaryAttr csa2Geometry(Operation *op, const target::LPUTargetModel &model,
                                   DictionaryAttr saved = {}) {
    namespace c = software::runtime::csa2;
    auto score = dyn_cast<kernel::IndexerScoreOp>(op);
    auto top = dyn_cast<kernel::Top512IndicesOp>(op);
    if (!score && !top) return {};
#if !FTLPU_HAS_CSA2_RADIX
    throw std::runtime_error("CSA2 Plan requires the LPU32 radix runtime for this target");
#else
    Builder b(op->getContext());
    if (model.to_attribute(b.getContext()) != target::LPUTargetModel{}.to_attribute(b.getContext()))
        throw std::runtime_error("CSA2 fixed ports require the configured LPU32 target");
    auto n = (score ? score.getScores().getType() : top.getScores().getType()).getDimSize(0);
    if (n < 512 || n > 16384 || n % 128)
        throw std::runtime_error("CSA2 requires 512..16384 candidates in groups of 128");
    NamedAttrList geometry;
    geometry.set("scores", b.getStringAttr("west_fp32_candidate_words"));
    geometry.set("candidate_lanes", b.getI64IntegerAttr(c::lanes));
    if (score) {
        auto q = score.getQuery().getType();
        c::IndexerShape shape{unsigned(n), unsigned(q.getDimSize(0)), unsigned(q.getDimSize(1))};
        const auto capacity = c::indexer_page_groups(shape);
        int64_t groups = std::min<unsigned>(capacity, shape.candidates / c::lanes);
        if (saved) {
            auto value = saved.getAs<IntegerAttr>("groups_per_page");
            if (!value || !value.getType().isInteger(64) ||
                value.getInt() < 1 || value.getInt() > capacity)
                throw std::runtime_error("invalid saved CSA2 groups_per_page");
            groups = value.getInt();
        }
        geometry.set("groups_per_page", b.getI64IntegerAttr(groups));
        const auto available = model.throughput().mxm_weight_buffers;
        int64_t buffers = std::min<int64_t>(2, available);
        if (saved) {
            auto value = saved.getAs<IntegerAttr>("weight_buffers");
            if (!value || !value.getType().isInteger(64) ||
                value.getInt() < 1 || value.getInt() > buffers)
                throw std::runtime_error("invalid saved CSA2 weight_buffers");
            buffers = value.getInt();
        }
        geometry.set("weight_buffers", b.getI64IntegerAttr(buffers));
        geometry.set("roles", b.getStrArrayAttr({"query","keys","head_weights","dots","scores"}));
    } else {
        int64_t limit = 64;
        if (saved) {
            auto value = saved.getAs<IntegerAttr>("pack_limit");
            if (!value || value.getInt() < 0 || value.getInt() > 16384)
                throw std::runtime_error("invalid saved radix packing threshold");
            limit = value.getInt();
        }
        geometry.set("pack_limit", b.getI64IntegerAttr(limit));
        geometry.set("roles", b.getStrArrayAttr({"scores","candidate_ids","indices"}));
    }
    return geometry.getDictionary(b.getContext());
#endif
}

static ArrayAttr fixedResourceNames(Function f) {
    Builder b(f.getContext());
    if (!f.getOps<kernel::PackedFp4ProjectionOp>().empty())
        return b.getStrArrayAttr({"input","weight","scale","output"});
    if (!f.getOps<kernel::MoeOp>().empty())
        return b.getStrArrayAttr({"hidden","router_hidden","scores","packed","expert","output"});
    return {};
}

// Named private matrices are relative word domains. Their MEM queues and
// the two coefficient banks are bound after the Plan has been verified.
static DictionaryAttr triangularVectorPorts(kernel::VectorAluOp op,const target::LPUTargetModel &model) {
    const auto kind=op.getKind();
    const bool solve=kind=="unit_lower_solve" || kind=="unit_lower_solve_blocked";
    const bool scale=kind=="head_scale", inverse=kind=="unit_lower_inverse";
    const auto precision=op->getAttrOfType<StringAttr>("mxm_precision");
    const bool product=kind=="head_matmul" && (!precision || precision.getValue()!="bf16");
    if ((!solve && !scale && !inverse && !product) || model.memory().bytes_per_word!=32) return {};
    const auto lhs=op.getLhs().getType(),rhs=op.getRhs().getType(),out=op.getResult().getType();
    if (lhs.getRank()!=2 || rhs.getRank()!=2 || out.getRank()!=2 || !out.getElementType().isF32() ||
        !rhs.getElementType().isF32() || !(lhs.getElementType().isF32() || (scale && lhs.getElementType().isBF16())) ||
        !out.hasStaticShape() || out.getDimSize(0)%64 || out.getDimSize(1)%32 ||
        (!scale && lhs.getDimSize(1)!=32)) return {};
    Builder b(op.getContext());
    NamedAttrList ports;
    auto add=[&](StringRef name,StringRef layout,int64_t planes,int64_t words) {
        ports.set(name,b.getDictionaryAttr({b.getNamedAttr("kind",b.getStringAttr(layout)),
            b.getNamedAttr("hemisphere",b.getStringAttr("both")),b.getNamedAttr("word_planes",b.getI64IntegerAttr(planes)),
            b.getNamedAttr("words",b.getI64IntegerAttr(words))}));
    };
    auto operand=[&](StringRef role,RankedTensorType type,StringRef layout) {
        if (type.getDimSize(0)<=0 || type.getDimSize(1)<=0) throw std::runtime_error("invalid triangular operand");
        int64_t words;
        if (llvm::MulOverflow(type.getDimSize(0),1+(type.getDimSize(1)-1)/32,words))
            throw std::runtime_error("triangular operand exceeds symbolic word range");
        add(role,layout,type.getElementType().isF32()?4:2,words);
    };
    const StringRef east="token_partition_east_first_planar",west="token_partition_planar",fp32="fp32_quad_planar";
    operand("ftlpu.vector_lhs_placement",lhs,scale?(lhs.getElementType().isF32()?fp32:StringRef("fp16_pair_planar")):
            solve || inverse?east:west);
    operand("ftlpu.vector_rhs_placement",rhs,scale?fp32:inverse?east:west);
    operand("ftlpu.vector_result_placement",out,solve || product?east:west);
    if (scale || solve) {
        for (auto role:{"solve.coefficients","solve.coefficients_alternate"}) add(role,fp32,4,32);
        if (solve) add("solve.feedback",fp32,4,out.getDimSize(1));
        if (kind=="unit_lower_solve_blocked") {
            add("solve_block.weight_tile","fp16_pair_planar",2,32);
            add("solve_block.product",fp32,4,out.getDimSize(1)/2);
        }
    } else {
        add("solve_mxm.weight_tile","fp16_pair_planar",2,32);
        for (auto role:{"solve_mxm.a1","solve_mxm.a2","solve_mxm.b1","solve_mxm.b2","solve_mxm.residual_bridge"})
            add(role,fp32,4,32);
        if (inverse) for (auto role:{"solve_mxm.t0","solve_mxm.t1","solve_mxm.p0","solve_mxm.p1"})
            add(role,fp32,4,32);
    }
    return ports.getDictionary(b.getContext());
}

// The single ordinary ALU operation has two MEM ingress ports and one drain.
// More specialized operators, such as triangular solve, also have private tables.
static DictionaryAttr singleVectorPorts(Function f,const target::LPUTargetModel &model) {
    if (standaloneScalarReduction(f)) return {};
    auto ops=f.getOps<kernel::VectorAluOp>();
    if (f.front().getOperations().size()!=2 || !llvm::hasSingleElement(ops)) return {};
    auto op=*ops.begin();
    if (auto ports=triangularVectorPorts(op,model)) return ports;
    const auto kind=op.getKind();
    if (kind!="add" && kind!="subtract" && kind!="multiply" && kind!="negate" &&
        kind!="cast" && kind!="max" && kind!="min" && kind!="exp" && kind!="log" && kind!="reciprocal" &&
        kind!="rsqrt" && kind!="bypass" && kind!="reduce_sum" && kind!="cumsum_rows") return {};
    Builder b(f.getContext());
    const bool packed=vectorOperandLayout(f).getValue()=="channel_words";
    auto flag=[](Operation *owner,StringRef name) {
        auto arg=owner->getAttrOfType<BoolAttr>(name); return arg && arg.getValue();
    };
    if (kind=="cumsum_rows" && (!packed || !f->hasAttr("ftlpu.vector_bf16_spill") ||
        op.getLhs().getType().getDimSize(1)>model.memory().bytes_per_word))
        throw std::runtime_error("cumsum_rows requires one packed channel word and mirrored fixed ports");
    auto update=flag(f,"ftlpu.vector_packed_update");
    auto ingress=flag(f->getParentOfType<ModuleOp>(),"ftlpu.vector_fp32_ingress");
    auto axis=op->getAttrOfType<IntegerAttr>("reduction_axis");
    bool mirrored=(!packed && (ingress || op->hasAttr("ftlpu.vector_require_fp32"))) ||
                  update || (op.getReduce() && axis && axis.getInt()==0) ||
                  f->hasAttr("ftlpu.vector_bf16_spill") || f->hasAttr("ftlpu.vector_fixed_ports");
    NamedAttrList ports;
    auto add=[&](StringRef name,RankedTensorType value,bool result) {
        const int64_t planes=value.getElementType().isF32()?4:2;
        const bool words=packed && !(update && value.getDimSize(1)==1);
        const int64_t cols=value.getDimSize(1),lanes=model.memory().bytes_per_word;
        int64_t count;
        if (cols<=0 || lanes<=0 || value.getDimSize(0)<=0 || llvm::MulOverflow(value.getDimSize(0),
                words?1+(cols-1)/lanes:cols,count)) throw std::runtime_error("invalid VXM word count");
        const auto layout=words?(planes==4?"fp32_quad_planar":"fp16_pair_planar"):
             (planes==4?"fp32_scalar_broadcast_planar":"fp16_scalar_broadcast_planar");
        ports.set(name,b.getDictionaryAttr({b.getNamedAttr("kind",b.getStringAttr(layout)),
            b.getNamedAttr("hemisphere",b.getStringAttr(mirrored?"both":result?"west":"east")),
            b.getNamedAttr("word_planes",b.getI64IntegerAttr(planes)),
            b.getNamedAttr("words",b.getI64IntegerAttr(count))}));
    };
    add("ftlpu.vector_lhs_placement",op.getLhs().getType(),false);
    add("ftlpu.vector_rhs_placement",op.getRhs().getType(),false);
    add("ftlpu.vector_result_placement",op.getResult().getType(),true);
    return ports.getDictionary(b.getContext());
}

// These handoffs refer to the same symbolic names as the projection stages.
// Chain intermediates have no MEM allocation. Narrow the product once before Down.
struct ResidentEdge {
    StringRef kind, role, reason;
    DictionaryAttr ports(Builder& b) const {
        return b.getDictionaryAttr({b.getNamedAttr("resident_value",b.getStringAttr(role))});
    }
};

static ResidentEdge residentEdge(DictionaryAttr selected, Value value, Operation* user) {
    if (!selected || isa<func::ReturnOp>(user)) return {};
    if (value.getDefiningOp<kernel::TransposeOp>())
        return {"region_input","nk_weight","fold logical transpose into NK weight packing"};
    if (value.getDefiningOp<kernel::SwishOp>())
        return {"region_internal","vxm_chain","forward SiLU to multiply within the same VXM chain"};
    if (value.getDefiningOp<kernel::MatmulOp>() && isa<kernel::SwishOp>(user))
        return {"direct_read","gate_result","read the Gate output planes in place"};
    if (value.getDefiningOp<kernel::MatmulOp>() && isa<kernel::ElementwiseOp>(user))
        return {"direct_read","up_result","read the Up output planes in place"};
    if (value.getDefiningOp<kernel::ElementwiseOp>() && isa<kernel::MatmulOp>(user))
        return {"direct_read","swiglu_bf16","narrow FP32 product into West Down input planes"};
    return {};
}

OwningOpRef<ModuleOp> planNativeFunction(Function f) {
    return planNativeFunction(f, {});
}

OwningOpRef<ModuleOp> planNativeFunction(Function f, DictionaryAttr resident) {
    if (!f.getBody().hasOneBlock()) throw std::runtime_error("native planning requires one Kernel block");
    f.getContext()->getOrLoadDialect<PlanDialect>();
    OwningOpRef<ModuleOp> plan = ModuleOp::create(f.getLoc());
    stamp(*plan, f, "native");
    if (resident) (*plan)->setAttr("ftlpu.plan.resident_matmuls",resident);
    if (auto layout=vectorOperandLayout(f)) (*plan)->setAttr("ftlpu.plan.vector_operand_layout",layout);
    if (auto input=f->getAttrOfType<IntegerAttr>("ftlpu.previous_vector_result")) {
        if (input.getInt()<0 || uint64_t(input.getInt())>=f.getNumArguments() ||
            !f->hasAttr("ftlpu.vector_bf16_spill") || vectorOperandLayout(f).getValue()!="channel_words")
            throw std::runtime_error("previous vector result needs a mirrored planar input argument");
        (*plan)->setAttr("ftlpu.plan.previous_vector_result",input);
    }
    if (!f.getOps<kernel::IndexerScoreOp>().empty() || !f.getOps<kernel::Top512IndicesOp>().empty())
        csa2Tasks<kernel::IndexerScoreOp,kernel::Top512IndicesOp>(f);
    Operations ops(f);
    OpBuilder b(f.getContext()); b.setInsertionPointToEnd(plan->getBody());
    std::set<Operation *> claimed;
    auto add = [&](Operation *root, StringRef strategy, ArrayRef<Operation *> members) {
        for (auto *op : members)
            if (!claimed.insert(op).second) throw std::runtime_error("overlapping native fusion groups");
        addRegion(b, ops, ops.index.lookup(root), strategy, members);
    };
    auto graph = kernel::match_decoder_graph(f);
    for (auto &g : graph.attentions) add(g.output, "attention", g.operations);
    auto model=target::LPUTargetModel::from_operation(f);
    if (failed(model)) throw std::runtime_error("invalid target for native operand ports");
    for (auto &g : graph.ffns) {
        add(g.output,"ffn",g.operations);
        if (!resident) if (auto ports=ffnInterface(g,*model)) plan->getBody()->back().setAttr("ffn_interface",ports);
    }
    for (auto *op : ops.ordered)
        if (!isa<func::ReturnOp>(op) && !claimed.count(op)) {
            add(op, "operator", {op});
            if (auto geometry = csa2Geometry(op, *model))
                plan->getBody()->back().setAttr("csa2", geometry);
            if (fp8PageWeights(op)) {
                auto config=target::GraphWeightPaging::resolve(*model,f->getParentOfType<ModuleOp>()->getAttrDictionary());
                plan->getBody()->back().setAttr("fp8_weight_pages",planFp8WeightPages(op,*model,config.rows));
            }
        }
    llvm::DenseMap<Operation *, int64_t> regionOf;
    for (auto r : plan->getOps<PlanRegionOp>())
        for (auto member : r.getMembers()) regionOf[ops.ordered[member]]=r.getIdAttr().getInt();

    if (auto roles=fixedResourceNames(f)) (*plan)->setAttr("ftlpu.plan.fixed_port_roles",roles);
    if (!resident) if (auto ports=linearProjectionPorts(f,*model)) (*plan)->setAttr("ftlpu.plan.projection_ports",ports);
    if (auto roles=deltaRuleResources(f,*model)) (*plan)->setAttr("ftlpu.plan.delta_rule_resources",roles);
    if (auto roles=depthwiseResources(f,*model)) (*plan)->setAttr("ftlpu.plan.depthwise_resources",roles);
    if (auto roles=rmsNormResources(f,*model)) (*plan)->setAttr("ftlpu.plan.rms_resources",roles);
    if (auto roles=l2Resources(f,*model)) (*plan)->setAttr("ftlpu.plan.l2_resources",roles);
    if (auto stages=ordinaryVectorChains(f,*model)) (*plan)->setAttr("ftlpu.plan.vector_chains",stages);
    if (auto ports=singleVectorPorts(f,*model)) (*plan)->setAttr("ftlpu.plan.vector_ports",ports);
    if (auto ports=kTilePorts(f,*model)) (*plan)->setAttr("ftlpu.plan.mxm_k_tile_ports",ports);
    if (auto resources=contractionResources(f,*model))
        (*plan)->setAttr("ftlpu.plan.scaled_matvec_resources",resources);
    if (auto resources=nativeDenseResources(f,*model))
        (*plan)->setAttr("ftlpu.plan.dense_attention_resources",resources);
    if (auto resources=nativeFlashResources(f,*model))
        (*plan)->setAttr("ftlpu.plan.flash_resources",resources);
    auto addValue = [&](Value value, int64_t owner, int64_t output, StringRef layout) {
        int64_t last=-1;
        for (auto &use : value.getUses()) last=std::max(last,ops.index.lookup(use.getOwner()));
        OperationState buffer(f.getLoc(),PlanBufferOp::getOperationName());
        buffer.addTypes(value.getType());
        buffer.addAttribute("producer_index",b.getI64IntegerAttr(owner));
        buffer.addAttribute("output",b.getI64IntegerAttr(output));
        buffer.addAttribute("producer",b.getStringAttr(owner<0 ? "function_argument" : ops.ordered[owner]->getName().getStringRef()));
        const auto fixedLayout = csa2ValueLayout(value);
        buffer.addAttribute("layout",b.getStringAttr(fixedLayout.empty() ? layout : fixedLayout));
        buffer.addAttribute("hemisphere",b.getStringAttr(fixedLayout.empty() ? "operand_port" : "west"));
        buffer.addAttribute("last_use",b.getI64IntegerAttr(last));
        if (auto argument=dyn_cast<BlockArgument>(value))
            buffer.addAttribute("input_ports",argumentPorts(argument,f,*model));
        auto storage=b.create(buffer)->getResult(0);
        for (auto &use : value.getUses()) {
            auto *consumer=use.getOwner();
            const auto i=ops.index.lookup(consumer);
            bool ret=isa<func::ReturnOp>(consumer);
            bool internal=!ret && owner>=0 && regionOf.lookup(ops.ordered[owner])==regionOf.lookup(consumer);
            OperationState edge(f.getLoc(),PlanHandoffOp::getOperationName());
            edge.addOperands(storage);
            edge.addAttribute("consumer",b.getStringAttr(consumer->getName().getStringRef()));
            edge.addAttribute("consumer_index",b.getI64IntegerAttr(i));
            edge.addAttribute("input",b.getI64IntegerAttr(use.getOperandNumber()));
            const bool forward = forwardsWeightedKeys(value,consumer,*plan);
            const auto route=residentEdge(resident,value,consumer);
            const bool score=csa2ScoreEdge(value,consumer);
            edge.addAttribute("kind",b.getStringAttr(!route.kind.empty()?route.kind:forward?"sr_forward":score?"direct_read":ret?"public_output":owner<0?"external_load":internal?"region_internal":"region_input"));
            edge.addAttribute("reason",b.getStringAttr(!route.kind.empty()?route.reason:forward?"weighted keys stream directly from VXM into the MXM activation port":score?"radix reads the Indexer FP32 candidate words in place":ret?"caller observes this result":internal?"consumed inside the selected fusion group":"live at region entry"));
            edge.addAttribute("ports",!route.kind.empty()?route.ports(b):forward?weightedKeyPorts(b):score?scoreWordDomain(value,b):b.getDictionaryAttr({}));
            edge.addAttribute("view",b.getDictionaryAttr({}));
            b.create(edge);
        }
    };
    for (auto arg : f.getArguments()) {
        const bool weight=isWeightArgument(arg);
        addValue(arg,-1,arg.getArgNumber(),weight?"weight_operand":"activation_operand");
    }
    for (auto *op : ops.ordered)
        for (auto result : op->getResults()) addValue(result,ops.index.lookup(op),result.getResultNumber(),"region_result");
    return plan;
}

NativeBinding bindNativeFunction(ModuleOp plan, Function f) {
    return bindNativeFunction(plan, f, {});
}

NativeBinding bindNativeFunction(ModuleOp plan, Function f, DictionaryAttr resident) {
    if (plan->getAttr("ftlpu.plan.resident_matmuls") != resident)
        throw std::runtime_error("Plan -> Tensor requires replanning: resident MatMul ports, tiling or schedule mismatch");
    auto groups = readGroups(plan,f,false);
    if (plan->getAttr("ftlpu.plan.previous_vector_result")!=f->getAttr("ftlpu.previous_vector_result"))
        throw std::runtime_error("saved Plan and Kernel disagree on the cross-task vector input");
    if (plan->getAttr("ftlpu.plan.vector_operand_layout")!=vectorOperandLayout(f))
        throw std::runtime_error("saved VXM operand layout conflicts with Kernel shapes or port policy");
    Operations ops(f);
    NativeBinding result;
    result.weightInputs.resize(f.getNumArguments(),false);
    result.inputPorts.resize(f.getNumArguments());
    auto model=target::LPUTargetModel::from_operation(f);
    if (failed(model)) throw std::runtime_error("invalid target for saved native ports");
    if (plan->getAttr("ftlpu.plan.fixed_port_roles")!=fixedResourceNames(f))
        throw std::runtime_error("saved fixed device port roles conflict with Kernel");
    if (plan->getAttr("ftlpu.plan.projection_ports")!=(resident ? DictionaryAttr{} : linearProjectionPorts(f,*model)))
        throw std::runtime_error("saved projection port geometry conflicts with Kernel");
    if (plan->getAttr("ftlpu.plan.delta_rule_resources")!=deltaRuleResources(f,*model))
        throw std::runtime_error("saved GDN strategy or port geometry conflicts with Kernel or target");
    if (plan->getAttr("ftlpu.plan.depthwise_resources")!=depthwiseResources(f,*model))
        throw std::runtime_error("saved Conv1D port geometry conflicts with Kernel");
    if (plan->getAttr("ftlpu.plan.rms_resources")!=rmsNormResources(f,*model))
        throw std::runtime_error("saved RMSNorm strategy or ports conflict with Kernel or target");
    if (plan->getAttr("ftlpu.plan.l2_resources")!=l2Resources(f,*model))
        throw std::runtime_error("saved L2Norm resources conflict with Kernel or target");
    if (plan->getAttr("ftlpu.plan.vector_chains")!=ordinaryVectorChains(f,*model,
            plan->getAttrOfType<ArrayAttr>("ftlpu.plan.vector_chains")))
        throw std::runtime_error("saved VXM chain stages conflict with Kernel or target");
    if (plan->getAttr("ftlpu.plan.vector_ports")!=singleVectorPorts(f,*model))
        throw std::runtime_error("saved VXM port geometry conflicts with Kernel or target");
    if (plan->getAttr("ftlpu.plan.mxm_k_tile_ports")!=kTilePorts(f,*model))
        throw std::runtime_error("saved MXM K-tile geometry conflicts with Kernel or target");
    if (plan->getAttr("ftlpu.plan.scaled_matvec_resources")!=contractionResources(f,*model))
        throw std::runtime_error("saved scaled_matvec resources conflict with Kernel or target");
    if (plan->getAttr("ftlpu.plan.dense_attention_resources")!=nativeDenseResources(f,*model))
        throw std::runtime_error("saved dense attention port geometry conflicts with Kernel or target");
    if (plan->getAttr("ftlpu.plan.flash_resources")!=nativeFlashResources(f,*model))
        throw std::runtime_error("saved Flash resource geometry conflicts with Kernel or target");
    llvm::DenseMap<Operation *,int64_t> regionOf;
    for (auto &[id,members] : groups)
        for (auto *op : members) regionOf[op]=id;
    llvm::DenseSet<Value> covered;
    for (auto buffer : plan.getOps<PlanBufferOp>()) {
        auto producer=buffer->getAttrOfType<IntegerAttr>("producer_index");
        auto last=buffer->getAttrOfType<IntegerAttr>("last_use");
        if (!producer || !last) throw std::runtime_error("native Plan buffer lacks producer or lifetime");
        const auto owner=producer.getInt(), output=buffer.getOutputAttr().getInt();
        Value value;
        if (owner==-1 && output>=0 && output<f.getNumArguments()) {
            value=f.getArgument(output);
            if (buffer.getProducer()!="function_argument" ||
                (csa2ValueLayout(value).empty() ?
                    (buffer.getLayout()!="weight_operand" && buffer.getLayout()!="activation_operand") :
                    buffer.getLayout()!=csa2ValueLayout(value)))
                throw std::runtime_error("invalid native argument storage class");
            result.weightInputs[output]=buffer.getLayout()=="weight_operand";
            auto arg=f.getArgument(output);
            auto ports=buffer->getAttrOfType<ArrayAttr>("input_ports");
            if (result.weightInputs[output]!=isWeightArgument(arg) || !ports || ports!=argumentPorts(arg,f,*model))
                throw std::runtime_error("saved native storage or port conflicts with Kernel argument "+std::to_string(output));
            result.inputPorts[output]=ports;
        } else if (owner>=0 && size_t(owner)<ops.ordered.size() && output>=0 &&
                   output<ops.ordered[owner]->getNumResults() &&
                   buffer.getLayout()==(csa2ValueLayout(ops.ordered[owner]->getResult(output)).empty() ?
                       "region_result" : csa2ValueLayout(ops.ordered[owner]->getResult(output))) &&
                   buffer.getProducer()==ops.ordered[owner]->getName().getStringRef()) value=ops.ordered[owner]->getResult(output);
        if (!value || value.getType()!=buffer.getBuffer().getType() || !covered.insert(value).second)
            throw std::runtime_error("invalid or duplicate native Plan buffer");
        if (!csa2ValueLayout(value).empty() && buffer.getHemisphere()!="west")
            throw std::runtime_error("saved CSA2 buffer conflicts with West task ports");
        llvm::SmallDenseSet<OpOperand *> users;
        for (auto &u : value.getUses()) users.insert(&u);
        int64_t required=-1;
        for (auto *op : buffer.getBuffer().getUsers()) {
            auto e=dyn_cast<PlanHandoffOp>(op);
            auto i=e ? op->getAttrOfType<IntegerAttr>("consumer_index") : IntegerAttr{};
            if (!i || i.getInt()<0 || size_t(i.getInt())>=ops.ordered.size()) throw std::runtime_error("invalid consumer ID");
            auto *user=ops.ordered[i.getInt()];
            auto port=e.getInputAttr().getInt();
            const auto route=residentEdge(resident,value,user);
            if (!route.kind.empty()) {
                Builder b(f.getContext());
                if (e.getPorts()!=route.ports(b) || !e.getView().empty())
                    throw std::runtime_error("saved resident handoff conflicts with its Tensor port");
            }
            StringRef kind=!route.kind.empty()?route.kind:forwardsWeightedKeys(value,user,plan)?"sr_forward":csa2ScoreEdge(value,user)?"direct_read":isa<func::ReturnOp>(user)?"public_output":owner<0?"external_load":
                regionOf.lookup(ops.ordered[owner])==regionOf.lookup(user)?"region_internal":"region_input";
            if (e.getConsumer()!=user->getName().getStringRef() || e.getKind()!=kind ||
                port<0 || port>=user->getNumOperands() || !users.erase(&user->getOpOperand(port)))
                throw std::runtime_error("wrong native Plan operand for "+user->getName().getStringRef().str());
            if (kind=="sr_forward") {
                Builder b(f.getContext());
                if (e.getPorts()!=weightedKeyPorts(b) || !e.getView().empty())
                    throw std::runtime_error("invalid VXM to MXM weighted-key stream ports");
            }
            if (kind=="direct_read" && csa2ScoreEdge(value,user)) {
                Builder b(f.getContext());
                if (e.getPorts()!=scoreWordDomain(value,b) || !e.getView().empty())
                    throw std::runtime_error("invalid saved CSA2 score word domain");
            }
            required=std::max(required,i.getInt());
        }
        if (!users.empty()) {
            auto *missing=*users.begin();
            throw std::runtime_error("incomplete Plan: missing "+missing->getOwner()->getName().getStringRef().str()+
                                     " operand "+std::to_string(missing->getOperandNumber()));
        }
        if (last.getInt()!=required) throw std::runtime_error("invalid native Plan lifetime");
        if (required>=0) result.lastUses[value]=required;
    }
    size_t n=f.getNumArguments();
    for (auto *op : ops.ordered) n+=op->getNumResults();
    if (covered.size()!=n) throw std::runtime_error("incomplete native Plan buffer coverage");
    for (auto region : plan.getOps<PlanRegionOp>()) {
        const auto id = region.getIdAttr().getInt();
        if (size_t(id) >= ops.ordered.size()) throw std::runtime_error("invalid native region root");
        auto &members = groups.at(id);
        if (!llvm::is_contained(members,ops.ordered[id])) throw std::runtime_error("native region omits its root");
        auto geometry = region->getAttrOfType<DictionaryAttr>("csa2");
        if (geometry != csa2Geometry(ops.ordered[id], *model, geometry))
            throw std::runtime_error("saved CSA2 layout, port roles or page geometry conflicts with the Kernel");
        if (region.getStrategy()=="operator") continue;
        auto root = dyn_cast<kernel::MatmulOp>(ops.ordered[id]);
        if (!root) throw std::runtime_error("a fused native region requires a projection root");
        if (region.getStrategy()=="attention") {
            auto g=kernel::match_attention_graph(root);
            if (!g || g->operations!=members) throw std::runtime_error("invalid attention members at saved root");
            result.graph.attentions.push_back(std::move(*g));
        } else if (region.getStrategy()=="ffn") {
            auto g=kernel::match_ffn_graph(root);
            if (!g || g->operations!=members) throw std::runtime_error("invalid FFN members at saved root");
            for (auto *op : members)
                if (op!=root.getOperation() && llvm::any_of(op->getUsers(),[&](auto *u){return !llvm::is_contained(members,u);}))
                    throw std::runtime_error("selected FFN would hide an externally used intermediate");
            auto ports=region->getAttrOfType<DictionaryAttr>("ffn_interface");
            if (ports!=(resident ? DictionaryAttr{} : ffnInterface(*g,*model))) throw std::runtime_error("saved FFN interface conflicts with Kernel or target");
            if (ports) result.ffnInterfaces[root.getOperation()]=ports;
            result.graph.ffns.push_back(std::move(*g));
        }
    }
    return result;
}
} // namespace ftlpu::compiler::plan
