#include "ftlpu/compiler/Dialect/Tensor/Analysis/physical_memory_allocator.hpp"
#include "ftlpu/compiler/Analysis/native_gdn_workspace.hpp"
#include "ftlpu/compiler/Analysis/memory_resource_attrs.hpp"
#include "mlir/IR/Builders.h"

#include <array>
#include <limits>
#include <stdexcept>

namespace {

void require(bool condition, const char* message)
{
    if (!condition) throw std::logic_error(message);
}

} // namespace

int main()
{
    using namespace ftlpu::compiler;
    const target::LPUTargetModel target;
    tensor::PhysicalMemoryAllocator allocator(target);
    const std::array<int64_t, 8> candidates {0, 1, 2, 3, 4, 5, 6, 7};
    const std::array<int64_t, 1> bank1 {1};
    auto first = allocator.allocate(
        {"first", 2, 0, 32, 0, 2, candidates, false});
    auto disjoint_rows = allocator.allocate(
        {"disjoint_rows", 2, 32, 32, 1, 3, candidates});
    auto overlapping = allocator.allocate(
        {"overlap", 2, 16, 32, 1, 3, candidates});
    auto reused = allocator.allocate(
        {"reused", 2, 0, 32, 3, 4, candidates});
    auto other_bank = allocator.allocate(
        {"other_bank", 2, 0, 32, 0, 2, candidates, false, bank1});
    require(mlir::succeeded(first) && first->slices[0] == 0,
        "first-fit allocation failed");
    require(mlir::succeeded(disjoint_rows) && disjoint_rows->slices[0] == 0,
        "disjoint row ranges did not share storage-only slices");
    require(mlir::succeeded(overlapping) && overlapping->slices[0] == 2,
        "overlapping row range and lifetime reused live slices");
    require(mlir::succeeded(reused) && reused->slices[0] == 0,
        "expired slices were not reused");
    require(mlir::succeeded(other_bank) && other_bank->bank == 1
            && other_bank->slices[0] == 0,
        "an independent SRAM bank did not reuse the same live interval");

    tensor::PhysicalMemoryAllocator constrained(target);
    const std::array<int64_t, 4> excluded {0, 1, 2, 3};
    auto qk_candidate = constrained.allocate(
        {"qk_key", 2, 0, 32, 0, 1, candidates, false, bank1, excluded});
    require(mlir::succeeded(qk_candidate)
            && qk_candidate->slices[0] == 4
            && qk_candidate->slices[1] == 5,
        "excluded concurrent slices were selected");

    tensor::PhysicalMemoryAllocator rows(target);
    const std::array<int64_t, 2> pair {0, 1};
    const int64_t gateBase = target.memory().words_per_bank / 2;
    const int64_t gateRows = target.memory().words_per_bank / 8;
    const int64_t normStart = gateBase + gateRows * 5 / 8;
    require(mlir::succeeded(rows.reserve({"live_gate", {0,1},
        gateBase,gateRows,0,7,false,1})), "gate reservation failed");
    auto norm = rows.allocate({"norm",2,normStart,33,0,2,pair,false,bank1,{},true});
    require(mlir::succeeded(norm) && norm->base_row == gateBase + gateRows,
        "row search did not preserve the live gate and move norm past it");
    require(mlir::failed(rows.allocate({"too_large",2,normStart,
        target.memory().words_per_bank,0,2,pair,false,bank1,{},true})),
        "row search escaped SRAM capacity");
    tensor::PhysicalMemoryAllocator ports(target);
    require(mlir::succeeded(ports.reserve({"read_domain", {0,1},
        0,32,0,3,true,1})), "queue reservation failed");
    require(mlir::failed(ports.allocate({"write_domain",2,32,32,
        1,2,pair,true,bank1,{},true})),
        "row search bypassed MEM ICU exclusivity");
    require(mlir::succeeded(ports.allocate({"after_drain",2,0,32,
        3,4,pair,true,bank1,{},true})),
        "row search failed to reuse a drained queue");

    // The graph and Tensor adapters share this resource engine. Check the
    // semantics which a storage-only row allocator cannot represent.
    using analysis::MemoryResourcePlanner;
    using analysis::MemoryResourceRequest;
    MemoryResourcePlanner shared({28,2,8192,2});
    require(shared.addConstraint({"retained.state",{4,5},{0},1,
        0,512,0,8,true,false}), "state constraint rejected");
    require(shared.addConstraint({"state.alias",{4},{0},1,
        256,128,0,8,true,false}), "alias union rejected");
    require(shared.addConstraint({"future.consumer.weight",{4,5},{0},1,
        0,0,6,7,false,true}), "future queue constraint rejected");
    MemoryResourceRequest read{"producer",64,2,7,true,
        {{{4,5},{0},1,512},{{6,7},{0},1,0}},true,{}};
    auto selected=shared.allocate(read);
    require(selected && selected->slices==std::vector<int64_t>({6,7})
        && shared.lastSearch().queue_rejections>0,
        "future consumer queue was ignored for a row-disjoint producer");
    read.name="other_hemisphere";read.candidates={{{4,5},{0},2,0}};
    require(bool(shared.allocate(read)), "independent hemisphere could not reuse SRAM");
    read.name="other_bank";read.candidates={{{4,5},{1},1,0}};
    require(bool(shared.allocate(read)), "independent bank could not reuse SRAM");
    read.name="after_weight_drain";read.live_start=7;read.live_end=8;
    read.candidates={{{4,5},{0},1,512}};
    require(bool(shared.allocate(read)), "half-open queue lifetime was not released");

    MemoryResourcePlanner atomic({32,2,8192,2});
    require(atomic.addConstraint({"bank1.state",{0,1,2,3},{1},2,
        0,8192,0,10,true,false}), "bank1 state rejected");
    MemoryResourceRequest stripe{"striped",512,0,5,true,
        {{{0,1,2,3},{0,1},3,0}},true,{}};
    const auto reservations=atomic.regions().size();
    require(!atomic.allocate(stripe) && atomic.regions().size()==reservations,
        "failed multi-bank allocation partially reserved a bank");
    stripe.candidates={{{4,5,6,7},{1,0},3,0}};
    const auto striped=atomic.allocate(stripe);
    require(striped && striped->banks==std::vector<int64_t>({1,0}),
        "striped allocation lost its starting bank");
    stripe.name="overlap";stripe.candidates={{{4,5,6,7},{0},2,512}};
    require(!atomic.allocate(stripe), "striped queue ownership missed bank 0");

    MemoryResourcePlanner capacity({28,2,8192,2});
    require(!capacity.reserve({"overflow",{0},{0},1,
        4,std::numeric_limits<int64_t>::max(),0,1,true,false}),
        "overflowed row endpoint accepted");
    require(!capacity.reserve({"outside",{28},{0},1,0,1,0,1,true,false}),
        "out-of-bounds physical slice accepted");
    require(!capacity.reserve({"duplicate",{0,0},{0},1,0,1,0,1,true,false}),
        "duplicate byte plane accepted");
    require(!capacity.reserve({"side",{0},{0},4,0,1,0,1,true,false}),
        "unknown hemisphere accepted");

    mlir::MLIRContext context;
    mlir::Builder builder(&context);
    auto aliasView=builder.getDictionaryAttr({
        builder.getNamedAttr("slices",builder.getI64ArrayAttr({0,1,0,1})),
        builder.getNamedAttr("bank",builder.getI64IntegerAttr(0)),
        builder.getNamedAttr("base_row",builder.getI64IntegerAttr(0)),
        builder.getNamedAttr("instruction_count",builder.getI64IntegerAttr(32)),
        builder.getNamedAttr("hemisphere",builder.getStringAttr("west"))});
    MemoryResourcePlanner views({28,2,8192,2});
    require(analysis::addMemoryPlacementConstraint(views,target,aliasView,
        "aliased.read",0,1,true), "aliased queue view could not be imported");
    MemoryResourceRequest aliased{"new.write",32,0,1,true,{{{0,1},{0},2,2048}}};
    require(!views.allocate(aliased), "aliased queue constraint lost exclusivity");

    // A direct Flash Q read uses its producer queues, not the logical
    // query binding. A later K staging allocation must avoid every segment.
    MemoryResourcePlanner flash({28,2,8192,2});
    auto querySegment=[&](int64_t first) {
        mlir::NamedAttrList segment(aliasView);
        segment.set("slices",builder.getI64ArrayAttr({first,first+1}));
        segment.set("bank",builder.getI64IntegerAttr(1));
        segment.set("hemisphere",builder.getStringAttr("east"));
        return segment.getDictionary(&context);
    };
    mlir::NamedAttrList query(aliasView);
    query.set("flash_source_segments",builder.getArrayAttr({querySegment(6),querySegment(8)}));
    require(analysis::addMemoryPlacementConstraint(flash,target,query.getDictionary(&context),
        "flash.query",0,1,true), "segmented Flash Q reservation failed");
    MemoryResourceRequest keyStage{"flash.key",512,0,1,true,
        {{{6,7},{1},3,2048},{{8,9},{1},3,2048},{{0,1},{0},3,2048}}};
    auto keyHome=flash.allocate(keyStage);
    require(keyHome && keyHome->banks.front()==0 && flash.lastSearch().queue_rejections>=2,
        "Flash K occupied a Q producer queue or reserved the logical Q home");

    MemoryResourcePlanner ordering({28,2,8192,2});
    require(ordering.addConstraint({"occupied",{0,1},{0},3,0,32,0,1,true,false}),
        "transport test constraint rejected");
    MemoryResourceRequest transport{"copy",32,0,1,true,
        {{{0,1},{0},3,0},{{2,3},{0},3,0}},true,{},true};
    auto low=ordering.allocate(transport);
    require(low && low->base_row==0 && low->slices.front()==2,
        "transport selected higher rows before a free low-row route");

    MemoryResourcePlanner slices({8,1,16,2});
    require(slices.reserve({"data",{2,3},{0},3,0,16,0,1,true,false}), "occupied pair rejected");
    require(slices.reserve({"reader",{4,5},{0},3,0,1,0,1,false,true}), "active ICU pair rejected");
    MemoryResourceRequest value{"value",8,0,1,true,{{{0,1,2,3},{0},3,0},{{4,5,6,7},{0},3,0}},true};
    require(!slices.allocate(value), "contiguous value route unexpectedly fits");
    auto paired=slices.allocateSlicePairs(value,2);
    require(paired && paired->slices==std::vector<int64_t>({0,1,6,7}) && paired->base_row==0,
        "value routes did not retain aligned byte pairs on a common bank and row");
    require(!slices.allocateSlicePairs(value,2), "accepted a second user on the reserved ICU pairs");

    MemoryResourcePlanner accessWindows({4,2,64,2});
    require(accessWindows.reserve({"retained",{0},{0},1,0,16,0,10,true,true,
        {{0,2},{8,10}}}), "explicit access windows rejected");
    MemoryResourceRequest idle{"idle_queue_user",16,2,8,true,{{{0},{0},1,16}},true};
    require(bool(accessWindows.allocate(idle)),
        "resident data unnecessarily monopolized its idle queue");
    idle.name="storage_overlap";idle.candidates={{{0},{0},1,0}};idle.search_rows=false;
    require(!accessWindows.allocate(idle), "idle queue incorrectly released resident bytes");
    idle.name="instruction_overlap";idle.live_start=1;idle.live_end=3;
    idle.candidates={{{0},{0},1,32}};
    require(!accessWindows.allocate(idle), "active coarse command was interleaved");
    require(!accessWindows.reserve({"invalid_access",{1},{0},1,0,16,2,4,true,true,
        {{1,3}}}), "access outside storage lifetime accepted");
    require(!accessWindows.reserve({"empty_access",{1},{0},1,0,16,2,4,true,true,
        {{3,3}}}), "zero-length instruction interval accepted");
    // Both sides may have multiple complete instruction domains; do not use
    // the encompassing residency interval to invent a queue conflict.
    MemoryResourceRequest gaps{"gaps",16,0,10,true,{{{2},{0},1,0}},true};
    gaps.queue_accesses={{0,2},{8,10}};
    require(bool(accessWindows.allocate(gaps)), "gapped request rejected");
    idle={"between",16,2,8,true,{{{2},{0},1,16}},true};
    require(bool(accessWindows.allocate(idle)), "half-open access gap not reused");

    MemoryResourcePlanner fragmented({2,1,8,1});
    require(fragmented.reserve({"fixed",{1},{0},1,3,5,0,5,true,false}),
        "fragment test setup failed");
    const auto original=fragmented;
    MemoryResourceRequest small{"small",3,0,5,false,
        {{{0},{0},1,0},{{1},{0},1,0}},true};
    require(fragmented.allocate(small)->slices.front()==0,
        "default placement unexpectedly changed");
    MemoryResourceRequest large{"large",8,0,5,false,{{{0},{0},1,0}},true};
    require(!fragmented.allocate(large), "fragment test did not exercise first-fit failure");
    fragmented=original; // Full replan, not mutation of an exported address.
    small.prefer_tight_fit=true;
    auto tight=fragmented.allocate(small);
    require(tight && tight->slices.front()==1 && bool(fragmented.allocate(large)),
        "bounded tight-fit replan did not preserve the large free interval");

    std::string reason;
    const auto& mem = target.memory();
    const bool fits = analysis::native_gdn_workspace_fits(target,reason);
    if (mem.words_per_bank < 4096)
        require(!fits && reason.find("arena.0 ") != std::string::npos,
            "the first GDN arena must not fit a shallow bank");
    else if (mem.bytes_per_word == 32 && target.throughput().mxm_rows == 32 &&
             mem.words_per_bank >= 6144 && mem.slices_per_hemisphere >= 52)
        require(fits, "baseline native GDN arena unexpectedly unavailable");
    else
        require(!fits, "an incompatible target selected the fixed GDN arena");
    // Isolate the two resource limits in synthetic negative cases. The
    // real target above must retain its own bank depth and word width.
    auto compactMemory=mem;
    compactMemory.words_per_bank=compactMemory.sram_depth_rows=4096;
    compactMemory.slices_per_hemisphere=48;
    const target::LPUTargetModel compact(compactMemory,target.streams(),target.throughput());
    require(!analysis::native_gdn_workspace_fits(compact,reason) &&
            reason.find("arena.48")!=std::string::npos,
        "native GDN selected an unavailable beta pair instead of falling back");
    auto shallowMemory=target.memory();
    shallowMemory.slices_per_hemisphere=52;
    shallowMemory.words_per_bank=shallowMemory.sram_depth_rows=4096;
    const target::LPUTargetModel shallow(shallowMemory,target.streams(),target.throughput());
    require(!analysis::native_gdn_workspace_fits(shallow,reason) &&
            reason.find("arena.50")!=std::string::npos,
        "native GDN transposed-state capacity was not checked");
}
