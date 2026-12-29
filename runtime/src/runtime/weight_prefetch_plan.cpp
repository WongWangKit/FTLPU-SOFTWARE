#include "ftlpu/software/runtime/c2c_packet_routes.hpp"
#include "ftlpu/software/runtime/nmx2_page.hpp"
#include "ftlpu/software/runtime/weight_prefetch_plan.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace ftlpu::software::runtime {
namespace {

const BinaryBinding& find_paged_weight(
    const BinaryProgram& program, std::uint32_t index)
{
    for (const BinaryBinding& binding : program.bindings)
        if (binding.access == BindingAccess::Input
            && binding.index == index && binding.paged_weight)
            return binding;
    throw std::logic_error(
        "weight-page use references a missing paged input binding");
}

std::uint64_t page_byte_size(
    const BinaryBinding& binding, std::uint32_t page)
{
    if (binding.page_count == 0 || page >= binding.page_count)
        throw std::logic_error("weight-page index is outside its binding");
    if (is_nmx2_weight(binding.layout))
        return std::uint64_t(resolve_weight_page_placement(binding, page).row_count) *
               hw::kPhysicalVectorBytes * binding.slices.size();
    const auto quotient = binding.byte_size / binding.page_count;
    const auto remainder = binding.byte_size % binding.page_count;
    return quotient + (page < remainder ? 1 : 0);
}

void add_binding_bytes(WeightPrefetchPlan& plan,
    const BinaryBinding& binding, std::uint64_t bytes)
{
    const bool east = (binding.hemisphere_mask & 1u) != 0;
    const bool west = (binding.hemisphere_mask & 2u) != 0;
    const std::uint64_t sideCount = static_cast<std::uint64_t>(east)
        + static_cast<std::uint64_t>(west);
    if (sideCount == 0)
        throw std::logic_error(
            "paged weight binding has an empty hemisphere mask");
    const auto quotient = bytes / sideCount;
    const auto remainder = bytes % sideCount;
    if (east) plan.bytes[0] += quotient + (remainder != 0 ? 1 : 0);
    if (west) plan.bytes[1] += quotient;
}

std::vector<WeightResidencyRegion> binding_regions(
    const BinaryBinding& binding, std::uint32_t page,
    std::uint16_t bank)
{
    const BinaryWeightPagePlacement pagePlacement =
        resolve_weight_page_placement(binding, page);
    if (pagePlacement.bank != bank)
        throw std::logic_error(
            "weight-page use bank differs from its physical placement");
    if (striped_nmx2_page(binding, pagePlacement)) {
        const auto parts = nmx2_page_partition(binding, pagePlacement);
        std::vector<WeightResidencyRegion> regions;
        for (std::uint32_t i = 0; i < parts.size(); ++i)
            regions.push_back({bank, binding.hemisphere_mask, binding.page_storage_slices[pagePlacement.slice_group_base + i],
                0, parts.rows(i), false});
        return regions;
    }
    std::vector<std::uint16_t> slices;
    if (!binding.page_storage_slices.empty()) {
        const std::size_t groupWidth = binding.slices.empty()
            ? 8 : binding.slices.size();
        const std::size_t begin = std::min<std::size_t>(
            binding.page_storage_slices.size(),
            static_cast<std::size_t>(pagePlacement.slice_group_base)
                * groupWidth);
        const std::size_t end = std::min<std::size_t>(
            binding.page_storage_slices.size(),
            static_cast<std::size_t>(pagePlacement.slice_group_base
                + pagePlacement.slice_group_count) * groupWidth);
        slices.assign(binding.page_storage_slices.begin() + begin,
            binding.page_storage_slices.begin() + end);
    } else {
        slices = binding.slices;
    }

    const std::uint64_t bindingBase = static_cast<std::uint64_t>(
        std::max<std::int64_t>(0, binding.base_row));
    const std::uint64_t stride =
        std::max<std::uint32_t>(1, binding.address_stride);
    const std::uint32_t rowBegin = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(std::numeric_limits<std::uint32_t>::max(),
            bindingBase + pagePlacement.base_row * stride));
    const std::uint64_t rowSpan = std::max<std::uint64_t>(
        1, static_cast<std::uint64_t>(pagePlacement.row_count) * stride);
    const std::uint64_t rowEnd = std::min<std::uint64_t>(
        std::numeric_limits<std::uint32_t>::max(),
        static_cast<std::uint64_t>(rowBegin) + rowSpan);
    std::vector<WeightResidencyRegion> regions;
    if (slices.empty()) {
        regions.push_back({bank, binding.hemisphere_mask, 0,
            rowBegin, static_cast<std::uint32_t>(rowEnd), true});
        return regions;
    }
    std::ranges::sort(slices);
    const auto unique = std::ranges::unique(slices);
    slices.erase(unique.begin(), unique.end());
    regions.reserve(slices.size());
    for (const std::uint16_t slice : slices)
        regions.push_back({bank, binding.hemisphere_mask, slice,
            rowBegin, static_cast<std::uint32_t>(rowEnd), false});
    return regions;
}

bool regions_overlap(const WeightResidencyRegion& lhs,
    const WeightResidencyRegion& rhs)
{
    return lhs.bank == rhs.bank
        && (lhs.hemisphere_mask & rhs.hemisphere_mask) != 0
        && (lhs.wildcard_slice || rhs.wildcard_slice
            || lhs.slice == rhs.slice)
        && lhs.row_begin < rhs.row_end && rhs.row_begin < lhs.row_end;
}

bool plans_overlap_impl(
    const WeightPrefetchPlan& lhs, const WeightPrefetchPlan& rhs)
{
    return std::ranges::any_of(lhs.regions, [&](const auto& left) {
        return std::ranges::any_of(rhs.regions, [&](const auto& right) {
            return regions_overlap(left, right);
        });
    });
}

struct InitializedInternalRegion {
    WeightResidencyRegion region{};
    std::uint64_t release_cycle{0};
};

// Direct ICU domains reserve the whole queue until their final issue. When
// native activation/state scratch shares a weight bank, page reuse must also
// follow those domains, rather than only the previous weight-page release.
std::uint64_t native_mem_release_before(
    const BinaryProgram& program, const WeightPrefetchPlan& plan)
{
    // A common barrier drains the preceding computation at the end of the
    // ingress window. MEM issues after that stop belong to the resumed
    // computation, even if they precede the MXM consumer's ready cycle.
    // Keep the full release of any domain straddling the stop. The linker
    // separately validates drain, page ownership and future SRAM accesses.
    auto stop = plan.ready_cycle;
    if (program.common_barrier_protocol) {
        for (auto index : plan.use_indices) {
            const auto& use = program.weight_page_uses.at(index);
            const auto name = "c2c.window.binding:" + std::to_string(use.binding_index)
                + ".page:" + std::to_string(use.page_index);
            std::uint64_t latest = 0;
            for (const auto& window : program.timelines)
                if (window.name == name && window.start_cycle < window.end_cycle
                    && window.end_cycle <= use.ready_cycle)
                    latest = std::max(latest, window.end_cycle);
            if (!latest) {
                stop = plan.ready_cycle;
                break;
            }
            stop = std::min(stop, latest);
        }
    }
    std::uint64_t release = 0;
    for (const auto& queue : program.queues) {
        if (queue.kind != QueueKind::Mem) continue;
        const auto side = queue.index / InstructionControlUnit::kMemQueuesPerHemisphere;
        const auto local = queue.index % InstructionControlUnit::kMemQueuesPerHemisphere;
        const auto slice = local / hw::kMemBanksPerSlice;
        const auto bank = local % hw::kMemBanksPerSlice;
        if (!std::ranges::any_of(plan.regions, [&](const auto& region) {
                return region.bank == bank && (region.hemisphere_mask & (1u << side))
                    && (region.wildcard_slice || region.slice == slice);
            })) continue;
        // Ordinary weight reads on this queue do not make activation/state
        // scratch live. Their row lifetimes are already in the page plan, and
        // the pager finds an idle interval between whole ICU domains. Applying
        // this floor to them would defer an early fill past a later page's
        // reads and can invert the linked page-ready rendezvous.
        const bool sharesScratch = std::ranges::any_of(program.bindings,
            [&](const BinaryBinding& binding) {
                return binding.access == BindingAccess::Internal
                    && binding.initializer == BindingInitializer::None
                    && binding.bank == bank
                    && (binding.hemisphere_mask & (1u << side)) != 0
                    && std::ranges::find(binding.slices, slice)
                        != binding.slices.end();
            });
        if (!sharesScratch) continue;
        std::uint64_t cursor = 0, queueRelease = 0;
        bool native = true;
        for (std::size_t pc = 0; pc < queue.commands.size();) {
            const auto& command = queue.commands[pc];
            const auto opcode = isa::decode_icu_command_opcode(command.command);
            if (opcode == isa::IcuCommandOpcode::Nop) {
                cursor += is_icu_control_raw_word_command(command)
                    ? decode_icu_control_raw_word(command).count
                    : isa::decode_icu_nop_cycles(command.command);
                ++pc;
            } else if (is_mem_synchronized_raw_packet_header(command)) {
                cursor += (command.words[2] & 0xffffffU) + 1;
                pc += InstructionControlUnit::MemIcu::synchronized_packet_word_count;
            } else if (is_macro_schedule_command(command)) {
                // Keep the Native scratch-release lower bound after a loop
                // becomes Raw Macro. This can only delay page reuse; it does
                // not authorize an additional pause point or transport slot.
                const auto macro = decode_macro_schedule_command(command);
                const auto innerSpan = static_cast<std::uint64_t>(macro.inner_count - 1) * macro.inner_interval;
                const auto outerSpan = static_cast<std::uint64_t>(macro.outer_count - 1) * macro.outer_interval;
                if (outerSpan > std::numeric_limits<std::uint64_t>::max() - innerSpan)
                    throw std::overflow_error("Macro scratch-release span overflows");
                const auto span = innerSpan + outerSpan;
                if (span >= std::numeric_limits<std::uint64_t>::max() - macro.start_cycle)
                    throw std::overflow_error("Macro scratch-release timeline overflows");
                const auto end = static_cast<std::uint64_t>(macro.start_cycle) + span + 1;
                if (macro.start_cycle < stop &&
                    (end < plan.ready_cycle || stop < plan.ready_cycle))
                    queueRelease = std::max(queueRelease, end);
                cursor = std::max(cursor, end);
                ++pc;
            } else if (is_icu_control_raw_word_command(command)) {
                ++cursor; ++pc;
            } else {
                // Legacy repeat/stream programs retain their existing plan.
                native = false; break;
            }
        }
        if (native) release = std::max(release, queueRelease);
    }
    return release;
}

std::uint64_t initialized_binding_release_cycle(
    const BinaryProgram& program, const BinaryBinding& binding)
{
    const auto timelineName = binding.initializer == BindingInitializer::RopeTable
        ? std::string_view {"rope"}
        : binding.initializer == BindingInitializer::CausalMask
        ? std::string_view {"softmax"}
        : std::string_view {};
    std::uint64_t release = binding.ready_cycle;
    if (!timelineName.empty()) {
        bool found = false;
        for (const BinaryTimeline& timeline : program.timelines)
            if (timeline.name == timelineName ||
                timeline.name.ends_with("." + std::string(timelineName))) {
                release = std::max(release, timeline.end_cycle);
                found = true;
            }
        if (found) return release;
    }
    // Older binaries may not carry the named operator timeline. Callers clamp
    // this fallback to the first overlapping weight consumer.
    return std::numeric_limits<std::uint64_t>::max();
}

std::vector<InitializedInternalRegion> initialized_internal_regions(
    const BinaryProgram& program)
{
    std::vector<InitializedInternalRegion> regions;
    std::vector<std::uint64_t> rmsnormReleases;
    for (const BinaryTimeline& timeline : program.timelines)
        if (timeline.name == "rmsnorm.feedback" ||
            timeline.name.ends_with(".rmsnorm.feedback"))
            rmsnormReleases.push_back(timeline.end_cycle);
    std::ranges::sort(rmsnormReleases);
    std::size_t gammaOrdinal = 0;
    for (const BinaryBinding& binding : program.bindings) {
        // A non-paged RMSNorm gamma is uploaded before execution just like an
        // initialized internal constant.  Compact decode may stage the first
        // gamma on weight slices, so the second Q page must not be preloaded
        // into that bank before the first RMSNorm has consumed it.
        const bool stagedGamma = binding.access == BindingAccess::Input
            && binding.layout == BindingLayout::Fp16VxmGammaBroadcast
            && !binding.paged_weight;
        if (!stagedGamma
            && (binding.access != BindingAccess::Internal
                || binding.initializer == BindingInitializer::None))
            continue;
        if (binding.base_row < 0 || binding.instruction_count <= 0)
            continue;
        const auto stride = static_cast<std::uint64_t>(
            std::max<std::int64_t>(1, std::abs(binding.address_stride)));
        const auto begin = static_cast<std::uint64_t>(binding.base_row);
        const auto last = begin
            + static_cast<std::uint64_t>(binding.instruction_count - 1)
                * stride;
        const auto end = std::min<std::uint64_t>(
            std::numeric_limits<std::uint32_t>::max(), last + 1);
        auto release = initialized_binding_release_cycle(program, binding);
        if (stagedGamma) {
            release = gammaOrdinal < rmsnormReleases.size()
                ? rmsnormReleases[gammaOrdinal]
                : std::numeric_limits<std::uint64_t>::max();
            ++gammaOrdinal;
        }
        for (const std::uint16_t slice : binding.slices)
            regions.push_back({
                {binding.bank, binding.hemisphere_mask, slice,
                    static_cast<std::uint32_t>(begin),
                    static_cast<std::uint32_t>(end), false},
                release});
    }
    return regions;
}

void assign_disjoint_residency_pages(
    std::vector<WeightPrefetchPlan>& fragments)
{
    // BinaryWeightPageUse is binding-local, but a hardware page is a
    // bank-local resident image. Fragments in disjoint physical slice/row
    // ranges belong to one residency generation, while retaining independent
    // DMA/page-ready events so an early consumer does not wait for unrelated
    // bytes. A new generation is needed only when a fragment would overwrite
    // an existing region in that bank.
    struct ResidencyPage {
        std::uint16_t bank{0};
        std::uint32_t index{0};
        std::vector<WeightResidencyRegion> regions{};
    };
    std::vector<std::size_t> order(fragments.size());
    for (std::size_t index = 0; index < order.size(); ++index)
        order[index] = index;
    std::ranges::sort(order, [&](std::size_t lhs, std::size_t rhs) {
        return std::tie(fragments[lhs].ready_cycle, fragments[lhs].bank,
                   fragments[lhs].page_index)
            < std::tie(fragments[rhs].ready_cycle, fragments[rhs].bank,
                   fragments[rhs].page_index);
    });
    std::vector<ResidencyPage> pages;
    for (const std::size_t fragmentIndex : order) {
        WeightPrefetchPlan& fragment = fragments[fragmentIndex];
        const auto page = std::ranges::find_if(pages,
            [&](const ResidencyPage& candidate) {
                if (candidate.bank != fragment.bank) return false;
                return std::ranges::none_of(candidate.regions,
                    [&](const WeightResidencyRegion& resident) {
                        return std::ranges::any_of(fragment.regions,
                            [&](const WeightResidencyRegion& incoming) {
                                return regions_overlap(resident, incoming);
                            });
                    });
            });
        if (page == pages.end()) {
            std::uint32_t nextIndex = 0;
            for (const ResidencyPage& candidate : pages)
                if (candidate.bank == fragment.bank)
                    nextIndex = std::max(nextIndex, candidate.index + 1);
            fragment.residency_page_index = nextIndex;
            pages.push_back(ResidencyPage{
                fragment.bank, nextIndex, fragment.regions});
            continue;
        }
        fragment.residency_page_index = page->index;
        page->regions.insert(page->regions.end(),
            fragment.regions.begin(), fragment.regions.end());
    }
}

} // namespace

std::vector<WeightPrefetchPlan> plan_weight_prefetches(
    const BinaryProgram& program)
{
    return plan_weight_prefetches(program, program.hardware);
}

std::vector<WeightPrefetchPlan> plan_weight_prefetches(
    const BinaryProgram& program,
    const ExecutableHardwareConfig& runtimeHardware)
{
    if (program.weight_page_uses.empty()) return {};
    const std::uint64_t lanes =
        program.hardware.c2c_streams_per_direction;
    const std::uint64_t bytesPerLane =
        program.hardware.c2c_bytes_per_stream_per_cycle;
    if (lanes == 0 || bytesPerLane == 0)
        throw std::logic_error(
            "paged weights require non-zero C2C bandwidth");
    if (lanes > std::numeric_limits<std::uint64_t>::max() / bytesPerLane)
        throw std::overflow_error("C2C bandwidth overflows uint64_t");
    static_cast<void>(runtimeHardware);

    std::vector<std::size_t> ordered(program.weight_page_uses.size());
    for (std::size_t index = 0; index < ordered.size(); ++index)
        ordered[index] = index;
    std::ranges::sort(ordered, [&](std::size_t lhs, std::size_t rhs) {
        const auto& left = program.weight_page_uses[lhs];
        const auto& right = program.weight_page_uses[rhs];
        return left.ready_cycle != right.ready_cycle
            ? left.ready_cycle < right.ready_cycle
            : left.binding_index != right.binding_index
            ? left.binding_index < right.binding_index
            : left.page_index < right.page_index;
    });

    std::vector<WeightPrefetchPlan> plans;
    for (const std::size_t useIndex : ordered) {
        const auto& use = program.weight_page_uses[useIndex];
        auto found = std::ranges::find_if(plans,
            [&](const WeightPrefetchPlan& candidate) {
                return !candidate.use_indices.empty()
                    && program.weight_page_uses[
                        candidate.use_indices.front()].binding_index
                        == use.binding_index
                    && candidate.page_index == use.page_index
                    && candidate.bank == use.bank
                    && use.ready_cycle <= candidate.release_cycle
                    && candidate.ready_cycle <= use.release_cycle;
            });
        if (found == plans.end()) {
            WeightPrefetchPlan plan;
            plan.page_index = use.page_index;
            plan.bank = use.bank;
            plan.runtime_prefetch = use.runtime_prefetch;
            plan.ready_cycle = use.ready_cycle;
            plan.release_cycle = use.release_cycle;
            plan.use_indices.push_back(useIndex);
            plan.regions = binding_regions(
                find_paged_weight(program, use.binding_index),
                use.page_index, use.bank);
            plans.push_back(std::move(plan));
            found = std::prev(plans.end());
        } else {
            found->ready_cycle =
                std::min(found->ready_cycle, use.ready_cycle);
            found->release_cycle =
                std::max(found->release_cycle, use.release_cycle);
            found->runtime_prefetch =
                found->runtime_prefetch || use.runtime_prefetch;
            found->use_indices.push_back(useIndex);
        }
        const auto& binding = find_paged_weight(program, use.binding_index);
        add_binding_bytes(
            *found, binding, page_byte_size(binding, use.page_index));
    }

    assign_disjoint_residency_pages(plans);
    schedule_weight_prefetches(program, plans, runtimeHardware);
    return plans;
}

void schedule_weight_prefetches(const BinaryProgram& program,
    std::vector<WeightPrefetchPlan>& plans)
{
    schedule_weight_prefetches(program, plans, program.hardware);
}

void schedule_weight_prefetches(const BinaryProgram& program,
    std::vector<WeightPrefetchPlan>& plans,
    const ExecutableHardwareConfig& runtimeHardware)
{
    std::ranges::stable_sort(plans, [](const auto& lhs, const auto& rhs) {
        return lhs.ready_cycle < rhs.ready_cycle;
    });
    for (auto& plan : plans) {
        plan.pre_execution = false;
        plan.start_cycle = 0;
        plan.transfer_end_cycle = 0;
    }
    const std::uint64_t lanes =
        program.hardware.c2c_streams_per_direction;
    const std::uint64_t bytesPerLane =
        program.hardware.c2c_bytes_per_stream_per_cycle;
    if (lanes == 0 || bytesPerLane == 0)
        throw std::logic_error(
            "paged weights require non-zero C2C bandwidth");
    if (lanes > std::numeric_limits<std::uint64_t>::max() / bytesPerLane)
        throw std::overflow_error("C2C bandwidth overflows uint64_t");
    const std::uint64_t fullBandwidth = lanes * bytesPerLane;
    // Runtime DDR parameters configure the physical DMA model only. They
    // must not become logical ICU delays or a floor on the next page launch.
    static_cast<void>(runtimeHardware);
    // Select, per page, reachable West SR lanes whose final compiled use
    // has already drained at the earliest legal SRAM-reuse cycle.  This lets
    // a transfer start on an idle subset instead of waiting for the fixed
    // high 24..31 range as a unit.
    const std::size_t streamCount =
        program.hardware.streams_per_direction;
    const bool hasStreamReleases = lanes <= streamCount
        && program.stream_release_cycles.size()
            == program.hardware.encoded_streams
        && program.hardware.encoded_streams == 2 * streamCount;
    std::vector<std::uint64_t> durations(plans.size());
    std::vector<std::uint64_t> reusableCycles(plans.size());
    const auto initializedRegions = initialized_internal_regions(program);
    bool preloadPrefix = true;
    for (std::size_t index = 0; index < plans.size(); ++index) {
        auto& plan = plans[index];
        const auto sideBytes = std::max(plan.bytes[0], plan.bytes[1]);
        const auto c2cCycles =
            (sideBytes + fullBandwidth - 1) / fullBandwidth;
        // The linked ICU program describes only deterministic on-chip work.
        // DDR bandwidth, latency, queue depth and jitter are runtime state;
        // the page-ready event below absorbs their actual completion time.
        // Keeping them out of this duration makes one ICU image valid across
        // bandwidth changes instead of encoding a prediction as long NOPs.
        const auto transportGuard =
            hw::kMemEastBoundaryStreamRegisterColumn
            + hw::kTileRows + lanes;
        durations[index] = c2cCycles + transportGuard;
        // The compiler's dedicated-slice layout keeps activation scratch out
        // of the weight residency regions represented here. Consequently,
        // physically disjoint pages may be loaded before execution; pages that
        // share a bank/slice/row range retain their consumption-ordered JIT load.
        bool canPreload = !plan.runtime_prefetch;
        std::uint64_t initializedDataRelease = 0;
        bool overlapsInitializedData = false;
        for (const WeightResidencyRegion& incoming : plan.regions)
            for (const InitializedInternalRegion& initialized :
                 initializedRegions)
                if (regions_overlap(incoming, initialized.region)) {
                    overlapsInitializedData = true;
                    initializedDataRelease = std::max(initializedDataRelease,
                        std::min(initialized.release_cycle,
                            plan.ready_cycle));
                }
        if (overlapsInitializedData) {
            // Internal constants are materialized before execution and may
            // legally share SRAM with a later weight page.  Without a
            // initializer-specific timeline is its last legal use. If an
            // older binary has no such timeline, the first weight-consumer
            // cycle remains the conservative fallback. WAIT_EVENT still
            // absorbs real transport time when the window is too short.
            canPreload = false;
            reusableCycles[index] = std::max(reusableCycles[index], initializedDataRelease);
        }
        for (std::size_t previous = 0; previous < index; ++previous) {
            if (!plans_overlap_impl(plan, plans[previous])) continue;
            // DDR latency is intentionally nondeterministic. With no staging
            // buffer between DDR and the shared C2C/MEM path, launching before
            // the old page's release could let an early response overwrite
            // live SRAM. The event gate therefore opens no earlier than the
            // compiler-provided physical release cycle.
            const auto safeDmaStart = plans[previous].release_cycle;
            reusableCycles[index] = std::max(
                reusableCycles[index], safeDmaStart);
            // Loading this page before execution would overwrite the earlier
            // resident page regardless of whether that earlier page was
            // itself preloaded or fetched while the executable was running.
            // The latter case matters for chained reuse such as
            // projection -> projection -> down-projection page residency.
            canPreload = false;
        }
        // Pre-execution loads are a prefix of consumption order. A later
        // disjoint page must not jump ahead of an earlier runtime refill.
        canPreload = canPreload && preloadPrefix;
        preloadPrefix = canPreload;
        if (!canPreload)
            reusableCycles[index] = std::max(reusableCycles[index],
                native_mem_release_before(program, plan));
        plan.pre_execution = canPreload;
        if (plan.pre_execution) {
            // A single resident target owns one synchronized MEM queue.
            // Candidate routes are not parallel ingress into that queue.
            // Keep the DDR completion time out of the logical ICU calendar.
            if (plan.regions.size() == 1 && !plan.regions.front().wildcard_slice)
                durations[index] = (sideBytes + bytesPerLane - 1) / bytesPerLane
                    + hw::kMemEastBoundaryStreamRegisterColumn + hw::kTileRows + 1;
            plan.transfer_end_cycle = durations[index];
        }
    }

    std::vector<std::size_t> launchOrder;
    launchOrder.reserve(plans.size());
    for (std::size_t index = 0; index < plans.size(); ++index)
        if (!plans[index].pre_execution)
            launchOrder.push_back(index);
    // Plans are ordered by their compiler-provided first consumer. SRAM/SR
    // availability constrains when this page may launch, never which page
    // jumps ahead. This also keeps Gate/Up/Down page order consistent with
    // their single-MXM execution and consumer synchronization.

    // Each hemisphere has one C2C DMA ICU and one C2C RX ICU.  A page is one
    // coarse transport instruction on those queues: the following page may
    // not enter either queue until the complete transport window has ended.
    // The runtime additionally holds the next launch event until real DDR and
    // MEM completion, so this static cursor is the deterministic lower bound.
    std::uint64_t nextTransportCursor = 0;
    while (!launchOrder.empty()) {
        const std::size_t index = launchOrder.front();
        launchOrder.erase(launchOrder.begin());
        auto& plan = plans[index];
        // Do not arm a later page in an earlier idle window: its blocked MEM
        // queue could otherwise fence consumers of preceding pages while its
        // ordered DMA descriptor has not yet reached the launch boundary.
        // Usually keep MEM arming in transport order. When the ordered DMA
        // launch is already later than this page's nominal consumer, the
        // synchronized MEM packet must instead be armed after SRAM release
        // but before that consumer; it can wait for the future DMA event.
        plan.earliest_mem_cycle = nextTransportCursor > plan.ready_cycle
            ? reusableCycles[index]
            : std::max(reusableCycles[index], nextTransportCursor);
        // Once every overlapping SRAM region has been released, retaining
        // the transfer until just before its consumer only reduces the time
        // available to absorb DDR latency and jitter. Launch at the earliest
        // physically safe cycle; page-ready synchronization still protects
        // the consumer when runtime bandwidth is lower than planned.
        std::uint64_t earliest = std::max(
            reusableCycles[index], nextTransportCursor);
        // A graph compiler may reserve an exclusive SR ingress window
        // between complete operators. The page-ready rendezvous fences all
        // later consumers, including when physical DDR service is late.
        // Such a reservation is stronger than an executable-wide last-use
        // floor, which otherwise prevents an early page from preceding a
        // future operator that reuses the same SR lanes.
        bool hasIngressWindow = !plan.use_indices.empty();
        std::uint64_t ingressBegin = 0;
        std::uint64_t ingressEnd = plan.ready_cycle;
        for (const auto useIndex : plan.use_indices) {
            const auto& use = program.weight_page_uses.at(useIndex);
            const auto name = "c2c.window.binding:"
                + std::to_string(use.binding_index) + ".page:"
                + std::to_string(use.page_index);
            const auto window = std::ranges::find_if(program.timelines,
                [&](const BinaryTimeline& timeline) {
                    return timeline.name == name;
                });
            if (window == program.timelines.end()) {
                hasIngressWindow = false;
                break;
            }
            ingressBegin = std::max(ingressBegin, window->start_cycle);
            ingressEnd = std::min(ingressEnd, window->end_cycle);
        }
        if (hasIngressWindow && !program.transport_overlap_protocol) {
            if (ingressBegin >= ingressEnd
                || ingressEnd > plan.ready_cycle)
                throw std::logic_error("invalid compiler C2C ingress window");
            earliest = std::max(earliest, ingressBegin);
            plan.earliest_mem_cycle = std::max(
                plan.earliest_mem_cycle, ingressBegin);
        }
        plan.fabric_streams.clear();
        if (hasStreamReleases && !hasIngressWindow && !program.transport_overlap_protocol) {
            struct StreamSelection {
                std::uint64_t start{0};
                std::uint64_t end{std::numeric_limits<std::uint64_t>::max()};
                std::vector<std::uint16_t> streams{};
            } selected;
            std::vector<std::uint64_t> candidates {earliest};
            for (std::size_t stream = 0; stream < streamCount; ++stream) {
                if (!c2cCanUseDataStream(stream, lanes)) continue;
                const auto release =
                    program.stream_release_cycles[streamCount + stream];
                if (release > earliest) candidates.push_back(release);
            }
            std::ranges::sort(candidates);
            candidates.erase(std::ranges::unique(candidates).begin(),
                candidates.end());
            for (const std::uint64_t candidateStart : candidates) {
                std::vector<std::uint16_t> candidateStreams;
                // Prefer the conventional high streams when release times
                // tie, which keeps standalone/default page lowering stable.
                for (std::size_t stream = streamCount;
                     stream-- > 0
                     && candidateStreams.size() < lanes;) {
                    if (c2cCanUseDataStream(stream, lanes)
                        && program.stream_release_cycles[streamCount + stream]
                        <= candidateStart)
                        candidateStreams.push_back(
                            static_cast<std::uint16_t>(stream));
                }
                if (candidateStreams.empty()) continue;
                const auto active = static_cast<std::uint64_t>(
                    candidateStreams.size());
                const auto sideBytes = std::max(plan.bytes[0], plan.bytes[1]);
                const auto cycles = (sideBytes
                    + active * bytesPerLane - 1)
                    / (active * bytesPerLane);
                const auto guard =
                    hw::kMemEastBoundaryStreamRegisterColumn
                    + hw::kTileRows + active;
                const auto candidateEnd = candidateStart + cycles + guard;
                if (candidateEnd < selected.end
                    || (candidateEnd == selected.end
                        && candidateStart < selected.start))
                    selected = StreamSelection {candidateStart,
                        candidateEnd, std::move(candidateStreams)};
            }
            if (selected.streams.empty())
                throw std::logic_error(
                    "no ordinary West stream can carry a C2C weight page");
            plan.start_cycle = selected.start;
            plan.fabric_streams = std::move(selected.streams);
        } else {
            plan.start_cycle = earliest;
            for (std::size_t lane = 0; lane < lanes; ++lane)
                plan.fabric_streams.push_back(static_cast<std::uint16_t>(
                    c2cDataStream(lane, streamCount - static_cast<std::size_t>(lanes) + lane)));
        }
        const std::uint64_t activeLanes = plan.fabric_streams.size();
        const auto sideBytes = std::max(plan.bytes[0], plan.bytes[1]);
        const auto c2cCycles = (sideBytes
            + activeLanes * bytesPerLane - 1)
            / (activeLanes * bytesPerLane);
        const auto transportGuard =
            hw::kMemEastBoundaryStreamRegisterColumn
            + hw::kTileRows + activeLanes;
        durations[index] = c2cCycles + transportGuard;
        plan.transfer_end_cycle = plan.start_cycle + durations[index];
        // Common barriers serialize these transfers on physical time while
        // L is held at C. Carrying their durations into the next logical
        // lower bound would incorrectly reject same-C all-of dependencies.
        // SRAM reuse still constrains each individual page above; the final
        // linker and runtime enforce the physical transport dependency DAG.
        if (!program.common_barrier_protocol)
            nextTransportCursor = plan.transfer_end_cycle;
    }
}

bool weight_prefetch_plans_overlap(
    const WeightPrefetchPlan& lhs, const WeightPrefetchPlan& rhs)
{
    return plans_overlap_impl(lhs, rhs);
}

} // namespace ftlpu::software::runtime
