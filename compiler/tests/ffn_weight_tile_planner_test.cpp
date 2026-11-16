#include "ftlpu/compiler/Dialect/Schedule/Analysis/ffn_weight_tile_planner.hpp"

#include <algorithm>
#include <iostream>
#include <stdexcept>

using namespace ftlpu::compiler;

int main()
try {
    target::MemoryTopology memory;
    memory.words_per_bank = 2048;
    memory.sram_depth_rows = 2048;
    memory.bytes_per_word = 32;
    memory.dedicated_slice_roles = 1;
    memory.w8a16_weight_slice_base = 20;
    target::ThroughputModel throughput;
    throughput.mxms_per_hemisphere = 1;
    throughput.mxm_block_compute_enabled = 0;
    target::LPUTargetModel target(memory, {}, throughput);

    auto plan = tensor::planFfnWeightTiles(
        {32, 1536, 8960, 1536}, target);
    if (mlir::failed(plan))
        throw std::logic_error("Qwen FFN weight tiling failed");
    if (plan->bank_bytes != 64 * 1024
        || plan->projection_wave_count != 140
        || plan->weight_storage_slice_count != 32
        || plan->slice_group_count != 4
        || plan->projection_waves_per_page != 16
        || plan->projection_waves_per_slice_group != 8
        || plan->down_wave_count != 12
        || plan->down_reduction_blocks_per_page != 1024
        || plan->minimum_hidden_slices != 9
        || plan->pages.size() != 21)
        throw std::logic_error("unexpected Qwen FFN tile geometry: bank_bytes="
            + std::to_string(plan->bank_bytes) + " waves="
            + std::to_string(plan->projection_wave_count) + " storage_slices="
            + std::to_string(plan->weight_storage_slice_count) + " groups="
            + std::to_string(plan->slice_group_count) + " waves/page="
            + std::to_string(plan->projection_waves_per_page) + " waves/group="
            + std::to_string(plan->projection_waves_per_slice_group) + " down_waves="
            + std::to_string(plan->down_wave_count) + " reductions/page="
            + std::to_string(plan->down_reduction_blocks_per_page) + " hidden_slices="
            + std::to_string(plan->minimum_hidden_slices) + " pages="
            + std::to_string(plan->pages.size()) + " mxm_rows="
            + std::to_string(throughput.mxm_rows) + " tile_rows="
            + std::to_string(throughput.tile_rows));

    const auto projectionPages = std::count_if(
        plan->pages.begin(), plan->pages.end(), [](const auto& page) {
            return page.spans.size() == 2;
        });
    const auto downPages = plan->pages.size() - projectionPages;
    if (projectionPages != 9 || downPages != 12)
        throw std::logic_error("unexpected Qwen FFN page count");
    for (std::size_t index = 0; index < plan->pages.size(); ++index) {
        const auto& page = plan->pages[index];
        const auto bindingPage = index < projectionPages
            ? index : index - projectionPages;
        if (page.bank != static_cast<int64_t>(bindingPage % 2)
            || page.rows_per_slice <= 0
            || page.rows_per_slice > plan->bank_rows
            || page.transfer_cycles <= 0)
            throw std::logic_error("invalid FFN weight page");
    }
    if (plan->pages.front().rows_per_slice != 1536
        || plan->pages.front().spans[0].page_base_row != 0
        || plan->pages.front().spans[0].slice_group_count != 2
        || plan->pages.front().spans[1].slice_group_begin != 2
        || plan->pages[9].rows_per_slice != 2048
        || plan->pages[9].spans[0].reduction_block_count != 280)
        throw std::logic_error("Down K split does not honor 64 KiB bank");
    auto bankOnePlan = tensor::planFfnWeightTiles(
        {32, 1536, 8960, 1536}, target, 1);
    if (mlir::failed(bankOnePlan)
        || bankOnePlan->pages[0].bank != 1
        || bankOnePlan->pages[1].bank != 0
        || bankOnePlan->pages[projectionPages].bank != 1)
        throw std::logic_error("FFN page banks ignore the initial bank");

    memory.words_per_bank = 8192;
    memory.sram_depth_rows = 8192;
    target::LPUTargetModel largeTarget(memory, {}, throughput);
    auto compact = tensor::planFfnWeightTiles(
        {32, 1536, 8960, 1536}, largeTarget, 1);
    if (mlir::failed(compact)
        || !compact->bank_level_ping_pong
        || compact->projection_waves_per_page != 160
        || compact->projection_slice_groups_per_role != 4
        || compact->projection_gate_slice_group_base != 0
        || compact->projection_up_slice_group_base != 0
        || compact->down_output_waves_per_page != 1
        || compact->down_items_per_page != 4096
        || compact->down_items_per_slice_group != 1024
        || compact->pages.size() != 13)
        throw std::logic_error(
            "8192-row Qwen FFN did not select bank-level ping-pong");
    constexpr std::size_t compactProjectionPages = 1;
    if (compact->pages.front().spans.size() != 2
        || compact->pages.front().spans[0].bank != 1
        || compact->pages.front().spans[1].bank != 0
        || compact->pages.front().spans[0].slice_group_count != 4
        || compact->pages.front().spans[1].slice_group_count != 4)
        throw std::logic_error(
            "Gate/Up do not occupy opposite full banks");
    for (std::size_t pageIndex = 0; pageIndex < 12; ++pageIndex) {
        const auto& page = compact->pages[
            compactProjectionPages + pageIndex];
        const auto& span = page.spans.front();
        if (page.bank != 1 || span.bank != 1
            || span.slice_group_count != 1
            || span.slice_group_begin
                != static_cast<int64_t>(pageIndex / 3)
            || span.page_base_row
                != static_cast<int64_t>((pageIndex % 3) * 2240)
            || span.output_wave_begin != static_cast<int64_t>(pageIndex)
            || span.output_wave_count != 1
            || span.rows_per_slice != 2240)
            throw std::logic_error(
                "compact Down page does not group one slice-group residency");
    }
    auto streaming = tensor::planFfnWeightTiles(
        {32, 1536, 8960, 1536}, largeTarget, 1, true);
    if (mlir::failed(streaming)
        || streaming->pages.size() != compact->pages.size())
        throw std::logic_error(
            "8192-row Qwen FFN streaming plan has invalid geometry");
    for (std::size_t pageIndex = 0; pageIndex < 12; ++pageIndex) {
        const auto& page = streaming->pages[
            compactProjectionPages + pageIndex];
        const auto& span = page.spans.front();
        if (page.bank != 1 || span.bank != 1
            || span.slice_group_begin
                != static_cast<int64_t>(pageIndex / 3)
            || span.page_base_row
                != static_cast<int64_t>((pageIndex % 3) * 2240)
            || span.output_wave_count != 1
            || span.rows_per_slice != 2240)
            throw std::logic_error(
                "streaming Down page does not reuse the released Gate bank");
    }
    auto tasks = schedule::buildFfnWeightTileTaskPlan(
        *plan, {32, 1536, 8960, 1536}, target);
    schedule::ResourceScheduler resources;
    auto assignment = tasks.tasks.schedule(resources);
    if (mlir::failed(assignment)
        || tasks.page_tasks.size() != plan->pages.size())
        throw std::logic_error("cannot schedule FFN weight pages");
    for (std::size_t index = 1; index < tasks.page_tasks.size(); ++index) {
        const auto& previous = (*assignment)[
            tasks.page_tasks[index - 1].compute];
        const auto& prefetch = (*assignment)[
            tasks.page_tasks[index].prefetch];
        const auto& compute = (*assignment)[
            tasks.page_tasks[index].compute];
        if (compute.cycle < previous.end_cycle)
            throw std::logic_error("FFN compute pages overlap one MXM");
        for (std::size_t previous = index; previous-- > 0;) {
            if (plan->pages[previous].bank != plan->pages[index].bank)
                continue;
            const auto sharesSliceGroup = llvm::any_of(
                plan->pages[index].spans,
                [&](const tensor::FfnWeightTileSpan& current) {
                    return llvm::any_of(plan->pages[previous].spans,
                        [&](const tensor::FfnWeightTileSpan& earlier) {
                            return current.slice_group_begin
                                    < earlier.slice_group_begin
                                        + earlier.slice_group_count
                                && earlier.slice_group_begin
                                    < current.slice_group_begin
                                        + current.slice_group_count;
                        });
                });
            if (!sharesSliceGroup) continue;
            const auto& sameBank = (*assignment)[
                tasks.page_tasks[previous].compute];
            if (prefetch.cycle < sameBank.end_cycle)
                throw std::logic_error("C2C overwrites a live weight bank");
            break;
        }
    }

    // Partial physical pools must not force an invalid/odd paging geometry.
    // Pages use equal, complete load groups; the remainder is not reserved.
    for (int64_t sliceCount : {28, 32, 36, 40, 44, 48, 52}) {
        auto compactMemory = memory;
        compactMemory.slices_per_hemisphere = sliceCount;
        compactMemory.w8a16_weight_slice_base = 20;
        compactMemory.w8a16_weight_slice_stride = 1;
        const target::LPUTargetModel compactTarget(
            compactMemory, target.streams(), throughput);
        const auto candidate = tensor::planFfnWeightTiles(
            {32, 1536, 8960, 1536}, compactTarget, 1);
        const int64_t expectedSlices = sliceCount < 36 ? 8 : (sliceCount - 20) / 16 * 16;
        if (mlir::failed(candidate)
            || candidate->weight_storage_slice_count != expectedSlices
            || static_cast<int64_t>(candidate->storage_slices.size()) != expectedSlices
            || candidate->storage_slices.front() != 20
            || candidate->storage_slices.back() >= sliceCount)
            throw std::logic_error("compact FFN did not select a bounded page pool");
        int64_t gateWaves = 0, upWaves = 0;
        for (const auto& page : candidate->pages)
            for (const auto& span : page.spans) {
                if (span.slice_group_begin < 0 || span.slice_group_count <= 0
                    || span.slice_group_begin + span.slice_group_count
                        > candidate->slice_group_count
                    || span.page_base_row < 0 || span.rows_per_slice <= 0
                    || span.page_base_row + span.rows_per_slice > candidate->bank_rows
                    || span.bank < 0 || span.bank >= compactMemory.banks_per_slice)
                    throw std::logic_error("compact FFN page exceeds physical memory");
                if (span.kind == tensor::FfnWeightTileKind::Gate) gateWaves += span.output_wave_count;
                if (span.kind == tensor::FfnWeightTileKind::Up) upWaves += span.output_wave_count;
            }
        if (gateWaves != candidate->projection_wave_count || upWaves != gateWaves)
            throw std::logic_error("compact FFN paging lost projection work");
        for (const auto& page : candidate->pages)
            for (size_t i=0; i<page.spans.size(); ++i)
                for (size_t j=i+1; j<page.spans.size(); ++j) {
                    const auto &a=page.spans[i], &b=page.spans[j];
                    if (a.bank==b.bank && a.slice_group_begin < b.slice_group_begin+b.slice_group_count
                        && b.slice_group_begin < a.slice_group_begin+a.slice_group_count
                        && a.page_base_row < b.page_base_row+b.rows_per_slice
                        && b.page_base_row < a.page_base_row+a.rows_per_slice)
                        throw std::logic_error("Gate/Up page spans overwrite the same physical SRAM rows");
                }
    }
    std::cout << "ffn_weight_tile_planner_test passed: projection_pages="
              << projectionPages << " down_pages=" << downPages
              << " hidden_slices=" << plan->minimum_hidden_slices << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << "ffn_weight_tile_planner_test failed: "
              << error.what() << '\n';
    return 1;
}
