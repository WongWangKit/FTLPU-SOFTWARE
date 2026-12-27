#include "ftlpu/software/runtime/model_session.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ftlpu;
using namespace ftlpu::software::runtime;

BinaryProgram make_program(std::uint16_t bank)
{
    BinaryProgram program;
    BinaryBinding weight;
    weight.index = 0;
    weight.access = BindingAccess::Input;
    weight.element_type = BindingElementType::I8;
    weight.layout = BindingLayout::Vector;
    weight.byte_size = hw::kPhysicalVectorBytes;
    weight.base_row = 10;
    weight.instruction_count = 1;
    weight.address_stride = 1;
    weight.shape = {hw::kPhysicalVectorBytes};
    weight.slices = {16};
    weight.role = "weight";
    weight.name = "weight.packed";
    weight.hemisphere_mask = 2;
    weight.bank = bank;
    program.bindings.push_back(std::move(weight));
    program.max_cycle = 96;
    // This transport-only fixture has no compute SR users. Supply the same
    // explicit idle-stream proof that the compiler records for real programs.
    program.stream_release_cycles.assign(program.hardware.encoded_streams, 0);
    return program;
}

std::vector<std::uint8_t> page_bytes(std::uint8_t base)
{
    std::vector<std::uint8_t> bytes(hw::kPhysicalVectorBytes);
    for (std::size_t index = 0; index < bytes.size(); ++index)
        bytes[index] = static_cast<std::uint8_t>(base + index);
    return bytes;
}

void run_overlap_hazard_test()
{
    BinaryProgram layer0 = make_program(0);
    BinaryBinding scratch;
    scratch.index = 0;
    scratch.access = BindingAccess::Internal;
    scratch.element_type = BindingElementType::I8;
    scratch.layout = BindingLayout::Vector;
    scratch.byte_size = hw::kPhysicalVectorBytes;
    scratch.base_row = 10;
    scratch.instruction_count = 1;
    scratch.address_stride = 1;
    scratch.shape = {hw::kPhysicalVectorBytes};
    scratch.slices = {16};
    scratch.role = "workspace";
    scratch.name = "next-bank-overlap";
    scratch.hemisphere_mask = 2;
    scratch.bank = 1;
    layer0.bindings.push_back(std::move(scratch));

    ModelPackage package;
    package.model_name = "two-layer-c2c-page-hazard";
    package.architecture = "Qwen2ForCausalLM";
    package.executables = {
        {"layer.bank0.hazard", std::move(layer0), {}},
        {"layer.bank1", make_program(1), {}},
    };
    for (std::uint32_t layer = 0; layer < 2; ++layer) {
        const std::string name = "layers." + std::to_string(layer)
            + ".weights.packed";
        package.tensors.push_back(ModelTensor {
            name, BindingElementType::I8, {hw::kPhysicalVectorBytes},
            page_bytes(static_cast<std::uint8_t>(0x20 + layer * 0x30)),
            ModelTensorEncoding::TargetPackedSramVectors});
        ModelWeightPage page;
        page.layer = layer;
        page.bank = static_cast<std::uint16_t>(layer);
        page.tensors = {name};
        page.segments.push_back(ModelWeightPage::Segment {
            name, 0, 1, 16, 10, 1, 5});
        package.weight_pages.push_back(std::move(page));
        package.invocations.push_back(ModelInvocation {
            "layers." + std::to_string(layer), layer, {{0, name}}, {}, {},
            layer});
    }

    auto system = std::make_unique<C2cDmaSystem>(
        Ddr4Config {32, 2, 2, 256, 8});
    ModelSession session(*system);
    // One vector would fit before the cursor wraps. Even that first
    // vector must remain untouched if the two-page reservation fails.
    constexpr auto nearEnd = UINT64_MAX - 2 * hw::kPhysicalVectorBytes + 1;
    C2cVector guard{};
    guard.payload[0][0] = 0x9b;
    system->ddr4().initialize_vector(nearEnd, guard);
    bool rejected = false;
    try { session.load(package, nearEnd); }
    catch (const std::overflow_error&) { rejected = true; }
    if (!rejected || system->ddr4().read_vector(nearEnd).payload[0][0] != 0x9b)
        throw std::runtime_error("overflowing weight pages modified DDR");
    session.load(std::move(package));
    session.enable_execution_trace();
    session.run_invocation(0, 0);
    if constexpr (AxiProfile::distributed) {
        // No BARR, reload or drain ticks precede this single deferred page.
        // The last boundary tick ends exactly when that page becomes ready.
        const auto start = system->program_loader().statistics().program_start;
        const auto wait = session.stats().weight_page_boundary_wait_cycles;
        if (!start || !wait)
            throw std::runtime_error("deferred weight page did not wait at the boundary");
        // Linking the lookahead descriptors extends the original logical program.
        // Use the length actually executed, then verify against the device clock.
        const auto expected = *start + session.stats().main_logical_cycles + wait;
        if (expected != system->cycle())
            throw std::runtime_error("lookahead boundary did not end on the device clock");
        const auto path = std::filesystem::temp_directory_path() /
            ("ftlpu_lookahead_" + std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()) + ".csv");
        session.write_execution_trace_csv(path);
        std::ifstream input(path);
        std::string row;
        while (std::getline(input, row))
            if (row.find(" phase=inter_invocation_lookahead") != std::string::npos)
                break;
        input.close();
        std::filesystem::remove(path);
        if (row.find(" actual_ready=" + std::to_string(expected)
                     + " phase=inter_invocation_lookahead") == std::string::npos)
            throw std::runtime_error("lookahead readiness did not match the physical clock: "
                                     + std::to_string(expected) + " vs " + row);
    }
    session.run_invocation(1, 0);
    // The scratch binding remains live through this invocation. Prefetch
    // must incur a boundary wait after that lifetime; it cannot be hidden.
    const ModelSessionStats& stats = session.stats();
    if (stats.weight_page_prefetches != 2
        || stats.weight_page_deferred_prefetches != 1
        || stats.weight_page_hidden_prefetches != 1
        || stats.weight_page_boundary_wait_cycles == 0)
        throw std::runtime_error(
            "session did not wait for the live next-bank scratch before prefetch: "
            "prefetches=" + std::to_string(stats.weight_page_prefetches)
            + " deferred="
            + std::to_string(stats.weight_page_deferred_prefetches)
            + " hidden="
            + std::to_string(stats.weight_page_hidden_prefetches)
            + " boundary_wait="
            + std::to_string(stats.weight_page_boundary_wait_cycles));
}

void run_resident_then_page_test()
{
    BinaryProgram program = make_program(0);
    BinaryBinding bias;
    bias.index = 1;
    bias.access = BindingAccess::Input;
    bias.element_type = BindingElementType::I8;
    bias.layout = BindingLayout::Vector;
    bias.byte_size = hw::kPhysicalVectorBytes;
    bias.base_row = hw::kSramDepthRows - 1;
    bias.instruction_count = 1;
    bias.address_stride = 1;
    bias.shape = {hw::kPhysicalVectorBytes};
    bias.slices = {17};
    bias.role = "bias";
    bias.name = "bias.resident";
    bias.hemisphere_mask = 2;
    bias.bank = 0;
    program.bindings.push_back(std::move(bias));

    const auto weight = page_bytes(0x20);
    const auto resident = page_bytes(0xa0);
    ModelPackage package;
    package.model_name = "resident-then-c2c-page";
    package.architecture = "Qwen2ForCausalLM";
    package.executables = {{"layer.bank0", std::move(program), {}}};
    package.tensors.push_back(ModelTensor {
        "layers.0.weights.packed", BindingElementType::I8,
        {hw::kPhysicalVectorBytes}, weight,
        ModelTensorEncoding::TargetPackedSramVectors});
    package.tensors.push_back(ModelTensor {
        "layers.0.bias", BindingElementType::I8,
        {hw::kPhysicalVectorBytes}, resident});
    ModelWeightPage page;
    page.layer = 0;
    page.bank = 0;
    page.tensors = {"layers.0.weights.packed"};
    page.segments.push_back(ModelWeightPage::Segment {
        "layers.0.weights.packed", 0, 1, 16, 10, 1, 5});
    package.weight_pages.push_back(std::move(page));
    package.invocations.push_back(ModelInvocation {
        "layers.0", 0,
        {{0, "layers.0.weights.packed"}, {1, "layers.0.bias"}},
        {}, {}, 0});

    auto system = std::make_unique<C2cDmaSystem>(
        Ddr4Config {32, 2, 2, 256, 8});
    ModelSession session(*system);
    session.load(std::move(package));
    if (session.stats().resident_uploads != 1)
        throw std::runtime_error("resident bias was not uploaded");
    session.run_invocation(0, 0);
    if (session.stats().weight_page_prefetches != 1)
        throw std::runtime_error("weight page was not loaded after resident data");

    for (std::size_t byte = 0; byte < weight.size(); ++byte) {
        const auto actual = system->chip().read_mem_sram_lane_byte(
            Hemisphere::West, 16, 0,
            byte / hw::kLanesPerTile, 10,
            byte % hw::kLanesPerTile);
        if (actual != weight[byte])
            throw std::runtime_error(
                "weight page was corrupted after resident upload");
    }
    for (std::size_t byte = 0; byte < resident.size(); ++byte) {
        const auto actual = system->chip().read_mem_sram_lane_byte(
            Hemisphere::West, 17, 0,
            byte / hw::kLanesPerTile, hw::kSramDepthRows - 1,
            byte % hw::kLanesPerTile);
        if (actual != resident[byte])
            throw std::runtime_error(
                "resident data did not survive the ICU execution reset");
    }
}

} // namespace

int main()
try {
    ModelPackage package;
    package.model_name = "three-layer-c2c-page-session";
    package.architecture = "Qwen2ForCausalLM";
    package.executables = {
        {"layer.bank0", make_program(0), {}},
        {"layer.bank1", make_program(1), {}},
        {"layer.bank0.reuse", make_program(0), {}},
    };
    for (std::uint32_t layer = 0; layer < 3; ++layer) {
        const std::string name = "layers." + std::to_string(layer)
            + ".weights.packed";
        package.tensors.push_back(ModelTensor {
            name, BindingElementType::I8, {hw::kPhysicalVectorBytes},
            page_bytes(static_cast<std::uint8_t>(0x20 + layer * 0x30)),
            ModelTensorEncoding::TargetPackedSramVectors});
        ModelWeightPage page;
        page.layer = layer;
        page.bank = static_cast<std::uint16_t>(layer % 2);
        page.tensors = {name};
        page.segments.push_back(ModelWeightPage::Segment {
            name, 0, 1, 16, 10, 1, 5});
        package.weight_pages.push_back(std::move(page));
        package.invocations.push_back(ModelInvocation {
            "layers." + std::to_string(layer), layer, {{0, name}}, {}, {},
            layer});
    }

    auto system = std::make_unique<C2cDmaSystem>(
        Ddr4Config {32, 2, 2, 256, 8});
    const auto require_c2c = [&](const char* stage) {
        if (!system->chip().has_c2c(Hemisphere::East)
            || !system->chip().has_c2c(Hemisphere::West))
            throw std::runtime_error(
                std::string("C2C endpoints detached at ") + stage);
    };
    require_c2c("system construction");
    ModelSession session(*system);
    session.load(std::move(package));
    require_c2c("session load");
    if (session.memory_plan().invocations[0].inputs[0].transfer
            != SessionTransferKind::WeightPage
        || session.memory_plan().invocations[1].inputs[0].transfer
            != SessionTransferKind::WeightPage)
        throw std::runtime_error(
            "session planner did not classify packed inputs as weight pages: "
            + std::to_string(static_cast<int>(session.memory_plan()
                  .invocations[0].inputs[0].transfer))
            + "," + std::to_string(static_cast<int>(session.memory_plan()
                  .invocations[1].inputs[0].transfer))
            + " page=" + std::to_string(
                  session.package().invocations[0].weight_page)
            + "," + std::to_string(
                  session.package().invocations[1].weight_page)
            + " input=" + session.package().invocations[0].inputs[0].value
            + " page_tensor="
            + session.package().weight_pages[0].tensors[0]
            + "," + session.package().weight_pages[1].tensors[0]);
    session.run_invocation(0, 0);
    require_c2c("first invocation");

    for (std::size_t bank = 0; bank < 2; ++bank) {
        const auto expected = page_bytes(
            static_cast<std::uint8_t>(0x20 + bank * 0x30));
        for (std::size_t byte = 0; byte < expected.size(); ++byte) {
            const auto actual = system->chip().read_mem_sram_lane_byte(
                Hemisphere::West, 16, bank,
                byte / hw::kLanesPerTile, 10,
                byte % hw::kLanesPerTile);
            if (actual != expected[byte])
                throw std::runtime_error(
                    "session C2C page data mismatch");
        }
    }
    session.run_invocation(1, 0);
    require_c2c("second invocation");
    const auto expectedLayer2 = page_bytes(0x80);
    for (std::size_t byte = 0; byte < expectedLayer2.size(); ++byte) {
        const auto actual = system->chip().read_mem_sram_lane_byte(
            Hemisphere::West, 16, 0,
            byte / hw::kLanesPerTile, 10,
            byte % hw::kLanesPerTile);
        if (actual != expectedLayer2[byte])
            throw std::runtime_error(
                "layer 2 did not overwrite bank 0 during layer 1");
    }
    session.run_invocation(2, 0);
    require_c2c("third invocation");
    if (session.stats().weight_page_prefetches != 3
        || session.stats().weight_page_prefetch_bytes
            != 3 * hw::kPhysicalVectorBytes
        || session.stats().weight_page_initial_wait_cycles == 0
        || session.stats().weight_page_boundary_wait_cycles != 0
        || session.stats().weight_page_hidden_prefetches != 2
        || session.stats().weight_page_wait_cycles
            != session.stats().weight_page_initial_wait_cycles)
        throw std::runtime_error(
            "session did not fully hide layer-to-layer C2C prefetch: prefetches="
            + std::to_string(session.stats().weight_page_prefetches)
            + " bytes=" + std::to_string(session.stats().weight_page_prefetch_bytes)
            + " initial=" + std::to_string(session.stats().weight_page_initial_wait_cycles)
            + " boundary=" + std::to_string(session.stats().weight_page_boundary_wait_cycles)
            + " hidden=" + std::to_string(session.stats().weight_page_hidden_prefetches)
            + " wait=" + std::to_string(session.stats().weight_page_wait_cycles));
    if (!session.memory_plan().resident_tensors.empty())
        throw std::runtime_error(
            "C2C pages were also allocated as resident weights");
    run_overlap_hazard_test();
    run_resident_then_page_test();
    std::cout << "model_session_c2c_weight_pages_test passed"
              << " prefetches="
              << session.stats().weight_page_prefetches
              << " initial_wait_cycles="
              << session.stats().weight_page_initial_wait_cycles
              << " boundary_wait_cycles="
              << session.stats().weight_page_boundary_wait_cycles
              << " hidden_prefetches="
              << session.stats().weight_page_hidden_prefetches
              << " deferred_prefetches="
              << session.stats().weight_page_deferred_prefetches << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << "model_session_c2c_weight_pages_test failed: "
              << error.what() << '\n';
    return 1;
}
