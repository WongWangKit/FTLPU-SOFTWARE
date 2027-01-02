#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/software/runtime/cmodel_runtime.hpp"

#include "ftlpu/system/stream_topology_builder.hpp"
#include "ftlpu/sxm/config.hpp"
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>

namespace {

void require(bool condition, const char* message)
{
    if (!condition) throw std::logic_error(message);
}


} // namespace

int main(int argc, char** argv)
try {
    if (argc != 2) throw std::runtime_error("usage: sxm_binary_roundtrip_test program.ftlpu");

    using namespace ftlpu;
    using namespace ftlpu::software::runtime;
    IcuProgram icu_program;
    const auto transpose = SxmInstruction::LocalTranspose({2}, {8});
    const auto rotate = SxmInstruction::VectorRotate({16}, {32}, 1);
    const auto layout = make_configured_stream_layout();
    const auto start = hw::kMemGroups + hw::kC2cToSxmStreamRegisterColumns + 32;
    const auto rotate_start = start + 2 * sxm_config::lanes + hw::kTileRows;
    for (std::size_t byte = 0; byte < 2; ++byte) {
        const auto delay = software::stream_timing::issue_distance(
            layout.mem_ports.output_column(byte, StreamDirection::East),
            layout.sxm_ports.input_column(StreamDirection::East));
        const auto queue = byte * hw::kMemBanksPerSlice;
        for (std::size_t beat = 0; beat < sxm_config::lanes; ++beat)
            icu_program.emit_mem(start + beat - delay, queue,
                MemInstruction::Read(beat, StreamId::East(2 + byte)));
        icu_program.emit_mem(rotate_start - delay, queue, MemInstruction::Read(0, StreamId::East(16 + byte)));
    }
    icu_program.emit_sxm_transpose(start, Hemisphere::East, transpose);
    icu_program.emit_sxm_permute(rotate_start, Hemisphere::East, rotate);

    BinaryProgram program;
    program.hardware.mxms_per_hemisphere = 1;
    program.target_abi = lpu_32stream_target_abi(
        program.hardware.mxms_per_hemisphere);
    program.memory_floors.push_back({1, 7, hw::kSramDepthRows, 1});
    BinaryBinding binding;
    binding.index = 3;
    binding.access = BindingAccess::Internal;
    binding.role = "attention_input";
    binding.name = "rms1_result";
    binding.ready_cycle = 1234;
    binding.bank = 1;
    program.bindings.push_back(binding);
    program.timelines.push_back({"rmsnorm.transpose", 7, 13});
    program.max_cycle = rotate_start + sxm_config::rotate_latency + hw::kTileRows;
    program.queues = icu_program.encode_queues();
    std::erase_if(program.queues, [](const auto& q) { return q.commands.empty(); });
    const auto path = std::filesystem::path(argv[1]);
    std::filesystem::create_directories(path.parent_path());
    write_binary_program(program, path);

    const auto decoded = read_binary_program(path);
    if (decoded.bindings.size() != 1
        || decoded.bindings[0].role != "attention_input"
        || decoded.bindings[0].name != "rms1_result"
        || decoded.bindings[0].ready_cycle != 1234
        || decoded.bindings[0].bank != 1)
        return 1;
    require(decoded.timelines.size() == 1
            && decoded.timelines[0].name == "rmsnorm.transpose"
            && decoded.timelines[0].start_cycle == 7
            && decoded.timelines[0].end_cycle == 13,
        "timeline metadata was not preserved");
    require(decoded.target_name == kLpu32StreamTargetName,
        "target name was not preserved");
    require(decoded.target_abi == lpu_32stream_target_abi(1),
        "target ABI was not preserved");
    require(decoded.hardware.mxms_per_hemisphere == 1,
        "logical MXM topology was not preserved");
    require(decoded.memory_floors.size() == 1
            && decoded.memory_floors[0].hemisphere == 1
            && decoded.memory_floors[0].slice == 7
            && decoded.memory_floors[0].first_free_row == hw::kSramDepthRows
            && decoded.memory_floors[0].bank == 1,
        "per-slice MEM floor was not preserved");
    require(decoded.queues.size() == 4, "missing SXM queues");
    for (const auto& queue : decoded.queues) {
        if (queue.kind == QueueKind::Mem) continue;
        const auto& expected = queue.kind == QueueKind::SxmTranspose ? transpose : rotate;
        const auto& command = queue.commands.back();
        const auto actual = decode_sxm_command(command);
        require(actual.opcode == expected.opcode && actual.src_streams == expected.src_streams &&
                actual.dst_streams == expected.dst_streams && actual.shift_distance == expected.shift_distance,
            "SXM stream operand changed during binary roundtrip");
        auto malformed = command;
        malformed.words[2] = 1;
        bool invalid = false;
        try { (void)decode_sxm_command(malformed); }
        catch (const std::invalid_argument&) { invalid = true; }
        require(invalid, "SXM decoder accepted reserved bits");
    }

    auto incompatible = decoded;
    incompatible.target_name = "incompatible-test-target";
    incompatible.target_abi ^= 1;
    auto rejected_system = std::make_unique<TspSliceSystem>();
    CModelRuntime rejected_runtime(*rejected_system);
    bool rejected = false;
    try {
        rejected_runtime.load(incompatible);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "CModel runtime accepted an incompatible target ABI");

    auto system = std::make_unique<TspSliceSystem>();
    CModelRuntime runtime(*system);
    runtime.load(decoded);
    require(system->hardware_configuration().mxms_per_hemisphere == 1,
        "CModel instance did not select the executable MXM topology");
    runtime.run_cycles(program.max_cycle+128);

    auto retired = decoded;
    retired.queues.push_back({QueueKind::MxmCompute, 0, {{0, InstructionKind::Mxm, 2, {}}}});
    bool old_queue_rejected = false;
    try { (void)prepare_program_images(retired, 0); }
    catch (const std::invalid_argument&) { old_queue_rejected = true; }
    require(old_queue_rejected, "retired distributed MXM queue accepted");

    auto oversized = decoded;
    oversized.hardware.mxms_per_hemisphere =
        static_cast<std::uint32_t>(hw::kMxmsPerHemisphere + 1);
    oversized.target_abi = executable_target_abi(oversized.hardware);
    bool oversized_rejected = false;
    try {
        runtime.load(oversized);
    } catch (const std::invalid_argument&) {
        oversized_rejected = true;
    }
    require(oversized_rejected,
        "CModel runtime accepted a topology beyond physical capacity");

    auto shallow_sram = decoded;
    shallow_sram.hardware.sram_depth_rows = 1024;
    shallow_sram.target_abi = executable_target_abi(shallow_sram.hardware);
    // Distributed AXI addresses are tied to the compiled SRAM geometry.
    // Legacy transports allow a smaller logical SRAM on the same chip.
    if constexpr (AxiProfile::distributed && hw::kSramDepthRows != 1024) {
        bool depth_rejected = false;
        try {
            runtime.load(shallow_sram);
        } catch (const std::invalid_argument& error) {
            depth_rejected = std::string_view(error.what()).find(
                "hardware mismatch for sram_depth_rows") != std::string_view::npos;
        }
        require(depth_rejected, "distributed AXI accepted a mismatched SRAM depth");
    } else {
        runtime.load(shallow_sram);
    }
    const auto depth = AxiProfile::distributed ? hw::kSramDepthRows : 1024u;
    require(system->hardware_configuration().sram_depth_rows == depth,
        "unexpected SRAM depth after loading the test profile");
    bool row_rejected = false;
    try {
        system->initialize_mem_sram_lane_byte(
            Hemisphere::East, 0, 0, depth, 0, 1);
    } catch (const std::out_of_range&) {
        row_rejected = true;
    }
    require(row_rejected,
        "CModel SRAM did not enforce the test-selected logical depth");
    std::cout << "sxm_binary_roundtrip_test passed\n";
    return 0;
} catch (const std::exception& ex) {
    std::cerr << "sxm_binary_roundtrip_test failed: " << ex.what() << '\n';
    return 1;
}
