#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/software/runtime/cmodel_runtime.hpp"

#include "ftlpu/software/runtime/runtime_execution_trace.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void check_issue_reuse(ftlpu::TspSliceSystem& system, std::filesystem::path path)
{
    using namespace ftlpu::software::runtime;
    BinaryProgram program;
    RuntimeExecutionTrace trace;
    trace.reset(program);
    trace.set_window(1, 15);
    trace.vxm_log() << "NVX3 cycle=2 SL=0 load=1 execute=1 done=1\n";
    trace.sample(system, 2, true);
    const auto& current = trace.native_issues();
    require(current.size() == 3 && current[0].opcode == "NVX3_CONFIGURE"
            && current[1].opcode == "NVX3_EXECUTE" && current[2].opcode == "NVX3_DONE",
            "missing simultaneous native launch labels");
    trace.vxm_log() << " SL=0 load=0 execute=0 done=1\n";
    trace.sample(system, 3, true);
    require(current.size() == 1 && current[0].opcode == "NVX3_DONE"
            && current[0].resource == "VXM.Done", "stale native issue after a shorter edge");
    BinaryWeightPageUse page;
    page.binding_index = 32;
    page.page_index = 3;
    page.bank = 1;
    page.ready_cycle = 91;
    trace.sample(system, 4, false, &page);
    require(current.empty(), "page hold replayed a launch");
    trace.sample(system, 5, false, &page);
    // Same object with different values. Each field participates in the key.
    ++page.ready_cycle;
    trace.sample(system, 6, false, &page);
    page.bank = 0;
    trace.sample(system, 7, false, &page);
    ++page.page_index;
    trace.sample(system, 8, false, &page);
    ++page.binding_index;
    trace.sample(system, 9, false, &page);
    trace.sample(system, 10, false);
    trace.record_interval(11, 12, "q,\"x\"", "\"quoted\" text,\nlast\"");
    trace.vxm_log() << " SL=0 load=1 execute=0 done=0\n";
    trace.sample(system, 14, true);
    require(current.size() == 1, "last native event was not observed");
    trace.sample(system, 16, true);
    require(current.empty(), "window end leaked old launches");
    trace.begin_segment(program, 12, true);
    trace.sample(system, 1, false, &page);
    path += ".launch.csv";
    trace.write_csv(path);
    std::ifstream input(path);
    const std::string csv{std::istreambuf_iterator<char>(input), {}};
    for (const char* fragment : {
            "4,6,\"ICU.PageReadyWait\",\"wait=page_ready binding=32 page=3 bank=1 consumer_cycle=91 source=runtime issues=2",
            "6,7,\"ICU.PageReadyWait\",\"wait=page_ready binding=32 page=3 bank=1 consumer_cycle=92 ",
            "7,8,\"ICU.PageReadyWait\",\"wait=page_ready binding=32 page=3 bank=0 consumer_cycle=92 ",
            "8,9,\"ICU.PageReadyWait\",\"wait=page_ready binding=32 page=4 bank=0 consumer_cycle=92 ",
            "9,10,\"ICU.PageReadyWait\",\"wait=page_ready binding=33 page=4 bank=0 consumer_cycle=92 ",
            "10,11,\"ICU.PageReadyWait\",\"wait=page_ready source=runtime issues=1",
            "11,12,\"q,\"\"x\"\"\",\"\"\"quoted\"\" text,\nlast\"\" source=runtime",
            "9,10,\"ICU.PageReadyWait\",\"wait=page_ready binding=33 page=4 bank=0 consumer_cycle=92 source=runtime issues=2\",\"repeat2d\",1,0,0,2,4,"})
        require(csv.find(fragment) != std::string::npos, fragment);
}

} // namespace

int main(int argc, char** argv)
try {
    if (argc != 2)
        throw std::runtime_error(
            "usage: mem_execution_trace_test output.mem.csv");

    using namespace ftlpu;
    using namespace ftlpu::software::runtime;

    IcuProgram schedule;
    schedule.emit_mem(1,
        InstructionControlUnit::mem_queue(Hemisphere::East, 2, 1),
        MemInstruction::Read(17, StreamId::East(3)));
    // Slice 2 emits at the right boundary of MEM group 0. Slice 4 consumes
    // that same eastbound stream at the left boundary of group 1 one cycle
    // later, exercising the write operation without host injection.
    schedule.emit_mem(2,
        InstructionControlUnit::mem_queue(Hemisphere::East, 4, 0),
        MemInstruction::Write(41, StreamId::East(3)));
    schedule.emit_mem(3,
        InstructionControlUnit::mem_queue(Hemisphere::West, 4, 0),
        MemInstruction::Read(29, StreamId::West(5)));

    BinaryProgram program;
    program.max_cycle = schedule.last_cycle();
    program.queues = schedule.encode_queues();

    TspSliceSystem system;
    CModelRuntime runtime(system);
    runtime.enable_mem_execution_trace();
    runtime.load(program);
    for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane) {
            system.initialize_mem_sram_lane_byte(
                Hemisphere::East, 2, 1, tile, 17, lane,
                static_cast<std::uint8_t>(0x10 + tile * 8 + lane));
            system.initialize_mem_sram_lane_byte(
                Hemisphere::West, 4, 0, tile, 29, lane,
                static_cast<std::uint8_t>(0x80 + tile * 8 + lane));
        }
    }
    // The original 16-edge window ends at tile 13 on a 20-tile MAX.
    // Keep it on small configurations and include the last transfer on
    // larger ones. The issue and per-tile commit cycles remain exact.
    const auto edges = program.max_cycle + hw::kTileRows;
    runtime.run_cycles(edges > 16 ? edges : 16);

    const auto path = std::filesystem::path(argv[1]);
    std::filesystem::create_directories(path.parent_path());
    runtime.write_mem_execution_trace_csv(path);

    std::ifstream input(path);
    const std::string csv {
        std::istreambuf_iterator<char>(input),
        std::istreambuf_iterator<char>()};
    require(csv.starts_with(
                "cycle,hemisphere,slice,bank,port,tile,stage,action,"),
        "MEM trace CSV header is missing");
    require(csv.find(",E,2,1,read,,\"icu\",\"issue\",\"Read\",17,E,3,")
            != std::string::npos,
        "east MEM ICU issue was not traced");
    require(csv.find(",W,4,0,read,,\"icu\",\"issue\",\"Read\",29,W,5,")
            != std::string::npos,
        "west MEM ICU issue was not traced");
    require(csv.find(",E,2,1,read,0,\"pipeline\",\"execute\",\"Read\",17,E,3,")
            != std::string::npos
            && csv.find(",E,2,1,read,3,\"pipeline\",\"execute\",\"Read\",17,E,3,")
                != std::string::npos,
        "MEM tile pipeline was not traced across all stages");
    require(csv.find(",E,2,1,read,0,\"sram\",\"read_to_sr\",\"Read\",17,E,3,")
            != std::string::npos
            && csv.find("1011121314151617") != std::string::npos,
        "MEM SRAM transfer payload was not traced");
    require(csv.find(",E,4,0,write,,\"icu\",\"issue\",\"Write\",41,E,3,")
            != std::string::npos
            && csv.find(",E,4,0,write,0,\"sram\",\"write_commit\",\"Write\",41,E,3,")
                != std::string::npos,
        "MEM SRAM write commit was not traced");
    for (std::size_t tile = 0; tile < hw::kTileRows; ++tile) {
        const auto commit = "\n" + std::to_string(2 + tile) + ",E,4,0,write," +
            std::to_string(tile) + ",\"sram\",\"write_commit\",\"Write\",41,E,3,";
        const auto at = csv.find(commit);
        require(at != std::string::npos && csv.find(commit, at + 1) == std::string::npos,
                "expected one MEM write on the exact tile commit edge");
        for (std::size_t lane = 0; lane < hw::kLanesPerTile; ++lane)
            require(system.read_mem_sram_lane_byte(
                        Hemisphere::East, 4, 0, tile, 41, lane)
                    == static_cast<std::uint8_t>(0x10 + tile * 8 + lane),
                "traced MEM write did not commit the expected SRAM byte");
    }

    check_issue_reuse(system, path);
    std::cout << "mem_execution_trace_test passed: " << path << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << "mem_execution_trace_test failed: "
              << error.what() << '\n';
    return 1;
}
