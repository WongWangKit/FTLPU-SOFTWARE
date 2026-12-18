#include "native_program_fixture.hpp"
#include "ftlpu/software/runtime/imem_capacity.hpp"
#include "ftlpu/software/runtime/cmodel_runtime.hpp"
#include "ftlpu/software/runtime/issue_inspector.hpp"
#include <memory>

#include <iostream>
#include <stdexcept>

namespace {

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

} // namespace

int main()
try {
    using namespace ftlpu;
    using namespace ftlpu::software::runtime;

    constexpr std::size_t kVectors = 7;
    const auto packet =
        InstructionControlUnit::MemIcu::encode_synchronized_raw_packet(
            kVectors, 17, 3, 2,
            MemInstruction::Write(64, StreamId::West(5)));
    const auto commands = encode_mem_synchronized_icu_packet(packet);
    const auto wait = encode_icu_control_raw_word(
        IcuControlInstruction::WaitEvent(17));

    BinaryProgram program;
    program.queues.push_back(QueueProgram {QueueKind::Mem, 0,
        {wait, commands[0], commands[1]}});

    const auto abstract = analyze_cmodel_abstract_imem(program);
    require(abstract.queues.size() == 1
            && abstract.queues[0].used_slots == 3
            && abstract.queues[0].coarse_program_entries == 1
            && abstract.queues[0].expanded_work == kVectors
            && abstract.encoded_work_entries == 1,
        "abstract iMEM accounting did not treat MEM_WRITE_SYNC as one coarse instruction");

    const auto physical = analyze_physical_imem(program);
    require(physical.queues.size() == 1
            && physical.queues[0].physical_slots == 3
            && physical.queues[0].physical_bits
                == 3 * program.hardware.icu_mem_instruction_bits
            && physical.used_slots == 3,
        "physical iMEM accounting did not preserve the two-word MEM_WRITE_SYNC packet");

    // Both resident launches and the independent MEM queue use absolute time.
    BinaryProgram executable;
    executable.max_cycle = 2200;
    executable.native_compute_images.push_back(test::vector_image({3, 2104}));
    QueueCommand read{};
    read.command=static_cast<isa::EncodedIcuCommand>(isa::IcuCommandOpcode::Instruction);
    read.instruction_kind=InstructionKind::Mem;read.word_count=2;
    const auto bits=isa::encode_mem_instruction(MemInstruction::Read(0,StreamId::East(0)));
    read.words[0]=static_cast<std::uint32_t>(bits);read.words[1]=static_cast<std::uint32_t>(bits>>32);
    executable.queues.push_back({QueueKind::Mem,0,{
        encode_icu_control_raw_word(IcuControlInstruction::Nop(100)),read,
        encode_icu_control_raw_word(IcuControlInstruction::Nop(1999)),read}});
    const auto report = analyze_physical_imem(executable);
    require(report.fits(), "native program exceeds target capacity");
    const auto images = prepare_program_images(executable, 0);
    require(images.size() == 2 && images.back().descriptor.storage == ProgramStorage::NativeVxm,
            "expected separate MEM and NVX1 storage");
    auto bad = executable;
    bad.hardware.icu_mem_imem_depth = 1;
    bool rejected = false;
    try { rejected = !analyze_physical_imem(bad).fits(); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "native compute hid MEM overflow");
    auto system = std::make_unique<TspSliceSystem>();
    CModelRuntime runtime(*system);
    runtime.load(executable);
    const auto run_window = [&] {
        std::array<unsigned,16> seen{};
        for (unsigned tick=0; tick<1100; ++tick) {
            runtime.run_cycles(1);
            const auto mask = system->vxm_unit().issued_stages(0);
            for (unsigned stage=0;stage<seen.size();++stage)
                seen[stage] += (mask >> stage) & 1u;
        }
        if (seen[0] != 1 || seen[1] != 1) {
            std::cerr << "logical cycle " << runtime.logical_cycles()
                      << " native done " << system->icu().native_vxm_iq().done()
                      << " VXM cycle " << system->vxm_unit().cycle() << " stage issues";
            for (auto count : seen) std::cerr << ' ' << count;
            throw std::runtime_error("native execution lost or repeated a chain head or tail");
        }
    };
    run_window();
    const auto first_vxm_cycles = system->vxm_unit().cycle();
    require(!system->icu().native_vxm_iq().done(),"second command issued too early");
    run_window();
    require(system->icu().native_vxm_iq().done(),"native VXM queue did not drain");
    require(system->icu().mem_iq(0).issued_count()==2,
        "compute reload reset or repeated the independent MEM program");
    require(runtime.logical_cycles()==2200,"compute reload changed the global logical clock");
    // The native slice retains a cumulative clock and only the current tick's
    // fixed-size stage masks. Both segments finish with a long idle tail.
    const auto& vxm = system->vxm_unit();
    require(first_vxm_cycles >= 1100 && vxm.cycle() >= first_vxm_cycles + 1100,
        "compute reload must preserve the cumulative VXM clock");
    require(vxm.issued_stages(0) == 0 && vxm.arithmetic_stages(0) == 0,
        "idle VXM stage masks must not retain activity from earlier cycles");
    std::cout << "imem_capacity_test passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "imem_capacity_test failed: " << error.what() << '\n';
    return 1;
}
