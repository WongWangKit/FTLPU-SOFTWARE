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

    // A drain split must preserve absolute issue cycles and raw header bits.
    BinaryProgram segmented;
    segmented.max_cycle=25;
    segmented.timelines.push_back({"node.imem.drain.test",0,20});
    VxmLaneAluInstruction lane{};
    lane.operation=VxmAluOpcode::Bypass;
    lane.lhs=VxmLaneOperand::Imm(1.f);
    lane.rhs=VxmLaneOperand::Imm(1.f);
    const auto instruction=isa::encode_vxm_instruction(0,VxmChainDepth::Two,lane);
    QueueProgram queue{QueueKind::Vxm,0,{}};
    for(auto waitCycles:{3u,21u}) {
        if(waitCycles)queue.commands.push_back({isa::encode_icu_nop(waitCycles)});
        queue.commands.push_back(QueueCommand{0,InstructionKind::Vxm,3,{std::uint32_t(instruction.control),std::uint32_t(instruction.control>>32),instruction.immediate_bits,0}});
    }
    segmented.hardware.icu_vxm_imem_depth=queue.commands.size()/2;
    segmented.queues.push_back(queue);
    const auto parts=split_resident_program_at_drains(segmented);
    require(parts.size()==2,"expected two resident segments");
    std::vector<std::size_t> issued;
    std::size_t offset=0;
    for(const auto& part:parts) {
        require(analyze_physical_imem(part).fits(),"segment exceeds iMEM");
        // Legacy split packets are planner inputs, not executable NVX1 images.
        const auto logical = inspect_logical_issues(part);
        require(logical.queues.size() == 1 && logical.queues.front().issues.size() == 1,
            "split lost or duplicated a launch");
        const auto& issue = logical.queues.front().issues.front();
        require(issue.instruction.words == queue.commands.back().words,
            "split changed VXM instruction bits");
        issued.push_back(offset + issue.cycle);
        offset+=part.max_cycle;
    }
    require(issued==std::vector<std::size_t>{3,25},"drain changed issue timing");
    segmented.weight_page_uses.emplace_back();
    bool rejected=false;
    try { static_cast<void>(split_resident_program_at_drains(segmented)); }
    catch(const std::invalid_argument&) { rejected=true; }
    require(rejected,"resident split must not bypass paged execution");

    // Common-clock compute reload must leave an unsplit MEM queue running.
    BinaryProgram common;
    common.common_barrier_protocol=true;common.max_cycle=2200;
    common.timelines={{"imem.drain.compute",0,1100}};
    QueueProgram waits{QueueKind::Vxm,0,{}};
    const auto appendRun=[](QueueProgram& q,std::size_t delay,bool tail) {
        VxmLaneAluInstruction lane{};
        lane.operation=VxmAluOpcode::Bypass;
        lane.lhs=tail?VxmLaneOperand::Previous():VxmLaneOperand::Imm(1.f);
        lane.rhs=VxmLaneOperand::Imm(1.f);
        lane.output_type=VxmCastTarget::BFloat16;
        if(tail)lane.output_stream=0;
        const auto instruction=isa::encode_vxm_instruction(q.index,VxmChainDepth::Two,lane);
        if(delay)q.commands.push_back({isa::encode_icu_nop(delay)});
        q.commands.push_back(QueueCommand{0,InstructionKind::Vxm,3,{std::uint32_t(instruction.control),std::uint32_t(instruction.control>>32),instruction.immediate_bits,0}});
    };
    appendRun(waits,3,false);
    for(std::size_t i=0;i<2100;++i)
        waits.commands.push_back(encode_icu_control_raw_word(IcuControlInstruction::Nop(1)));
    appendRun(waits,0,false);
    common.queues.push_back(waits);
    QueueProgram tail{QueueKind::Vxm,1,{}};
    appendRun(tail,3,true);appendRun(tail,2100,true);
    common.queues.push_back(tail);
    QueueCommand read{};
    read.command=static_cast<isa::EncodedIcuCommand>(isa::IcuCommandOpcode::Instruction);
    read.instruction_kind=InstructionKind::Mem;read.word_count=2;
    const auto bits=isa::encode_mem_instruction(MemInstruction::Read(0,StreamId::East(0)));
    read.words[0]=static_cast<std::uint32_t>(bits);read.words[1]=static_cast<std::uint32_t>(bits>>32);
    common.queues.push_back({QueueKind::Mem,0,{
        encode_icu_control_raw_word(IcuControlInstruction::Nop(100)),read,
        encode_icu_control_raw_word(IcuControlInstruction::Nop(1999)),read}});
    auto identified = common;
    identified.target_name = "compute_reload_identity_fixture";
    identified.target_abi ^= 1;
    const auto planned = plan_compute_imem_segments(identified);
    require(planned.size() == 1, "coalesced NOP waits should fit a single validated image");
    for (const auto& part : planned) {
        require(part.target_name == identified.target_name && part.target_abi == identified.target_abi,
            "compute segment export must preserve target identity");
        for (const auto& q : part.queues)
            require(q.kind == QueueKind::Vxm, "compute reload must not select MEM");
    }
    auto missingDrain = common;
    missingDrain.timelines.clear();
    rejected = false;
    try { static_cast<void>(plan_compute_imem_segments(missingDrain)); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "compute reload must reject overflow without a compiler drain");
    auto badMem = common;
    badMem.hardware.icu_mem_imem_depth = 1;
    rejected = false;
    try { static_cast<void>(plan_compute_imem_segments(badMem)); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "compute reload must not hide MEM iMEM overflow");
    auto system=std::make_unique<TspSliceSystem>();
    CModelRuntime runtime(*system);
    rejected = false;
    try { runtime.load(common); }
    catch (const std::invalid_argument& e) {
        rejected = std::string(e.what()).find("requires lowering to NVX1") != std::string::npos;
    }
    require(rejected,"a legacy VXM program must not execute as an NVX1 image");

    // Issue the same two-stage chain on the physical resident controller.
    // Preserve both launch times from the planner and the independent MEM IQ.
    const auto logical = inspect_logical_issues(planned.front());
    require(logical.queues.size() == 1 && logical.queues.front().issues.size() == 2,
            "coalescing changed the number of launches");
    const auto& launches = logical.queues.front().issues;
    require(launches[0].cycle == 3 && launches[1].cycle == 2104,
            "coalescing changed the absolute VXM issue cycle");
    VxmCommand command;
    command.resident.config.active[0] = command.resident.config.active[1] = true;
    command.resident.config.words[0] = (1u << 3) | (1u << 5);
    command.resident.config.words[1] = 0;  // Forward the head through the tail.
    command.immediate[0] = 0x3c00;
    VxmProgram native;
    for (const auto& issue : launches)
        native.runs.push_back({static_cast<std::uint32_t>(issue.cycle),command,false});
    BinaryProgram executable;
    executable.max_cycle = common.max_cycle;
    executable.queues.push_back(common.queues.back());
    executable.native_compute_images.push_back({NativeComputeImage::Kind::Vxm,0,
        encode_vxm_program_image(native)});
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
