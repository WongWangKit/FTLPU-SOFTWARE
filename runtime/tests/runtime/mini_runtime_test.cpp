#include "ftlpu/software/runtime/cmodel_runtime.hpp"
#include "ftlpu/system/c2c_dma_system.hpp"

#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

int main() try
{
    using namespace ftlpu;
    using namespace ftlpu::software::runtime;
    static_assert(hw::kHemispheres == 1 && hw::kTileRows == 1 && hw::kLanesPerTile == 8);
    auto system = std::make_unique<C2cDmaSystem>();
    auto& chip = system->chip();
    if (!chip.has_c2c(Hemisphere::East) || chip.has_c2c(Hemisphere::West)
        || !chip.stream_layout().system_transfers.empty())
        throw std::logic_error("unexpected endpoint or bridge on LPU-MINI");

    BinaryProgram program;
    BinaryBinding input;
    input.access = BindingAccess::Input;
    input.element_type = BindingElementType::I8;
    input.layout = BindingLayout::Vector;
    input.shape = {1, 8};
    input.byte_size = 8;
    constexpr std::uint16_t last_slice = hw::kMemSliceColumns - 1;
    input.slices = {last_slice - hw::kMemSlicesPerGroup};
    input.hemisphere_mask = 1;
    input.bank = hw::kMemBanksPerSlice - 1;
    input.base_row = hw::kSramDepthRows - 1;
    input.address_stride = 1;
    auto output = input;
    output.access = BindingAccess::Output;
    output.slices = {last_slice};
    program.bindings = {input, output};

    // Adjacent MEM groups share an SR boundary. The writer consumes the
    // eastbound vector one cycle after the reader issues.
    auto schedule_mem = [&](const BinaryBinding& binding, MemInstruction instruction, std::size_t cycle) {
        const auto bits = isa::encode_mem_instruction(instruction);
        QueueCommand command{0, InstructionKind::Mem, 2,
            {static_cast<std::uint32_t>(bits), static_cast<std::uint32_t>(bits >> 32)}};
        const auto queue = InstructionControlUnit::mem_queue(Hemisphere::East, binding.slices.front(), binding.bank);
        program.queues.push_back({QueueKind::Mem, queue,
            {{isa::encode_icu_nop(cycle)}, command}});
    };
    schedule_mem(input, MemInstruction::Read(input.base_row, StreamId::East(0)), 4);
    schedule_mem(output, MemInstruction::Write(output.base_row, StreamId::East(0)), 5);
    program.max_cycle = 12;

    std::stringstream binary;
    write_binary_program(program, binary);
    program = read_binary_program(binary);
    if (program.hardware.vxm_cross_hemisphere_streams_enabled || program.hardware.bytes_per_word != 8
        || program.hardware.slices_per_hemisphere != hw::kMemSliceColumns
        || program.hardware.banks_per_slice != hw::kMemBanksPerSlice
        || program.hardware.words_per_bank != hw::kSramDepthRows)
        throw std::logic_error("incorrect executable geometry on LPU-MINI");

    CModelRuntime runtime(*system);
    runtime.load(program);
    const std::vector<std::uint8_t> lanes{1, 2, 3, 4, 5, 6, 7, 8};
    runtime.upload_input(input.index, lanes);
    runtime.run_cycles(program.max_cycle + 1);
    if (runtime.download_output(output.index) != lanes)
        throw std::logic_error("eight-lane MEM copy failed");

    for (std::size_t group = 0; group < VxmLane::kStreamGroupCount; ++group)
        if (chip.vxm_unit().input_group_source(group) != Hemisphere::East)
            throw std::logic_error("VXM input selected an absent hemisphere");
    for (std::size_t block = 0; block < VxmLane::kBlockCount; ++block)
        if (chip.vxm_unit().output_block_destination(block) != Hemisphere::East)
            throw std::logic_error("VXM output selected an absent hemisphere");

    try { (void)chip.mem_array(Hemisphere::West); }
    catch (const std::out_of_range&) { return 0; }
    throw std::logic_error("absent west MEM accepted");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
