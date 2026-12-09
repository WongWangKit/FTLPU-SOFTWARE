// Both ends use ordinary row-major matrices. MEM Gather supplies eight rows
// to each local transpose; vector Permute drains its bank directly to Scatter.
#include "ftlpu/software/runtime/icu_program.hpp"
#include "ftlpu/system/tsp_slice_system.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>

namespace {
using namespace ftlpu;
namespace rt = software::runtime;
constexpr size_t groups = 4, lanes = 8, width = groups * lanes;
constexpr size_t readMapSlice = 28, writeMapSlice = 29, sourceSlice = 32, destSlice = 34;
constexpr auto side = Hemisphere::East;
constexpr size_t bank = 0;
const auto writeMap = StreamId::East(6), outbound = StreamId::West(4);
using Tile = std::array<uint16_t, width * width>;

std::vector<rt::QueueProgram> exchange_program()
{
    using Key = std::pair<rt::QueueKind, size_t>;
    std::map<Key, rt::QueueProgram> queues;
    auto add = [&](Key key, const rt::QueueCommand& native, IcuMacroSchedule schedule) {
        auto& queue = queues[key];
        queue.kind = key.first;
        queue.index = key.second;
        queue.requires_raw_macro = true;
        queue.commands.push_back(rt::encode_macro_schedule_command(native, schedule));
    };
    constexpr size_t interval = groups;
    auto mem = [&](size_t slice, size_t time, MemInstruction op, int stride, size_t step) {
        const auto bits = isa::encode_mem_instruction(op);
        rt::QueueCommand native{0, rt::InstructionKind::Mem, 2,
                                {uint32_t(bits), uint32_t(bits >> 32), 0, 0}};
        add({rt::QueueKind::Mem, InstructionControlUnit::mem_queue(side, slice, bank)}, native,
            {time, lanes, step, stride, 1, 1, 0, IcuInductionTarget::MemAddress});
    };
    const auto distance = [](size_t slice) {
        return hw::kMemGroups + hw::kC2cToSxmStreamRegisterColumns - slice / hw::kMemSlicesPerGroup;
    };
    SxmInstruction::StreamList bankNames;
    for (size_t i = 0; i < 2 * lanes; ++i) bankNames.push_back({32 + i});
    for (size_t phase = 0; phase < groups; ++phase) {
        const size_t gather = 64 + phase * 112;
        const size_t capture = gather + distance(sourceSlice);
        for (size_t i = 0; i < lanes; ++i) {
            auto trans = SxmInstruction::Transpose({{16}, {17}}, bankNames);
            trans.input_row = i;
            add({rt::QueueKind::SxmTranspose, 0}, rt::encode_sxm_command(trans),
                {capture + i, 1, 1, 0, 1, 1, 0, IcuInductionTarget::None});
        }
        for (size_t plane = 0; plane < 2; ++plane) {
            const auto permute = capture + lanes + groups + plane * lanes * interval;
            const auto scatter = permute + SxmVectorPermute::output_offset + distance(destSlice + plane);
            const auto readMap = StreamId::East(2 + plane);
            mem(readMapSlice + 2 * plane, gather - 1, MemInstruction::Read(phase * lanes, readMap), 1, 1);
            mem(writeMapSlice, scatter - 1, MemInstruction::Read(phase * lanes, writeMap), 1, interval);
            mem(sourceSlice + plane, gather, MemInstruction::Gather(StreamId::East(16 + plane), readMap), 0, 1);
            mem(destSlice + plane, scatter, MemInstruction::Scatter(outbound, writeMap), 0, interval);
            SxmInstruction::PermuteMap mapping{};
            std::iota(mapping.begin(), mapping.end(), std::size_t{0});
            for (size_t dest = 0; dest < width; ++dest) {
                const auto from = (dest / lanes + groups - phase) % groups;
                mapping[dest] = from * lanes + dest % lanes;
            }
            for (size_t j = 0; j < lanes; ++j) {
                auto op = SxmInstruction::PermuteFromBank(j, plane, {outbound.packed()}, mapping);
                add({rt::QueueKind::SxmPermute, 0}, rt::encode_sxm_command(op),
                    {permute + j * interval, 1, 1, 0, 1, 1, 0, IcuInductionTarget::None});
            }
        }
    }
    std::vector<rt::QueueProgram> program;
    for (auto& entry : queues) program.push_back(std::move(entry.second));
    return program;
}

void check_exchange(const Tile& tile, const std::vector<rt::QueueProgram>& program)
{
    auto system = std::make_unique<TspSliceSystem>(SystemHardwareConfiguration{}, SxmTransposeArchitecture::LocalBlocks);
    auto seed = [&](size_t slice, size_t sl, size_t row, size_t lane, uint8_t byte) {
        system->initialize_mem_sram_lane_byte(side, slice, bank, sl, row, lane, byte);
    };
    for (size_t row = 0; row < width; ++row) {
        for (size_t col = 0; col < width; ++col) {
            for (size_t plane = 0; plane < 2; ++plane) {
                seed(sourceSlice + plane, col / lanes, row, col % lanes,
                     uint8_t(tile[row * width + col] >> (8 * plane)));
                // An unwritten destination must fail even for original zero values.
                seed(destSlice + plane, row / lanes, col, row % lanes,
                     uint8_t(~(tile[row * width + col] >> (8 * plane))));
            }
        }
    }
    for (size_t slot = 0; slot < width; ++slot) {
        const auto phase = slot / lanes, offset = slot % lanes;
        for (size_t sl = 0; sl < groups; ++sl) {
            for (size_t plane = 0; plane < 2; ++plane)
                seed(readMapSlice + plane * 2, sl, slot, 0, uint8_t(((sl + phase) % groups) * lanes + offset));
            seed(writeMapSlice, sl, slot, 0, uint8_t(((sl + groups - phase) % groups) * lanes + offset));
        }
    }
    rt::load_queue_programs_into_icu(program, system->icu());
    for (size_t cycle = 0; cycle < 600; ++cycle) {
        system->tick({});
        if (system->icu().program_queues_done() && system->program_resources_drained()) break;
    }
    if (!system->icu().program_queues_done() || !system->program_resources_drained())
        throw std::runtime_error("diagonal exchange did not drain");
    for (size_t row = 0; row < width; ++row) {
        for (size_t col = 0; col < width; ++col) {
            for (size_t plane = 0; plane < 2; ++plane) {
                auto actual = system->read_mem_sram_lane_byte(side, destSlice + plane, bank, col / lanes, row, col % lanes);
                if (actual != uint8_t(tile[col * width + row] >> (8 * plane)))
                    throw std::runtime_error("wrong transposed output at row " + std::to_string(row)
                                             + ", column " + std::to_string(col) + ", plane " + std::to_string(plane));
            }
        }
    }
}
}

int main(int argc, char** argv) try {
    if (hw::kTileRows != groups || hw::kLanesPerTile != lanes ||
        hw::kMemSlicesPerGroup != 4 || hw::kMemSliceColumns <= destSlice + 1 ||
        hw::kStreamsPerDirection <= 16) return 77;
    if (argc > 2) throw std::runtime_error("usage: sxm_diagonal_exchange_test [qkv_projected.bf16.bin]");
    const auto program = exchange_program();
    Tile tile{};
    std::iota(tile.begin(), tile.end(), uint16_t{1});
    check_exchange(tile, program);
    std::cout << "PASS unique tags: 1024/1024, both byte planes, local architecture, raw macro MEM and vector Permute\n";
    if (argc == 2) {
        constexpr size_t channels = 6144;
        std::ifstream input(argv[1], std::ios::binary | std::ios::ate);
        std::vector<uint16_t> projected(width * channels);
        const auto bytes = projected.size() * sizeof(projected[0]);
        if (!input || input.tellg() != std::streamoff(bytes)) throw std::runtime_error("expected BF16 [32,6144]");
        input.seekg(0);
        if (!input.read(reinterpret_cast<char*>(projected.data()), bytes)) throw std::runtime_error("short input");
        for (size_t first = 0; first < channels; first += width) {
            for (size_t row = 0; row < width; ++row)
                std::copy_n(&projected[row * channels + first], width, &tile[row * width]);
            check_exchange(tile, program);
        }
        std::cout << "PASS projected QKV exchange: 192 tiles, 196608/196608 BF16 bit-for-bit\n";
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
