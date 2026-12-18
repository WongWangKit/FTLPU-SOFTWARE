#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/software/runtime/macro_bitstream.hpp"
#include <iostream>
#include <sstream>

using namespace ftlpu;
namespace rt = ftlpu::software::runtime;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class F>
void rejects(F action, const char* message) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error(message);
}

std::string serialize(const rt::BinaryProgram& program) {
    std::ostringstream stream(std::ios::binary);
    rt::write_binary_program(program, stream);
    return stream.str();
}

void check_pages(rt::BinaryProgram leaf) {
    leaf.max_cycle = 160;
    rt::BinaryProgram container;
    container.target_abi = leaf.target_abi;
    container.max_cycle = 2 * leaf.max_cycle;
    rt::BinaryBinding weight;
    weight.paged_weight = true;
    weight.page_count = weight.page_bank_count = 2;
    weight.shape = {64, 32};
    weight.byte_size = 64 * 32;
    weight.instruction_count = weight.page_rows = 32;
    weight.slices = {0};
    weight.hemisphere_mask = 1;
    container.bindings.push_back(weight);
    for (std::uint16_t page : {0, 1}) {
        leaf.weight_page_uses = {{0, page, page, 0, leaf.max_cycle}};
        container.native_blocks.push_back(leaf);
    }
    const auto bytes = serialize(container);
    std::istringstream stream(bytes, std::ios::binary);
    const auto decoded = rt::read_binary_program(stream);
    require(decoded.native_blocks.size() == 2, "lost native launch block");
    for (unsigned page = 0; page < 2; ++page) {
        const auto& block = decoded.native_blocks[page];
        require(block.weight_page_uses.size() == 1 && block.weight_page_uses[0].page_index == page
                && block.weight_page_uses[0].bank == page && block.max_cycle == leaf.max_cycle
                && block.native_compute_images.size() == 2
                && block.native_compute_images.front().words == leaf.native_compute_images.front().words,
                "page order, bank or native image changed");
    }
    auto invalid = [&](auto mutate, const char* message) {
        auto bad = container;
        mutate(bad.native_blocks.back());
        rejects([&] { serialize(bad); }, message);
    };
    invalid([](auto& b) { b.weight_page_uses[0].page_index = 2; }, "accepted past-end page");
    invalid([](auto& b) { b.weight_page_uses[0].bank = 0; }, "accepted wrong page bank");
    invalid([](auto& b) { --b.weight_page_uses[0].release_cycle; }, "accepted early page release");
    invalid([](auto& b) { b.weight_page_uses.push_back(b.weight_page_uses[0]); }, "duplicate binding");
    invalid([](auto& b) { b.native_blocks.emplace_back(); }, "accepted nested native blocks");
    --container.max_cycle;
    rejects([&] { serialize(container); }, "accepted inconsistent native cycle total");
    const auto truncated = std::span(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size() - 1);
    rejects([&] { (void)rt::read_binary_program(truncated); }, "accepted truncated native block");
}

int main() try {
    rt::BinaryProgram source;
    source.target_abi = rt::executable_target_abi(source.hardware);
    MxmProgram mxm;
    mxm.unit = hw::kMxmCount - 1;
    mxm.runs = {{MxmStream::Parameter, 80, 1, 1, rtl::ParamLoadInstruction{}.encode()}};
    source.native_compute_images.push_back({rt::NativeComputeImage::Kind::Mxm, mxm.unit, encode_mxm_program_image({mxm,1,false})});
    VxmCommand command;
    command.resident.config.active[0] = command.resident.config.active[1] = true;
    command.resident.config.words[0] = (1u << 3) | (1u << 5);
    command.resident.config.words[1] = 1u | (3u << 3);
    command.immediate[0] = 0x3c00;
    source.native_compute_images.push_back({rt::NativeComputeImage::Kind::Vxm, 0, encode_vxm_program_image(VxmProgram{{{128, command, false}}}, 1)});
    check_pages(source);
    for (std::size_t index : {0u, 1u}) {
        auto bad = source;
        bad.native_compute_images[index].words.pop_back();
        rejects([&] { serialize(bad); }, "accepted short native image");
        bad = source;
        bad.native_compute_images[index].unit ^= 1;
        rejects([&] { serialize(bad); }, "accepted wrong native destination");
        bad = source;
        bad.native_compute_images.push_back(source.native_compute_images[index]);
        rejects([&] { serialize(bad); }, "accepted duplicate native destination");
    }
    rt::QueueProgram mem{rt::QueueKind::Mem, 0, {}};
    for (const bool delay3 : {false, true}) {
        const auto native = isa::encode_mem_instruction(MemInstruction::Read(0, 2).with_delay3(delay3));
        rt::QueueCommand op{0, rt::InstructionKind::Mem, 1, {std::uint32_t(native)}};
        mem.commands.push_back(rt::encode_macro_schedule_command(std::move(op),
            {delay3 ? 96u : 64u, 1, 1, 0, 1, 1, 0, IcuInductionTarget::MemAddress}));
    }
    source.queues.push_back(mem);
    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    rt::write_binary_program(source, stream);
    const auto bytes = stream.str();
    const auto decoded = rt::read_binary_program(stream);
    const auto from_span = rt::read_binary_program(std::span(
        reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
    for (const auto* program : {&decoded, &from_span}) {
        require(program->native_compute_images.size() == 2 && program->native_compute_images[0].words == source.native_compute_images[0].words && program->native_compute_images[1].words == source.native_compute_images[1].words, "lost native image");
        auto images = rt::prepare_program_images(*program, 0);
        auto icu = std::make_unique<InstructionControlUnit>();
        require(images.size() == 3, "expected MEM/MXM/VXM images");
        require(images[0].descriptor.mode == ftlpu::IcuQueueMode::Macro
                    && images[0].descriptor.storage == ProgramStorage::Imem
                    && images[1].descriptor.kind == IcuMacroQueueKind::Mxm
                    && images[1].descriptor.storage == ProgramStorage::NativeMxm
                    && images[2].descriptor.kind == IcuMacroQueueKind::Vxm
                    && images[2].descriptor.storage == ProgramStorage::NativeVxm,
                "incorrect native image destinations or MEM encoding");
        for (const auto& image : images) {
            auto& desc = image.descriptor;
            icu->validate_program_image(desc);
            for (std::size_t w = 0; w < desc.word_count(); ++w)
                icu->write_program_word(desc, w, image.bytes.data() + w * desc.word_bytes());
            icu->seal_program_image(desc);
        }
        require(!icu->native_mxm_iq(mxm.unit).done() && !icu->native_vxm_iq().done(), "native programs did not launch");
        auto& queue = icu->mem_iq(0);
        unsigned count = 0;
        for (unsigned cycle = 0; cycle < 128; ++cycle) {
            if (const auto issued = queue.tick()) {
                require(cycle == (count ? 96u : 64u) && issued->delay3 == bool(count), "incorrect MEM delay3 or cycle");
                ++count;
            }
        }
        require(count == 2, "MEM issues missing");
    }
    std::cout << "PASS binary -> MEM raw + native MXM/VXM physical images, current CModel loader and MEM delay3\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
