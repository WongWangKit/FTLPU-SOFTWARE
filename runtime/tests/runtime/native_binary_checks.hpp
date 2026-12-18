#pragma once
#include "ftlpu/software/runtime/binary.hpp"
#include <iostream>

namespace ftlpu::test {
namespace rt = software::runtime;

enum class Check { Vector, Projection, BFloat16, Quantized };

inline int verify_kernel(int argc, char** argv, Check check) try
{
    if (argc != 2) throw std::invalid_argument("expected program.ftlpu");
    const auto program = rt::read_binary_program(std::filesystem::path(argv[1]));
    bool compute = false, load = false, backend = false, parameter = false, vector = false;
    for (const auto& image : program.native_compute_images) {
        if (image.kind == rt::NativeComputeImage::Kind::Mxm) {
            const auto decoded = decode_mxm_program_image(image.words);
            if (encode_mxm_program_image(decoded) != image.words)
                throw std::runtime_error("NMX2 image failed round trip");
            for (const auto& run : decoded.program.runs) {
                compute |= run.stream == MxmStream::Compute;
                load |= run.stream == MxmStream::Load;
                backend |= run.stream == MxmStream::Backend;
                parameter |= run.stream == MxmStream::Parameter;
            }
        } else {
            auto [vxm, rows] = decode_vxm_program_image(image.words);
            if (encode_vxm_program_image(vxm, rows) != image.words)
                throw std::runtime_error("NVX1 image failed round trip");
            for (const auto& run : vxm.runs) {
                validate_vxm_command(run.command);
                vector = true;
            }
        }
    }
    if (!compute || !load || !backend) throw std::runtime_error("incomplete NMX2 projection");
    if (check == Check::Vector && !vector) throw std::runtime_error("missing NVX1 SwiGLU");
    if (check == Check::Quantized && !parameter) throw std::runtime_error("missing INT8 parameter load");
    if (check == Check::BFloat16 && parameter) throw std::runtime_error("direct BF16 used quantization");
    const auto images = rt::prepare_program_images(program, 0);
    auto icu = std::make_unique<InstructionControlUnit>();
    for (const auto& image : images) {
        const auto& desc = image.descriptor;
        icu->validate_program_image(desc);
        for (std::size_t w = 0; w < desc.word_count(); ++w)
            icu->write_program_word(desc, w, image.bytes.data() + w * desc.word_bytes());
        icu->seal_program_image(desc);
        if (icu->read_program_image(desc) != image.bytes)
            throw std::runtime_error("ICU changed program bytes");
    }
    std::cout << "verified " << images.size() << " physical images\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
} // namespace ftlpu::test
