#include "native_program_fixture.hpp"
#include "ftlpu/software/runtime/imem_capacity.hpp"
#include <filesystem>
#include <iostream>
#include <stdexcept>
using namespace ftlpu;
using namespace ftlpu::software::runtime;
static void require(bool v,const char* s){if(!v)throw std::runtime_error(s);}
int main(int argc,char** argv)try{
    require(argc == 2, "expected program file");
    BinaryProgram source;
    source.max_cycle = 300;
    source.native_compute_images = {test::vector_image({32, 128, 256})};
    std::filesystem::path path(argv[1]);
    std::filesystem::create_directories(path.parent_path());
    write_binary_program(source, path);
    const auto program = read_binary_program(path);
    const auto& image = program.native_compute_images.at(0);
    const auto [native, rows] = decode_vxm_program_image(image.words);
    require(rows == 1 && native.runs.size() == 3, "NVX1 command count");
    require(native.runs[0].start == 32 && native.runs[1].start == 128
            && native.runs[2].start == 256, "NVX1 start cycles");
    const auto images = prepare_program_images(program, 0);
    require(images.size() == 1 && images[0].descriptor.storage == ProgramStorage::NativeVxm
        && images[0].bytes.size() == 4 * image.words.size(), "invalid NVX1 storage");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
