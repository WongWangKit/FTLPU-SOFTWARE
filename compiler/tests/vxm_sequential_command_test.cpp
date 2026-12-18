#include "ftlpu/vxm/program.hpp"
#include <iostream>

using namespace ftlpu;

template<class F> void rejects(F validate)
{
    try { validate(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid NVX1 command accepted");
}

int main() try
{
    VxmCommand command;
    auto& config = command.resident.config;
    config.global.lhs = config.global.rhs = rtl::Format::Bf16;
    config.global.compute = rtl::Format::Fp32;
    config.active[0] = config.active[1] = true;
    config.words[0] = unsigned(rtl::VxmOperation::Multiply);
    config.words[1] = unsigned(rtl::VxmOperation::Add) | (3u << 3);
    command.resident.accumulate = true;
    command.resident.count = 32;
    command.resident.interval = 16;
    VxmProgram program{{{32,command,false},{1024,command,false}}};
    const auto words = encode_vxm_program_image(program);
    const auto [decoded, rows] = decode_vxm_program_image(words);
    if (rows != 1 || decoded.runs.size() != 2 || encode_vxm_program_image(decoded, rows) != words ||
        decoded.runs[1].start != 1024 || decoded.runs[0].command.resident.count != 32)
        throw std::runtime_error("NVX1 launch or repeat changed");
    auto bad = words;
    bad.pop_back();
    rejects([&] { (void)decode_vxm_program_image(bad); });
    auto invalid = command;
    invalid.resident.count = 0;
    rejects([&] { validate_vxm_command(invalid); });
    invalid = command;
    invalid.resident.config.active[1] = false;
    rejects([&] { validate_vxm_command(invalid); });
    invalid = command;
    invalid.resident.output_each = true;
    rejects([&] { validate_vxm_command(invalid); });
    std::cout << "NVX1 sequential command validation passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
