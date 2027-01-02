#include "ftlpu/vxm/program.hpp"
#include <iostream>

using namespace ftlpu;

template<class F> void rejects(F validate)
{
    try { validate(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid NVX3 command accepted");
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
        throw std::runtime_error("NVX3 launch or repeat changed");
    if (!(words[2] & kVxmDictionary) || words.size() != 7 + kLocalWords)
        throw std::runtime_error("expected one shared template and an outer run");
    const auto plain = encode_plain_vxm_image(program);
    if (plain.size() != 5 + 2 * kLocalWords || encode_plain_vxm_image(decode_vxm_program_image(plain).first) != plain)
        throw std::runtime_error("plain NVX3 changed");
    VxmProgramQueue queue;
    queue.install_image(words);
    queue.launch();
    for (unsigned i=0; i<=1024; ++i) {
        const auto op = queue.tick(true);
        if (bool(op) != (i==32 || i==1024) ||
            (op && (!op->resident.accumulate || op->resident.count != 32)))
            throw std::runtime_error("VXM outer reduction boundary changed");
    }
    if (!queue.done()) throw std::runtime_error("outer call did not retire");
    for (auto period : {0u, 496u, UINT32_MAX}) {
        auto invalid = words;
        invalid.back() = period;
        rejects([&] { queue.install_image(invalid); });
    }
    auto wrongId = words;
    wrongId[wrongId.size()-2] |= 1u;
    rejects([&] { queue.install_image(wrongId); });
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
    std::cout << "NVX3 sequential command validation passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
