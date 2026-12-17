// The caller may own ingress and egress, but identical physical bindings
// must not select a different instruction generator or row cadence.
#include "ftlpu/compiler/Native/native_projection.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace ftlpu;
namespace mm = compiler::matmul;
namespace native = compiler::native;
namespace rt = software::runtime;

namespace {
void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

std::string device_image(const rt::BinaryProgram &program) {
    std::ostringstream bytes(std::ios::binary);
    rt::write_binary_program(program, bytes);
    return bytes.str();
}

void verify_projection(const native::NativeProjection &spec, const std::filesystem::path &dir) {
    constexpr auto depth = hw::kSramDepthRows;
    const auto plan = mm::plan(mm::WeightLayout({spec.m, spec.k, spec.n, mm::tile}),
                               {depth, depth, hw::kMxmAccumulatorRows});
    check(plan.page_count() == 1 && plan.row_tiles() == 1, "expected one resident page");
    const auto unit = static_cast<unsigned>(mm::resident_units.unit(1));
    auto standalone = native::emit_projection({spec, plan, unit});
    const auto embedded = native::build_embedded_projection(spec);
    check(!standalone.bindings.empty() && embedded.bindings.empty(), "projection IO ownership");
    if (!dir.empty()) {
        const std::string prefix = spec.int8_weight ? "w8_" : "bf16_";
        const auto file = prefix + (spec.bf16_output ? "bf16_" : "f32_") +
                          (spec.ping_pong ? "2.ftlpu" : "1.ftlpu");
        std::ofstream out(dir / file, std::ios::binary);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        rt::write_binary_program(standalone, out);
        out.close();
    }
    standalone.bindings.clear();
    check(device_image(standalone) == device_image(embedded), "MEM or NMX2 depends on IO ownership");
    check(embedded.native_compute_images.size() == 1, "expected one resident MXM");
    const auto &image = embedded.native_compute_images.front();
    check(image.unit == unit && image.kind == rt::NativeComputeImage::Kind::Mxm, "wrong MXM port");
    auto decoded = decode_mxm_program_image(image.words);
    unsigned panels = 0, loads = 0;
    unsigned first_compute = 0, second_load = 0;
    for (const auto &run : decoded.program.runs) {
        if (run.stream == MxmStream::Load && ++loads == 2) second_load = run.start;
        if (run.stream != MxmStream::Compute) continue;
        if (!panels) first_compute = run.start;
        check(run.count == spec.m && run.interval == 1, "non-contiguous projection input");
        const auto op = rtl::ComputeInstruction::decode(run.word);
        check(op.weight_buffer == (spec.ping_pong && panels % 2 == 1), "weight buffer choice lost");
        ++panels;
    }
    check(panels == 4 && loads == 4, "wrong K/N panel count");
    check(spec.ping_pong ? second_load <= first_compute : second_load >= first_compute + spec.m,
          "wrong weight buffer lifetime");
}
} // namespace

int main(int argc, char **argv) try {
    check(argc <= 2, "expected optional program output directory");
    const std::filesystem::path dir = argc == 2 ? argv[1] : "";
    constexpr auto width = mm::tile;
    // Both the final N tile and the BF16 final K tile are partially live.
    // The physical launch still shifts a full tile on each panel.
    for (bool w8 : {false, true}) {
        for (bool narrow : {false, true}) {
            for (bool ping_pong : {false, true}) {
                native::NativeProjection spec{3, 2 * width - (w8 ? 0 : 1), width + 1};
                spec.activation = {8, 0, 0};
                spec.weight = {0, 0, 0};
                spec.result = {16, 0, 0};
                spec.scale = {24, 0, 0};
                spec.bf16_output = narrow;
                spec.int8_weight = w8;
                spec.ping_pong = ping_pong;
                spec.rhs_scale = w8 ? 0.25f : 1.f;
                verify_projection(spec, dir);
            }
        }
    }
    std::cout << "PASS 8 standalone / embedded MEM and NMX2 pairs, tile " << width << '\n';
    return 0;
} catch (const std::exception &ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
