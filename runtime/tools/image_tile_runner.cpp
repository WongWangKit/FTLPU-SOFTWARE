#include "ftlpu/software/runtime/cmodel_runtime.hpp"

#include <iostream>
#include <memory>

using namespace ftlpu::software::runtime;

// Each request is one invocation. Lengths and binding order come from the
// executable, so the dispatcher cannot accidentally override its SRAM layout.
int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("expected one compiled ICU image");
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    const auto program = read_binary_program(argv[1]);
    std::vector<BinaryBinding> inputs, outputs;
    for (const auto& binding : program.bindings) {
        if (binding.access == BindingAccess::Input) inputs.push_back(binding);
        if (binding.access == BindingAccess::Output) outputs.push_back(binding);
    }
    const auto byIndex=[](const auto& a,const auto& b){return a.index<b.index;};
    std::sort(inputs.begin(),inputs.end(),byIndex);
    std::sort(outputs.begin(),outputs.end(),byIndex);
    if (inputs.empty() || outputs.empty()) throw std::runtime_error("missing tile bindings");
    while (std::cin.peek() != std::char_traits<char>::eof()) {
        auto chip = std::make_unique<ftlpu::TspSliceSystem>();
        CModelRuntime runtime(*chip);
        runtime.load(program);
        std::vector<uint8_t> data;
        for (const auto& b : inputs) {
            data.resize(b.byte_size);
            if (!std::cin.read(reinterpret_cast<char*>(data.data()), data.size()))
                throw std::runtime_error("incomplete tile input");
            runtime.upload_input(b.index, data);
        }
        runtime.run_cycles(program.max_cycle+128);
        for (const auto& b : outputs) {
            data=runtime.download_output(b.index);
            std::cout.write(reinterpret_cast<const char*>(data.data()),data.size());
        }
        std::cout.flush();
        if (!std::cout) throw std::runtime_error("failed to return tile output");
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "MINI tile execution failed: " << e.what() << '\n';
    return 1;
}
