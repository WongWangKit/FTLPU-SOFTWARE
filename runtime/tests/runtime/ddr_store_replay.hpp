#pragma once

#include "ftlpu/software/runtime/model_session.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <sstream>

// Replay a producer's output transport in isolation. The compiler-selected
// output pieces are populated through DMA.Load, then committed through the
// normal output path. Both the values and every DDR address must match the
// original two-stage run. Local iMEM is read from the actual drained ICUs.
inline int replay_ddr_store(int argc, char** argv) {
    using namespace ftlpu;
    using namespace ftlpu::software::runtime;
    if (argc != 7)
        throw std::invalid_argument("--replay-ddr-store needs program output-index logical-output.bin actual.ddr_handoff.tsv evidence-prefix");
    const auto producer = read_binary_program(argv[2]);
    const auto index = std::stoul(argv[3]);
    const auto found = std::find_if(producer.bindings.begin(), producer.bindings.end(),
        [&](const auto& b) { return b.access == BindingAccess::Output && b.index == index; });
    if (found == producer.bindings.end()) throw std::invalid_argument("unknown producer output index");
    const auto& output = *found;
    std::ifstream valuesFile(argv[4],std::ios::binary);
    if (!valuesFile) throw std::runtime_error("cannot open producer diagnostic value");
    std::vector<std::uint8_t> data((std::istreambuf_iterator<char>(valuesFile)),{});
    if (data.size() != output.byte_size) throw std::invalid_argument("producer output size mismatch");
    std::ifstream receipt(argv[5]);
    std::string line;
    if (!std::getline(receipt,line)) throw std::runtime_error("missing producer DDR receipt");
    std::map<StoredDdrBinding::Word,std::uint64_t> expected;
    auto first = std::numeric_limits<std::uint64_t>::max();
    while (std::getline(receipt,line)) {
        std::istringstream row(line);
        std::string direction;
        std::uint32_t binding{},base{},count{};
        std::uint16_t bank{},side{},slice{};
        std::uint64_t address{};
        if (!(row >> direction >> binding >> bank >> side >> slice >> base >> count >> address))
            throw std::invalid_argument("invalid DMA receipt row");
        if (direction != "store" || binding != index) continue;
        first = std::min(address,first);
        for (std::uint32_t i=0;i<count;++i)
            if (!expected.emplace(StoredDdrBinding::Word{bank,side,slice,base+i},
                                  address+std::uint64_t(i)*hw::kPhysicalVectorBytes).second)
                throw std::invalid_argument("duplicate SRAM word in producer receipt");
    }
    const auto ingress = expected.size() * hw::kPhysicalVectorBytes;
    if (!ingress || first < ingress) throw std::invalid_argument("cannot reserve recorded DDR destination");
    BinaryProgram io;
    io.hardware = producer.hardware;
    io.target_abi = producer.target_abi;
    ModelPackage package;
    package.model_name = "ddr_store_replay";
    package.architecture = "native_icu";
    ModelInvocation invocation;
    invocation.name = "store";
    auto inputs = output.pieces;
    if (inputs.empty()) inputs.push_back(output);
    for (std::size_t i=0;i<inputs.size();++i) {
        auto& b = inputs[i];
        b.index = static_cast<std::uint32_t>(i);
        b.access = BindingAccess::Input;
        b.role = "activation";
        b.name = "part" + std::to_string(i);
        package.values.push_back({b.name,b.element_type,b.shape,true,false});
        invocation.inputs.push_back({b.index,b.name});
        io.bindings.push_back(b);
    }
    package.values.push_back({"stored",output.element_type,output.shape,false,true});
    invocation.outputs.push_back({output.index,"stored"});
    io.bindings.push_back(output);
    package.executables.push_back({"store",std::move(io)});
    package.invocations.push_back(std::move(invocation));
    auto system = std::make_unique<C2cDmaSystem>();
    ModelSession session(*system);
    const std::string prefix = argv[6];
    std::ofstream words(prefix + ".imem.tsv");
    if (!words) throw std::runtime_error("cannot open committed-iMEM evidence");
    session.enable_execution_trace();
    session.load(std::move(package),first-ingress);
    session.retain_output_in_ddr("stored");
    session.trace_ddr_store_imem(words);
    std::size_t offset=0;
    for (const auto& b : inputs) {
        session.set_input(b.name,std::span<const std::uint8_t>(data).subspan(offset,b.byte_size));
        offset += b.byte_size;
    }
    session.run_invocation_to_completion(0);
    session.write_execution_trace_csv(prefix+".runtime.pipeline.csv");
    if (session.value("stored") != data || session.stored_output("stored")->words != expected)
        throw std::runtime_error("replayed values or physical DDR addresses differ from producer");
    std::cout << "standalone_ddr_store_replay=passed binding=" << index << " verified_bytes=" << data.size()
              << " physical_words=" << expected.size() << " store_cycles=" << session.stats().c2c_egress_cycles << '\n';
    return 0;
}
