// Link a single-token packed E2M1 gated expert around a compiled vector graph.
// The manifest describes external byte ranges and resident results. Every
// SRAM address, page assignment and compute image is resolved before execution.
#include "ftlpu/compiler/Target/packed_fp4_expert.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string_view>

namespace fs=std::filesystem;
namespace rt=ftlpu::software::runtime;
using Plan=ftlpu::compiler::target::PackedExpertPlan;

static void link(const Plan& plan,rt::BinaryProgram vector,const fs::path& output) {
    fs::create_directories(output/"linked");
    std::ofstream manifest(output/"expert.plan");
    manifest<<"packed_expert 1\n";
    rt::BinaryProgram layout;
    layout.hardware=vector.hardware;
    layout.target_name=vector.target_name;
    layout.target_abi=vector.target_abi;
    auto binding=[&](rt::BinaryBinding b) {
        b.index=static_cast<std::uint32_t>(layout.bindings.size());
        layout.bindings.push_back(std::move(b));
        return layout.bindings.back().index;
    };
    auto input=[&](const std::string& key,std::size_t offset,std::size_t tensorBytes,const rt::BinaryBinding& b) {
        manifest<<"input "<<key<<' '<<offset<<' '<<tensorBytes<<' '<<binding(b)<<'\n';
    };
    auto result=[&](const char* key,const rt::BinaryBinding& b) {
        manifest<<"output "<<key<<' '<<binding(b)<<'\n';
    };
    auto projection=[&](bool down) {
        const auto base=rt::read_binary_program(output/(down?"down.ftlpu":"gate_up.ftlpu"));
        for(const auto& page:plan.epochs(down)) {
            manifest<<"stage "<<page.name<<'\n';
            for(const auto& operand:page.inputs) {
                std::string key;
                switch(operand.source) {
                case Plan::Source::Activation:key="activation";break;
                case Plan::Source::Gate:key="gate";break;
                case Plan::Source::Up:key="up";break;
                case Plan::Source::Down:key="down";break;
                }
                if(operand.source!=Plan::Source::Activation)key+=operand.scale?".scale":".weight";
                input(key,operand.offset,operand.tensorBytes,operand.binding);
            }
            rt::write_binary_program(plan.place(base,down,page.page),output/"linked"/(page.name+".ftlpu"));
        }
    };
    projection(false);
    result("gate",plan.gate);result("up",plan.up);
    manifest<<"stage swiglu_route\n";
    for(const auto& b:vector.bindings)
        if(b.access==rt::BindingAccess::Input && b.index!=plan.gate.index && b.index!=plan.up.index)
            input("vector."+std::to_string(b.index),0,b.byte_size,b);
    // All three logical operands have a producer in this linked sequence.
    std::erase_if(vector.bindings,[](const auto& b){return b.access==rt::BindingAccess::Input;});
    rt::write_binary_program(vector,output/"linked/swiglu_route.ftlpu");
    result("weighted",plan.weighted);
    projection(true);
    result("down",plan.result);
    rt::write_binary_program(layout,output/"expert.bindings.ftlpu");
    if(!manifest)throw std::runtime_error("cannot save expert page manifest");
}

int main(int argc,char** argv) try {
    if(argc!=8)throw std::invalid_argument(
        "usage: ftlpu-link-packed-expert emit-command|link vector.ftlpu hidden intermediate gate_input up_input directory");
    const fs::path output=argv[7];
    auto vector=rt::read_binary_program(argv[2]);
    const auto plan=Plan::create(vector,std::stoul(argv[3]),std::stoul(argv[4]),std::stoul(argv[5]),std::stoul(argv[6]));
    const std::string_view action=argv[1];
    if(action=="emit-command") {
        fs::create_directories(output);
        for(bool down:{false,true}) {
            std::ofstream ir(output/(down?"down.command.mlir":"gate_up.command.mlir"));
            plan.emit(ir,down);
        }
    } else if(action=="link") {
        link(plan,std::move(vector),output);
    } else throw std::invalid_argument("unknown expert linker action");
    return 0;
} catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
