#include "ftlpu/software/runtime/model_session.hpp"
#include "table_input_fixture.hpp"
#include <iostream>
#include <memory>

using namespace ftlpu;
using namespace ftlpu::software::runtime;
int main(int argc,char** argv) try {
    if(argc!=6)throw std::runtime_error("usage: row_table_compiled_binding_test program.ftlpu binding-index table.txt reference.bf16.bin output-dir");
    const auto compiled=read_binary_program(argv[1]);const auto index=std::stoul(argv[2]);
    const auto found=std::find_if(compiled.bindings.begin(),compiled.bindings.end(),[&](const auto& b){return b.access==BindingAccess::Input && b.index==index;});
    if(found==compiled.bindings.end())throw std::runtime_error("missing compiled input binding");
    auto input=*found;input.index=0;input.paged_weight=false;
    auto output=input;output.access=BindingAccess::Output;output.role="result";
    auto fixture=TableInputFixture::load(argv[3]);const auto reference=TableInputFixture::read(argv[4]);
    std::filesystem::path root(argv[5]);std::filesystem::create_directories(root);
    std::ofstream metrics(root/"timing.csv");metrics<<"mode,ingress_cycles,physical_bytes,table_rows,host_address_plan_us\n";
    for(bool table:{false,true}) {
        BinaryProgram identity;identity.hardware=compiled.hardware;
        identity.target_abi=compiled.target_abi;identity.target_name=compiled.target_name;
        identity.bindings={input,output};
        ModelPackage package;package.model_name="compiled-binding-ingress";package.architecture="test";
        package.values={{"x",input.element_type,input.shape,true,false},{"y",input.element_type,input.shape,false,true}};
        package.executables.push_back({"identity",identity,{}});
        package.invocations.push_back({"identity",0,{{0,"x"}},{{0,"y"}},{}});
        auto system=std::make_unique<C2cDmaSystem>();ModelSession session(*system);
        session.enable_execution_trace();session.load(std::move(package));
        if(table){fixture.initialize(*system);session.set_table_input("x",fixture.table);}
        else session.set_input("x",reference);
        session.run();
        if(session.value("y")!=reference)throw std::runtime_error("compiled-binding lookup differs from independent reference bytes");
        const auto mode=table?"table":"pre_gathered";const auto dir=root/mode;std::filesystem::create_directories(dir);
        session.write_execution_trace_csv(dir/"runtime.pipeline.csv");
        session.write_last_linked_program(dir/"runtime.ftlpu");
        session.write_pre_execution_icu_programs(dir/"pre_execution");
        const auto& s=session.stats();
        metrics<<mode<<','<<s.c2c_ingress_cycles<<','<<s.c2c_ingress_bytes<<','<<s.table_input_rows<<','<<s.table_address_plan_us<<'\n';
        std::cout<<mode<<" exact_match=1 ingress_cycles="<<s.c2c_ingress_cycles<<" bytes="<<s.c2c_ingress_bytes<<'\n';
    }
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
