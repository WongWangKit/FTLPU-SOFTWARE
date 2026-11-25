#include "ftlpu/software/runtime/model_session.hpp"
#include "ftlpu/core/bf16.hpp"
#include <iostream>
#include <memory>

using namespace ftlpu;
using namespace ftlpu::software::runtime;
int main(int argc,char** argv) try {
    BinaryBinding input;
    input.index=0;input.access=BindingAccess::Input;input.element_type=BindingElementType::BF16;
    input.layout=BindingLayout::Fp16MxmActivationPlanar;input.shape={32,512};
    input.slices={4,5,6,7};input.hemisphere_mask=3;input.bank=1;input.base_row=67;
    input.instruction_count=512;input.address_stride=1;input.byte_size=32*512*2;
    input.role="activation";input.name="x";
    auto output=input;output.access=BindingAccess::Output;output.role="result";output.name="y";
    BinaryProgram program;program.bindings={input,output};
    ModelPackage package;package.model_name="row-table-ingress";package.architecture="test";
    package.values={{"x",BindingElementType::BF16,{32,512},true,false},{"y",BindingElementType::BF16,{32,512},false,true}};
    package.executables.push_back({"identity",program,{}});
    package.invocations.push_back({"identity",0,{{0,"x"}},{{0,"y"}},{}});
    auto system=std::make_unique<C2cDmaSystem>();ModelSession session(*system);
    session.enable_execution_trace();session.load(std::move(package));
    RowTableInput table{1ull<<40,400000000,256,512,{}};
    const std::vector<std::uint64_t> resident{17,1000003,383000001};
    std::vector<std::vector<std::uint16_t>> bits;
    for(auto row:resident) {
        std::vector<std::uint16_t> values;
        for(unsigned i=0;i<256;++i)values.push_back(Bf16::from_float(float(int(row%29)-14)+float(i)/128.f).bits());
        for(unsigned plane=0;plane<2;++plane)for(unsigned v=0;v<8;++v) {
            C2cVector payload;
            for(unsigned b=0;b<32;++b)payload.payload[b/hw::kLanesPerTile][b%hw::kLanesPerTile]=std::uint8_t(values[v*32+b]>>(plane*8));
            system->ddr4().initialize_vector(table.ddr_base+row*512+plane*256+v*32,payload);
        }
        bits.push_back(std::move(values));
    }
    std::vector<std::uint8_t> expected;
    for(unsigned i=0;i<64;++i) {
        auto which=(i*7)%3;table.indices.push_back(resident[which]);
        for(auto v:bits[which]){expected.push_back(std::uint8_t(v));expected.push_back(std::uint8_t(v>>8));}
    }
    session.set_table_input("x",table);session.run();
    if(session.value("y")!=expected)throw std::runtime_error("table ingress differs from exact gathered BF16 bytes");
    if(session.stats().host_uploads || session.stats().host_operations || session.stats().table_input_rows!=64)
        throw std::runtime_error("unexpected host payload path or missing table requests");
    if(argc>1) {
        const std::filesystem::path root(argv[1]);std::filesystem::create_directories(root);
        session.write_execution_trace_csv(root/"runtime.pipeline.csv");
        session.write_pre_execution_icu_programs(root/"pre_execution");
    }
    std::cout<<"BF16 row-table C2C roundtrip passed rows=64 cycles="<<session.stats().table_input_cycles
        <<" physical_bytes="<<session.stats().table_input_physical_bytes<<'\n';
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
