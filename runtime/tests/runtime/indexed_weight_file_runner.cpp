// Replay one compiler-produced projection with weight pages indexed by a device U32.
#include "ftlpu/software/runtime/model_session.hpp"
#include "ftlpu/software/runtime/weight_page_builder.hpp"
#include "ftlpu/system/c2c_dma_system.hpp"
#include <fstream>
#include "simulation_options.hpp"
#include <iostream>
#include <map>

using namespace ftlpu;
using namespace ftlpu::software::runtime;
namespace fs=std::filesystem;

static std::vector<std::uint8_t> bytes(const fs::path& file) {
    std::ifstream in(file,std::ios::binary|std::ios::ate);
    if(!in)throw std::runtime_error("cannot read "+file.string());
    std::vector<std::uint8_t> data(static_cast<std::size_t>(in.tellg()));
    in.seekg(0);
    if(!in.read(reinterpret_cast<char*>(data.data()),data.size()))throw std::runtime_error("short read "+file.string());
    return data;
}
static std::vector<fs::path> inputs(const fs::path& directory) {
    std::ifstream in(directory/"inputs.txt");std::vector<fs::path> result;
    std::string line;
    while(std::getline(in,line)) {
        if(!line.empty() && line.back()=='\r')line.pop_back();
        if(!line.empty())result.emplace_back(line);
    }
    return result;
}
static void install_vector(C2cDmaSystem& system,std::uint64_t address,std::span<const std::uint8_t> data) {
    C2cVector word{};
    for(std::size_t i=0;i<data.size();++i)word.payload[i/hw::kLanesPerTile][i%hw::kLanesPerTile]=data[i];
    system.ddr4().initialize_vector(address,word);
}
int main(int argc,char** argv) try {
    if (argc > 1 && std::string_view(argv[1]) == "--check-fast")
        throw std::invalid_argument("Fast incompatible with device-indexed weights");
    auto options = ftlpu::software::runtime::test::parse_simulation_options(argc, argv);
    if (!options.path.empty())
        throw std::invalid_argument("online simulation requires a static execution path");
    if(argc!=5 && argc!=6)throw std::invalid_argument(
        "usage: indexed_weight_file_runner fixture ids.u32 index-position output-dir [consumer-input-dir]");
    const fs::path root=argv[1], out=argv[4];
    fs::create_directories(out);
    std::ifstream catalog(root/"catalog.txt");std::uint32_t n=0;
    if(!(catalog>>n) || !n)throw std::invalid_argument("invalid catalog size");
    std::map<unsigned,std::vector<fs::path>> table;
    for(unsigned id;catalog>>id;) {
        if(id>=n || !table.emplace(id,inputs(root/("expert_"+std::to_string(id)))).second)
            throw std::invalid_argument("duplicate or invalid checkpoint expert");
    }
    if(table.empty())throw std::invalid_argument("empty catalog");
    auto rowDir=root/("expert_"+std::to_string(table.begin()->first));
    auto program=read_binary_program(rowDir/"program.ftlpu");
    const auto& activationDirectory=argc==6 ? fs::path(argv[5]) : rowDir;
    const auto activations=inputs(activationDirectory);
    const auto ids=bytes(argv[2]);
    const auto position=std::stoull(argv[3]);
    if(ids.size()%4 || position>=ids.size()/4)throw std::invalid_argument("invalid index position");
    constexpr std::uint64_t index_base=0x100000000ULL;
    ModelPackage package;package.model_name="indexed_weight_projection";package.architecture="native_icu";
    ModelInvocation call;call.name=package.model_name;call.executable_index=0;
    for(const auto& b:program.bindings) {
        bool in=b.access==BindingAccess::Input;
        if(!in && b.access!=BindingAccess::Output)continue;
        auto name=std::string(in?"input":"output")+std::to_string(b.index);
        package.values.push_back({name,b.element_type,b.shape,in,!in});
        (in?call.inputs:call.outputs).push_back({b.index,name});
    }
    package.executables.push_back({call.name,program,{}});package.invocations.push_back(call);
    auto chip=std::make_unique<C2cDmaSystem>();ModelSession session(*chip);
    session.enable_execution_trace();session.load(std::move(package));
    constexpr unsigned word=hw::kPhysicalVectorBytes;
    for(std::size_t i=0;i<ids.size();i+=word)
        install_vector(*chip,index_base+i,std::span(ids).subspan(i,std::min<std::size_t>(word,ids.size()-i)));
    std::uint64_t table_base=index_base+0x100000;
    unsigned bound=0;
    for(const auto& binding:program.bindings) {
        if(binding.access!=BindingAccess::Input)continue;
        const auto name="input"+std::to_string(binding.index);
        if(!binding.paged_weight || binding.role!="weight") {
            session.set_input(name,bytes(activations.at(binding.index)));
            continue;
        }
        IndexedWeightSource source{index_base+position*4,n,{}};
        for(std::uint32_t page=0;page<binding.page_count;++page) {
            source.page_bases.push_back(table_base);
            std::uint64_t extent=0;
            for(const auto& [id,paths]:table) {
                auto raw=bytes(paths.at(binding.index));
                auto image=pack_weight_binding_page(binding,page,raw,program.hardware);
                if(image.data.size()%word || (extent && extent!=image.data.size()))
                    throw std::logic_error("inconsistent physical page size");
                extent=image.data.size();
                for(std::uint64_t pos=0;pos<extent;pos+=word)
                    install_vector(*chip,indexed_weight_address(table_base,pos,n,id),
                                   std::span(image.data).subspan(pos,word));
            }
            table_base+=(extent+511)/512*n*512;
        }
        session.set_indexed_weight(name,std::move(source));++bound;
    }
    if(!bound)throw std::runtime_error("projection has no paged weight binding");
    session.run();
    if(session.stats().host_operations)throw std::logic_error("indexed projection executed a host operator");
    session.write_execution_trace_csv(out/"runtime.pipeline.csv");
    session.write_last_linked_program(out/"actual.runtime.ftlpu");
    session.write_pre_execution_icu_programs(out/"actual.pre_execution");
    for(const auto& b:call.outputs) {
        const auto& data=session.value(b.value);
        std::ofstream file(out/("actual."+std::to_string(b.binding_index)+".bin"),std::ios::binary);
        if(!file.write(reinterpret_cast<const char*>(data.data()),data.size()))throw std::runtime_error("output write failed");
    }
    std::cout<<"indexed_weight_bindings="<<bound<<" weight_bytes="<<session.stats().weight_page_prefetch_bytes
             <<" index_address="<<(index_base+position*4)<<"\n";
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
