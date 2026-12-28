// Replay layout matching without executing a workload. Addresses are synthetic,
// so no performance or numerical result can be obtained from this test.
#include "ddr_handoff.hpp"
#include "../../src/runtime/stored_ddr_binding.hpp"
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace ftlpu::software::runtime;
using namespace ftlpu::software::runtime::test;

namespace {
template<class F>
void reject(const char* name, F fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    throw std::logic_error(std::string("unexpected success: ")+name);
}

StoredDdrBinding describe(const BinaryProgram& p,const BinaryBinding& out) {
    StoredDdrBinding source;
    source.hardware = p.hardware;
    source.binding = out;
    std::uint64_t address = 0;
    auto piece = [&](const BinaryBinding& b) {
        visit_ddr_binding_words(b,p.hardware,0,[&](auto word,const auto&) {
            StoredDdrBinding::Word key{b.bank,word.hemisphere,word.slice,word.base_row};
            if (!source.words.emplace(key,address).second)
                throw std::logic_error("overlapping output addresses");
            address += p.hardware.bytes_per_word;
        });
    };
    if (out.pieces.empty()) piece(out);
    else for (const auto& b:out.pieces) piece(b);
    return source;
}

void check_negative(const StoredDdrBinding& source, const BinaryBinding& target,
                    const ExecutableHardwareConfig& h,std::uint64_t col) {
    const auto test = [&](auto& s,auto& t,std::uint64_t start) {
        resolve_ddr_input(s,t,h,0,start);
    };
    reject("offset plus column",[&]{resolve_ddr_input(source,target,h,1,col);});
    reject("misaligned",[&]{test(source,target,col+1);});
    reject("out of range",[&]{test(source,target,source.binding.shape[1]);});
    BinaryBinding bad=target;
    bad.shape[0]+=1;
    reject("invalid shape",[&]{test(source,bad,col);});
    bad=target;
    bad.element_type=BindingElementType::I8;
    reject("incompatible type",[&]{test(source,bad,col);});
    auto missing=source;
    missing.words.clear();
    reject("missing DMA store",[&]{test(missing,target,col);});
}
} // namespace

int main(int argc,char** argv) try {
    if (argc<3) throw std::invalid_argument("provide at least two package folders");
    std::map<std::pair<unsigned,unsigned>,StoredDdrBinding> history;
    std::size_t edges=0;
    for (int i=1;i<argc;++i) {
        const auto dir=std::filesystem::path(argv[i]);
        auto program=read_binary_program(dir/"task0.ftlpu");
        std::ifstream f(dir/"launch.txt");
        if (!f) throw std::invalid_argument("missing launch.txt");
        unsigned binding=0;
        std::size_t matched=0;
        for(std::string line;std::getline(f,line);++binding) {
            if (!line.empty() && line.back()=='\r') line.pop_back();
            if (!line.starts_with("@ddr-columns:"))continue;
            const auto from=parse_column_reference(line);
            const auto& source=history.at({from.package,from.output});
            const auto& b=program.bindings;
            const auto it=std::find_if(b.begin(),b.end(),[&](const auto& item){
                return item.access==BindingAccess::Input && item.index==binding;
            });
            if (it==b.end())throw std::invalid_argument("missing consumer binding");
            const auto& h=program.hardware;
            std::cout<<"program="<<dir<<" input="<<binding<<" source="<<from.package
                     <<" start="<<from.first<<" bytes="<<it->byte_size<<std::flush;
            auto route=resolve_ddr_input(source,*it,h,0,from.first);
            if (route.placements.empty() || route.placements.size()!=route.addresses.size())
                throw std::runtime_error("empty route");
            std::size_t rows=0;
            for (const auto& item:route.placements)rows+=item.vector_count;
            std::cout<<" vectors="<<rows<<"\n";
            if (!matched) check_negative(source,*it,h,from.first);
            ++edges;
            ++matched;
        }
        if(i>1 && !matched) throw std::logic_error("disconnected input");
        for(const auto& b:program.bindings)if(b.access==BindingAccess::Output)
            history.emplace(std::make_pair(i-1,b.index),describe(program,b));
    }
    reject("signed ordinal",[]{parse_column_reference("@ddr-columns:-1:0:0");});
    reject("missing column",[]{parse_column_reference("@ddr-columns:1:0");});
    reject("extra field",[]{parse_column_reference("@ddr-columns:1:0:0:1");});
    std::cout<<"verified_bindings="<<edges<<"\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr<<" invalid planar link: "<<e.what()<<"\n";
    return 1;
}
