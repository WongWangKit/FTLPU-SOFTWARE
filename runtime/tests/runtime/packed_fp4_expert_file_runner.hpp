#pragma once
#include <map>
#include <sstream>
#include "ftlpu/software/runtime/model_session.hpp"
#include "ftlpu/software/runtime/weight_page_builder.hpp"

namespace expert_fixture {
static void save(const fs::path& file,const std::vector<std::uint8_t>& data) {
    std::ofstream f(file,std::ios::binary);
    f.write(reinterpret_cast<const char*>(data.data()),data.size());
    if(!f)throw std::runtime_error("write failed: "+file.string());
}
struct DeviceRun {
    fs::path out;
    std::unique_ptr<C2cDmaSystem> system=std::make_unique<C2cDmaSystem>();
    rt::CModelRuntime runtime{*system};
    rt::C2cWeightPager pager{*system};
    std::uint64_t ddr=0x10000000;
    std::ofstream index,cycles;
    explicit DeviceRun(const fs::path& root):out(root) {
        fs::create_directories(out/"images"); fs::create_directories(out/"trace");
        index.open(out/"images/index.csv"); index<<"stage,start,end,image\n";
        cycles.open(out/"timing.csv"); cycles<<"stage,start,dma_end,compute_end,logical_cycles,ddr_bytes\n";
        runtime.enable_execution_trace();
    }
    void pack(rt::C2cWeightPage& page,const rt::BinaryBinding& b,std::span<const std::uint8_t> logical,
            const rt::ExecutableHardwareConfig& hwConfig) {
        if(page.segments.empty())page.bank=b.bank;
        if(page.bank!=b.bank)throw std::invalid_argument("ingress page spans SRAM banks");
        const auto image=rt::pack_binding_image(b,logical,hwConfig);
        const auto base=ddr;
        for(std::size_t offset=0;offset<image.data.size();offset+=width) {
            C2cVector word{};
            for(std::size_t i=0;i<width;++i)word.payload[i/lanes][i%lanes]=image.data.at(offset+i);
            system->ddr4().initialize_vector(ddr,word); ddr+=width;
        }
        for(const auto& s:image.segments)
            page.segments.push_back({static_cast<Hemisphere>(s.hemisphere),s.slice,b.bank,s.base_row,0,
                                      base+s.byte_offset,s.vector_count});
    }
    void execute(const std::string& name,const rt::BinaryProgram& program,const rt::C2cWeightPage& page) {
        const auto begin=system->cycle();
        system->clear_completed_program();
        pager.enqueue(page);
        const auto& dma=pager.last_enqueued_program();
        rt::write_binary_program(dma,out/"images"/(name+".dma.ftlpu"));
        runtime.begin_external_execution_trace_segment(dma,begin,false);
        std::size_t elapsed=0;
        while(!(pager.ready() && system->can_load_program())) {
            if(elapsed>pager.stats().vectors*256+8192)throw std::runtime_error(name+" DMA timed out");
            pager.tick();runtime.sample_external_execution_trace_cycle(elapsed++);
        }
        const auto ready=system->cycle(),payload=pager.stats().bytes;
        pager.retire();
        index<<name<<','<<begin<<','<<ready<<','<<name<<".dma.ftlpu\n";
        runtime.configure_execution_trace_segment(ready,true);
        rt::write_binary_program(program,out/"images"/(name+".ftlpu"));
        runtime.load_timed(program);
        try {
            if(!runtime.run_until_complete(2000000))throw std::runtime_error(name+" compute timed out");
        } catch(...) {runtime.write_execution_trace_csv(out/"trace"/(name+".failed.csv"));throw;}
        const auto end=system->cycle();
        runtime.record_execution_trace_interval(end-ready-runtime.logical_cycles(),end-ready,"Session.Invocation",name);
        runtime.write_execution_trace_csv(out/"trace"/(name+".csv"));
        cycles<<name<<','<<begin<<','<<ready<<','<<end<<','<<runtime.logical_cycles()<<','<<payload<<std::endl;
        index<<name<<','<<ready<<','<<end<<','<<name<<".ftlpu"<<std::endl;
        std::cout<<name<<" complete at cycle "<<end<<std::endl;
    }
};
static int command(int argc,char** argv) {
    if(argc!=4)throw std::invalid_argument("usage: --run-expert linked_directory checkpoint_directory");
    const fs::path out=argv[2],weights=argv[3];
    const auto layout=rt::read_binary_program(out/"expert.bindings.ftlpu");
    std::ifstream manifest(out/"expert.plan");
    std::string line;
    if(!std::getline(manifest,line) || line!="packed_expert 1")
        throw std::invalid_argument("missing or unsupported expert plan");
    std::map<std::string,fs::path> files{{"activation",out/"x.bf16"}};
    for(const auto& [key,tensor]:std::array<std::pair<const char*,const char*>,3>{{
            {"gate","w1"},{"up","w3"},{"down","w2"}}})
        for(const std::string suffix:{".weight",".scale"})
            files[std::string(key)+suffix]=weights/(std::string(tensor)+suffix+".bin");
    std::map<std::string,std::vector<std::uint8_t>> data;
    DeviceRun run(out);
    std::string stage;
    rt::C2cWeightPage page;
    std::vector<std::pair<std::string,std::size_t>> outputs;
    bool finalOutput=false;
    auto execute=[&]() {
        if(stage.empty())return;
        if(finalOutput)throw std::invalid_argument("stage after final expert output");
        const auto image=rt::read_binary_program(out/"linked"/(stage+".ftlpu"));
        run.execute(stage,image,page);
        for(const auto& [name,id]:outputs) {
            const auto& b=layout.bindings.at(id);
            if(name=="down") {
                rt::ModelSession io(*run.system);
                const auto begin=run.system->cycle();
                save(out/"down.actual.bf16",io.read_resident_binding(b,layout.hardware));
                std::ofstream(out/"egress.txt")<<begin<<' '<<run.system->cycle()<<'\n';
                finalOutput=true;
            } else {
                save(out/(name+".actual.bf16"),run.runtime.download_binding(b));
            }
        }
        outputs.clear();
        page={};
    };
    while(std::getline(manifest,line)) {
        std::istringstream row(line);
        std::string type,key;
        row>>type>>key;
        if(!row || key.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789._")!=std::string::npos ||
           key.find("..")!=std::string::npos)throw std::invalid_argument("invalid expert plan record");
        if(type=="stage") {
            execute();
            stage=key;
        } else if(type=="input" && !stage.empty()) {
            std::size_t offset,total,id;
            if(!(row>>offset>>total>>id))throw std::invalid_argument("invalid expert input record");
            const auto& b=layout.bindings.at(id);
            if(!data.contains(key)) {
                if(key.starts_with("vector.")) {
                    const auto index=key.substr(std::string_view("vector.").size());
                    if(index.empty() || index.find_first_not_of("0123456789")!=std::string::npos)
                        throw std::invalid_argument("invalid vector input index");
                    files[key]=out/"vector"/("input"+index+".bin");
                }
                data.emplace(key,bytes(files.at(key)));
            }
            const auto& tensor=data.at(key);
            if(tensor.size()!=total || offset>total || b.byte_size>total-offset)
                throw std::invalid_argument("expert input extent mismatch: "+key);
            run.pack(page,b,std::span(tensor).subspan(offset,b.byte_size),layout.hardware);
        } else if(type=="output" && !stage.empty()) {
            std::size_t id;
            if(!(row>>id))throw std::invalid_argument("invalid expert output record");
            outputs.emplace_back(key,id);
        } else throw std::invalid_argument("unknown expert plan record");
    }
    execute();
    if(!finalOutput)throw std::runtime_error("missing final output");
    return 0;
}
}
