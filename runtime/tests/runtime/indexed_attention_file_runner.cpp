#include "ftlpu/software/runtime/model_session.hpp"
#include "ftlpu/software/runtime/imem_capacity.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include "simulation_options.hpp"
#include <iostream>
#include <iterator>
#include <memory>

// Fixed ranges use linked DDR-to-MEM descriptors. Only a score-dependent
// selection uses device-written indices. Host address planning is an A/B control.
using namespace ftlpu::software::runtime;
static std::vector<std::uint8_t> read(const std::filesystem::path& p) {
    std::ifstream f(p,std::ios::binary);if(!f)throw std::runtime_error("cannot read "+p.string());
    return {std::istreambuf_iterator<char>(f),{}};
}
static void write(const std::filesystem::path& p,const std::vector<std::uint8_t>& b) {
    std::ofstream f(p,std::ios::binary);f.write(reinterpret_cast<const char*>(b.data()),b.size());
    if(!f)throw std::runtime_error("cannot write "+p.string());
}
static RowTableInput read_linked_input(std::istream& ingress, const BinaryBinding& b,
    std::size_t t, std::size_t expectedRows, std::uint64_t cacheBase,
    std::size_t tableRows, std::size_t width) {
    std::size_t query,index,count,pages;
    if (!(ingress>>query>>index>>count>>pages) || query!=t || index!=b.index
        || count!=expectedRows || !pages || pages>b.byte_size/ftlpu::hw::kPhysicalVectorBytes)
        throw std::runtime_error("invalid compiled KV binding");
    RowTableInput table{cacheBase,tableRows,width,width*2,{}};
    table.indices.resize(count);
    for (auto& row:table.indices)
        if (!(ingress>>row) || row>=table.table_rows) throw std::runtime_error("invalid linked row");
    std::uint64_t vectors=0;
    for (std::size_t p=0;p<pages;++p) {
        C2cWeightPage page;
        std::size_t segments;
        if (!(ingress>>page.bank>>segments) || page.bank!=b.bank || !segments || segments>b.byte_size/ftlpu::hw::kPhysicalVectorBytes)
            throw std::runtime_error("invalid linked page");
        for (std::size_t i=0;i<segments;++i) {
            unsigned side;
            C2cWeightSegment s;
            if (!(ingress>>side>>s.slice>>s.bank>>s.base_row>>s.stream>>s.ddr4_address
                >>s.vector_count>>s.mem_row_stride>>s.ddr_vector_stride>>s.row_index.address>>s.row_index.row_limit) || side>1
                || s.bank!=b.bank || !s.vector_count || !s.mem_row_stride || !s.ddr_vector_stride)
                throw std::runtime_error("invalid linked C2C segment");
            s.hemisphere=static_cast<ftlpu::Hemisphere>(side);
            vectors+=s.vector_count;
            page.segments.push_back(s);
        }
        table.linked_pages.push_back(std::move(page));
    }
    if (vectors*ftlpu::hw::kPhysicalVectorBytes!=b.byte_size)
        throw std::runtime_error("incomplete linked KV ingress");
    return table;
}

int main(int argc,char** argv) try {
    if (test::check_fast_only(argc, argv)) return 0;
    auto options = test::parse_simulation_options(argc, argv);
    test::SessionReport timing(options);
    const bool readbackControl=argc==3 && std::string_view(argv[2])=="--index-readback-control";
    const bool shared=argc==3 && std::string_view(argv[2])=="--shared-prefill";
    const bool captureScores=argc==3 && std::string_view(argv[2])=="--capture-index-scores";
    const bool produceGlobal=argc==4 && std::string_view(argv[2])=="--global-producer";
    if(argc!=2 && !readbackControl && !produceGlobal && !shared && !captureScores)
        throw std::runtime_error("usage: indexed_attention_file_runner fixture-directory [--index-readback-control | --global-producer program.ftlpu | --shared-prefill | --capture-index-scores]");
    const std::filesystem::path root(argv[1]);
    std::ifstream config(root/"requests.txt");
    std::size_t tokens,width,windowRows,globalRows,position,window,ratio,keep;
    config>>tokens>>width>>windowRows>>globalRows>>position>>window>>ratio>>keep;
    if(!config || !tokens || !width || width%ftlpu::hw::kPhysicalVectorBytes || !window || !ratio
        || !keep || position>UINT64_MAX-tokens
        || (windowRows<position+tokens && !(tokens==1 && windowRows==window))
        || windowRows>16777217ull || globalRows>16777217ull-windowRows)
        throw std::runtime_error("invalid logical request geometry");
    std::vector<std::size_t> lengths(tokens);
    for(std::size_t t=0;t<tokens;++t) {
        const auto visible=std::min(globalRows,(position+t+1)/ratio);
        lengths[t]=std::min(window,position+t+1)+std::min(keep,visible);
    }
    std::ifstream ingress(root/"kv_ingress.plan");
    std::string version,mode;
    std::uint64_t cacheBase,indexBase;
    if (!(ingress>>version>>mode>>cacheBase>>indexBase) || version!="causal_kv_v2" ||
        (mode!="static" && mode!="dynamic")) throw std::runtime_error("invalid linked ingress plan");
    if ((mode=="static") != (std::min(globalRows,(position+tokens)/ratio)<=keep))
        throw std::runtime_error("ingress strategy does not match request");
    const bool fixed=mode=="static" && !readbackControl;
    const bool indirect=mode=="dynamic" && !readbackControl;
    if (!options.path.empty() && (!fixed || captureScores))
        throw std::invalid_argument("online simulation requires static KV ingress without index readback");
    if(captureScores && !indirect)throw std::runtime_error("score diagnostics require indexed DMA");
    if(shared && (!fixed || position || windowRows!=tokens || globalRows!=tokens/ratio))
        throw std::runtime_error("shared prefill requires a cold fully visible cache");
    const auto coreCalls=shared?std::size_t{1}:tokens;
    ModelPackage package;package.model_name="device_indexed_row_consumers";package.architecture="native_icu";
    std::vector<std::pair<std::string,std::vector<std::uint8_t>>> inputs;
    std::vector<std::string> tableNames;
    std::vector<RowTableInput> fixedTables;
    bool hasScoreBinding=false;
    auto add=[&](const std::string& name,const std::filesystem::path& path,bool indexStage,std::size_t t,bool producer=false) {
        auto program=read_binary_program(path);ModelInvocation invoke;invoke.name=name;
        std::ifstream listing(path.parent_path()/"inputs.txt");std::vector<std::string> files;std::string line;
        while(std::getline(listing,line)){if(!line.empty() && line.back()=='\r')line.pop_back();if(!line.empty())files.push_back(line);}
        invoke.executable_index=std::uint32_t(package.executables.size());
        for(const auto& b:program.bindings) {
            const bool in=b.access==BindingAccess::Input,out=b.access==BindingAccess::Output;
            if(!in && !out)continue;
            if(indirect && indexStage && out && b.index==1) {
                if(b.element_type!=BindingElementType::BF16 || b.byte_size!=tokens*globalRows*2)
                    throw std::runtime_error("unexpected diagnostic score geometry");
                hasScoreBinding=true;
            }
            const auto n=name+(in?".in":".out")+std::to_string(b.index);
            const bool diagnostic=captureScores && indexStage && out && b.index==1;
            package.values.push_back({n,b.element_type,b.shape,in,diagnostic || (out && !producer && !(indirect && indexStage))});
            (in?invoke.inputs:invoke.outputs).push_back({b.index,n});
            if(in) {
                if(!producer && !indexStage && !shared && b.name.ends_with(".query_ingress"))inputs.push_back({n,read(root/("query"+std::to_string(t)+".bin"))});
                else if(!producer && !indexStage && b.name.ends_with(shared?".shared_key":".key_ingress")) {
                    const auto rows=shared?windowRows+globalRows:lengths[t];
                    if(b.byte_size!=rows*width*2 || b.element_type!=BindingElementType::BF16)
                        throw std::runtime_error("consumer key ingress must contain selected BF16 rows");
                    tableNames.push_back(n);
                    if (!readbackControl) {
                        fixedTables.push_back(read_linked_input(ingress,b,t,rows,
                            cacheBase,windowRows+globalRows,width));
                    }
                } else inputs.push_back({n,read(files.at(b.index))});
            }
        }
        const auto expectedOutputs=(hasScoreBinding && indexStage)?2u:1u;
        if(!producer && (invoke.outputs.size()!=expectedOutputs || (!indexStage && invoke.inputs.size()<2)))
            throw std::runtime_error("unexpected staged binding interface");
        package.executables.push_back({name,std::move(program),{}});package.invocations.push_back(std::move(invoke));
    };
    std::clog<<"loading staged programs for "<<tokens<<" queries"<<std::endl;
    if(produceGlobal) {
        add("global_kv_producer",argv[3],false,0,true);
    }
    if (!fixed) add("indices",root/"topk/program.ftlpu",true,0);
    for(std::size_t t=0;t<coreCalls;++t)add("query"+std::to_string(t),
        shared?root/"program.ftlpu":root/("core"+std::to_string(lengths[t]))/"program.ftlpu",false,t);
    if(tableNames.size()!=coreCalls)throw std::runtime_error("compiler must provide one complete key ingress per invocation");
    auto dma=std::make_unique<ftlpu::C2cDmaSystem>(ftlpu::Ddr4Config{},ftlpu::hw::config::kDmaFifoDepthVectors,
        ftlpu::SystemHardwareConfiguration{}, ftlpu::ProgramLoadConfig{}, options.fast);
    std::clog<<"initializing staged ModelSession"<<std::endl;
    ModelSession session(*dma);
    timing.configure(session, *dma);
    session.load(std::move(package));
    for(const auto& [n,b]:inputs)session.set_input(n,b);
    if(captureScores) {
        if(!hasScoreBinding)throw std::runtime_error("missing diagnostic score binding");
        const auto audit=root/"score_diagnostic";
        std::filesystem::create_directories(audit);
        const auto previous=session.stats().c2c_egress_cycles;
        session.run_invocation_to_completion(0);
        session.write_last_linked_program(audit/"actual.runtime.ftlpu");
        write(audit/"actual.scores.bin",session.value("indices.out1"));
        const auto cycles=session.stats().c2c_egress_cycles-previous;
        if(!cycles)throw std::runtime_error("missing score diagnostic readback cycles");
        session.write_execution_trace_csv(audit/"runtime.pipeline.csv");
        session.write_pre_execution_icu_programs(audit/"actual.pre_execution");
        std::ofstream(audit/"execution.json")<<"{\"score_diagnostic_readback_cycles\":"<<cycles<<"}\n";
        return 0;
    }
    RowTableInput table{cacheBase,windowRows+globalRows,width,width*2,{}};
    auto cache=read(root/"window_kv.bin");
    if(cache.size()!=windowRows*width*2)throw std::runtime_error("window cache extent mismatch");
    if(!produceGlobal) {
        const auto global=read(root/"global_kv.bin");
        if(global.size()!=globalRows*width*2)throw std::runtime_error("global cache extent mismatch");
        cache.insert(cache.end(),global.begin(),global.end());
    }
    // Initialize the full DDR cache fixture, never a CPU-gathered subset.
    // This is test initialization from prior outputs, not timed device export.
    for(std::size_t row=0;row<cache.size()/(width*2);++row)for(std::size_t plane=0;plane<2;++plane)
        for(std::size_t col=0;col<width;col+=ftlpu::hw::kPhysicalVectorBytes) {
            ftlpu::C2cVector v;
            for(std::size_t b=0;b<ftlpu::hw::kPhysicalVectorBytes;++b)
                v.payload[b/ftlpu::hw::kLanesPerTile][b%ftlpu::hw::kLanesPerTile]=cache[(row*width+col+b)*2+plane];
            auto address=table.ddr_base+row*table.row_stride_bytes+plane*width+col;
            if(indirect && row>=windowRows)
                address=cacheBase+windowRows*width*2+(col/256)*globalRows*512+
                    (row-windowRows)*512+plane*256+col%256;
            dma->ddr4().initialize_vector(address,v);
        }
    cache.clear();
    std::filesystem::create_directories(root/"invocation_programs");
    auto save=[&](std::size_t i) {
        session.write_last_linked_program(root/"invocation_programs"/("invocation"+std::to_string(i)+".ftlpu"));
        if (options.path.empty()) session.write_execution_trace_csv(root/"runtime.pipeline.csv");
    };
    const auto slots=std::min(keep,globalRows);
    std::vector<std::uint8_t> indices;
    std::size_t computeIndex=0,exportIndex=0,indexStoreCycles=0,globalStoreCycles=0;
    auto storeToDdr=[&](const std::string& filename) {
        auto store=read_binary_program(root/filename);
        const auto cycles=session.run_ddr_store(store);
        write_binary_program(store,root/"invocation_programs"/("invocation"+std::to_string(exportIndex++)+".ftlpu"));
        return cycles;
    };
    if(produceGlobal) {
        timing.execute([&]{ session.run_invocation_to_completion(computeIndex++); });
        save(exportIndex++);
        std::ifstream pages(root/"global_store.list");
        std::string file;
        const auto archive=root/"executed_global_stores";
        std::filesystem::create_directories(archive);
        std::ofstream listing(archive/"programs.txt");
        listing.exceptions(std::ios::failbit|std::ios::badbit);
        while(pages>>file) {
            const auto program=read_binary_program(root/file);
            globalStoreCycles+=session.run_ddr_store(program);
            const auto path=std::filesystem::path(file).filename();
            write_binary_program(program,archive/path);
            listing<<path.string()<<'\n';
        }
        if(!pages.eof() || !globalStoreCycles)throw std::runtime_error("incomplete Global KV store list");
    }
    if(indirect) {
        session.run_invocation_to_completion(computeIndex++);save(exportIndex++);
        std::ifstream pages(root/"index_store.list");
        std::string file;
        while(pages>>file)indexStoreCycles+=storeToDdr(file);
        if(!pages.eof() || !indexStoreCycles)throw std::runtime_error("incomplete index store list");
    }
    if (readbackControl) {
        session.run_invocation_to_completion(computeIndex++);save(exportIndex++);
        const auto& columns=session.value("indices.out0");
        if(columns.size()!=tokens*slots*4)throw std::runtime_error("device index shape mismatch");
        indices.resize(columns.size());
        for(std::size_t t=0;t<tokens;++t)for(std::size_t s=0;s<slots;++s)for(std::size_t b=0;b<4;++b)
            indices[(t*slots+s)*4+b]=columns[(s*tokens+t)*4+b];
        write(root/"actual.indices.bin",indices);
    }
    const auto indexReadCycles=session.stats().c2c_egress_cycles-indexStoreCycles-globalStoreCycles;
    std::size_t addressUs=0;
    std::ofstream addresses(root/"selected_addresses.csv");addresses<<"query,slot,row,ddr_address\n";
    for(std::size_t t=0;t<coreCalls;++t) {
        if (!readbackControl) {
            table=std::move(fixedTables[t]);
        } else {
            const auto start=std::chrono::steady_clock::now();
            const auto visible=std::min(globalRows,(position+t+1)/ratio);
            auto selected=resolve_fp32_table_indices(std::span(indices).subspan(t*slots*4,slots*4),
                windowRows,windowRows+visible,std::min(keep,visible));
            table.indices.clear();
            const auto end=position+t+1,begin=end-std::min(window,end);
            for(auto row=begin;row<end;++row)table.indices.push_back(row%windowRows);
            table.indices.insert(table.indices.end(),selected.begin(),selected.end());
            addressUs+=std::size_t(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count());
        }
        for(std::size_t s=0;s<table.indices.size() && (!indirect || table.indices[s]<windowRows);++s)
            addresses<<t<<','<<s<<','<<table.indices[s]<<','<<table.ddr_base+table.indices[s]*table.row_stride_bytes<<'\n';
        session.set_table_input(tableNames[t],table);
        timing.execute([&]{ session.run_invocation_to_completion(computeIndex++); });
        save(exportIndex++);
        if (!options.fast) write(shared?root/"actual.0.bin":root/("actual.context"+std::to_string(t)+".bin"),session.value("query"+std::to_string(t)+".out0"));
        std::cout<<"completed_query="<<t<<std::endl;
    }
    // Post-run oracle only: dump the persistent DDR image after the last query.
    // No byte from this inspection is used to issue an address or as an input.
    if(produceGlobal && !options.fast) {
        std::ofstream observed(root/"observed_global_halves.bin",std::ios::binary);
        observed.exceptions(std::ios::failbit|std::ios::badbit);
        const auto base=cacheBase+windowRows*width*2;
        for(std::size_t offset=0;offset<globalRows*width*2;offset+=ftlpu::hw::kPhysicalVectorBytes) {
            const auto vector=dma->ddr4().read_vector(base+offset);
            for(const auto& tile:vector.payload)for(auto byte:tile)observed.put(static_cast<char>(byte));
        }
    }
    session.write_pre_execution_icu_programs(root/"actual.pre_execution");
    if (!options.path.empty()) timing.finish(session, *dma, root/"runtime.pipeline.csv");
    const auto& s=session.stats();std::ofstream report(root/"execution.json");
    report<<"{\"queries\":"<<tokens<<",\"host_operations\":"<<s.host_operations
        <<",\"global_store_cycles\":"<<globalStoreCycles<<",\"index_store_cycles\":"<<indexStoreCycles<<",\"index_readback_cycles\":"<<indexReadCycles<<",\"index_readback_logical_bytes\":"<<indices.size()
        <<",\"index_address_decode_us\":"<<addressUs<<",\"table_address_plan_us\":"<<s.table_address_plan_us
        <<",\"table_input_rows\":"<<s.table_input_rows<<",\"table_input_cycles\":"<<s.table_input_cycles
        <<",\"table_input_physical_bytes\":"<<s.table_input_physical_bytes
        <<",\"c2c_ingress_cycles\":"<<s.c2c_ingress_cycles<<",\"c2c_egress_cycles\":"<<s.c2c_egress_cycles
        <<",\"main_physical_cycles\":"<<s.main_physical_cycles<<",\"main_logical_cycles\":"<<s.main_logical_cycles
        <<",\"weight_page_runtime_wait_cycles\":"<<s.weight_page_runtime_wait_cycles
        <<",\"imem_reload_cycles\":"<<s.imem_reload_cycles<<"}\n";
    if(s.host_operations)throw std::runtime_error("unexpected host model arithmetic");
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
