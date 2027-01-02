#include "ftlpu/software/runtime/model_session.hpp"
#include "row_session_inputs.hpp"
#include "ddr_handoff.hpp"
#include "simulation_options.hpp"
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>

using namespace ftlpu::software::runtime;
using namespace ftlpu::software::runtime::test;
namespace fs = std::filesystem;

static void runPackage(ModelSession& session,HandoffContext& handoff,const fs::path& executable,
                       const fs::path& inputList,const fs::path& dir, const ReportOptions& options,
                       ModelSession::ResidentDescriptors* preview) {
    SessionReport timing(options);
    const std::string_view architecture=ftlpu::hw::config::kSxmUseFifo ? "fifo" : "mem-buffered";
    if (const auto* requested=std::getenv("FTLPU_FILE_RUNNER_SXM_ARCHITECTURE");
        requested && *requested && architecture!=requested)
        throw std::invalid_argument("requested SXM architecture differs from the compiled hardware target");
    std::cout<<"sxm_architecture="<<architecture<<'\n';
    if(!preview)fs::create_directories(dir);
    auto package=read_model_package(executable);
    if (package.executables.empty()) throw std::invalid_argument("empty model package");
    if (options.fast) require_fast_compatible(package);
    const auto count=package.invocations.size();
    std::vector<std::string> paths;
    std::ifstream listing(inputList);
    for (std::string line;std::getline(listing,line);) {
        if (!line.empty() && line.back()=='\r') line.pop_back();
        if (!line.empty()) paths.push_back(std::move(line));
    }
    std::map<std::string,std::string> inputs;
    std::map<std::string,unsigned> retained;
    const bool rowSession=ftlpu::software::runtime::test::row_session_inputs(package,paths,inputs);
    if (!rowSession) for (const auto& value:package.values) if (value.external_input) {
        const auto& first=package.invocations.front().inputs;
        auto ref=std::find_if(first.begin(),first.end(),[&](const auto& entry){return entry.value==value.name;});
        if (ref==first.end()) throw std::logic_error("missing first-task external input");
        if(handoff.input_uses.contains({handoff.step,ref->binding_index}))
            retained.emplace(value.name,ref->binding_index);
        inputs.emplace(value.name,paths.at(ref->binding_index));
    }
    for(const auto& [key,use]:handoff.input_uses)
        if(key.first==handoff.step && std::none_of(retained.begin(),retained.end(),
            [&](const auto& kv){return kv.second==key.second;}))
            throw std::invalid_argument("missing external input for retention");
    const auto* setting = std::getenv("FTLPU_PACKAGE_TRACE");
    if (setting && std::string_view(setting) != "full" && std::string_view(setting) != "off")
        throw std::invalid_argument("FTLPU_PACKAGE_TRACE must be full or off");
    const bool tracing = !preview && options.path.empty() &&
                         (!setting || std::string_view(setting) == "full");
    if (tracing || !options.path.empty()) timing.configure(session, *handoff.dma, handoff.step);
    else session.enable_execution_trace(false);
    session.load(std::move(package),handoff.next_address);
    std::ofstream storeTrace;
    if (!handoff.requested.empty()) {
        if (tracing) {
            storeTrace.open(dir/"actual.ddr_store_icu.tsv");
            storeTrace.exceptions(std::ios::badbit|std::ios::failbit);
            session.trace_ddr_store_imem(storeTrace);
        }
    }
    for (const auto index : handoff.requested)
        session.retain_output_in_ddr("output"+std::to_string(index));
    if(!handoff.resident_export.empty())
        session.retain_resident_output("output0",handoff.resident_export);
    for (const auto& [name,path]:inputs) {
        if(retained.contains(name) && path.starts_with("@"))
            throw std::invalid_argument("retained input requires a host upload");
        if(path.starts_with("@sram-input:")) {
            const auto from=parse_column_reference(path);
            const auto& use=handoff.input_uses.at({from.package,from.output});
            const bool last=use.last==handoff.step;
            session.bind_resident_columns(name,retained_input_id(from.package,from.output),0,0,last);
            std::cout<<"resident_input "<<name<<" package="<<from.package<<" binding="<<from.output
                     <<" mask="<<use.mask<<" last="<<last<<'\n';
            continue;
        }
        if(path.starts_with("@sram-columns:")) {
            const auto from=parse_column_reference(path);
            const bool last=handoff.last_resident_use.at(from.package)==handoff.step;
            session.bind_resident_columns(name,std::to_string(from.package),from.row,from.first,last);
            std::cout<<"resident_columns "<<name<<" package="<<from.package<<" output="<<from.output
                     <<" row="<<from.row<<" first="<<from.first<<" last="<<last<<'\n';
            continue;
        }
        if (path.starts_with("@ddr-columns:")) {
            const auto from=parse_column_reference(path);
            const auto& source=handoff.history.at(from.package).at(from.output);
            session.bind_ddr_columns(name,source,from.first);
            std::cout<<"ddr_columns "<<name<<" package="<<from.package
                     <<" output="<<from.output<<" first="<<from.first<<'\n';
            continue;
        }
        if (path.starts_with("@ddr:")) {
            auto [output,offset]=parse_ddr_reference(path);
            session.bind_ddr_input(name,handoff.stored.at(output),offset);
            continue;
        }
        std::ifstream file(path,std::ios::binary);
        if (!file) throw std::runtime_error("missing input "+path);
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)),{});
        session.set_input(name,bytes);
        if(auto it=retained.find(name);it!=retained.end()) {
            const auto& use=handoff.input_uses.at({handoff.step,it->second});
            session.retain_resident_input(name,retained_input_id(handoff.step,it->second),use.mask);
        }
    }
    if (preview) {
        session.verify_resident_placement(*preview);
        std::cout<<"verified resident placement "<<handoff.step<<" live="<<preview->size()<<std::endl;
        return;
    }
    for (size_t i=0;i<count;++i) {
        auto stage=dir/("task"+std::to_string(i));
        fs::create_directories(stage);
        std::cout<<"starting task "<<i<<std::endl;
        try { timing.execute([&]{ session.run_invocation_to_completion(i); }); }
        catch (const std::exception& e) {
            std::cerr<<"task "<<i<<" failed: "<<e.what()<<std::endl;
            if (tracing) session.write_execution_trace_csv(dir/"partial.pipeline.csv");
            throw;
        }
        if (tracing) {
            session.write_last_linked_program(stage/"actual.runtime.ftlpu");
            session.write_pre_execution_icu_programs(stage/"actual.pre_execution");
        }
        const auto& stats=session.stats();
        std::cout<<"completed task "<<i<<" device_aliases="<<stats.device_aliases
                 <<" device_copies="<<stats.device_copies<<" host_uploads="<<stats.host_uploads
                 <<" host_downloads="<<stats.host_downloads<<" host_operations="<<stats.host_operations<<std::endl;
        if (stats.device_copies || stats.host_operations || (rowSession ? stats.host_downloads!=i+1 : (i+1<count && stats.host_downloads)))
            throw std::runtime_error("unexpected data transfer or host operation");
    }
    const auto& totals=session.stats();
    std::cout<<"execution_epochs="<<totals.execution_epochs
             <<" weight_page_prefetches="<<totals.weight_page_prefetches<<'\n';
    // This trace contains all invocations. Rewriting every previous event
    // after each image makes large resident runs quadratic in trace I/O.
    // On failure the catch above still publishes the partial trace.
    if (tracing || !options.path.empty()) timing.finish(session, *handoff.dma, dir/"runtime.pipeline.csv");
    if(!handoff.resident_export.empty() && !std::getenv("FTLPU_SESSION_DIAGNOSE_RESIDENT") &&
       !std::getenv("FTLPU_SESSION_VALIDATE_FP16")) {
        if(totals.host_downloads)throw std::logic_error("resident export downloaded");
        std::ofstream marker(dir/"resident.output");
        marker<<handoff.resident_export<<'\n';
    } else for (const auto& v:session.package().values) if (v.external_output && !options.fast) {
        auto& data=session.value(v.name);
        std::ofstream out(dir/(v.name+".bin"),std::ios::binary);
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out.write(reinterpret_cast<const char*>(data.data()),data.size());
    }
    if (!handoff.requested.empty() || !session.ddr_input_segments().empty())
        save_handoff(session,handoff,dir/"actual.ddr_handoff.tsv");
}

static int runPackages(int argc,char** argv, const ReportOptions& options) {
    if (argc<5 || (argc-2)%3)
        throw std::invalid_argument("--package expects one or more package, input list, directory triples");
    if (argc > 5 && options.macs)
        throw std::invalid_argument("logical MAC count requires a single package");
    if (options.fast && argc > 5)
        for (int i=2;i<argc;i+=3) require_fast_compatible(read_model_package(argv[i]));
    const bool check=std::string_view(argv[1])=="--verify-resident";
    if (check && !options.path.empty()) throw std::invalid_argument("placement check has no timing window");
    ModelSession::ResidentDescriptors preview;
    HandoffContext handoff;
    handoff.dma=std::make_unique<ftlpu::C2cDmaSystem>(ftlpu::Ddr4Config{},
        ftlpu::hw::config::kDmaFifoDepthVectors, ftlpu::SystemHardwareConfiguration{},
        ftlpu::ProgramLoadConfig{}, options.fast);
    ModelSession session(*handoff.dma);
    const auto count=static_cast<std::uint32_t>((argc-2)/3);
    std::vector<std::set<std::uint32_t>> requests(count);
    std::vector<std::uint32_t> lastUse(count);
    bool columnChain=false;
    // Discover fan-out before executing. Earlier snapshots remain immutable
    // until the final user (for example a residual after another projection).
    for (std::uint32_t step=0;step<count;++step) {
        std::ifstream file(argv[3+3*step]);
        if (!file) throw std::invalid_argument("missing package input list");
        bool connected=false;
        for (std::string line;std::getline(file,line);) {
            if (!line.empty() && line.back()=='\r') line.pop_back();
            if (line.starts_with("@sram-input:")) {
                const auto from=parse_column_reference(line);
                if(from.package>=step || !from.first || from.first>3)
                    throw std::invalid_argument("invalid retained producer or hemisphere");
                auto& use=handoff.input_uses[{from.package,from.output}];
                if(use.mask && use.mask!=from.first)
                    throw std::invalid_argument("inconsistent retained input mask");
                use={static_cast<unsigned>(from.first),step};
                connected=true;
            } else if (line.starts_with("@sram-columns:")) {
                const auto from=parse_column_reference(line);
                if(from.package>=step || from.output!=0)
                    throw std::invalid_argument("invalid resident producer");
                handoff.last_resident_use[from.package]=step;
                connected=true;
            } else if (line.starts_with("@ddr-columns:")) {
                columnChain=true;
                const auto from=parse_column_reference(line);
                if (from.package>=step) throw std::invalid_argument("forward DDR column edge");
                requests[from.package].insert(from.output);
                lastUse[from.package]=step;
                connected=true;
            } else if (line.starts_with("@ddr:")) {
                if (!step) throw std::invalid_argument("missing previous DDR producer");
                requests[step-1].insert(parse_ddr_reference(line).first);
                lastUse[step-1]=step;
                connected=true;
            }
        }
        if (step && !connected) throw std::invalid_argument("missing next package state references");
    }
    session.enable_column_transfer_batching(columnChain &&
        !std::getenv("FTLPU_DISABLE_DDR_HANDOFF_BATCH"));
    for (std::uint32_t step=0;step<count;++step) {
        handoff.requested=requests[step];
        handoff.step=step;
        handoff.resident_export=handoff.last_resident_use.contains(step)?std::to_string(step):"";
        if(!handoff.resident_export.empty() && !requests[step].empty())
            throw std::invalid_argument("mixed resident and DDR export");
        const auto i=2+3*step;
        if(check && !handoff.requested.empty())throw std::invalid_argument("unexpected DDR handoff");
        const auto started = std::chrono::steady_clock::now();
        const auto first = handoff.dma->cycle();
        auto stage = options;
        if (!stage.path.empty() && step + 1 < count)
            stage.path += ".stage" + std::to_string(step) + ".json";
        runPackage(session,handoff,argv[i],argv[i+1],argv[i+2],stage,check?&preview:nullptr);
        if (!check && std::getenv("FTLPU_PACKAGE_TIMING")) {
            const auto elapsed = std::chrono::steady_clock::now() - started;
            std::clog << "FTLPU package=" << step << " begin=" << first
                      << " end=" << handoff.dma->cycle() << " wall_ns="
                      << std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()
                      << std::endl;
        }
        if (!handoff.requested.empty()) handoff.history.emplace(step,handoff.stored);
        if(!handoff.last_resident_use.empty())handoff.next_address=session.first_free_ddr_address();
        for (auto it=handoff.history.begin();it!=handoff.history.end();) {
            if (lastUse[it->first]<=step) it=handoff.history.erase(it);
            else ++it;
        }
    }
    if(!preview.empty() || session.has_resident_columns())throw std::logic_error("resident values retained past chain");
    return 0;
}

// Regression for f(x) -> g(f(x), y). Both functions run on the same physical
// chip. Only the public inputs and final result may pass through the host.
int main(int argc, char** argv) try {
    if (check_fast_only(argc, argv)) return 0;
    auto options = parse_simulation_options(argc, argv);
    if (argc == 4 && std::string_view(argv[1]) == "--probe-launch") {
        if (!options.path.empty()) throw std::invalid_argument("launch probe has no complete timing window");
        const auto program = read_binary_program(argv[2]);
        if (!program.weight_page_uses.empty())
            throw std::invalid_argument("a standalone launch probe requires a resident image");
        const auto cycles = std::stoull(argv[3]);
        if (!cycles || cycles > program.max_cycle)
            throw std::invalid_argument("invalid launch probe interval");
        auto chip = std::make_unique<ftlpu::TspSliceSystem>(
            ftlpu::SystemHardwareConfiguration{});
        CModelRuntime runtime(*chip);
        runtime.load(program);
        runtime.run_cycles(cycles);
        std::cout << "resident launch probe cycles=" << cycles << '\n';
        return 0;
    }
    if (argc>=2 && (std::string_view(argv[1])=="--package" || std::string_view(argv[1])=="--verify-resident")) return runPackages(argc,argv,options);
    SessionReport timing(options);
    if (argc != 6) throw std::invalid_argument("expected producer consumer x y result-directory");
    ModelPackage package;
    package.model_name = "resident_pair";
    package.architecture = "native_icu";
    package.executables = {{"producer",read_binary_program(argv[1])},
                           {"consumer",read_binary_program(argv[2])}};
    package.invocations = {{"producer",0,{{0,"x"}},{{0,"mid"}}},
                           {"consumer",1,{{0,"mid"},{1,"y"}},{{0,"out"}}}};
    for (const auto& inv : package.invocations) {
        const auto& p = package.executables[inv.executable_index].program;
        for (const auto& b : p.bindings) {
            if (b.access == BindingAccess::Internal) continue;
            const bool input = b.access == BindingAccess::Input;
            const auto& ref = (input ? inv.inputs : inv.outputs).at(b.index);
            if (input && ref.value == "mid") continue;
            package.values.push_back({ref.value,b.element_type,b.shape,input,ref.value=="out"});
        }
    }
    if (options.fast) require_fast_compatible(package);
    const fs::path dir(argv[5]);
    fs::create_directories(dir);
    write_model_package(package,dir/"pair.ftlpum");
    auto chip=std::make_unique<ftlpu::C2cDmaSystem>(ftlpu::Ddr4Config{},
        ftlpu::hw::config::kDmaFifoDepthVectors, ftlpu::SystemHardwareConfiguration{},
        ftlpu::ProgramLoadConfig{}, options.fast);
    ModelSession session(*chip);
    timing.configure(session, *chip);
    session.load(read_model_package(dir/"pair.ftlpum"));
    const auto& link=session.memory_plan().invocations.at(1).inputs.at(0);
    if (link.transfer!=SessionTransferKind::DeviceAlias)
        throw std::logic_error("two compiled physical bindings do not alias");
    for (const auto& [name,path] : {std::pair{"x",argv[3]},std::pair{"y",argv[4]}}) {
        std::ifstream src(path,std::ios::binary);
        if (!src) throw std::runtime_error("missing input file");
        std::vector<std::uint8_t> data((std::istreambuf_iterator<char>(src)),{});
        session.set_input(name,data);
    }
    for (unsigned i=0;i<2;++i) {
        timing.execute([&]{ session.run_invocation_to_completion(i); });
        auto stage=dir/(i==0?"producer":"consumer");
        fs::create_directories(stage);
        session.write_last_linked_program(stage/"actual.runtime.ftlpu");
        session.write_pre_execution_icu_programs(stage/"actual.pre_execution");
        if (i==0 && session.stats().host_downloads!=0)
            throw std::logic_error("intermediate value downloaded");
    }
    timing.finish(session, *chip, dir/"runtime.pipeline.csv");
    const auto& s=session.stats();
    if (s.host_uploads!=2 || s.host_downloads!=1 || s.device_aliases!=1 ||
        s.device_copies || s.host_operations) throw std::logic_error("unexpected handoff transfers");
    if (options.fast) return 0;
    const auto& bytes=session.value("out");
    std::ofstream out(dir/"actual.0.bin",std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
    std::cout<<"device_aliases="<<s.device_aliases<<" device_copies="<<s.device_copies
             <<" host_uploads="<<s.host_uploads<<" host_downloads="<<s.host_downloads
             <<" host_operations="<<s.host_operations<<'\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
