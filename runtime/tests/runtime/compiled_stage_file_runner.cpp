#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/software/runtime/cmodel_runtime.hpp"
#include "ftlpu/software/runtime/imem_capacity.hpp"
#include "ftlpu/software/runtime/model_session.hpp"
#include "table_input_fixture.hpp"
#include "ddr_store_replay.hpp"
#include <algorithm>
#include "simulation_options.hpp"
#include "ddr_handoff.hpp"
#include <cstdlib>
#include <cmath>
#include <optional>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ftlpu::software::runtime;

using namespace ftlpu::software::runtime::test;


// Device state is request-local. The process may retain only clean SR
// allocations, partitioned by simulation mode, and immutable compiled wiring.
struct Resident {
    ftlpu::TspSliceSystem::StreamWorkspace workspace;
    std::unique_ptr<ftlpu::C2cDmaSystem> device;
};

static std::vector<std::uint8_t> read_tensor(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("cannot read input: " + path);
    const std::streamoff size = file.tellg();
    if (size < 0) throw std::runtime_error("cannot size input: " + path);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    file.seekg(0);
    if (!file || (size && !file.read(reinterpret_cast<char*>(bytes.data()), size)))
        throw std::runtime_error("incomplete input: " + path);
    return bytes;
}


// A single package owns the cache throughout a prefix and its continuation.
// The compiler specializes each launch for its valid window. The immutable
// inputs are shared, while each step has its own activation and output.
static void append_decode_steps(ModelPackage& package, int count, char** steps,
        std::vector<std::pair<std::string,std::vector<std::uint8_t>>>& inputs) {
    auto& first = package.invocations.front();
    if (package.states.size()!=2 || first.outputs.size()!=1 ||
        first.states.size()!=2 || std::getenv("FTLPU_FILE_RUNNER_KV_PREFIX"))
        throw std::invalid_argument("KV chain must start with a fresh cached prefix");
    const auto& prefix = package.executables.front().program;
    const auto act = std::ranges::find_if(prefix.bindings, [](const auto& b) {
        return b.access==BindingAccess::Input && b.role=="activation";
    });
    if (act==prefix.bindings.end() || act->shape.size()!=2 || act->shape[0]<=1)
        throw std::invalid_argument("KV chain requires a multi-row activation first");
    auto positions = [](const BinaryProgram& p) {
        for (const auto& b:p.bindings)
            if (b.initializer==BindingInitializer::RopeTable) return b.shape.at(0);
        throw std::invalid_argument("missing native RoPE positions");
    };
    const auto start = positions(prefix);
    if (start!=act->shape.front() || start+count > package.states.front().max_tokens)
        throw std::invalid_argument("KV chain exceeds cache capacity or has an invalid prefix");
    const auto activationIndex = act->index;
    const auto abi = prefix.target_abi;
    for (int i=0; i<count; ++i, steps+=3) {
        auto program = read_binary_program(steps[0]);
        if (program.target_abi!=abi || program.native_blocks.empty() || positions(program)!=start+i+1)
            throw std::invalid_argument("KV chain requires consecutive native windows on the same target");
        auto invocation = package.invocations.front();
        invocation.name = "decode"+std::to_string(i+1);
        invocation.executable_index = static_cast<std::uint32_t>(package.executables.size());
        for (const auto& state:package.states) {
            if (std::ranges::none_of(program.bindings, [&](const auto& b) {
                return b.access==BindingAccess::Internal && b.role==state.name &&
                       b.shape==state.shape && b.element_type==state.element_type;
            })) throw std::invalid_argument("KV state mismatch across invocations");
        }
        const auto input = std::ranges::find_if(program.bindings, [&](const auto& b) {
            return b.access==BindingAccess::Input && b.index==activationIndex && b.role=="activation";
        });
        const auto output = std::ranges::find_if(program.bindings, [&](const auto& b) {
            return b.access==BindingAccess::Output && b.index==invocation.outputs.front().binding_index;
        });
        if (input==program.bindings.end() || input->shape.at(0)!=1 || output==program.bindings.end())
            throw std::invalid_argument("KV chain expects one-token Decode");
        auto& x = invocation.inputs.at(activationIndex).value;
        auto& y = invocation.outputs.front().value;
        x = invocation.name+".input";
        y = invocation.name+".output";
        package.values.push_back({x,input->element_type,input->shape,true,false});
        package.values.push_back({y,output->element_type,output->shape,false,true});
        std::ifstream token(steps[1],std::ios::binary);
        if (!token) throw std::runtime_error("missing Decode input");
        inputs.emplace_back(x,std::vector<std::uint8_t>(std::istreambuf_iterator<char>(token),{}));
        package.executables.push_back({invocation.name,std::move(program)});
        package.invocations.push_back(std::move(invocation));
    }
}

static void save_cache_step(ModelSession& session, const std::string& prefix) {
    session.write_last_linked_program(prefix+".runtime.ftlpu");
    for (const auto& state:session.package().states) {
        const auto data=session.read_state(state.name);
        std::ofstream out(prefix+"."+state.name+".bin",std::ios::binary);
        out.write(reinterpret_cast<const char*>(data.data()),data.size());
        if (!out) throw std::runtime_error("cannot write state "+state.name);
    }
}

// Generic harness: no model arithmetic, shape transforms or reference outputs.
// Each compiled stage executes its actual ICU program against C2C-uploaded bindings.
static int run_stage(int argc, char** argv, HandoffContext* handoff, const ReportOptions& report, int steps=0) {
    const auto stageBegin = HostClock::now();
    using namespace ftlpu::software::runtime;
    constexpr auto sxmArchitecture = ftlpu::kDefaultSxmArchitecture;
    if (const char* value = std::getenv("FTLPU_FILE_RUNNER_SXM_ARCHITECTURE");
        value && *value && std::string_view(value) != (ftlpu::hw::config::kSxmUseFifo ? "fifo" : "mem-buffered"))
        throw std::invalid_argument("requested SXM architecture differs from the compiled hardware target");
    auto& diagnostics = report.resident ? std::clog : std::cout;
    diagnostics << "sxm_architecture="
              << (sxmArchitecture == ftlpu::SxmTransposeArchitecture::Fifo ? "fifo" : "mem-buffered") << '\n';
    if (argc != 4 && argc != 5) throw std::runtime_error(
        "usage: compiled_stage_file_runner [--sim-mode full|fast] [--stats-json PATH [--profile-host] [--logical-macs COUNT]] "
        "program.ftlpu inputs.txt output-prefix [runtime-pipeline.csv]");
#ifdef FTLPU_FILE_RUNNER_LINK_CHECK
#ifdef _WIN32
    _putenv_s("FTLPU_SESSION_LINK_ONLY", "1");
#else
    setenv("FTLPU_SESSION_LINK_ONLY", "1", 1);
#endif
#endif
    const auto program = read_binary_program(argv[1]);
    if (report.fast) require_fast_compatible(program);
    const bool online = !report.path.empty();
    const bool trace = argc == 5 && std::string_view(argv[4]) != "-";
    if (report.fast && (trace || std::getenv("FTLPU_SESSION_VALIDATE_FP16") ||
        std::getenv("FTLPU_FILE_RUNNER_DEBUG_OUTPUT") || std::getenv("FTLPU_FILE_RUNNER_DEBUG_SRAM") ||
        std::getenv("FTLPU_FILE_RUNNER_FAILURE_SNAPSHOT")))
        throw std::invalid_argument("Fast requires a session without trace, validation or snapshots");
    if (online && (std::getenv("FTLPU_SESSION_LINK_ONLY") || std::getenv("FTLPU_SESSION_STOP_CYCLE")))
        throw std::invalid_argument("online stats require a complete execution");
    if (steps && program.native_blocks.empty()) throw std::invalid_argument("expected a native KV prefix");
    const auto capacity = analyze_physical_imem(program);
    for (const auto& queue : capacity.queues)
        if (queue.physical_slots > queue.depth)
            std::cerr << "iMEM overflow kind=" << static_cast<int>(queue.kind)
                      << " queue=" << queue.index << " slots=" << queue.physical_slots
                      << " depth=" << queue.depth << '\n';
    if (online || handoff || !program.native_blocks.empty() || !program.weight_page_uses.empty()
        || std::getenv("FTLPU_FILE_RUNNER_MODEL_SESSION") != nullptr) {
        // Use the generic executable session for paging, or explicitly for
        // C2C I/O of a resident program. Paged compiler images already carry
        // their MEM_WRITE_SYNC and page SYNC contracts.
        ModelPackage package;
        package.model_name = "compiled_program";
        package.architecture = "native_icu";
        package.executables.push_back({"layer", program});
        ModelInvocation invocation;
        invocation.name = "layer";
        std::vector<std::pair<std::string,std::vector<std::uint8_t>>> initialInputs;
        std::vector<std::pair<std::string,TableInputFixture>> tableInputs;
        std::map<std::string,std::pair<std::uint32_t,std::uint64_t>> ddrInputs;
        std::ifstream listing(argv[2]);
        if (!listing) throw std::runtime_error("cannot read input list");
        std::string path;
        std::uint32_t index = 0;
        while (std::getline(listing, path)) {
            if (!path.empty() && path.back() == '\r') path.pop_back();
            if (path.empty()) continue;
            // Optional per-tensor INT8 scale follows the path after a tab.
            // ModelSession resolves compiler-authored scale relocations from
            // this metadata, exactly as it does for an imported model package.
            std::optional<float> scale;
            if (const auto separator = path.find('\t'); separator != std::string::npos) {
                scale = std::stof(path.substr(separator+1));
                path.resize(separator);
                if (!std::isfinite(*scale) || *scale <= 0)
                    throw std::runtime_error("input quantization scale must be finite and positive");
            }
            const auto binding = std::find_if(program.bindings.begin(), program.bindings.end(),
                [&](const auto& b) { return b.access == BindingAccess::Input && b.index == index; });
            if (binding == program.bindings.end()) throw std::runtime_error("missing input binding");
            if (path.starts_with("@ddr:")) {
                if (!handoff || scale || binding->paged_weight)
                    throw std::runtime_error("DDR reference requires a physical handoff activation binding");
                const auto name = "input" + std::to_string(index);
                ddrInputs.emplace(name,parse_ddr_reference(path));
                package.values.push_back({name,binding->element_type,binding->shape,true,false});
                invocation.inputs.push_back({index++,name});
                continue;
            }
            if(path.starts_with("@table:")) {
                if(binding->paged_weight || scale)throw std::runtime_error("row table is an unquantized activation input");
                const auto name="input"+std::to_string(index);
                tableInputs.emplace_back(name,TableInputFixture::load(path.substr(7)));
                package.values.push_back({name,binding->element_type,binding->shape,true,false});
                invocation.inputs.push_back({index++,name});
                continue;
            }
            auto bytes = read_tensor(path);
            const auto name = "input" + std::to_string(index);
            if (binding->paged_weight || scale.has_value()) {
                package.tensors.push_back({name, binding->element_type, binding->shape, std::move(bytes)});
                if (scale) {
                    if (binding->element_type != BindingElementType::I8)
                        throw std::runtime_error("quantization scale requires INT8 input");
                    auto& tensor = package.tensors.back();
                    tensor.encoding = ModelTensorEncoding::SymmetricPerTensorI8;
                    tensor.scales = {*scale};
                }
            } else {
                // The compiler has already allocated every immutable input
                // and intermediate. Preserve those addresses; a second
                // resident allocator must not reserve all lifetimes at once.
                package.values.push_back({name,binding->element_type,binding->shape,true,false});
                initialInputs.emplace_back(name,std::move(bytes));
            }
            invocation.inputs.push_back({index++, name});
        }
        for (const auto& b : program.bindings) {
            if (b.access != BindingAccess::Output) continue;
            const auto name = "output" + std::to_string(b.index);
            package.values.push_back({name, b.element_type, b.shape, false, true});
            invocation.outputs.push_back({b.index, name});
        }
        // A native prefix and a one-token invocation share the same logical
        // state. Only ModelSession packs, transfers and retrieves these bytes.
        std::vector<std::string> cacheNames;
        for (const auto& b : program.bindings) {
            if (program.native_blocks.empty() || b.access!=BindingAccess::Internal ||
                (b.role!="state.kv.key" && b.role!="state.kv.value")) continue;
            const auto kind=b.role=="state.kv.key"?ModelStateKind::KvKey:ModelStateKind::KvValue;
            const auto capacity=static_cast<std::uint32_t>(b.shape.at(0));
            package.states.push_back({b.role,kind,b.element_type,b.shape,0,capacity,
                                      program.hardware.mxm_rows,capacity});
            invocation.states.push_back({b.index,b.role});
            cacheNames.push_back(b.role);
        }
        package.invocations.push_back(invocation);
        if (steps) append_decode_steps(package, steps, argv+5, initialInputs);
        std::unique_ptr<ftlpu::C2cDmaSystem> localDma;
        auto& dma = report.resident ? report.resident->device : handoff ? handoff->dma : localDma;
        if (!dma) dma = std::make_unique<ftlpu::C2cDmaSystem>(ftlpu::Ddr4Config{},
            ftlpu::hw::config::kDmaFifoDepthVectors, ftlpu::SystemHardwareConfiguration{},
            ftlpu::ProgramLoadConfig{}, report.fast,
            report.resident ? &report.resident->workspace : nullptr);
        ModelSession session(*dma);
        if (trace) session.enable_execution_trace();
        if (online) session.enable_online_stats();
        session.load(std::move(package), handoff ? handoff->next_address : 0);
        std::ofstream storeImem;
        if (handoff) {
            for (const auto index : handoff->requested)
                session.retain_output_in_ddr("output" + std::to_string(index));
            if (!handoff->requested.empty() && std::getenv("FTLPU_FILE_RUNNER_TRACE_DDR_STORE_IMEM")) {
                storeImem.open(std::string(argv[3]) + ".ddr_store_icu.tsv");
                if (!storeImem) throw std::runtime_error("cannot open DDR store iMEM trace");
                session.trace_ddr_store_imem(storeImem);
            }
            for (const auto& [name,ref] : ddrInputs)
                session.bind_ddr_input(name,handoff->stored.at(ref.first),ref.second);
        }
        for (const auto& [name,bytes] : initialInputs) session.set_input(name,bytes);
        const auto* prefix = report.resident
            ? (report.kv_prefix.empty() ? nullptr : report.kv_prefix.c_str())
            : std::getenv("FTLPU_FILE_RUNNER_KV_PREFIX");
        if (!prefix && !cacheNames.empty() && std::ranges::any_of(program.bindings, [](const auto& b) {
                return b.role=="activation" && b.access==BindingAccess::Input && b.shape.at(0)==1;
            }))
            throw std::runtime_error("cached Decode requires FTLPU_FILE_RUNNER_KV_PREFIX");
        if (prefix) {
            for (const auto& name:cacheNames) {
                auto data = read_tensor(std::string(prefix)+"."+name+".bin");
                session.set_state(name,data);
            }
        }
        for(const auto& [name,fixture]:tableInputs) {
            fixture.initialize(*dma);
            session.set_table_input(name,fixture.table);
        }
        const auto dumpDiagnosticSram = [&] {
            if (std::getenv("FTLPU_FILE_RUNNER_DEBUG_SRAM") == nullptr) return;
            std::ofstream dump(std::string(argv[3]) + ".sram.bin",
                std::ios::binary);
            for (std::uint16_t hemisphere = 0;
                 hemisphere < program.hardware.hemispheres; ++hemisphere)
                for (std::uint16_t slice = 0;
                     slice < program.hardware.slices_per_hemisphere; ++slice)
                    for (std::uint16_t bank = 0;
                         bank < program.hardware.banks_per_slice; ++bank)
                        for (std::uint32_t row = 0;
                             row < program.hardware.sram_depth_rows; ++row)
                            for (std::uint32_t byte = 0;
                                 byte < program.hardware.bytes_per_word; ++byte) {
                                const auto value = dma->chip()
                                    .read_mem_sram_lane_byte(
                                        static_cast<ftlpu::Hemisphere>(hemisphere),
                                        slice, bank,
                                        byte / program.hardware.lanes_per_tile,
                                        row,
                                        byte % program.hardware.lanes_per_tile);
                                dump.put(static_cast<char>(value));
                            }
        };
        HostClock::duration execution{}, csv{};
        const auto execute = [&](int step) {
            const auto start = HostClock::now();
            session.run_invocation_to_completion(step);
            execution += HostClock::now() - start;
        };
        dma->chip().enable_host_profile(report.profile);
        if (online) dma->chip().start_unit_activity();
        const auto prepared = HostClock::now();
        try { execute(0); }
        catch (...) {
            // Explicit debug snapshots also work after STOP_CYCLE, where the
            // ordinary output C2C path correctly refuses an undrained program.
            // Raw SRAM files are diagnostic evidence, never acceptance output.
            dumpDiagnosticSram();
            if (std::getenv("FTLPU_FILE_RUNNER_DEBUG_ICU") != nullptr) {
                for (std::size_t queue = 0; queue < ftlpu::InstructionControlUnit::kMemQueues; ++queue) {
                    const auto& state = dma->chip().icu().mem_iq(queue);
                    const auto& trace = state.last_trace();
                    if (trace.issue_pc)
                        std::cerr << "debug mem queue=" << queue << " local_cycle=" << trace.cycle
                                  << " pc=" << *trace.issue_pc << '\n';
                }
            }
            try {
                session.write_last_linked_program(std::string(argv[3]) + ".runtime.ftlpu");
                session.write_pre_execution_icu_programs(std::string(argv[3]) + ".pre_execution");
                if (trace) session.write_execution_trace_csv(argv[4]);
                if (std::getenv("FTLPU_FILE_RUNNER_FAILURE_SNAPSHOT") != nullptr) {
                    // Debug only: preserve raw final SRAM values if external
                    // transport fails. These are never validation outputs.
                    CModelRuntime snapshot(dma->chip());
                    snapshot.load(read_binary_program(std::string(argv[3]) + ".runtime.ftlpu"), false);
                    for (const auto& b : program.bindings) {
                        if (b.access != BindingAccess::Output) continue;
                        const auto bytes = snapshot.download_output(b.index);
                        std::ofstream file(std::string(argv[3]) + ".diagnostic." + std::to_string(b.index) + ".bin", std::ios::binary);
                        file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
                    }
                }
            } catch (...) {}
            throw;
        }
        if (report.fast) session.write_last_linked_program(std::string(argv[3]) + ".runtime.ftlpu");
        else save_cache_step(session,argv[3]);
        session.write_pre_execution_icu_programs(std::string(argv[3]) + ".pre_execution");
        dumpDiagnosticSram();
        if (std::getenv("FTLPU_SESSION_LINK_ONLY") != nullptr) {
            if (trace) session.write_execution_trace_csv(argv[4]);
            std::cout << "linked_only=1 arithmetic_executed=0\n";
            return 0;
        }
        if (std::getenv("FTLPU_FILE_RUNNER_DEBUG_OUTPUT") != nullptr) {
            CModelRuntime snapshot(dma->chip());
            snapshot.load(read_binary_program(
                std::string(argv[3]) + ".runtime.ftlpu"), false);
            for (const auto& binding : program.bindings) {
                if (binding.access != BindingAccess::Output) continue;
                const auto direct = snapshot.download_output(binding.index);
                const auto& transported = session.value(
                    "output" + std::to_string(binding.index));
                const auto mismatches = std::mismatch(direct.begin(),
                    direct.end(), transported.begin(), transported.end());
                std::cerr << "direct_output_match="
                          << (mismatches.first == direct.end())
                          << " binding=" << binding.index << '\n';
                std::ofstream diagnostic(std::string(argv[3]) + ".direct."
                    + std::to_string(binding.index) + ".bin",
                    std::ios::binary);
                diagnostic.write(reinterpret_cast<const char*>(direct.data()),
                    direct.size());
            }
        }
        for (const auto& b : program.bindings) {
            if (b.access != BindingAccess::Output) continue;
            if (report.fast) continue;
            const auto& bytes = session.value("output" + std::to_string(b.index));
            std::ofstream file(std::string(argv[3]) + "." + std::to_string(b.index) + ".bin", std::ios::binary);
            file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        }
        for (int i=1;i<=steps;++i) {
            execute(i);
            if (report.fast) {
                session.write_last_linked_program(std::string(argv[4+3*i]) + ".runtime.ftlpu");
                continue;
            }
            const auto& output=session.package().invocations.at(i).outputs.front();
            const auto& bytes=session.value(output.value);
            const std::string base=argv[4+3*i];
            save_cache_step(session,base);
            std::ofstream out(base+"."+std::to_string(output.binding_index)+".bin",std::ios::binary);
            out.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
            if (!out) throw std::runtime_error("cannot write Decode output");
        }
        if (trace) {
            const auto start = HostClock::now();
            session.write_execution_trace_csv(argv[4]);
            csv = HostClock::now() - start;
        }
        if (handoff) {
            save_handoff(session,*handoff,std::string(argv[3]) + ".ddr_handoff.tsv");
        }
        const auto& stats = session.stats();
        if (online) write_report(report, stats, program.hardware, *dma,
                                 dma->chip().ready_activity(), trace, prepared - stageBegin, execution,
                                 HostClock::now() - prepared - execution - csv, csv);
        const auto& ddr = dma->ddr4().config();
        diagnostics << "ddr_peak_bytes_per_second=" << ddr.peak_bandwidth_bytes_per_second
                  << " lpu_clock_hz=" << ddr.lpu_clock_hz << '\n';
        diagnostics << "cycles=" << stats.main_physical_cycles
                  << " outputs=" << invocation.outputs.size()
                  << " execution_epochs=" << stats.execution_epochs
                  << " weight_page_prefetches=" << stats.weight_page_prefetches
                  << " weight_page_prefetch_bytes=" << stats.weight_page_prefetch_bytes
                  << " weight_page_runtime_wait_cycles=" << stats.weight_page_runtime_wait_cycles
                  << " imem_reload_cycles=" << stats.imem_reload_cycles
                  << " imem_reload_count=" << stats.imem_reload_count
                  << " synchronized_writes=" << stats.weight_page_synchronized_writes
                  << " state_page_ins=" << stats.state_page_ins
                  << " state_page_outs=" << stats.state_page_outs
                  << " host_operations=" << stats.host_operations
                  << " table_input_rows=" << stats.table_input_rows
                  << " table_input_cycles=" << stats.table_input_cycles
                  << " table_input_physical_bytes=" << stats.table_input_physical_bytes
                  << " table_address_plan_us=" << stats.table_address_plan_us << '\n';
        return 0;
    }
    if (online)
        throw std::invalid_argument("online statistics require ModelSession (FTLPU_FILE_RUNNER_MODEL_SESSION=1)");
    auto system = std::make_unique<ftlpu::TspSliceSystem>(
        ftlpu::SystemHardwareConfiguration{});
    CModelRuntime runtime(*system);
    if (argc == 5) runtime.enable_execution_trace();
    const auto segments=split_resident_program_at_drains(program);
    runtime.load(segments.front());
    if (std::getenv("FTLPU_SESSION_LINK_ONLY") != nullptr) {
        write_binary_program(program, std::string(argv[3]) + ".runtime.ftlpu");
        std::cout << "linked_only=1 arithmetic_executed=0\n";
        return 0;
    }
    std::ifstream inputList(argv[2]);
    if (!inputList) throw std::runtime_error("cannot read input list");
    std::string path;
    std::size_t index = 0;
    while (std::getline(inputList, path)) {
        if (!path.empty() && path.back() == '\r') path.pop_back();
        if (path.empty()) continue;
        std::ifstream file(path, std::ios::binary);
        if (!file) throw std::runtime_error("cannot read input: " + path);
        std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(file)), {});
        runtime.upload_input(index++, bytes);
    }
    std::size_t cycleOffset=0;
    for(std::size_t segment=0;segment<segments.size();++segment){
        if(segment){
            runtime.configure_execution_trace_segment(cycleOffset,true);
            runtime.load(segments[segment],false);
        }
        const auto cycles=segments[segment].max_cycle+(segment+1==segments.size()?128:0);
        try { runtime.run_cycles(cycles); }
        catch (...) {
            if (argc == 5) runtime.write_execution_trace_csv(argv[4]);
            throw;
        }
        cycleOffset+=cycles;
    }
    if (argc == 5) runtime.write_execution_trace_csv(argv[4]);
    std::size_t outputs = 0;
    for (const auto& binding : program.bindings) {
        if (binding.access != BindingAccess::Output) continue;
        const auto bytes = runtime.download_output(binding.index);
        std::ofstream file(std::string(argv[3]) + "." + std::to_string(binding.index) + ".bin", std::ios::binary);
        if (!file) throw std::runtime_error("cannot write output");
        file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        ++outputs;
    }
    if (!outputs) throw std::runtime_error("program has no output bindings");
    std::cout << "cycles=" << cycleOffset << " outputs=" << outputs << " imem_segments=" << segments.size() << '\n';
    return 0;
}

static int run_command(int argc, char** argv, Resident* resident = nullptr) {
    if (!resident && check_fast_only(argc, argv)) return 0;
    auto report = parse_simulation_options(argc, argv, resident);
    if (resident) {
        if ((argc != 4 && argc != 5) || report.path.empty() ||
            std::string_view(argv[1]).starts_with("--"))
            throw std::invalid_argument("resident requests require --stats-json PATH program inputs output [trace]");
        return run_stage(argc, argv, nullptr, report);
    }
    if (argc >= 2 && std::string_view(argv[1]) == "--kv-chain") {
        if (argc<9 || (argc-6)%3)
            throw std::invalid_argument("--kv-chain prefill inputs result trace [decode token result]...");
        return run_stage(5,argv+1,nullptr,report,(argc-6)/3);
    }
    if (argc >= 2 && std::string_view(argv[1]) == "--replay-ddr-store") {
        if (!report.path.empty()) throw std::invalid_argument("store replay has no compute window");
        return replay_ddr_store(argc,argv);
    }
    if (argc < 2 || std::string_view(argv[1]) != "--handoff") return run_stage(argc,argv,nullptr,report);
    if (argc != 10)
        throw std::invalid_argument("--handoff requires program inputs output-prefix pipeline.csv for each of two stages");
    if (report.fast) require_fast_compatible(read_binary_program(argv[6]), "handoff consumer");
    HandoffContext handoff;
    std::ifstream listing(argv[7]);
    if (!listing) throw std::runtime_error("cannot open second-stage input list");
    for (std::string line; std::getline(listing,line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.starts_with("@ddr:")) handoff.requested.insert(parse_ddr_reference(line).first);
    }
    if (handoff.requested.empty()) throw std::runtime_error("handoff requires at least one stored DDR reference");
    auto producer = report;
    if (report.macs) throw std::invalid_argument("handoff requires per-stage MAC counts");
    if (!producer.path.empty()) producer.path += ".producer.json";
    if (const auto rc = run_stage(5,argv+1,&handoff,producer)) return rc;
    handoff.requested.clear();
    return run_stage(5,argv+5,&handoff,report);
}

// One request per line, tab-separated argv (no shell or quoting). A reply
// is sent only after the session, output streams and device are destroyed.
// EOF cleanly shuts down the server. Errors never publish a success reply.
static int serve() {
    Resident state;
    std::cin.tie(nullptr);
    std::cout << "READY 1\n" << std::flush;
    for (std::string line; std::getline(std::cin, line); ) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        try {
            if (line.empty() || line.find('\0') != std::string::npos)
                throw std::invalid_argument("invalid request");
            char name[] = "resident";
            std::vector<char*> args{name, line.data()};
            for (auto& ch : line) {
                if (ch != '\t') continue;
                ch = '\0';
                args.push_back(&ch + 1);
            }
            for (auto* arg : args)
                if (!*arg) throw std::invalid_argument("empty request field");
            const auto count = static_cast<int>(args.size());
            args.push_back(nullptr);
            const auto before = state.workspace.hits(false) + state.workspace.hits(true);
            if (run_command(count, args.data(), &state) || !state.device)
                throw std::runtime_error("incomplete resident request");
            const bool fast = state.device->chip().fast_timing();
            const auto after = state.workspace.hits(false) + state.workspace.hits(true);
            std::move(state.device->chip()).recycle_streams(state.workspace);
            state.device.reset();
            std::cout << "OK " << (fast ? "fast" : "full") << ' ' << (after - before) << '\n';
        } catch (const std::exception& error) {
            state.device.reset();
            std::cerr << "resident request failed: " << error.what() << '\n';
            std::cout << "ERROR\n";
        }
        if (!(std::cout << std::flush)) return 1;
    }
    return std::cin.bad() ? 1 : 0;
}

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--serve") return serve();
    if (argc < 2 || std::string_view(argv[1]) != "--batch")
        return run_command(argc, argv);
    int begin = 2;
    for (int i = begin; i <= argc; ++i) {
        if (i != argc && std::string_view(argv[i]) != "--next") continue;
        if (begin == i || std::string_view(argv[begin]) == "--batch")
            throw std::invalid_argument("expected --batch COMMAND [--next COMMAND ...]");
        // The separator occupies argv[0] for this invocation.
        if (const int rc = run_command(i - begin + 1, argv + begin - 1)) return rc;
        begin = i + 1;
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
