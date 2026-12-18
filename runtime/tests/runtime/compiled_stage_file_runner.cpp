#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/software/runtime/cmodel_runtime.hpp"
#include "ftlpu/software/runtime/imem_capacity.hpp"
#include "ftlpu/software/runtime/model_session.hpp"
#include "table_input_fixture.hpp"
#include "ddr_store_replay.hpp"
#include <algorithm>
#include <charconv>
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

using namespace ftlpu::software::runtime;

struct HandoffContext {
    std::unique_ptr<ftlpu::C2cDmaSystem> dma;
    std::uint64_t next_address{};
    std::set<std::uint32_t> requested;
    std::map<std::uint32_t,std::shared_ptr<const StoredDdrBinding>> stored;
};

// An input line "@ddr:output:byte_offset" references a compiler layout from
// the preceding stage. The consumer never opens a diagnostic output file.
static std::pair<std::uint32_t,std::uint64_t> parse_ddr_reference(std::string_view ref) {
    if (!ref.starts_with("@ddr:")) throw std::invalid_argument("invalid DDR reference");
    ref.remove_prefix(5);
    const auto colon = ref.find(':');
    if (colon == ref.npos) throw std::invalid_argument("missing DDR byte offset");
    std::uint32_t output{};
    std::uint64_t offset{};
    const auto split = ref.data() + colon;
    const auto end = ref.data() + ref.size();
    const auto a = std::from_chars(ref.data(), split, output);
    const auto b = std::from_chars(split + 1, end, offset);
    if (a.ec != std::errc{} || b.ec != std::errc{} || a.ptr != split || b.ptr != end)
        throw std::invalid_argument("invalid DDR output index or byte offset");
    return {output,offset};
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
static int run_stage(int argc, char** argv, HandoffContext* handoff, int steps=0) {
    using namespace ftlpu::software::runtime;
    constexpr auto sxmArchitecture = ftlpu::kDefaultSxmArchitecture;
    if (const char* value = std::getenv("FTLPU_FILE_RUNNER_SXM_ARCHITECTURE");
        value && *value && std::string_view(value) != (ftlpu::hw::config::kSxmUseFifo ? "fifo" : "mem-buffered"))
        throw std::invalid_argument("requested SXM architecture differs from the compiled hardware target");
    std::cout << "sxm_architecture="
              << (sxmArchitecture == ftlpu::SxmTransposeArchitecture::Fifo ? "fifo" : "mem-buffered") << '\n';
    if (argc != 4 && argc != 5) throw std::runtime_error("usage: compiled_stage_file_runner program.ftlpu inputs.txt output-prefix [runtime-pipeline.csv]");
#ifdef FTLPU_FILE_RUNNER_LINK_CHECK
#ifdef _WIN32
    _putenv_s("FTLPU_SESSION_LINK_ONLY", "1");
#else
    setenv("FTLPU_SESSION_LINK_ONLY", "1", 1);
#endif
#endif
    const auto program = read_binary_program(argv[1]);
    if (steps && program.native_blocks.empty()) throw std::invalid_argument("expected a native KV prefix");
    const auto capacity = analyze_physical_imem(program);
    for (const auto& queue : capacity.queues)
        if (queue.physical_slots > queue.depth)
            std::cerr << "iMEM overflow kind=" << static_cast<int>(queue.kind)
                      << " queue=" << queue.index << " slots=" << queue.physical_slots
                      << " depth=" << queue.depth << '\n';
    if (handoff || !program.native_blocks.empty() || !program.weight_page_uses.empty()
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
            std::ifstream file(path, std::ios::binary);
            if (!file) throw std::runtime_error("cannot read input: " + path);
            std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(file)), {});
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
        auto& dma = handoff ? handoff->dma : localDma;
        if (!dma) dma = std::make_unique<ftlpu::C2cDmaSystem>(ftlpu::Ddr4Config{}, 16,
            ftlpu::SystemHardwareConfiguration{});
        ModelSession session(*dma);
        if (argc == 5) session.enable_execution_trace();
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
        const auto* prefix=std::getenv("FTLPU_FILE_RUNNER_KV_PREFIX");
        if (!prefix && !cacheNames.empty() && std::ranges::any_of(program.bindings, [](const auto& b) {
                return b.role=="activation" && b.access==BindingAccess::Input && b.shape.at(0)==1;
            }))
            throw std::runtime_error("cached Decode requires FTLPU_FILE_RUNNER_KV_PREFIX");
        if (prefix) {
            for (const auto& name:cacheNames) {
                std::ifstream in(std::string(prefix)+"."+name+".bin",std::ios::binary);
                if (!in) throw std::runtime_error("missing state input "+name);
                std::vector<std::uint8_t> data((std::istreambuf_iterator<char>(in)),{});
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
        try { session.run_invocation_to_completion(0); }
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
                if (argc == 5) session.write_execution_trace_csv(argv[4]);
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
        save_cache_step(session,argv[3]);
        session.write_pre_execution_icu_programs(std::string(argv[3]) + ".pre_execution");
        if (argc == 5) session.write_execution_trace_csv(argv[4]);
        dumpDiagnosticSram();
        if (std::getenv("FTLPU_SESSION_LINK_ONLY") != nullptr) {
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
            const auto& bytes = session.value("output" + std::to_string(b.index));
            std::ofstream file(std::string(argv[3]) + "." + std::to_string(b.index) + ".bin", std::ios::binary);
            file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        }
        for (int i=1;i<=steps;++i) {
            session.run_invocation_to_completion(i);
            const auto& output=session.package().invocations.at(i).outputs.front();
            const auto& bytes=session.value(output.value);
            const std::string base=argv[4+3*i];
            save_cache_step(session,base);
            std::ofstream out(base+"."+std::to_string(output.binding_index)+".bin",std::ios::binary);
            out.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
            if (!out) throw std::runtime_error("cannot write Decode output");
        }
        if (steps) session.write_execution_trace_csv(argv[4]);
        if (handoff) {
            handoff->next_address = session.first_free_ddr_address();
            std::ofstream spans(std::string(argv[3]) + ".ddr_handoff.tsv");
            spans << "direction\tbinding\tbank\themisphere\tslice\trow\twords\tddr_address\n";
            for (const auto index : handoff->requested) {
                auto source = session.stored_output("output" + std::to_string(index));
                for (auto it = source->words.begin(); it != source->words.end();) {
                    const auto [bank,side,slice,row] = it->first;
                    const auto address = it++->second;
                    std::size_t count = 1;
                    while (it != source->words.end() && it->first == StoredDdrBinding::Word{bank,side,slice,row+count}
                           && it->second == address+count*ftlpu::hw::kPhysicalVectorBytes) { ++it; ++count; }
                    spans << "store\t" << index << '\t' << bank << '\t' << side << '\t' << slice << '\t'
                          << row << '\t' << count << '\t' << address << '\n';
                }
                handoff->stored.emplace(index,std::move(source));
            }
            for (const auto& [index,s] : session.ddr_input_segments())
                spans << "load\t" << index << '\t' << s.bank << '\t' << unsigned(s.hemisphere) << '\t'
                      << s.slice << '\t' << s.base_row << '\t' << s.vector_count << '\t' << s.ddr4_address << '\n';
            if (!spans) throw std::runtime_error("cannot save DDR handoff evidence");
        }
        const auto& stats = session.stats();
        const auto& ddr = dma->ddr4().config();
        std::cout << "ddr_peak_bytes_per_second=" << ddr.peak_bandwidth_bytes_per_second
                  << " lpu_clock_hz=" << ddr.lpu_clock_hz << '\n';
        std::cout << "cycles=" << stats.main_physical_cycles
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

int main(int argc, char** argv) try {
    if (argc >= 2 && std::string_view(argv[1]) == "--kv-chain") {
        if (argc<9 || (argc-6)%3)
            throw std::invalid_argument("--kv-chain prefill inputs result trace [decode token result]...");
        return run_stage(5,argv+1,nullptr,(argc-6)/3);
    }
    if (argc >= 2 && std::string_view(argv[1]) == "--replay-ddr-store")
        return replay_ddr_store(argc,argv);
    if (argc < 2 || std::string_view(argv[1]) != "--handoff") return run_stage(argc,argv,nullptr);
    if (argc != 10)
        throw std::invalid_argument("--handoff requires program inputs output-prefix pipeline.csv for each of two stages");
    HandoffContext handoff;
    std::ifstream listing(argv[7]);
    if (!listing) throw std::runtime_error("cannot open second-stage input list");
    for (std::string line; std::getline(listing,line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.starts_with("@ddr:")) handoff.requested.insert(parse_ddr_reference(line).first);
    }
    if (handoff.requested.empty()) throw std::runtime_error("handoff requires at least one stored DDR reference");
    if (const auto rc = run_stage(5,argv+1,&handoff)) return rc;
    handoff.requested.clear();
    return run_stage(5,argv+5,&handoff);
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
