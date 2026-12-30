// Exercise the physical WS parameter and packed-quant ports on checkpoint
// bytes. SRAM initialization is fixture setup; the raw MEM and MXM queues
// below perform every device read, parameter load and weight-buffer write.
#include "ftlpu/software/runtime/cmodel_runtime.hpp"
#include "ftlpu/software/runtime/icu_program.hpp"
#include "ftlpu/software/runtime/c2c_weight_pager.hpp"
#include "ftlpu/compiler/Target/packed_fp4_page.hpp"
#include "ftlpu/system/c2c_dma_system.hpp"
#include "simulation_options.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string_view>

namespace fs = std::filesystem;
using namespace ftlpu;
namespace rt = software::runtime;
using rt::test::ReportOptions;
using rt::test::HostClock;

// Both fixture layouts run a timed program directly. Only the compact
// layout schedules an external page before program load.
static HostClock::time_point begin_projection(const ReportOptions& options, C2cDmaSystem& system,
                                             rt::CModelRuntime& runtime, const rt::BinaryProgram& program) {
    if (options.fast) rt::require_fast_compatible(program);
    if (options.path.empty()) runtime.enable_execution_trace();
    else {
        runtime.enable_online_stats();
        system.chip().start_unit_activity();
        system.chip().enable_host_profile(options.profile);
    }
    return HostClock::now();
}

static void finish_projection(const ReportOptions& options, C2cDmaSystem& system,
                              rt::CModelRuntime& runtime, const rt::BinaryProgram& program,
                              const fs::path& out, HostClock::time_point start, std::size_t ingress) {
    if (options.path.empty()) {
        runtime.write_execution_trace_csv(out/"runtime.pipeline.csv");
        return;
    }
    rt::ModelSessionStats stats;
    stats.c2c_ingress_cycles = ingress;
    stats.main_physical_cycles = runtime.physical_cycles() - ingress;
    stats.main_logical_cycles = runtime.logical_cycles();
    const auto& load = runtime.program_load_statistics();
    stats.instruction_load_cycles = load.all_images_committed.value() - load.request_accepted.value();
    stats.instruction_startup_cycles = load.program_start.value() - load.request_accepted.value();
    stats.online.mark_input(0);
    stats.online.add_launch(ingress, stats.main_physical_cycles, runtime.compute_counters(), program.hardware);
    system.chip().mark_output_ready();
    rt::test::write_report(options, stats, program.hardware, system, system.chip().ready_activity(),
                           false, {}, HostClock::now() - start, {}, {});
}

static std::vector<std::uint8_t> bytes(const fs::path& file) {
    std::ifstream src(file,std::ios::binary);
    if (!src) throw std::runtime_error("cannot open "+file.string());
    return {std::istreambuf_iterator<char>(src),std::istreambuf_iterator<char>()};
}

constexpr std::size_t width=32, groups=2, lanes=hw::kLanesPerTile;
constexpr auto side=Hemisphere::East;

static void emit_fixture(const fs::path& path, std::size_t blocks=groups, bool compact=false) {
    std::ofstream out(path);
    ftlpu::compiler::target::emitPackedFp4Page(out,blocks,compact);
}

// The store contains exactly 16 E2M1 bytes and one UE8M0 byte per N/K32.
// Interleave columns for a single SXM transpose. Only the device expands
// the scale over K lanes; all seven DDR planes contain distinct input bytes.
static void compact_projection(const std::vector<std::uint8_t>& q,
        const std::vector<std::uint8_t>& scales,const std::vector<std::uint8_t>& x,
        std::size_t k,std::size_t first,const fs::path& out,const fs::path& image, const ReportOptions& options) {
    const auto blocks=x.size()/(2*width);
    if(!k || k%width || q.size()%(k/2) || scales.size()!=q.size()/16 ||
       !blocks || blocks>k/width || blocks>hw::kSramDepthRows/width || x.size()!=2*width*blocks ||
       first%width || first>q.size()/(k/2) || width>q.size()/(k/2)-first)
        throw std::invalid_argument("invalid packed projection tile or activation extent");
    fs::create_directories(out);
    auto system=std::make_unique<C2cDmaSystem>();
    if (options.fast) system->chip().enable_fast_timing();
    const auto program=rt::read_binary_program(image);
    rt::C2cWeightPage page;
    std::uint64_t address=0x10000000;
    auto add=[&](std::size_t slice,std::size_t count,auto byteAt) {
        page.segments.push_back({side,static_cast<std::uint16_t>(slice),0,0,0,address,
                                 static_cast<std::uint32_t>(count)});
        for(std::size_t row=0;row<count;++row) {
            C2cVector v{};
            for(std::size_t lane=0;lane<width;++lane)
                v.payload[lane/lanes][lane%lanes]=byteAt(row,lane);
            system->ddr4().initialize_vector(address,v);
            address+=width;
        }
    };
    for(std::size_t byte=0;byte<lanes/2;++byte)
        add(4+byte,blocks*hw::kTileRows,[&](auto row,auto col) {
            return q[(first+col)*(k/2)+row*(lanes/2)+byte]; });
    add(8,blocks,[&](auto g,auto col) {return scales[(first+col)*(k/width)+g];});
    for(std::size_t byte=0;byte<2;++byte)
        add(2+byte,blocks,[&](auto g,auto lane) {return x[(g*width+lane)*2+byte];});
    rt::C2cWeightPager pager(*system);
    rt::CModelRuntime runtime(*system);
    const auto start = begin_projection(options, *system, runtime, program);
    pager.enqueue(page);
    const auto& transfer=pager.last_enqueued_program();
    const auto ingressDir=out/"actual.pre_execution";
    fs::create_directories(ingressDir);
    rt::write_binary_program(transfer,ingressDir/"pre_execution_0.ftlpu");
    if (options.path.empty()) runtime.begin_external_execution_trace_segment(transfer,0,false);
    std::size_t elapsed=0;
    while(!(pager.ready() && system->can_load_program())) {
        if(elapsed>pager.stats().vectors*128+4096) throw std::runtime_error("packed page DMA timed out");
        pager.tick();
        if (options.path.empty()) runtime.sample_external_execution_trace_cycle(elapsed);
        ++elapsed;
    }
    const auto payload=pager.stats().bytes;
    pager.retire();
    if (options.path.empty()) runtime.configure_execution_trace_segment(elapsed,true);
    runtime.load_timed(program);
    try {
        if(!runtime.run_until_complete(2000000)) throw std::runtime_error("packed projection timed out");
    } catch(...) {
        if (options.path.empty()) runtime.write_execution_trace_csv(out/"failed.pipeline.csv");
        throw;
    }
    finish_projection(options, *system, runtime, program, out, start, elapsed);
    std::ofstream timing(out/"cycles.txt");
    timing<<elapsed<<' '<<runtime.physical_cycles()-elapsed<<' '<<runtime.logical_cycles()<<' '<<payload<<'\n';
    if (!timing) throw std::runtime_error("cannot save completion time");
    if (options.fast) return;
    std::ofstream dot(out/"accumulator.f32",std::ios::binary);
    for(std::size_t n=0;n<width;++n) {
        const auto& row = system->chip().mxm_unit(0).core().accumulator(n / lanes).memory(0);
        const float value = std::bit_cast<float>(row.at(n % lanes));
        dot.write(reinterpret_cast<const char*>(&value),sizeof value);
    }
    if(!dot || !timing) throw std::runtime_error("cannot save packed projection results");
}

#include "packed_fp4_expert_file_runner.hpp"

int main(int argc,char** argv) try {
    if (rt::test::check_fast_only(argc, argv)) return 0;
    auto options = rt::test::parse_simulation_options(argc, argv);
    if (!options.path.empty() && argc > 1 && std::string_view(argv[1]).starts_with("--")
        && std::string_view(argv[1]) != "--compact")
        throw std::invalid_argument("statistics require a static projection");
    if(argc>1 && std::string_view(argv[1])=="--run-expert")
        return expert_fixture::command(argc,argv);
    if(argc==4 && std::string_view(argv[1])=="--emit-compact") {
        emit_fixture(argv[2],std::stoul(argv[3]),true);return 0;
    }
    if(argc==9 && std::string_view(argv[1])=="--compact") {
        compact_projection(bytes(argv[2]),bytes(argv[3]),bytes(argv[5]),std::stoul(argv[4]),
                           std::stoul(argv[6]),argv[7],argv[8],options);return 0;
    }
    if (argc==3 && std::string_view(argv[1])=="--emit-command") { emit_fixture(argv[2]); return 0; }
    if(argc!=7) throw std::invalid_argument("usage: packed_fp4_weight_file_runner packed.bin scales.bin K activation64.bf16 output_directory compiled.ftlpu");
    static_assert(lanes%2==0);
    if(hw::kPhysicalVectorBytes!=width) throw std::invalid_argument("this fixture requires LPU32");
    const std::size_t k=std::stoul(argv[3]);
    const auto q=bytes(argv[1]),scales=bytes(argv[2]);
    if(k<groups*width || k%width || q.size()%(k/2) || q.size()/(k/2)<width ||
       scales.size()!=(q.size()/(k/2))*(k/width)) throw std::invalid_argument("E2M1/UE8M0 tensor shapes");
    const auto activation=bytes(argv[4]);
    if(activation.size()!=2*groups*width) throw std::invalid_argument("expected BF16 activation with 64 features");
    const fs::path out=argv[5];
    fs::create_directories(out);
    auto system=std::make_unique<C2cDmaSystem>();
    auto& chip=system->chip();
    if (options.fast) chip.enable_fast_timing();
    for(std::size_t g=0;g<groups;++g) for(std::size_t n=0;n<width;++n) {
        const auto row=g*width+n;
        for(std::size_t t=0;t<hw::kTileRows;++t) {
            for(std::size_t lane=0;lane<lanes;++lane)
                chip.initialize_mem_sram_lane_byte(side,1,0,t,row,lane,scales[n*(k/width)+g]);
            for(std::size_t p=0;p<lanes/2;++p)
                chip.initialize_mem_sram_lane_byte(side,0,0,t,row,p,q[n*(k/2)+(g*width+t*lanes)/2+p]);
        }
    }
    for(std::size_t g=0;g<groups;++g) {
        for(std::size_t b=0;b<2;++b) {
            for(std::size_t i=0;i<width;++i)
                chip.initialize_mem_sram_lane_byte(side,2+b,0,i/lanes,g,i%lanes,activation[(g*width+i)*2+b]);
        }
    }
    const auto executable=rt::read_binary_program(fs::path(argv[6]));
    rt::CModelRuntime runtime(*system);
    const auto start = begin_projection(options, *system, runtime, executable);
    runtime.load_timed(executable);
    try {
        if(!runtime.run_until_complete(1000000)) throw std::runtime_error("packed FP4 queues failed to drain");
    } catch (...) {
        if (options.path.empty()) runtime.write_execution_trace_csv(out/"failed.pipeline.csv");
        throw;
    }
    finish_projection(options, *system, runtime, executable, out, start, 0);
    if (options.fast) return 0;
    std::ofstream timing(out/"cycles.txt");
    timing << runtime.physical_cycles() << ' ' << runtime.logical_cycles() << '\n';
    if (!timing) throw std::runtime_error("cannot save completion time");
    // NMX2 has no readable weight cells. Compare the FP32 accumulator
    // through the native bank interface after the issued computation.
    std::ofstream dot(out/"accumulator.f32",std::ios::binary);
    for(std::size_t col=0;col<width;++col) {
        const auto& row = chip.mxm_unit(0).core().accumulator(col / lanes).memory(0);
        const float value = std::bit_cast<float>(row.at(col % lanes));
        dot.write(reinterpret_cast<const char*>(&value),sizeof(value));
    }
    if(!dot) throw std::runtime_error("cannot save FP32 accumulator diagnostics");
    std::cout<<"packed weight buffers exported: N32 K64 source_K="<<k<<"\n";
    return 0;
} catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
