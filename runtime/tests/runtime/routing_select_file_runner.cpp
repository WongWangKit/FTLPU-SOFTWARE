// Isolated RCU command replay from device-produced FP32 score files.
#include "ftlpu/software/runtime/cmodel_runtime.hpp"
#include "ftlpu/software/runtime/routing_program.hpp"
#include "ftlpu/system/c2c_dma_system.hpp"
#include <fstream>
#include "simulation_options.hpp"
#include <iostream>

using namespace ftlpu;
namespace rt = ftlpu::software::runtime;
namespace fs = std::filesystem;

static RoutingTensorView view(RoutingElement format, unsigned rows, unsigned columns, unsigned first_slice) {
    RoutingTensorView result;
    result.element=format;
    result.rows=rows;
    result.columns=columns;
    result.feature_stride=rows;
    for (unsigned b=0;b<4;++b) result.planes[b]={0,first_slice+b,0,0};
    result.validate(hw::kSramDepthRows);
    return result;
}

static void transfer(TspSliceSystem& chip,const RoutingTensorView& view,const fs::path& path,bool input) {
    std::fstream file(path,std::ios::binary | (input?std::ios::in:std::ios::out|std::ios::trunc));
    if (!file) throw std::runtime_error("cannot open "+path.string());
    for (unsigned t=0;t<view.rows;++t) for (unsigned e=0;e<view.columns;++e) {
        unsigned lane=e%hw::kPhysicalVectorBytes;
        for(unsigned b=0;b<4;++b) {
            const auto plane=view.planes[b];
            auto address=view.row(t,e,b);
            if(input) {
                auto value=file.get();
                if(value<0) throw std::runtime_error("short input");
                chip.initialize_mem_sram_lane_byte(Hemisphere::East,plane.slice,plane.bank,lane/hw::kLanesPerTile,address,lane%hw::kLanesPerTile,value);
            } else {
                file.put(static_cast<char>(chip.read_mem_sram_lane_byte(Hemisphere::East,plane.slice,plane.bank,lane/hw::kLanesPerTile,address,lane%hw::kLanesPerTile)));
            }
        }
    }
    if (!file || (input && file.peek()!=std::char_traits<char>::eof())) throw std::runtime_error("invalid tensor file");
}

int main(int argc,char** argv) try {
    if (argc > 1 && std::string_view(argv[1]) == "--check-fast")
        throw std::invalid_argument("Fast incompatible with dynamic routing");
    auto options = ftlpu::software::runtime::test::parse_simulation_options(argc, argv);
    if (!options.path.empty())
        throw std::invalid_argument("online simulation requires a static execution path");
    if(argc!=7) throw std::invalid_argument("usage: routing_select_file_runner T E K choice.f32 raw.f32 output_directory");
    const unsigned t=std::stoul(argv[1]),e=std::stoul(argv[2]),k=std::stoul(argv[3]);
    RouteSelectDescriptor selection;
    selection.tokens=t;selection.experts=e;selection.k=k;
    selection.choice_scores=view(RoutingElement::F32,t,e,0);
    selection.raw_scores=view(RoutingElement::F32,t,e,4);
    selection.selected_ids=view(RoutingElement::U32,t,k,8);
    selection.selected_scores=view(RoutingElement::F32,t,k,12);
    rt::BinaryProgram program;
    rt::RoutingProgramBuilder builder(program);
    RouteVxmSelectSchedule schedule;
    for (unsigned i = 0; i < schedule.streams; ++i)
        schedule.score_planes[i] = {static_cast<unsigned>(Hemisphere::East), i, 1, 0};
    schedule.bundle_interval = 4;
    schedule.raw_offset = ((t + hw::kPhysicalVectorBytes - 1) / hw::kPhysicalVectorBytes) *
                          schedule.workspace_blocks(e);
    schedule = builder.pack_vxm_scores(selection, schedule, 20);
    builder.select_vxm(selection, schedule, 1);
    fs::path out=argv[6];fs::create_directories(out);
    rt::write_binary_program(program,out/"program.ftlpu");
    SystemHardwareConfiguration config;config.routing.enabled=true;
    auto system=std::make_unique<C2cDmaSystem>(Ddr4Config{},hw::config::kDmaFifoDepthVectors,config);
    rt::CModelRuntime runtime(*system);
    runtime.enable_execution_trace();
    transfer(system->chip(),selection.choice_scores,argv[4],true);
    transfer(system->chip(),selection.raw_scores,argv[5],true);
    runtime.load_timed(program);
    if(!runtime.run_until_complete(10000000)) throw std::runtime_error("routing SELECT timed out");
    transfer(system->chip(),selection.selected_ids,out/"ids.u32",false);
    transfer(system->chip(),selection.selected_scores,out/"selected.f32",false);
    runtime.write_execution_trace_csv(out/"runtime.pipeline.csv");
    return 0;
} catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
