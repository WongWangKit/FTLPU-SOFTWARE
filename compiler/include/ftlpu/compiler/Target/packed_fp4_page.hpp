#pragma once
#include "ftlpu/software/runtime/stream_timing.hpp"
#include "ftlpu/system/icu.hpp"
#if __has_include("ftlpu/core/port_config.hpp")
#include "ftlpu/core/port_config.hpp"
#else
#include "ftlpu/rtl/config.hpp"
#endif
#include "ftlpu/software/runtime/sxm_timing.hpp"
#include "ftlpu/sxm/fifo_timing.hpp"
#include <algorithm>
#include <array>
#include <ostream>

namespace ftlpu::compiler::target {
// LPU32 WS output page. The FIFO transposes two byte planes together:
// one UE8M0 word fans out to all K lanes, once per output column.
// Runtime binding packing preserves every checkpoint byte and its precision.
struct PackedFp4Port {
    std::size_t firstSlice, bank, row;
};
struct PackedFp4Placement {
    Hemisphere side = Hemisphere::East;
    PackedFp4Port input{2,0,0};
    PackedFp4Port output{10,0,0};
    static constexpr unsigned weightSlice=4, scaleSlice=8;
};
inline std::size_t emitPackedFp4Page(std::ostream& ir, std::size_t blocks, bool compact, bool bindings=false,
        bool bf16=false, const PackedFp4Placement* region=nullptr) {
#if __has_include("ftlpu/core/port_config.hpp")
    throw std::invalid_argument("packed FP4 projection requires native MXM quantization lowering");
#else
    constexpr std::size_t width=32, lanes=hw::kLanesPerTile;
    const PackedFp4Placement location=region?*region:PackedFp4Placement{};
    const auto side=location.side;
    const auto mxmQueue=InstructionControlUnit::mxm_queue(side,0);
    std::size_t drain=0;
    if (hw::kPhysicalVectorBytes!=width || lanes!=8 || hw::kTileRows!=4)
        throw std::invalid_argument("packed FP4 projection requires LPU32 with four 8-lane tiles");
    if (!blocks || blocks>hw::kSramDepthRows/width) throw std::invalid_argument("projection page exceeds SRAM");
    if (!region || bindings) ir << "module {\n  func.func @main() {\n";
    if (bindings) {
        const auto binding = [&](const char* name, const char* role, const char* layout, const char* dtype,
                unsigned index, int rows, int cols, unsigned bytes, int slice, unsigned planes,
                unsigned depth, bool output=false) {
            ir << "    ftlpu.command.binding {access=\"" << (output ? "output" : "input")
               << "\", role=\"" << role << "\", name=\"" << name
               << "\", initializer=\"none\", initializer_config={}, ready_cycle=0:i64, index=" << index
               << ":i64, element_type=\"" << dtype << "\", shape=[" << rows << ',' << cols
               << "], bytes=" << rows*cols*bytes << ":i64, placement={kind=\"" << layout
               << "\", hemisphere=\"east\", bank=0:i64, base_row=0:i64, address_stride=1:i64, instruction_count="
               << depth << ":i64, slices=[";
            for (unsigned b=0;b<planes;++b) ir << (b?",":"") << slice+b;
            ir << "]}}\n";
        };
        binding("x","activation","fp16_pair_planar","bf16",0,1,width*blocks,2,location.input.firstSlice,2,blocks);
        binding("weight","weight","packed_e2m1_sxm_columns","i8",1,width,width/2*blocks,1,location.weightSlice,4,4*blocks);
        binding("scale","constant","ue8m0_sxm_columns","i8",2,width,blocks,1,location.scaleSlice,1,blocks);
        binding("result","result",bf16?"fp16_pair_planar":"fp32_quad_planar",bf16?"bf16":"f32",0,1,width,
                bf16?2:4,location.output.firstSlice,bf16?2:4,1,true);
    }
    auto read = [&](std::size_t slice,std::size_t stream,std::size_t cycle,std::size_t address,
                    std::size_t count=1,std::size_t interval=1,std::size_t stride=0,
                    std::size_t waves=1,std::size_t period=1,std::size_t waveStride=0,bool write=false,
                    std::size_t bank=0) {
        ir << "    ftlpu.command.mem {opcode = \"" << (write ? "write" : "read") << "\", cycle = " << cycle
           << " : i64, queue = " << InstructionControlUnit::mem_queue(side,slice,bank)
           << " : i64, address = " << address << " : i64, packed_stream = " << stream
           << " : i64, repeat_count = " << count << " : i64, repeat_interval = " << interval
           << " : i64, address_stride = " << stride << " : i64, wave_count = " << waves
           << " : i64, wave_interval = " << period << " : i64, wave_address_stride = " << waveStride << " : i64}\n";
    };
    auto mxm = [&](std::size_t cycle,std::size_t buffer,bool compute,bool param,std::size_t n) {
        ir << "    ftlpu.command.mxm {cycle = " << cycle << " : i64, queue = " << mxmQueue << " : i64, opcode = \""
           << (compute ? "compute" : "iw") << "\", weight_buffer = " << buffer
           << " : i64, weight_column = " << n/lanes << " : i64, ";
        if (!compute)
            ir << "weight_input_mode = \"packed_fp4_ue8m0\", weight_load_mode = \""
               << (param ? "block" : "vector") << "\", weight_stream_base = " << (param ? 1 : 0)
               << " : i64, weight_inner_column = " << n%lanes << " : i64, ";
        ir << "activation_stream_base = 8 : i64, output_stream_base = 0 : i64, "
              "data_format = \"bf16\", repeat_count = 1 : i64, repeat_interval = 1 : i64, "
              "accumulator_address = 0 : i64, accumulator_row_stride = 1 : i64, "
              "accumulator_destination = \"sram\", accumulator_clear = false}\n";
    };
    // Each MEM group injects forward at boundary g+1. Each unique IW needs
    // a run header, a template and a delta. Reserve a full shape payload.
    const auto latency = [](std::size_t slice, std::size_t destination) {
        return software::stream_timing::issue_latency(1+slice/hw::kMemSlicesPerGroup,destination);
    };
    const auto& ports=hw::config::kStreamTopology.mxm;
    constexpr auto window=hw::kIcuMacroDecodeWindowBits;
    constexpr auto fields=isa::MxmMacroWireLayout::kWsTemplateBits+6*32+2;
    constexpr auto slot=2+(fields+window-1)/window+
        hw::kIcuMacroImemRequestInitiationIntervalCycles+hw::kIcuFetchLatencyCycles;
    const auto rowInterval=2*slot;
    std::size_t start=0;
    if (compact) {
        const auto& sxm=hw::config::kStreamTopology.sxm;
        constexpr auto bytesPerTile=lanes/2;
        const auto capture=software::stream_timing::kMemToSxmLatency;
        // Four independent byte planes share one SR in successive clocks.
        // The upper four lanes are don't-care at the RTL quant port.
        for (std::size_t byte=0;byte<bytesPerTile;++byte) {
            const auto slice=location.weightSlice+byte;
            read(slice,16,capture-latency(slice,sxm.forward_input.column)+byte,0,
                 2,bytesPerTile,0,blocks*hw::kTileRows,lanes,1);
        }
        read(location.scaleSlice,17,capture-latency(location.scaleSlice,sxm.forward_input.column),0,width,1,0,blocks,width,1);
        ir << "    ftlpu.command.sxm {cycle = " << capture
           << " : i64, hemisphere = " << static_cast<unsigned>(side) << " : i64, opcode = \"transpose\", source_streams = [16,17],"
              " destination_streams = [32,33], permute_map = [";
        for (std::size_t i=0;i<width;++i) ir << (i?",":"") << i;
        ir << "], weight_layout = \"vector_columns\", repeat_count = " << blocks
           << " : i64, repeat_interval = " << width << " : i64}\n";
        for (std::size_t slice=0;slice<2;++slice) {
            const auto first=capture+software::sxm_timing::wide_tile::output_offset+sxm.reverse_output.column-slice/hw::kMemSlicesPerGroup;
            read(slice,32+slice,first,0,width*blocks,1,1,1,1,0,true);
            start=std::max(start,first+width*blocks+hw::kTileRows+slot);
        }
    }
    const auto groupPeriod=rowInterval*width+(compact?width:0);
    if (compact) {
        read(1,1,start,0,width,rowInterval,1,blocks,groupPeriod,width);
        read(0,0,start+slot,0,width,rowInterval,1,blocks,groupPeriod,width);
    } else {
        read(1,1,0,0,width*blocks,rowInterval,1);
        read(0,0,slot,0,width*blocks,rowInterval,1);
    }
    for (std::size_t group=0;group<blocks;++group) {
        for (std::size_t n=0;n<width;++n) {
            const auto cycle=start+group*groupPeriod+n*rowInterval;
            mxm(cycle+latency(1,ports.weight_input.column),n%2,false,true,0);
            mxm(cycle+slot+latency(0,ports.weight_input.column),group%2,false,false,n);
        }
        const auto cycle=start+(compact? group*groupPeriod+rowInterval*width : rowInterval*width*blocks+group*width)
                         +rtl::Config::dequant_stages+hw::kTileRows;
        const auto computeCycle=cycle+latency(2,ports.activation_input.column);
        for(std::size_t byte=0;byte<2;++byte) {
            const auto slice=location.input.firstSlice+byte;
            read(slice,8+byte,computeCycle-latency(slice,ports.activation_input.column),
                 location.input.row+group,1,1,0,1,1,0,false,location.input.bank);
        }
        mxm(computeCycle,group%2,true,false,0);
        if ((bindings || region) && group+1==blocks) {
            const auto exportCycle=computeCycle+width;
            ir << "    ftlpu.command.mxm {cycle=" << exportCycle
               << ":i64, queue=" << mxmQueue << ":i64, opcode=\"accumulator_read\", weight_buffer=0:i64, weight_column=0:i64,"
                  " activation_stream_base=8:i64, output_stream_base=4:i64, data_format=\"bf16\","
                  " repeat_count=1:i64, repeat_interval=1:i64, accumulator_address=0:i64,"
                  " accumulator_row_stride=1:i64, accumulator_destination=\"stream\", accumulator_clear=" << (region?"true":"false") << ","
                  " accumulator_output_format=\"" << (bf16?"bf16":"fp32") << "\"}\n";
            for (unsigned byte=0;byte<(bf16?2u:4u);++byte) {
                const auto slice=location.output.firstSlice+byte;
                const auto d=hw::kSystemStreamRegisterColumns-1-slice/hw::kMemSlicesPerGroup;
                read(slice,hw::kEastStreams+4+byte,exportCycle+d,location.output.row,1,1,0,1,1,0,true,location.output.bank);
                drain=std::max(drain,exportCycle+d+hw::kTileRows);
            }
        }
    }
    if (!region || bindings) ir << "    return\n  }\n}\n";
    if (!ir) throw std::runtime_error("cannot write Command IR");
    return drain;
#endif
}

} // namespace ftlpu::compiler::target
