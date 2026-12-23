#pragma once

#include "ftlpu/compiler/Dialect/Schedule/IR/schedule_dialect.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/vxm/program.hpp"
#include "ftlpu/compiler/Native/resident_vector_timing.hpp"
#include "mlir/IR/Builders.h"
#include <algorithm>
#include <cstdint>

namespace ftlpu::compiler::schedule {

// A resident command retires after the last result drains. A shared LUT
// request from the second hemisphere follows the first by one tick.
using native::ResidentVectorTiming;

inline ResidentVectorTiming residentVectorTiming(const target::LPUTargetModel &target,
    int64_t rows, int64_t length, bool wide, bool multiply, bool sharedLut)
{
    const int64_t input=target.streams().system_register_columns+target.throughput().tile_rows+2;
    return native::resident_vector_timing(input,target.throughput().tile_rows,rows,
        length,wide,multiply,sharedLut,sharedLut);
}

inline void emitResidentDomain(mlir::OpBuilder& r, mlir::Location loc,
    const VxmCommand& command, int64_t columns, int64_t frame, int64_t cycle=0)
{
    validate_vxm_command(command);
    const auto &resident=command.resident;
    const auto &cfg=resident.config;
    mlir::OperationState state(loc,NativeVxmFramesOp::getOperationName());
    auto field=[&](llvm::StringRef name,int64_t n){state.addAttribute(name,r.getI64IntegerAttr(n));};
    field("cycle",cycle); field("frames",columns); field("frame_interval",frame);
    field("resident_count",resident.count); field("resident_interval",resident.interval);
    state.addAttribute(resident.accumulate?"accumulate":"output_each",r.getUnitAttr());
    field("global_word",cfg.global.encode());
    llvm::SmallVector<int32_t> words,immediates;
    unsigned mask=0,active=0;
    for(unsigned q=0;q<8;++q) {
        words.push_back(cfg.words[q]);
        immediates.push_back(command.immediate[q].value_or(0));
        if(command.immediate[q]) mask|=1u<<q;
        if(cfg.active[q]) active|=1u<<q;
    }
    field("active_mask",active); field("immediate_mask",mask);
    state.addAttribute("immediate_bits",r.getDenseI32ArrayAttr(immediates));
    state.addAttribute("local_words",r.getDenseI32ArrayAttr(words));
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
    if (command.columns) {
        VxmProgram image;
        image.runs.push_back({0,command,false});
        const auto encoded=encode_vxm_program_image(image);
        state.addAttribute("ftlpu.column_program",r.getDenseI32ArrayAttr(
            llvm::SmallVector<int32_t>(encoded.begin(),encoded.end())));
    }
#endif
    r.create(state);
}

} // namespace ftlpu::compiler::schedule
