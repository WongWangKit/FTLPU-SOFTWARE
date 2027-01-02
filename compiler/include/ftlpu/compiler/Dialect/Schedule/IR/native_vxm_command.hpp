#pragma once
#include "ftlpu/compiler/Dialect/Schedule/IR/schedule_dialect.hpp"
#include "ftlpu/vxm/program.hpp"

namespace ftlpu::compiler::schedule {
// Schedule owns binding and validation. Command serializes this same
// immutable frame without selecting routes or changing the issue time.
inline VxmCommand native_vxm_command(NativeVxmFramesOp op)
{
    auto local = op.getLocalWords();
    auto immediate = op.getImmediateBits();
    const auto mask = op.getImmediateMask();
    if (op.getGlobalWord() > UINT16_MAX || op.getActiveMask() > UINT8_MAX ||
        mask > UINT8_MAX || local.size() != 8 || (immediate && immediate->size() != 8) ||
        (mask && !immediate))
        throw std::invalid_argument("invalid native VXM resident configuration");
    VxmCommand command;
    auto& config = command.resident.config;
    config.global = rtl::VxmGlobalConfig::decode(static_cast<uint16_t>(op.getGlobalWord()));
    for (unsigned q = 0; q < 8; ++q) {
        if (static_cast<uint32_t>(local[q]) > UINT8_MAX)
            throw std::invalid_argument("native VXM local word exceeds one byte");
        config.active[q] = (op.getActiveMask() >> q) & 1;
        config.words[q] = static_cast<uint8_t>(local[q]);
        if ((mask >> q) & 1) command.immediate[q] = static_cast<uint32_t>((*immediate)[q]);
    }
    auto repeat = op->getAttrOfType<mlir::IntegerAttr>("resident_count");
    auto spacing = op->getAttrOfType<mlir::IntegerAttr>("resident_interval");
    if (repeat || spacing || op->hasAttr("accumulate") || op->hasAttr("output_each")) {
        const bool reduce = op->hasAttrOfType<mlir::UnitAttr>("accumulate");
        const bool stream = op->hasAttrOfType<mlir::UnitAttr>("output_each");
        if (!repeat || !spacing || repeat.getInt()<1 || repeat.getInt()>1023 ||
            spacing.getInt()<1 || spacing.getInt()>255 || reduce == stream)
            throw std::invalid_argument("invalid resident VXM repeat domain");
        command.resident.count = repeat.getInt();
        command.resident.interval = spacing.getInt();
        command.resident.accumulate = reduce;
        command.resident.output_each = stream;
    }
    if (op->hasAttr("ftlpu.group_program")) {
        auto attr=op->getAttrOfType<mlir::DenseI32ArrayAttr>("ftlpu.group_program");
        if (!attr || op->hasAttr("ftlpu.column_program") || op.getFrames()!=1 || op.getGlobalWord() || op.getActiveMask() ||
            mask || !command.resident.output_each || !immediate ||
            llvm::any_of(local,[](auto x){return x!=0;}) ||
            llvm::any_of(*immediate,[](auto x){return x!=0;}))
            throw std::invalid_argument("invalid VXM group domain");
        auto a=attr.asArrayRef();
        auto decoded=decode_vxm_program_image(std::vector<uint32_t>(a.begin(),a.end()));
        if (decoded.second!=1 || decoded.first.runs.size()!=1)
            throw std::invalid_argument("expected one group program");
        auto &run=decoded.first.runs.front();
        if (run.start || run.per_token || !run.command.groups || !run.command.groups->wave ||
            run.command.resident.count!=command.resident.count ||
            run.command.resident.interval!=command.resident.interval ||
            op.getFrameInterval()<=VxmGroupTiming::last(*run.command.groups,
                command.resident.count,command.resident.interval)+hw::kTileRows)
            throw std::invalid_argument("inconsistent NVX3 drain");
        command=run.command;
    }
    if (op->hasAttr("ftlpu.column_program"))
        throw std::invalid_argument("unplaced NVX3 schedule candidate");
    validate_vxm_command(command);
    return command;
}
} // namespace ftlpu::compiler::schedule
