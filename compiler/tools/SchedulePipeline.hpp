#pragma once

#include "ftlpu/compiler/Transforms/passes.hpp"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/PassManager.h"

namespace ftlpu::compiler {

// Both CLI drivers, including replay, must verify the final physical schedule.
// No IR attribute or user-supplied filename can certify a schedule.
inline void finishSchedule(mlir::PassManager &pm, std::int64_t weightBank,
                           bool compress, bool emitCommands) {
    using Func = mlir::func::FuncOp;
    if (weightBank >= 0)
        pm.addNestedPass<Func>(create_assign_weight_bank_pass(weightBank));
    if (compress)
        pm.addNestedPass<Func>(create_compress_schedule_pass());
    pm.addNestedPass<Func>(create_verify_schedule_pass());
    if (emitCommands)
        pm.addNestedPass<Func>(create_lower_schedule_to_command_pass());
}

inline void scheduleStream(mlir::PassManager &pm, FfnScheduleStrategy ffn,
                           AttentionScheduleStrategy attention, bool timing, bool overlap) {
    pm.addNestedPass<mlir::func::FuncOp>(
        create_lower_stream_to_schedule_pass(ffn, attention, timing, overlap));
}

} // namespace ftlpu::compiler
