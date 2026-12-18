#pragma once

#include "ftlpu/software/runtime/binary.hpp"

#include "mlir/IR/BuiltinOps.h"

#include <stdexcept>
#include <string>

namespace ftlpu::compiler::target {
void emit_native_state_readback(software::runtime::BinaryProgram &program);

// A capacity failure is distinct from malformed commands or an unsafe
// schedule. Only an eligible MXM instruction-depth overflow may ask the
// compiler to retry the original high-level graph with a smaller program.
class IcuImemCapacityError : public std::runtime_error {
public:
    IcuImemCapacityError(const std::string& message, bool serialWeightRetry,
        std::size_t maxCycle)
        : std::runtime_error(message), serial_weight_retry_eligible(serialWeightRetry),
          max_cycle(maxCycle) {}
    bool serial_weight_retry_eligible;
    std::size_t max_cycle;
};

software::runtime::BinaryProgram translate_command_module(mlir::ModuleOp module);

} // namespace ftlpu::compiler::target
