#pragma once

#include "ftlpu/software/runtime/binary.hpp"
#include "mlir/IR/BuiltinOps.h"
#include <optional>

namespace ftlpu::compiler::target {

// Return nullopt for graphs that require the regular graph lowering pipeline.
std::optional<software::runtime::BinaryProgram>
lower_standalone_projection(mlir::ModuleOp module, std::uint32_t weight_bank);

} // namespace ftlpu::compiler::target
