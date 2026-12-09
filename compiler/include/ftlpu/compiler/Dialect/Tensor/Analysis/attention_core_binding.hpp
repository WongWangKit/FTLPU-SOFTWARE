#pragma once

#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "mlir/IR/Builders.h"

namespace ftlpu::compiler::tensor {
// The caller supplies the verified symbolic workspace for either target strategy.
mlir::FailureOr<mlir::DictionaryAttr> bindAttentionCoreMemory(
    mlir::OpBuilder &builder, mlir::DictionaryAttr config,
    const target::LPUTargetModel &target, mlir::DictionaryAttr selectedResources);
} // namespace ftlpu::compiler::tensor
