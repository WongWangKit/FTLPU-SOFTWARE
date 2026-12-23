#pragma once
#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/software/runtime/operator_map.hpp"
#include "mlir/IR/BuiltinOps.h"
#include <filesystem>

namespace ftlpu::compiler::device {
struct Options {
  bool explicitBank,verifyIssues,commonBarrier,hasManifest,inputStationary;
};
struct Encoded {
  software::runtime::BinaryProgram program;
  bool containerWritten=false;
};
Encoded encode(mlir::ModuleOp,software::runtime::OperatorMap*,const std::filesystem::path&,Options);
}
