#pragma once

#include "ftlpu/software/runtime/model_package.hpp"
#include <string>

namespace ftlpu::software::runtime {

// Static eligibility only. Runtime still enforces all hardware hazards.
void require_fast_compatible(const BinaryProgram& program,
                             const std::string& location = "program");
void require_fast_compatible(const ModelPackage& package);

} // namespace ftlpu::software::runtime
