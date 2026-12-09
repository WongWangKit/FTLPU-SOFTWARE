#include "ftlpu/compiler/Transforms/logical_kernel_graph.hpp"
#include <filesystem>
#include <iostream>
#include <stdexcept>
namespace fs = std::filesystem;
int main(int argc, char **argv) try {
  fs::path input, output, config, directory, savedPlan;
  bool emitKernel = false;
  bool emitPlan = false;
  bool requireResolved = false;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--emit-kernel") {emitKernel = true; continue;}
    if (arg == "--require-resolved-handoffs") {requireResolved = true; continue;}
    if (arg == "--emit-plan") {emitPlan = true; continue;}
    if (i + 1 == argc)
      throw std::runtime_error("missing option value");
    auto value = argv[++i];
    if (arg == "--input")
      input = value;
    else if (arg == "--output")
      output = value;
    else if (arg == "--target-config")
      config = value;
    else if (arg == "--input-plan")
      savedPlan = value;
    else if (arg == "--inputs-dir")
      directory = value;
    else
      throw std::runtime_error("unknown option " + arg);
  }
  if ((emitKernel && requireResolved) || input.empty() || output.empty() || (emitKernel && emitPlan) || (!savedPlan.empty() && (emitKernel || emitPlan)) ||
      (!emitKernel && !emitPlan && directory.empty()))
    throw std::runtime_error(
        "usage: ftlpu-graph-compile --input graph.json --output schedule.mlir "
        "[--inputs-dir dir | --emit-kernel | --emit-plan] [--target-config target.json] [--require-resolved-handoffs]");
  if (emitKernel) ftlpu::compiler::import_logical_kernel_graph(input, output);
  else if (emitPlan) ftlpu::compiler::plan_logical_kernel_graph(input, output, config,requireResolved);
  else ftlpu::compiler::compile_logical_kernel_graph(input, output, config, directory,savedPlan,requireResolved);
  return 0;
} catch (const std::exception &e) {
  std::cerr << "ftlpu-graph-compile: " << e.what() << "\n";
  return 1;
}
