# MLIR Compiler Build

[English](mlir_build.md) | [简体中文](mlir_build.zh-CN.md)

The compiler reads FTLPU Kernel IR through the C++ MLIR API. Initialize the pinned LLVM/MLIR submodule before building.

```powershell
git submodule update --init --recursive third_party/llvm-project
```

Build MLIR, then configure FTLPU with its package directory:

```powershell
cmake -S third_party/llvm-project/llvm -B build-mlir-vs2026 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DLLVM_ENABLE_PROJECTS=mlir -DLLVM_TARGETS_TO_BUILD=Native `
  -DLLVM_ENABLE_RTTI=ON -DLLVM_ENABLE_EH=ON `
  -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF
cmake --build build-mlir-vs2026 --target `
  MLIRIR MLIRParser MLIRPass MLIRFuncDialect MLIRSupport `
  MLIRQuantDialect MLIRShapeDialect MLIRSparseTensorDialect `
  MLIRTensorDialect MLIRAffineDialect MLIRMemRefDialect `
  MLIRMemOpInterfaces MLIRMemorySlotInterfaces MLIRArithUtils `
  MLIRComplexDialect MLIRDestinationStyleOpInterface `
  MLIRParallelCombiningOpInterface MLIRRuntimeVerifiableOpInterface `
  MLIRValueBoundsOpInterface -j 8
cmake -S . -B build-ftlpu-vs2026 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DFTLPU_MLIR_DIR="$PWD/build-mlir-vs2026/lib/cmake/mlir"
cmake --build build-ftlpu-vs2026 --target ftlpu_opt -j 8
ctest --test-dir build-ftlpu-vs2026 --output-on-failure `
  -R kernel_matmul_320_to_ftlpu_kernel_mlir_test
```

The pinned LLVM revision fails in `mlir-tblgen` with VS2019 19.29. Use Visual
Studio 2026, or a current VS2022 toolset with MSVC 19.36 or newer. Run these
commands from a VS2026 developer command prompt; Ninja avoids CMake generator
version coupling to the Visual Studio IDE.

The default pipeline is `ftlpu-verify-kernel`. See the [frontend guide](../../tools/README.frontend.md).
