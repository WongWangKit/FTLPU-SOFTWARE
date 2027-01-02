# FTLPU-SOFTWARE

See [Fast simulation](runtime/docs/fast_compatibility.zh-CN.md) for static program checks, usage and Full comparisons. The [Fast development report (Chinese)](runtime/docs/fast_report.zh-CN.md) covers P0–P10, usage, scope and all 40 benchmarks.

[English](README.md) | [简体中文](README.zh-CN.md)

Software stack for the FTLPU project.

This repository is intended to host the compiler, low-level IR, binary format,
and runtime code that drives the FTLPU CModel and later hardware targets.

## Model Test Entry Point

Use [tools/run_model_tests.py](tools/run_model_tests.py) to inspect coverage,
check the environment, and run existing numerical CModel tests:

```powershell
python tools/run_model_tests.py list
python tools/run_model_tests.py doctor --model qwen2_5_1_5b
python tools/run_model_tests.py run --model minicpm4_0_5b --suite official --download --build
python tools/run_model_tests.py run --model glm_edge_1_5b --suite official --download --build
```

`--build` requires a configured CMake build and the pinned MLIR toolchain;
see [MLIR build instructions](compiler/docs/mlir_build.md) for first-time setup.
The runner supports synthetic prefill, selected official checkpoints, Qwen2.5
decode, and compile-only tests. It records scope, numerical status, phase logs,
and actual runtime pipelines in fixed result directories. Qwen3.5 coverage is
its linear-attention layer only. These are decoder-layer tests, not complete
multi-layer text generation. See the [Chinese quickstart and coverage table](docs/model_test_quickstart.zh-CN.md)
for commands, checkpoint access, artifacts, exit codes, and troubleshooting.

GLM dense/Flash attention comparisons now use the same entry with
`--suite attention-prefill` or `--suite attention-decode --batches 1 32`.
The primary run exports required results, persistent states and invocation
handoffs only; intermediate validation outputs are in a separate `diagnostic/`
execution. See [output contracts](docs/model_test_output_contract.zh-CN.md).

## Current Focus

The first target is the CModel ICU boundary in `FTLPU-CMODEL`:

```text
network model -> MLIR-style lowering -> ftlpu.icu timeline
  -> .ftlpu binary -> runtime -> CModel InstructionControlUnit
```

The initial code provides a reusable path for:

```text
hand-written LPU IR -> .ftlpu binary -> runtime parser
  -> CModel InstructionControlUnit queues -> clock dispatch
```

`IcuProgram` records scheduled MEM, MXM, and VXM events, converts idle cycle
gaps into ICU NOPs, and can be serialized into the first `.ftlpu` binary queue
format.

See [runtime/docs/low_level_ir_runtime_design.md](runtime/docs/low_level_ir_runtime_design.md)
for the proposed low-level IR, binary format, and runtime design.

See [runtime/examples/simple_dispatch.lpuir](runtime/examples/simple_dispatch.lpuir) for the
current hand-written LPU IR syntax used by the runtime test.

## Compiler Direction

```text
ExportedProgram (FX dataflow + ATen operators)
  -> import_exported_program -> Kernel IR
  -> Plan -> Tensor -> Stream -> Schedule -> Command -> .ftlpu
```

Use [export_model](compiler/tools/ftlpu_frontend/pipeline.py) for Hugging Face
configs, PyTorch modules, exported programs and trusted PT2 files. All four
use [one FX importer](compiler/tools/ftlpu_frontend/importer.py). Extend the
[operator registry](compiler/tools/ftlpu_frontend/ops.py) and pattern matchers
there. Handwritten fixtures join at Kernel IR. Fixed device ABIs also pass
through Stream, Schedule and Command. Triton kernels enter selection through TTIR. A miss uses the common
Kernel lowering. Keep multidimensional tiling, affine address analysis and
paging in the compiler. Do not restore hardware 3D Loop encoders or CLI paths.

The compiler accepts Kernel IR by default. The native compiler selects NMX2
and NVX3 for supported projections and FFNs. See the
[frontend guide](tools/README.frontend.md) for direct Kernel generators,
the PyTorch archive format and the supported graph subset.

Verify an input with the following command from the repository root.

```powershell
build/compiler/ftlpu_opt --pipeline ftlpu-verify-kernel `
  --input compiler/examples/iree_frontend/simple_kernel.mlir `
  --output build/simple.kernel.mlir
```

[IREE](third_party/iree) is retained for comparisons. Its imported MLIR needs
a corresponding lowering to Kernel IR before compilation.

Current ONNX comparison tests go through IREE's ONNX importer first:

```powershell
python compiler/tools/ftlpu-iree-import.py `
  --input model.onnx `
  --output build/model.mlir `
  --input-format onnx `
  --mode import-onnx `
  --onnx-opset-version 17
```

## Pipeline Waveform Viewer

Open runtime `*.runtime.csv` traces in the interactive Canvas viewer:

[tools/pipeline_viewer/index.html](tools/pipeline_viewer/index.html)

It supports timeline zoom and pan, functional-unit filters, event inspection,
overview navigation, and A/B cycle measurement cursors. See
[tools/pipeline_viewer/README.md](tools/pipeline_viewer/README.md) for usage.

## Build

MEM/SXM use raw Macro streams. MXM/VXM use native NMX2/NVX3 images. See the [current ICU ISA](compiler/docs/icu_macro_isa.md) and
[Macro frontend guide](docs/macro_frontend_physical_model.zh-CN.md).

By default CMake expects `FTLPU-CMODEL` to sit next to this repository:

```powershell
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

If the CModel is elsewhere:

```powershell
cmake -S . -B build -DFTLPU_CMODEL_DIR=E:/path/to/FTLPU-CMODEL
```

Both projects read the same physical target file, defaulting to
`../FTLPU-CMODEL/config/ftlpu-lpu32.json`. CMake validates it and generates the
compile-time CModel/runtime ABI constants; compiler tools also accept that exact
file through `--target-config`. To select another compatible target, configure
both repositories with the same `-DFTLPU_HARDWARE_CONFIG=E:/path/to/target.json`.
See the [JSON hardware configuration guide](../FTLPU-CMODEL/docs/hardware_configuration.zh-CN.md)
for the schema, field derivations, commands, and validation constraints.

For resizing the MEM/SR topology and validating a matching compiler/runtime
build, see [MEM slice configuration and acceptance](docs/mem_slice_configuration.zh-CN.md).
