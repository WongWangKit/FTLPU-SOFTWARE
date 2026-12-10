# FTLPU-SOFTWARE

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

The compiler direction is:

```text
ONNX / PyTorch / TensorFlow
  -> StableHLO as the frontend common IR
  -> FTLPU kernel IR
  -> FTLPU tensor IR
  -> FTLPU stream IR
  -> FTLPU schedule IR
  -> .ftlpu binary
```

StableHLO is the primary frontend/common model IR boundary. IREE is kept as a
reference compiler framework and comparison tool for Flow, Stream, pass
pipelines, and backend plugin structure.

See [compiler/docs/compiler_architecture.md](compiler/docs/compiler_architecture.md),
[runtime/docs/model_package.md](runtime/docs/model_package.md),
[compiler/docs/qwen_kv_cache.md](compiler/docs/qwen_kv_cache.md),
[compiler/docs/iree_frontend_integration.md](compiler/docs/iree_frontend_integration.md), and
[compiler/examples/iree_frontend/simple_stablehlo.mlir](compiler/examples/iree_frontend/simple_stablehlo.mlir).

The repository also tracks IREE as a git submodule under
[third_party/iree](third_party/iree). We use it as an inspectable upstream
reference while developing the FTLPU/LPU backend.

Example:

```powershell
python compiler/tools/ftlpu-iree-import.py `
  --input compiler/examples/iree_frontend/simple_stablehlo.mlir `
  --output build/simple_stablehlo.common.mlir `
  --input-format stablehlo
```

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

MEM/MXM/SXM execute packed Macro streams; VXM uses single-word sequential
configurations. See the [current ICU ISA](compiler/docs/icu_macro_isa.md) and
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
For LPU-MINI, use the shared [single-hemisphere, eight-lane target](../FTLPU-CMODEL/config/ftlpu-lpu-mini.json).
See the [JSON hardware configuration guide](../FTLPU-CMODEL/docs/hardware_configuration.zh-CN.md)
for the schema, field derivations, commands, and validation constraints.

For resizing the MEM/SR topology and validating a matching compiler/runtime
build, see [MEM slice configuration and acceptance](docs/mem_slice_configuration.zh-CN.md).
