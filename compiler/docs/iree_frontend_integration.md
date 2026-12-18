# IREE Reference Integration Plan

[English](iree_frontend_integration.md) | [简体中文](iree_frontend_integration.zh-CN.md)

This repository tracks IREE as a git submodule instead of copying selected
source files by hand. IREE is a large MLIR-based compiler/runtime project, and
the parts useful for FTLPU are its compiler architecture patterns and reference
lowering path.

FTLPU uses `ftlpu.kernel` as its frontend boundary. IREE is optional for comparison.

## What To Reuse

The useful IREE-side concepts are:

- Input conversion from frontend MLIR dialects.
- Common tensor program IR before hardware lowering.
- Flow-style workload partitioning.
- Stream-style placement and scheduling ideas.
- The plugin pattern for adding an out-of-tree target backend.

The primary FTLPU compiler path should be:

```text
model / frontend graph
  -> graph.json
  -> FTLPU Kernel IR
  -> FTLPU Plan IR
  -> FTLPU tensor IR
  -> FTLPU stream IR
  -> FTLPU schedule IR
  -> FTLPU command IR
  -> .ftlpu binary
  -> CModel runtime
```

Use `ftlpu-graph-compile --emit-kernel` to emit Kernel MLIR and `ftlpu-compile --input-stage kernel` to read it. IREE staging files need a separate conversion before this step.

## Why A Submodule

Do not manually copy the whole IREE source tree into `FTLPU-SOFTWARE`:

- IREE is a full compiler and runtime stack with many targets.
- It carries a large LLVM/MLIR dependency surface.
- Its import tools are intentionally separate from the core compiler tree.
- FTLPU only needs the frontend-to-common-IR path now.

The submodule keeps upstream history and makes it easy to update or inspect the
full compiler tree while still letting the default FTLPU build ignore IREE until
LLVM/MLIR and other dependencies are wired into an optional compiler build.

## Repository Pieces

The current repository now includes:

```text
compiler/tools/ftlpu-iree-import.py
compiler/examples/iree_frontend/simple_kernel.mlir
third_party/iree
```

`compiler/tools/ftlpu-iree-import.py` is the first reference adapter. It can:

- accept already-imported TOSA/Linalg MLIR;
- invoke IREE's `iree-import-onnx` tool for ONNX protobuf inputs;
- copy TOSA/Linalg MLIR into the reference staging format;
- optionally invoke an installed `iree-compile` to lower to an IREE stage;
- generate a command in dry-run mode for environments without IREE installed.

For ONNX, install an IREE compiler package with ONNX support, then import:

```powershell
python compiler/tools/ftlpu-iree-import.py `
  --input model.onnx `
  --output build/model.mlir `
  --input-format onnx `
  --mode import-onnx `
  --onnx-opset-version 17
```

To continue directly into an IREE stage:

```powershell
python compiler/tools/ftlpu-iree-import.py `
  --input model.onnx `
  --output build/model.flow.mlir `
  --input-format onnx `
  --mode iree-compile `
  --iree-stage flow `
  --onnx-opset-version 17
```

## IREE Source Areas To Study

The IREE areas most relevant to FTLPU are:

- `compiler/src/iree/compiler/InputConversion`
- `compiler/src/iree/compiler/Dialect/Flow`
- `compiler/src/iree/compiler/Dialect/Stream`
- `compiler/src/iree/compiler/Pipelines`
- `compiler/plugins/input`
- `compiler/plugins/target`

The LPU backend should mirror this split: input normalization, common tensor
IR, stream/schedule IR, and target-specific binary emission.
