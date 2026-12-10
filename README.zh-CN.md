# FTLPU-SOFTWARE

[English](README.md) | [简体中文](README.zh-CN.md)

FTLPU 项目的软件栈。

整体职责、跨层接口和验收边界见[软件栈总规范](docs/software_stack_spec.zh-CN.md)，
可编辑文档见[Word 版](docs/software_stack_spec.zh-CN.docx)。

本仓库用于承载驱动 FTLPU CModel 以及后续硬件目标的编译器、底层 IR、
二进制格式和 runtime。

## 新同事：运行模型测试

统一入口为 [tools/run_model_tests.py](tools/run_model_tests.py)：

```powershell
python tools/run_model_tests.py list
python tools/run_model_tests.py doctor --model qwen2_5_1_5b
python tools/run_model_tests.py run --model minicpm4_0_5b --suite official --download --build
python tools/run_model_tests.py run --model glm_edge_1_5b --suite official --download --build
```

首次构建、模型覆盖表、合成/官方权重区别、decode、结果目录及流水图说明见
[模型测试快速开始](docs/model_test_quickstart.zh-CN.md)。当前验收范围是 decoder 单层；
Qwen3.5 只覆盖 linear-attention 层，尚不代表完整多层模型文本生成。
`--build` 要求已配置 CMake 和 MLIR 工具链；更新代码后使用它同步 compiler/runtime ABI。

## 当前重点

首个目标是对接 `FTLPU-CMODEL` 的 CModel ICU 边界：

```text
网络模型 -> MLIR 风格 lowering -> ftlpu.icu 时间线
  -> .ftlpu 二进制 -> runtime -> CModel InstructionControlUnit
```

当前代码提供了以下可复用路径：

```text
手写 LPU IR -> .ftlpu 二进制 -> runtime 解析器
  -> CModel InstructionControlUnit 队列 -> 时钟分发
```

`IcuProgram` 记录已经调度的 MEM、MXM 和 VXM 事件，将空闲 cycle 间隔转换为
ICU NOP，并能序列化为 `.ftlpu` 二进制队列格式。

底层 IR、二进制和 runtime 设计见
[runtime/docs/low_level_ir_runtime_design.zh-CN.md](runtime/docs/low_level_ir_runtime_design.zh-CN.md)。
当前 runtime 测试使用的手写 LPU IR 语法见
[runtime/examples/simple_dispatch.lpuir](runtime/examples/simple_dispatch.lpuir)。

## 编译器方向

编译器主路径为：

```text
ONNX / PyTorch / TensorFlow
  -> StableHLO 前端共同 IR
  -> FTLPU kernel IR
  -> FTLPU tensor IR
  -> FTLPU stream IR
  -> FTLPU schedule IR
  -> FTLPU command IR
  -> .ftlpu 二进制
```

StableHLO 是主要的前端/共同模型 IR 边界。IREE 作为参考编译器框架和对比工具，
用于研究 Flow、Stream、pass pipeline 和后端插件结构。

相关文档见
[compiler/docs/compiler_architecture.zh-CN.md](compiler/docs/compiler_architecture.zh-CN.md)、
[runtime/docs/model_package.zh-CN.md](runtime/docs/model_package.zh-CN.md)、
[compiler/docs/qwen_kv_cache.zh-CN.md](compiler/docs/qwen_kv_cache.zh-CN.md)、
[compiler/examples/qwen3_0_6b_decoder_layer/README.zh-CN.md](compiler/examples/qwen3_0_6b_decoder_layer/README.zh-CN.md)、
[compiler/docs/iree_frontend_integration.zh-CN.md](compiler/docs/iree_frontend_integration.zh-CN.md)，
示例见
[compiler/examples/iree_frontend/simple_stablehlo.mlir](compiler/examples/iree_frontend/simple_stablehlo.mlir)。

仓库还通过 [third_party/iree](third_party/iree) git submodule 跟踪 IREE，
开发 FTLPU/LPU 后端时将其作为可检查的上游参考。

示例：

```powershell
python compiler/tools/ftlpu-iree-import.py `
  --input compiler/examples/iree_frontend/simple_stablehlo.mlir `
  --output build/simple_stablehlo.common.mlir `
  --input-format stablehlo
```

当前 ONNX 对比测试先经过 IREE ONNX importer：

```powershell
python compiler/tools/ftlpu-iree-import.py `
  --input model.onnx `
  --output build/model.mlir `
  --input-format onnx `
  --mode import-onnx `
  --onnx-opset-version 17
```

## Pipeline 波形查看器

runtime 生成的 `*.runtime.csv` 可以在交互式 Canvas 查看器中打开：

[tools/pipeline_viewer/index.html](tools/pipeline_viewer/index.html)

查看器支持时间轴缩放、拖动、功能单元筛选、事件详情、Overview 快速跳转和
A/B cycle 测量游标。使用说明见
[tools/pipeline_viewer/README.zh-CN.md](tools/pipeline_viewer/README.zh-CN.md)。

## 构建

MEM/MXM/SXM 统一使用 raw Macro 物理前端，VXM 使用顺序 CONFIG；旧 2D/3D 执行路径已移除。当前规范见 [ICU Macro ISA](compiler/docs/icu_macro_isa.zh-CN.md)，前端参数与历史扫描见
[Macro frontend 接入说明](docs/macro_frontend_physical_model.zh-CN.md)。

CMake 默认假设 `FTLPU-CMODEL` 与本仓库位于同一父目录：

```powershell
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

如果 CModel 位于其他位置：

```powershell
cmake -S . -B build -DFTLPU_CMODEL_DIR=E:/path/to/FTLPU-CMODEL
```

两个工程默认读取同一个物理 target 文件：
`../FTLPU-CMODEL/config/ftlpu-lpu32.json`。CMake 会校验它并生成 CModel/runtime
ABI 所需的编译期常量；compiler 工具也可以通过 `--target-config` 直接读取同一
文件。若选择其他兼容 target，需要为两个工程传入相同的
`-DFTLPU_HARDWARE_CONFIG=E:/path/to/target.json` 后重新配置和构建。
LPU-MINI 使用东半球和一个 8-lane superlane。将上述路径设为 [ftlpu-lpu-mini.json](../FTLPU-CMODEL/config/ftlpu-lpu-mini.json)。
JSON 格式、字段推导、修改方法和校验限制见
[JSON 硬件配置指南](../FTLPU-CMODEL/docs/hardware_configuration.zh-CN.md)。
