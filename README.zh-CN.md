# FTLPU-SOFTWARE

[Fast 静态时序仿真](runtime/docs/fast_compatibility.zh-CN.md)介绍兼容性预检、统一开关和 Full 对照结果。[Fast 开发报告](runtime/docs/fast_report.zh-CN.md)汇总 P0 到 P10 的实现、使用方法、适用范围与 40 组实测数据。

[English](README.md) | [简体中文](README.zh-CN.md)

FTLPU 项目的软件栈。

使用可选的 LPU32 事务级 DMA 模型时，参见[详细 DMA 联调](docs/detailed_dma.zh-CN.md)。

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

PyTorch 模型统一由 [export_model](compiler/tools/ftlpu_frontend/pipeline.py) 接收。
HF 配置和 `nn.Module` 经 `torch.export.export` 捕获，可信 `.pt2` 经加载恢复，
已有 `ExportedProgram` 直接交给同一个 [FX 导入器](compiler/tools/ftlpu_frontend/importer.py)。

```text
ExportedProgram (FX 数据流 + ATen 算子)
  → import_exported_program → Kernel IR
  → Plan → Tensor → Stream → Schedule → Command → .ftlpu
```

新增算子、子图或模型适配按[统一导入与扩展规则](compiler/FRONTENDS.zh-CN.md#统一-pytorch-导入)接入。
手写逻辑图和直接构造的 Kernel 测试在 Kernel IR 汇合。Triton 经 TTIR 提供候选，未命中时使用公共 lowering。
固定设备 ABI 也经过 Stream、Schedule 和 Command。C++ 负责物理布局、分页、排程与指令生成。

硬件 3D Loop 已删除，禁止重新引入其 CLI、指令包或编码器。
编译器保留多维分块、仿射地址分析、权重分页和 Macro 调度。
MEM/SXM 生成 raw Macro，MXM/VXM 使用 NMX2/NVX1 原生镜像。

参阅[前端指南](tools/README.frontend.md)和[编译器架构](compiler/docs/compiler_architecture.zh-CN.md)。
在仓库根目录验证 Kernel 输入可运行以下命令。

```powershell
build/compiler/ftlpu_opt --pipeline ftlpu-verify-kernel `
  --input compiler/examples/iree_frontend/simple_kernel.mlir `
  --output build/simple.kernel.mlir
```

## Pipeline 波形查看器

runtime 生成的 `*.runtime.csv` 可以在交互式 Canvas 查看器中打开：

[tools/pipeline_viewer/index.html](tools/pipeline_viewer/index.html)

查看器支持时间轴缩放、拖动、功能单元筛选、事件详情、Overview 快速跳转和
A/B cycle 测量游标。使用说明见
[tools/pipeline_viewer/README.zh-CN.md](tools/pipeline_viewer/README.zh-CN.md)。

## 构建

MEM/SXM 的 Macro 说明见 [ICU Macro ISA](compiler/docs/icu_macro_isa.zh-CN.md)，前端参数与历史扫描见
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
JSON 格式、字段推导、修改方法和校验限制见
[JSON 硬件配置指南](../FTLPU-CMODEL/docs/hardware_configuration.zh-CN.md)。
