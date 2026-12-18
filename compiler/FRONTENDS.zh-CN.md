# 编译前端

编译器接受 `ftlpu.kernel` MLIR，`ftlpu_opt` 默认校验 Kernel IR，显式指定 `--pipeline ftlpu-kernel-to-plan` 可导出 Plan，`ftlpu-compile` 默认从 Kernel 编译可执行文件。逻辑图 `ftlpu.logical-kernel-graph.v1` 通过 `ftlpu-graph-compile --emit-kernel` 导入。底层仍使用 LLVM/MLIR。物理布局、分页、融合、调度和 ICU 发射由 C++ 实现。

## 本机构建和验证

在已配置 MSVC x64 和 Ninja 的终端从软件仓库根目录执行。其他环境参见 [MLIR 构建说明](docs/mlir_build.zh-CN.md)。

```powershell
git submodule update --init third_party/llvm-project
$b = 'build-kernel-only'
cmake -S . -B $b -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release -DFTLPU_MLIR_DIR=build-mlir-vs2026/lib/cmake/mlir -DFTLPU_HARDWARE_CONFIG=../FTLPU-CMODEL/config/ftlpu-max.json
cmake --build $b --target ftlpu_graph_compile ftlpu_opt ftlpu_translate ftlpu_compile compiled_stage_file_runner ftlpu_icu_program_export
ctest --test-dir $b -C Release --output-on-failure -R '^(kernel_frontend_test|kernel_matmul_320_to_ftlpu_kernel_mlir_test|smollm2_135m_attention_kernel_ir_test|lpu_target_bandwidth_test|model_test_entrypoint_test|hf_frontend_protocol_test)$'
python -B tools/model_status/regression.py run --profile LPU-MAX --build-dir $b --case H3-JOINT-QK-MAX --case Q4-QK-MAX --case DS-QK-MAX
```

## torch.export 导入

在 Python 路径中加入 `compiler/tools`，用带 PyTorch 和 NumPy 的环境调用。传入原始 `ExportedProgram` 和按图签名占位符名称绑定的输入，输出目录必须为空。省略 `graph_compiler` 时返回 graph.json 路径，指定时额外调用图工具并返回 Kernel MLIR 路径。参数、缓冲区和提升的张量按图签名绑定。导入器不执行 FX 算子。

```python
from ftlpu_frontend.aten import import_exported_program

kernel = import_exported_program(
    exported_program, inputs, output_directory,
    graph_compiler="build-kernel-only/compiler/ftlpu-graph-compile.exe",
)
```

* 仅支持正整数静态形状、稠密 BF16 或 FP32 张量，不接受状态更新。输入必须匹配导出时的类型与形状。
* 二维 `aten.mm`、`aten.matmul` 和 `aten.linear` 使用 BF16 操作数，K 必须是 32 的倍数。Linear 权重的 NK → KN 转置保留为 Kernel 操作。计算采用 FP32 累加，BF16 Linear 有偏置时先加已绑定的 BF16 偏置再舍入。两侧 BF16 在乘法前显式扩展到 FP32 时保留 FP32 结果。不能把 BF16 乘法之后的转换当成累加器输出。
* 在 LPU-MAX 上，两个外部绑定的矩阵在 M、K、N 均不超过 320 时可复用宽字 BF16 乘法。C++ 根据目标字宽、MXM 行数和 SR 数量选择该路径。原 32 行分块路径要求 N 为 1 或 32 的倍数。更大形状受原有布局和调度支持范围限制。没有为此引入新的硬件能力。
* 支持静态 view、reshape、unsqueeze、transpose、permute、二维矩阵转置和二维 FP32 最后一维 Softmax。SDPA 仅接受 BF16 [B,H,T,D]、32 对齐的头宽、默认缩放、零 dropout、无显式 mask。需显式传 `attention_precision="bf16_qkp"` 才采用视频图的 BF16 Q/K/P/V 与 FP32 打分、Softmax 和累加语义。因果模式从位置 0 开始。
* 无匹配的 ATen 节点报出节点名和重载名。后续 Plan、容量、端口和编译约束由目标后端检查。能生成 MLIR 不代表所有目标上都能执行。

### 重放验证

下列命令在有 PyTorch 的环境中运行。首次验证可以省略可选的 `--qwen-weights`，该参数需要本机 Qwen3.5 第 0 层 safetensors 文件。省略 `--target-config`、`--video` 和 `--qwen-weights` 时仅测试导入与诊断。省略 `--out` 时使用临时目录。

```powershell
$py = 'D:/Apps/anaconda3/envs/ccc/python.exe'
$target = '../FTLPU-CMODEL/config/ftlpu-max.json'
$b = 'build-kernel-only'
& $py -B compiler/tests/aten_import_test.py --build-dir $b --target-config $target --out results/kernel_frontend/aten --qwen-weights tmp/models/Qwen3.5-0.8B-layer0/model.safetensors --video
& $py -B compiler/tests/wide_bf16_attention_tail_test.py --build $b --target $target --out results/kernel_frontend/video
```

ATen 测试为进入设备验证的图生成独立的 `graph.json`、`kernel.mlir`、raw-macro 镜像、实际运行流水和 ICU 导出。参考结果从模型输入和权重独立计算。NMX2 的超单元点积只舍入一次，按目标的 `lanes_per_tile` 分组。投影使用 `projection_reference_order`，视频测试按实际 ICU 格式选择 NMX2 与 NVX1 的 `native_context` 或旧版 H3 `context`。视频测试的精度定义包含 BF16 概率，不能据此推断与任意 PyTorch SDPA 实现逐位相同。

## Hugging Face 离线验证

`tools/export_hf.py --config tools/configs/smollm2_export.json --output 目录 --verify-numerics` 保存 PyTorch 的 `capture.pt2`、图签名和输入输出参考。需要安装 `tools/requirements.frontend.txt` 中的依赖并准备模型。此入口的清单版本为 2。`tools/export_hf_program.py` 生成的版本 1 也保留支持，详见[归档说明](../tools/README.frontend.md)。对可信的本地归档可用 `tools/run_saved_hf_bundle.py --bundle 目录` 复核参考。该步骤仅检查 PyTorch 捕获与序列化，不代表已在设备执行。

对支持的静态子图可加 `--backend-tool build-kernel-only/compiler/ftlpu_opt.exe`，从同目录调用图编译器，生成 Kernel，再交给指定的管线，默认输出 Plan。SDPA 还须指定 `--attention-precision bf16_qkp`。尚不支持的整模型会明确报出失败节点。Qwen、SmolLM2 等已有 Kernel 样例也可直接从 `compiler/examples` 读取。
