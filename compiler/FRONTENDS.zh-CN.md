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

## 统一 PyTorch 导入

HF 配置、`nn.Module`、`ExportedProgram` 和可信 PT2 归档共用一套导入器。捕获图中静态张量的签名、算子和数据流决定转换结果。正式导出必须通过 C++ 的 `ftlpu-verify-kernel`。通过 `--backend-tool`、环境变量 `FTLPU_OPT` 或 PATH 指定 `ftlpu_opt`。WSL 可指定挂载目录中的 Windows 可执行文件。使用新目录保存每次导出。

~~~powershell
$env:FTLPU_OPT = 'build-kernel-only/compiler/ftlpu_opt.exe'
python -B tools/export_hf.py --config local.json --output tmp/hf
python -B tools/export_hf.py --input-pt2 tmp/hf/capture.pt2 --output tmp/replay
python -B tools/export_hf.py --validate-bundle tmp/replay
~~~

仅做 HF 捕获时使用 `--capture-only`。可加 `--verify-numerics` 对照原模块、捕获图和已保存的 PT2。该对照不执行 Kernel，不覆盖量化误差、后端编译或设备执行。源模型、归档和自定义包装器必须来自可信来源。

将 `compiler/tools` 加入 Python 路径后，可直接使用以下接口。

~~~python
from ftlpu_frontend import export_model, import_exported_program

manifest = export_model(model.eval(), "tmp/example", example_inputs=(x,))
kernel = import_exported_program(ep)
kernel.write("tmp/kernel")
bound = kernel.bind("tmp/kernel", {"x": x})
~~~

- `model.kernel.mlir` 是不绑定样例的正式计算图。`bindings.json` 记录有序参数、来源、变换及输出类型。`weights/` 仅存放参数、缓冲区及常量。原始用户输入按图签名占位符名称提供。用 `bind` 生成带 `ftlpu.logical_inputs` 的独立 `bound.kernel.mlir`，供需要输入文件的编译器使用。跨 WSL 调用 Windows 后端时，传入 `tool` 指向该可执行文件。HF 或 Module 导出可通过 `--backend-pipeline ftlpu-kernel-to-plan` 额外检查 Plan。
- 使用 `state={"history": 1}` 关联显式状态输入和第 1 号输出，编号从 0 起。要求类型和形状匹配，调用方负责跨步传递。隐式原地更新、动态维度和未识别的算子均报错。尚未覆盖完整 KV Cache 生命周期。
- 通用导入支持静态 BF16、FP32 张量，Linear、MM、共享矩阵权重的 MatMul、高维展平与恢复、同形状 Add/Mul、SiLU、变形、置换、二维 FP32 末轴 Softmax、RMSNorm 和受限 SDPA。目标支持范围由后端另行检查。BF16 到 FP32 的精确扩展可在矩阵乘前消去，要求 K 对齐 32，保留 FP32 输出。
- 带偏置的 BF16 Linear 将 FP32 点积与 BF16 偏置相加，最后舍入到 BF16。显式 BF16 MatMul 再 Add 保留中间舍入。SDPA 要求显式选择 `--attention-precision bf16_qkp`，输入为 BF16 [B,H,T,D]，头宽对齐 32，默认缩放、无显式掩码、零 dropout。因果位置起点为 0。
- 识别闭合的 FP32 RMSNorm 分解式和 SiLU 乘法子图。共享中间值有外部读者时保留其依赖。GLM4 单层和 Qwen3-Next MoE 具有专用的边界变换，按完整数据流自动识别。GLM4 使用原有逐矩阵 W8 转换及部分 RoPE 重排，MoE 使用 BF16。完整 GLM4 Prefill 在当前未注册的 `ftlpu.kernel.embedding` 处失败，不发布 Kernel。
- 新归档统一写 Bundle v2，旧版归档仍可校验和回放。模型专用手工逻辑图继续走原有 `ftlpu-graph-compile`。TTIR 候选选择、物理布局、分页与排程仍由后续编译阶段决定。

### 回归

~~~sh
export FTLPU_OPT=build/compiler/ftlpu_opt
python -B -m pytest -q -p no:cacheprovider compiler/tests/frontend_*test.py
python -B compiler/tests/frontend_archive_test.py --backend-tool "$FTLPU_OPT"
python -B compiler/tests/aten_import_test.py --build-dir build
python -B compiler/tests/aten_import_test.py --build-dir build-max --target-config ../FTLPU-CMODEL/config/ftlpu-max.json --out tmp/aten-max --video
~~~

MAX 回放使用与目标匹配的 FIFO 构建。另可传 `--qwen-weights` 指定 Qwen3.5 第 0 层 safetensors。每个设备用例保留绑定实例、程序、实际流水、ICU 导出及独立参考。模型语义、参数重命名及负向测试见[静态图回归](../docs/pytorch_export_ir_probe.zh-CN.md)。

### Qwen3-Next FX 小图设备复现

使用上面的 FX 环境和历史归档导入。设备阶段使用与目标配置匹配的 Release 构建。下例为 Windows PowerShell，假设工作区已有本地样例和结果中的 LPU32 FIFO 配置。若 Python 在 WSL 运行，第一行在对应环境的仓库根目录执行。

~~~powershell
python -B compiler/tests/export_ir_kernel_probe.py moe out/export-ir-validation-20261118/confirmed/moe tmp/fx-recheck/moe
$b = 'out/af937'
$r = 'tmp/fx-recheck/moe'
$cfg = 'results/qwen_kernel_nmx2/fx-moe-t5-e11-k3/fifo.json'
& "$b/compiler/ftlpu-compile.exe" --input "$r/model.kernel.mlir" --input-stage kernel --target-config $cfg --icu-compression raw-macro --triton-kernels compiler/tests/Inputs/triton_moe_reuse.json --output "$r/moe.ftlpu"
& "$b/runtime/ftlpu_icu_program_export.exe" "$r/moe.ftlpu" "$r/icu"
foreach ($i in 0..2) {
    $case = "$r/case$i"
    New-Item -ItemType Directory -Path $case | Out-Null
    python -B -c "from pathlib import Path; Path('$case/hidden.bf16').write_bytes(Path('$r/operands$i.bf16').read_bytes()[:5*32*2])"
    & "$b/runtime/ftlpu-moe-run.exe" "$r/moe.ftlpu" "$r/operands$i.bf16" $case --session "$case/hidden.bf16" --trace-mode full
    python -B -c "import sys; from pathlib import Path; sys.path.insert(0,'compiler/tests'); from qwen3_next_moe_lowering_test import compare; compare(Path('$r/reference$i.npz'),Path('$case'),task_rows=4)"
}
~~~

原生基线使用独立输出目录，省略 `--triton-kernels` 及其参数，将比较器设置为 `task_rows=2`。固定输入为原始顺序、反转 token 顺序和取负。不要在同一路径覆盖对照结果。
