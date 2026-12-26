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

### 带分块权重的多头 Attention

[投影与旋转示例](tests/frontend_projected_attention.py) 是普通的 PyTorch 模块。四个投影使用
[`BlockLinear`](tools/ftlpu_frontend/block_linear.py)，Q、K、V 的结果保留 BF16 边界。
O 投影使用 `output_dtype=torch.float32`。权重仍按块反量化到 BF16，FP32 累加结果直接输出。
[公共 Attention 算子](tools/ftlpu_frontend/attention.py) 由 ATen 运算组成，导出后仍能执行。

- `head_rms_norm` 把 BF16 输入扩至 FP32，保持 FP32 增益和归约。
- `multi_axis_rope` 使用 FP32 位置，前半与后半配对旋转，BF16 乘加保持舍入点，未旋转的尾部原样传递。
- `attention_bshd` 接收批次、序列、头、头维顺序的输入。当前支持非因果、无掩码、标准缩放。分数和 Softmax 使用 FP32，概率乘 V 前必须舍入至 BF16。导出时指定 `attention_precision="bf16_qkp"`。

通过 `export_model` 走 `ftlpu-kernel-to-plan`，传入目标配置和普通后端参数。
[公共 Planner](src/Dialect/Kernel/Transforms/ProjectedAttentionStrategy.inc) 检查完整的数据依赖、列程序能力、投影分页和可用累加器。
硬件专用选项在构建时设置。模型不选择列流水、寄存器、预取或分组。
实验配置和复现见 [列程序说明](docs/vxm-columns.zh-CN.md) 与 [完整 Attention 验收记录](../model_status/reviews/h3-attention-paging-20261226.md)。

### 入口与扩展规则

`tools/export_hf.py` 只负责 CLI 参数和调用 `export_model`。所有正式 PyTorch 导出使用同一个
[`import_exported_program`](tools/ftlpu_frontend/importer.py)。直接调用它可以省去捕获和打包。
FX 记录节点的生产者和消费者，ATen 提供节点的算子语义，两者在同一张图上处理。

| 输入 | 形成 ExportedProgram 的方式 | 后续动作 |
|---|---|---|
| HF 配置、`nn.Module` | 准备模块和输入，调用 `torch.export.export` | 导入一次 |
| 已捕获的 `ExportedProgram` | 复用现有对象 | 导入一次 |
| 可信 `.pt2` | `torch.export.load` 恢复 | 导入一次 |
| 仅捕获、仅校验 Bundle | 保存归档或检查已有文件 | 不生成新 Kernel |

新增支持时按以下边界修改，避免为同一模型再维护独立转换器。

1. **算子**在 [ops.py](tools/ftlpu_frontend/ops.py) 用 `@register` 注册 ATen overload。注册表拒绝重复处理器。
2. **组合语义**放入 [patterns](tools/ftlpu_frontend/patterns/)，检查外部读者、共享值和舍入边界。局部未命中时继续按原图逐节点转换。
3. **模型边界**仅在权重变换或外部 ABI 有差异时，由同一导入器匹配后调用 [adapters](tools/ftlpu_frontend/adapters/)。共用 `KernelBuilder`、绑定和 C++ 校验。未支持的算子直接报告节点和原因，禁止换用另一套导入器重试。
4. **手工用例**保留显式构造的逻辑图和 Kernel MLIR。前者通过 `ftlpu-graph-compile --emit-kernel` 进入 Kernel IR。PyTorch 导入失败时不得切换到这两个入口。

### 公共 lowering

```text
Kernel IR → Plan IR → Tensor IR → Stream IR → Schedule IR → Command IR → .ftlpu
```

Plan 决定分块和数据交接，Tensor 分配物理存储和端口，Stream 记录绑定后的 SSA 数据流、视图和路由。
Schedule 分配周期并校验资源约束，Command 生成设备命令。固定设备 ABI 也走这条链路。
Triton/TTIR 参与候选选择，未命中时继续应用公共 Kernel lowering。
从保存的中间 IR 继续编译时复用同一组后续 pass。连接图的独立 Stream 重放无需原始模型或参数目录，
其输入镜像应按模型数据保管。详见[阶段入口和重放命令](docs/compiler_architecture.zh-CN.md#ftlpu-stream-ir)。

修改导入入口时运行 [frontend_unified_test.py](tests/frontend_unified_test.py)，检查四种输入的公共调用次数、
CLI 与 API 输出的 Kernel、绑定及权重摘要，以及缺少算子规则时的失败行为。修改固定 ABI 时运行
[device_schedule_replay_test.py](tests/device_schedule_replay_test.py)，比较直接编译与逐阶段重放的程序字节。

### 使用方法

HF 配置、`nn.Module`、`ExportedProgram` 和可信 PT2 归档共用一套导入器。捕获图中静态张量的签名、算子和数据流决定转换结果。正式导出必须通过 C++ 的 `ftlpu-verify-kernel`。通过 `--backend-tool`、环境变量 `FTLPU_OPT` 或 PATH 指定 `ftlpu_opt`。WSL 可指定挂载目录中的 Windows 可执行文件。使用新目录保存每次导出。

~~~powershell
$env:FTLPU_OPT = 'build-kernel-only/compiler/ftlpu_opt.exe'
python -B tools/export_hf.py --config local.json --output tmp/hf
python -B tools/export_hf.py --input-pt2 tmp/hf/capture.pt2 --output tmp/replay
python -B tools/export_hf.py --validate-bundle tmp/replay
~~~

仅做 HF 捕获时使用 `--capture-only`。可加 `--verify-numerics` 对照原模块、捕获图和已保存的 PT2。该对照不执行 Kernel，不覆盖量化误差、后端编译或设备执行。源模型、归档和自定义包装器必须来自可信来源。

通过 `--input-pt2` 或 `ExportedProgram` 额外请求后端流水时，导入器按捕获的输入树展开归档中的位置和关键字样例，逐项核对形状、类型和占位符顺序，再绑定到独立的 `bound.kernel.mlir`。只有可信归档才可使用。没有随归档保存样例时保留未绑定图，`report.json` 中的 backend 阶段标明 `input_binding=unbound`。这类图仅能验证未绑定入口，不能视为带真实参数的整图 Plan 已通过。只验证 Kernel 时仍保留无样例绑定的 `model.kernel.mlir`。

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

### 分块 W8 和门控子图

显式使用 `ftlpu_frontend.block_linear.BlockLinear(codes, scales, block)` 可导出无偏置的 BF16 二维 Linear。传入 INT8 码值 [N,K] 和 FP32 尺度 [ceil(N/B),ceil(K/B)]。PyTorch 图保留尺度和反量化权重的两次 BF16 舍入。导入器验证完整计算链和独占读者，将冻结参数绑定成 [K,N] 权重和按 N 块优先的尺度属性。当前仅接受已有 32、320 两种块宽，所选目标还须通过 C++ 尺度网格校验。普通 BF16 Linear 不会自动量化。导入清单里的 `configuration.quantization` 只记录加载器执行的转换，模型自身的 W8 操作见 `numerics.captured_block_linear` 和 `bindings.json`。

静态 `torch.chunk` 允许负轴、非等长末块以及实际分块数小于请求值。每个输出须经常量索引访问。闭合的 BF16 双分支门控保留 SiLU 与最终乘法的舍入边界。物理路由和是否融合由后端确定。默认按原始通道次序量化整张矩阵，再沿逻辑轴拆分。

若模型明确采用 Up、Gate 分别量化及直接 Sigmoid，可这样表达。

```python
from torch import nn
from ftlpu_frontend.block_linear import BlockLinear, direct_silu

class GatedProjection(nn.Module):
    def __init__(self, w1, w2, block):
        super().__init__()
        # w1 按 [Up, Gate] 排列，两个权重均为 [N,K]。
        self.up_gate = BlockLinear.from_weight(w1, block, independent_halves=True)
        self.down = BlockLinear.from_weight(w2, block)

    def forward(self, x):
        up, gate = self.up_gate(x).chunk(2, dim=-1)
        return self.down(direct_silu(gate) * up)
```

已有独立量化权重可直接传给 `BlockLinear(codes, scales, block, independent_halves=True)`。要求 N 为偶数，两组尺度沿输出轴拼接，形状为 `[2*ceil((N/2)/B), ceil(K/B)]`。半宽未对齐时，尺度数量相同也可能对应不同权重码值。导入器将量化域和直接 Sigmoid 分别记录在 MatMul 和 SiLU 上。不要给普通 SiLU 或已有连续量化权重补这些标记。

绑定输入后的公共 Planner 验证两个投影、分支顺序、FP32 乘法和 BF16 舍入，在具备列式 VXM、专用运算、FP32 输入输出和页保持能力的目标上检查投影端口、分块和分页。当前直接路径限一个完整 M 字，半宽须含至少两个且为偶数个整字，余列须为零或超过半字。还需通过实际分配与发令检查。未满足条件时编译失败，不自动替换量化或激活算法。普通分块 W8 和 SiLU 仍走各自原有路径。

对照导出和直编时，把同一组设置传给两边。Python 的 `backend_options` 支持 `target_config`、`sxm_architecture`、`mxm_execution`、`icu_compression`，CLI 对应 `--target-config`、`--sxm-architecture`、`--mxm-execution`、`--icu-compression`。由 C++ 解释这些选项。只做捕获或 Kernel 校验时不要传入。独立调用示例见 [H3 FFN](tests/frontend_h3_ffn_test.py) 和 [单头注意力](tests/frontend_sdpa_replay_test.py)。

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
