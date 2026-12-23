# PyTorch Export IR 接入 FTLPU 的验证

## 当前 FX 前端

[导入入口和适用范围](../compiler/FRONTENDS.zh-CN.md)包括自动识别模型边界、普通 ATen 和子图转换。原有实验脚本已改用同一套 FX 数据流匹配与权重绑定。下方的固定图指纹和旧调度结果仅描述历史实验。

在仓库根目录中，使用与样例匹配的 PyTorch 2.9 CPU 和 Transformers 5.20.2。以下命令需要本地 GLM 和 MoE 小模型材料，输出目录需为空或尚未创建。

~~~sh
export FTLPU_OPT=build/compiler/ftlpu_opt
r=tmp/fx-validation
glm=out/hf-other-models-preflight-20261022-final/fixtures/glm4
python -B compiler/tests/export_ir_frontend_probe.py "$r" glm moe
python -B compiler/tests/export_ir_kernel_probe.py glm "$r/glm" "$r/kernel/glm"
python -B compiler/tests/export_ir_kernel_probe.py moe "$r/moe" "$r/kernel/moe"
python -B compiler/tests/glm4_full_export.py capture "$r/prefill" --fixture "$glm"
python -B compiler/tests/glm4_full_export.py replay "$r/prefill"
# 检查权重转换、因果掩码反例及 C++ 对未注册 embedding 的拒绝
python -B compiler/tests/glm4_full_export.py check-import "$r/prefill"
~~~

另用历史基准目录核对独立权重参考、重命名和语义反例。该目录包含旧版参考绑定，不能用本轮输出替换。

~~~sh
python -B compiler/tests/pt2_kernel_import_test.py out/export-ir-validation-20261118/confirmed --glm-fixture "$glm" --moe-fixture out/moe-first-v1/top3
~~~

## 2026-11-18 历史实验

2026-11-18，在工作树 HEAD `1b4f582` 上使用本地随机权重、WSL 的 PyTorch 2.9 CPU 环境及 Transformers 5.20.2。捕获对象为 GLM-4 第一层 decoder 和 Qwen3-Next 单个 MoE block。捕获后直接导入 Kernel MLIR。

| 项目 | GLM-4 decoder | Qwen3-Next MoE |
|---|---|---|
| 输入与精度 | [1,32,64]，HF 与导出图用 FP32 | [1,5,32]，BF16，11 个路由专家及 1 个共享专家，top-3 |
| 保存后与 HF 对比 | 两组输入，最大绝对差均为 0 | 三组输入，最大绝对差均为 0 |
| 从独立进程读取 .pt2 | 通过，读取图、参数及旋转频率 buffer | 通过，读取图、参数及路由分支 |
| Kernel IR | 生成整层 W8A16 候选图 | 生成 BF16 moe op，编译日志确认命中 Triton 专家实现 |
| CModel | 编译受阻，未运行 | 同一程序执行三次，均通过仓库 BF16 MoE 校验 |

## 导入边界

捕获脚本用真实 HF 实现执行 `torch.export.export(strict=False)` 并保存为 `.pt2`。在新进程中，导入脚本直接调用 `torch.export.load`，依图签名及 state dict 绑定权重。读取 MoE 图前要注册 Transformers 的自定义算子。BF16 捕获期间，Transformers 的 grouped-mm 能力判断访问 FakeTensor 的数据指针，因此显式选择库中已有的 grouped-mm fallback。生成 eager 参考输出时恢复原分派判断。

这两个小图各有一个精确图指纹和一份专用映射。指纹涵盖此版本打印的算子、连边和字面常量。图结构变化时导入器报错。当前实验证明保存格式携带了接入需要的信息，生产导入器仍需以算子、数据流、形状及权重布局进行子图匹配。

MoE 图中可见 softmax、top-k、归一化、排序、histc、cumsum、两次 grouped-mm 和共享专家 sigmoid。导入时把这段计算映射到现有的 `ftlpu.kernel.moe`，按目标 ABI 合并共享专家的 gate/up 权重。运行时由 FTLPU 处理输入相关的路由，Triton manifest 选择专家 gate/up/SwiGLU 实现。模型图无需逐算子导出成 TTIR。

| MoE 输入 | 路由 ID 匹配 | 输出最大绝对误差 | 相对 L2 |
|---|---:|---:|---:|
| 原输入 | 15/15 | 1.90735e-6 | 0.5937% |
| token 顺序反转 | 15/15 | 1.90735e-6 | 0.5937% |
| 输入取负 | 15/15 | 1.90735e-6 | 0.4472% |

比较器还逐项检查每个专家的计数、offset、token/slot 分配以及任务覆盖。原输入与取负输入分别有 9 和 8 个活跃路由专家，共享专家始终处理 5 个 token。采用仓库已有的 BF16 阈值，相对 L2 小于 2.5%，最大绝对误差小于参考峰值的 3%。

## GLM-4 的首个阻塞

导入器保留四处 RMSNorm、Q/K/V bias、部分 RoPE、因果 GQA、SwiGLU 和两个残差。为对接 W8A16，投影逐矩阵量化并转置，Q/K 的偏置和权重输出通道按同一顺序重排，使 GLM 的相邻配对旋转对应 Kernel 的半区配对。两组零误差均为量化前的 HF 与 .pt2 比较。整层 W8A16 目标数值尚待 CModel 验证。

| 目标 | `ftlpu-compile --input-stage kernel` 实测 |
|---|---|
| 默认目标 | AttentionToTensor 报 attention activation scratch does not fit，诊断中 rope_product_rows=0 |
| cmodel_large_sram_vector_partitioned，vector MXM | 同一 attention 区域报 failed to reserve the attention RoPE table |

向量分区失败可由源码解释。此例 head_dim=16，rotary_dim=8。`AttentionToTensor.cpp` 使用整数除法 `head_dim / (2 * tile)` 计算频率块数，此形状得 0。RoPE 表随之为 0 行，`PhysicalMemoryAllocator` 拒绝该申请。默认目标在更早的组合布局检查退出，其诊断没有指明触发的子条件。优先用该小形状覆盖 RoPE 表生成、配对与分块的尾部处理，再重跑两组输入。仅增大 SRAM 或只放宽分配器的零行检查均无法实现缺失的旋转计算。这里的证据只覆盖此小配置。

## 复现

从仓库根目录运行。目录参数可换成新的相对路径。捕获使用仓库已有 `out/hf-other-models-preflight-20261022-final/fixtures/glm4` 和 `out/moe-first-v1/top3`。

```powershell
$py = 'python'
$r = 'out/export-ir-repro'
& $py compiler/tests/export_ir_frontend_probe.py $r moe glm
foreach ($m in 'glm','moe') {
    & $py compiler/tests/export_ir_kernel_probe.py $m "$r/$m" "$r/kernel/$m"
    if ($LASTEXITCODE) { throw "import failed for $m" }
}
$build = 'out/triton-qwen-projection/build'
$d = "$r/kernel/moe"
& "$build/compiler/ftlpu-compile.exe" --input "$d/model.kernel.mlir" --input-stage kernel --icu-compression macro --triton-kernels out/triton-moe/verified/manifests/joint/triton-kernels.json --output "$d/moe.ftlpu"
foreach ($i in 0..2) {
    $case = "$d/case$i"
    New-Item -Type Directory $case | Out-Null
    & "$build/runtime/ftlpu-moe-run.exe" "$d/moe.ftlpu" "$d/operands$i.bf16" $case
    if ($LASTEXITCODE) { throw "CModel failed for case $i" }
    python compiler/tests/qwen3_next_moe_lowering_test.py compare "$d/reference$i.npz" $case
    if ($LASTEXITCODE) { throw "comparison failed for case $i" }
}
$d = "$r/kernel/glm"
& "$build/compiler/ftlpu-compile.exe" --input "$d/model.kernel.mlir" --input-stage kernel --icu-compression macro --output "$d/default.ftlpu"
& "$build/compiler/ftlpu-compile.exe" --input "$d/model.kernel.mlir" --input-stage kernel --icu-compression macro --mxm-execution vector --target-config compiler/examples/targets/cmodel_large_sram_vector_partitioned.json --output "$d/vector.ftlpu"
```

本次产物在 `out/export-ir-validation-20261118/confirmed`。各样例目录下有 capture.pt2、capture.txt、输入和 HF 参考输出。kernel/moe 下有权重与激活、可执行程序、三个 case 的 CModel 轨迹和 verification.json。kernel/glm 下有布局转换后的权重、bindings.json、Kernel IR 以及两种目标的原始错误日志。
