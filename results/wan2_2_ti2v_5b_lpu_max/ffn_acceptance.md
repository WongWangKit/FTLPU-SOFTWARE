# Wan2.2-TI2V-5B 第 0 层 FFN 独立验收

测试读取已通过验收的前序 CModel 输出。输入为 `[1,S,3072]` FP32，在 FFN 入口转换为 BF16。上投影将宽度扩展到 14336，加 bias，经过 tanh GELU，再做下投影并加 bias，输出 BF16 `[1,S,3072]`。门控和残差加法由完整层测试覆盖。本测试无持久状态。两组使用官方权重，revision 为 `921dbaf3f1674a56f47e83fb80a34bac8a8f203e`。

正式 C++ lowering 生成 raw-macro 指令，LPU-MAX CModel 执行。目标配置为 20 个 superlane、每个 16 lanes、1 GHz、外存峰值 1.2 TB/s。线性层 W8A16，乘加按硬件顺序用 FP32 累加。两个长度的运行均记录到 0 次 host 算子。

| 视频 token | BF16 输出元素 | 硬件顺序 W8 最大绝对偏差 | 相对 PyTorch W8 的 L2 偏差 | 相对同输入 FP32 的 L2 偏差 |
|---:|---:|---:|---:|---:|
| 120 | 368,640 | 0 | 0.06728% | 1.94593% |
| 360 | 1,105,920 | 0 | 0.07328% | 2.28800% |

验收以独立的硬件顺序 W8 CPU 参考为准，逐元素阈值为 `2e-5 + 0.008 × abs(ref)`，相对 L2 上限为 0.001。FP32 对照从同一份前序输出计算，用于衡量 FFN 引入的偏差。

| 视频 token | 初始输入周期 | 调度执行周期 | 动态权重等待周期 | iMEM 重载周期 | 输出就绪周期 | 诊断回读额外周期 |
|---:|---:|---:|---:|---:|---:|---:|
| 120 | 8,517 | 415,300 | 5,086 | 0 | 428,903 | 16,350 |
| 360 | 23,949 | 944,692 | 5,981 | 0 | 974,622 | 23,222 |

| 视频 token | 实际运行流水 | 实际 ICU 程序 | 数值与计时 |
|---:|---|---|---|
| 120 | [查看](ffn_120/pipeline.html) · [CSV](ffn_120/runtime.pipeline.csv) | [各队列 CSV 索引](ffn_120/runtime_icu_programs/index.csv) · [执行镜像](ffn_120/actual.runtime.ftlpu) | [summary.json](ffn_120/summary.json) |
| 360 | [查看](ffn_360/pipeline.html) · [CSV](ffn_360/runtime.pipeline.csv) | [各队列 CSV 索引](ffn_360/runtime_icu_programs/index.csv) · [执行镜像](ffn_360/actual.runtime.ftlpu) | [summary.json](ffn_360/summary.json) |

在 FTLPU-SOFTWARE 根目录运行以下 PowerShell 命令。使用已有 build-max、工作区官方第 0 层权重和 pre_ffn 的实际运行结果。

```powershell
$r = 'results/wan2_2_ti2v_5b_lpu_max'
foreach ($n in 120,360) {
    python compiler/tests/wan_ffn_runtime_test.py --prefix "$r/pre_ffn_$n/integrated_pv_prefetch" --out "$r/ffn_$n"
    if ($LASTEXITCODE) { throw "FFN test failed for $n tokens" }
}
```
