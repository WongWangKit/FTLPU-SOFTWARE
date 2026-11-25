# Wan2.2-TI2V-5B FFN 的 VXM GELU 融合

在 LPU-MAX 的 8 列 VXM 链上，每个通道块的 tanh GELU 从 15 次 pass 减到 8 次。每次 pass 读入操作数，连续的 ALU 列通过流水寄存器传递 FP32，最终结果在链尾写回。末次写回 BF16，供下投影读取。片上布局为 planar，SXM 配置为 FIFO，CModel 运行 raw-macro，频率 1 GHz、片外带宽 1.2 TB/s。

| Pass | 本次写回 | 列间传递的计算 |
|---:|---|---|
| 1 | u | x² → ×0.044715 → +1 → ×原始 x → ×√(2/π) |
| 2 | h | 对 u 取负 → 与原始 u 取最大 → 取负 → exp，得到 exp(−abs(u)) |
| 3 | t | h × h |
| 4 | d | 1 + t |
| 5 | s | 从倒数 LUT 读取 1/d 的初值 |
| 6 | inv | s × d → 取负 → +2 → ×原始 s，完成一次牛顿修正 |
| 7 | n | x × t → 与原始 x 取最大 → 加正零，使零的符号与原实现一致 |
| 8 | GELU(x) | n × inv，写回 BF16 |

在第 2、3 次 pass 之间，内部乘法器的左端能选上一列结果，右端可选入口值、辅助值或立即数，部分列还有局部累加器。因此指数结果需要成为下一条链的入口，才能在两个乘法端同时使用。第 4、5 次产生的 d、s 都会被第 6 次读取。第 7 次利用 0 ≤ t ≤ 1，在一条链内完成正负分支的选择。

| 独立 GELU 测试 | 原实现 | 融合后 |
|---|---:|---:|
| 每个通道块的 VXM pass | 15 | 8 |
| 3×321，原始输入搬运周期 | 545 | 545 |
| CModel 执行周期 | 1,942 | 1,098 |
| 含输入的输出就绪周期 | 2,487 | 1,643 |

3×321 包含一个完整的 320 通道块和一个尾块，两次执行的 963 个 BF16 输出逐位相同。另一次独立运行遍历全部 65,280 个有限 BF16 输入，包括正负零，均与按原公式和硬件舍入顺序计算的参考逐位一致。两项测试均无持久状态，诊断回读在输出就绪后进行。

| 测试 | 实际流水 | 实际 ICU 程序 |
|---|---|---|
| 3×321，融合前 | [查看](baseline/pipeline.html) · [CSV](baseline/runtime.pipeline.csv) | [各队列索引](baseline/runtime_icu_programs/index.csv) |
| 3×321，融合后 | [查看](fused/pipeline.html) · [CSV](fused/runtime.pipeline.csv) | [各队列索引](fused/runtime_icu_programs/index.csv) |
| 全部有限 BF16 | [查看](bf16_sweep/pipeline.html) · [CSV](bf16_sweep/runtime.pipeline.csv) | [各队列索引](bf16_sweep/runtime_icu_programs/index.csv) |

## 官方第 0 层权重，120 token 完整 FFN

输入取自已验收前序 CModel 的实际输出。两次都执行 W8A16 上投影、tanh GELU、下投影及两个 bias，输出形状为 1×120×3072，无持久状态。368,640 个 BF16 输出逐位相同，均与硬件累加顺序的独立 W8 参考完全一致。相对 PyTorch W8 和同输入 FP32 的 L2 偏差分别为 0.06728% 和 1.94593%。

| 实际 CModel 计数 | 融合前 | 融合后 |
|---|---:|---:|
| 初始输入周期 | 8,517 | 8,517 |
| 调度执行周期 | 415,300 | 358,917 |
| 运行时权重等待周期 | 5,086 | 5,086 |
| iMEM 重载周期 | 0 | 0 |
| 输出就绪周期 | 428,903 | 372,520 |
| 额外诊断回读周期 | 16,350 | 16,350 |

45 个通道块的 GELU 共少执行 315 次 pass。两次均预取 32 页权重、传输 139,264,000 字节。输出提前 56,383 拍，端到端时延下降 13.15%。

[融合前 FFN 流水图](../ffn_120/pipeline.html) · [融合后 FFN 流水图](ffn_120/pipeline.html) · [实际流水 CSV](ffn_120/runtime.pipeline.csv) · [206 个 ICU 队列索引](ffn_120/runtime_icu_programs/index.csv) · [运行镜像](ffn_120/actual.runtime.ftlpu) · [数值结果](ffn_120/summary.json)

在 FTLPU-SOFTWARE 根目录用编译好的 build-max 复现。

```powershell
$r = 'results/wan2_2_ti2v_5b_lpu_max'
python compiler/tests/wan_gelu_chain_runtime_test.py --case tail --out "$r/gelu_chain/fused"
python compiler/tests/wan_gelu_chain_runtime_test.py --out "$r/gelu_chain/bf16_sweep"
python compiler/tests/wan_ffn_runtime_test.py --prefix "$r/pre_ffn_120/integrated_pv_prefetch" --out "$r/gelu_chain/ffn_120"
```
