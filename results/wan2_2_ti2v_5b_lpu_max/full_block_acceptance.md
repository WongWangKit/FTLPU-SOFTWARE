# Wan2.2-TI2V-5B 第 0 层完整验收

输入为固定种子 42 的层边界 hidden、已投影的文本和时间条件。视频序列为 120 或 360 token，文本为 512 token。每次执行包含全部 24 个注意力头、FFN 两个投影、tanh 近似的 GELU 和门控残差；输出为 FP32 [1, S, 3072]，无持久状态。目标为 FIFO SXM 的 LPU-MAX，20×16 lanes，1 GHz、1.2 TB/s。

使用官方第 0 层权重。每个矩阵使用单一对称 W8 scale，激活和反量化权重在 MXM 入口为 BF16，累加为 FP32。FFN 将 3072 维扩展到 14336 维，再投回 3072 维。下投影按 8000 和 6336 个有效输入通道分为两个权重页组，每组按 320 个通道的 tile 顺序累加，然后在 VXM 相加，统一加 bias 后才舍入 BF16。最后一项为上游残差加 FFN 输出乘时间门控，保留 FP32。

GELU 由现有 VXM 运算实现。令 u = √(2/π) × x × (1 + 0.044715 × x²)，t = exp(−|u|)²。输出为 (max(x,0) + min(x,0) × t) / (1+t)。指数和倒数使用硬件 LUT，倒数做一次 FP32 Newton 修正。计算完成再舍入成下投影使用的 BF16。

| token | 初始输入 | 计算排程 | 权重等待 | iMEM 换页 | 输出就绪 | 单列诊断回读 |
|---:|---:|---:|---:|---:|---:|---:|
| 120 | 86,034 | 1,659,977 | 3,580 | 19,026 | 1,768,617 | 8,508 |
| 360 | 123,389 | 3,399,907 | 8,224 | 40,571 | 3,572,091 | 33,272 |

单位为拍，1 GHz 下每拍 1 ns。计算排程包含内部依赖产生的空闲。输出就绪包含输入搬运、计算、外部权重页等待和 iMEM 换页。

| token | 硬件顺序 W8 超差 / 元素 | 最大绝对差 | 硬件顺序 W8 相对 L2 | PyTorch W8 相对 L2 | 官方 FP32 相对 L2 |
|---:|---:|---:|---:|---:|---:|
| 120 | 0 / 368,640 | 0 | 0.000000% | 0.229187% | 2.293384% |
| 360 | 0 / 1,105,920 | 0 | 0.000000% | 0.245094% | 2.494872% |

逐元素标准为 2e−5 + 0.008 × |参考|，相对 L2 上限为 0.001。正式验收比较独立的硬件顺序 W8 参考，另列数学 GELU 的 PyTorch W8 以及官方 FP32 偏差。两组 FP32 参考均与上游原始 block 输出逐项相同。

- 120 token。[实际流水图](full_block_120/pipeline.html) · [流水 CSV](full_block_120/runtime.pipeline.csv) · [实际 ICU 队列索引](full_block_120/runtime_icu_programs/index.csv) · [运行程序](full_block_120/actual.runtime.ftlpu) · [逐项结果](full_block_120/summary.json)
- 360 token。[实际流水图](full_block_360/pipeline.html) · [流水 CSV](full_block_360/runtime.pipeline.csv) · [实际 ICU 队列索引](full_block_360/runtime_icu_programs/index.csv) · [运行程序](full_block_360/actual.runtime.ftlpu) · [逐项结果](full_block_360/summary.json)

## 复现

在 FTLPU-SOFTWARE 根目录使用已有 PyTorch 环境和 build-max。完整层从模型边界输入开始重新编译与执行，前缀记录可在 pre_ffn_acceptance.md 独立查看。

```powershell
$r = "results/wan2_2_ti2v_5b_lpu_max"
$w = "../outputs/wan2_2_ti2v_5b/block0"
foreach ($frames in 9,33) {
    $tokens = ((($frames-1)/4)+1)*40
    $ref = "$r/full_ref_qkp_bf16_frames$frames"
    python compiler/tools/wan_ti2v_block_reference.py --weights $w --out $ref --frames $frames --attention-precision bf16_qkp
    python compiler/tests/wan_ti2v_reference_test.py ../outputs/wan2_2_ti2v_5b/upstream/model.py $w $ref
    python compiler/tests/wan_pre_ffn_test.py --full-block --reference $ref --out "$r/full_block_$tokens"
}
```
