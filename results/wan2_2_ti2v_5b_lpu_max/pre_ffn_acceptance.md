# Wan2.2-TI2V-5B 第 0 层 · FFN 前验收

目标为 LPU-MAX（20×16 lane、1 GHz、1.2 TB/s、FIFO SXM）。使用官方第 0 层权重，线性层为 W8A16，序列长度为 120 和 360，文本长度为 512，24 个头，每头 128 维。测试使用固定种子的 block 边界输入，无持久状态。FFN 输入为 cross-attention 残差经过归一化和时间条件调制后的 FP32 张量，形状为 `[1,S,3072]`。

## 运行结果

每个设备用例各自编译并执行一个 raw-macro 程序。每个目录的 `summary.json` 记录数值和运行计数，`pipeline.html` 与 `runtime.pipeline.csv` 来自实际 CModel 执行，`runtime_icu_programs/index.csv` 指向各 ICU 的程序。独立用例的输入传输、初始化和诊断回读会重复发生，各段耗时不能直接相加计算整层时延。

### 从 block 输入到 FFN 入口

下表列出已完成的整图运行。所有计时单位为拍，1 GHz 下每拍为 1 ns。执行一列为计算排程经过的周期，包含算子之间的空闲。输入、外存等待和 iMEM 换页计入输出就绪，读取输出用于验证的时间另列。

| 视频 token | 排程 | 初始输入 | 执行 | 外存等待 | iMEM 换页 | 输出就绪 | 诊断回读 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 120 | 原排程 | 82,886 | 1,352,661 | 3,580 | 1,965 | 1,441,092 | 23,700 |
| 120 | 优化后 | 82,886 | 1,244,682 | 3,580 | 1,965 | 1,333,113 | 23,700 |
| 360 | 原排程 | 120,227 | 2,588,325 | 15,465 | 28,395 | 2,752,412 | 40,352 |
| 360 | 优化后 | 120,227 | 2,429,795 | 20,385 | 28,395 | 2,598,802 | 40,352 |

两组输出在优化前后均逐字节相同。120 token 的输出提前 107,979 拍（7.49%）就绪，权重页等待保持 3,580 拍。360 token 的计算排程缩短 158,530 拍，权重页等待增加 4,920 拍，输出净提前 153,610 拍（5.58%）。两组运行的 host 计算计数均为零。

| 视频 token | 排程 | 硬件顺序 W8 超差数 / 输出元素 | 硬件顺序 W8 相对 L2 | PyTorch W8 相对 L2 | FP32 相对 L2 |
|---:|---|---:|---:|---:|---:|
| 120 | 原排程 | 0 / 368,640 | 0.00000% | 0.12445% | 1.62615% |
| 120 | 优化后 | 0 / 368,640 | 0.00000% | 0.12445% | 1.62615% |
| 360 | 原排程 | 0 / 1,105,920 | 0.00000% | 0.11921% | 1.47132% |
| 360 | 优化后 | 0 / 1,105,920 | 0.00000% | 0.11921% | 1.47132% |

- 120 token 原排程。[流水图](pre_ffn_120/integrated/pipeline.html) · [流水 CSV](pre_ffn_120/integrated/runtime.pipeline.csv) · [实际 ICU 队列索引](pre_ffn_120/integrated/runtime_icu_programs/index.csv) · [数值及分项计时](pre_ffn_120/integrated/summary.json)
- 120 token 优化后。[流水图](pre_ffn_120/integrated_pv_prefetch/pipeline.html) · [流水 CSV](pre_ffn_120/integrated_pv_prefetch/runtime.pipeline.csv) · [实际 ICU 队列索引](pre_ffn_120/integrated_pv_prefetch/runtime_icu_programs/index.csv) · [数值及分项计时](pre_ffn_120/integrated_pv_prefetch/summary.json)
- 360 token 原排程。[流水图](pre_ffn_360/integrated/pipeline.html) · [流水 CSV](pre_ffn_360/integrated/runtime.pipeline.csv) · [实际 ICU 队列索引](pre_ffn_360/integrated/runtime_icu_programs/index.csv) · [数值及分项计时](pre_ffn_360/integrated/summary.json)
- 360 token 优化后。[流水图](pre_ffn_360/integrated_pv_prefetch/pipeline.html) · [流水 CSV](pre_ffn_360/integrated_pv_prefetch/runtime.pipeline.csv) · [实际 ICU 队列索引](pre_ffn_360/integrated_pv_prefetch/runtime_icu_programs/index.csv) · [数值及分项计时](pre_ffn_360/integrated_pv_prefetch/summary.json)

| 同条件 Q/K/V 对照（拍） | 120 token | 360 token |
|---|---:|---:|
| 优化前输出就绪 | 123,263 | 251,853 |
| 优化后输出就绪 | 119,823 | 244,980 |
| 初始输入 | 10,503 | 27,637 |
| 计算执行 | 104,234 | 209,572 |
| 权重页运行时等待 | 5,086 | 7,771 |
| 另计诊断回读 | 25,170 | 57,858 |

Q/K 归一化的 SXM 输出通过 MEM 写旁路送 VXM，在保存转置结果的同时开始平方和归约。两组长度下的三个输出与各自的优化前输出逐字节相同。上面的两种整图排程都已包含这项旁路，Q/K/V 独立测试的节省量单独统计。[120 token 流水](pre_ffn_120/qkv/pipeline.html) · [360 token 流水](pre_ffn_360/qkv/pipeline.html)

在调整 PV 队列布局前，还用 120×512 的交叉注意力单头对比了 Q/K 舍入的位置。在同样的 8,361 拍输入开销下，先转置再转 BF16 的实际执行为 28,146 拍，提前转 BF16 再转置为 29,690 拍。两者的 context 都通过同精度验收，保留前一种排程。

PV 的当前 P 块和下一块 V 优先分配到不同 MEM 队列。两个 MXM 权重缓冲轮换，计算当前 PV 块时可以装载下一块 V。转置尾块直接把有效行和常驻的零行送入 SXM FIFO，省去补零前的整块 MEM 拷贝。四种形状在优化前后的设备输出均逐字节一致。下表的就绪周期包含初始 C2C 输入。[同条件对照与输出哈希](pre_ffn_pv_overlap.json)

| 单头用例 | 原就绪周期 | 优化后就绪周期 | 各查询块中 V 装载和 PV 计算同时执行的拍数 |
|---|---:|---:|---|
| self 120×120 | 18,577 | 16,837 | 仅一块 V |
| cross 120×512 | 36,507 | 32,203 | 114 |
| self 360×360 | 49,515 | 45,319 | 128、34 |
| cross 360×512 | 55,779 | 49,759 | 128、34 |

以 cross 360×512 为例，单独改 MEM 队列分配后是 55,583 拍，结合 FIFO 补零后是 49,759 拍。另用关闭重叠的目标配置编译 cross 120×512，两个 V 块都使用 MXM 缓冲 0，四段指令依次为装载（20102–20229）、计算（20236–20355）、装载（20362–20489）、计算（20496–20615）。

在整图已通过 ICU 展开等价校验的排程中，按「每个头、每个查询块的 PV」统计下一块 V 装载与当前 PV 计算的区间交集。120 token 自注意力的 V 仅一块。其余三组均用上了双缓冲。

| 视频 token | 算子 | 可重叠的 PV 块边界 | 原排程实际重叠 | 优化后实际重叠 | 原 / 新总重叠拍数 |
|---:|---|---:|---:|---:|---:|
| 120 | 交叉注意力 | 24 | 7 | 24 | 800 / 2,739 |
| 360 | 自注意力 | 48 | 39 | 48 | 2,889 / 3,835 |
| 360 | 交叉注意力 | 48 | 41 | 48 | 3,381 / 3,895 |

同条件的整图静态排程从 1,352,565 降至 1,244,586 拍（120 token），从 2,588,229 降至 2,429,699 拍（360 token）。前表的设备输出就绪周期另计输入、运行时等待及指令换页。

## 边界与参考

- 设备 Q/K/V 从已调制的 self-attention 输入开始。文本 K/V 从已投影的文本开始。O projection 的分段测试从给定的 attention context 开始，同时提供残差和通道调制参数。
- `self_output_tail` 把 self O、门控、残差和 cross 输入 LayerNorm 连在一个设备程序中。`cross_output_tail` 把 cross O、残差和 FFN 输入 LayerNorm 连在一个程序中。`self_output_to_cross_q` 进一步把 self 输出链的归一化结果以 BF16 直接交给 cross Q projection。
- 两组 CPU FP32 基准已和官方 block 的 FFN 入口前向钩子核对，最大绝对差均为零。[120 token 官方核对](pre_ffn_ref_qkp_bf16_frames9/upstream_check.json) · [360 token 官方核对](pre_ffn_ref_qkp_bf16_frames33/upstream_check.json)
- 线性层正式参考独立计算 W8 反量化并按硬件 K tile 顺序做 FP32 累加。逐元素容差为 `2e-5 + 0.008 × |reference|`，相对 L2 上限为 0.001。各阶段另报相对 PyTorch W8 和原始 FP32 的偏差。
- Self 和 cross attention 入 MXM 的 Q、K、P、V 都采用 BF16。QKᵀ 和 PV 在 MXM 上按 K tile 做 FP32 累加，softmax 的分数、归约和中间存储为 FP32。VXM 的 exp 和 reciprocal 使用硬件 FP16 LUT。CPU 验收独立实现了这些舍入及查表规则，另列 PyTorch W8 和官方 FP32 的差异。
- 从 Q/K/V 至 context 的四个单头设备用例，在 120×120、120×512、360×360、360×512 上和同精度参考逐元素相同。相对官方 FP32 context 的 L2 差异依次为 2.269%、2.865%、2.490%、3.875%，包含 W8 投影误差。[120 自注意力](pre_ffn_120/self_attention_head0/pipeline.html) · [120 交叉注意力](pre_ffn_120/cross_attention_head0/pipeline.html) · [360 自注意力](pre_ffn_360/self_attention_head0/pipeline.html) · [360 交叉注意力](pre_ffn_360/cross_attention_head0/pipeline.html)
- 整图从 FP32 hidden、BF16 projected text、FP32 projected timestep 和第 0 层参数开始。时间条件与层内 modulation 的相加、两段 attention、两个输出投影、残差以及 FFN 前调制都在设备图内。每组长度的 `integrated` 保留原排程，`integrated_pv_prefetch` 记录调整 PV 队列及 FIFO 补零后的完整程序。

## 复现

在 `FTLPU-SOFTWARE` 根目录使用已有 PyTorch 环境和 `build-mlir-vs2026`。本次使用官方 revision `921dbaf3f1674a56f47e83fb80a34bac8a8f203e` 的第 0 层权重，测试会核对 checkpoint 的 SHA-256。下例默认使用 `build-max`、`../FTLPU-CMODEL/config/ftlpu-max.json` 和 `../outputs/wan2_2_ti2v_5b/block0`。将第一组参数换为 360 和 33 即可复现另一组。

```powershell
$target = (Resolve-Path ../FTLPU-CMODEL/config/ftlpu-max.json).Path
$mlir = (Resolve-Path build-mlir-vs2026/lib/cmake/mlir).Path
tools/build_vs2026.cmd -S . -B build-max -G Ninja -DCMAKE_BUILD_TYPE=Release -DFTLPU_BUILD_COMPILER=ON "-DFTLPU_HARDWARE_CONFIG=$target" "-DFTLPU_MLIR_DIR=$mlir"
tools/build_vs2026.cmd --build build-max --target ftlpu_graph_compile ftlpu_opt ftlpu_translate compiled_stage_file_runner ftlpu_icu_program_export --parallel 3
$s = 120
$frames = 9
$root = "results/wan2_2_ti2v_5b_lpu_max"
$ref = "$root/pre_ffn_ref_qkp_bf16_frames$frames"
$run = "$root/pre_ffn_$s"
$weights = "../outputs/wan2_2_ti2v_5b/block0"
python compiler/tools/wan_ti2v_block_reference.py --weights $weights --out $ref --frames $frames --stop-before-ffn --attention-precision bf16_qkp
python compiler/tests/wan_ti2v_reference_test.py ../outputs/wan2_2_ti2v_5b/upstream/model.py $weights $ref
python compiler/tests/wan_pre_ffn_test.py --reference $ref --out "$run/integrated_pv_prefetch"
foreach ($a in "self","cross") {
    python compiler/tests/wan_bf16_attention_test.py --attention $a --reference $ref --out "$run/${a}_attention_head0"
}
# 下面的独立回归保留原始 FP32 SDPA 输入边界，便于同条件对照。
$ref = "$root/pre_ffn_ref_frames$frames"
python compiler/tests/wan_qkv_runtime_test.py --reference $ref --out "$run/qkv"
python compiler/tests/wan_qkv_runtime_test.py --branch text_kv --reference $ref --out "$run/text_kv"
python compiler/tests/wan_qkv_runtime_test.py --branch cross_q --reference $ref --out "$run/cross_q"
foreach ($a in "self","cross") {
    python compiler/tests/wan_attention_softmax_test.py --attention $a --reference $ref --out "$run/${a}_softmax_head0"
    python compiler/tests/wan_attention_output_tail_test.py --attention $a --reference $ref --out "$run/${a}_output_tail"
}
python compiler/tests/wan_attention_output_tail_test.py --attention self --through-cross-query --reference $ref --out "$run/self_output_to_cross_q"
python compiler/tests/wan_pre_ffn_norm_test.py --site ffn_input --reference $ref --out "$run/ffn_input"
```
