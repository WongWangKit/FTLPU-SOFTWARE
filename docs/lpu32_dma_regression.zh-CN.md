# LPU32 上的 DMA、DDR 模型回归

**11 组完成配对。迁移前后输出和持久状态逐字节一致，MXM、VXM 实际有效槽周期相同。** 两个完整尺寸 decoder 单层的总周期增加 37.34%～40.86%，增量来自数据等待和指令装载、启动。DeepSeek 缩小版 Pre-MoE 另有两项在两侧都无法编译，未计入通过组。

本轮比较旧 DMA + FLAT 和详细 DMA + BANKED。使用本次迁移基线 CModel `e0a63a7` 和新分支 `4bfa3f5` 完全相同的 `config/ftlpu-lpu32.json`，SHA-256 为 `d81fa3e06748c463a9a7708dbc4b6b2405ad9961d9fc7ae4fe971d1281ef05cb`。两边都是 500 MHz、51.2 GB/s、每 bank 8192 行、SXM `mem-buffered`、每侧 1 个 32×32 MXM、总计 16 个 VXM 算术槽。硬件队列、iMEM、MEM、SR 与 FU 约束保持原值。本机原 CModel 主工作树仍在更早的 `e2b409b`，其 JSON 版本不同。本次没有改动该工作树。

## 验收边界

| 标记 | 模型或模块 | 输入与输出 | 跨调用状态 |
|---|---|---|---|
| Q25 | Qwen2.5-1.5B 完整 decoder 单层，H1536、FFN 8960、Q12/KV2、D128 | B1，BF16 [T,1536] → [T,1536]，带 QKV 偏置 | BF16 K、V 各 [256,2,128] |
| Q3 | Qwen3-0.6B 完整 decoder 单层，H1024、FFN 3072、Q16/KV8、D128 | B1，BF16 [T,1024] → [T,1024]，含 Q/K Norm | BF16 K、V 各 [64,8,128] |
| Q3 小 | 现有 Qwen3 缩小夹具，H128、FFN 256、Q2/KV1、D128 | B1，BF16 [T,128] → [T,128] | BF16 K、V 各 [64,1,128] |
| GDN | 两头 Gated Delta Rule，D32 | BF16 Q/K/V [T,64]，FP32 decay、beta [T,2] → BF16 [T,64] | FP32 [64,32] |
| GDN+卷积 | 两头递归加因果 depthwise Conv1D，卷积核长 4 | BF16 x [T,32]、V [T,64]，同上门控和输出，BF16 卷积权重 | 同上，另有 BF16 [3,32] 卷积历史 |

- P32 是 32 个输入 token。D1 使用实际 P32 状态并追加 1 个 token。Qwen 两阶段分开启动 ModelSession，使用 `FTLPU_FILE_RUNNER_KV_PREFIX` 传递设备产生的缓存文件。单独的 Q3 小连续用例在同一个 ModelSession 里完成 P32 和连续三步 Decode，使用 `--kv-chain`，无逐步主机回灌。GDN 计时取 `--verify-ddr` 的实际生产端和消费端，状态经共享 DDR 交接。
- Qwen 采用已有确定性合成 W8A16 夹具，INT8 权重和 BF16 激活，NMX2 点积采用 FP32 累加。用显式 Kernel IR 走固定 ABI 公共 lowering 和 ModelSession。GDN 走 `torch.export`、统一导入和 C++ 编译器。全部通过组都运行实际设备指令，`host_operations=0`。Qwen 固定 ABI 走原有 native attention，含 MEM Macro、NMX2、NVX1 以及原生 LocalTranspose / VectorRotate。GDN 使用公共图后端。没有启用实验性 NVX2。
- 范围是完整单层和状态模块，未执行官方 checkpoint、堆叠整模、长上下文或 Triton 调优。现有协作看板中的 Qwen4、DeepSeek 标准配置使用 FIFO，MiniMax H3 使用 MAX。归档的 Q25-P 另用 prefill-1stream。保留这些不同配置及其负责人的原记录，本轮结果独立登记。

## 结果与计时

下表箭头左侧为迁移前，右侧为迁移后。所有周期取实际 runtime pipeline。所有组均校验两侧的输入、输出和持久状态，逐文件比较 SHA-256。逻辑 MAC 仅计模型矩阵乘，包括 QK 和 PV 的实际逻辑尺寸，排除补齐。

| 用例 | 总周期 | 增幅 | 数据等待 | 净周期 | 迁移后 iMEM 装载 + 启动 | 计算段¹ |
|---|---:|---:|---:|---:|---:|---:|
| Q25 P32 | 11,690,753 → 16,457,367 | +40.77% | 8,341,917 → 11,605,081 | 3,348,836 → 4,852,286 | 1,482,146 + 21,304 | 3,348,836 |
| Q25 D1 | 6,173,024 → 8,655,882 | +40.22% | 4,442,841 → 6,177,744 | 1,730,183 → 2,478,138 | 735,355 + 12,600 | 1,730,183 |
| Q3 P32 | 2,663,449 → 3,657,915 | +37.34% | 1,515,441 → 2,096,001 | 1,148,008 → 1,561,914 | 405,354 + 8,552 | 1,148,008 |
| Q3 D1 | 2,389,694 → 3,366,080 | +40.86% | 1,512,566 → 2,093,785 | 877,128 → 1,272,295 | 386,638 + 8,529 | 877,128 |
| Q3 小 P32 | 118,807 → 153,774 | +29.43% | 23,384 → 29,753 | 95,423 → 124,021 | 27,610 + 988 | 95,423 |
| Q3 小 D1 | 79,214 → 116,085 | +46.55% | 23,000 → 29,608 | 56,214 → 86,477 | 29,283 + 980 | 56,214 |
| Q3 小 · 连续 | 359,148 → 504,186 | +40.38% | 92,227 → 118,738 | 264,383 → 384,785 | 116,474 + 3,928 | 264,383 |
| GDN P32 | 123,479 → 160,309 | +29.83% | 14,024 → 19,671 | 108,915 → 140,446 | 31,454 + 77 | 108,915 |
| GDN D1 | 4,373 → 7,797 | +78.30% | 982 → 1,112 | 3,391 → 6,685 | 3,239 + 55 | 3,391 |
| GDN+卷积 P32 | 195,069 → 242,731 | +24.43% | 6,967 → 7,959 | 187,570 → 234,566 | 46,908 + 88 | 187,570 |
| GDN+卷积 D1 | 26,574 → 44,295 | +66.69% | 1,319 → 1,727 | 25,255 → 42,568 | 17,258 + 55 | 25,255 |

¹ 计算段为净窗口扣除装载与启动，保留 MEM、SR 和调度空泡。各组两侧相同。旧模型未计入这两项启动开销。两侧有效计算槽周期相同。利用率下降来自计时分母变大。

### MXM 和 VXM 利用率

两组分母分别见上表的总周期与净周期。每项为实测活跃槽周期除以对应物理单元数与窗口拍数之积。

| 用例 | 含外存 MXM | 含外存 VXM | 净 MXM | 净 VXM |
|---|---:|---:|---:|---:|
| Q25 P32 | 6.2671% → 4.4519% | 0.0848% → 0.0603% | 21.8784% → 15.0995% | 0.2962% → 0.2044% |
| Q25 D1 | 0.3958% → 0.2823% | 0.0219% → 0.0156% | 1.4121% → 0.9859% | 0.0783% → 0.0546% |
| Q3 P32 | 9.3040% → 6.7746% | 0.2535% → 0.1846% | 21.5859% → 15.8657% | 0.5881% → 0.4323% |
| Q3 D1 | 0.4098% → 0.2909% | 0.0780% → 0.0554% | 1.1164% → 0.7696% | 0.2125% → 0.1465% |
| Q3 小 P32 | 2.8012% → 2.1642% | 0.6301% → 0.4868% | 3.4876% → 2.6834% | 0.7845% → 0.6036% |
| Q3 小 D1 | 0.4545% → 0.3101% | 0.2911% → 0.1987% | 0.6404% → 0.4163% | 0.4103% → 0.2667% |
| Q3 小 · 连续 | 1.2273% → 0.8743% | 0.4023% → 0.2866% | 1.6673% → 1.1456% | 0.5466% → 0.3755% |
| GDN P32 | 0.0000% → 0.0000% | 1.5160% → 1.1677% | 0.0000% → 0.0000% | 1.7188% → 1.3329% |
| GDN D1 | 0.0000% → 0.0000% | 1.3378% → 0.7503% | 0.0000% → 0.0000% | 1.7252% → 0.8751% |
| GDN+卷积 P32 | 0.0000% → 0.0000% | 1.4374% → 1.1552% | 0.0000% → 0.0000% | 1.4949% → 1.1954% |
| GDN+卷积 D1 | 0.0000% → 0.0000% | 0.4610% → 0.2766% | 0.0000% → 0.0000% | 0.4851% → 0.2878% |

### 实际工作量与有效 MAC

有效 MAC 利用率为逻辑 MAC 数除以 2048 和相应窗口拍数的乘积。GDN 的这两条路径只使用 VXM。最后两列统计每侧实际执行的块数及各块活跃队列程序总数，重复执行计入次数。

| 用例 | MXM 槽拍 | VXM 槽拍 | 逻辑 MAC | 含外存有效 MAC | 净有效 MAC | 块数 | 活跃 ICU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q25 P32 | 1,465,344 | 158,692 | 1,500,512,256 | 6.2671% → 4.4519% | 21.8784% → 15.0995% | 276 | 6,572 |
| Q25 D1 | 48,864 | 21,668 | 46,894,080 | 0.3709% → 0.2645% | 1.3234% → 0.9240% | 167 | 3,953 |
| Q3 P32 | 495,616 | 108,028 | 507,510,784 | 9.3040% → 6.7746% | 21.5859% → 15.8657% | 121 | 3,206 |
| Q3 D1 | 19,584 | 29,820 | 15,863,808 | 0.3241% → 0.2301% | 0.8831% → 0.6088% | 121 | 3,174 |
| Q3 小 P32 | 6,656 | 11,978 | 6,815,744 | 2.8012% → 2.1642% | 3.4876% → 2.6834% | 18 | 483 |
| Q3 小 D1 | 720 | 3,690 | 213,504 | 0.1316% → 0.0898% | 0.1855% → 0.1206% | 18 | 479 |
| Q3 小 · 连续 | 8,816 | 23,120 | 7,457,792 | 1.0139% → 0.7223% | 1.3774% → 0.9464% | 72 | 1,920 |
| GDN P32 | 0 | 29,952 | — | — | — | 1 | 84 |
| GDN D1 | 0 | 936 | — | — | — | 1 | 84 |
| GDN+卷积 P32 | 0 | 44,864 | — | — | — | 1 | 126 |
| GDN+卷积 D1 | 0 | 1,960 | — | — | — | 1 | 126 |

### 外存等待分解与回读

总窗口从首次输入或状态装载到最后一个输出和状态就绪。净窗口取 Session.Invocation 区间并集，仅扣除明确标记为 ICU.PageReadyWait 且 MXM、VXM 同时空闲的周期。此次该等待各组均为 0。并发传输按区间并集计时，和计算重叠的部分保留在净窗口。ICU.ImemLoadWait 和 ProgramLoad、ProgramStart 的并集相同，只计一次，保留在净窗口。

数据等待 = 输入与状态读入 + 调用外权重预取 + 状态写回 + 空闲页等待。段间诊断回读计入总时间，末次就绪之后的诊断回读单列。GDN 通过实际 DDR 存储指令的批次时间区分状态写入和普通输出回读。所有行均满足总周期 = 净周期 + 数据等待 + 段间回读，未归类差额为 0。

| 用例 | 输入和状态读入 | 调用外权重 | 状态写回 | 段间回读 | 末次诊断回读 |
|---|---:|---:|---:|---:|---:|
| Q25 P32 | 17,818 → 25,176 | 8,307,637 → 11,572,362 | 16,462 → 7,543 | 0 → 0 | 28,162 → 4,071 |
| Q25 D1 | 13,322 → 18,756 | 4,413,058 → 6,151,658 | 16,461 → 7,330 | 0 → 0 | 885 → 170 |
| Q3 P32 | 16,001 → 22,636 | 1,482,985 → 2,065,815 | 16,455 → 7,550 | 0 → 0 | 18,739 → 2,846 |
| Q3 D1 | 12,977 → 18,366 | 1,483,128 → 2,067,856 | 16,461 → 7,563 | 0 → 0 | 592 → 133 |
| Q3 小 P32 | 21,262 → 28,817 | 0 → 0 | 2,122 → 936 | 0 → 0 | 2,336 → 539 |
| Q3 小 D1 | 20,876 → 28,492 | 0 → 0 | 2,124 → 1,116 | 0 → 0 | 102 → 62 |
| Q3 小 · 连续 | 83,741 → 114,865 | 0 → 0 | 8,486 → 3,873 | 2,538 → 663 | 102 → 63 |
| GDN P32 | 13,537 → 19,246 | 0 → 0 | 487 → 425 | 540 → 192 | 0 → 0 |
| GDN D1 | 982 → 1,112 | 0 → 0 | 0 → 0 | 0 → 0 | 539 → 326 |
| GDN+卷积 P32 | 5,496 → 7,458 | 0 → 0 | 1,471 → 501 | 532 → 206 | 0 → 0 |
| GDN+卷积 D1 | 1,319 → 1,727 | 0 → 0 | 0 → 0 | 0 → 0 | 1,536 → 567 |

## 数值与状态

两侧各项误差相同，所有列出的隐藏输出及持久状态在迁移前后均逐字节一致。NRMSE 采用输出差的 L2 范数除以参考的 L2 范数。表中 K/V 的原参考差异按键和值分别计数，硬件参考按每条路径的实际舍入次序独立计算。

| 用例 | 隐藏 NRMSE | 隐藏最大绝对误差 | 与原数值参考不同的 K/V 字 | 硬件参考 K/V 错字 |
|---|---:|---:|---:|---:|
| Q25 P32 | 0.02640% | 0.00390625 | 1,653 / 596，各 8,192 个新字 | 0 / 0 |
| Q25 D1 | 0.03373% | 0.00390625 | 50 / 3，各 256 个新字 | 0 / 0 |
| Q3 P32 | 0.04629% | 0.015625 | 5 / 13，各 32,768 个有效字 | 0 / 0 |
| Q3 D1 | 0.09528% | 0.0078125 | 5 / 13，各 33,792 个有效字 | 0 / 0 |
| Q3 小 P32 | 0.00755% | 0.00390625 | 0 / 0，各 4,096 个有效字 | 仅核对原参考 |
| Q3 小 D1 | 0.00000% | 0 | 0 / 0，各 4,224 个有效字 | 仅核对原参考 |

- Q25 延用原验收条件。误差超过 `0.25 + 0.05 × abs(ref)` 的比例至多 0.1%，MAE 不超过 0.075，最大误差不超过 32，隐藏输出 P99 不超过 0.5。所有比较项超限点均为 0。D1 只统计本步新增的 K/V，另比对 32 个历史位置的全部字节。未用缓存要求全零。
- 原 Q25 参考对平方和先做 BF16 舍入并使用 FP16 查表，且将偏置融入旋转乘积。原生路径对平方和保留 FP32 并使用 Special1，先做 BF16 BiasAdd，再做 FP32 旋转乘加，最后收窄至 BF16。保留两种比较。独立核对在 `q25-analysis/`，回归内置在 `qwen2_5_native_cache_test.py`。
- Q3 要求 NRMSE < 3%。原 NumPy 和硬件的 RMS 归约与倒平方根计算顺序有差异，完整尺寸 K、V 最大分别差 1、2 ULP。按原生算术复核所有有效字，另检查不变前缀与全零尾部。Q3 小原参考 K/V 精确匹配，连续三步的隐藏 NRMSE 均为 0。
- GDN 两种模块的输出、FP32 递归状态和适用时的 BF16 历史均与 PyTorch 精确相等。输出和状态仍按原 2e-5 和 1e-6 绝对阈值判定，历史按零容差。设备 DDR 交接重放的输出与单步基准逐字节一致。

## 周期变化的来源

Q25 P32 的总周期从 11,690,753 增到 16,457,367，新增的 4,766,614 拍中，数据等待占 3,263,164 拍，指令装载和启动占 1,503,450 拍。D1 对应增量为 2,482,858 拍，分别来自 1,734,903 拍和 747,955 拍。两版 P32 都有 354 次权重页预取，共 88,080,384 B。D1 都有 189 次，共 46,792,704 B。Q3 完整单层的两阶段均为 64 次、15,728,640 B。

本轮按旧版与新版整体配对。权重预取大多在执行块外完成，所以单看 `weight_page_runtime_wait_cycles=0` 会漏计大部分传输。指令装载与启动由新版明确计时。两项变化一起影响延迟，不能把全部增幅归给 DDR bank 冲突。诊断回读明显缩短，因其在输出就绪后单列，不抵消总周期的增加。

## 问题和处置

- 修复旧 Q25 测试入口对过时 IR 和 runner 的依赖。WS 设备执行使用匹配夹具缩放因子的 P32 / D1 Kernel，直接编译并验证 ICU。旧 WS 分桶工具只产出编译清单，`past=32` 已实编，未计为设备通过。旧 IS 入口保留，本轮没有跑 IS。
- 修复 VXM 统计漏掉原生算术的问题。8 条控制队列各服务两列，按 16 个实际算术槽计数，排除 bypass。修复 ICU 导出对 MEM 对角读写宏缺失的操作名。对先前导出的受影响块，用原 `result.runtime.ftlpu` 重新导出，验证原始 iMEM 和索引哈希不变，再核查各活跃队列。不同版本的链接镜像和 ICU CSV 可能不同，例如 DMA 流路由发生了变化。
- 修复 FX 入口强制 FIFO 的问题，核对编译目标和每个 runtime 实例报告的架构。标准看板的 FIFO 限制保持。GDN+卷积原路径在两侧均因 FIFO 转置失败。为 MEM 缓冲目标补齐公共 C++ 标量广播权重、视图分配、生命周期、调度和 DDR 状态映射。双状态实际读取 256 个递归状态字和 192 个广播布局的历史字，每字 32 B。逻辑状态文件分别是 8192 B、192 B。
- **GDN+卷积的对照条件**。旧版原样无法产生数值和时延，表中两侧都应用同一套 GDN 修复，仅保留 DMA、DDR 迁移差异。其他组使用原基线执行。未将首次失败当作性能样本。
- **未通过的 DeepSeek V4.1 缩小版 Pre-MoE**。两侧的 T32、B4 past3 + 1 均在 Schedule 到 Command 的 SXM 宏物化处被拒绝，日志为 `only FIFO transpose supports packed SXM macros`。H64、FP8 权重与 E8M0 缩放的两条连接图分别要求 136、144 个整块转置。MEM 缓冲的 LocalTranspose 一次处理分组的 8×8，无法用一条指令表达 32×32。固定 ABI 的分步对角读写和旋转不能原样塞进连接图的 raw-macro。要支持该组合还需在公共 Plan、Tensor 和 Schedule 中实现分块转置及其暂存、路由、容量和时序校验。本轮保留拒绝，不切 FIFO、不通过 host 替代，不填虚构的数值和时延。

## 构建与复现

在 SOFTWARE 的 `codex/dma-hz-port` 工作树执行。下面用本机配对目录名，可换为相应版本的干净构建目录。两个工具链都需要同一份硬件 JSON、LLVM/MLIR、`ftlpu-compile`、`ftlpu_opt`、`compiled_stage_file_runner` 和 `ftlpu_icu_program_export`。测试驱动取本分支，数值输入由同一驱动分别生成。性能只比较设备拍数。

| 工具目录 | SOFTWARE / CModel | 模式 |
|---|---|---|
| `../paired-before` | `dd48a4f` / `e0a63a7` | 旧版 DMA，`FTLPU_DDR_TIMING=FLAT` |
| `../paired-after` | `9a4291e` / `4bfa3f5` | `FTLPU_DETAILED_DMA=ON`，`FTLPU_DDR_TIMING=BANKED` |
| `../gb` | 同一旧版，另应用 `3a7eb72` 的公共 GDN 编译和运行时改动 | 旧版 DMA + FLAT，仅用于带卷积组 |
| `../gd3` | 同一新版，包含 `3a7eb72` | 详细 DMA + BANKED，仅用于带卷积组 |

两侧导出器均包含 `e265da2` 的对角宏名称修复。主基线工具基于 MSVC /O2，`gb` 为 /O1，新版编译器 /Od、运行时 /O1。`paired-before`、`paired-after`、`gd3` 下的 `manifest.json` 列出各程序来源和哈希。运行时 SOFTWARE 测试驱动有未提交修改。最终驱动和统计工具已记录到 `50f6657`。前后构建均使用 `-DFTLPU_CMODEL_DIR=<对应源码> -DFTLPU_HARDWARE_CONFIG=<同一份 JSON>`。以下命令需 Python 的 NumPy、PyTorch 等测试依赖，并使用空输出目录。

~~~powershell
# 在本机 FTLPU-SOFTWARE/out/dma27/sw 下运行
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = (Resolve-Path ../../../.cache/frontend-python).Path
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = "1"
$cfg = (Resolve-Path ../../../../FTLPU-CMODEL/out/dma-hz-port/config/ftlpu-lpu32.json).Path
$dest = "$PWD/tmp/dma32-repro"
if (Test-Path $dest) { throw "Use a fresh destination" }
function Invoke-RegressionPython {
    python -X utf8 -B @args
    if ($LASTEXITCODE) { throw "Regression failed" }
}
foreach ($side in 'before','after') {
    $build = "../paired-$side"
    $history = if ($side -eq 'before') { '../gb' } else { '../gd3' }
    $out = "$dest/$side"
    $device = @('--target-config', $cfg, '--compile', "$build/compiler/ftlpu-compile.exe",
        '--runner', "$build/runtime/compiled_stage_file_runner.exe",
        '--exporter', "$build/runtime/ftlpu_icu_program_export.exe")
    Invoke-RegressionPython compiler/tests/qwen2_5_native_cache_test.py @device --suite both --out "$out/q25"
    Invoke-RegressionPython compiler/tests/qwen3_native_cache_test.py --target-config $cfg --build $build --output-dir "$out/q3full"
    Invoke-RegressionPython compiler/tests/triton_qwen_cache_device_test.py @device --native-only --output-dir "$out/q3"
    Invoke-RegressionPython compiler/tests/triton_qwen_cache_device_test.py @device --native-only --decode-steps 3 --output-dir "$out/chain"
    Invoke-RegressionPython compiler/tests/fx_gated_delta_rule_test.py --target $cfg --build $build --verify-ddr --out "$out/recurrence"
    Invoke-RegressionPython compiler/tests/fx_gated_delta_rule_test.py --target $cfg --build $history --verify-ddr --with-history --out "$out/history"
}
Invoke-RegressionPython tools/compare_lpu32_dma.py --before "$dest/before" --after "$dest/after" --models q25 q3full q3 chain recurrence history --out "$dest/paired.json"
~~~

以下命令复现 DeepSeek 的编译阻塞。两侧均需使用各自的工具目录，输出目录保持独立。

~~~powershell
foreach ($side in 'before','after') {
    python -X utf8 -B compiler/tests/fx_model_blocks_test.py --target $cfg --build "../paired-$side" --case pre_moe --case decode --decode-batch 4 --out "$dest/$side/ds"
}
~~~

## 本机证据

运行根目录为 `tmp/dma27-models/`。下列路径均相对于该目录。构建日志在 SOFTWARE 新工作树的上一级。原始中间文件、流水和 ICU 保存在本机，不纳入 Git。

| 对象 | 目录或文件 |
|---|---|
| 汇总 | `comparison.json` 归并 `paired.json`、`history-paired.json`、`q25-paired.json`。记录输入和输出哈希、链接镜像哈希、活跃 ICU 数和摘要、原始周期、利用率、数值及差值 |
| Q25 | `{before1,after1}/q25/{prefill,decode}/`。查看 `compile.log`、`plan.mlir`、`replay.ftlpu`、`pipeline.csv`、`result.runtime.ftlpu`、`icu/<块号>/index.csv`、`icu-recheck.json`、`summary.json` |
| Q3 与 Q3 小 | `{before1,after1}/{q3full,q3}/{cache32,decode1}/`。流水、程序和摘要文件名同上。Q3 最初按 NumPy 严格比较缓存时失败，保留原 `q3full.log`。用已执行的镜像与输出按两种参考复核，Decode 单独启动并读取同侧前缀 |
| Q3 小连续 | `{before1,after1}/chain/pipeline.csv`、`summary.json`、`skip-window.log`，以及 `{prefill,decode1,decode2,decode3}/icu/<块号>/index.csv` 和各步 `result.runtime.ftlpu` |
| GDN | `{before1,after1}/recurrence/`、`{history-old3,history-new3}/history/`。查看 `t32/` 和 `t1/` 下的 `execution.json`、`summary.json`，以及 `ddr/handoff.json`、`ddr/{producer,consumer}/runtime.pipeline.csv`、`actual.runtime.ftlpu`、`runtime_icu_programs/index.csv`。生产端另有 `actual.ddr_store_icu.tsv` |
| 重放与阻塞 | `replay-gdn-{p,d}/{saved,fresh}/check.json`。GDN 双状态首次失败在 `{before1,after1}/gdn/`。DeepSeek 在 `{before1,after1}/ds/{pre_moe,decode}/compile.log` |

Q25、Q3 和 Q3 小在各自版本内直接编译与保存 Plan 重放的程序逐字节一致。GDN 双状态两阶段均经 `connected_tensor_handoff_test.py --opt` 做保存 Plan、`--fresh-plan` 和独立 Stream 重放。篡改标量广播区大小被拒绝。Q3 小跳过 Decode 窗口、Q25 更改前缀、末位和尾部非零的反例也被拒绝。

### 配套检查

- 编译器 5/5 和运行时 3/3 通过。涉及 `hf_frontend_protocol_test`、`device_schedule_replay_test`、`triton_native_device_test`、`macro_domain_lowering_test`、`ftlpu_physical_resource_calendar_test`、`native_compute_image_test`、`program_load_runtime_test`、`weight_page_builder_test`。完整输出见 `../sd-modelchecks.log`、`../sga-modelchecks.log`。
- Python 测试通过 50/50，分别为 `tools/tests/test_run_model_tests.py` 38 项、`tools/tests/test_run_fx_device_targets.py` 4 项、`tools/tests/test_compare_lpu32_dma.py` 6 项和 `compiler/tests/net_mxm_budget_test.py` 2 项。两侧 Q25 Decode doctor 通过，只作为工具检查。
- `python tools/model_status/status.py validate` 和 `build` 均通过。186 条记录，7 个组，67 条已有双窗口数据。默认看板收录 166 条档案，本机缺少的 110 个历史 CSV 链接被省略。
- 每个版本共核对 797 个执行块、20,207 个活跃队列程序。同一侧重复出现的程序按执行次数计入。配对工具按运行日志复核架构、频率、带宽和零主机计算。
- 本轮 `python tools/artifact_lifecycle/lifecycle.py scan --run tmp/dma27-models` 标记为性能基线，报告统计 1.677 GiB。按规则跳过 12 个 `weights` 目录，可清理和压缩候选均为 0，未执行清理。
