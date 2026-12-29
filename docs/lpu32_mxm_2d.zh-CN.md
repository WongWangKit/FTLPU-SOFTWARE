# LPU32 上的 NMX2 二维循环、地址归纳与权重缓冲交替

**11 项配对回归通过，两个 DeepSeek 例外单列在文末。** 四个完整尺寸单层用例的 MXM 字数比 P5 减少 90.62%～95.43%，iMEM 装载减少 24.34%～72.67%，总周期减少 5.92%～19.53%。全部 599 个实际执行的 MXM 镜像共展开 9,518,894 次操作。五流的相对发令拍和原生操作字、最终输出与持久状态均与 P5 一致。

以 Q25 P32 为例，Load、Compute 和 Backend 分别少用 167,112、251,946 和 324,872 个字。程序装载少 908,511 拍，外存数据等待少 163 拍，共节省 908,674 拍。Q25 D1 和 Q3 D1 的外存数据等待各增加 63 拍。四个用例扣除启动后的净执行时间都未变。整段 DDR 利用率随总窗口缩短而提高，权重预取窗口仍在 71.63%～76.10% 之间。P6 的收益主要来自装载开销下降。

## 对照范围

基线使用 [P5 的执行产物](lpu32_mxm_compression.zh-CN.md)，重新读取真实时间线和 ICU 文件。P6 在相同输入下重编译、重放并执行。SOFTWARE 主分支为 `96cdd01` 加本机 P4、P5 和本轮 P6。CModel 主分支为 `3efb112`，P6 增加原生 MXM 解码与发令逻辑。P5 和 P6 使用各自冻结的编译器、运行器与导出器。LPU32 均采用 500 MHz、51.2 GB/s 峰值、详细 DMA、BANKED DDR、MEM-buffered SXM、原有 iMEM 与队列容量。没有修改配置文件。P6 改变了硬件需要支持的指令语义，仅在 CModel 上验证，没有 RTL 实现或时序收敛数据。

- Q25、Q3 为 Qwen2.5-1.5B 和 Qwen3-0.6B 完整尺寸的一个 decoder 层。使用既有 Kernel IR，B1，P32 输入 32 个 token，D1 在同一版本生成的 P32 KV 上追加一个 token。合成 INT8 权重，BF16 激活与 KV，FP32 点积累加。输入与输出为 BF16 [T,H]，H 分别为 1536、1024。K/V 各 [256,2,128] 与 [64,8,128]。小 Q3 使用 H128 和 [64,1,128] 的 K/V，含单会话 P32 后连续三次 D1。未覆盖正式权重、堆叠整模、长上下文和其他硬件配置。
- GDN 为从 PyTorch 导入的双头递归模块，BF16 Q/K/V 与输出 [T,64]，FP32 门控 [T,2] 和状态 [64,32]。卷积组含 BF16 输入 [T,32]、V [T,64] 和历史 [3,32]。通过 DDR 交接状态。四项均无 MXM，用于检查其他指令未受影响。

## 指令契约

每个 Run 仍只在起始拍读取一次，执行时保留一个活跃上下文。按外层下标 `j`、内层下标 `i` 定义下列行为。

```text
inner_count = count × (per_token ? task_rows : 1)
issue_edge  = start + j × outer_interval + i × interval
acc_address = base  + j × outer_address_step + i × address_step
buffer      = (task_weight_buffer ? task_bank : word_bank) XOR (outer_buffer_toggle AND (j % 2))
```

- **P6.1** 保留 NMX2 魔数、12 字镜像头、一维字段及顺序。原生操作码未使用的 Run 头 bit 31 标记扩展。为 0 时字节布局与旧版相同。为 1 时在原有可选字段之后增加两个 32 bit 字。扩展首字的 bit 31 表示翻转，bit 30 表示带外层地址步长，低 30 位为 outer_count。第二字是 outer_interval，按相邻两次内层首拍之差计。外层计数至少为 2，且周期步长必须大于内层首末拍之差。总发令数不超过 1,048,576，末拍必须能用 32 位无符号数表示。二维 Run 在同流内独占首末拍之间的窗口。
- **P6.2** 仅 Backend 允许外层地址归纳。可选第三字为有符号 32 bit 二补码。省略时每个 tile 从同一行重新开始。内外步长可异号，安装前检查二维矩形的四角，确保每次访问都在累加器范围内。
- **P6.3** 仅 Load 和 Compute 允许权重缓冲翻转，分别作用于原生命令 bit 1 与 bit 0。每次开始新 tile 时翻转一次，内层保持不变。参数缓冲、激活流、精度和操作码其他位不会被修改。
- 新版可读旧镜像。含扩展的镜像要求匹配的新版解码器。已有旧版解码器无法执行扩展字。物理字数按实际序列计入装载、传输和容量校验。

## 编译与复用

[公共压缩器](../compiler/include/ftlpu/compiler/Native/mxm_run_compression.hpp) 在 Schedule 已确定时序后按队列处理。先合并能展平的一维序列，再匹配内层形状一致、首拍等差、缓冲相位和地址递进吻合的相邻 tile。逐项对照首个 tile，遇到操作、时距或地址模式变化即结束当前 Run。不同程序、不同单元之间不合并。动态 per-token 边界保留，硬件解码按实际绑定行数计算内层长度。映射继续保留每个逻辑 tile 的起始拍和子范围。

普通图由 [Schedule 物化](../compiler/include/ftlpu/compiler/Dialect/Schedule/IR/native_mxm_programs.hpp) 提供程序，校验与编码复用同一实现。Projection、FFN、Attention 和 MoE 沿用设备 Schedule 的公共压缩入口。模型无需开启额外开关。分片、预取和排程保持原样。运行时按实际末拍保留资源，按每个内层区间检查同步窗口。导出 CSV 每行代表一个内层序列，使用物理 run 和 outer_index 联合定位，原始二进制仍以压缩形式导出。

## 测量方法

在 [Q25 P32 的第 1 号执行段](../results/lpu32_dma/p6/final/q25/prefill/icu/1/native_mxm_runs.csv) 中，Load 从第 64 拍开始，Compute 从第 100 拍开始。两者均以 32 拍为周期，连续处理 96 个 tile，按 0、1、0、1 切换权重缓冲。Load 和 Compute 各只占一条物理 Run。Compute 在每个 tile 内连续发令 32 次，合计 3,072 次。Backend 的第 5 号 Run 从第 155 拍开始，共 46 个 tile，内层地址从 0 递增到 31，外层地址步长为 0。首个 Store 和末尾 AccOut 各自保留独立描述符。

[数值和时间线对照](../tools/compare_lpu32_dma.py) 读取每次调用的 runtime pipeline、输入、输出、持久状态和 ICU。独立的 [镜像审计](../tools/verify_lpu32_mxm.py) 从二进制展开五条流，逐条比较相对于程序起点的发令拍和原生操作字。装载变短会改变全局起始拍。按镜像独立向上对齐到 32 B，检查 DDR 传输字节的差值等于 NMX2 对齐字节的差值。压缩率按 1 − P6 字数 / P5 字数，包含 12 个镜像头字。

- 总窗口从首个输入装载到输出和状态就绪，最后诊断回读另记。净窗口取设备调用并集，扣除明确标为等待外存页且无有效计算的周期。ProgramLoad 覆盖所有队列，ProgramStart 单列。净窗口保留装载、启动和片上空泡。
- 实际 MXM Compute、VXM 有效槽拍分别除以 2 和 16 倍窗口长度。有效 MAC 使用逻辑张量乘加数除以 2048 倍窗口长度。DDR 整段利用率使用窗口实际字节数除以 102.4 B/拍和总拍数的乘积。权重窗口只计权重预取区间并集及其字节数。

## P5 → P6 实测

以下每行使用相同输入和参考。各列均按 P5 → P6 排列，计时单位为拍。

| 用例 | 总周期 | 变化 | 全部 iMEM 装载 | 装载变化 | Prime 与启动 | 外存数据等待 | 诊断回读 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q25 P32 | 4,653,900 → 3,745,226 | -19.53% | 1,250,193 → 341,682 | -72.67% | 21,782 → 21,782 | 30,933 → 30,770 | 4,093 → 4,063 |
| Q25 D1 | 2,211,065 → 1,993,256 | -9.85% | 442,404 → 224,532 | -49.25% | 12,920 → 12,920 | 24,915 → 24,978 | 170 → 171 |
| Q3 P32 | 1,545,844 → 1,391,621 | -9.98% | 360,771 → 206,674 | -42.71% | 9,031 → 9,031 | 25,865 → 25,739 | 2,849 → 2,851 |
| Q3 D1 | 1,204,498 → 1,133,247 | -5.92% | 293,027 → 221,713 | -24.34% | 9,008 → 9,008 | 24,334 → 24,397 | 132 → 133 |
| Q3 小 P32 | 132,590 → 131,399 | -0.90% | 26,782 → 25,420 | -5.09% | 988 → 988 | 9,397 → 9,568 | 525 → 370 |
| Q3 小 D1 | 95,083 → 93,865 | -1.28% | 28,665 → 27,275 | -4.85% | 980 → 980 | 9,224 → 9,396 | 62 → 62 |
| 小 Q3 P32+D1×3 | 419,664 → 415,656 | -0.96% | 112,982 → 109,115 | -3.42% | 3,928 → 3,928 | 37,722 → 37,736 | 62 → 63 |
| GDN P32 | 149,577 → 149,577 | +0.00% | 31,394 → 31,394 | +0.00% | 77 → 77 | 9,000 → 9,000 | 0 → 0 |
| GDN D1 | 7,482 → 7,482 | +0.00% | 3,082 → 3,082 | +0.00% | 55 → 55 | 954 → 954 | 329 → 329 |
| GDN+卷积 P32 | 238,831 → 238,831 | +0.00% | 46,870 → 46,870 | +0.00% | 88 → 88 | 4,097 → 4,097 | 0 → 0 |
| GDN+卷积 D1 | 43,701 → 43,701 | +0.00% | 17,060 → 17,060 | +0.00% | 55 → 55 | 1,331 → 1,331 | 724 → 724 |

### MXM 压缩与外存吞吐

| 用例 | MXM 镜像数 | 五流展开操作数 | Run 数 | 32 bit 字数 | 压缩率 | MXM 对齐字节 | DDR 整段 | 权重窗口 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q25 P32 | 260 | 5,773,638 | 259,826 → 7,200 | 782,530 → 35,798 | 95.43% | 3,134,976 → 146,688 | 19.544% → 23.507% | 75.839% → 76.094% |
| Q25 D1 | 149 | 1,612,336 | 94,712 → 3,468 | 193,498 → 12,422 | 93.58% | 775,936 → 52,224 | 21.675% → 23.689% | 74.908% → 76.025% |
| Q3 P32 | 74 | 1,502,573 | 46,826 → 1,969 | 141,353 → 9,820 | 93.05% | 567,072 → 40,576 | 11.348% → 12.236% | 71.595% → 71.633% |
| Q3 D1 | 74 | 554,589 | 32,850 → 1,828 | 67,907 → 6,371 | 90.62% | 273,184 → 27,328 | 14.353% → 15.044% | 71.970% → 71.651% |
| Q3 小 P32 | 7 | 20,197 | 656 → 200 | 2,047 → 990 | 51.64% | 8,352 → 4,096 | 3.085% → 3.081% | — |
| Q3 小 D1 | 7 | 8,841 | 622 → 196 | 1,475 → 675 | 54.24% | 6,048 → 2,880 | 4.330% → 4.354% | — |
| 小 Q3 P32+D1×3 | 28 | 46,720 | 2,522 → 788 | 6,472 → 3,015 | 53.41% | 26,496 → 12,736 | 3.918% → 3.923% | — |
| GDN P32 | 0 | 0 | — | — | — | — | 4.744% → 4.744% | — |
| GDN D1 | 0 | 0 | — | — | — | — | 5.530% → 5.530% | — |
| GDN+卷积 P32 | 0 | 0 | — | — | — | — | 1.510% → 1.510% | — |
| GDN+卷积 D1 | 0 | 0 | — | — | — | — | 2.536% → 2.536% | — |

### 每条 MXM 指令流的压缩来源

下表按 32 bit 字计数，单独列出的头部没有压缩。各流之和加头部等于上表的镜像字数。

| 用例 | Load | Compute | Parameter | Dequant | Backend | 头部 |
| --- | --- | --- | --- | --- | --- | --- |
| Q25 P32 | 172,224 → 5,112 | 258,336 → 6,390 | 724 → 724 | 3,834 → 1,032 | 344,292 → 19,420 | 3,120 |
| Q25 D1 | 91,776 → 1,360 | 91,872 → 1,384 | 498 → 498 | 1,020 → 896 | 6,544 → 6,496 | 1,788 |
| Q3 P32 | 30,976 → 1,076 | 46,464 → 1,345 | 474 → 168 | 807 → 695 | 61,744 → 5,648 | 888 |
| Q3 D1 | 31,232 → 564 | 31,360 → 596 | 164 → 164 | 423 → 383 | 3,840 → 3,776 | 888 |
| Q3 小 P32 | 416 → 100 | 624 → 125 | 42 → 22 | 75 → 65 | 806 → 594 | 84 |
| Q3 小 D1 | 448 → 60 | 464 → 64 | 18 → 18 | 45 → 41 | 416 → 408 | 84 |
| 小 Q3 P32+D1×3 | 1,760 → 280 | 2,016 → 317 | 96 → 76 | 210 → 188 | 2,054 → 1,818 | 336 |

下表只统计 P6 的物理二维描述符。翻转和 Backend 是其中的子集。P5 已经做过一维压缩。

| 用例 | 二维 Run | 缓冲翻转 Run | Backend 二维 Run | P5 每 Run 操作数 | P6 每 Run 操作数 |
| --- | --- | --- | --- | --- | --- |
| Q25 P32 | 4,126 | 2,556 | 1,444 | 22.22 | 801.89 |
| Q25 D1 | 828 | 680 | 24 | 17.02 | 464.92 |
| Q3 P32 | 1,063 | 538 | 400 | 32.09 | 763.11 |
| Q3 D1 | 354 | 282 | 32 | 16.88 | 303.39 |
| Q3 小 P32 | 104 | 50 | 42 | 30.79 | 100.98 |
| Q3 小 D1 | 38 | 30 | 4 | 14.21 | 45.11 |
| 小 Q3 P32+D1×3 | 218 | 140 | 54 | 18.52 | 59.29 |

### 实际计算槽与计时分母

每个 MXM 程序都核对了五条流的逐拍操作。表中两种窗口均计入指令装载。扣启动后净拍为净分母减 ProgramLoad 和 ProgramStart，仍含片上搬运、执行与排空。前后槽拍完全相同，只列一次。

| 用例 | 总分母 | 净分母 | 扣启动后净拍 | MXM 槽拍 | VXM 槽拍 | MXM 总 | VXM 总 | MXM 净 | VXM 净 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q25 P32 | 4,653,900 → 3,745,226 | 4,622,967 → 3,714,456 | 3,350,992 → 3,350,992 | 1,465,344 | 158,692 | 15.7432% → 19.5628% | 0.2131% → 0.2648% | 15.8485% → 19.7249% | 0.2145% → 0.2670% |
| Q25 D1 | 2,211,065 → 1,993,256 | 2,186,150 → 1,968,278 | 1,730,826 → 1,730,826 | 48,864 | 21,668 | 1.1050% → 1.2257% | 0.0612% → 0.0679% | 1.1176% → 1.2413% | 0.0619% → 0.0688% |
| Q3 P32 | 1,545,844 → 1,391,621 | 1,519,979 → 1,365,882 | 1,150,177 → 1,150,177 | 495,616 | 108,028 | 16.0306% → 17.8071% | 0.4368% → 0.4852% | 16.3034% → 18.1427% | 0.4442% → 0.4943% |
| Q3 D1 | 1,204,498 → 1,133,247 | 1,180,164 → 1,108,850 | 878,129 → 878,129 | 19,584 | 29,820 | 0.8130% → 0.8641% | 0.1547% → 0.1645% | 0.8297% → 0.8831% | 0.1579% → 0.1681% |
| Q3 小 P32 | 132,590 → 131,399 | 123,193 → 121,831 | 95,423 → 95,423 | 6,656 | 11,978 | 2.5100% → 2.5327% | 0.5646% → 0.5697% | 2.7015% → 2.7317% | 0.6077% → 0.6145% |
| Q3 小 D1 | 95,083 → 93,865 | 85,859 → 84,469 | 56,214 → 56,214 | 720 | 3,690 | 0.3786% → 0.3835% | 0.2426% → 0.2457% | 0.4193% → 0.4262% | 0.2686% → 0.2730% |
| 小 Q3 P32+D1×3 | 419,664 → 415,656 | 381,293 → 377,426 | 264,383 → 264,383 | 8,816 | 23,120 | 1.0504% → 1.0605% | 0.3443% → 0.3476% | 1.1561% → 1.1679% | 0.3790% → 0.3829% |
| GDN P32 | 149,577 → 149,577 | 140,386 → 140,386 | 108,915 → 108,915 | 0 | 29,952 | 0.0000% → 0.0000% | 1.2515% → 1.2515% | 0.0000% → 0.0000% | 1.3335% → 1.3335% |
| GDN D1 | 7,482 → 7,482 | 6,528 → 6,528 | 3,391 → 3,391 | 0 | 936 | 0.0000% → 0.0000% | 0.7819% → 0.7819% | 0.0000% → 0.0000% | 0.8961% → 0.8961% |
| GDN+卷积 P32 | 238,831 → 238,831 | 234,528 → 234,528 | 187,570 → 187,570 | 0 | 44,864 | 0.0000% → 0.0000% | 1.1741% → 1.1741% | 0.0000% → 0.0000% | 1.1956% → 1.1956% |
| GDN+卷积 D1 | 43,701 → 43,701 | 42,370 → 42,370 | 25,255 → 25,255 | 0 | 1,960 | 0.0000% → 0.0000% | 0.2803% → 0.2803% | 0.0000% → 0.0000% | 0.2891% → 0.2891% |

### 数值、逻辑 MAC 与可复核证据

两组输入、输出与持久状态逐字节相同，表中只列一次对参考的误差。Qwen 的 KV 与原生计算顺序参考逐字一致，另列相对原始浮点参考的 K/V 不同字数。连续组各步按先后顺序列出。GDN 另查递归状态和卷积历史。

| 用例 | NRMSE | 输出最大绝对误差 | 参考 K/V 不同字数 | 状态 | 有效 MAC 总 | 有效 MAC 净 | P6 本机产物 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q25 P32 | 0.02640% | 0.00390625 | 1,653 / 596 | 原生 K/V 错字 0 / 0 | 15.7432% → 19.5628% | 15.8485% → 19.7249% | [流水](../results/lpu32_dma/p6/final/q25/prefill/pipeline.csv) · [程序](../results/lpu32_dma/p6/final/q25/prefill/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p6/final/q25/prefill/icu) |
| Q25 D1 | 0.03373% | 0.00390625 | 50 / 3 | 原生 K/V 错字 0 / 0 | 1.0356% → 1.1487% | 1.0474% → 1.1633% | [流水](../results/lpu32_dma/p6/final/q25/decode/pipeline.csv) · [程序](../results/lpu32_dma/p6/final/q25/decode/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p6/final/q25/decode/icu) |
| Q3 P32 | 0.04629% | 0.015625 | 5 / 13 | 原生 K/V 错字 0 / 0 | 16.0306% → 17.8071% | 16.3034% → 18.1427% | [流水](../results/lpu32_dma/p6/final/q3full/cache32/pipeline.csv) · [程序](../results/lpu32_dma/p6/final/q3full/cache32/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p6/final/q3full/cache32/icu) |
| Q3 D1 | 0.09528% | 0.0078125 | 5 / 13 | 原生 K/V 错字 0 / 0 | 0.6431% → 0.6835% | 0.6563% → 0.6986% | [流水](../results/lpu32_dma/p6/final/q3full/decode1/pipeline.csv) · [程序](../results/lpu32_dma/p6/final/q3full/decode1/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p6/final/q3full/decode1/icu) |
| Q3 小 P32 | 0.00755% | 0.00390625 | 0 / 0 | 参考 K/V 全部一致 | 2.5100% → 2.5327% | 2.7015% → 2.7317% | [流水](../results/lpu32_dma/p6/final/q3/cache32/pipeline.csv) · [程序](../results/lpu32_dma/p6/final/q3/cache32/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p6/final/q3/cache32/icu) |
| Q3 小 D1 | 0.00000% | 0 | 0 / 0 | 参考 K/V 全部一致 | 0.1096% → 0.1111% | 0.1214% → 0.1234% | [流水](../results/lpu32_dma/p6/final/q3/decode1/pipeline.csv) · [程序](../results/lpu32_dma/p6/final/q3/decode1/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p6/final/q3/decode1/icu) |
| 小 Q3 P32+D1×3 | 0.00755% / 0.00000% / 0.00000% / 0.00000% | 0.00390625 / 0 / 0 / 0 | 0 / 0 | 参考 K/V 全部一致 | 0.8677% → 0.8761% | 0.9550% → 0.9648% | [流水](../results/lpu32_dma/p6/final/chain/pipeline.csv) · [程序0](../results/lpu32_dma/p6/final/chain/prefill/result.runtime.ftlpu) · [程序1](../results/lpu32_dma/p6/final/chain/decode1/result.runtime.ftlpu) · [程序2](../results/lpu32_dma/p6/final/chain/decode2/result.runtime.ftlpu) · [程序3](../results/lpu32_dma/p6/final/chain/decode3/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p6/final/chain) |
| GDN P32 | — | 0 | — | 递归最大误差 0 | — | — | [流水](../results/lpu32_dma/p6/final/recurrence/ddr/producer/runtime.pipeline.csv) · [程序](../results/lpu32_dma/p6/final/recurrence/ddr/producer/actual.runtime.ftlpu) · [ICU](../results/lpu32_dma/p6/final/recurrence/ddr/producer/runtime_icu_programs) |
| GDN D1 | — | 0 | — | 递归最大误差 0 | — | — | [流水](../results/lpu32_dma/p6/final/recurrence/ddr/consumer/runtime.pipeline.csv) · [程序](../results/lpu32_dma/p6/final/recurrence/ddr/consumer/actual.runtime.ftlpu) · [ICU](../results/lpu32_dma/p6/final/recurrence/ddr/consumer/runtime_icu_programs) |
| GDN+卷积 P32 | — | 0 | — | 递归最大误差 0，历史错字 0 | — | — | [流水](../results/lpu32_dma/p6/final/history/ddr/producer/runtime.pipeline.csv) · [程序](../results/lpu32_dma/p6/final/history/ddr/producer/actual.runtime.ftlpu) · [ICU](../results/lpu32_dma/p6/final/history/ddr/producer/runtime_icu_programs) |
| GDN+卷积 D1 | — | 0 | — | 递归最大误差 0，历史错字 0 | — | — | [流水](../results/lpu32_dma/p6/final/history/ddr/consumer/runtime.pipeline.csv) · [程序](../results/lpu32_dma/p6/final/history/ddr/consumer/actual.runtime.ftlpu) · [ICU](../results/lpu32_dma/p6/final/history/ddr/consumer/runtime_icu_programs) |

## 验收与复现

- [CModel 的 MXM 测试](../tmp/dma-p6/cmtests.log) 4/4 通过，覆盖整机、原生数据通路、BF16 直装和单元仿真。新增测试覆盖任务行数和缓冲绑定、内层间隔、外层空拍、正负步长、末拍、截断、越界、同流交错及错误翻转标志。
- [历史镜像兼容检查](../tmp/dma-p6/compat.log) 使用 [本机检查程序](../tmp/dma-p6/compat.cpp) 将 599 个 P5 镜像用新版 C++ 解码并重新编码，全部字节一致。再调用公共压缩器，逐条核对原始 438,014 个 Run 与新描述符的索引映射和 9,518,894 次发令。该检查独立于 P6 重新编译和运行的模型回归。
- [编译器和设备](../tmp/dma-p6/ctests.log) 14/14、[运行时](../tmp/dma-p6/runtime-tests.log) 15/15、[导出器的二进制与 CSV 一致性检查](../tmp/dma-p6/exporttests.log) 8/8 通过。Q25 P32 的[分阶段重放和负例](../tmp/dma-p6/recheck.log) 校验 Stream、Schedule、Command 的重放字节和 DMA 别名、分片数、West SR、NMX2 装载字数。连接图分别从[已保存 Plan](../tmp/dma-p6/bound-saved/check.json) 和[重新规划](../tmp/dma-p6/bound-fresh/check.json) 重放。
- [独立设备测试](../tmp/dma-p6/coverage.log) 中，非整块 N、跨页和转置 split-K 的结果全部精确一致。FFN 相对 L2 为 1.8111e-08。各例均观察到计算与 DMA 写回重叠。
- 算子映射允许同一物理 Run 关联同流的多个不重叠静态 tile。流水查看器仍拒绝重复范围、跨流和动态重复编号。[原生映射](../tmp/dma-p6/viewer-native.log)、[指令视图](../tmp/dma-p6/viewer-instructions.log)、[视口](../tmp/dma-p6/viewer-viewport.log) 三组测试通过。
- **另有两个 DeepSeek V4.1 缩小版 Pre-MoE 用例未通过编译**。H64、FP8 权重、E8M0 缩放，T32 和 B4 past3+1。[P5](../tmp/dma-p5/ds-p5.log) 和 [P6](../tmp/dma-p6/ds.log) 均在 SXM 转置宏物化时报错。该整块转置宏要求 FIFO，当前 MEM 缓冲模式尚缺分块转置的暂存和路由排程。未改目标或绕过校验，两项均无数值与时延，未计入配对回归。

在 SOFTWARE 根目录使用 MSVC 开发环境，复用本机已配置的两个构建目录。均设置 `FTLPU_HARDWARE_CONFIG=../FTLPU-CMODEL/config/ftlpu-lpu32.json`、`FTLPU_DETAILED_DMA=ON`、`FTLPU_DDR_TIMING=BANKED`。下列复跑命令需要本机保留的 P5 基线和未使用过的 RunName。

```powershell
cmake --build out/dma29 --target ftlpu_compile ftlpu_opt -j 2
cmake --build out/dma29o --target compiled_stage_file_runner ftlpu_icu_program_export -j 3
$name = 'p6-recheck'
$run = "results/lpu32_dma/$name"
foreach ($case in 'prepare','q25','q3full','q3','chain','recurrence','history') {
    pwsh -NoProfile -File tools/run_lpu32_dma_regression.ps1 $case -RunRoot results/lpu32_dma -RunName $name
    if ($LASTEXITCODE) { throw $case }
}
python -B -X utf8 tools/compare_lpu32_dma.py --before results/lpu32_dma/p5/final --after "$run/final" --models q25 q3full q3 chain recurrence history --out "$run/comparison.json"
python -B -X utf8 tools/verify_lpu32_mxm.py "$run/comparison.json" --out "$run/mxm.json"
python -B -X utf8 compiler/tests/test_native_icu_export_check.py
python -B -X utf8 compiler/tests/native_dma_overlap_test.py --compile "$run/tools/compiler/ftlpu-compile.exe" --opt "$run/tools/compiler/ftlpu_opt.exe" --runner "$run/tools/runtime/compiled_stage_file_runner.exe" --target-config ../FTLPU-CMODEL/config/ftlpu-lpu32.json --out "tmp/$name/operator"
```

独立 CModel 测试和 DeepSeek 限制复现命令如下。最后一条命令在上述目标上返回非零。

```powershell
cmake -S ../FTLPU-CMODEL -B out/dma-p6-cmodel -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release "-DCMAKE_CXX_FLAGS_RELEASE=/Od /bigobj /utf-8 /DNDEBUG" -DFTLPU_HARDWARE_CONFIG=../FTLPU-CMODEL/config/ftlpu-lpu32.json
cmake --build out/dma-p6-cmodel --target native_mxm_system_test rtl_native_test mxm_bf16_direct_test mxm_native_datapath_test -j 1
ctest --test-dir out/dma-p6-cmodel -L mxm --output-on-failure
$env:PYTHONPATH = (Resolve-Path .cache/frontend-python).Path
python -B -X utf8 compiler/tests/fx_model_blocks_test.py --target ../FTLPU-CMODEL/config/ftlpu-lpu32.json --build "$run/tools" --out "tmp/$name/ds" --case pre_moe --case decode --decode-batch 4
```

本机保留 [P5 基线](../results/lpu32_dma/p5/comparison.json)、[P6 工具哈希](../results/lpu32_dma/p6/tools/manifest.json)、[历史状态组工具哈希](../results/lpu32_dma/p6/history-tools/manifest.json)、[周期与数值](../results/lpu32_dma/p6/comparison.json)、[NMX2 与 DDR 审计](../results/lpu32_dma/p6/mxm.json)。每个用例的真实 runtime pipeline、程序镜像和 ICU 目录见数值表。
