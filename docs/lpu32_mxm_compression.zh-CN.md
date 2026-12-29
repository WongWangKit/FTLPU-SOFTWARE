# LPU32 的 NMX2 跨 tile 压缩与 P5 验收

**11 个配对用例的输出、持久状态和 MXM 发令均与 P4 一致。** 完整尺寸单层的 P32 总周期减少 3.54%～6.06%，D1 减少 8.20%～12.66%。另有两个 DeepSeek 用例在两版均未通过 SXM 编译。

收益来自减少 iMEM 装载。以 Q25 D1 为例，Dequant、Backend 和 Parameter 分别少用 136,644、131,216 和 110 个字，合计少 267,970 个字。所有队列的装载时间缩短 320,539 拍。数据等待增加 148 拍，最终节省 320,391 拍。扣掉装载和启动后的净窗口仍为 1,730,826 拍。Load 和 Compute 合计占优化后镜像的 94.91%，进一步压缩受交替缓冲操作码约束。

四个完整尺寸用例的整段 DDR 利用率都上升，权重预取窗口则下降 0.15～1.05 个百分点。权重字节数、页绑定、预取批次数与实际计算槽拍保持一致。整段利用率上升主要因为总耗时缩短，不能据此判断权重传输变快。

## 范围

基线为 SOFTWARE 主分支 `96cdd01` 加本机 P4 改动，优化组在相同工作树上增加 P5。两组均未提交。CModel 为 `3efb112`，采用相同的 LPU32 配置、500 MHz、51.2 GB/s、详细 DMA、BANKED DDR 和 MEM-buffered SXM。两组运行器和 ICU 导出器的 SHA256 相同。保留 NMX2 的二进制格式、每拍装载粒度和队列容量。

- Q25 和 Q3 分别覆盖 Qwen2.5-1.5B 和 Qwen3-0.6B 的一个完整 decoder 层。合成 INT8 权重、BF16 激活、FP32 点积累加。B1，P32 输入 32 个 token，D1 使用本组 P32 的 KV 追加一个 token。Q25 的输入输出为 BF16 [T,1536]，K/V 各 [256,2,128]。Q3 的输入输出为 BF16 [T,1024]，K/V 各 [64,8,128]。
- 小 Q3 采用 [T,128] 和 [64,1,128] 的 K/V。连续组在单会话内执行 P32 和三次 D1。Qwen 用例从既有 Kernel IR 进入公共 C++ 编译链路。未覆盖官方权重、多层堆叠或整模型推理。
- GDN 为双头递归模块，BF16 Q/K/V 与输出各 [T,64]，FP32 门控各 [T,2]，FP32 状态 [64,32]。卷积组使用 BF16 输入 [T,32]、V [T,64] 和历史 [3,32]。从 PyTorch 导入，使用真实 DDR 状态交接。这四个不调用 MXM 的用例用于检测无关路径变化。
- **另有两个用例未通过编译**。DeepSeek V4.1 缩小版 Pre-MoE，H64、FP8 权重、E8M0 缩放，T32 及 B4 past3+1。使用 [P4](../tmp/dma-p5/ds-p4.log) 和 [P5](../tmp/dma-p5/ds-p5.log) 快照分别复测。两组均在 SXM 转置宏物化时被拒绝。现有整块转置宏只支持 FIFO，LPU32 的 MEM 缓冲模式需要独立实现分块转置、暂存和路由排程。详见[原始限制](lpu32_dma_regression.zh-CN.md)。本轮没有更换目标或绕过校验，这两项没有数值或性能数据。

## 编译器实现

1. 公共 C++ 实现在 [mxm_run_compression.hpp](../compiler/include/ftlpu/compiler/Native/mxm_run_compression.hpp)。它只处理单个 MXM、单个程序内已经排好时序的 Run。按 Compute、Load、Parameter、Dequant、Backend 分别检查时间顺序。两段必须在同一等差周期序列上连续、任务绑定相同。Backend 操作、精度和有符号地址递进必须一致。其他流要求完整操作码一致。单次静态执行移除无效间隔和步长。动态 per-token 记录保留原样。
2. 每个合并结果保留第一条 Run 的发令时刻，逐次发令周期、操作码和累加器地址不变。禁止把交替缓冲拆成两条交错执行的 Run。程序切换、地址回绕、参数切换与不能用同一步长表示的空隙构成边界。压缩前检查原始字段，同流交错和越界直接报错。保留原有容量、冲突和物理资源校验。
3. [投影与 FFN](../compiler/native/native_projection.cpp)、[Attention](../compiler/native/native_attention.inc) 和 [MoE](../compiler/native/moe_tile_program.cpp) 在设备 Schedule 实例化时复用该实现。[算子映射](../compiler/native/native_operator_map.hpp) 保留每个 tile 的时刻和范围，将逻辑记录指向合并后的描述符。固定 ABI 的装载字数进入 `ftlpu.launch_calendar`，独立重放重新核对。
4. 普通图的 [Schedule 物化函数](../compiler/include/ftlpu/compiler/Dialect/Schedule/IR/native_mxm_programs.hpp) 从已绑定的 NativeW8Tile 构造相同的 Run，供 [Schedule 校验](../compiler/src/Dialect/Schedule/Transforms/VerifySchedule.cpp) 与 [Command 编码](../compiler/src/Dialect/Command/Transforms/ScheduleToCommand.cpp) 共用。新模型沿用这些入口即可。新后端若独立生成 MxmProgram，须在 Schedule 校验前使用相同的压缩与映射逻辑。已有 Command 镜像直接照原样编码。

## 统计方法

- [比较工具](../tools/compare_lpu32_dma.py) 读取实际 runtime pipeline 和输入输出文件。[NMX2 审计工具](../tools/verify_lpu32_mxm.py) 读取每次实际执行的 ICU 二进制，对五条流分别展开并比较发令周期与操作码，包含 Backend 地址和任务缓冲。比较使用原始 P4 产物和本轮运行产物。
- NMX2 字数包含每个镜像的 12 个 32 bit 头字。压缩率取 1 − P5 字数 / P4 字数。另计每个镜像独立向上对齐到 32 B 的 DDR 传输量。无 MXM 时压缩率无定义。iMEM 装载为所有队列的 ProgramLoad，计自请求接受至全部提交。ProgramStart 单列，避免重复计算。
- 总窗口从首个输入开始装载到最后输出和持久状态就绪。净窗口取设备调用区间并集，扣除运行时标记为外存等页且无有效计算的拍数，保留指令启动、传输重叠和调度空泡。MXM Compute 与 VXM 有效槽拍分别除以 2 和 16 倍窗口长度。有效 MAC 按逻辑形状计数，除以 2048 倍窗口长度。
- 整段 DDR 利用率为窗口中实际传输字节数除以 102.4 B/拍与总周期的乘积，包含指令、输入、权重及状态交接，排除最终诊断回读。权重窗口只按实际预取区间和权重字节统计。装载时间变化会移动 DDR 请求相对于刷新和仲裁的时刻，数据等待与权重带宽允许有小幅波动。

## P4 → P5 实测

以下每行使用相同输入和参考。各列均按 P4 → P5 排列，计时单位为拍。

| 用例 | 总周期 | 变化 | 全部 iMEM 装载 | 装载变化 | Prime 与启动 | 外存数据等待 | 诊断回读 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q25 P32 | 4,954,018 → 4,653,900 | -6.06% | 1,550,382 → 1,250,193 | -19.36% | 21,782 → 21,782 | 30,862 → 30,933 | 4,081 → 4,093 |
| Q25 D1 | 2,531,456 → 2,211,065 | -12.66% | 762,943 → 442,404 | -42.01% | 12,920 → 12,920 | 24,767 → 24,915 | 171 → 170 |
| Q3 P32 | 1,602,541 → 1,545,844 | -3.54% | 417,445 → 360,771 | -13.58% | 9,031 → 9,031 | 25,888 → 25,865 | 2,839 → 2,849 |
| Q3 D1 | 1,312,126 → 1,204,498 | -8.20% | 400,923 → 293,027 | -26.91% | 9,008 → 9,008 | 24,066 → 24,334 | 134 → 132 |
| Q3 小 P32 | 133,284 → 132,590 | -0.52% | 27,308 → 26,782 | -1.93% | 988 → 988 | 9,565 → 9,397 | 370 → 525 |
| Q3 小 D1 | 96,271 → 95,083 | -1.23% | 29,684 → 28,665 | -3.43% | 980 → 980 | 9,393 → 9,224 | 63 → 62 |
| 小 Q3 P32+D1×3 | 422,795 → 419,664 | -0.74% | 116,342 → 112,982 | -2.89% | 3,928 → 3,928 | 37,648 → 37,722 | 62 → 62 |
| GDN P32 | 149,577 → 149,577 | +0.00% | 31,394 → 31,394 | +0.00% | 77 → 77 | 9,000 → 9,000 | 0 → 0 |
| GDN D1 | 7,482 → 7,482 | +0.00% | 3,082 → 3,082 | +0.00% | 55 → 55 | 954 → 954 | 329 → 329 |
| GDN+卷积 P32 | 238,831 → 238,831 | +0.00% | 46,870 → 46,870 | +0.00% | 88 → 88 | 4,097 → 4,097 | 0 → 0 |
| GDN+卷积 D1 | 43,701 → 43,701 | +0.00% | 17,060 → 17,060 | +0.00% | 55 → 55 | 1,331 → 1,331 | 724 → 724 |

### MXM 压缩与外存吞吐

| 用例 | MXM 镜像数 | 五流展开操作数 | Run 数 | 32 bit 字数 | 压缩率 | MXM 对齐字节 | DDR 整段 | 权重窗口 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q25 P32 | 260 | 5,773,638 | 345,702 → 259,826 | 1,038,924 → 782,530 | 24.68% | 4,156,800 → 3,134,976 | 18.561% → 19.544% | 76.347% → 75.839% |
| Q25 D1 | 149 | 1,612,336 | 183,856 → 94,712 | 461,468 → 193,498 | 58.07% | 1,847,584 → 775,936 | 19.345% → 21.675% | 75.956% → 74.908% |
| Q3 P32 | 74 | 1,502,573 | 62,189 → 46,826 | 187,154 → 141,353 | 24.47% | 749,184 → 567,072 | 11.058% → 11.348% | 71.970% → 71.595% |
| Q3 D1 | 74 | 554,589 | 62,557 → 32,850 | 157,490 → 67,907 | 56.88% | 630,752 → 273,184 | 13.442% → 14.353% | 72.116% → 71.970% |
| Q3 小 P32 | 7 | 20,197 | 853 → 656 | 2,614 → 2,047 | 21.69% | 10,496 → 8,352 | 3.084% → 3.085% | — |
| Q3 小 D1 | 7 | 8,841 | 905 → 622 | 2,374 → 1,475 | 37.87% | 9,568 → 6,048 | 4.313% → 4.330% | — |
| 小 Q3 P32+D1×3 | 28 | 46,720 | 3,568 → 2,522 | 9,736 → 6,472 | 33.53% | 39,200 → 26,496 | 3.918% → 3.918% | — |
| GDN P32 | 0 | 0 | — | — | — | — | 4.744% → 4.744% | — |
| GDN D1 | 0 | 0 | — | — | — | — | 5.530% → 5.530% | — |
| GDN+卷积 P32 | 0 | 0 | — | — | — | — | 1.510% → 1.510% | — |
| GDN+卷积 D1 | 0 | 0 | — | — | — | — | 2.536% → 2.536% | — |

### 每条 MXM 指令流的压缩来源

下表按 32 bit 字计数，单独列出的头部没有压缩。各流之和加头部等于上表的镜像字数。

| 用例 | Load | Compute | Parameter | Dequant | Backend | 头部 |
| --- | --- | --- | --- | --- | --- | --- |
| Q25 P32 | 172,224 → 172,224 | 258,336 → 258,336 | 2,508 → 724 | 258,336 → 3,834 | 344,400 → 344,292 | 3,120 |
| Q25 D1 | 91,776 → 91,776 | 91,872 → 91,872 | 608 → 498 | 137,664 → 1,020 | 137,760 → 6,544 | 1,788 |
| Q3 P32 | 30,976 → 30,976 | 46,464 → 46,464 | 474 → 474 | 46,464 → 807 | 61,888 → 61,744 | 888 |
| Q3 D1 | 31,232 → 31,232 | 31,360 → 31,360 | 186 → 164 | 46,848 → 423 | 46,976 → 3,840 | 888 |
| Q3 小 P32 | 416 → 416 | 624 → 624 | 42 → 42 | 624 → 75 | 824 → 806 | 84 |
| Q3 小 D1 | 448 → 448 | 464 → 464 | 18 → 18 | 672 → 45 | 688 → 416 | 84 |
| 小 Q3 P32+D1×3 | 1,760 → 1,760 | 2,016 → 2,016 | 96 → 96 | 2,640 → 210 | 2,888 → 2,054 | 336 |

P32 的 Dequant 能连续跨过多块权重。Backend 通常在每组 token 后复用累加器行，回到首地址时需要新 Run。D1 的 Backend 多为单次发令，固定行、固定间隔的连续段可以共享 Run。Load 和 Compute 切换权重缓冲时操作码会变，不能直接合并。

### 实际计算槽与计时分母

每个 MXM 程序都核对了五条流的逐拍操作。表中两种窗口均计入指令装载。扣启动后净拍为净分母减 ProgramLoad 和 ProgramStart，仍含片上搬运、执行与排空。前后槽拍完全相同，只列一次。

| 用例 | 总分母 | 净分母 | 扣启动后净拍 | MXM 槽拍 | VXM 槽拍 | MXM 总 | VXM 总 | MXM 净 | VXM 净 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q25 P32 | 4,954,018 → 4,653,900 | 4,923,156 → 4,622,967 | 3,350,992 → 3,350,992 | 1,465,344 | 158,692 | 14.7894% → 15.7432% | 0.2002% → 0.2131% | 14.8822% → 15.8485% | 0.2015% → 0.2145% |
| Q25 D1 | 2,531,456 → 2,211,065 | 2,506,689 → 2,186,150 | 1,730,826 → 1,730,826 | 48,864 | 21,668 | 0.9651% → 1.1050% | 0.0535% → 0.0612% | 0.9747% → 1.1176% | 0.0540% → 0.0619% |
| Q3 P32 | 1,602,541 → 1,545,844 | 1,576,653 → 1,519,979 | 1,150,177 → 1,150,177 | 495,616 | 108,028 | 15.4634% → 16.0306% | 0.4213% → 0.4368% | 15.7173% → 16.3034% | 0.4282% → 0.4442% |
| Q3 D1 | 1,312,126 → 1,204,498 | 1,288,060 → 1,180,164 | 878,129 → 878,129 | 19,584 | 29,820 | 0.7463% → 0.8130% | 0.1420% → 0.1547% | 0.7602% → 0.8297% | 0.1447% → 0.1579% |
| Q3 小 P32 | 133,284 → 132,590 | 123,719 → 123,193 | 95,423 → 95,423 | 6,656 | 11,978 | 2.4969% → 2.5100% | 0.5617% → 0.5646% | 2.6900% → 2.7015% | 0.6051% → 0.6077% |
| Q3 小 D1 | 96,271 → 95,083 | 86,878 → 85,859 | 56,214 → 56,214 | 720 | 3,690 | 0.3739% → 0.3786% | 0.2396% → 0.2426% | 0.4144% → 0.4193% | 0.2655% → 0.2686% |
| 小 Q3 P32+D1×3 | 422,795 → 419,664 | 384,653 → 381,293 | 264,383 → 264,383 | 8,816 | 23,120 | 1.0426% → 1.0504% | 0.3418% → 0.3443% | 1.1460% → 1.1561% | 0.3757% → 0.3790% |
| GDN P32 | 149,577 → 149,577 | 140,386 → 140,386 | 108,915 → 108,915 | 0 | 29,952 | 0.0000% → 0.0000% | 1.2515% → 1.2515% | 0.0000% → 0.0000% | 1.3335% → 1.3335% |
| GDN D1 | 7,482 → 7,482 | 6,528 → 6,528 | 3,391 → 3,391 | 0 | 936 | 0.0000% → 0.0000% | 0.7819% → 0.7819% | 0.0000% → 0.0000% | 0.8961% → 0.8961% |
| GDN+卷积 P32 | 238,831 → 238,831 | 234,528 → 234,528 | 187,570 → 187,570 | 0 | 44,864 | 0.0000% → 0.0000% | 1.1741% → 1.1741% | 0.0000% → 0.0000% | 1.1956% → 1.1956% |
| GDN+卷积 D1 | 43,701 → 43,701 | 42,370 → 42,370 | 25,255 → 25,255 | 0 | 1,960 | 0.0000% → 0.0000% | 0.2803% → 0.2803% | 0.0000% → 0.0000% | 0.2891% → 0.2891% |

### 数值、逻辑 MAC 与可复核证据

两组输入、输出与持久状态逐字节相同，表中只列一次对参考的误差。Qwen 的 KV 与原生计算顺序参考逐字一致，另列相对原始浮点参考的 K/V 不同字数。连续组各步按先后顺序列出。GDN 另查递归状态和卷积历史。

| 用例 | NRMSE | 输出最大绝对误差 | 参考 K/V 不同字数 | 状态 | 有效 MAC 总 | 有效 MAC 净 | P5 本机产物 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q25 P32 | 0.02640% | 0.00390625 | 1,653 / 596 | 原生 K/V 错字 0 / 0 | 14.7894% → 15.7432% | 14.8822% → 15.8485% | [流水](../results/lpu32_dma/p5/final/q25/prefill/pipeline.csv) · [程序](../results/lpu32_dma/p5/final/q25/prefill/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p5/final/q25/prefill/icu) |
| Q25 D1 | 0.03373% | 0.00390625 | 50 / 3 | 原生 K/V 错字 0 / 0 | 0.9045% → 1.0356% | 0.9135% → 1.0474% | [流水](../results/lpu32_dma/p5/final/q25/decode/pipeline.csv) · [程序](../results/lpu32_dma/p5/final/q25/decode/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p5/final/q25/decode/icu) |
| Q3 P32 | 0.04629% | 0.015625 | 5 / 13 | 原生 K/V 错字 0 / 0 | 15.4634% → 16.0306% | 15.7173% → 16.3034% | [流水](../results/lpu32_dma/p5/final/q3full/cache32/pipeline.csv) · [程序](../results/lpu32_dma/p5/final/q3full/cache32/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p5/final/q3full/cache32/icu) |
| Q3 D1 | 0.09528% | 0.0078125 | 5 / 13 | 原生 K/V 错字 0 / 0 | 0.5903% → 0.6431% | 0.6014% → 0.6563% | [流水](../results/lpu32_dma/p5/final/q3full/decode1/pipeline.csv) · [程序](../results/lpu32_dma/p5/final/q3full/decode1/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p5/final/q3full/decode1/icu) |
| Q3 小 P32 | 0.00755% | 0.00390625 | 0 / 0 | 参考 K/V 全部一致 | 2.4969% → 2.5100% | 2.6900% → 2.7015% | [流水](../results/lpu32_dma/p5/final/q3/cache32/pipeline.csv) · [程序](../results/lpu32_dma/p5/final/q3/cache32/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p5/final/q3/cache32/icu) |
| Q3 小 D1 | 0.00000% | 0 | 0 / 0 | 参考 K/V 全部一致 | 0.1083% → 0.1096% | 0.1200% → 0.1214% | [流水](../results/lpu32_dma/p5/final/q3/decode1/pipeline.csv) · [程序](../results/lpu32_dma/p5/final/q3/decode1/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p5/final/q3/decode1/icu) |
| 小 Q3 P32+D1×3 | 0.00755% / 0.00000% / 0.00000% / 0.00000% | 0.00390625 / 0 / 0 / 0 | 0 / 0 | 参考 K/V 全部一致 | 0.8613% → 0.8677% | 0.9467% → 0.9550% | [流水](../results/lpu32_dma/p5/final/chain/pipeline.csv) · [程序0](../results/lpu32_dma/p5/final/chain/prefill/result.runtime.ftlpu) · [程序1](../results/lpu32_dma/p5/final/chain/decode1/result.runtime.ftlpu) · [程序2](../results/lpu32_dma/p5/final/chain/decode2/result.runtime.ftlpu) · [程序3](../results/lpu32_dma/p5/final/chain/decode3/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p5/final/chain) |
| GDN P32 | — | 0 | — | 递归最大误差 0 | — | — | [流水](../results/lpu32_dma/p5/final/recurrence/ddr/producer/runtime.pipeline.csv) · [程序](../results/lpu32_dma/p5/final/recurrence/ddr/producer/actual.runtime.ftlpu) · [ICU](../results/lpu32_dma/p5/final/recurrence/ddr/producer/runtime_icu_programs) |
| GDN D1 | — | 0 | — | 递归最大误差 0 | — | — | [流水](../results/lpu32_dma/p5/final/recurrence/ddr/consumer/runtime.pipeline.csv) · [程序](../results/lpu32_dma/p5/final/recurrence/ddr/consumer/actual.runtime.ftlpu) · [ICU](../results/lpu32_dma/p5/final/recurrence/ddr/consumer/runtime_icu_programs) |
| GDN+卷积 P32 | — | 0 | — | 递归最大误差 0，历史错字 0 | — | — | [流水](../results/lpu32_dma/p5/final/history/ddr/producer/runtime.pipeline.csv) · [程序](../results/lpu32_dma/p5/final/history/ddr/producer/actual.runtime.ftlpu) · [ICU](../results/lpu32_dma/p5/final/history/ddr/producer/runtime_icu_programs) |
| GDN+卷积 D1 | — | 0 | — | 递归最大误差 0，历史错字 0 | — | — | [流水](../results/lpu32_dma/p5/final/history/ddr/consumer/runtime.pipeline.csv) · [程序](../results/lpu32_dma/p5/final/history/ddr/consumer/actual.runtime.ftlpu) · [ICU](../results/lpu32_dma/p5/final/history/ddr/consumer/runtime_icu_programs) |

## 复核与复现

本轮按以下五步验收 P5。

- P5.0 固定 P4 的输入、参考值、运行器和设备参数，逐个读取基线程序与传输记录。统计使用 P4 实测留档，本轮重新编译执行 P5。
- P5.1 在公共 C++ 路径中实施跨 tile 合并。每条队列在合法边界内沿原顺序合并，保留地址、时序和任务语义。
- P5.2 复用到投影、FFN、Attention、MoE 和普通图的原生 MXM 程序，保持逐 tile 的算子映射。
- P5.3 验证 Schedule、程序重放、负例、数据预取与计算重叠。修复旧测试中按描述符数统计 tile、以发令时刻代替权重到达阵列时刻判断缓冲生存期的问题。
- P5.4 核对数值、持久状态、五条流和计时。每个用例中，DDR 字节总变化必须等于 MXM 镜像的对齐字节变化，其他传输量保持不变。

[编译器与设备测试](../tmp/dma-p5/compiler.log) 14/14、[运行时测试](../tmp/dma-p5/rtest.log) 15/15 通过。补充算子范围断言后[再次验证投影](../tmp/dma-p5/parity-final.log)。[其他设备用例](../tmp/dma-p5/coverage.log) 包括 N 尾块、跨页、转置 split-K 和 FFN。Q25 P32 从 Stream、Schedule 和 Command 分别重放生成相同程序，非法 DMA 别名、分片数、West SR 和 NMX2 装载字数均被[拒绝](../tmp/dma-p5/recheck.log)。连接图在[已保存 Plan](../tmp/dma-p5/bound-saved/check.json) 和[重新规划](../tmp/dma-p5/bound-fresh/check.json) 下分别通过独立进程重放。

在 SOFTWARE 根目录的 MSVC 开发环境中，使用已配置的两个构建目录。两者都设置 `FTLPU_HARDWARE_CONFIG=../FTLPU-CMODEL/config/ftlpu-lpu32.json`、`FTLPU_DETAILED_DMA=ON`、`FTLPU_DDR_TIMING=BANKED`。复跑请使用新的 RunName，避免覆盖已有结果。

```powershell
cmake --build out/dma29 --target ftlpu_compile ftlpu_opt native_matmul_test native_projection_parity_test ftlpu_moe_run ftlpu_graph_compile
cmake --build out/dma29o --target compiled_stage_file_runner ftlpu_icu_program_export
$name = 'recheck'
foreach ($case in 'prepare','q25','q3full','q3','chain','recurrence','history') {
    pwsh -NoProfile -File tools/run_lpu32_dma_regression.ps1 $case -RunRoot results/lpu32_dma -RunName $name
    if ($LASTEXITCODE) { throw $case }
}
$run = "results/lpu32_dma/$name"
python -B -X utf8 tools/compare_lpu32_dma.py --before tmp/dma29-p4/verified/final --after "$run/final" --models q25 q3full q3 chain recurrence history --out "$run/comparison.json"
python -B -X utf8 tools/verify_lpu32_mxm.py "$run/comparison.json" --out "$run/mxm.json"
```

另行复现 DeepSeek 的编译限制时，使用同一 Python 环境和下列命令。两次运行均返回非零，具体原因需核对各自的 `compile.log`。

```powershell
$env:PYTHONPATH = (Resolve-Path .cache/frontend-python).Path
foreach ($tag in 'p4','p5') {
    $build = if ($tag -eq 'p4') { 'tmp/dma29-p4/verified/tools' } else { "$run/tools" }
    python -B -X utf8 compiler/tests/fx_model_blocks_test.py --target ../FTLPU-CMODEL/config/ftlpu-lpu32.json --build $build --out "tmp/$name/ds-$tag" --case pre_moe --case decode --decode-batch 4
}
```

本机证据包含 [P4 对照](../tmp/dma29-p4/verified/comparison.json)、[P5 工具快照](../results/lpu32_dma/p5/tools/manifest.json)、[卷积组工具快照](../results/lpu32_dma/p5/history-tools/manifest.json)、[逐项数值和周期](../results/lpu32_dma/p5/comparison.json) 及 [NMX2 和 DDR 审计](../results/lpu32_dma/p5/mxm.json)。复核 P4 比较需要保留本机基线目录。以上为 CModel 设备路径结果，未做 RTL 仿真。
