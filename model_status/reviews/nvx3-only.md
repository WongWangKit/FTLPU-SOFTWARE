# VXM 统一至 NVX3 的配对回归

2027-01-02，在两个仓库各自独立的 `codex/nvx3-only` 临时分支进行。SOFTWARE 起点 `3e0f12858038`，CModel 起点 `8d19f211f7d8`。实跑时两边有本轮未提交改动。H3 与首轮基础用例完成构建后清理了候选相关诊断和注释。各次实际二进制以执行目录中的工具与镜像哈希为准。未改两个主工作树的在途文件。

## 结论与边界

- CModel 装载器只接受 NVX3。旧 NVX1、NVX2 的原始记录和模板镜像均须重新编译。整机路径为 ICU → VxmProgramQueue → VxmSlice → 本地流控制器或分组引擎。删除旧版本镜像译码和列执行器。本地控制器保留背压、状态与时序，基本运算和特殊函数按物理组计数。每个镜像只采用一种本地或分组程序，不能混排。
- 每 lane 8 组，每组 2 个基本 ALU 和 1 个 SFU。分组模式峰值为每拍 64 B 入、32 B 出，组间经 SR 逐跳传送，内部支持 FP32 转发。保留本地流原有的分布式取数，使用 32 B 入、16 B 出，支持 FP16、BF16、双拍 FP32、逐级舍入和跨命令累加。容量仍按 6144 个 32 位字计入头、模板及调用。旧调度迁移到本地流不会自动占满双侧端口。
- SOFTWARE 沿用公共 Kernel → Plan → Tensor → Stream → Schedule → 校验 → Command。列图是排程器内部候选，独立组由 GroupSchedule 放置。本地流和独立组共用 Schedule 校验与命令字段解析。未放置、非法混排、排空不足等情况拒绝编译。MEM/SXM 使用 raw Macro，MXM 使用 NMX2。历史脚本名中保留的 nvx1 仅作入口识别，旧列程序取证脚本仅供旧基线使用。使用新导出器读取本轮基线 GDN 的旧字典和 H3 Attention 的旧列镜像均被拒绝，分别报 invalid VXM dictionary header 和 expected NVX3 image。
- 验收分开检查迁移前后原始输出、独立原生参考与框架参考。H3 两项仍有超过 PyTorch W8 阈值的元素，见下表。所测周期没有显示整段加速。要提高带宽利用率，需要在排程中形成可同时取数和写回的独立链，优先对照实际 MEM 端口占用、纯等页和末段写回依赖。
- 本轮覆盖可复现的算子、状态交接和 H3 两个完整子层。没有完成三种模型的整模型验收，也没有验证所有硬件配置或 RTL。

## 统计口径

下表成对数值均按 **含外存 / 净窗口** 排列。总窗为首个输入装载至最后输出就绪，净窗取设备调用并集，扣除显式等页且 MXM 和 VXM 同时无活动的拍数。重叠传输、片上开销和排程空泡保留。输出就绪后的诊断回读另列。以实际 runtime.pipeline.csv 的 MXM Compute 和 SL0 非旁路 VXM 发射槽拍数除以相应单元数和窗口拍数。LPU32 为 2 MXM，MAX 为 4 MXM。逻辑 MAC 分母为 MXM 数 × 每个 MXM 每拍 32² 或 320² MAC × 窗口拍数。无矩阵乘的路径不列 MAC。

旧版计 16 个 VXM 槽，NVX3 计 16 ALU + 8 SFU 共 24 槽。相同工作量、相同耗时下，综合占用率变为旧值的 2/3。应结合实际槽拍与拆分占用率看并行度。

## H3 DiT 第 0 层，S320，LPU-MAX FIFO，FLAT

复用冻结的 PyTorch 公共绑定图和官方 W8 权重，旧 NVX2 包由基线运行器重新执行。NVX3 从同一个 bound.kernel.mlir 重新编译并真实运行。两版 Plan 和物理输入摘要一致。每项一个设备任务，host 算子和设备拷贝都为零，无持久状态，不含残差及其他 DiT 层。

- FFN 使用 BF16[320,5376]，W1 分半 W8 投影至 28672，直接 Sigmoid 实现 SiLU，乘 Up 前后均在原位置舍入至 BF16，14336 维经连续 W8 Down 投影。FP32 累加，输出 BF16[320,5376]。
- Attention 使用同形 BF16 hidden 和 FP32[320,3] 坐标，32 文本、32 音频、256 视频，56 头 × 128。覆盖分块 W8A16 Q/K/V、Q/K RMSNorm、三轴 RoPE、QK、Softmax、PV 及 O 投影，保留 BF16 旋转与概率边界和 FP32 归约，输出 FP32[320,5376]。

| 子层 | ISA | 周期 | MXM | VXM | ALU | SFU | 有效 MAC | 初装 / 纯等页 / 回读 | 命令 / 字 | 本机证据 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FFN | NVX2 | 329,158 / 187,331 | 55.77868% / 98.00834% | 2.22386% / 3.90752% | — | — | 54.87748% / 96.42483% | 13,189 / 128,638 / 15,440 | 71 / 1684 | [流水](../../results/nvx3-only/before/ff/device/actual/runtime.pipeline.csv) [ICU](../../results/nvx3-only/before/ff/device/actual/task0/runtime_icu_programs/index.csv) |
| FFN | NVX3 | 329,198 / 187,351 | 55.77191% / 97.99788% | 1.48239% / 2.60474% | 1.67680% / 2.94634% | 1.09357% / 1.92153% | 54.87081% / 96.41454% | 13,189 / 128,658 / 15,440 | 56 / 271 | [流水](../../results/nvx3-only/after/ff-final/device/actual/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/ff-final/device/actual/task0/runtime_icu_programs/index.csv) |
| Attention | NVX2 | 366,904 / 154,380 | 35.81100% / 85.10947% | 4.77168% / 11.34052% | — | — | 33.79805% / 80.32543% | 23,638 / 188,886 / 30,600 | 534 / 12443 | [流水](../../results/nvx3-only/before/att/device/actual/runtime.pipeline.csv) [ICU](../../results/nvx3-only/before/att/device/actual/task0/runtime_icu_programs/index.csv) |
| Attention | NVX3 | 366,879 / 154,380 | 35.81344% / 85.10947% | 3.18134% / 7.56035% | 4.46387% / 10.60824% | 0.61628% / 1.46457% | 33.80035% / 80.32543% | 23,638 / 188,861 / 30,600 | 534 / 2159 | [流水](../../results/nvx3-only/after/att-final/device/actual/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/att-final/device/actual/task0/runtime_icu_programs/index.csv) |

NVX2 按旧列镜像的容量规则执行。其 Attention 镜像 12,443 字，超过 NVX3 的 6,144 字限制。新编译的 Attention 为 2,159 字。NVX3 计入所有模板、引用和头部。旧镜像不能直接加载。

| 子层 | ISA | MXM / VXM 有效槽拍 | VXM 有效拍 | 与 MXM 重叠拍 | 单拍 VXM 峰值 | 新架构峰值组合与拍数 |
| --- | --- | --- | --- | --- | --- | --- |
| FFN | NVX2 | 734,400 / 117,120 | 18,322 | 17,857 | 7 | — |
| FFN | NVX3 | 734,400 / 117,120 | 13,424 | 12,968 | 14 | 10+4 共 4,380 拍 |
| Attention | NVX2 | 525,568 / 280,120 | 61,595 | 57,873 | 12 | — |
| Attention | NVX3 | 525,568 / 280,120 | 62,115 | 58,382 | 12 | 10+2 共 7,688 拍 |

峰值组合按 ALU + SFU 排列。Attention 的 25 拍差额全部来自纯等页，净周期不变。FFN 的峰值从 7 提升到 14，VXM 有效拍少 4,898，其中与 MXM 重叠的拍数减少 4,889。初装不变，纯等页与净窗口各增加 20 拍。局部并行收益没有转化为端到端加速。

| 子层 | 元素 | 迁移差异 | 原生差异 | PyTorch W8 相对 L2 | 最大绝对误差 | 超差数 | 输出 SHA-256 前缀 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [FFN](../../results/nvx3-only/after/ff-final/comparison.json) | 1,720,320 | 0 | 0 | 0.0240489% | 32 | 2,292 | f4808a18f705 |
| [Attention](../../results/nvx3-only/after/att-final/comparison.json) | 1,720,320 | 0 | 0 | 0.0345931% | 0.115497589 | 42,772 | 9be110ae6aa3 |

原生列采用 FFN 独立 W8 原生累加顺序与 Attention 冻结的原生 FP32 摘要。框架参考采用同一冻结导出包，逐项 atol=2e-5、rtol=0.008，相对 L2 上限 0.001。两版框架误差完全相同，均未通过逐项阈值。旧导出器的 native_images.csv 对列镜像的格式栏可能标成 NVX1，核验以实际镜像头和 vxm_program.csv 为准。

## Qwen4 和 DeepSeek V4.1 的 VXM 算子

Qwen4 使用合成 GDN 递归，2 头，每头 32 维。BF16 Q/K/V 为 [S,64]，FP32 decay、beta 为 [S,2]，输出 BF16[S,64]，FP32 状态 [64,32] 从 S32 传至 S1。附加卷积用例从 BF16[S,32]、三行历史和 BF16[32,1,4] 分组卷积权重得到共享 Q/K。两版各自通过 DDR 交接重放，与直接执行的所有输出一致。表中 S32、S1 是单次调用窗口，不将诊断重放叠加进耗时。

DeepSeek 部分 RoPE 输入为合成 BF16[32,2,512]，位置从 0 开始，末 64 维交错旋转，读回正向与逆向结果，前 448 维位差为零。两版的正向相对 L2 均为 1.63670605e-10，逆向均为 0。明确指定普通 FIFO 向量路径。基线启用 rope-tile-overlap 时未选中预期的 native_planar_rotary 结构，该专用路径未验收。TopK 输入是合成有限 FP32[4,513] 分数，位置 1025，压缩比 2，K=512，仅输出索引并核对独立参考。两者无持久状态。

| 算子 | 目标 | 周期，前 → 后 | MXM | VXM 前 | VXM 后 | ALU 后 | SFU 后 | 有效 VXM 槽拍 | 回读 | 变化字节 | 迁移后实测 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [GDN S32](../../results/nvx3-only/after/gdn/t32/comparison.json) | 32 | 122,452 / 108,915 | 0 / 0 | 1.52876% / 1.71877% | 1.01917% / 1.14585% | 1.52876% / 1.71877% | 0.00000% / 0.00000% | 29952 | 1025 | 0 | [流水](../../results/nvx3-only/after/gdn/t32/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/gdn/t32/runtime_icu_programs/index.csv) |
| [GDN S1](../../results/nvx3-only/after/gdn/t1/comparison.json) | 32 | 4,351 / 3,391 | 0 / 0 | 1.34452% / 1.72515% | 0.89635% / 1.15010% | 1.34452% / 1.72515% | 0.00000% / 0.00000% | 936 | 535 | 0 | [流水](../../results/nvx3-only/after/gdn/t1/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/gdn/t1/runtime_icu_programs/index.csv) |
| [卷积 + GDN S32](../../results/nvx3-only/after/gdn-history/t32/comparison.json) | 32 | 127,355 / 125,888 | 0 / 0 | 1.49278% / 1.51017% | 0.99518% / 1.00678% | 1.49278% / 1.51017% | 0.00000% / 0.00000% | 30418 | 1113 | 0 | [流水](../../results/nvx3-only/after/gdn-history/t32/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/gdn-history/t32/runtime_icu_programs/index.csv) |
| [卷积 + GDN S1](../../results/nvx3-only/after/gdn-history/t1/comparison.json) | 32 | 5,500 / 4,678 | 0 / 0 | 1.10000% / 1.29329% | 0.73333% / 0.86219% | 1.10000% / 1.29329% | 0.00000% / 0.00000% | 968 | 615 | 0 | [流水](../../results/nvx3-only/after/gdn-history/t1/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/gdn-history/t1/runtime_icu_programs/index.csv) |
| [RoPE](../../results/nvx3-only/after/rotary/comparison.json) | 32 | 17,112 / 10,789 | 0 / 0 | 0.56101% / 0.88980% | 0.37401% / 0.59320% | 0.56101% / 0.88980% | 0.00000% / 0.00000% | 1536 | 32855 | 0 | [流水](../../results/nvx3-only/after/rotary/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/rotary/runtime_icu_programs/index.csv) |
| [TopK](../../results/nvx3-only/after/topk/comparison.json) | 32 | 87,490 / 81,163 | 0 / 0 | 1.61133% / 1.73694% | 1.07422% / 1.15796% | 1.61133% / 1.73694% | 0.00000% / 0.00000% | 22556 | 3339 | 0 | [流水](../../results/nvx3-only/after/topk/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/topk/runtime_icu_programs/index.csv) |
| [TopK](../../results/nvx3-only/after/topk-max/comparison.json) | MAX | 95,760 / 82,503 | 0 / 0 | 1.47217% / 1.70873% | 0.98145% / 1.13915% | 1.47217% / 1.70873% | 0.00000% / 0.00000% | 22556 | 6016 | 0 | [流水](../../results/nvx3-only/after/topk-max/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/topk-max/runtime_icu_programs/index.csv) |

GDN 各项输出与持久状态对 PyTorch 最大绝对误差均为 0。TopK 全部索引一致。表中只列一个周期数对时，两版结果相同。迁移前流水和 ICU 与迁移后相对路径一致，将 after 换成 before 即可查看。逐项输入摘要与原始输出摘要见算子链接。[递归状态交接](../../results/nvx3-only/after/gdn/ddr/handoff.json)核对 256 个 32 B 字，[双状态交接](../../results/nvx3-only/after/gdn-history/ddr/handoff.json)额外核对 6 个历史字。

## 统一回归入口的对照组

合成 BF16 输入，缩放前 QKᵀ，输出 FP32。无持久状态。两版输入和输出逐字节相同，与独立参考一致，host 算子为零。两次测量的周期、MXM、VXM、有效 MAC 与回读均相同。没有 VXM 运算。

| 配置 | M × K × N | 周期 | MXM | VXM | 有效 MAC | 回读 | 一致 FP32 | 迁移后实测 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q4-QK-32 | 4 × 128 × 513 | 8,998 / 2,290 | 1.51145% / 5.93886% | 0.00000% / 0.00000% | 1.42532% / 5.60044% | 1088 | 2052 | [流水](../../out/model-regression/20270102T054021013662Z/Q4-QK-32/data/runtime.pipeline.csv) [ICU](../../out/model-regression/20270102T054021013662Z/Q4-QK-32/data/runtime_icu_programs/index.csv) |
| DS-QK-32 | 32 × 128 × 513 | 9,348 / 2,318 | 11.63885% / 46.93701% | 0.00000% / 0.00000% | 10.97561% / 44.26230% | 8445 | 16416 | [流水](../../out/model-regression/20270102T054021013662Z/DS-QK-32/data/runtime.pipeline.csv) [ICU](../../out/model-regression/20270102T054021013662Z/DS-QK-32/data/runtime_icu_programs/index.csv) |
| Q4-QK-MAX | 4 × 128 × 513 | 5,089 / 832 | 0.03930% / 0.24038% | 0.00000% / 0.00000% | 0.01260% / 0.07707% | 212 | 2052 | [流水](../../out/model-regression/20270102T061931642962Z/Q4-QK-MAX/data/runtime.pipeline.csv) [ICU](../../out/model-regression/20270102T061931642962Z/Q4-QK-MAX/data/runtime_icu_programs/index.csv) |
| DS-QK-MAX | 32 × 128 × 513 | 5,231 / 860 | 0.30587% / 1.86047% | 0.00000% / 0.00000% | 0.09807% / 0.59651% | 1200 | 16416 | [流水](../../out/model-regression/20270102T061931642962Z/DS-QK-MAX/data/runtime.pipeline.csv) [ICU](../../out/model-regression/20270102T061931642962Z/DS-QK-MAX/data/runtime_icu_programs/index.csv) |
| H3-JOINT-QK-MAX | 8 × 128 × 8 | 2,737 / 516 | 0.07307% / 0.38760% | 0.00000% / 0.00000% | 0.00073% / 0.00388% | 212 | 64 | [流水](../../out/model-regression/20270102T061931642962Z/H3-JOINT-QK-MAX/data/runtime.pipeline.csv) [ICU](../../out/model-regression/20270102T061931642962Z/H3-JOINT-QK-MAX/data/runtime_icu_programs/index.csv) |

[QK 双版本摘要](../../results/nvx3-only/qk.json)保存两次实跑目录、物理输入摘要、输出摘要和指标。

## 公共算子与未覆盖范围

以下均为 LPU32，参考由各算子的独立表达式生成。未使用 MXM。

| 公共算子 | 目标 | 周期，前 → 后 | MXM | VXM 前 | VXM 后 | ALU 后 | SFU 后 | 有效 VXM 槽拍 | 回读 | 变化字节 | 迁移后实测 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [add1](../../results/nvx3-only/after/arithmetic/add1/comparison.json) | 32 | 480 / 185 | 0 / 0 | 0.07812% / 0.20270% | 0.05208% / 0.13514% | 0.07812% / 0.20270% | 0.00000% / 0.00000% | 6 | 60 | 0 | [流水](../../results/nvx3-only/after/arithmetic/add1/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/add1/runtime_icu_programs/index.csv) |
| [add128](../../results/nvx3-only/after/arithmetic/add128/comparison.json) | 32 | 770 / 452 | 0 / 0 | 0.19481% / 0.33186% | 0.12987% / 0.22124% | 0.19481% / 0.33186% | 0.00000% / 0.00000% | 24 | 135 | 0 | [流水](../../results/nvx3-only/after/arithmetic/add128/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/add128/runtime_icu_programs/index.csv) |
| [add31](../../results/nvx3-only/after/arithmetic/add31/comparison.json) | 32 | 480 / 185 | 0 / 0 | 0.07812% / 0.20270% | 0.05208% / 0.13514% | 0.07812% / 0.20270% | 0.00000% / 0.00000% | 6 | 60 | 0 | [流水](../../results/nvx3-only/after/arithmetic/add31/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/add31/runtime_icu_programs/index.csv) |
| [add32](../../results/nvx3-only/after/arithmetic/add32/comparison.json) | 32 | 480 / 185 | 0 / 0 | 0.07812% / 0.20270% | 0.05208% / 0.13514% | 0.07812% / 0.20270% | 0.00000% / 0.00000% | 6 | 60 | 0 | [流水](../../results/nvx3-only/after/arithmetic/add32/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/add32/runtime_icu_programs/index.csv) |
| [add33](../../results/nvx3-only/after/arithmetic/add33/comparison.json) | 32 | 574 / 274 | 0 / 0 | 0.13066% / 0.27372% | 0.08711% / 0.18248% | 0.13066% / 0.27372% | 0.00000% / 0.00000% | 12 | 89 | 0 | [流水](../../results/nvx3-only/after/arithmetic/add33/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/add33/runtime_icu_programs/index.csv) |
| [add39](../../results/nvx3-only/after/arithmetic/add39/comparison.json) | 32 | 574 / 274 | 0 / 0 | 0.13066% / 0.27372% | 0.08711% / 0.18248% | 0.13066% / 0.27372% | 0.00000% / 0.00000% | 12 | 89 | 0 | [流水](../../results/nvx3-only/after/arithmetic/add39/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/add39/runtime_icu_programs/index.csv) |
| [add64](../../results/nvx3-only/after/arithmetic/add64/comparison.json) | 32 | 574 / 274 | 0 / 0 | 0.13066% / 0.27372% | 0.08711% / 0.18248% | 0.13066% / 0.27372% | 0.00000% / 0.00000% | 12 | 89 | 0 | [流水](../../results/nvx3-only/after/arithmetic/add64/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/add64/runtime_icu_programs/index.csv) |
| [causal](../../results/nvx3-only/after/arithmetic/causal/comparison.json) | 32 | 56,028 / 43,133 | 0 / 0 | 1.14229% / 1.48378% | 0.76152% / 0.98919% | 0.91383% / 1.18703% | 0.45691% / 0.59351% | 10240 | 6665 | 0 | [流水](../../results/nvx3-only/after/arithmetic/causal/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/causal/runtime_icu_programs/index.csv) |
| [cross_gram](../../results/nvx3-only/after/arithmetic/cross_gram/comparison.json) | 32 | 48,214 / 38,525 | 0 / 0 | 1.06193% / 1.32901% | 0.70795% / 0.88600% | 1.06193% / 1.32901% | 0.00000% / 0.00000% | 8192 | 417 | 0 | [流水](../../results/nvx3-only/after/arithmetic/cross_gram/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/cross_gram/runtime_icu_programs/index.csv) |
| [gate](../../results/nvx3-only/after/arithmetic/gate/comparison.json) | 32 | 767 / 472 | 0 / 0 | 0.24446% / 0.39725% | 0.16297% / 0.26483% | 0.14668% / 0.23835% | 0.19557% / 0.31780% | 30 | 60 | 0 | [流水](../../results/nvx3-only/after/arithmetic/gate/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/gate/runtime_icu_programs/index.csv) |
| [gram_row_scale](../../results/nvx3-only/after/arithmetic/gram_row_scale/comparison.json) | 32 | 1,397 / 592 | 0 / 0 | 0.57266% / 1.35135% | 0.38177% / 0.90090% | 0.57266% / 1.35135% | 0.00000% / 0.00000% | 128 | 420 | 0 | [流水](../../results/nvx3-only/after/arithmetic/gram_row_scale/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/gram_row_scale/runtime_icu_programs/index.csv) |
| [head_cross_product](../../results/nvx3-only/after/arithmetic/head_cross_product/comparison.json) | 32 | 48,726 / 38,993 | 0 / 0 | 1.06719% / 1.33357% | 0.71146% / 0.88905% | 1.06719% / 1.33357% | 0.00000% / 0.00000% | 8320 | 421 | 0 | [流水](../../results/nvx3-only/after/arithmetic/head_cross_product/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/head_cross_product/runtime_icu_programs/index.csv) |
| [head_last_row_scale_transpose](../../results/nvx3-only/after/arithmetic/head_last_row_scale_transpose/comparison.json) | 32 | 1,483 / 1,203 | 0 / 0 | 0.53945% / 0.66500% | 0.35963% / 0.44334% | 0.53945% / 0.66500% | 0.00000% / 0.00000% | 128 | 665 | 0 | [流水](../../results/nvx3-only/after/arithmetic/head_last_row_scale_transpose/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/head_last_row_scale_transpose/runtime_icu_programs/index.csv) |
| [head_mask](../../results/nvx3-only/after/arithmetic/head_mask/comparison.json) | 32 | 1,208 / 592 | 0 / 0 | 0.66225% / 1.35135% | 0.44150% / 0.90090% | 0.66225% / 1.35135% | 0.00000% / 0.00000% | 128 | 418 | 0 | [流水](../../results/nvx3-only/after/arithmetic/head_mask/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/head_mask/runtime_icu_programs/index.csv) |
| [head_matmul](../../results/nvx3-only/after/arithmetic/head_matmul/comparison.json) | 32 | 51,391 / 40,573 | 0 / 0 | 0.99628% / 1.26192% | 0.66419% / 0.84128% | 0.99628% / 1.26192% | 0.00000% / 0.00000% | 8192 | 415 | 0 | [流水](../../results/nvx3-only/after/arithmetic/head_matmul/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/head_matmul/runtime_icu_programs/index.csv) |
| [head_scale](../../results/nvx3-only/after/arithmetic/head_scale/comparison.json) | 32 | 1,352 / 592 | 0 / 0 | 0.59172% / 1.35135% | 0.39448% / 0.90090% | 0.59172% / 1.35135% | 0.00000% / 0.00000% | 128 | 420 | 0 | [流水](../../results/nvx3-only/after/arithmetic/head_scale/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/head_scale/runtime_icu_programs/index.csv) |
| [l2](../../results/nvx3-only/after/arithmetic/l2/comparison.json) | 32 | 1,617 / 1,540 | 0 / 0 | 0.80396% / 0.84416% | 0.53597% / 0.56277% | 0.79623% / 0.83604% | 0.01546% / 0.01623% | 208 | 64 | 0 | [流水](../../results/nvx3-only/after/arithmetic/l2/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/l2/runtime_icu_programs/index.csv) |
| [log](../../results/nvx3-only/after/arithmetic/log/comparison.json) | 32 | 366 / 143 | 0 / 0 | 0.10246% / 0.26224% | 0.06831% / 0.17483% | 0.00000% / 0.00000% | 0.20492% / 0.52448% | 6 | 55 | 0 | [流水](../../results/nvx3-only/after/arithmetic/log/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/log/runtime_icu_programs/index.csv) |
| [scan](../../results/nvx3-only/after/arithmetic/scan/comparison.json) | 32 | 812 / 317 | 0 / 0 | 0.07697% / 0.19716% | 0.05131% / 0.13144% | 0.07697% / 0.19716% | 0.00000% / 0.00000% | 10 | 56 | 0 | [流水](../../results/nvx3-only/after/arithmetic/scan/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/scan/runtime_icu_programs/index.csv) |
| [softmax](../../results/nvx3-only/after/arithmetic/softmax/comparison.json) | 32 | 3,255 / 3,071 | 0 / 0 | 0.91398% / 0.96874% | 0.60932% / 0.64583% | 0.78341% / 0.83035% | 0.26114% / 0.27678% | 476 | 61 | 0 | [流水](../../results/nvx3-only/after/arithmetic/softmax/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/softmax/runtime_icu_programs/index.csv) |
| [unit_lower_inverse](../../results/nvx3-only/after/arithmetic/unit_lower_inverse/comparison.json) | 32 | 26,231 / 18,617 | 0 / 0 | 0.94640% / 1.33346% | 0.63093% / 0.88897% | 0.94640% / 1.33346% | 0.00000% / 0.00000% | 3972 | 1649 | 0 | [流水](../../results/nvx3-only/after/arithmetic/unit_lower_inverse/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/unit_lower_inverse/runtime_icu_programs/index.csv) |
| [unit_lower_solve](../../results/nvx3-only/after/arithmetic/unit_lower_solve/comparison.json) | 32 | 26,231 / 18,617 | 0 / 0 | 0.94640% / 1.33346% | 0.63093% / 0.88897% | 0.94640% / 1.33346% | 0.00000% / 0.00000% | 3972 | 1649 | 0 | [流水](../../results/nvx3-only/after/arithmetic/unit_lower_solve/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/unit_lower_solve/runtime_icu_programs/index.csv) |
| [unit_lower_solve_blocked](../../results/nvx3-only/after/arithmetic/unit_lower_solve_blocked/comparison.json) | 32 | 26,231 / 18,617 | 0 / 0 | 0.94640% / 1.33346% | 0.63093% / 0.88897% | 0.94640% / 1.33346% | 0.00000% / 0.00000% | 3972 | 1649 | 0 | [流水](../../results/nvx3-only/after/arithmetic/unit_lower_solve_blocked/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/unit_lower_solve_blocked/runtime_icu_programs/index.csv) |
| [weighted_gram](../../results/nvx3-only/after/arithmetic/weighted_gram/comparison.json) | 32 | 53,316 / 43,307 | 0 / 0 | 0.97532% / 1.20073% | 0.65021% / 0.80049% | 0.97532% / 1.20073% | 0.00000% / 0.00000% | 8320 | 413 | 0 | [流水](../../results/nvx3-only/after/arithmetic/weighted_gram/runtime.pipeline.csv) [ICU](../../results/nvx3-only/after/arithmetic/weighted_gram/runtime_icu_programs/index.csv) |

[110 项矩阵](../../results/nvx3-only/matrix.csv)中有 5 项 QK 对照完成，2 项缺少可核验的 DeepSeek layer0_pre_moe 官方权重或来源记录，103 项缺少与配置完整范围匹配的统一入口。下列清单按原矩阵 ID 逐项列出。前面的专项测试不替代这些配置，尤其不代表完整 GDN 层、全局索引分发或整模型通过。

- 32 缺权重或来源 1 项。R05。

- 32 缺入口 46 项。Q4-HC-32、Q4-GDN-P-32、Q4-GDN-D-32、Q4-PLE-32、Q4-MOE-32、Q4-QSA-EDGE-32、Q4-QSA-SHORT-32、Q4-QSA-LONG-32、Q4-GDN-L0-32、Q4-PLE-L2-32、Q4-QSA-L3-32、Q4-FOUR-P-32、Q4-FOUR-D-32、Q4-BATCH-32、Q4-VISION-32、Q4-FULL-32、Q4-VL-32、Q4-VIDEO-32、DS-P-L1-32、DS-P-L2-32、DS-P-L3-32、DS-P-L14-32、DS-P-L20-32、DS-P-L21-32、DS-P-L24-32、DS-P-L36-32、DS-P-L39-32、DS-P-MOE-32、DS-D-L0-32、DS-D-L1-32、DS-D-L2-32、DS-D-L3-32、R06、DS-D-L20-32、DS-D-L21-32、DS-D-L24-32、DS-D-L36-32、DS-D-L39-32、DS-D-MOE-32、DS-PAIR-32、DS-L14-FULL-32、DS-WINDOW-32、DS-TOP-32、DS-STREAM-32、DS-LONG-32、DS-FULL-32。

- MAX 缺权重或来源 1 项。DS-P-L0-MAX。

- MAX 缺入口 57 项。Q4-HC-MAX、Q4-GDN-P-MAX、Q4-GDN-D-MAX、Q4-PLE-MAX、Q4-MOE-MAX、Q4-QSA-EDGE-MAX、Q4-QSA-SHORT-MAX、Q4-QSA-LONG-MAX、Q4-GDN-L0-MAX、Q4-PLE-L2-MAX、Q4-QSA-L3-MAX、Q4-FOUR-P-MAX、Q4-FOUR-D-MAX、Q4-BATCH-MAX、Q4-VISION-MAX、Q4-FULL-MAX、Q4-VL-MAX、Q4-VIDEO-MAX、DS-P-L1-MAX、DS-P-L2-MAX、DS-P-L3-MAX、DS-P-L14-MAX、DS-P-L20-MAX、DS-P-L21-MAX、DS-P-L24-MAX、DS-P-L36-MAX、DS-P-L39-MAX、DS-P-MOE-MAX、DS-D-L0-MAX、DS-D-L1-MAX、DS-D-L2-MAX、DS-D-L3-MAX、DS-D-L14-MAX、DS-D-L20-MAX、DS-D-L21-MAX、DS-D-L24-MAX、DS-D-L36-MAX、DS-D-L39-MAX、DS-D-MOE-MAX、DS-PAIR-MAX、DS-L14-FULL-MAX、DS-WINDOW-MAX、DS-TOP-MAX、DS-STREAM-MAX、DS-LONG-MAX、DS-FULL-MAX、H3-ATTN-MAX、H3-FFN-MAX、H3-TEXT-MAX、H3-VIS-MAX、H3-PACK-MAX、R07、H3-EDGE-MAX、H3-STEPS-MAX、H3-AUDIO-MAX、H3-VIDEO-MAX、H3-FULL-MAX。

## 复现与证据

本机路径以 SOFTWARE 的 `out/n3` 为基准。对照工作树在 `../vg`，对应 CModel 为 `../../../FTLPU-CMODEL/out/vg`，两棵基线树的源代码与各自 main 起点一致。新 CModel 为 `../../../FTLPU-CMODEL/out/n3`，本地保存为 `4e0e4c0`。基线 MAX 构建支持 NVX2 与 NVX3，H3 的对照包为冻结的 NVX2，按实际二进制头判定。基线 LPU32 编译器和运行器位于 `build-before`。已保留的 H3 包、官方权重、PyTorch 导出输入及原生参考不纳入 Git。重做实验请使用新的空输出目录，或直接重放下述审计命令。

[LPU32 逐窗数据](../../results/nvx3-only/lpu32.csv)和 [MAX TopK 逐窗数据](../../results/nvx3-only/max-topk.csv)提供可复算的分母和原始槽拍。

使用 MSVC x64 Release、Ninja、LLVM 与 MLIR，Python 按仓库前端环境配置。LPU32 使用两版各自 ftlpu-lpu32.json，将 sxm.transpose_architecture 设为 fifo。目标对应 `tmp/nvx3-base/ftlpu-lpu32-fifo.json` 和 `tmp/nvx3-base/nvx3-fifo.json`。MAX 使用各自 config/ftlpu-max.json。两者均为 FLAT，MAX 启用 PAGE_HOLD。SOFTWARE 编译示例如下。编译测试时还须构建下文列出的 C++ 测试目标。

```powershell
$cm = (Resolve-Path ../../../FTLPU-CMODEL/out/n3).Path
$old = (Resolve-Path ../../../FTLPU-CMODEL/out/vg).Path
$max = "$cm/config/ftlpu-max.json"
$fifo = (Resolve-Path tmp/nvx3-base/nvx3-fifo.json).Path
$opts = @("-DCMAKE_BUILD_TYPE=Release","-DCMAKE_TRY_COMPILE_CONFIGURATION=Release","-DFTLPU_DDR_TIMING=FLAT","-DCMAKE_CXX_FLAGS=/DWIN32 /D_WINDOWS /EHsc /bigobj /utf-8")
cmake -S . -B build -G Ninja @opts "-DFTLPU_CMODEL_DIR=$cm" "-DFTLPU_HARDWARE_CONFIG=$fifo"
cmake -S . -B build-max -G Ninja @opts "-DFTLPU_CMODEL_DIR=$cm" "-DFTLPU_HARDWARE_CONFIG=$max" -DFTLPU_EXPERIMENTAL_PAGE_HOLD=ON
foreach ($b in "build","build-max") {
  cmake --build $b --target ftlpu_compile ftlpu_opt compiled_stage_file_runner resident_stage_pair_runner ftlpu_icu_program_export nvx3_overlap_test
}
```

基础用例需按两版代码分别运行。下面为迁移后命令，旧版使用旧目标、旧工具和对应基线脚本。普通 GDN 的 DDR 交接由同一个 verify_state_handoff 在设备输出后追加验证，命令合写为 --verify-ddr。

```powershell
$r = "results/nvx3-only/after"
python -B compiler/tests/fx_gated_delta_rule_test.py --build build --target $fifo --out "$r/gdn" --verify-ddr
python -B compiler/tests/fx_gated_delta_rule_test.py --build build --target $fifo --out "$r/gdn-history" --with-history --verify-ddr
python -B compiler/tests/deepseek_v41_native_rope_test.py --build-dir build --target-config $fifo --reference-dir $r --output-dir "$r/rotary" --synthetic --expect-vector
$top = @("--resident-vxm","--stage","topk","--tokens",4,"--candidates",513,"--topk",512,"--position",1025)
python -B compiler/tests/deepseek_v41_indexer_test.py --build-dir build --target-config $fifo @top --output-dir "$r/topk"
python -B compiler/tests/deepseek_v41_indexer_test.py --build-dir build-max --target-config $max @top --output-dir "$r/topk-max"
python -B compiler/tests/nvx1_arithmetic_runtime_test.py --build-dir build --target-config $fifo --out "$r/arithmetic"
python -B compiler/tests/nvx3_model_comparison.py results/nvx3-only rotary gdn/t32 gdn/t1 gdn-history/t32 gdn-history/t1 topk arithmetic --csv results/nvx3-only/lpu32.csv
python -B compiler/tests/nvx3_model_comparison.py results/nvx3-only topk-max --mxms-per-hemisphere 2 --csv results/nvx3-only/max-topk.csv
python -B tools/model_status/regression.py run --profile LPU32 --build-dir build --target-config $fifo --case Q4-QK-32 --case DS-QK-32
python -B tools/model_status/regression.py run --profile LPU-MAX --build-dir build-max --target-config $max --case Q4-QK-MAX --case DS-QK-MAX --case H3-JOINT-QK-MAX
```

H3 使用已校验的相同公共输入，导出配置及输入来源见 [S320 绑定图记录](../../compiler/docs/vxm-groups.zh-CN.md)。旧程序仅使用基线导出器。两版任务的运行时 ICU 在 device/actual/task0/runtime_icu_programs，实际流水在 device/actual/runtime.pipeline.csv。下面是相同流程的 PowerShell 命令。复核已留存的执行结果时只跑最后的 audit 阶段。

```powershell
foreach ($n in "ff","att") {
  $src = "../vg/tmp/$n"
  $a = "results/nvx3-only/before/$n/device/actual"
  $d = "$r/$n-final"
  $case = @("--case","ffn","--reference","../vg/tmp/ff-ref/native_order_w8.f32")
  $env:FTLPU_WEIGHT_DDR_LAYOUT = $null
  $env:FTLPU_FILE_RUNNER_SXM_ARCHITECTURE = "fifo"
  $env:FTLPU_SESSION_PROGRESS = "1"
  if ($n -eq "att") {
    $env:FTLPU_WEIGHT_DDR_LAYOUT = "AUTO"
    $case = @("--case","attention")
  }
  New-Item -ItemType Directory -Path $a
  & ../vg/build/runtime/resident_stage_pair_runner.exe --package "$src/device/model.ftlpum" "$src/device/inputs.txt" $a *> "$a/execution.log"
  & ../vg/build/runtime/ftlpu_icu_program_export.exe "$a/task0/actual.runtime.ftlpu" "$a/task0/runtime_icu_programs" --compute-imem-segments --pre-execution-dir "$a/task0/actual.pre_execution"
  $args3 = @("--base",$src,"--baseline-actual",$a,"--build","build-max","--target-config",$max,"--out",$d)
  foreach ($stage in "compile","verify","execute","audit") {
    python -B compiler/tests/h3_groups_test.py @case @args3 --stage $stage
    if ($LASTEXITCODE) { throw $stage }
  }
  & build-max/runtime/nvx3_overlap_test.exe "$d/device/task0.ftlpu"
  Copy-Item "$src/bundle/bound.kernel.mlir" "$d/device/kernel.mlir"
  foreach ($mode in "saved","fresh") {
    $flag = @()
    if ($mode -eq "fresh") { $flag += "--fresh-plan" }
    python -B compiler/tests/connected_tensor_handoff_test.py --compile build-max/compiler/ftlpu-compile.exe --opt build-max/compiler/ftlpu_opt.exe --target-config $max --case "$d/device" --out "tmp/nvx3-base/$n-$mode" @flag
  }
}
```

两项 H3 用例已在保存和重新生成 Plan 两种模式下通过独立 Stream 重放，检查记录在 `tmp/nvx3-base/{ff,att}-{saved,fresh}/check.json`。两项均通过合法 Schedule 校验并拒绝缩短排空的反例。实际包的重叠检查覆盖 105 和 64 个权重页租约。CModel 两套配置各通过 5 项 VXM CTest。SOFTWARE LPU32 的回归覆盖前端协议、Triton 设备、Macro 域、镜像、程序装载、固定 ABI 重放、资源日历、命令、二进制与重叠。另有 ICU 导出校验 9 项和状态回归工具 18 项。

```powershell
ctest --test-dir build --output-on-failure -R "^(vxm_sequential_command_test|vxm_sequential_binary_test|nvx3_overlap_test|native_compute_image_test|program_load_runtime_test|ftlpu_physical_resource_calendar_test|triton_native_device_test|macro_domain_lowering_test|device_schedule_replay_test|hf_frontend_protocol_test)$"
python -B compiler/tests/test_native_icu_export_check.py
python -B -m pytest tools/model_status/test_regression.py -q
```
