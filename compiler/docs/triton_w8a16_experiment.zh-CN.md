# FTLPU Triton W8A16 首版实验报告

相对原 FTLPU 调度，LPU32 CModel 上的独立 Linear 在三个形状上将末次 MEM 写回周期降低 **11.4%–46.8%**，稠密和单专家 FFN 的片上调用周期分别下降 **0.55%** 和 **0.25%**。固定双缓冲与写回策略后，Linear 的分块和循环顺序主要影响权重读量、累加器占用和指令镜像大小。注入 SRAM 读口争用后，M 放在最内层还能缩短输出写回时间。

## 接入范围与实验口径

`ftlpu-compile --triton-kernels` 接受离线从 TTIR 验证得到的 manifest，在 StableHLO 导入后的 FTLPU Kernel IR 或直接输入的 Kernel IR 上选择实现，再由 FTLPU 后端生成 Commands。当前有两种 Triton 模板。 [选择层实现](../src/Dialect/Kernel/Transforms/SelectTritonKernels.cpp#L201) · [接入与复现](compiler_architecture.zh-CN.md#选择-triton-w8a16-实现)

- **`w8a16_linear`** 覆盖独立 BF16 × INT8 投影。三维模式传入 `BLOCK_M/N/K`，用 `--triton-loop-order` 显式指定循环顺序，用 `--triton-reuse-weights` 允许 M 内层复用权重。FFN `down_proj` 复用 Linear 模板接收 `BLOCK_N`，分块须包含完整的硬件输出波次。两个分页 FFN 实例在强制绑定 Down 时生成了与只绑定 Gate/Up 相同的指令镜像，未测得 Down 的独立收益。 [Linear 配置](../src/Dialect/Kernel/Transforms/SelectTritonKernels.cpp#L245) · [Down 波次约束](../src/Dialect/Schedule/Transforms/FfnDownProjectionEmitter.cpp#L117)
- **`w8a16_gate_up_swiglu`** 匹配稠密和静态单专家 FFN 的 Gate/Up 与 SwiGLU 子图。当前只扫描 `BLOCK_N`，`BLOCK_K=32`。Attention、Gated DeltaNet 和动态 MoE 路由在这两种模板的接入范围之外。 [FFN 匹配](../src/Dialect/Kernel/Transforms/SelectTritonKernels.cpp#L272) · [编译入口对动态 MoE 的检查](../tools/ftlpu_compile.cpp#L330)

每组固定 LPU32 目标、输入、权重、量化和精度。Linear 从 StableHLO 编译，首版用 Qwen3-30B-A3B 专家 Up 权重切片，三维复测用固定种子的测试权重。FFN 使用 Qwen3.5-0.8B 第 0 层和 Qwen3-30B-A3B 第 0 层专家 0 的官方权重，输入为固定种子的合成 BF16 激活。Linear 检查独立 NumPy 参考的 BF16 逐位一致性。FFN 各档与原 FTLPU 输出逐位一致，对独立 NumPy 参考的 NRMSE 分别为 **0.745%** 和 **0.543%**。 [Linear 脚本](../tests/triton_linear_tiling_experiment.py) · [FFN 对照数据](../../out/triton-kernel-v1/report-ablation/summary.json)

## 相对原 FTLPU 的收益

| 工作负载 | CModel 指标 | Triton 配置 | 原 FTLPU → Triton | 降幅 |
|---|---|---|---:|---:|
| Linear `M/N/K=32/256/128` | 末次 MEM 写回周期 | `32/128/32`，`nmk` | 1025 → 545 | **46.8%** |
| Linear `64/256/256` | 末次 MEM 写回周期 | `64/128/64`，`knm`，权重驻留 | 2885 → 2081 | **27.9%** |
| Linear `128/1024/2048` | 末次 MEM 写回周期 | `128/64/64`，`knm`，权重驻留 | 148033 → 131105 | **11.4%** |
| 稠密 FFN `M/hidden/intermediate=32/1024/3584` | 片上调用周期 | `BLOCK_N=256` | 184427 → 183419 | **0.55%** |
| 单专家 FFN `32/2048/768` | 片上调用周期 | `BLOCK_N=256` | 85499 → 85283 | **0.25%** |

Linear 的配置按 `BLOCK_M/N/K` 列出，三组都无额外 SRAM 争用。FFN 取 `Session.Invocation` 的区间长度。`C2C.HostOutput` 累加了未重置的设备时钟，完整 trace 末点不足以估算端到端加速。 [Linear 边界形状](../../out/triton-linear-tiling/boundary/summary.json) · [Linear 小形状](../../out/triton-linear-tiling/small/summary.json) · [Linear 大形状](../../out/triton-linear-tiling/large/summary.json) · [FFN 数据](../../out/triton-kernel-v1/report-ablation/summary.json) · [回传计时实现](../../runtime/src/runtime/model_session.cpp#L1304)

### Linear 双缓冲与末段写回

在 `32/256/128` 上，保留 `BLOCK_N=128/256`、移除 `ftlpu.triton_overlap_weights` 后，两档的末次写回都是 **997 周期**，比原 FTLPU 的 1025 周期早 28 周期。启用新路径后，单个 MXM 的计算发射间隔从基线 **64** 缩到 **32 周期**。第一段计算占用 `[15,47)`，下一块权重在 `[43,47)` 已装入另一缓冲。新路径还在最后一段 K 归约时直接输出并清空累加器，省掉分块对照中的显式 `AccumulatorRead`。因此 **997→545** 是权重加载重叠、发射调整和写回组织的合计变化，现有消融无法给三者分别计时。MEM 读写仍为 **3072/512** 次。 [Linear 消融与 trace](../../out/triton-kernel-v1/report-ablation/summary.json) · [Linear 调度实现](../src/Dialect/Schedule/Transforms/LinearProjectionScheduleEmitter.cpp#L560)

较大形状中，采用 M 内层与权重驻留的配置可以保持原 FTLPU 的权重读量，同时把双缓冲流水带到多 M tile。例如 `128/1024/2048` 的 `BLOCK_M/N/K=128/64/64`、`knm` 配置和原 FTLPU 都读 **65536** 次权重，末次写回提前 **16928 周期**，指令镜像从 **2.22 MB 降到 1.32 MB**。同一形状也有末次写回相同、权重读和指令镜像更大的 Triton 配置。 [原 FTLPU 与三维配置](../../out/triton-linear-tiling/large/summary.json)

### Gate/Up + SwiGLU 的流水与写入

| FFN 片上调用周期 | 原 FTLPU | `BLOCK_N=64` | `128` | `256` |
|---|---:|---:|---:|---:|
| 稠密 | 184427 | 184427 | 183755 | 183419 |
| 单专家 | 85499 | 85499 | 85355 | 85283 |

三档都移除了多余的 Gate SRAM 副本写入，稠密和单专家分别少 **7168** 和 **1536** 次。`64` 档的调用周期与基线相同，说明这些写入未延长本次调用的关键路径。MEM 读次数相同，Gate/Up 的主结果仍写入 MEM 后交给 VXM。`64` 档只绑定 Gate/Up + SwiGLU，Down 沿用原路径。 [Gate 写入路径](../src/Dialect/Schedule/Transforms/FfnProjectionEmitter.cpp#L1123) · [FFN 三档对照](../../out/triton-kernel-v1/report-ablation/summary.json)

基线每 **56 周期**送入一个 64 列组，其中 32 周期用于送入 32 行，24 周期用于等待链和 MEM 传输。当临时读与结果写的 SRAM 队列互不冲突时，同一 `BLOCK_N` 内发射间隔可缩到 **32 周期**。`128` 每两组省一次等待，`256` 每四组省三次。`256` 相比基线省下的 **42 × 24 = 1008** 和 **9 × 24 = 216** 周期，与两个 FFN 的片上调用差值一致。`256` 相对 Triton `128` 则再省 **336** 和 **72** 周期。Gate/Up 归约、权重分页和 Down 仍占据调用的大部分时间。 [VXM 发射间隔](../src/Dialect/Schedule/Transforms/FfnSwishStageEmitter.cpp#L383) · [VXM 与调用区间](../../out/triton-kernel-v1/report-ablation/summary.json)

## 固定流水策略的 Linear 配置对照

以下对照统一启用双缓冲与末段 K 直接写回。三维模板与 TTIR 导入器使用 M×N 网格，FTLPU 接收三个逻辑分块并按 `32×64×32` 物理分块发射。循环顺序由编译器参数指定。 [TTIR 模板](../tools/triton_w8a16_kernel.py) · [Linear 调度实现](../src/Dialect/Schedule/Transforms/LinearProjectionScheduleEmitter.cpp#L238) · [实验脚本](../tests/triton_linear_tiling_experiment.py)

- **`BLOCK_N`。** `32/256/128` 上三维模式的 `64/128/256` 均在 **545 周期**完成写回。首轮单 N 分块实现中，`128/256` 同周期但指令镜像为 **5428/3624 B**。那组镜像差异来自首轮的循环编码。 [三维同策略复测](../../out/triton-linear-tiling/boundary/summary.json) · [首轮指令镜像](../../out/triton-kernel-v1/linear-lpu32/summary.json)
- **`BLOCK_M`。** 在 `128/1024/2048` 上固定 `nkm` 并允许权重驻留，`M` 块宽 `32/64/128` 的权重读次数为 **262144/131072/65536**，每个 MXM 的累加器占用为 **32/64/128 行**，都在 **131105 周期**完成写回。较大的 M 块提高了同一权重块的复用次数，也需要同时保留更多部分和。在 `64/256/256` 上固定 `nkm` 和 `BLOCK_N/K=128/64`，`BLOCK_M=32/64` 无争用时均为 **2081 周期**，加入相同争用后分别为 **4097/2081 周期**。 [大形状参数扫描](../../out/triton-linear-tiling/parameter-sweep.json) · [M 分块争用对照](../../out/triton-linear-tiling/contention/summary.json)
- **`BLOCK_K`。** 在 `128/1024/2048` 上固定 `nmk`，`K` 块宽 `32/64/128` 改变一个逻辑循环包含的物理 K 步数。镜像从 **5.28 MB 降到 1.37 MB**，权重读保持 **262144** 次，末次写回保持 **131105 周期**。同一形状的三种顺序对照也都维持每 32 周期发射一段计算。 [大形状参数扫描](../../out/triton-linear-tiling/parameter-sweep.json)

### 固定分块，只改循环顺序

保持上一组的 `M/N/K=64/256/256`、输入、权重和 scale，固定 `BLOCK_M/N/K=64/128/64`、两个 MXM 切 N、双缓冲、末段 K 直接写回以及权重驻留开关。顺序按外到内写。争用组在东侧 SRAM `slice 20, bank 0` 注入相同的 **3840 次**背景读，每 64 周期占 60 周期。两组各六种顺序的输出均与独立 NumPy 参考 BF16 逐位一致。 [无争用结果](../../out/triton-linear-tiling/contention-order/quiet/summary.json) · [争用结果](../../out/triton-linear-tiling/contention-order/pressure/summary.json)

| 最内层 | 顺序 | 末次写回，无争用 | 末次写回，有争用 | 有争用时 MXM 启动间隔 | 权重 SRAM 读次数 | 每个 MXM 累加器行数 |
|---|---|---:|---:|---:|---:|---:|
| M | `nkm` / `knm` | 2081 | **2081** | 32 | 2048 | 64 / 128 |
| N | `mkn` / `kmn` | 2081 | **4097** | 64 | 4096 | 64 / 128 |
| K | `mnk` / `nmk` | 2081 | **4097** | 64 | 4096 | 32 / 32 |

Trace 中背景流 `E31` 占用权重读口的 `[5,65)`、`[69,129)` 等区间，前台流 `E0` 每 64 周期只能安排一次 4 周期的读。M 在最内层时固定 `(N,K)`，一次加载供两个相邻 M 步消费，MXM 仍每 32 周期启动。N 或 K 在最内层时，每一步都换权重，MXM 每 64 周期启动。每个 MXM 执行 64 段计算，**63 × 32 = 2016** 周期解释了末次写回差值。所有顺序都读 **8192 次**激活。**4097→2081** 是两个 Triton 顺序在同一争用条件下的末次写回差值。固定背景流使六组的 runner 总周期均为 **4224**。 [M 内层 trace](../../out/triton-linear-tiling/contention-order/pressure/m64-n128-k64-nkm-reuse/execution.csv) · [N 内层 trace](../../out/triton-linear-tiling/contention-order/pressure/m64-n128-k64-mkn-reuse/execution.csv) · [K 内层 trace](../../out/triton-linear-tiling/contention-order/pressure/m64-n128-k64-nmk-reuse/execution.csv)

## Attention V 投影接入

使用 Qwen2.5-1.5B 的完整 Attention 子图和固定种子的合成权重、激活。子图包括输入 RMSNorm、带 bias 的 Q/K/V 投影、RoPE、GQA、因果 Softmax、PV 和 O 投影。目标为 LPU32，32 个 prefill token，V 的 `M/N/K=32/256/1536`。四组使用同一模型入口、输入、分页和输出布局，仅改变 V 权重读指令的 N 分组。`BLOCK_K=32`，原调度的双缓冲和 Projection/RoPE 串行策略固定。 [复现实验脚本](../tests/triton_attention_v_experiment.py)

| V 实现 | CModel 调用周期 | MEM 读 / 写次数 | V 权重读指令条目 | 程序镜像 |
|---|---:|---:|---:|---:|
| 原 FTLPU | 104703 | 625492 / 254772 | 16 | 425859 B |
| Triton `BLOCK_N=64` | 104703 | 625492 / 254772 | 64 | 428083 B |
| Triton `BLOCK_N=128` | 104703 | 625492 / 254772 | 32 | 426963 B |
| Triton `BLOCK_N=256` | 104703 | 625492 / 254772 | 16 | 425859 B |

四组的 49152 个 BF16 输出均逐位一致，相对独立参考的 NRMSE 为 0.466%。四条权重页命令及输出绑定一致，运行时均预取 4 页、共 5505024 B，等待 0 周期。原调度已把分页内四组 64 列的 V 权重读取编码到同一个 `READ_3D` 外层循环。64 和 128 列分块将该循环拆成四段和两段，MEM 发射次数与 MXM 时序相同，只有镜像变大。256 列复现原镜像。热点表命中该形状时保留原调度。 [CModel 调参与 trace 汇总](../../out/triton-attention-v/verified/tuning.json) · [自动选择结果](../../out/triton-attention-v/verified/selection.json)

## Attention Q、K 与 QKV 联合对照

沿用 V 实验的完整 Qwen2.5-1.5B Attention 子图、合成输入和权重。LPU32 上以 32-token prefill 测量，Q 的 `M/N/K=32/1536/1536`，K 和 V 为 `32/256/1536`。先分别替换 Q 和 K，再同时替换 Q、K、V。每组扫描 `BLOCK_N=64/128/256`，联合组内三个投影采用同一分块。固定 `BLOCK_K=32`、双缓冲和串行 Projection/RoPE。 [复现实验脚本](../tests/triton_attention_qkv_experiment.py)

| 替换范围 | `BLOCK_N=64` 镜像 | `BLOCK_N=128` 镜像 | `BLOCK_N=256` 镜像 |
|---|---:|---:|---:|
| 原 FTLPU | 425859 B | 425859 B | 425859 B |
| Q | 444723 B | 438003 B | 431379 B |
| K | 428083 B | 426963 B | 425859 B |
| QKV | 449171 B | 440211 B | 431379 B |

十组的完整 Attention 调用均为 **104703 周期**，MEM 读写均为 **625492 / 254772 次**。49,152 个 BF16 输出逐位一致，相对独立参考的 NRMSE 为 0.466%。四条权重页命令（含 ready/release 周期）、RoPE 的输入暂存与后续调度一致。各组运行时均预取 4 页、共 5505024 B，等待 0 周期。 [完整 CModel 对照](../../out/triton-attention-qkv/verified/summary.json)

原 FTLPU 每个投影以 16 条权重读指令编码整个输出范围。Q 有 1536 列，即使 `BLOCK_N=256` 仍拆成 6 段，权重读指令从 16 条增至 96 条。K 和 V 各有 256 列，`BLOCK_N=256` 可沿用单段编码。QKV 三档的镜像比原版大 1.30%–5.47%。Trace 中 MXM 计算时序、双权重缓冲重叠和最后一次 MEM 写回均相同，分块收益仅体现为 Triton 候选之间更紧凑的指令编码。Q、K 和联合 QKV 同时进入热点表比较，编译器选择完整实测过的一组。当前各候选周期持平，保留原 FTLPU，交换 manifest 顺序后结论一致。 [LPU32 热点配置表](../config/triton_w8a16_lpu32.json)

## Macro 压缩与跨 Triton tile 合并复测

显式 `--icu-compression macro` 接入 direct 路径的硬件 Macro frontend。Schedule 和 Command IR 继续表达 FU 专用循环域，编码阶段将支持的 MEM/MXM 队列转换为 Macro 描述符。独立的交错 Read/Write 测试用两个 Macro 描述符重放了 128 次等价发射。Attention 的 direct 转换逐段处理源循环域，跨 tile 合并在生成物理权重读域时完成。 [Macro 指令格式](icu_macro_isa.zh-CN.md#编译器模式) · [跨 tile 合并](../src/Dialect/Schedule/Transforms/AttentionProjectionEmitter.cpp#L640)

沿用上节完整子图和输入，使用 `triton_attention_qkv_experiment.py --icu-compression macro --qkv-only`。Schedule 按物理读队列、权重页、bank、地址规律和串行投影的发射节拍合并。三档 Triton 的逻辑 `BLOCK_N` 仍由 TTIR 校验，Q、K、V 在该 fixture 中各恢复为 16 条权重读包。原 FTLPU 与三档 QKV 的 Macro 文件均为 **576946 B**，逐字节一致。将修复前的 `BLOCK_N=256` Command IR 用同一 Macro 编码器重新编码，文件为 **586514 B**，逻辑发射仍与基线等价。 [复测数据](../../out/triton-attention-macro/verified/summary.json) · [修复前 Macro 二进制对照](../../out/triton-attention-macro/split-qkv-inspect.log)

四组完整 Attention 均为 **104703 周期**，MEM 读写均为 **625492 / 254772 次**，49152 个 BF16 输出逐位相同，相对独立参考的 NRMSE 为 0.466%。权重页和 RoPE 输入布局一致。CModel 各加载 134 个 Macro 队列，指令预取 80 周期。热点表按物理编码和合并版本匹配，三档周期持平，交换 manifest 候选顺序后均保留原 FTLPU 调度。文件体积包含分页运行时用于最终链接的原生队列配方。相同原 FTLPU 调度从 `none` 到 `macro`，主队列 iMEM 估算从 **284436 B** 降到 **118948 B**，完整文件从 **425859 B** 增至 **576946 B**。两种大小应分别比较。 [Macro 文件组成](../../out/triton-attention-macro/verified/baseline/storage.log)

## Triton RoPE 接入与逐对流水

LPU32 使用同一份 Qwen2.5-1.5B 完整 32-token Attention 子图、输入和权重，所有组启用 `--icu-compression macro`。RoPE 模板按两个相邻 head 表达同一位置的系数广播，TTIR 导入器逐位置、逐 head 验证半区配对、bias、旋转公式和 BF16 乘积舍入。未启用逐对流水时，Triton 绑定生成的指令镜像与原生 overlap 逐字节一致。 [TTIR 模板与导入](../tools/triton_rope.py) · [CModel 数据](../../out/triton-rope/summary.json)

| 实现 | 完整 Attention 周期 | 首次 QK 计算周期 | 每个暂存 bank 的原始 Q/K 行数 | 镜像 |
|---|---:|---:|---:|---:|
| 原生 overlap off | 104703 | 61753 | 1536 | 576946 B |
| 原生 overlap on | 97839 | 54889 | 128 | 624648 B |
| 仅绑定 Triton RoPE | 97839 | 54889 | 128 | 624648 B |
| 仅 Q 逐对流水 | 97839 | 54889 | 128 | 640388 B |
| 仅 K 逐对流水 | 97588 | 54638 | 128 | 628854 B |
| Q/K 逐对流水，复用暂存行 | 97588 | 54638 | 64 | 641514 B |

一个 head 的 128 列由两对旋转块组成。原生 overlap 等一整个 head 的两个旋转对都就绪再做 RoPE。逐对流水让第一对开始旋转时 MXM 推进第二对，第一对的暂存读取完成后，第二对复用相同的 SRAM 行。K 路径缩短了 QK 的等待，第一次 QK compute 与完整调用都提前 251 周期。选择 Q/K 都启用，以同时保留整图周期收益和 50% 的原始 Q/K 暂存行降幅。镜像增加 2.70%。权重页绑定、页数和 Attention 输出布局保持一致。 [自动选择记录](../../out/triton-rope/selection.json)

| 相对最快原生的动态 MEM 发射 | 原生 overlap on | Q/K 逐对流水 |
|---|---:|---:|
| 原始 Q/K 暂存读 / 写 | 17920 / 7168 | 17920 / 7168 |
| RoPE 乘积读 / 写 | 8192 / 8192 | 8192 / 8192 |
| `sin/cos` 系数表读 | 14336 | 14336 |
| 全图 MEM 读 / 写 | 625492 / 260916 | 625492 / 260916 |

所有完整子图组的 49152 个 BF16 输出逐位一致，独立参考 NRMSE 为 0.466%。同半区 CModel 微实验用一次 cos、一次 sin 读取，把系数留在本地 VXM 标量寄存器，供同一位置的两个 head 消费。完整子图按 head 推进 32 个位置，槽位无法保留所有位置的系数，逐对暂存也只容纳一个旋转对。完整子图的系数复用和联合配置仍待实现与测量，本次热点表仅记录通过验收的逐对流水。 [系数复用微实验](../tests/triton_rope_coeff_reuse_test.cpp) · [Trace 统计脚本](../tests/triton_rope_experiment.py)

## 完整 Attention 的同位置系数复用

沿用同一 Qwen2.5-1.5B 32-token 子图和 Macro 模式。K 的两个相邻 head 在同一位置依次执行。两路系数经一次读入后保存在同半区 VXM 的 C3/C7，供两个 head 使用。保留原来的 bias、BF16 乘积舍入、权重页和 QK/KV 输出布局。仅系数模式先暂存两个完整 head，联合模式改为先暂存两个 head 的同一旋转对。 [生成实验 manifest](../tools/triton_rope.py) · [完整 CModel 结果](../../out/triton-rope-reuse/summary.json)

| 实现 | 完整 Attention 周期 | 系数表 MEM 读 | K bias MEM 读 | 每个 bank 的 Q/K 原始暂存行 | Macro 镜像 |
|---|---:|---:|---:|---:|---:|
| 原生 overlap on | 97839 | 14336 | 64 | 128 | 624648 B |
| 仅 Q/K 逐对流水 | 97588 | 14336 | 64 | 64 | 641514 B |
| 仅 K 同位置系数复用 | 106344 | 13312 | 2048 | 256 | 973064 B |
| Q/K 逐对流水 + K 系数复用 | 106399 | 13312 | 2048 | 128 | 992812 B |

四组的 49152 个 BF16 输出逐位一致，NRMSE 为 0.466%。系数复用将 K 的系数读从 2048 降到 1024，完整 Attention 的系数读减少 7.14%。按位置切换 head 后，bias 由每个 head 各缓存一次改为逐位置供数，多出 1984 次读。全图读次数因此从 625492 增到 626452，写次数保持 260916。等待相邻两个 head 就绪及逐位置装载系数、计算和排空，导致 QK 首次计算从 54889 推迟到 63394 或 63449。两种配置的完整调用分别比原生 overlap 慢约 8.7%。

尝试把相同调度覆盖全部 12 个 Q head 和 2 个 K head 时，VXM 最繁忙队列需要 5601 个 iMEM 槽，联合配置需要 5622 个，目标容量为 2048。编译器对这两种超容量配置给出诊断。热点表保留 97588 周期的逐对流水配置。即使传入包含 Q/K 系数复用请求的 manifest，自动编译仍输出该实测镜像。 [容量与自动选择验证](../../out/triton-rope-reuse/validation.json)
