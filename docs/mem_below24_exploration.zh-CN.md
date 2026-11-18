# 24 slices 及以下的 MEM 配置探测

## 2026-11-17 四模型 24/20 slices 回归与 v66 队列修复

本轮以冻结 v63 重跑两档的既定 10 项编译矩阵：24 slices 仍为 6/10，20 slices 仍为 4/10。完整范围及每项最新数值运行回执汇总在 `results/mem_parameterization/four_models_24_20/README.md` 和 `acceptance.json`。数值回归使用 v63 对应的物理 CModel，不把 v66 的局部修复扩大声明为全部模型重新验收。

本轮实际数值回归已全部完成：20/24 slices 各自的 DeepSeek mHC、Norm、SWA，GLM QKV/RoPE、Flash core 共 10 次入口均通过。GLM core 使用同一配置本轮真实 QKV 输出；没有跨配置复用 fixture。实际 runtime pipeline 和 ICU program 保存在各自固定结果子目录，Flash core 位于 `glm_prefill/flash`。这些通过项不代表 Qwen 完整层或 GLM 完整 decoder 已通过。

新增修复（v66）：ScaledMatvec 的矩阵/Key/value 读取，与 scale/beta 广播表读取的并发关系需一起参与图级分配。此前只排除 scale 表，可能让 beta 捕获与矩阵连续 READ3D 共用 ICU；value 的 epilogue 也可能与 scale 表共用队列。现在排除这些并发队列，仍由原有 SRAM 活跃区间保护数据，不插入手写周期补丁。

20-slice 局部 `[H=1,K=128,V=128]`，带 readout 和原矩阵保留，FP32 ingress 与 BF16 ingress 两种测试均数值通过，实际 pipeline/ICU program 位于 `mem20/scaled_matvec_{fp32,bf16_ingress}_h1_k128_v128/`。FP32 版本 updated、correction、scaled 和 retained-input 与参考完全一致，product/readout NRMSE 分别为 `6.8448e-8` / `6.4913e-8`。旧 v63 同一 FP32 测试在真实 ICU 队列校验失败，证据保存在 `scaled_matvec_fp32_h1_k128_v128_v63_baseline`。10 项 C++ 单测通过，见 `unit_tests_v66.json`。

局部复现：

```powershell
python compiler/tests/scaled_matvec_streaming_test.py --build-dir results/mem_parameterization/toolchain_mem20_v66 --target-config results/mem_parameterization/generated_config/ftlpu-lpu32-mem20.json --output-dir results/mem_parameterization/mem20/scaled_matvec_fp32_h1_k128_v128 --with-readout --retain-input --heads 1 --key-dim 128 --value-dim 128 --full-fp32-ingress
```

各模型数值复现使用 `tools/run_mem_configuration_tests.py --slices 20 --toolchain results/mem_parameterization/toolchain_mem20_v63 --target-config results/mem_parameterization/generated_config/ftlpu-lpu32-mem20.json --case DS-SWA`；24-slice 同时替换三个配置参数。`--case` 可选 `DS-MHC`、`DS-NORM`、`DS-SWA`、`GLM-QKV`、`GLM-FLASH`。GLM 必须先完成同档 `GLM-QKV`，core 默认读取其 `glm_prefill/projections/fixture.npz`。

v66 的 24-slice Qwen3.5 linear 完整层编译通过，程序及 39 份输入与 v58 逐字节相同（`compile_regressions/24_automatic/Q35-L/v66/equivalence_v58.json`），保留已有数值结论。v66 的 20-slice 整层仍失败于 `58:3 rows=512`，没有执行失败的程序。尝试细化旧状态原位复用未解决该问题，已撤回该尝试。

剩余阻塞不变：24-slice Qwen2.5/Qwen3.5 full-attention 的 Query/Key 并发队列，Qwen2.5 decode 的 RoPE FIFO；20-slice 旧复合 attention 需要 16 个非权重激活 slices；GLM 旧整层 RoPE 工作区在 24 slices 下超出行容量。应继续迁移公共 ordinary-planar attention 编排，不通过重启旧 distributed16 布局或放宽 ICU 规则处理。

## 2026-11-17 继续：v63 的常量驻留与融合链队列分配

在不改变模型、精度、MEM 容量及 ICU 规则的前提下，又完成两处回退：

1. 双侧常驻的 FP32 单行常量向量放不下时，先保存单侧 planar 初始上传，消费者前使用已有图搬运准备其双侧输入。消费者仍须独立通过队列和容量检查。
2. 对启用寄存器临时值的普通 ALU 链，输出只排除同一融合链实际读取的公共输入队列。其他串行链的输入/输出仍受完整 SRAM 存活范围保护，不再一律被视为并发队列占用；私有工作区的排除继续保留。

20-slice Qwen3.5 linear 整层已越过 `delta_decay` 的输入与两个输出分配。当前失败转移到节点 58 的 `ScaledMatvec` updated-state 输出：`graph SRAM allocation failed for 58:3 rows=512`。这是编译失败，不是数值通过；没有启动失败整层的 CModel。后续需要减少状态更新阶段同时保留的矩阵副本，并证明旧状态能否安全原位复用，不能直接去掉队列限制。

v63 局部 gate/decay `[32,16]` 数值仍通过，两输出 NRMSE 保持 `0.0004056711` / `0.0003498027`；10 项 C++ 回归通过。固定局部结果目录及实际 pipeline、ICU program 已更新至 v63，文件哈希在 `execution_identity_v63.json`。上节复现命令的版本参数替换为 v63 即可。整层失败证据为 `results/mem_parameterization/compile_regressions/20_automatic/Q35-L/v63/result.json`；单测为 `unit_tests_v63.json`。

24-slice Qwen3.5 linear 整层 v63 编译回归通过，生成程序与全部输入二进制均与已验收 v58 逐字节一致（`compile_regressions/24_automatic/Q35-L/v63/equivalence_v58.json`）。因此保留原数值结论，没有把程序等价检查称为新一轮 CModel 数值运行。

## 2026-11-17 增量：20-slice VXM 寄存器临时值

本轮冻结版本为 `toolchain_v61` / `toolchain_mem20_v61`，没有改变下面 v58 已验收结果的版本归属。新增低容量回退：普通 VXM ALU 融合链内部通过 Previous/ALU 传递、且不被链外使用的值不再占用 MEM 临时槽；链尾仍分配真实 MEM，图级分配也不再保留寄存器描述符对应的假工作区。输入与私有链尾不能因地址不重叠而共用并发 ICU 队列。原配置能放下时保留原分配方式。

- 局部验收：独立输入的 gate/decay 子图，shape `[32,16]`，FP32 ingress、链内算术及输出。在真实每半球 20 slices 的 CModel 上通过，两个输出 NRMSE 为 `0.0004056711`、`0.0003498027`，原阈值 `0.03` 不变。相同输入在 v58 编译器上因 `vector graph live values exceed MEM capacity` 失败。此结果不代表整层通过，也不是新增的官方权重整层验收。
- 完整 Qwen3.5 linear seq32：v60 越过旧的 `delta_decay` 原生分配错误，但实际 ICU 校验发现 slice16 bank1 的 read/write 域重叠；v61 加入输入/私有链尾的队列分离后，在图级分配报 `graph SRAM allocation failed for -2:16 rows=1`。不得关闭校验或据此宣称整层支持 20 slices。
- 编译时也曾发生主机 `bad allocation`；重试后已进入 SRAM 分配及完整指令校验。该主机错误不作为 LPU 容量下限依据。
- v61 的 10 项 C++ 回归测试通过；未重新验收所有模型和配置。此前完整 Qwen3.5 linear 层的已验证下限仍为 24 slices；四模型现有 10 项编译范围共同通过的最低已测配置仍为 28 slices，均不是理论硬件下限。

局部复现（仓库根目录，PowerShell）：

```powershell
$env:FTLPU_FILE_RUNNER_SXM_ARCHITECTURE='wide'
$env:FTLPU_FILE_RUNNER_MODEL_SESSION='1'
python compiler/tests/chain_vxm_gates_runtime_test.py --compile results/mem_parameterization/toolchain_v61/ftlpu-compile.exe --graph-compile results/mem_parameterization/toolchain_v61/ftlpu-graph-compile.exe --runner results/mem_parameterization/toolchain_mem20_v61/runtime/compiled_stage_file_runner.exe --target-config results/mem_parameterization/generated_config/ftlpu-lpu32-mem20.json --output-dir results/mem_parameterization/mem20/vector_gates_independent --independent-inputs --fp32-ingress --decay-factor
```

证据：`results/mem_parameterization/mem20/vector_gates_independent/summary.json`、`runtime.pipeline.csv`、`runtime_icu_programs/index.csv`；整层失败记录在 `compile_regressions/20_automatic/Q35-L/v61/result.json`；回归结果在 `unit_tests_v61.json`。继续降低整层容量需要解决标量输入的存活/物化和融合链临时结果的并发队列约束，而非单纯减少行占用。

日期：2026-11-16。这里的 slice 数均为**每半球**数量，全芯片有两个半球。保持 LPU32 其余物理参数、每 bank 8192 行、两 bank、500 MHz、51.2 GB/s 及原外存延迟参数不变，不放宽 ICU 队列、iMEM、SR 路由或数值阈值。

## 测试范围

沿用此前输入及输出契约：Qwen2.5 完整尺寸合成 W8/BF16 单层 prefill seq32（hidden/KV）和 decode past32/current1（hidden、历史/新增 KV）；官方 Qwen3.5-0.8B linear 单层 seq32（hidden、FP32 recurrent state、Conv state）及 full-attention 单层 seq32（hidden）；官方 GLM-4-9B QKV/RoPE 与 attention core；官方 DeepSeek-V4.1 mHC、attention-input/norm、SWA 子图。GLM 整层仅列编译测试。不能将这些子图结果称为四个完整模型部署完成。

## 改动

- target 不再把旧 SXM 的 16-slice 激活面作为所有算子的全局要求。自动布局保留实际 ingress/result 需求及完整权重页组，由各算子检查自身工作集；旧复合 attention 在入口明确拒绝不足 16 个激活 slices 的布局，避免越界。
- 普通 planar Flash tile 取消硬编码的 24-slice 门槛，继续由公共分配器证明各缓冲的地址和队列合法。单测覆盖 16/20/24/28/32/48 slices，包含 FP32 sink，检查每个物理 slice/bank 均合法且各活跃缓冲不共用 ICU 队列。
- 旧 attention 尝试为 Query 两个 bank 原子搜索行区间，为 RoPE product 搜索合法行；失败不留下半个分配。诊断打印各 scratch 的真实结束行。这些行分配改进尚未使 24-slice 完整 attention 通过。
- 紧凑图重排检查 vector 外部操作数与同一二元运算内部操作数的队列冲突，而不只检查两个外部输入。仍通过正式逐周期排程校验，不插入预测预取完成时间的 NOP。
- 统一入口增加 `GLM-FLASH`。独立 core 可显式复用其他配置已执行、哈希校验通过的逻辑 Q/K/V fixture；记录其原始 compiler/runtime/target，明确不代表当前配置完成了 QKV projection。
- Qwen3.5 linear 的单 head 状态更新不再分配从未访问的第二份 correction 广播表。K/矩阵输入与并发读取的 scale 表保持独立 ICU 队列；原始 scale/beta 完成广播后，其队列允许被后续结果写入复用，仍保护所有活跃 SRAM 行。
- 公共输入还需跨阶段存活：readout 的 Query 即使晚于 scale 表使用，也不能与该表占同一 SRAM 地址。输入别名/物化现在检查与原生工作区的地址重叠，发现冲突时交给公共分配器重新放置，不仅检查同周期队列冲突。
- 修正短 MEM/SR 路径下单 K32 tile 的 beta 准备时刻，保证首个 MXM 返回结果到达前完成标量捕获。等待由实际 FU/路由延迟推导，不预测 DDR 预取完成时间。增加单/双 head、K32/K128、FP32/BF16 输入的局部数值与实际队列检查。

## 编译矩阵

20/24/28 slices 使用冻结编译器 `results/mem_parameterization/toolchain_v58` 重跑全部 10 项编译边界测试，10 项 C++ 单测也全部通过。12/16/32 slices 保留 v53 编译证据，未重新验收为 v58。

| 每半球 slices | 全芯片 slices / MEM | 编译通过 | 通过的编译范围 |
|---|---|---|---|
| 12 | 24 / 12 MiB | 0/10 | 无 |
| 16 | 32 / 16 MiB | 2/10 | GLM planar Flash core、DeepSeek norm |
| 20 | 40 / 20 MiB | 4/10 | 上述两项及 DeepSeek mHC、SWA |
| 24 | 48 / 24 MiB | 6/10 | 上述四项及 GLM legacy dense core、Qwen3.5 linear 完整单层 |
| 28 | 56 / 28 MiB | 10/10 | 全部既定编译范围 |
| 32 | 64 / 32 MiB | 10/10 | 全部既定编译范围 |

GLM QKV 是额外数值入口，不包含在这 10 项编译矩阵中。编译通过与实际数值通过分别记录。当前覆盖全部既定测试范围的最低配置仍为 **28 slices/半球**，不是硬件理论下限。

## 实际数值验收

此前 v53 的 7 项实际 raw-macro CModel 测试通过，共 30 份输出与 24-slice 基线逐字节一致；原误差阈值不变。16-slice GLM QKV 编译被 MEM ICU 读写冲突拒绝，未进入数值执行。以下表格保留这批历史验收的工具链归属。

| slices/半球 | 实际通过范围 | 初始读入＋计算/外存等待 | 诊断/输出回读 |
|---|---|---:|---:|
| 16 | DeepSeek attention-input/norm | 0.439972 ms | 0.107902 ms |
| 16 | GLM planar Flash core | 0.040498 ms | 0.016466 ms |
| 20 | DeepSeek attention-input/norm | 0.439806 ms | 0.103038 ms |
| 20 | DeepSeek SWA 连接子图（9 输出） | 1.962068 ms | 0.705742 ms |
| 20 | DeepSeek mHC（6 输出） | 0.650830 ms | 0.144216 ms |
| 20 | GLM QKV/bias/RoPE | 0.817638 ms | 0.084556 ms |
| 20 | GLM planar Flash core | 0.040530 ms | 0.028754 ms |

GLM Flash 的回读来自独立诊断执行，只列其中回读增量；不能把整次重复诊断耗时加进 resident core 计算时间。DeepSeek 各范围互有包含关系，不能相加称为整层时延。

16-slice GLM Flash 使用 24-slice 已验收官方 QKV fixture；其 core 相对参考的 relative L2 为 0.029079（原上限 0.03），与基线完全相同。20-slice GLM QKV 本轮实际执行通过，随后 Flash 使用该配置刚生成的 Q/K/V。两阶段分别执行；不能称为一个完整 decoder 层或单次融合执行。

没有将 28/32 的其他历史数值测试归入新工具链；编译通过与实际执行通过分别记录。

完整证据及各配置实际 pipeline/ICU program 的路径见 [本轮验收索引](../results/mem_parameterization/below24_exploration/acceptance.json)。

## v58：24-slice 官方 Qwen3.5 linear 整层通过

官方 Qwen3.5-0.8B layer0、seq32、W8/BF16 完整 linear decoder 层，使用匹配物理配置的 CModel 实际执行通过。hidden、FP32 recurrent state、Conv state **三份输出与 28-slice 基线逐字节相同**。原阈值 NRMSE ≤ 0.03、cosine ≥ 0.999 不变；三份输出的 NRMSE 分别为 0.00847104、0.00713651、0.00373527。没有 host 中间计算或额外的模型级算子。

24-slice 使用 v58 实际执行；28-slice 使用本轮重新执行通过的 v57，另以 v58 重新编译，其完整二进制与 v57 逐字节相同。对应原始运行回执和程序哈希均保留，未把旧运行重标为新运行。

同为 500 MHz / 51.2 GB/s、其余硬件参数不变，实际 runtime trace 的时间分解如下。排程时间包含计算与内部流水停顿，不能等同于 FU 纯忙碌时间。

| 项目 | 28 slices/半球 | 24 slices/半球 |
|---|---:|---:|
| 全芯片 MEM 容量 | 28 MiB | 24 MiB |
| 每个原生状态更新 tile 的 heads | 8 | 1 |
| 初始数据读入 | 0.060208 ms | 0.038570 ms |
| 静态计算排程及内部停顿 | 2.601268 ms | 4.176006 ms |
| 动态权重页等待 | 0.125660 ms | 0.040182 ms |
| 输出/状态回读窗口 | 0.128152 ms | 0.122852 ms |
| **完整运行总时延** | **2.915288 ms** | **4.377610 ms** |

MEM 减少 14.3%，但该层总时延增加 50.2%。单 head 分块增加广播、物化及阶段切换次数；计算更长虽然掩盖了更多权重等待，仍不能抵消排程开销。这里证明的是可运行的较小配置，不是性能更优的配置。iMEM DMA 延迟仍未建模；本测试没有单独的诊断回读运行，表中统一列出结果/持久状态回读。

固定结果目录：`results/mem_parameterization/mem24/qwen35_linear/`。内含 `summary.json`、`numerical_errors.json`、`runtime.pipeline.csv` 和 `runtime_icu_programs/index.csv`；后者包含真实 runtime 指令及初始化/重装段。当前覆盖全部既定测试范围的最低配置仍为每半球 28 slices。

## v58 局部状态更新回归

使用匹配 24-slice 物理配置的 CModel，以 raw-macro 执行以下五组测试；均包含 scaled matrix、收缩结果、correction、updated state、readout 和原矩阵后续复用检查。数值阈值仍为各输出 NRMSE < 0.001，实测最大 NRMSE 为 6.845e-8。

| heads | K / V | VXM 输入精度 | 结果 |
|---:|---|---|---|
| 1 | 32 / 32 | 完整 FP32 | 通过 |
| 2 | 32 / 32 | 完整 FP32 | 通过 |
| 1 | 128 / 128 | 完整 FP32 | 通过 |
| 2 | 64 / 64 | 完整 FP32 | 通过 |
| 2 | 32 / 32 | 原 BF16 ingress 路径 | 通过 |

另补测单 head、K128/V128、16 个 scale/beta 系数、Query 来自前置 native 算子的连接图，同样通过数值与队列检查。该局部连接图不替代下面的官方整层 Query 生命周期回归。

单 K32 tile 的 beta 初始化错误在 v53 原编译器也可复现，修复后上述用例均通过。检查覆盖实际 MEM 物理队列的独立性和读写时间域；不再把固定 bank 号当作 ping-pong 的必要条件。每个结果目录均导出真实执行的 ICU program，包含初始化和重装段。

### 公共 Query 与私有工作区的地址存活回归

v57 曾通过完整编译，但实际数值执行发现 hidden 错误，不能作为通过结果。其 recurrent/Conv 状态与 28-slice 基线一致；首 token 的 SRAM 快照定位到 Query 的 slice10/11、bank1、row0–3 被先前的 scale 广播表写入覆盖。两段访问没有周期重叠，因此仅靠 ICU 队列冲突检查无法发现数据丢失。

v58 修复输入与工作区的地址存活检查。对同一官方权重程序停止在首 token readout 之后，读取真实 SRAM State/Query 做诊断比较：两个半球的 readout NRMSE 均由 31.8769 降至 7.164e-8。诊断只读取快照，不向 CModel 注入参考中间值，也不替代整层验收。旧失败和修复后诊断分别保存在 `below24_exploration/linear24_v57_failure.json`、`query_readout_v57.json`、`query_readout_v58.json`。

## v69：普通 planar half-split RoPE 的局部验收

为将旧复合 attention 迁移到较小的工作集，新增逻辑 Kernel 图中的公共 half-split RoPE lowering。C++ 按 head 对低半区和高半区直接生成向量运算，统一分配物理地址和 ICU 队列；没有把子 word 重排伪装成 MEM copy，也没有新增 distributed16 中间缓存。独立输入先物化为图内普通 planar 数据，保留未旋转区域的真实数据依赖。

本轮输入/输出均为 BF16，系数及算术中间结果为 FP32，最终结果转换回 BF16。使用合成输入验证位置旋转，不涉及学习权重；无持久状态。验收范围为正向 RoPE 后串接逆向 RoPE，同时导出两份结果。固定 relative L2 < 0.001，未旋转区域逐 bit 一致。未修改硬件容量或同一 ICU 队列的串行执行约束。

| slices/半球 | 输入 [tokens, heads, head_dim] | 旋转宽度 / 起始偏移 | 测试范围 | 结果 |
|---:|---|---|---|---|
| 24、20 | [32, 12, 128] | 128 / 0 | Qwen2.5 Q 形状，theta=1e6 | 两档均通过 |
| 24、20 | [32, 8, 256] | 64 / 0 | Qwen3.5 Q 形状，theta=1e7 | 两档均通过 |
| 20 | [64, 2, 128] | 64 / 32 | 非零区域偏移、跨 token tile | 通过 |
| 24 | [32, 2, 512] | 64 / 448 | 原相邻配对 interleaved 路径回归 | 通过 |

六项均使用冻结 v69 编译器及对应物理 slice 配置的 CModel，执行真实 raw-macro；最大 relative L2 为 8.801e-6，未旋转区域 bit mismatch 均为 0。另有 10 项 C++ 回归通过。实际 runtime pipeline、实际 ICU program、配置和程序哈希、重跑命令见 [v69 验收记录](../results/mem_parameterization/half_split_rope/README.md)。

这一步完成了独立 RoPE 的公共实现，**旧复合 attention / decoder 入口尚未接入**，因此未新增整层通过项。四模型原编译矩阵仍保留 v63 归属；已通过的 24-slice Qwen3.5 linear 整层仍以 v58 实际数值和后续二进制一致性记录为准。下一步需连接 projection、QK norm、RoPE 与普通 planar attention core，并验证官方权重端到端输出与 KV 状态。

## v73：Qwen2.5 seq32 完整单层在 24 / 20 slices 通过

新增正式逻辑 Kernel 入口 `Q25-P-PLANAR`：输入 [32,1536]，包含完整 attention、两次 RMSNorm、FFN、residual add，输出 hidden [32,1536] 以及 K/V 各 [32,2,128]。初始 KV 为空。使用既有完整尺寸、非零 Q/K 合成 W8A16 fixture，**不是官方 checkpoint 数值验收**。布局、分页、算子分块和 raw-macro 全部由 C++ 生成；CModel 的 host_operations 为 0。

两档均通过严格队列检查和真实 CModel 数值运行，完整 schedule 不含 distributed16。原逐元素误差阈值 `0.25 + 0.05*abs(expected)` 不变；hidden 最大绝对误差为 0.00390625、relative L2 为 0.0002650951，K/V 与参考逐 bit 相同。24/20 两档的三份输出也逐 bit 相同。另有 10 项 C++ 回归通过。

| slices/半球 | 编译 / 数值 | 含初始读入、权重等待及结果回读的总时延 |
|---:|---|---:|
| 24 | 通过 / 通过 | 1.995028 ms |
| 20 | 通过 / 通过 | 2.006056 ms |

相同计算与 DDR 参数：500 MHz、51.2 GB/s 峰值带宽、90% 调度效率，包含当前 DDR 延迟/抖动模型；SR 拓扑随 MEM 分组数派生变化。容量降低 16.7%，本例总时延增加约 0.55%。计算排程及内部停顿、动态权重等待、初始读入和输出/状态回读分别记录，iMEM DMA 延迟仍未建模。

本轮修复：

- 将匹配到的完整 attention 接入普通 planar QKV、保留原 BF16 系数及 bias/RoPE 乘积转换边界、Flash tile core、O projection。
- 独立 residual 的 Elementwise 接入公共向量 lowering。
- Flash Q/K/V 的专用 token/head 布局不再因同为 planar 就错误复用普通生产者布局；分段 Q/投影读的真实 ICU 队列纳入冲突检查。
- FFN hidden 是镜像存储，不能把两个半球容量相加。按真实容量将 8960 列分为 4096、4096、768，复用已有分块 FFN lowering，不再回退 distributed16。

结果固定在 `results/mem_parameterization/mem24/qwen25_planar_prefill` 和 `mem20/qwen25_planar_prefill`，包含实际 runtime pipeline、实际 ICU program、数值与工具链哈希。详见 [v73 整层验收及复现命令](../results/mem_parameterization/qwen25_planar_acceptance/README.md)。统一入口示例：

```powershell
python tools/run_mem_configuration_tests.py --slices 20 --toolchain results/mem_parameterization/toolchain_mem20_v73 --target-config results/mem_parameterization/generated_config/ftlpu-lpu32-mem20.json --case Q25-P-PLANAR
```

旧 StableHLO `Q25-P` 入口尚未切换，因此前面的 v63 编译矩阵保持原始归属，不将新入口结果倒填为旧入口通过。24-slice v72 数值通过但 FFN 使用旧 distributed16 的版本已单独归档为诊断，不计入本次普通 planar 验收。当前最低覆盖全部四模型既定测试范围的配置仍是每半球 28 slices。

## v75：Qwen3.5 官方 full-attention 完整单层在 24 / 20 slices 通过

新增统一入口 `Q35-F-PLANAR`，使用官方 Qwen3.5-0.8B 第 3 层（从 0 计数）权重，seq32、W8A16。输入 [32,1024] 为官方 embedding 的 token 0–31 向量；不是完整模型前 3 层的执行结果。包含 QK norm、64/256 维部分 RoPE、GQA、sigmoid 输出 gate、O projection、两次 RMSNorm、FFN 和 residual，输出 hidden [32,1024]、新 K/V 各 [32,2,256]，初始 KV 为空。

普通 planar 图全部由 C++ 分配、分页和排程，真实 raw-macro CModel 执行，host_operations=0；没有 distributed16 中间缓存，也未改变硬件或精度策略。固定每个输出 NRMSE ≤ 0.05、cosine ≥ 0.999，均通过：

| slices/半球 | hidden NRMSE / cosine | K NRMSE | V NRMSE | 含初始读入、等待、结果回读的总时延 |
|---:|---|---:|---:|---:|
| 24 | 0.00886874 / 0.99996418 | 0.00439788 | 0.00360821 | 0.932176 ms |
| 20 | 0.00886874 / 0.99996418 | 0.00439788 | 0.00360821 | 0.881496 ms |

两档三份输出逐 bit 相同。500 MHz、51.2 GB/s 峰值 DDR、90% 调度效率，包含配置中的延迟/抖动。20-slice 本例计算排程更长，但动态权重等待更短；不能把容量下降直接解释为性能提升。逐项周期分解、官方权重来源/哈希、编译和运行工具链哈希见 [v75 验收记录](../results/mem_parameterization/qwen35_planar_acceptance/README.md)。两档 runtime CSV 均通过实际 Pipeline Viewer 解析器检查，包含 40 类资源；实际 ICU program 含初始化和 iMEM 重装段。iMEM DMA 延迟仍未建模。

v74 实际数值失败定位到公共地址视图误用：Flash context 虽然也是两个 byte planes，但 head/半球归属不同于普通镜像 planar 矩阵。v75 禁止这种不合法的仿射地址复用，让既有 densePhysical 搬运处理正确归属；失败证据保留在各档 `qwen35_planar_full_attention_v74_diagnostic`。另外，attention 图匹配后的操作按原 SSA 顺序克隆，QK norm 按 head 复用公共 lowering，D256 复用现有 Flash tile 排程。

10 项 C++ 回归通过；v75 编译出的 Qwen2.5 两档程序及全部 133 份输入与 v73 数值验收版本逐字节相同，未重复其数值执行。新入口不覆盖旧 `Q35-F` 的历史失败，亦不代表 Qwen3.5 linear 或整模型已在 20 slices 通过。

```powershell
python tools/run_mem_configuration_tests.py --slices 20 --toolchain results/mem_parameterization/toolchain_mem20_v75 --target-config results/mem_parameterization/generated_config/ftlpu-lpu32-mem20.json --case Q35-F-PLANAR
```

## v78：20-slice Qwen3.5 linear 官方完整单层通过

使用官方 Qwen3.5-0.8B layer0、seq32、W8A16，输入 [32,1024]，初始 recurrent/Conv state 为零。完整 linear decoder 包含 FFN、两次 RMSNorm 和 residual。输出 hidden [32,1024]、FP32 recurrent state [2048,128]、BF16 Conv state [4,6144] 全部通过原阈值 NRMSE ≤ 0.03、cosine ≥ 0.999：

| 输出 | NRMSE | cosine |
|---|---:|---:|
| hidden | 0.00847104 | 0.99996628 |
| recurrent state | 0.00713651 | 0.99998776 |
| Conv state | 0.00373527 | 0.99999723 |

三份结果与已验收的 24-slice v58 输出逐 bit 相同。真实 raw-macro CModel 执行，host_operations=0，完整 schedule 不含 distributed16。500 MHz、51.2 GB/s 峰值 DDR（90% 调度效率，含配置延迟/抖动），总计 2,245,054 cycles，即 **4.490108 ms**：初始读入 19,190、计算排程及内部停顿 2,085,921、动态权重等待 79,116、输出/状态回读 60,827 cycles。旧 24-slice 为 4.377610 ms，但编译器版本不同，不作为仅改变容量的严格性能对照。iMEM DMA 延迟仍未建模。

根因是生命周期过度保守：最终 16 个 head 的状态恰好需要 8192 行，而内部 KS 虽已结束且没有图外消费者，仍占据前 4 行。图规划器现将该 KS 标为 contraction 阶段结束即失效；原生 emitter 已保证该阶段排空后才进入 rank-one update，允许后者复用其字节。可观察的 KS、scaled state、correction 仍保持原保护，ICU 队列及实际周期检查不变。最终状态在两半球 slice4–7、bank0、row0–8191，逻辑 1 MiB、镜像物理占用 2 MiB。

同时修复跨投影页 Conv 回退时沿用 slice32/33 的临时输入问题；加入自动权重页容量不足时的有界 lowering 重试。**本次数值通过使用默认 4096-row 页，未触发缩页**；另一个显式 2048-row 配置仅编译通过，尚未做其数值验收。

10 项 C++ 回归通过；保留原矩阵及全部中间结果的 ScaledMatvec 局部数值通过，其 KS 未被提前释放。Qwen2.5 和 Qwen3.5 full-attention 的 24/20 程序与全部输入仍与已验收版本逐字节一致，没有重复那些整层的数值执行。

固定结果目录 `mem20/qwen35_linear` 已更新，含实际 pipeline 与 ICU program（初始化及重装段）。失败的 v77 输出保护检查记录保存在 `mem20/qwen35_linear_v77_diagnostic`。详见 [v78 完整数值及复现记录](../results/mem_parameterization/qwen35_linear20_acceptance/README.md)。

```powershell
python tools/run_mem_configuration_tests.py --slices 20 --toolchain results/mem_parameterization/toolchain_mem20_v78 --target-config results/mem_parameterization/generated_config/ftlpu-lpu32-mem20.json --case Q35-L
```

## v80：GLM-4-9B 官方完整单层在 24 / 20 slices 通过

新增统一入口 `GLM-P-PLANAR`：官方 layer0、seq32、W8A16，初始 KV 为空。输入 [32,4096] 是官方 embedding token 0–31 的向量，输出 hidden [32,4096]、新增 K/V 各 [32,256]。完整执行两次 RMSNorm、QKV/bias、64/128 维部分 RoPE、GQA attention、O projection、SwiGLU FFN 和 residual；不是完整模型或带历史 KV 的 decode。

公共 planar attention lowering 现在支持 bias 后做部分 RoPE：先将相加结果转 BF16，再旋转前缀，尾部保留已经加过 bias 的值。原全宽融合 bias/RoPE 的转换位置保持不变。复用公共 C++ 布局、分页和排程，没有新增 distributed16、host 计算或模型专用物理分配。

两档均通过既有 GLM 阈值：hidden relative L2 < 0.05，新增 K/V 各 < 0.03。三个输出逐 bit 一致：

| slices/半球 | hidden relative L2 / cosine | K relative L2 | V relative L2 | 本次执行时延 |
|---:|---|---:|---:|---:|
| 24 | 0.00905508 / 0.99995900 | 0.00087121 | 0.00178621 | 7.759198 ms |
| 20 | 0.00905508 / 0.99995900 | 0.00087121 | 0.00178621 | 7.804458 ms |

500 MHz、51.2 GB/s 峰值 DDR、90% 调度效率，含配置中的延迟/抖动。真实 raw-macro CModel 执行，host_operations=0；221 epochs、220 次权重页预取、203,948,032 bytes。时间包含初始数据读入、动态权重等待、运行中指令重装及最终 hidden/KV 回读；首次 direct 指令下载的 DMA 时间仍未计入。

v79 首次执行在加载阶段发现 MXM Compute 图像约 66.2K slots，超过 65,536-slot iMEM。v80 构建并复用仓库已有的 MEM/MXM 分段重装机制，在编译器声明的排空边界将其分为两个合法图像。每档实际发生一次重装：24-slice 203,810 cycles，20-slice 203,727 cycles，已纳入上述时间；未扩大 iMEM、MEM 容量或端口。失败记录保存在各档 `glm_planar_prefill_v79_diagnostic`。

10 项 C++ 回归通过；两档重装局部测试的 32 个 FP32 累加器值和扣除重装后的 243 次 FU 发射逐值/逐周期一致。测试夹具中的 slice20–27、50/51 硬编码已参数化。Qwen2.5 和 Qwen3.5 full-attention 两档编译程序及全部输入仍与原验收版本逐字节相同，未在本轮新 runtime 上重复其整层数值执行。

固定结果目录为 `mem24/glm_planar_prefill`、`mem20/glm_planar_prefill`。两份实际 runtime CSV 均通过 Pipeline Viewer 解析器，包含 42 类资源；重装区间与导出的实际链接程序分段及统计一致。详见 [v80 数值、时延分解、流水及指令](../results/mem_parameterization/glm_planar_acceptance/README.md) 和 [四模型当前范围汇总](../results/mem_parameterization/four_models_24_20/README.md)。

```powershell
python tools/run_mem_configuration_tests.py --slices 20 --toolchain results/mem_parameterization/toolchain_mem20_v80 --target-config results/mem_parameterization/generated_config/ftlpu-lpu32-mem20.json --case GLM-P-PLANAR
```

## 剩余阻塞

- **Qwen2.5 / Qwen3.5 旧入口**：Qwen2.5 seq32 与 Qwen3.5 full-attention 的新逻辑 Kernel 入口均已在 24/20 通过。旧 Qwen2.5 StableHLO 和旧 `Q35-F` 入口仍需统一接入普通 planar 图，旧 Query IW 工作集限制不再阻塞新的 `Q35-F-PLANAR` 入口。
- **24-slice Qwen2.5 decode**：RoPE product 布局仍不能合法保留。
- **GLM 旧整层入口**：旧 RoPE product 区间结束行为 8448，超过 8192。新 `GLM-P-PLANAR` 完整单层已在 24/20 通过；旧入口仍需统一接入，历史失败不倒填为通过。
- **更低 slice 的 Qwen3.5**：24/20 的 linear 和 full-attention 均已有官方完整单层数值证据；20-slice linear 的旧状态分配阻塞已由 v78 解决。16-slice 的完整层尚未验收，非零初始状态和 decode 也不在本轮通过范围。
- **16-slice DeepSeek SWA**：完整连接图的 8192-row Q/context 工作集无法同时放置；独立小 core 能运行不等于包含上游 projection、norm、RoPE 及诊断输出的连接图能运行。
- **16-slice mHC**：保留的 expanded/residual 分支与 FP32 临时结果发生容量/队列压力。
- **12-slice**：当前 RMSNorm 要四个合法激活 slice pairs，Flash 完整工作集也无法分配；这是当前 lowering 策略限制。

进一步降低完整测试范围，需要优先改完整 attention 的数据流及向量中间值的存储生命周期，再考虑阶段化复用权重页或显式 DDR spill/reload。不能删掉冲突检查来降低表面 slice 数。

## 复现

在软件仓库根目录运行（测试会更新固定结果目录）：

```powershell
python tools/run_mem_configuration_tests.py --slices 16 --toolchain results/mem_parameterization/toolchain_mem16_v53 --target-config results/mem_parameterization/generated_config/ftlpu-lpu32-mem16.json --case DS-NORM
python tools/run_mem_configuration_tests.py --slices 20 --toolchain results/mem_parameterization/toolchain_mem20_v53 --target-config results/mem_parameterization/generated_config/ftlpu-lpu32-mem20.json --case DS-SWA
python tools/run_mem_configuration_tests.py --slices 16 --toolchain results/mem_parameterization/toolchain_mem16_v53 --target-config results/mem_parameterization/generated_config/ftlpu-lpu32-mem16.json --case GLM-FLASH --projection-fixture results/mem_parameterization/mem24/glm_prefill/projections/fixture.npz --allow-cross-target-fixture
python tools/run_mem_configuration_tests.py --slices 24 --toolchain results/mem_parameterization/toolchain_mem24_v58 --target-config results/mem_parameterization/generated_config/ftlpu-lpu32-mem24.json --case Q35-L
python compiler/tests/scaled_matvec_streaming_test.py --build-dir results/mem_parameterization/toolchain_mem24_v58 --target-config results/mem_parameterization/generated_config/ftlpu-lpu32-mem24.json --output-dir results/mem_parameterization/mem24/scaled_matvec_fp32_h1_k128_v128 --heads 1 --key-dim 128 --value-dim 128 --with-readout --retain-input --full-fp32-ingress
```

各目录包含运行回执、数值结果、实际 runtime pipeline 和实际执行的 ICU program（含初始化及重装段）。GLM core 的 resident 计算和诊断回读分开执行并验证计算排程一致；其独立诊断时间不并入计算加速结论。iMEM DMA 延迟仍未建模。
