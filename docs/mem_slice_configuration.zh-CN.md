# MEM slice 参数化与验收

> 2026-11-18：三模型七档 prefill/decode 验收 **84/84 通过**，范围为每半球
> 20/24/28/32/36/40/44 slices，不包含 Qwen2.5。每档 6 项 prefill、6 项 decode，
> 均完成最终 v93 编译器验证和匹配物理 CModel 的数值验收；没有放宽硬件或数值阈值。
> 下文旧版结果仅为历史记录。最新实际回执、数值及运行产物汇总见
> [七档验收表](../results/mem_parameterization/three_model_20_44/acceptance.md)。

本轮 Qwen3.5 覆盖官方 layer0 linear 和 layer3 full-attention 完整 decoder 层；
GLM4 覆盖官方 layer0 完整 decoder 层。DeepSeek 覆盖官方 mHC、attention
input/Norm/QKV，以及连接的 QKV/Norm/RoPE/SWA 子图，尚不包括完整 MoE decoder。
Prefill 为 seq32；状态型 decode 从**同一物理配置实际 prefill 输出**读取非零
recurrent/Conv 或 KV 历史，再执行一个 token。除 hidden 外还检查更新后的状态、
新增 KV，以及应保持不变的历史 KV/Conv 部分。mHC 和输入归一化为无状态的单 token 测试。

新增单项入口为 `Q35-L-D`、`Q35-F-D`、`GLM-D`、`DS-MHC-D`、`DS-NORM-D`、
`DS-SWA-D`，例如：

```powershell
python tools/run_mem_configuration_tests.py --slices 20 --toolchain results/mem_parameterization/toolchain_mem20_v93 --target-config results/mem_parameterization/generated_config/ftlpu-lpu32-mem20.json --case Q35-L-D
python tools/collect_three_model_mem_acceptance.py
```

先完成相应配置的 prefill，再运行状态型 decode。固定输出位于
`results/mem_parameterization/mem<N>/`，数值 summary、实际 runtime pipeline 和
`runtime_icu_programs/index.csv` 均保留在对应测试目录。矩阵工具
`tools/run_three_model_mem_matrix.py` 支持按阶段、配置及用例筛选；`--resume`
只保留目标配置、可执行文件哈希及实际产物检查均通过的已完成格子。
并发阶段应使用不同的 `--report-dir`，禁止两个进程同时覆盖同一个测试目录。
单项入口对输出目录持有进程级文件锁；并发的相同调用等待后，只有目标配置、
可执行文件、程序、实际产物和历史状态均一致才复用刚完成的通过回执。
`--prefill-matrix` 会等待同配置 prefill 的通过回执；`collect_three_model_mem_acceptance.py --seal`
只允许在 84 项全部通过后生成最终产物哈希，未完成时会明确拒绝。
上游矩阵尚未创建对应配置或用例条目时继续等待，不将缺失条目误判为测试失败。

矩阵使用 `results/mem_parameterization/toolchain_mem<N>_<version>/` 保存独立工具链。
编译器构建在 `build-ftlpu-r-direct/compiler/`、各配置 runtime 构建在
`build-ftlpu-mem<N>/runtime/` 时，可用 `tools/freeze_mem_compiler_tools.py --version <version>`
冻结编译器和两仓库源码证据，再用 `tools/freeze_mem_runtime_tools.py --version <version> --slices <N>`
组合对应物理 runtime。工具拒绝覆盖哈希不同的同名冻结可执行文件；代码变化后使用新版本名。

统一最终版本的矩阵入口：

```powershell
python tools/finalize_three_model_mem_matrix.py --version v93 --jobs 3
python tools/collect_three_model_mem_acceptance.py --seal
```

它重新验证旧数值回执：目标配置与物理 runner 必须一致，新编译器产生的程序和
全部 packed inputs 必须逐字节相同，才能保留旧运行证据；不相同则重新数值执行。
等价编译在独立目录内进行，不覆盖原测试的布局与输入。
需要换版本时，在 `results/mem_parameterization/three_model_20_44/final/STOP`
创建文件，等待当前格子完成及调度器退出，再移除该文件并启动新版本。
不要通过强杀 Windows 调度父进程尝试保留其子进程：Job 清理可能同时终止数值测试。

本轮已修复 FFN Down 的短 token 尾块越界写：输出按实际 token 数分配，MEM
Write 必须只写有效行，不能无条件写满 32 行。旧版的 1-token 回归曾出现
`[0,1)` 分配对应 `[0,32)` 写入，并在 28 slices 覆盖仍存活的 K RoPE 输出。
修复版边界回归覆盖 1/32 tokens，且 28-slice 完整 full-attention decode 已通过
新增 KV 与历史 KV 检查；最终全部七档的 prefill/decode 也均已通过。
边界回归结果见 `tmp/mem_parameterization/ffn_bounds_v93/summary.json`，旧版
复现记录见 `tmp/mem_parameterization/ffn_bounds_v92.log`。

本轮最小已验证配置为每半球 20 slices（每组 4 slices）。这是上述 seq32、
past32/current1 和声明层/子图范围内的结论，不代表任意序列长度或完整 MoE 模型。
配套 CModel 至少需要 `36aacdc`（drained iMEM continuation reloads）；请同步更新
两个仓库。通用编译器沿用标准 LPU32 构建配置，各目标 CModel/runtime 则分别按
对应物理 MEM 配置构建，不能将编译器构建规格和每项测试的物理目标混为一谈。
七档配置仅改变 slice 数及其派生物理路由、C2C 端点位置，审计见
`results/mem_parameterization/three_model_20_44/configuration_audit.json`。

> 2026-11-16 最新小配置更新（v58）：24 slices/半球已通过官方 Qwen3.5-0.8B linear 完整单层 seq32 数值验收，三份输出与 28-slice 基线逐字节一致；总时延为 4.377610 ms，对比 28 slices 的 2.915288 ms。20/24/28 slices 分别为 4/10、6/10、10/10 编译通过，覆盖全部既定范围的最低配置仍为每半球 28 slices。见 [24 slices 及以下探测](mem_below24_exploration.zh-CN.md)。下文历史版本结论保留原验收范围。

**历史 v47 验收（2026-11-16）：24 slices 当时完成真实 CModel 的 5 个数值入口（GLM QKV、dense/Flash core，DeepSeek mHC、Norm、SWA）；完整 Qwen 层和 GLM 完整 decoder 当时仍受布局/状态容量限制。** 最低完整声明范围配置为每半球 28 slices。v47 与当轮实际执行的 8 个子图程序及 257 个输入绑定完全一致；28/32 各 10/10 编译回归通过。详见 [24-slice 进展与剩余问题](mem24_progress.zh-CN.md)。

**2026-11-16：资源分配主路径已统一到公共 C++ 分配器（v43）。** 28/32/48 各 10/10 编译通过；28/32 的 Qwen2.5 prefill 重新数值运行通过，其余入口通过程序、输入、target 和 runtime 精确等价复核保留原数值结论。范围与证据见 [统一 MEM 资源分配](unified_memory_resources.zh-CN.md)；最小已验证配置仍为每半球 28 slices。

MEM 数量是物理硬件参数。修改该参数后，必须重新生成匹配的 CModel/runtime，并由 C++ 编译器重新选择物理布局、分页和调度。不能只截短 slice 数组，也不能把旧程序搬到新配置上运行。

**2026-11-14 更新：当前声明范围的最小已验证配置为每半球 28 slices（全芯片 56 slices / 28 MiB）。28/32 均完成 10/10 编译和 9/9 物理 CModel 数值入口；24 为 5/10 编译通过。** 两种 Qwen 是上述完整单层范围，GLM/DeepSeek 是声明子图；这不是四个整模型部署结论，也不是硬件理论下限。

## 配置与构建

以下命令从 `FTLPU-SOFTWARE` 根目录运行。`--slices-per-hemisphere` 表示**每个半球**的 slice 数；两个半球合计为其两倍，每 slice 的 bank 数、容量及端口保持原配置。

```powershell
python ../FTLPU-CMODEL/tools/configure_mem_slices.py --base ../FTLPU-CMODEL/config/ftlpu-lpu32.json --slices-per-hemisphere 48 --output ../FTLPU-CMODEL/config/ftlpu-lpu32-mem48.json
cmake -S . -B build-mem48 -DFTLPU_HARDWARE_CONFIG=E:/timesintelli/workspace2/FTLPU-CMODEL/config/ftlpu-lpu32-mem48.json
cmake --build build-mem48 --config Release
python tools/run_model_tests.py doctor --model qwen2_5_1_5b --suite prefill --build-dir build-mem48 --target-config ../FTLPU-CMODEL/config/ftlpu-lpu32-mem48.json
python tools/run_model_tests.py run --model qwen2_5_1_5b --suite prefill --build-dir build-mem48 --target-config ../FTLPU-CMODEL/config/ftlpu-lpu32-mem48.json --sxm-architecture wide --output-root results/mem_parameterization/unified
```

工具只调整标准线性 MEM/SR 拓扑及 C2C 末端绑定，不分配模型张量。它保留基线文件，并拒绝无法自动推导的自定义路由。当前每组 4 slices，数量必须为 4 的正整数倍。修改 slice 数会改变真实路由跳数；编译器与 CModel 都应从同一拓扑计算延迟。

`doctor` 会用官方生成器把请求配置展开为物理硬件头，与所选 runtime 构建目录中的生成头比较；不会只比较可能已被原地修改的 JSON。52-slice runtime 配上 48-slice target 会在模型编译前明确拒绝。冻结工具链还需通过 manifest 校验可执行文件 SHA 并追溯原始构建；缺少构建证据或硬件契约文件比 runtime 更新时也会拒绝。纯软件布局或动态 DDR 参数变化不因整份 JSON 不同而误拒。`doctor` 成功只表示环境配对通过，不代表模型数值通过；运行时仍保留原有严格 ABI 和物理冲突检查。

`memory.automatic_layout=true` 允许 C++ 把旧配置中的软件布局字段当作偏好重新规划。物理容量、bank/端口、ICU 队列和 iMEM 深度仍然是硬约束。

## 编译器的资源处理

1. 按真实 slice 数保留完整的权重页组，尾部不完整组可供普通 scratch 使用，不能虚构为完整权重页。
2. 依据实际 SSA 生命周期分配输入、结果、持久状态和暂存区，包括 row 范围、bank、半球、C2C 页及同 MEM ICU 的完整指令占用期。不能把 ICU 指令之间的空闲拍当作可以插入另一条 ICU 指令的空隙。
3. 将资源计划传入 Tensor → Stream → Schedule；下游 emitter 使用已选 slice/bank/base row，不重新根据默认编号分配。改造路径使用普通 planar 中间格式。
4. 同时考虑 SR 路径上的输入、权重、结果和被动跨半球转发。不同方向的 stream 编号相同，并不意味着在整个路由中永远互不冲突。
5. 对 iMEM 不足使用可证明合法的策略重新 lowering：例如缩小并行输出组、串行复用已有权重 buffer，并重新计算资源及周期。只有已经排空的硬件边界可供现有分段机制使用。不能先生成非法交错指令再切碎绕过检查。
6. 外存完成由运行时 `WRITE_SYNC`/公共同步决定；固定调度只描述 FU 依赖和真实传输延迟，不预测 DDR 完成时间。
7. 如果整图仍无法容纳独立 head 的 FP32 state，回到原始 SSA 图缩小 ScaledMatvec 的 head 分组，重新进行 Tensor 布局与排程。36-slice 测试使用每组 8 heads；不转换为 BF16，不从已发出的 FU 指令反向切分。复用旧 state 地址时，需要检查**更新后 state 的完整存活期**，包括之后的 FFN 权重页、私有工作区及独占读队列。
8. MEM 数量还会改变跨半球 SR 返回时间。O projection 按实际路由比较返回结果与激活读出的时间窗口；有重叠时为结果选择独立 stream pair，避免短拓扑下被动转发与 MEM read 冲突，不以固定等待周期修补。

Qwen3.5 的 native chunk GDN 有自己的片上工作区要求。如果当前配置不能容纳该实现，默认选择现有 tokenwise FP32 递推策略，并保持 FP32 持久状态；显式要求 chunkwise 时使用对应 chunkwise 路径。不同关联次序的数值差异必须按原阈值验收，不能仅凭数学等价宣称通过。

## 验收范围与证据

所有本轮证据位于 `results/mem_parameterization/`，每项应记录 target、compiler/runtime SHA、原始命令、编译状态、数值状态及实际运行产物。

- `configuration_matrix/summary.json`：36/40/44/48/52/64 slices × FFN batch 1/32/64 的编译及物理 iMEM 检查。它不代表这些配置上的完整四模型数值验收。
- `compile_regressions/boundaries_v28.json`：各模型现有测试范围的小容量编译边界；数量均按每半球计，不能把编译成功写成 CModel 数值通过。
- `mem48/`：物理 48-slice CModel 的数值测试，保存实际 runtime pipeline、执行程序及局部数值检查。
- `configuration_acceptance.json`：新增配置的逐项执行状态、实际工具链、数值证据、runtime pipeline、实际 ICU 导出和分阶段时延；`mem36/` 与 `mem40/` 分别使用物理 36/40-slice CModel。
- `program_equivalence_v*.json`、`glm_program_equivalence_v*.json`：最新编译产物与既有实际运行通过程序的逐字节对照。仅字节一致时可复用该程序的数值证据。
- Qwen2.5 prefill 和 decode 当前 fixture 均为完整尺寸、非零 Q/K 的合成 W8 权重，不是官方 checkpoint；检查 decoder 层 hidden 与 K/V。其他官方权重测试以各项报告的来源为准。
- DeepSeek MHC、输入归一化、SWA core 和 GLM attention core 是明确的子图范围，不代表完整 decoder 或整模型生成已经验收。
- Qwen3.5 full-attention 的本轮完整层测试检查 prefill hidden 输出，不覆盖其 decode 与 KV cache 持久化；linear-attention 则同时检查 hidden、recurrent state 和 Conv state。

截至本次验收，48 slices 指每个半球 48 个、全芯片 96 个；其余参数沿用 LPU32。每 slice 两个 bank，每 bank 8192 行，每行 32 字节，因此总 MEM 为 48 MiB，原 52-slice 配置为 52 MiB。没有增加端口、ICU 并发能力、iMEM 深度或 FU 能力。

| 模型 / 测试范围 | 物理 48-slice CModel 数值状态 | 证据位置（相对 `results/mem_parameterization/`） |
| --- | --- | --- |
| Qwen2.5-1.5B 完整 decoder prefill，seq32，合成完整尺寸 W8/BF16 | 通过；K/V 逐位一致，hidden 最大误差 0.00390625 | `mem48/qwen25_prefill/result.json` |
| Qwen2.5-1.5B 完整 decoder decode，past32 + current1，KV capacity256，合成完整尺寸 W8/BF16 | 通过；历史 K/V 不变，新增 K/V 逐位一致，hidden 最大误差 0.00195312 | `mem48/qwen25_decode/result.json` |
| Qwen3.5-0.8B 官方 full-attention decoder layer3，seq32，W8/BF16 | 通过；相对同量化参考 NRMSE 0.008667、cosine 0.999966 | `mem48/qwen35_full_attention/summary.json` |
| Qwen3.5-0.8B 官方 linear-attention decoder layer0，seq32，FP32 recurrent state | 通过；hidden NRMSE 0.008471、recurrent state 0.007137、Conv state 0.003735，均满足原 0.03 / 0.999 阈值 | `mem48/qwen35_linear/numerical_errors.json` |
| GLM-4-9B 官方 QKV 与 dense/flash attention core | 子图数值通过；完整 decoder 的 48/52-slice 编译也通过，尚未做完整层数值验收 | `mem48/subtask_validation_summary.json` |
| DeepSeek-V4.1-Flash-1017 官方 mHC、attention 输入与 causal SWA core | 上述子图数值通过；不包含完整 MoE decoder | `mem48/subtask_validation_summary.json` |

Qwen3.5 full-attention 测试单独记录硬件数值误差与 W8 量化误差；linear-attention 本轮检查同量化权重参考。通过这些检查不等于与原 BF16 checkpoint 逐位一致。Qwen2.5 的 decode 验收分别检查历史 KV 和新增 token，不能把大量历史数据纳入均值而掩盖当前 token 的错误。

linear-attention 层的权重来源是 checkpoint 的 `model.language_model.layers.0`；full-attention 层是 `layers.3`。前者在自动布局时还修正了两个真实存活期问题：Z projection 的结果必须保留到输出门控，最初输入 X 必须保留到 residual add。首轮外存输入绑定固定到这个完整存活期内的实际地址，不能被后续局部搬运重新绑定。Conv 激活和系数的并发读取也作为队列约束参与分配。

`toolchain_mem48_v28/` 固定了本轮最终工具及 SHA，`toolchain_v28/source_manifest.json` 保存源码基线、补丁和文件哈希。各项实际执行仍保留当时使用的工具版本；最新编译器只有生成完全相同的程序和输入时，才沿用既有数值结果，相关对照记录独立保存。可先检查配置与工具是否匹配：

```powershell
python tools/run_model_tests.py doctor --model qwen2_5_1_5b --suite prefill --build-dir results/mem_parameterization/toolchain_mem48_v28 --target-config ../FTLPU-CMODEL/config/ftlpu-lpu32-mem48.json --sxm-architecture wide
```

各测试目录中的命令记录可复现对应范围。统一入口当前列出的 Qwen3.5 项是 linear-attention 层；full-attention 和 DeepSeek 子图应使用各自正式测试脚本，不能把统一入口的模型名称当成全部架构的覆盖证明。

实际 ICU 导出应同时提供保存的 pre-execution images，并使用 `--compute-imem-segments`。`compute_imem_segments.csv` 和队列 CSV 的 `phase/load_id` 会标出计算 ICU 的重装段及局部 PC；没有重装时索引只有表头。它根据实际 linked runtime program 复现运行时加载方式，不重新编译或重新安排计算。

例如 Qwen3.5 linear 本次实际执行有 315 个 compute iMEM 分段，全部通过原容量检查。静态执行为 1,233,269 cycles，动态权重等待为 73,270 cycles；这两项不能替代包含初始数据读入和诊断回读的完整时延，应以实际 pipeline 和各测试的分阶段记录为准。本轮目标是容量适配及数值正确性，没有据此宣称相对 52-slice 配置的性能提升。

v32 时的自动 dense 布局策略需要 20 个激活/临时 slice 和至少两组完整权重页，因此当时的策略下限为 36。**这不是硬件物理下限。** 下述 36/40/48 数值是该轮历史结果；更小容量的最新探索见本文末尾。

上一轮只完成了 40 slices 的编译验证。本轮继续使用物理 36/40-slice CModel 验收；最新状态以 `configuration_acceptance.json` 为准，48-slice 历史验收保存在 `acceptance_mem48_v28.json`。

| 每半球 slices | 全芯片 slices / MEM | 声明编译范围 | 对应物理 CModel 数值范围 |
| --- | --- | --- | --- |
| 36 | 72 / 36 MiB | 10/10 通过 | 9/9 测试入口通过；GLM core 入口分别执行 dense 与 Flash |
| 40 | 80 / 40 MiB | 10/10 通过 | 9/9 测试入口通过；GLM core 入口分别执行 dense 与 Flash |
| 44 | 88 / 44 MiB | 10/10 通过 | 本轮未执行 |
| 48 | 96 / 48 MiB | 已通过 | 既有声明范围已通过，当前编译器产物逐字节一致 |
| 64 | 128 / 64 MiB | 10/10 通过 | 本轮未执行 |

编译范围含 GLM 完整 decoder；数值范围只含 GLM QKV/core，二者的“10 项/9 个入口”不是相同集合。每个数值入口记录在固定配置目录中，不能用完整层编译结果替代完整层数值测试。

36 slices 之前无法分配初始 FP32 state（4 planes × 8192 rows），现已通过容量驱动的 head 分组生成两组 4096-row state，并补齐最终 state 对后续 FFN 的存活期保护。完整 linear decoder 的 hidden/recurrent/Conv state 已按原阈值通过。40 slices 中还修复了 O projection 的实际 SR 冲突。两项问题都在编译器中处理，没有修改 CModel 来容忍非法执行。

同条件的 Qwen3.5 linear 比较：36/40/48 slices 的三份输出逐字节一致。500 MHz、51.2 GB/s（效率及 DDR 延迟参数相同）时，包含初始读入、等待和输出回读的完整时延分别为 2.895306 / 2.799642 / 2.787592 ms。36 相比 40 的该项时延增加约 3.4%；MEM 相比原 52-slice 配置减少约 30.8%。这不是整模型 TTFT，也未计入未建模的 iMEM DMA 延迟。详细分阶段比较见 `qwen35_linear_memory_comparison.json`。

Conv 曾使用固定 42/43 的私有 scratch，现已在越界时交由物理分配器选择合法位置。36 是 v32 当轮验收的最小配置，不是不可继续降低的硬件要求。

### 固定配置数值入口

`tools/run_mem_configuration_tests.py` 统一调用已有正式编译器、CModel 和数值参考脚本。它只负责测试编排，不做布局或排程。`--toolchain` 可指定包含 `compiler/`、`runtime/` 及硬件生成头的匹配构建，或冻结工具链。调用前先执行 `doctor`；不匹配的物理配置会被拒绝。

```powershell
python tools/run_mem_configuration_tests.py --slices 36 --toolchain results/mem_parameterization/toolchain_mem36_v32 --case Q35-L
python tools/run_mem_configuration_tests.py --slices 40 --toolchain results/mem_parameterization/toolchain_mem40_v32 --case Q25-P
```

可选项为 `Q25-P`、`Q25-D`、`Q35-L`、`Q35-F`、`DS-MHC`、`DS-NORM`、`DS-SWA`、`GLM-QKV`、`GLM-CORE`。GLM 必须先运行同配置的 `GLM-QKV`，再运行 `GLM-CORE`。默认更新 `results/mem_parameterization/memN/`，每项的 `*.run.json` 保存完整命令、可执行文件 SHA、target SHA、环境和各阶段退出码。官方测试依赖现有本地 checkpoint/package，路径可在入口中查看；它不自动下载权重。

数值通过的范围仍按上表解释：两种 Qwen 是完整单层，GLM/DeepSeek 是声明的子图。统一入口列出的模型名不代表完整模型或多层生成通过。

本轮覆盖正式模型 Graph 路径及列出的公共算子回归，未覆盖所有历史独立 Kernel 入口。例如旧 standalone Conv 的 public 默认布局仍需另行迁移；不能把模型 Graph 中已修复的 Conv 私有 scratch 适配，解释为该独立入口已在全部配置验收。

以每个测试最新报告中的 `status`、`scope` 和工具哈希为准；失败的完整层不能用已通过的 FFN 或 attention core 结果替代。

### 32 slices 及以下探索（2026-11-14，v40）

本轮维持既有输入、模型范围、序列长度和精度：Qwen2.5 使用完整尺寸非零 Q/K 合成 W8 权重，验收 seq32 prefill 与 past32/current1/capacity256 decode 的 hidden 和 K/V；Qwen3.5 使用官方 layer0 linear（含 FP32 recurrent state 和 Conv state）及 layer3 full-attention（hidden）；GLM/DeepSeek 仍为上文声明子图，另保留 GLM 完整 decoder 编译测试。没有增加 MEM 深度、端口、ICU context、iMEM 或 FU 能力。

32/28 的编译策略保留 20 个激活 slices，只保留一组 8-slice 权重区。Gate、Up 分别使用该组同一 bank 的下半和上半 rows，下一联合页使用另一 bank；Down 使用完整 bank 分页。各页的真实 row extent、bank 生命周期及 MEM ICU 队列参与原有检查。32 剩余的 4 slices 可作为普通 scratch，不能被当作另一完整权重组。

同时补齐以下参数化约束：

- VXM 局部规划可使用没有真实输入占用的前 16 slices/bank；FP32 中间值仍使用四个 byte planes。
- ScaledMatvec 的图角色地址是整图分配前的偏好。私有工作区放不下时，允许重新分配这些角色；最终分配必须避开私有工作区和动态权重队列。
- 生产者的地址选择需考虑后续 consumer 的并发权重读取和 Conv 私有缓冲。即使 SRAM rows 不重叠，同一 slice/bank 的两个 ICU 域也不能交错。
- Flash attention 的 FP32 sink 不再固定使用 slice24–27；当该组不存在时，在当前 tile 的空闲队列中选址。

逐配置状态见 `results/mem_parameterization/slice_search.json`。该文件区分编译、实际物理 CModel 数值验证及未完成项；编译超时不算硬件容量不足，也不算通过。完整执行证据更新到 `mem28/`、`mem32/`，保留实际 runtime pipeline、linked ICU program 和 pre-execution / compute iMEM 分段。

最终版本复现命令（在 SOFTWARE 根目录）：

```powershell
python tools/run_mem_configuration_tests.py --slices 28 --toolchain results/mem_parameterization/toolchain_mem28_v40 --case Q35-L
python tools/run_mem_configuration_tests.py --slices 32 --toolchain results/mem_parameterization/toolchain_mem32_v40 --case Q25-P
```

24 的 16-slice 激活分区仍暴露 attention/KV 与常驻参数、概率对角化工作区的冲突，以及 GLM 大头数 RoPE 暂存容量问题。20/16 被当前 dense 自动分区策略拒绝，因为它保留 16 个激活 slices 和一组 8-slice 权重页。这些都只是当前软件策略的边界；进一步下降需要阶段化共享权重/激活区或更小工作集的 attention lowering，不能把这些失败解释为物理不可能。

最终状态：

| 每半球 slices | 全芯片 slices / MEM | 编译范围 | 实际数值验收 |
| --- | --- | --- | --- |
| 32 | 64 / 32 MiB | 10/10 通过 | 9/9 入口通过 |
| 28 | 56 / 28 MiB | 10/10 通过 | 9/9 入口通过 |
| 24 | 48 / 24 MiB | 5/10：GLM dense/Flash core、DS mHC/norm/SWA 通过 | 未作为完整验收配置运行 |
| 20、16 | 40 / 20 MiB；32 / 16 MiB | 当前自动 dense 分区策略拒绝 | 未运行 |

24 的 linear 层在延长编译时限后明确失败，而非超时：从每组 16 heads 逐步重试到 1 head，最后一个 token 的更新状态仍无法在未来 FFN 工作区之外保留四个 FP32 planes × 512 rows（`graph SRAM allocation failed for 613:3 rows=512`）。这反映当前生命周期/独占队列策略的限制，不证明总 SRAM 字节不足。

28/32 的 Qwen2.5 prefill hidden 最大误差均为 0.00390625、decode 为 0.00195312，新增 K/V 逐位一致，decode 历史 K/V 不变。Qwen3.5 linear 的 hidden / recurrent state / Conv state 与 36/40/48 的三份输出均逐字节一致；相对同量化参考的 NRMSE 分别为 0.008471 / 0.007137 / 0.003735，保持原 0.03 / cosine 0.999 阈值。

500 MHz、51.2 GB/s，包含初始读入、分页等待和输出回读时，28/32 的 Qwen2.5 prefill 分别为 1.766422 / 1.770694 ms，Qwen3.5 full-attention 为 0.834730 / 0.837184 ms。28/32 的 linear 分别为 2.975136 / 2.862888 ms；28 较历史 36 的 2.895306 ms 增加约 2.8%，MEM 减少 22.2%；相对原 52-slice 配置，28 的 MEM 减少 46.2%。完整分阶段数据见 `small_slice_performance_comparison.json` 和 `qwen35_linear_memory_comparison.json`。静态执行时间含流水空泡，输出及状态诊断回读合计单列；iMEM DMA 延迟仍未建模。

`acceptance.json` / `configuration_acceptance.json` 已更新为本轮 28/32 验收；上一轮 36/40 记录保存在 `acceptance_mem36_mem40_v32.json`。旧版本执行证据只有与 v40 程序逐字节一致时才复用；32 的 linear 地址改变后已在 v40 重新执行。编译器相关 10 项单测通过，实际 runtime ICU 导出包含初始化程序和计算 iMEM 重装段。
