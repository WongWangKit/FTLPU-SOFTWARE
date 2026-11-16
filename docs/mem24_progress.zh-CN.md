# 24-slice 配置进展（2026-11-16，v47）

本轮将每半球 MEM 从 28 降到 24，其余物理规格不变，构建了真正的 24-slice CModel。全芯片为 48 slices、24 MiB MEM。使用原有 seq32 官方权重子图、数值阈值及 raw-macro 执行路径。

**24 slices 已完成 5 个数值入口的实际执行；完整声明范围的最低已验证配置仍是每半球 28 slices。** 此处的 5 个入口含 GLM dense/Flash 两种 core，不代表 5 个完整模型，也不代表完整 decoder 均可运行。

## 已完成的数值验收

| 数值入口 | 输入输出及范围 | 24-slice 结果 |
| --- | --- | --- |
| DS-MHC | 官方 DeepSeek-V4.1-Flash-1017 layer0 attention mHC，seq32，4 streams、hidden5120；BF16 输入/权重，FP32 归约；检查 projection、pre/post/comb、collapsed/expanded | 通过；expanded relative L2 0.0019313，cosine 0.99999815 |
| DS-NORM | 同模型 attention RMSNorm、Q_A/KV projection、Q_A/KV RMSNorm；BF16 数据与原 FP32 算术策略；检查 5 个中间输出 | 通过；Q_A/KV projection 的局部 BF16 结果逐位一致 |
| DS-SWA | 上述输入子图加 Q_B、Q/KV partial RoPE、带 sink 的 causal SWA；检查 9 个输出；不含 O projection、MoE 或完整 decoder | 通过；context relative L2 0.00368593，cosine 0.99999323 |
| GLM-QKV | 官方 GLM-4-9B layer0，seq32，W8/BF16；RMSNorm、Q/K/V projection、bias、partial RoPE | 通过；Q/K/V relative L2 分别为 0.0016984 / 0.0015008 / 0.0017862 |
| GLM-CORE | 使用上项实际 CModel 输出 Q/K/V；dense 与 Flash core，BF16 Q/K/V、score/P/context，FP32 算术；分别验证驻留输出与诊断程序 | 通过；端到端 context relative L2 为 0.0292964 / 0.0292671，原上限 0.03 未改 |

这些是 prefill 子图；本轮没有新增 KV cache decode 或 recurrent state 验收结论。

数值执行使用冻结的 `toolchain_mem24_v45`。撤回未通过的紧凑 attention 实验后，最终 `v47` 重新生成的 **8 个程序、257 个输入绑定**与实际已运行版本逐字节一致，target 和物理 runtime 可执行文件也一致，因此保留这些数值结论；没有把这次复核称为第二次数值运行。见 [执行等价证据](../results/mem_parameterization/mem24/execution_equivalence_v47.json)。

## 实际运行时间

同一配置：500 MHz、DDR 峰值 51.2 GB/s、效率 90%，保留配置中的读写延迟、抖动与队列深度。下表单位为 cycles；“静态执行”含硬件流水空泡，不是纯 FU 活跃周期。总时间含初始输入、动态权重等待和该程序的回读。iMEM 图像 DMA 时间尚未建模。

| 执行阶段 | 初始输入 | 静态执行 | 动态权重等待 | 输出/诊断回读 | 总时间 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| DS-MHC | 142724 | 183283 | 0 | 72108 | 0.796230 |
| DS-NORM | 36575 | 162682 | 20659 | 59327 | 0.558486 |
| DS-SWA | 37341 | 918638 | 25338 | 363415 | 2.689464 |
| GLM-QKV | 32255 | 340391 | 25078 | 39020 | 0.873488 |
| GLM dense core 驻留输出 | 16028 | 10726 | 0 | 0 | 0.053508 |
| GLM Flash core 驻留输出 | 14311 | 5964 | 0 | 0 | 0.040550 |

GLM core 不包含 projection 执行时间。独立诊断程序总时间分别为 dense 0.119718 ms、Flash 0.057016 ms，回读分别为 28713 / 8233 cycles；不能将驻留输出和诊断运行直接相加当作模型时延。DS 阶段有重叠算子范围，同样不能相加当作 decoder 时延。

## 保留的代码修改及回归

- Persistent Value cache 的高地址仅作为偏好；冲突时搜索合法地址，跨 bank 的预留原子提交，保留原生命周期约束。
- Probability diagonal 在既定 slice/bank 上搜索合法行地址，不改变数据语义和队列独占约束。
- Projection bias 的最低 activation slice 检查按实际使用的 16-slice 范围修正，去掉不必要的 20-slice 前提。
- 没有保留未通过验证的紧凑 RoPE/Query 布局试验，也没有新增 distributed16 布局。

[本轮增量补丁](../results/mem_parameterization/mem24/attention_allocation_v47.patch) 只展示相对本轮开始时的变化；完整工作区源码在冻结 manifest 中留档。10 项 C++ 单元检查全部通过。28/32 slices 各 10/10 编译通过，全部编译程序与 v43 对照一致；本轮没有重跑这两个配置的全部数值测试。见 [同条件编译回归](../results/mem_parameterization/unified_resource_planner/regression_v47.json)。

## 尚未解决的完整层

| 测试 | v47 在 24 slices 的直接失败点 |
| --- | --- |
| Qwen2.5 prefill | Query IW 与活跃存储重叠 |
| Qwen2.5 decode | RoPE product FIFO 无合法分配 |
| Qwen3.5 full-attention | Query IW 与活跃存储重叠 |
| Qwen3.5 linear-attention | head tile 从 16 重试到 1 后，FP32 state output 仍无法分配；最后失败项为 `613:3`、512 行 |
| GLM 完整 decoder | 输入、RoPE 和 scratch 的旧布局超过 8192 行/bank 的约束 |

此外，紧凑布局实验推进到 QK 后暴露了另一个结构性限制：当前 legacy Query IW 的两个半部各占一个 bank 上的完整 16 个 activation slices；Key 又需要同 bank 上独立的并发读取队列。24-slice 自动分区为 16 activation + 8 weight，找不到这种额外队列。**这说明当前布局/排程不适用，不是证明硬件必须至少有 28 slices。** 不应通过放开队列交错或随意借用正在预取的 weight bank 来规避。

后续方向是将完整 attention 接到公共 ordinary-planar core 路径，联合规划 Query/Key 队列与 KV 生命周期；linear attention 则需要通用的状态生命周期缩短或显式 C2C spill/reload，保持 FP32 精度和运算顺序。上述后续机制本轮尚未实现。20/16 slices 的上一轮探测仍被当前 16 activation + 8 weight 分区策略拒绝，本轮没有重新数值运行它们。

## 复现与产物

从 `FTLPU-SOFTWARE` 根目录运行，按顺序先生成 GLM QKV fixture，再验收 core：

```powershell
python tools/run_mem_configuration_tests.py --slices 24 --toolchain results/mem_parameterization/toolchain_mem24_v47 --case DS-MHC
python tools/run_mem_configuration_tests.py --slices 24 --toolchain results/mem_parameterization/toolchain_mem24_v47 --case DS-NORM
python tools/run_mem_configuration_tests.py --slices 24 --toolchain results/mem_parameterization/toolchain_mem24_v47 --case DS-SWA
python tools/run_mem_configuration_tests.py --slices 24 --toolchain results/mem_parameterization/toolchain_mem24_v47 --case GLM-QKV
python tools/run_mem_configuration_tests.py --slices 24 --toolchain results/mem_parameterization/toolchain_mem24_v47 --case GLM-CORE
```

配置为 `FTLPU-CMODEL/config/ftlpu-lpu32-mem24.json`，实际结果固定更新在 `results/mem_parameterization/mem24/`。[验收索引](../results/mem_parameterization/mem24/acceptance.json) 记录命令、配置、数值、分阶段时延、实际 linked runtime program 和 ICU 导出，不替换原有 28/32-slice 完整验收索引。

| 范围 | 实际 runtime pipeline | 实际 ICU program 索引 |
| --- | --- | --- |
| DS-MHC | [CSV](../results/mem_parameterization/mem24/deepseek_mhc/runtime.pipeline.csv) | [ICU](../results/mem_parameterization/mem24/deepseek_mhc/runtime_icu_programs/index.csv) |
| DS-NORM | [CSV](../results/mem_parameterization/mem24/deepseek_norm/runtime.pipeline.csv) | [ICU](../results/mem_parameterization/mem24/deepseek_norm/runtime_icu_programs/index.csv) |
| DS-SWA | [CSV](../results/mem_parameterization/mem24/deepseek_swa/runtime.pipeline.csv) | [ICU](../results/mem_parameterization/mem24/deepseek_swa/runtime_icu_programs/index.csv) |
| GLM-QKV | [CSV](../results/mem_parameterization/mem24/glm_prefill/projections/runtime.pipeline.csv) | [ICU](../results/mem_parameterization/mem24/glm_prefill/projections/icu_programs/index.csv) |
| GLM dense core | [CSV](../results/mem_parameterization/mem24/glm_prefill/dense/runtime.pipeline.csv) | [ICU](../results/mem_parameterization/mem24/glm_prefill/dense/icu_programs/index.csv) |
| GLM Flash core | [CSV](../results/mem_parameterization/mem24/glm_prefill/flash/runtime.pipeline.csv) | [ICU](../results/mem_parameterization/mem24/glm_prefill/flash/icu_programs/index.csv) |

ICU 产物含 pre-execution 初始化及实际 compute iMEM 分段；不是重新生成的静态编译 CSV。
