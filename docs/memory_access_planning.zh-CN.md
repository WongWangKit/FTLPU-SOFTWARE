# MEM 访问区间与有限重排

## 连接图的静态排程

连接图完成地址规划和原生算子 lowering 后，C++ 链接器根据实际的 ICU 指令域安排各段起始周期。输入就绪时间沿生产者和消费者传播，地址视图继承其输入的就绪时间。完整被动搬运可以独立移动。一段内的指令一起平移，保持 MEM 发射、SR 传播、FU 计算和写回的相对时间。

调度器记录每个 MEM bank 的 ICU、slice 端口、SR 字节流和计算单元的占用区间。静态可解析的 SRAM 访问按物理行范围检查读后写、写后读和写后写。输入输出已经落在 SRAM 的完整任务可以尝试插入已有空档。同一队列上已有 Macro 从首拍到末拍占用的全部时间都受到保护。动态分页、iMEM 排空、显式融合组和未建模的指令保留原有同步边界。

通过 MLIR 模块属性 `ftlpu.graph_schedule_overlap = false` 可以关闭这层调度并生成同条件对照。省略该属性时默认开启。`graph_plan.json` 的 `physical_schedule.regions` 给出每段所属节点、提前的周期数，以及限制它继续提前的资源或同步边界。`overlapping_regions` 统计排入此前执行区间的段数。MXM 和 VXM 同拍计算的周期应从实际 `runtime.pipeline.csv` 的发射区间交集读取。

相邻独立算子复用同一段 SRAM 时，规划器可尝试在原 bank 和 slice 上为输出另选行地址。静态排程或整图容量检查失败时，编译器会用原选址策略重试。若完整的 MEM→SXM FIFO 转置输入占用了就绪 VXM 算子的固定端口，编译器还会检查该字节对的每次读出和捕获，尝试同时变更 MEM 与 SXM 两端的可编程 SR 编号。可在 `private_stream_allocations` 查看原编号、新编号及受益节点。

在已配置的构建目录运行 `ctest -R "^graph_schedule_overlap_test$" --output-on-failure` 可复现公共排程回归。测试比较开启、关闭和修改算子名后的默认策略，检查输出、设备执行时间和实际 ICU 发射轨迹。独立的矩阵乘与 axis 0 求和用例还要求开启后出现真正的 MXM/VXM 同拍算术发射。

本轮在公共 `MemoryResourcePlanner` 上增加访问区间和失败后的有限重排。模型导入、精度、物理容量、MEM 端口、SR 路由和 ICU 指令语义不变；不引入 distributed16 布局，不用预测 DDR 完成时间的 NOP。

## 驻留与访问分开

`live_start/live_end` 继续表示数据必须保留的半开区间。新增 `queue_accesses` 描述 ICU 会访问该区域的完整执行区间：

- 数据在 `[0,10)` 驻留，在 `[0,2)` 和 `[8,10)` 访问时，其地址始终不能被其他数据覆盖。
- 另一条指令可以在 `[2,8)` 使用同一队列的不同行。
- 只要执行区间重叠，即使行地址不重叠，也不能使用同一个 MEM ICU。
- 不提供访问区间时，仍按整个驻留区间占用队列；越出驻留范围或空区间会被拒绝。

图规划以完整节点为单位；parallel、projection/Conv、projection/vector 和 projection/solve 的重叠成员扩展到完整组区间。这里的阶段不是 FU 的单拍空闲，也不是运行时外存完成时间；不能借用一条 ICU 指令内部的空拍。原有静态逐周期排程检查与 runtime 同步继续有效。

当前只对可追踪到 native producer/consumer 的请求细化访问。经过虚拟视图、join 或未完整追踪的别名时，保留整段驻留约束。外部输入、状态预留和旧 Tensor 适配路径也保留其未显式细化的约束。实际保护行区间、weight page 预留不因队列空闲而缩短。

`graph_plan.json` 每项 `memory_resource_allocations` 新增：

- `queue_accesses`：完整节点组的开始、结束阶段。
- `queue_interval_policy`：`complete_node_groups` 或 `whole_residency`。
- `placement_policy`：`first_fit` 或 `tight_fit`。

## 有限重排及准入检查

首先按原有候选顺序进行 first-fit，并保留现有的重叠、RHS 保留和 head tiling 回退。只有这些策略都无法分配时，才从原 SSA 图重建一次 tight-fit 方案。它仍只在 lowering 提供的合法 route/slice/bank 候选中选择，优先填入更紧凑的空闲行区间，给后续大缓冲保留整块空间。相同评分保留原候选顺序。

例如 A 有连续 8 行空闲，B 有连续 3 行空闲；先申请 3 行、再申请只能放在 A 的 8 行。原 first-fit 将小缓冲放进 A，导致第二项失败；重建时将小缓冲放在 B，两项均可分配。已提交给 emitter 的地址不会原地搬动。

整个连接图最多增加一次 tight-fit 重建，没有无界搜索；已有 first-fit 可运行方案优先，不因一个容量看似更紧凑的候选而改变分块。

**tight-fit 不能仅凭 SRAM 容量通过就接受。** 本轮曾遇到重排后 capacity-fit 成功，但 native emitter 产生重叠 MEM ICU 指令的候选。紧凑重建会检查矢量节点多个输入的最终队列，必要时在 lowering 中分配独立输入位置并显式搬运；不能保留错误的“已经直连”标记。候选在提交前还必须通过正式 `ftlpu-verify-schedule` 的逐周期检查；失败就拒绝该配置，不关闭检查、不改周期、不拆分既有 FU 指令。

`graph_plan.json` 的 `memory_placement_policy` 和 `lowering_path.json` 的 `tight_fit_memory` 记录最终实际采用的策略。失败日志记录重试原因；一次不合法候选不等同于最终编译失败。

## 边界与后续

本轮不是全图最优分配，也没有在线搬移、任意跨 bank 原地复用或 DDR 自动 spill/reload。

- 权重页仍有全图预留，需要另做与动态预取依赖一致的阶段性复用。
- 完整 Qwen/GLM attention 仍使用旧复合路径。现有 ordinary-planar dense/Flash core 接受已生成的 Q/K/V，而完整路径还负责 projection、bias、QK normalization、RoPE 和 KV cache。接入时必须保留这些语义及持久状态，不能只替换布局名称。
- Qwen3.5 linear 的最终 FP32 state 总量不会随 head tile 缩小而消失。若仍不足，需要证明状态可原地更新，或实现显式 C2C 换出/换入。
- 访问区间诊断不是完整存储利用率统计。别名、固定 workspace 和预取页也必须纳入容量分析，不能直接累加申请记录当作峰值 MEM。

## 验收记录

固定结果目录为 `results/mem_parameterization/mem24`、`mem28`、`mem32`。本轮索引放在 `results/mem_parameterization/memory_access_planning/`；基线数值和时延在同目录的 `baseline_v47.json`、`linear_baseline.json`、`swa_baseline.json`。

测试沿用 seq32 官方权重 GLM/DeepSeek 子图、Qwen3.5 完整单层，以及完整尺寸合成 W8/BF16 Qwen2.5 prefill/decode。只有实际执行或程序、输入、target、runtime 完全等价的范围才能保留数值结论。Qwen3.5 linear 同时检查 hidden、FP32 recurrent state、Conv state，沿用原 NRMSE 0.03 / cosine 0.999 阈值。

最终冻结编译器为 `toolchain_v51`，匹配物理配置的工具链为 `toolchain_mem24_v51`、`toolchain_mem28_v51`、`toolchain_mem32_v51`。本轮数值执行使用冻结 v50，最终 v51 需通过程序、输入、target、runtime 的精确等价复核才能保留其数值结论。例如在软件仓库根目录执行：

```powershell
python tools/run_mem_configuration_tests.py --slices 24 --toolchain results/mem_parameterization/toolchain_mem24_v51 --case DS-NORM
python tools/run_mem_configuration_tests.py --slices 28 --toolchain results/mem_parameterization/toolchain_mem28_v51 --case Q35-L
python tools/run_mem_configuration_tests.py --slices 32 --toolchain results/mem_parameterization/toolchain_mem32_v51 --case DS-SWA
```

执行后的 runtime pipeline、实际 linked ICU program 和 pre-execution / iMEM 分段保存在对应模型固定目录。完整时延包含初始读入与动态外存等待，诊断回读单列；iMEM 图像 DMA 延迟尚未建模。

## 本轮最终结果（2026-11-16）

10 项 C++ 单元测试通过。最终 v51 编译边界测试：

| 每半球 slices | 全芯片 slices | 编译通过 | 结论 |
|---|---|---|---|
| 24 | 48 | 5/10 | 部分子图可用；不能覆盖全部既定范围 |
| 28 | 56 | 10/10 | 保持既定测试范围 |
| 32 | 64 | 10/10 | 保持既定测试范围 |

本轮实际重跑 6 项数值测试，全部通过：24-slice DS-NORM、24/28/32-slice DS-SWA、28/32-slice Q35-L。实际执行使用冻结 v50；最终 v51 对 32 个程序完成了程序字节、输入、target 和 runtime 的精确等价复核。其余数值结论来自此前执行及本轮等价证明，不能把它们称为本轮重新执行。

在相同 500 MHz、51.2 GB/s 及外存延迟参数下，Qwen3.5 linear 完整单层 seq32 的实际总时延为：

| 每半球 slices | 修改前 | 修改后 | 降幅 |
|---|---|---|---|
| 28 | 2.975136 ms | 2.915446 ms | 2.01% |
| 32 | 2.862888 ms | 2.835744 ms | 0.95% |

两种配置的 hidden、FP32 recurrent state、Conv state 三份输出均与基线逐字节一致。DeepSeek SWA 三种配置的九份输出也分别与基线逐字节一致；其计算加初始输入仅增加 22–71 cycles，基本不变。包含诊断回读后的总时延在 28-slice 降低，在 24/32-slice 略增，不能把诊断回读变化表述成算子计算加速。

24-slice Q35-L 的 tight-fit 已能找到容量满足的放置，但仍在内部 vector 输入处出现同一 MEM ICU 重叠，已被正式逐周期校验拒绝。当前覆盖全部既定范围的最低配置仍为 **每半球 28 slices**；这不是硬件理论下限，也不代表四个完整模型均已部署。

可复核记录：

- [验收索引](../results/mem_parameterization/memory_access_planning/acceptance.json)
- [编译前后比较](../results/mem_parameterization/memory_access_planning/compile_comparison_v51.json)
- [实际时延及输出比较](../results/mem_parameterization/memory_access_planning/execution_comparison_v51.json)
- [24-slice 执行等价证明](../results/mem_parameterization/memory_access_planning/execution_equivalence_v51_mem24.json)
- [28/32-slice 执行等价证明](../results/mem_parameterization/memory_access_planning/execution_equivalence_v51_mem28_mem32.json)
- [队列访问区间诊断](../results/mem_parameterization/memory_access_planning/queue_access_report_v51.json)

诊断中的 `idle_residency_stages` 是分配记录的空闲驻留阶段之和，不是周期数、唯一队列数或 MEM 利用率。
