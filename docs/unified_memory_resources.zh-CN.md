# 统一 MEM 资源分配

本轮把普通 Tensor lowering 和连接图的物理资源决策收敛到 C++
`analysis::MemoryResourcePlanner`。模型导入仍只提供图、权重和输入；
分配器不接收模型名称、测试文件名或权重数值。

## 请求与约束

算子/图适配层声明：

- 数据所需的物理平面、行数、生命周期以及允许使用的半球和 bank。
- 满足布局和 SR 路由要求的候选 slice 组，按偏好排列。
- 持久状态、其他活跃值和 private workspace 的实际行区间。
- 同时执行的读写域、权重预取等占用的 MEM ICU 队列。
- 原地更新或视图复用的语义条件；这类条件仍由了解算子语义的适配层证明。

公共分配器统一执行：物理边界检查、bank/半球交集、半开生命周期、
行区间冲突、并发 ICU 队列冲突、空闲行搜索及确定性的候选选择。
跨两个 bank 或两个半球的请求整体成功或整体失败，不留下部分预留。

存储占用和队列占用分开建模。一个只需要保存数据的缓冲区不必独占整个
MEM ICU；两个并发的 ICU 域即使使用不同行，也不能分到同一条队列。
多个已存在视图可以描述同一物理区域，它们作为约束的并集导入。
新分配仍必须使用互不重复的物理平面。

生命周期单位是编译阶段，不是预测 DDR 完成的周期。运行时的 C2C 等待和
SYNC 机制保持不变；本轮不插入预测外存完成时间的 NOP。

## 已接入的路径

| 路径 | 适配层保留的职责 | 公共分配器负责的决策 |
|---|---|---|
| Tensor attention、FFN、native vector workspace | 布局、阶段与资源需求 | 通过 `PhysicalMemoryAllocator` 兼容接口统一检查、分配 |
| RMSNorm、L2Norm、residual planar 缓冲 | 提取当前 SSA 活跃值与操作数队列 | slice/bank/row 搜索与容量、冲突检查 |
| 连接图的保留结果、输入、状态和输出 | 图生命周期、消费者并发队列、可达路由候选 | 统一选择物理地址；删除原先独立的地址/冲突搜索 |
| 连接图的临时搬运缓冲 | copy 完成即释放、活跃源/目标和预取队列 | 统一低行优先搜索及资源检查 |
| Flash attention tile | 各角色的尺寸与原有位置偏好 | 每个角色实际申请资源，偏好不可用时选择合法位置 |

这并不把所有算子强行变成同一种数据布局。权重分页的数学分块、attention
与 FFN 的阶段图，以及算子的 SR 路由候选仍由公共算子 lowering 描述。
硬件的 activation/weight 分区策略也仍由统一 target model 提供。
历史 block/distributed16 兼容路径和个别布局特化仍存在；本轮没有新增这类布局，
也没有宣称已经完成全图全局最优布局或消除所有历史特化。

## 可观察性

连接图的 `graph_plan.json` 新增：

- `memory_resource_planner = shared_resource_constraints_v1`。
- `memory_resource_allocations`：缓冲区名称、半球、slice、bank、行区间、
  生命周期，以及搜索时的存储/队列冲突计数。该表记录申请的新物理区域，
  原地复用和别名仍通过原有节点输入输出及状态字段描述。

失败诊断区分容量、存储冲突和队列冲突；不能从单次搜索失败推导物理容量下限。

## 验收范围

沿用 MEM 28/32 slices **每半球**的既有 10 个编译范围和 9 个物理 CModel
数值入口，seq32 prefill；另保留 Qwen2.5 past32/current1 decode。

- Qwen2.5：完整尺寸合成 W8/BF16 权重，完整 decoder 层 hidden 和 KV。
- Qwen3.5-0.8B：官方 layer0 linear decoder 的 hidden、FP32 recurrent state、
  Conv state；官方 layer3 full-attention decoder 的 hidden。
- GLM-4-9B：官方 QKV/bias/RoPE、dense/Flash attention 子图数值；完整层仅编译。
- DeepSeek-V4.1-Flash-1017：官方 mHC、attention-input/norm 和 SWA 子图。

不扩展为整个模型或文本生成验收；数值阈值、计算精度、硬件配置和外存参数不变。
运行结果继续更新 `results/mem_parameterization/mem28`、`mem32`。
改造前的执行记录、程序哈希和时延保存在
`results/mem_parameterization/unified_resource_planner/baseline_v40.json` 及同目录的
`baseline_small_slice_performance_comparison.json`。

## 回归方法（v43）

28、32、48 slices 的 10 个既有编译范围均通过；10 个 C++ 回归测试通过。
28/32 每种配置逐字节比较 12 个程序和 309 个编译器生成的输入绑定文件。
GLM 的 resident 和诊断程序分别计数，因此程序数不同于数值入口数。
48 slices 的 12 个程序也与此前执行过的程序一致。

相同程序可以关联原先真实执行的数值记录，但必须同时证明输入绑定、target
配置和物理 runtime 可执行文件没有变化。记录中的
`prior_execution_of_identical_program_and_inputs` 明确表示等价复核，不能写成
“本轮重新执行”。Qwen2.5 prefill 则在 28/32 上单独重新运行。

复现单个数值入口（在 `FTLPU-SOFTWARE` 根目录执行；以下 Python 指本机环境）：

```powershell
D:/Apps/anaconda3/python.exe tools/run_mem_configuration_tests.py --slices 28 --toolchain results/mem_parameterization/toolchain_mem28_v43 --case Q25-P
D:/Apps/anaconda3/python.exe tools/run_mem_configuration_tests.py --slices 32 --toolchain results/mem_parameterization/toolchain_mem32_v43 --case Q35-L
```

冻结的编译器及源代码清单位于 `results/mem_parameterization/toolchain_v43`。
数值入口仍输出包含初始数据读入、外存等待和输出回读的实际 runtime pipeline，
以及实际链接并执行的 ICU program。资源分配报告属于编译诊断，不替代这些
实际运行产物。设备性能以模拟 cycle 计算，不使用测试进程的墙钟耗时。

## 验收结果（2026-11-16）

| 每半球 slices | 编译范围 | 数值验收依据 | Qwen2.5 prefill 总时延 |
|---|---|---|---|
| 28 | 10/10 | 1 个入口重跑通过，8 个入口通过程序/输入/runtime 精确等价复核 | 1.766422 ms |
| 32 | 10/10 | 1 个入口重跑通过，8 个入口通过程序/输入/runtime 精确等价复核 | 1.770694 ms |
| 48 | 10/10 | 本轮未重跑；12 个程序与既有执行程序逐字节一致 | 沿用既有记录 |

28/32 的 Qwen2.5 prefill hidden 最大误差均为 `0.00390625`，K/V cache
逐值一致，原数值阈值未改。两次重跑的完整 runtime cycle 均与 v40 相同；
其他入口复用的是相同程序的原执行记录。
统一分配器本轮带来的是统一约束检查和可追踪性，没有宣称性能提升。

验收索引：`results/mem_parameterization/unified_resource_planner/acceptance.json`。
程序、输入、target、runtime 的证据链：同目录 `execution_equivalence_v43.json`。
改造前后时延、状态输出和分配报告路径：同目录 `comparison.json`。
