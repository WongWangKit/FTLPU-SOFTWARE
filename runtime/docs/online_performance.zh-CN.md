# ModelSession 在线统计与主机耗时剖析

P0/P1 保留完整数值仿真、原来的硬件配置和 ICU 镜像。关闭流水后，仍执行相同的输入、指令装载、计算、状态写回和诊断回读。详细流水与在线统计可以分别启用。本功能没有跳过算术或空闲时钟。

## 使用

在 SOFTWARE 根目录、对应的 Release 构建环境中运行。使用不同的输出目录区分两次运行。输入清单内的相对路径按执行时的工作目录解析。

```powershell
$env:FTLPU_FILE_RUNNER_MODEL_SESSION = '1'
$runner = 'out/dma29o/runtime/compiled_stage_file_runner.exe'
New-Item -ItemType Directory -Force tmp/stats-trace,tmp/stats-online
& $runner --stats-json tmp/stats-trace/stats.json program.ftlpu inputs.txt tmp/stats-trace/actual tmp/stats-trace/runtime.pipeline.csv
& $runner --stats-json tmp/stats-online/stats.json program.ftlpu inputs.txt tmp/stats-online/actual
```

- 所有新选项放在位置参数前。加 `--profile-host` 开启主机分项计时。性能对照时单独跑一次剖析，正式计时关闭它。带计时探针的执行会包含额外开销。
- 已知逻辑形状时可加 `--logical-macs N`，取本次所有调用的有效乘加总数，排除填充与重算。运行器会检查该数是否超过已观测容量。缺少依据时省略，报告的有效 MAC 利用率为 `null`。
- 在 C++ 中对 `ModelSession` 调用 `enable_online_stats()` 后再 `load()`，完成后读取 `stats().online`。连续 `run_invocation_to_completion` 累计，新的 `run()` 重新计数。底层 `CModelRuntime` 的 `compute_counters()` 是当前装载任务的计数，每次 load 重置。
- 直连固定拍预算、link-only、部分周期截断、单独 DDR store 重放及动态 MoE 路径不提供完整会话报告。对 `--kv-chain` 和 `--handoff`，在原命令的流水文件位置传 `-` 可关闭该段流水。双阶段 handoff 用指定路径写消费端，追加 `.producer.json` 写生产端，分别核算。单个 `--logical-macs` 不能分配给 handoff 的两个会话。

## 周期与利用率

所有区间左闭右开。系统执行时钟、主机执行秒数和 CSV 写盘时间分别报告。

| 字段 | 度量 |
|---|---|
| `cycles.start`、`cycles.ready` | 首次输入、表查询或状态载入开始，无输入回到首个设备调用。结束点覆盖末次调用、必要的状态换出和 DDR 留存。 |
| `wall.cycles` | 从 start 到 ready，含冷启动、调用外权重传输和段间交接。 |
| `net.cycles` | 设备调用区间并集扣除空闲等页。ModelSession 各次发射串行，传输可以重叠。调用区间重叠时拒绝重复计数。 |
| `cycles.page_wait`、`cycles.idle_page_wait` | 同拍多队列只计一次。仅明确等页且两个计算单元均无有效运算的拍进入后者。路由等待、未知事件与 iMEM 装载不算等页。 |
| `cycles.program_load`、`program_start`、`startup` | 四链并行装载按整体区间计时。启动总长为前两项之和，已含在调用中。 |
| `cycles.state_out`、`internal_readback`、`diagnostic_readback` | 状态与需留存的 DDR 写出、段间回读、末次纯诊断回读。仅最后一项在总窗口外。 |
| `mxm_slot_cycles`、`vxm_slot_cycles` | tick 后逐单元读取 MXM 首行 Compute 和 VXM 第 0 个 superlane 的算术掩码，跳过冻结旧脉冲、bypass 和重复传播。 |
| `wall`、`net` 下的 `mxm`、`vxm` | 以 0 到 1 表示。分母为实际启用的单元数乘窗口拍数。空闲等页无有效槽拍，因此两窗口分子相同。不可用时返回 `null`。 |

## 复现实验

[差分工具](../../tools/benchmark_online_stats.py) 适用于 LPU32 详细 DMA、BANKED DDR、16 个 VXM 槽、具有 HostInput 与 HostOutput 的独立调用或分块程序。它从完整流水读取执行时启用的 MXM 数量，并借助原有 CSV 分析器独立重建两个窗口。每次比较所有时序计数、利用率和输出文件摘要，包含真实执行镜像及 KV。可选 `--baseline` 指向原版执行器的输出前缀，要求对应的完整流水命名为同前缀加 `.csv`。

```powershell
python -B tools/benchmark_online_stats.py --runner $runner --program program.ftlpu --inputs inputs.txt --out tmp/stats-comparison --repeats 3
```

每组先各预热一次，再交替执行带流水与无流水的测量。比较进程耗时中位数，有 psutil 时记录进程可观察的峰值内存。模型导入、编译和流水离线分析不计入仿真进程。使用新输出目录，旧文件不会用作本次执行结果。基线前缀下的 `.pre_execution` 目录也要保留，差分时会核对其中每个启动程序。

| 主机计时字段 | 范围 |
|---|---|
| `host.prepare_ns` | 读镜像、绑定输入、组装和装载会话，到首次执行之前。 |
| `host.execution_ns` | 所有调用，含逐拍执行、在线统计、可选的流水采集和数值回读。 |
| `host.output_ns` | 调用外的输出和状态保存、调试及交接，截止到写 JSON 前，扣除流水写盘。 |
| `host.csv_ns` | 流水序列化和写盘。 |
| `csv_validation_seconds` | 进程结束后解析 CSV、重建两个窗口并比对的用时，单位为秒。 |

分项计时单位为纳秒。`dispatch_ns` 含拍初准备与 ICU 分发，`routing_ns` 为路由控制，`mxm_ns` 与 `vxm_ns` 为相应阶段，`loader_ns` 与 `ddr_ns` 为 C2C 整机层的装载器与共享 DDR。`commit_ns` 包含 MEM、SXM、端点、SR 路由、流寄存器提交和拍末 DMA/屏障，子项不能再次加到总时间里。两个 `idle_entry_ns` 分别是相应阶段入口空闲时的子集，单元仍可能在当拍开始工作，不能直接作为可跳过的耗时。

## P0/P1 实测记录

SOFTWARE `6ba7ba4` 与 CMODEL `641f35b` 加本轮工作区改动。MSVC Release /O2，LPU32，500 MHz，详细 DMA，BANKED DDR，MEM-buffered SXM，DDR 峰值 51.2 GB/s。使用正式 ModelSession 路径，无 host 算子。原版基准为改动前保存的同配置运行器，使用相同镜像、输入和起始状态重跑。新版两种设置都开启在线计数，以隔离流水开关的影响。

- 双投影从已有的 PyTorch 导出 Kernel IR 经本版编译器生成，BF16 激活 `[32,64] → [32,256] → [32,128]`，INT8 权重，32×32 块，FP32 scale。输出逐字节匹配留存的 PyTorch 参考。
- 其余四组复用 P7 已编译程序。非整齐矩阵乘为单行 BF16 输入、INT8 权重，1024→265，FP32 输出。SwiGLU FFN 为单行 BF16 输入、双路 INT8 投影 288→960 和 INT8 下投影 960→289，FP32 输出。以上三组无持久状态。
- 小 Qwen3 为合成 W8A16 单层，宽度 128，载入 P32 的 K/V 后执行 D1，K/V 各为 BF16 [64,1,128]。GDN 双头递归为 32 步，BF16 Q/K/V 和输出 [32,64]，FP32 门控 [32,2]，递归状态为显式 [64,32] 张量。GDN 以独立程序执行，末次回读按诊断处理，与 DDR 留存交接的窗口不同。未重跑完整模型导入或生成任务。

### 设备统计

下面各对数值依次为含外存窗口和净窗口，槽拍列单独按 MXM / VXM 排列。百分数仅展示时舍入。全部使用 16 个 VXM 槽。非整齐矩阵乘的程序启用每半球 2 个 MXM，合计 4 个，其余为 2 个。CSV 分析从实际调用起点的 `Trace.Sampled` 取单元数。若对这一特例套用原工具默认 2 个单元，MXM 利用率会高一倍。

| 用例 | 周期 | MXM / VXM 槽拍 | MXM % | VXM % | 有效 MAC % | 启动拍 | 末次诊断拍 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 双投影 | 5346 / 4966 | 1536 / 0 | 14.36588 / 15.46516 | 0.00000 / 0.00000 | 14.36588 / 15.46516 | 2698 | 255 |
| 非整齐矩阵乘 | 12628 / 10380 | 288 / 0 | 0.57016 / 0.69364 | 0.00000 / 0.00000 | 0.52463 / 0.63825 | 938 | 75 |
| FFN | 44709 / 34950 | 840 / 360 | 0.93941 / 1.20172 | 0.05033 / 0.06438 | 0.90691 / 1.16014 | 4556 | 83 |
| Qwen3 D1 | 80174 / 70779 | 720 / 3690 | 0.44902 / 0.50863 | 0.28766 / 0.32584 | 0.13003 / 0.14729 | 14565 | 62 |
| GDN | 124492 / 115725 | 0 / 29952 | 0.00000 / 0.00000 | 1.50371 / 1.61763 | — | 6810 | 612 |

双投影的设备调用长 5,089 拍，扣除 123 拍空闲等页后净长 4,966 拍。Decode 的 18 次调用合计 70,779 拍，另有 8,286 拍输入和状态装载、1,109 拍状态写出。其他用例的调用区间内没有可扣的空闲等页。有效 MAC 分子依次为 1,572,864、271,360、830,400、213,504，GDN 未提供逻辑矩阵乘计数。

### 主机性能

每组开关各预热一次，随后交替各测三次，取进程耗时中位数。节省比例为 (开 − 关) / 开。主机阶段占比从关闭 CSV 的预热剖析取值，分母为 `execution_ns`，包含计时探针成本。SR 列为 `routes_ns`，包含活动路由校验、构造和链路传送，不含 `fabric.commit_cycle()`。MXM 空闲列为进入阶段时所有 MXM 空闲的耗时占整段执行时间的比例，已包含在 MXM 列。

| 用例 | 开流水 s | 关流水 s | 节省 % | CSV 写盘 ms | 离线分析 ms | SR % | MXM % | MXM 空闲 % | VXM % | MEM % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 双投影 | 2.429 | 2.317 | 4.63 | 9.1 | 16.6 | 38.10 | 23.56 | 10.05 | 6.15 | 7.14 |
| 非整齐矩阵乘 | 5.424 | 5.449 | -0.45 | 8.7 | 17.5 | 43.14 | 25.97 | 5.20 | 6.51 | 7.28 |
| FFN | 13.757 | 12.539 | 8.86 | 39.5 | 89.2 | 27.79 | 34.70 | 8.91 | 9.19 | 10.05 |
| Qwen3 D1 | 18.016 | 17.483 | 2.96 | 53.7 | 109.8 | 19.16 | 35.91 | 24.61 | 11.81 | 12.49 |
| GDN | 42.090 | 38.549 | 8.41 | 200.4 | 388.0 | 35.77 | 22.79 | 22.79 | 9.57 | 9.71 |

主机时间集中在逐拍执行。优先拆开测量 [活动路由构造和传送](../../../FTLPU-CMODEL/include/ftlpu/system/stream_topology.hpp)，研究仅在路由选择和拓扑不变时复用已校验链路，仍逐拍传送数据。其次检查 [MXM 逐拍调用](../../../FTLPU-CMODEL/include/ftlpu/system/tsp_slice_system.hpp) 的空闲成本，特别是无 MXM 工作的 GDN。空闲入口可能在当拍接收工作，不能直接按入口空闲跳过。P0/P1 均未改动这些行为。

本机在 SOFTWARE 根目录执行 `& ./results/timing_p01/reproduce.ps1` 可用保存的五组输入和原版基线重新对照，写入独立的 tmp 目录。每组 `results/timing_p01/<用例>/summary.json` 包含所有测量样本和镜像摘要，`0-trace/runtime.pipeline.csv`、`actual.runtime.ftlpu` 与 `actual.pre_execution/` 为完整流水和实际程序，`0-online/stats.json` 包含剖析，`results/timing_p01/audit.json` 保存原版文件和输入摘要。以上为本机实验材料，不随源码分发。
