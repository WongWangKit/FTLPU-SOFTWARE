# Fast 事件驱动原型

当前实现和五组复测见 [P5 VXM 计算链与 ICU 跨队列事件调度](fast_chains.zh-CN.md)。此前的 [P4 MXM 时序、ICU 分发和执行期跳拍](fast_dispatch.zh-CN.md)、[P3 事件推进与安全跳拍](fast_events.zh-CN.md) 和下文的 P2 基线保留用于对照。

P2 在完整 ModelSession 路径上增加固定时延计算单元的事件模拟。默认仍为 Full。Fast 只能提供时序与资源统计。它在设备内部用占位载荷走完真实端口、DDR、状态写出和诊断回读，不允许把这些内容用作验收数据、后续请求的 KV 或模型输出。

## 使用

从 SOFTWARE 仓库根目录运行。以下示例使用前一轮留存的双投影程序，输入清单中的相对路径以当前目录为基准。每次测试使用新的目录。

```powershell
$runner = 'out/dma29o/runtime/compiled_stage_file_runner.exe'
$case = 'results/timing_p01/fixtures/pair'
$dir = 'tmp/fast-' + (Get-Date -Format yyyyMMdd-HHmmss)
New-Item -ItemType Directory -Path $dir
& $runner --sim-mode fast --stats-json "$dir/stats.json" --logical-macs 1572864 "$case/task0.ftlpu" "$case/inputs.txt" "$dir/actual"
```

- Fast 自动选用 ModelSession。必须给出 `--stats-json`，可省略 `--logical-macs`，可以用 `--profile-host` 分析主机成本。输出有 `mode=fast` 和 `numerical_validation=false`，同时保留 `.runtime.ftlpu` 与 `.pre_execution/` 核对实际指令。运行器不写数值或状态文件。
- 仅支持单个会话入口，含已有原生多块程序。D1 使用 `FTLPU_FILE_RUNNER_KV_PREFIX` 传入 Full 生成的真实初始 KV。禁止详细流水、调试快照、link-only、截断、动态专家、TopK、激活量化、实验性列程序和跨请求状态接力。保守拒绝无法静态确定是否冲突的并发 LUT 端口请求。
- [在线计数说明](online_performance.zh-CN.md)中的统计窗口、页等待和有效 MAC 口径继续生效。每单元统计使用首次输入到输出就绪的窗口，包含初始装载、等待、跨块间隔和必要状态换出，排除末次诊断回读。原型要求该窗口从会话第 0 拍开始。

## 哪些部分由事件推进

1. [MXM](../../../FTLPU-CMODEL/include/ftlpu/mxm/native_timing.hpp) 使用原生 NMX2 队列与真实发射时刻，按硬件的行间隔、点积和加法级数、列位置及返回寄存器数登记每列返回事件。保留 tag、权重缓冲填充和切换、SR 读写、累加器初始化、端口冲突和排空检查。冻结时本地事件时钟暂停。空闲且没有新请求时跳过阵列更新。
2. [VXM](../../../FTLPU-CMODEL/include/ftlpu/vxm/native_tile.hpp) 为每个物理级的整个向量登记一次完成事件，按 NVX1 操作时延交付，保留输入采集、发射、反馈、输出节拍及资源握手。跳过逐 lane 算术和特殊函数求值。
3. [SR](../../../FTLPU-CMODEL/include/ftlpu/core/stream_fabric.hpp) 在路由选择不变时复用已经通过校验的邻接表，仅沿当前有效单元对应的链路传送。保留广播、消费和写冲突语义。
4. P2 的 ICU、MEM、SXM、C2C、DDR 和整机时钟逐拍执行。P3 在这个基础上加入稀疏事件和受限的整机跳拍。两版都只从程序和设备状态决定事件时刻。

## 资源计数

[区间合并](../../../FTLPU-CMODEL/include/ftlpu/system/unit_activity.hpp)按时间顺序维护每个物理单元的半开区间并集。重叠部分只计一次，相邻区间合为一段，空区间不计，逆序报错。只保留累计值和最后的边界。每个 `units` 项包含 `busy`、`idle` 和 `intervals`，满足 `busy + idle = wall.cycles`。

- `MXM.E0` 等表示发射后、执行前有实际请求或在途工作的拍数。空宏指令间隔不算请求。`VXM` 为整个 VXM slice 非空闲拍数，包括等待和排空。
- `MEM.E/W`、`SXM.E/W` 是每半球单元非空闲拍，`SR.E/W` 是存在有效流寄存器的拍，`DMA.E/W` 是 DMA 未排空的拍。它们按发射后、求值前的状态采样，不等同于带宽利用率。
- `MXM.*.Compute` 和 `VXM.C0…C15` 是逐单元的有效运算拍，按求值后的有效脉冲统计。冻结旧脉冲和 bypass 不贡献运算。只有这两类计数参与矩阵与向量利用率。程序同时检查它们的和与独立在线槽拍计数相等。不同物理单元可以并行，不能将所有单元合并成一条时间轴计算槽拍。

## 复现差分

```powershell
python -B tools/benchmark_online_stats.py --compare-fast --runner $runner --program "$case/task0.ftlpu" --inputs "$case/inputs.txt" --out "$dir/compare" --baseline results/timing_p01/baseline/pair --logical-macs 1572864 --repeats 3
```

先运行一轮 Full 详细流水并独立解析，再运行一次 Fast 主机剖析。两轮预热不参与计时。正式测试交替执行 Full 和 Fast，双方均开启在线计数、关闭流水和主机探针。加速比为 Full 进程耗时中位数除以 Fast 进程耗时中位数。另列仅设备调用的主机耗时比，排除文件准备和输出差异。差分工具对照基线的原始 CSV、Full 的数值和状态、两种模式的实际指令、所有设备字段和每个单元的统计。

## 五组实测

用 SOFTWARE `6ba7ba4` 和 CMODEL `641f35b` 加当前工作区改动构建同一份 MSVC Release 运行器。硬件为 LPU32、500 MHz、详细 DMA、BANKED DDR、MEM-buffered SXM，沿用 [P0/P1 的五组程序、输入、精度和状态](online_performance.zh-CN.md)。测试直接从真实设备镜像开始，未重新执行模型导入或全模型推理。非整齐矩阵乘启用 4 个 MXM，其他程序启用 2 个，全部启用 16 个 VXM 运算槽。

全部 40 次运行的设备统计一致。每组的 Full 详细流水与改动前基线逐字节一致。每次 Fast 和 Full 的实际程序与预执行镜像一致。Full 输出和持久状态通过基线字节对照，Fast 未写出数值或状态文件。以下各对数值为含外存 / 净窗口，槽拍列为 MXM / VXM。验证对比原始整数和未舍入比率。

| 用例 | 周期 | 槽拍 | MXM % | VXM % | 有效 MAC % |
|---|---:|---:|---:|---:|---:|
| 双投影 | 5346 / 4966 | 1536 / 0 | 14.36588 / 15.46516 | 0.00000 / 0.00000 | 14.36588 / 15.46516 |
| 非整齐矩阵乘 | 12628 / 10380 | 288 / 0 | 0.57016 / 0.69364 | 0.00000 / 0.00000 | 0.52463 / 0.63825 |
| FFN | 44709 / 34950 | 840 / 360 | 0.93941 / 1.20172 | 0.05033 / 0.06438 | 0.90691 / 1.16014 |
| Qwen3 D1 | 80174 / 70779 | 720 / 3690 | 0.44902 / 0.50863 | 0.28766 / 0.32584 | 0.13003 / 0.14729 |
| GDN | 124492 / 115725 | 0 / 29952 | 0.00000 / 0.00000 | 1.50371 / 1.61763 | — |

| 用例 | Full 秒 | Fast 秒 | 进程加速 | 执行段加速 | Full / Fast 每秒仿真拍数 |
|---|---:|---:|---:|---:|---:|
| 双投影 | 1.490 | 0.709 | 2.10× | 2.16× | 3865 / 8332 |
| 非整齐矩阵乘 | 3.230 | 1.354 | 2.39× | 2.43× | 3986 / 9688 |
| FFN | 8.140 | 3.679 | 2.21× | 2.23× | 5537 / 12326 |
| Qwen3 D1 | 11.158 | 4.829 | 2.31× | 2.33× | 7237 / 16830 |
| GDN | 26.169 | 10.725 | 2.44× | 2.45× | 4802 / 11771 |

五组进程耗时中位数之和由 50.188 秒降到 21.296 秒，合计加速 2.36×。每秒仿真拍数按执行段耗时和真实推进拍数计算，含末次诊断回读。上轮记录的主机时间只作历史记录，表中加速比全部使用本次重测的 Full。

Fast 预热剖析的各阶段占执行段时间的百分比如下。拍初和 ICU 分发列包含资源活动观测。表中省略其他子项，未列项包括运行时调度和统计开销。

| 用例 | 拍初和 ICU 分发 | MXM | VXM | MEM | SR 链路 | SR 提交 |
|---|---:|---:|---:|---:|---:|---:|
| 双投影 | 11.9 | 6.9 | 11.6 | 14.3 | 18.0 | 10.5 |
| 非整齐矩阵乘 | 12.9 | 14.2 | 12.9 | 15.8 | 21.3 | 13.6 |
| FFN | 18.9 | 14.8 | 16.0 | 19.6 | 12.2 | 7.6 |
| Qwen3 D1 | 23.4 | 4.5 | 19.1 | 23.4 | 10.4 | 5.1 |
| GDN | 22.0 | 0.4 | 19.4 | 19.8 | 17.9 | 9.8 |

本机五组复测命令为 `& ./results/timing_p2/reproduce.ps1`，输出到新的 tmp 目录。首次对照材料在 `results/timing_p2/comparison.json` 和各用例的 `summary.json`，可按 `0-trace/runtime.pipeline.csv`、`0-fast/stats.json`、`1-fast/actual.runtime.ftlpu` 与 `1-fast/actual.pre_execution/` 查阅证据。
