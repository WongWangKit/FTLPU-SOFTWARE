# Fast P9 性能剖析与对照

**独立进程 40 例的合计时间减少 9.04%**。P8 Fast 32.023 秒，P9 Fast 29.127 秒，1.099×。本轮只优化主机仿真过程，实际 LPU 时钟、指令、存储容量、调度、数值精度与模型 ABI 均保持原样。

## 测量范围

基线 SOFTWARE f08c40d、CMODEL 1a247b6，候选为其上的 P9 工作树。Windows x64、MSVC Release、LPU32 500 MHz、mem-buffered SXM、详细 DMA、BANKED，NVX2 关闭。沿用 [P8 的 38 个静态程序和 2 个包](fast_p8_cases.json)，包含同图不同编译版本。覆盖双投影、非整齐矩阵乘、SwiGLU、合成 Decode、GDN、split-K、T1/T32 递归状态与历史子图、Qwen3 小层、Qwen3 0.6B 宽 1024 单层 P32/D1 和 Qwen2.5 1.5B 宽 1536 单层 D1。两个大层都是 W8A16，D1 使用 P32 产生的 K/V。沿用原 BF16 激活与 FP32 递归状态等输入绑定。未重新导入 PyTorch、编译模型或验证完整多层、动态 MoE、实验 NVX2、RTL。

- 实测 P8、P9 两份 Fast，每例以相同输入独立启动，交替先后顺序。关闭详细流水与计时探针。从启动进程到退出，含装载、准备和写统计，排除单独预检进程和结果比较。原五组及三个大层各取三轮中位数，另 32 例各一次。整体加速比取逐例时间之和的比值。补测另列，不替换首轮结果。
- **40/40** 均通过程序 SHA-256 检查。与归档的 P8 Full 对比，7,276,421 拍、447 个链接及执行前镜像逐项一致。核对完整设备报告，包括各单元 busy、idle、区间数，墙钟与净窗口占用率、装载、等待和回读。Fast 不导出数值或状态。未给定逻辑 MAC 的原始报告保留空值。
- [逐例 P8 与 P9 主机耗时](fast_p9_results.csv)可按 name 对照[设备指标](fast_p8_results.csv)。设备表只引用相同程序的硬件字段，历史耗时不参与本轮比较。窗口定义见[在线统计](online_performance.zh-CN.md)。含外存从首次输入装载到最后输出就绪，净窗口按实际调用并集扣除 MXM、VXM 同时空闲的等页拍，诊断回读单列。MXM Compute、VXM 有效槽占用率分别以 2 个 MXM（ragged 为 4 个）和 16 个 VXM 槽乘窗口拍数为分母。有效 MAC 另按逻辑运算量除以 1024 × MXM 数 × 窗口拍数。

| 用例 | P8 → P9 毫秒 | P8/P9 | 含外存 / 净拍 | MXM % | VXM % | 有效 MAC % |
|---|---:|---:|---:|---:|---:|---:|
| 双投影 | 64.28 → 84.51 | 0.761× | 5346 / 4966 | 14.3659 / 15.4652 | 0 / 0 | 14.3659 / 15.4652 |
| 非整齐矩阵乘 | 79.23 → 71.23 | 1.112× | 12628 / 10380 | 0.5702 / 0.6936 | 0 / 0 | 0.5246 / 0.6382 |
| FFN | 199.44 → 177.77 | 1.122× | 44709 / 34950 | 0.9394 / 1.2017 | 0.0503 / 0.0644 | 0.9069 / 1.1601 |
| 合成 Decode | 261.39 → 236.74 | 1.104× | 80174 / 70779 | 0.4490 / 0.5086 | 0.2877 / 0.3258 | 0.1300 / 0.1473 |
| GDN | 575.68 → 537.82 | 1.070× | 124492 / 115725 | 0 / 0 | 1.5037 / 1.6176 | — |
| Qwen3 D1 | 4120.79 → 3717.46 | 1.108× | 1015682 / 991495 | 0.9641 / 0.9876 | 0.1835 / 0.1880 | 0.7626 / 0.7812 |
| Qwen3 P32 | 6666.44 → 6032.62 | 1.105× | 1291894 / 1266094 | 19.1818 / 19.5726 | 0.5226 / 0.5333 | 19.1818 / 19.5726 |
| Qwen2.5 D1 | 9465.87 → 8224.48 | 1.151× | 1902206 / 1876807 | 1.2844 / 1.3018 | 0.0712 / 0.0722 | 1.2037 / 1.2200 |

首轮 34 例加快、6 例变慢。双投影另测 21 轮，中位数 66.04 → 63.27 毫秒，执行段 42.64 → 39.45 毫秒。另五例各补测 7 轮，history T32、recurrence T1、chain D1 分别为 1.085×、1.003×、1.028×。两份 history T1 仍慢 2.0% 和 2.5%，分别为 249.57 → 254.66 和 207.39 → 212.62 毫秒。对应执行段为 171.03 → 170.27 和 143.14 → 146.34 毫秒。短任务受主机负载和准备时间影响，不能保证每个图提速。

本版额外重跑原五组 Full 与 Fast 各一次，关闭详细流水，Full 47.436 秒，Fast 1.324 秒，35.83×。双投影、非整齐矩阵乘、FFN、合成 Decode、GDN 分别为 19.37×、38.89×、39.91×、41.59×、34.30×。本轮新 Full 的输出、状态和实际 ICU 镜像与 P8 五组 Full 逐字节一致。另用双投影详细流水复核 Fast 计数，常驻服务测试覆盖请求隔离和错误恢复。

## 热点变化

使用相同的两个 runner 另跑八例，单独开启 `--profile-host`。下表为探针开启时的执行段毫秒数，每格依次为 P8、P9。探针有开销，主机负载也会影响单次采样，正式加速比使用前表。[完整剖析数据](fast_p9_profile.csv)保留跳拍、队列唤醒及分项计时。commit 覆盖 MEM、SXM、C2C、SR 路由、fabric 和拍末处理，不能与这些子项重复相加。dispatch 包含拍初处理、ICU 分发和忙闲观测。

| 用例 | 执行段 | 提交 | 其中 MEM | MXM | 拍初与分发 |
|---|---:|---:|---:|---:|---:|
| GDN | 533 → 516 | 228 → 206 | 109 → 86 | 4 → 4 | 90 → 91 |
| Qwen3 D1 | 4234 → 4007 | 1740 → 1667 | 612 → 493 | 684 → 459 | 692 → 725 |
| Qwen3 P32 | 7067 → 6215 | 3200 → 2837 | 1365 → 1031 | 1350 → 959 | 1026 → 991 |
| Qwen2.5 D1 | 10001 → 8701 | 4296 → 3821 | 1566 → 1171 | 2007 → 1287 | 1453 → 1432 |

本轮改动集中在 CModel。SR 可在提交前借用完整段，缺失通道的读请求不会消费部分数据。MEM 在空闲且不记录详细流水时推进空拍，连续保存同一段的诊断时间戳。MXM 的 Fast 权重入口使用有效通道掩码，按格式检查参数与权重，不再构造逐通道数值。命令沿阵列传播改用环形缓冲，保留复位和排空检查。逐拍稳定压紧仍在传播的波，保持同拍读取、写入和冲突检查顺序。Full 保留数值计算。八例中 P8 和 P9 所有非时间型剖析计数相同，收益来自每拍工作量下降。

## 后续优化顺序

1. **先合并连续的 MEM、SR 和 C2C 操作**。Qwen2.5 D1 提交占 43.9%，其中 MEM 13.5%、C2C 10.4%、路由及 fabric 合计 10.0%。优先合并连续同路由、同所有者的整段传输，遇到分叉、部分消费、端口冲突、FIFO 背压、DDR 返回或屏障必须停在对应边界。Qwen3 P32 的提交占 45.6%，同样受益于这条路径。
2. **缩减 ICU 空队列检查和忙闲观测**。Qwen2.5 D1 拍初与分发占 16.5%。可用队列下一唤醒时间、通知订阅和活动状态变化驱动统计。跨队列保持硬件同拍优先级，同一队列不能交错指令。该例整机跳过 93,726 / 1,902,377 拍，执行期只跳过 32,062 拍。后续优先在其他单元活跃时单独推进空闲单元。
3. **按工作负载选算术路径**。Qwen2.5 D1 的 MXM 仍占 14.8%，可合并连续相同权重缓冲的装填事件，保留首尾拍、切换与读写冲突。GDN 的 MXM 仅占 0.8%，VXM 占 12.2%，宜优先处理 VXM 运算链以及带状态的数据传输。
4. **短程序单独评估固定开销**。双投影补测中，P9 进程总时间减去执行段的差值中位数为 23.27 毫秒。重复任务宜使用[常驻服务](fast_resident.zh-CN.md)，再分别测量解析、预检、资源重置与文件 I/O。禁止复用上次请求的输入、KV 或设备状态。

按 Qwen2.5 D1 的剖析占比，若提交与拍初分发各减少四分之一且其他耗时不变，执行段理论上再缩短约 15%，约 1.18×。这是估算，未包含启动与输出，也没有验证批处理实际能节省的比例。

## 复现与原始证据

在 SOFTWARE 根目录执行。需保留 P8 相同配置的两个 runner 与原始夹具。这里 `tmp/timing-p9/base` 放置 P8 的 compiled_stage_file_runner 和 resident_stage_pair_runner。需要重建 Full 基准时，先用 P8 的 runner 对清单执行 [benchmark_fast_regression.py](../../tools/benchmark_fast_regression.py)，再将 `--reference` 指向新输出目录。归档报告中部分用例未传 MAC，比较工具沿用各自参考报告的分子。每次运行使用新的输出目录。

```powershell
cmake --build out/dma29o --target compiled_stage_file_runner resident_stage_pair_runner compiled_batch_file_runner
$manifest = "runtime/docs/fast_p8_cases.json"
$base = @("--baseline","tmp/timing-p9/base","--runtime","out/dma29o/runtime","--reference","results/timing_p8/graphs","results/timing_p8/kv","results/timing_p8/decoder","results/timing_p8/dense")
$cases = Get-Content $manifest -Raw | ConvertFrom-Json
$eight = $cases[0..4] + $cases[-3..-1]
New-Item -ItemType Directory tmp/p9-repeat
$eight | ConvertTo-Json | Set-Content tmp/p9-repeat/eight.json -Encoding utf8
$cases[0..4] | ConvertTo-Json | Set-Content tmp/p9-repeat/five.json -Encoding utf8
python -B tools/benchmark_fast_versions.py @base --manifest $manifest --out tmp/p9-repeat/paired --repeat 3 --repeat-case pair ragged ffn decode gdn p7-run-q3full-decode1 p7-run-q3full-cache32 p7-run-q25-decode
python -B tools/benchmark_fast_versions.py @base --manifest tmp/p9-repeat/eight.json --out tmp/p9-repeat/profile --profile-host
python -B tools/benchmark_fast_regression.py --runtime out/dma29o/runtime --manifest tmp/p9-repeat/five.json --out tmp/p9-repeat/final5
```

本机 `results/timing_p9` 下的 paired、short、recheck、profile 保存每轮 baseline/candidate 报告、运行日志和实际 ICU 镜像。final5 保存本次双跑及数值结果，trace/runtime.pipeline.csv 保存双投影详细流水。短程序补测可用同一比较工具对 pair.json 传 `--repeat 21`、对 recheck.json 传 `--repeat 7`。脚本按程序摘要、输入与 KV 路径、设备指标和镜像逐项检查，测试期间应保持输入文件内容不变。原始大文件不随源码提交。
