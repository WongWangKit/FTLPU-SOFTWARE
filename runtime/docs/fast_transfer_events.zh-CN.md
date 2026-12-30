# Fast P10 传输事件与独立空闲时钟

## 适用范围与验收

SOFTWARE f08c40d 和 CMODEL 1a247b6 上的 P9 工作树留存为对照，再在其上实现 P10。Windows x64，MSVC Release，LPU32 500 MHz，mem-buffered SXM，详细 DMA 与 BANKED DDR，NVX2 关闭。全部使用现有 C++ 编译器产物和 ModelSession。没有改编译器、设备契约、容量、队列顺序、数值精度或模型绑定。

[40 组清单](fast_p8_cases.json)包含 38 个静态程序和 2 个包。部分程序是同一图的不同编译版本。覆盖双投影、非整齐矩阵乘、FFN、GDN、split-K、带历史与递归状态的 T1/T32 子图、合成 Decode、Qwen3 小层 P32 与 D1–D3、Qwen3 0.6B 宽 1024 单层 P32/D1、Qwen2.5 1.5B 宽 1536 单层 D1。大层沿用 W8A16，D1 载入 P32 后的 KV。子图沿用原 BF16 输入和 FP32 递归状态等 ABI。未覆盖动态 MoE、完整多层部署、NVX2 实验路径或 RTL。

## 如何减少每拍工作

- **MEM 和 SR**。整段有效时，按字节数组、共享标签和传输来源保存。MEM 写回可直接读取整个段。只有需要逐通道读取、混合来源或部分转发时才展开。普通读保持 SRAM 采样拍，RegisteredR1 返回在下一拍按批写入，逐段保留目标检查。连续传输复用同一 bank 的提交表索引，每次检查 generation、launch、slice、bank 和剩余配额。
- **C2C 和 DMA**。Fast 共享 RX 用循环缓冲保存向量。入队一次，逐拍按 tile 到期交付，允许相邻向量重叠。空闲流不会搬移流水寄存器。FIFO 准入、窗口、同步通知和背压仍由原硬件路径判断。已完全排空的 DMA 跳过重复端口扫描，遇到新描述符、TX、DDR 返回或追踪请求时恢复检查。
- **ICU**。NMX2、NVX1 各自记录下一次发令或前端动作的最早时间。只在各自时钟使能时前进。存在未发射的命令、取指或控制事件时不能越过该事件。原生 NOP 只有在不会启动或完成取指、没有待处理通知且未跨越控制期限时才能合并。同一队列仍按原有顺序执行。
- **独立空闲推进**。SXM、VXM、激活量化器可以在其他单元活跃时累计空闲拍，在新指令或评估前一次补齐本地时钟。VXM 在进入空闲时清除输出和槽位信息。MXM 沿用已排空时绕过数据通路的检查。任何活跃的 MEM/SR 写入、RX 交付、DMA 响应或屏障仍以真实时钟生效。连续操作只合并主机处理，不提前提交未来多拍的结果。

## 数据口径

每次比较都单独启动 runner，禁用详细流水与性能探针。计时包含启动、输入准备、装载、执行、输出和退出，排除独立兼容性预检和离线对比。Full 包含数值计算与结果文件，Fast 不输出数值。编译和导入不计入计时。单独使用 `--profile-host` 的探针记录只用于解释热点。

- 串行 Fast 对比让 P9 与 P10 交替先启动，逐例仅一次。40 组 P9 耗时 32.000 秒，P10 耗时 28.573 秒，加速 **1.120×**，节省 10.71%。其中 38 组加快。首轮保留原始值，不用补测替换。
- 另一轮使用 4 个并发任务，每个任务依次启动 P9 Fast、P10 Fast 和 P10 Full。三种模式都在本轮运行，逐例对比同一程序、输入与 KV 绑定。合计为各进程耗时之和，受并发负载和同时运行的测试构建影响。不同轮次间不混用分母。

**40/40 一致**。P9 与 P10 的 Full、Fast 各自执行同一清单。核对程序摘要、两个窗口内的统计、每个单元 busy、idle 和区间数、装载、等待和诊断回读。总计 7,276,421 拍，净窗口 6,963,181 拍，447 个实际链接与执行前镜像一致。单独核对两个版本 Full 输出的全部 94 个二进制结果和状态文件，逐字节相同。Fast 无数值或状态文件。另取本轮双投影详细流水重建在线统计并逐项核对。

| 4 个并发任务，累计各请求时间 | P9 Fast | P10 Fast | P10 Full | 相对 P9 | 相对 Full |
|---|---:|---:|---:|---:|---:|
| 双投影 | 0.078 s | 0.079 s | 1.647 s | 0.98× | 20.79× |
| 非整齐矩阵乘 | 0.100 s | 0.095 s | 3.882 s | 1.05× | 41.07× |
| FFN | 0.224 s | 0.193 s | 8.593 s | 1.16× | 44.46× |
| 合成 Decode | 0.327 s | 0.250 s | 11.683 s | 1.31× | 46.78× |
| GDN | 0.754 s | 0.681 s | 33.855 s | 1.11× | 49.71× |
| Qwen3 D1 | 4.828 s | 4.245 s | 266.737 s | 1.14× | 62.83× |
| Qwen3 P32 | 7.881 s | 7.341 s | 464.369 s | 1.07× | 63.25× |
| Qwen2.5 D1 | 10.663 s | 9.833 s | 502.984 s | 1.08× | 51.15× |
| **全部 40 组** | **39.301 s** | **35.098 s** | **1888.211 s** | **1.120×** | **53.80×** |

[逐例时间和设备统计](fast_p10_results.csv)中的 serial 字段为串行 Fast 对照，其他耗时为四任务三模式回归。加速比用未舍入的时间之和计算。wall 从输入开始装载到输出就绪，net 取设备调用并集扣除 MXM 和 VXM 同时无运算的外存等页拍。MXM Compute 与 VXM 有效运算槽利用率分母为实际单元数乘各窗口拍数，2 个 MXM（ragged 为 4 个）和 16 个 VXM 槽。有效 MAC 分母为 1024 × MXM 数 × 窗口拍数，逻辑运算量未知时留空。单元区间使用并集统计。逐单元拍数可按 name 关联[设备明细](fast_p8_results.csv)，本轮以实际生成的四份设备报告做一致性验证。

## 串行复测

原五组另做串行三模式实测。P9 Fast 1.376 秒，P10 Fast 1.208 秒，P10 Full 52.872 秒。相对 P9 提速 1.14×，相对 Full 43.78×。两次三模式实验的用例构成与并发度不同，不能把其中一个数值推广到任意模型。

首轮串行对照中，p7-run-recurrence-t1 与 p5-history-t32 变慢，另加双投影一起复测 7 轮。双投影中位数由 77.01 降至 75.61 毫秒，history T32 由 1146.10 降至 996.83 毫秒。recurrence T1 总耗时中位数由 55.79 升至 62.34 毫秒，其中执行段由 25.55 降至 23.40 毫秒，执行段以外的差值中位数由 30.24 升至 38.94 毫秒。各项分别取中位数。短任务应分别观察进程总耗时和执行段。

recurrence T1 再测 31 轮，总耗时中位数为 74.77 → 57.56 毫秒，执行段为 31.95 → 24.15 毫秒。P9 范围 52.40–100.93 毫秒，P10 范围 50.09–100.05 毫秒。两轮方向不同，不能保证短任务单次提速。此轮数据单列在 short 目录。

## 热点变化

[八组探针记录](fast_p10_profile.csv)中，baseline 对应 P9，candidate 对应 P10。下表为各执行段的毫秒数和真正跳过的整机拍数。MEM 和 C2C 已包含在提交阶段，拍初含 ICU 分发与忙闲观测。局部跳过的扫描不计入整机跳拍。

| 用例 | 提交 P9 → P10 | 其中 MEM | 其中 C2C | 拍初与分发 | 整机跳拍 |
|---|---:|---:|---:|---:|---:|
| GDN | 332 → 279 | 126 → 110 | 47 → 26 | 164 → 161 | 10229 → 10229 |
| Qwen3 D1 | 2146 → 1931 | 633 → 521 | 467 → 287 | 936 → 964 | 84540 → 98246 |
| Qwen3 P32 | 3708 → 2841 | 1352 → 807 | 523 → 286 | 1336 → 1175 | 83616 → 96280 |
| Qwen2.5 D1 | 4977 → 3895 | 1517 → 1065 | 1176 → 634 | 1828 → 1736 | 93726 → 100480 |

Qwen2.5 D1 提交段减少约 22%，其中 C2C 降低约 46%，MEM 降低约 30%。整机跳拍约占 1,902,377 个时钟的 5.28%，其中执行阶段跳拍 38,816 拍。余下仍有大量不可直接跳过的活跃拍。拍初分发改善小于传输，Qwen3 D1 在开启探针时分发反而变慢。后续优先细分队列唤醒与忙闲观测，评估无冲突的连续路由段能否提前生成到期事件。

## 补充校验

- CModel 直接编译运行 9 项，覆盖 common_barrier、dma_timing、stream_fabric、mem_array、native_mxm、native_vxm、quantizer_boundary、mem_vector_rotate、native_window。新增 NOP 跨 HOLD、RX 连续向量与背压、DMA 休眠与唤醒、SR 部分消费及混合读取、MEM Main/R1 尾拍测试。
- Runtime 定向 CTest 15/15。常驻请求隔离与错误恢复、LPU32 DMA 统计及净窗口预算测试、资源日历检查通过。模型状态表验证及生成通过。未更新模型部署状态。

## 复现

在 SOFTWARE 根目录运行。先保存 P9 的 Release 构建目录内 compiled_stage_file_runner 和 resident_stage_pair_runner，或保留相同目标的 P9 构建。夹具中的路径相对本仓库。P9 留存的这两个 Windows 可执行文件 SHA-256 分别是 `9a200a19979b60330c1a121ce6b84b3e819c66247786aaa8b77c69742814ad99` 和 `c1f2f1e0d9b8ebc5bb3d767e7135282f85654382743918ac32f629474c879bc4`。命令每次使用新的结果目录。

```powershell
$manifest = 'runtime/docs/fast_p8_cases.json'
$p9 = 'tmp/timing-p10/p9'
$p10 = 'out/dma29o/runtime'
$d = 'tmp/p10-repeat'
cmake --build out/dma29o --target compiled_stage_file_runner compiled_batch_file_runner resident_stage_pair_runner
python -B tools/benchmark_fast_regression.py --runtime $p9 --manifest $manifest --out "$d/full"
$base = @('--baseline',$p9,'--runtime',$p10,'--reference',"$d/full")
python -B tools/benchmark_fast_versions.py @base --manifest $manifest --out "$d/paired"
$cases = Get-Content $manifest -Raw | ConvertFrom-Json
$cases | Sort-Object -Descending -Property { (Get-Content "$d/full/$($_.name)/summary.json" -Raw | ConvertFrom-Json).full_ns } | ConvertTo-Json | Set-Content "$d/longest_first.json" -Encoding utf8
$cases[0..4] | ConvertTo-Json | Set-Content "$d/five.json" -Encoding utf8
($cases[0..4] + $cases[-3..-1]) | ConvertTo-Json | Set-Content "$d/eight.json" -Encoding utf8
python -B tools/benchmark_fast_versions.py @base --manifest "$d/longest_first.json" --out "$d/triple" --jobs 4 --rerun-full
python -B tools/benchmark_fast_versions.py @base --manifest "$d/five.json" --out "$d/five" --rerun-full
python -B tools/benchmark_fast_versions.py @base --manifest "$d/eight.json" --out "$d/profile" --profile-host
```

本机证据在 `results/timing_p10`。full 目录保留本轮 P9 两模式参考，paired 保留串行 Fast 比较，triple 保留并发三模式，five 是原五组串行三模式，profile 为另跑的八组剖析，recheck 为对双投影与首轮变慢项目的七次复测。各轮的 0/baseline 与 0/candidate 分别为 P9 和 P10，原始 summary.json、stats.json、运行日志、实际执行程序及 pre_execution 目录与该轮次对应。双投影详细流水在 trace/runtime.pipeline.csv。启动回归时必须使用相同的原始权重、输入和状态文件，生成物不随源码提交。
