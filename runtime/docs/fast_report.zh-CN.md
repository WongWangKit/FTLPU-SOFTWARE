# FTLPU Fast 时序仿真开发报告

**P0–P10 · CModel 与 Software · LPU32 实测**

Fast 用于回答两个问题。一段已编译的设备程序从开始装载到输出就绪需要多少拍？在这段时间内，哪些硬件单元处于忙碌状态，又有多少槽位真正执行计算？

**结论**　在同一套 40 组静态程序上，Fast 与 Full 的设备报告完全一致。四任务并发回归中，Full 累计耗时 1,888.211 秒，P10 Fast 为 35.098 秒，按累计进程时间计算约快 **53.80 倍**。单独串行复测原五组，结果为 **43.78 倍**。加速发生在运行仿真的主机上，LPU 执行相同指令所需的周期保持不变。

### 按任务选择模式

| 要做的工作 | 建议入口 | 使用结果 |
|---|---|---|
| 比较固定形状下的排程、分块或分页方案 | Fast | 比较总拍数、外存等待、忙闲拍和有效利用率 |
| 快速筛选大量编译产物 | Fast 预检后批量执行 | 按相同计时窗口排序，再用 Full 复核入选方案 |
| 检查数值、误差、KV 或递归状态 | Full | 保存输出与状态，与正确参考逐项核对 |
| 定位某一拍的端口或流水问题 | Full 开启详细流水 | 对照实际 ICU 程序、时间轴与冲突位置 |
| 执行路径由计算结果决定 | 使用支持该任务的 Full 路径 | 单独验证路由、索引、专家选择和状态更新 |

### 适用结论

判断依据是编译后实际执行的指令、绑定和控制流。静态子图通常可以直接预检。某个模型的一个层通过，并不能证明所有层、形状、精度或目标配置都适用。Fast 也不能提供下一步 Decode 所需的真实 KV。

本报告对应 [CModel 48b587c](https://github.com/WongWangKit/FTLPU-CMODEL/commit/48b587c02885d637de635a9ce1605a42933e8bfa) 和 [Software 0231b08](https://github.com/WongWangKit/FTLPU-SOFTWARE/commit/0231b08018027a54b56207e9653a155ed1dc49be)。第 01–05 节讲时序原理与计数，第 06–09 节提供命令和验证方法，第 10 节分析瓶颈，第 11–14 节列出实测结果。

## 01　Fast 保留哪些行为

Full 是默认模式。它计算实际张量值，并可按需记录详细流水。仅关闭流水时，所有逐拍计算与数值写回仍然执行。Fast 进一步把部分计算替换为到期事件，并省去无观察结果的重复求值。

### 三种配置的区别

| 行为 | Full 加流水 | Full 在线统计 | Fast 在线统计 |
|---|---|---|---|
| 实际编译镜像、链接、iMEM 装载 | 保留 | 保留 | 保留 |
| 取指、队列准入、发射、屏障与排空 | 保留 | 保留 | 保留时序和约束 |
| MEM、SR、DMA、C2C、DDR 通路 | 实际传输 | 实际传输 | 保留传输、冲突与等待 |
| MXM、VXM 算术与特殊函数 | 数值计算 | 数值计算 | 计算完成事件、标签、握手 |
| 状态换入、换出与回读 | 数值与时序 | 数值与时序 | 保留相应时序 |
| 张量、KV、递归状态文件 | 可导出 | 可导出 | 不导出 |
| 完整流水 CSV、逐拍调试 | 可用 | 未开启 | 不支持 |
| 周期与各单元忙闲统计 | 可从流水复核 | 在线计数 | 在线计数 |

### 为什么仍要提供输入

Fast 仍需读取程序、输入清单、绑定、必要的权重文件和初始状态。它要知道数据从哪里来、何时到达、哪个端口能消费。SR 数据段保留有效位、向量标签、字节和来源。固定延迟计算可只传递占位载荷，传输与同步所需的信息仍必须真实有效。

### Fast 能发现哪些问题

未就绪的权重、错误标签、传输来源不匹配、同一队列重叠发令、端口写冲突和未排空的边界仍会触发相应检查。Fast 无法判断舍入、饱和、溢出、NaN、权重精度或最终张量是否正确。Full 产出数值后，仍需与参考结果比较才能完成数值验收。

## 02　从程序镜像到设备报告

### Software 负责组织任务

正式编译链沿用 Kernel → Plan → Tensor → Stream → Schedule → 校验 → Command → 编码。Fast 不改编译策略和排程。在已有镜像上比较两种模式时，直接复用同一个 `.ftlpu` 程序或 `.ftlpum` 模型包、相同的输入及状态。

1. [统一命令行](../../tools/run_model_tests.py)根据文件后缀选择运行器。`--sim-mode` 控制模式，`--stats-json` 指定在线报告。
2. 运行器和 runtime 调用 [require_fast_compatible](../include/ftlpu/software/runtime/fast_compatibility.hpp)。预检目标、原生队列、分页子块和重链接来源。包内可执行程序也要逐项检查。
3. [ModelSession](../src/runtime/model_session.cpp)建立输入、权重和状态绑定，安排实际装载及设备调用。[CModelRuntime](../src/runtime/cmodel_runtime.cpp)驱动程序执行，记录实际链接和执行前的 ICU 镜像。
4. [统计输出](../tests/runtime/simulation_options.hpp)核对完整计时窗口和槽位计数，按模式写出统计及允许的文件。运行器遇到不兼容任务会报错，不会自动切回 Full。

### CModel 负责硬件行为

整机从 [C2cDmaSystem::tick](https://github.com/WongWangKit/FTLPU-CMODEL/blob/48b587c02885d637de635a9ce1605a42933e8bfa/include/ftlpu/system/c2c_dma_system.hpp) 进入 [TspSliceSystem::tick](https://github.com/WongWangKit/FTLPU-CMODEL/blob/48b587c02885d637de635a9ce1605a42933e8bfa/include/ftlpu/system/tsp_slice_system.hpp)。装载器与 DDR 分别推进。ICU 按队列分发，整机在发令后观察各单元占用。计算单元读取当前拍可见的数据，MEM、SXM 和 C2C 按规则提交，SR 在时钟边界统一切换，DMA 完成通知与屏障按原顺序生效。

### 哪些时间可以跳过

假设当前拍为 100，某队列下一次发令在 112，DDR 在 108 返回数据，另一个单元在 105 写回。即使这条队列能等 12 拍，整机也必须先处理 105 的事件。若其余单元无法证明中间没有可见动作，整机继续按拍执行，只有已确认空闲的单元可以减少求值。

这个例子说明了两种加速来源。整机在安全区间内一次推进多拍。其他时间则缩减每拍需要处理的数据结构和单元数量。两者都必须计入设备已经经过的物理时间。

## 03　如何用事件代替重复计算

### MXM 矩阵计算

从 [NMX2 矩阵核心](https://github.com/WongWangKit/FTLPU-CMODEL/blob/48b587c02885d637de635a9ce1605a42933e8bfa/include/ftlpu/mxm/native_core.hpp)的真实发射时刻出发，根据行间隔、点积与加法级数、列位置和返回路径，登记各列结果应到达累加器的时间。保留权重缓冲填充与切换、输入就绪、标签、累加器初始化、bank 冲突和最终排空。Fast 省去逐通道反量化、乘加和部分和数值传播。

P9 进一步将权重输入表示为有效通道掩码。打包 FP4、INT8 和 BF16 直通需要的输入字节不同，仍按各自格式检查。命令在环形缓冲中传播，原位保留下一拍还需执行的波，维持同拍读取和写入顺序。

### VXM 向量计算

[NVX1 原生运算链](https://github.com/WongWangKit/FTLPU-CMODEL/blob/48b587c02885d637de635a9ce1605a42933e8bfa/include/ftlpu/vxm/native_tile.hpp)在载入时解码物理计算级。满足发令条件后，将本级向量完成事件写入按硬件最大延迟建立的环形表。先确认输出端能否接收，再使用拍初就绪的输入、反馈与累加器状态，最后发布到期结果。Fast 省去逐通道算术和特殊函数求值。

例如，FP32 数据仍通过相同流对完成两次握手。某一字节流未到时不能提前消费另一侧。旁路也占用传输资源，但不计为有效算术槽。执行冻结期间不能把上一拍的计算脉冲再次计数。

### MEM、SR 与 SXM

| 部件 | 减少的主机工作 | 必须保留的边界 |
|---|---|---|
| [MEM 存储阵列](https://github.com/WongWangKit/FTLPU-CMODEL/blob/48b587c02885d637de635a9ce1605a42933e8bfa/include/ftlpu/mem/mem_array.hpp) | 只遍历活跃 bank，旋转普通流水的寄存器起点，批量提交同拍返回段 | 对角地址、三拍中继、端口竞争、最后一段在途响应 |
| [SR 流寄存器](https://github.com/WongWangKit/FTLPU-CMODEL/blob/48b587c02885d637de635a9ce1605a42933e8bfa/include/ftlpu/core/stream_events.hpp) | 复用已校验路由，完整段共享字节与标签，需要时再展开通道 | 逐跳可见性、广播、部分消费、来源、重复写入冲突 |
| SXM 数据变换 | 空闲时累计本地时钟，减少空流水求值 | 转置与重排的真实发令间隔、读写端口和排空 |

普通 MEM 读保留采样拍。RegisteredR1 配置的响应仍在下一拍返回。即使此时 SRAM 已空闲，最后一段在途响应也要交付，不能随空闲处理一起跳过。

## 04　队列唤醒、外存和安全跳拍

### ICU 如何决定下一次工作

[ICU](https://github.com/WongWangKit/FTLPU-CMODEL/blob/48b587c02885d637de635a9ce1605a42933e8bfa/include/ftlpu/system/icu.hpp) 对已经准入的重复指令按批展开地址和发令点，仍在原定拍发令。同一队列不允许交错执行不同指令。多个队列同拍到期时，保持原物理优先级。未确认取指返回、同步通知或控制动作时，沿用逐拍判断。

- **MEM 队列**按可运行位图查找。64 槽时间表索引候选唤醒项，到期时还需核对绝对时钟，避免长间隔误唤醒。可写访问、广播、停钟或退出执行窗口前补齐时钟。
- **MXM 与 VXM 队列**记录本地下一事件的最早时间。计算暂停时，相应本地时间也冻结。长 NOP 只有在取指前沿不变、控制与通知允许时才能合并。
- **独立推进**允许一侧 MEM 或另一单元工作时，空闲的 SXM、VXM 和量化器累计各自的空拍。下一次接收命令或求值前补齐时钟。负责观察忙闲的逻辑仍能看到真实边界。

### 外存传输为什么不能直接折成固定延迟

| 环节 | Fast 的处理 |
|---|---|
| C2C 接收 | 环形缓冲保留整条向量，依次向各 tile 交付。下一条向量可以重叠，但不能越过 FIFO 准入、反压或同步通知 |
| [DMA](https://github.com/WongWangKit/FTLPU-CMODEL/blob/48b587c02885d637de635a9ce1605a42933e8bfa/include/ftlpu/c2c/dma_axi.hpp) | 待处理请求和缓冲全部排空时减少端口扫描。描述符、发送数据、DDR 返回或追踪要求会唤醒求值 |
| [DDR](https://github.com/WongWangKit/FTLPU-CMODEL/blob/48b587c02885d637de635a9ce1605a42933e8bfa/include/ftlpu/c2c/ddr4.hpp) | 以已排定的命令和返回为边界，保留 bank 时序、仲裁、带宽相位、刷新和响应顺序 |
| 屏障与页切换 | 保留装载、就绪、所有权和最后一个 tile 的提交条件。与计算重叠的等待不能直接从总时间删除 |

### 整机只能跳过所有相关模块共同允许的区间

装载期不能跨过镜像提交、DDR 返回或调用方的时间上限。执行期必须满足数据通路和外存排空、队列能证明无动作等条件。未知事件、活动传输和外部逐拍工作会缩小或取消跳拍区间。批量处理不会把未来的硬件写回提前到当前拍。

## 05　如何读懂周期与利用率

### 两个窗口回答不同问题

**含外存窗口 `wall`** 从首个输入开始装载到末次输出就绪。包含输入、权重、程序装载、等待、段间交接及必要的状态写出。末次纯诊断回读 `diagnostic_readback` 单列。估算整段设备时延时，使用 `wall.cycles` 除以设备时钟频率。

**净窗口 `net`** 先取设备实际调用区间的并集，再扣除明确等待外存页且 MXM、VXM 都没有有效运算的周期。重叠传输、片上搬运和调度空泡保留。不能简单用 wall 减去全部 DDR 或 DMA 时间。

### 同一拍只计一次

每个资源独立维护左闭右开的忙碌区间并集。例如同一单元的两段工作为 `[10,16)` 和 `[14,19)`，合并为 `[10,19)`，忙碌 9 拍，连续区间数为 1。不同单元可同时忙碌，不能把多单元忙拍相加当作整机周期。

| 字段或指标 | 读法 |
|---|---|
| `units.<单元>.busy` | 该资源在总窗口内的忙碌拍数。忙碌率为 busy ÷ wall.cycles |
| `idle` 与 `intervals` | 空闲拍数等于总拍数减 busy。intervals 为连续忙碌区间数 |
| `wall.mxm` 和 `net.mxm` | MXM Compute 有效槽拍 ÷（启用的 MXM 数 × 对应窗口拍数） |
| `wall.vxm` 和 `net.vxm` | VXM 有效算术槽拍 ÷（VXM 槽数 × 对应窗口拍数） |
| `useful_mac` | 逻辑 MAC 数 ÷（每个 MXM 每拍峰值 MAC × MXM 数 × 窗口拍数） |

### 用双投影核算一次

总窗口为 **5,346 拍**，500 MHz 下为 **10.692 微秒**。其中输入 257 拍，设备调用 5,089 拍。程序启动的 2,698 拍已含在调用内。扣掉 123 拍空闲等页后，净窗口为 **4,966 拍**。末次诊断回读 255 拍另列。

西侧 `MXM.W0` 忙 1,332 拍、闲 4,014 拍，其中 Compute 忙 768 拍。两侧有效槽拍合计 1,536，因此含外存利用率为 1,536 ÷ (2 × 5,346) = **14.37%**，净利用率为 **15.47%**。装载与排空会占用单元，不一定产生有效乘加。

下表为同一次运行的西侧资源，斜线前后分别为忙拍与闲拍。两者之和均为 5,346。

| MXM.W0 | MXM.W0.Compute | MEM.W | SR.W | DMA.W | SXM.W |
|---:|---:|---:|---:|---:|---:|
| 1,332 / 4,014 | 768 / 4,578 | 2,165 / 3,181 | 2,259 / 3,087 | 885 / 4,461 | 0 / 5,346 |

## 06　用同一份程序跑 Fast 和 Full

在 Windows x64 的 MSVC 开发者 PowerShell 中，进入 SOFTWARE 根目录。准备 Ninja、CMake、Python、相邻的 FTLPU-CMODEL 及与目标匹配的程序、权重、输入和状态。本节仅构建仿真运行器。需要生成新程序时，先用正式编译链生成镜像。

### 构建与基准匹配的 Release 运行器

```powershell
$cfg = @('-DCMAKE_BUILD_TYPE=Release', '-DFTLPU_BUILD_COMPILER=OFF',
         '-DFTLPU_CMODEL_DIR=../FTLPU-CMODEL',
         '-DFTLPU_HARDWARE_CONFIG=../FTLPU-CMODEL/config/ftlpu-lpu32.json',
         '-DFTLPU_DETAILED_DMA=ON', '-DFTLPU_DDR_TIMING=BANKED',
         '-DFTLPU_EXPERIMENTAL_VXM_COLUMNS=OFF')
cmake -S . -B out/dma29o -G Ninja @cfg
$targets = @('compiled_stage_file_runner', 'resident_stage_pair_runner',
             'compiled_batch_file_runner')
cmake --build out/dma29o --target @targets
```

### 预检、仿真与核对

下面使用本机双投影夹具。仓库不附带生成的权重和程序。换用自己的镜像时，替换文件路径并换一个新的输出目录。逻辑 MAC 数应按实际图计算，未知时去掉 `--logical-macs` 及其值。

```powershell
$ErrorActionPreference='Stop'
$case = 'results/timing_p01/fixtures/pair'
$job = @('simulate', '--build-dir', 'out/dma29o',
         '--program', "$case/task0.ftlpu")
python -B tools/run_model_tests.py @job --check-fast
if ($LASTEXITCODE) { throw 'Fast precheck failed' }
$run = @('--inputs', "$case/inputs.txt", '--logical-macs', '1572864',
         '--output-root', 'tmp/fast-report-demo')
python -B tools/run_model_tests.py @job @run --sim-mode fast
if ($LASTEXITCODE) { throw 'Fast failed' }
python -B tools/run_model_tests.py @job @run --sim-mode full
if ($LASTEXITCODE) { throw 'Full failed' }
$s = Get-Content tmp/fast-report-demo/fast/stats.json -Raw | ConvertFrom-Json
$s.wall
$s.units.'MXM.W0'
```

本次复跑预检返回 `compatible=true`。`fast/stats.json` 和 `full/stats.json` 均为 5,346 拍。Fast 应同时满足 `mode=fast`、`numerical_validation=false` 和 `trace=false`。利用率字段保存小数，显示百分比时乘 100。`host` 记录主机分段耗时，不能当成设备周期。

## 07　批量任务、常驻进程与开发接口

### 按输入选择入口

| 任务 | 推荐方式 | 使用要点 |
|---|---|---|
| 单程序或模型包 | `run_model_tests.py simulate` | `--program` 接收 .ftlpu 或 .ftlpum。独立 Decode 用 `--kv-prefix` 传入已有 KV |
| 原生单程序 | `compiled_stage_file_runner` | 选项放在位置参数之前。`--check-fast FILE` 可单独预检 |
| 模型包 | `resident_stage_pair_runner` | 选项后接 `--package MODEL INPUTS OUT`。包预检可用单程序运行器的 `--check-fast --package FILE` |
| 批请求、分段 | `compiled_batch_file_runner` 或单程序运行器的 `--batch` | KV 链和 DDR 交接需要 trace 占位时填 `-`。保留各段报告 |
| Python 调用 | [run_fx_device.py](../../tools/run_fx_device.py) 的 `run_device` | 设置 `sim_mode="fast"` 返回统计字典。默认 Full 返回 ABI 输出文件列表 |

原生接口使用 `--sim-mode fast --stats-json PATH`。可选 `--logical-macs N` 和 `--profile-host`。先创建输出目录，以下命令沿用上一节的 `$case`。

```powershell
$runner = 'out/dma29o/runtime/compiled_stage_file_runner.exe'
$env:FTLPU_FILE_RUNNER_MODEL_SESSION = '1'
$dir = 'tmp/fast-native-pair'
New-Item -ItemType Directory $dir -ErrorAction Stop
$argsPair = @('--logical-macs', '1572864', "$case/task0.ftlpu", "$case/inputs.txt")
& $runner --sim-mode fast --stats-json "$dir/fast.json" @argsPair "$dir/fast"
if ($LASTEXITCODE) { throw 'Fast failed' }
& $runner --sim-mode full --stats-json "$dir/full.json" @argsPair `
  "$dir/full" "$dir/runtime.pipeline.csv"
if ($LASTEXITCODE) { throw 'Full failed' }
```

命令行的 `cycles=5089` 统计设备调用。整段请读 JSON 中的 `wall.cycles=5346`。Full 的最后一个参数启用详细流水，测速时省略。`*.runtime.ftlpu` 和 `*.pre_execution` 可用于核对实际程序。

DDR 交接的前段报告后缀为 `.producer.json`。多包的前序报告追加 `.stageN.json`，最后一段使用指定路径。分段的利用率不能直接平均。要算整段结果，须保留实际时间轴、区间并集和重叠等待。

### 短任务可用常驻模式

启动 `compiled_stage_file_runner --serve`。收到 `READY 1` 后，每行发送一组以制表符分开的参数。每次指定独立输出前缀、统计文件和所需 KV。仅在收到 `OK` 后取结果。`OK fast 1` 表示复用了已清空的同模式 SR 缓冲，0 表示新分配。`ERROR` 时查看 stderr，丢弃这次的部分产物。关闭标准输入结束服务。

设备共享只读拓扑。每次重建硬件状态、时钟和队列，重新加载程序与张量。失败请求使用过的资源直接销毁，不继承上次状态，也不缓存结果。[常驻示例](fast_resident.zh-CN.md)给出了 Python 调用方法。

## 08　哪些模型和子图可以使用

**先看路径能否在计算前确定，再看编译镜像和绑定能否通过检查。** 只要发令、访存、路由和等待与被省去的数值无关，静态图就有机会复用这一套时序仿真。模型名称、算子清单或固定输入形状都不能单独保证兼容。

### 本次 40 组覆盖范围

使用 [38 个程序和 2 个模型包](fast_p8_cases.json)。其中含同一张图的不同编译版本。沿用现有 ABI，表中输出表示 Full 的逻辑结果。P32 指长度 32 的 Prefill，D1 到 D3 指随后各步 Decode。

| 类型 | 形状、精度与状态 |
|---|---|
| 双投影 | BF16 [32,64] → [32,256] → [32,128]，INT8 权重，32×32 块，FP32 scale，无状态 |
| 非整齐矩阵乘、SwiGLU | 单行 1024 → 265。FFN 双路 288 → 960，下投影 960 → 289。BF16 输入、INT8 权重、FP32 输出，无状态 |
| GDN、历史与递归子图 | 双头 GDN 为 T32，Q/K/V 和输出 BF16 [32,64]，门控 FP32 [32,2]，递归状态 FP32 [64,32]。另测 T1/T32 子图 |
| 分块与小层 | split-K、重复编译的程序、小 Qwen3 P32 和 D1–D3。合成单层 D1 为 W8A16，宽 128，读 P32 后的 BF16 K/V，各 [64,1,128] |
| 较大单层 | Qwen3 0.6B 宽 1024 的 P32、D1，Qwen2.5 1.5B 宽 1536 的 D1。W8A16，D1 使用 P32 后的 KV |

### 预检边界与失败处理

- **支持的基线**覆盖 raw Macro MEM/SXM、NMX2、NVX1 和配套传输。预检检查目标配置、ABI、原生镜像和队列，也检查包内惰性加载的程序。通过后仍须实际运行，才能发现缺文件、绑定问题和执行期端口冲突。
- **需保留数值**的任务包括动态 MoE、TopK 路由、设备数据索引和依赖主机算子的路径。依赖数值的 LUT 端口冲突也超出保证范围。遇到拒绝应核对原因，改用能支持该任务的 Full 入口。不要沿用失败目录里的旧结果。
- **已接入但验证有限**的路径包括静态行表 attention、旧 packed FP4 专用入口、跨多包 DDR 和 Python FX 的 Fast 分支。NVX2 需单独配套实验配置。激活量化只验证了 CModel 时序接口。尚未验证完整多层模型或 RTL 对拍。

## 09　怎样验证一致性和复现回归

### 设备结果按字段精确比对

同一程序与绑定先核验镜像摘要。比较 Full、Fast 的两个窗口、调用、装载、等页、状态换出、回读、有效槽拍和利用率。逐个核对每侧 MXM 及 Compute、MEM、SXM、SR、DMA，整体 VXM 和每个运算槽的 busy、idle、intervals。DDR 等待体现在时序里，未单列控制器忙闲率。模式、输出能力、主机耗时按各自含义检查。

**40/40 通过**，合计 7,276,421 拍，净窗口 6,963,181 拍。447 个实际链接及执行前镜像一致。另从双投影详细流水独立重建统计。P9 Full 和 P10 Full 的 94 个二进制结果及状态逐字节一致。此项检查只适用于两版 Full。

[补充测试](fast_transfer_events.zh-CN.md)覆盖 9 项 CModel 定向测试和 15 项 runtime CTest，包括末拍返回、反压、跨 HOLD、部分消费和常驻隔离。[P8 补测](fast_compatibility.zh-CN.md)还覆盖 P32 接三步 Decode、双请求批处理和两类 DDR 交接，未计入 40 组。

### 用现有镜像复跑

以下命令在 SOFTWARE 根目录运行。先按清单准备相同版本的程序、输入、权重和 KV。第一段只需要当前构建。第二段沿用本机 P9 的两个归档运行器和本轮保存的参考。更换环境时按 [P10 复现步骤](fast_transfer_events.zh-CN.md)核对运行器摘要、生成参考并按耗时排序。

```powershell
$runtime = 'out/dma29o/runtime'
$list = 'runtime/docs/fast_p8_cases.json'
python -B tools/benchmark_fast_regression.py --runtime $runtime `
  --manifest $list --out tmp/fast-repeat-current
```

```powershell
$base = @('--baseline', 'tmp/timing-p10/p9', '--runtime', $runtime,
          '--reference', 'results/timing_p10/full')
python -B tools/benchmark_fast_versions.py @base --manifest $list `
  --jobs 1 --out tmp/fast-repeat-paired
python -B tools/benchmark_fast_versions.py @base --jobs 4 --rerun-full `
  --manifest results/timing_p10/longest_first.json --out tmp/fast-repeat-triple
```

本机 `results/timing_p10` 下，`full` 为 P9 参考，`paired` 为串行，`triple` 为并发，`five` 为五组串行，`profile` 为探针。各目录保留 summary、统计、实际程序与 pre_execution 镜像。双投影流水在 `trace/runtime.pipeline.csv`。生成物和归档构建不随源码分发。

## 10　性能瓶颈如何变化

### 关掉流水能省多少时间

P0/P1 把主机开销拆为准备、执行、写结果和 CSV 等部分。五组中只关详细流水，非整齐矩阵乘从 5.424 秒变为 5.449 秒，慢 0.45%。FFN 从 13.757 秒降到 12.539 秒，节省 8.86%。两者是该轮的两个极端。原因是即使没有 CSV，原来的 Full 仍会逐拍构造路由、计算、搬运、提交并检查硬件状态。

P2 省去计算单元内部的数值工作，五组合计达到 2.36 倍。后续收益主要来自减少求值次数和每次求值的工作量。典型例子是 GDN 的 MXM 有效槽拍为零。继续优化矩阵乘算术不会改善这部分，避开空单元扫描却可以节约时间。

### P10 的收益落在哪里

下表来自独立开启 `--profile-host` 的 [8 组剖析](fast_p10_profile.csv)。每格为 P9 → P10，耗时单位为毫秒。MEM 和 C2C 已包含在提交中，不能再与提交相加。

| 用例 | 提交 | 其中 MEM | 其中 C2C | 拍初与分发 | 整机跳过拍数 |
|---|---:|---:|---:|---:|---:|
| GDN | 332 → 279 | 126 → 110 | 47 → 26 | 164 → 161 | 10,229 → 10,229 |
| Qwen3 D1 | 2,146 → 1,931 | 633 → 521 | 467 → 287 | 936 → 964 | 84,540 → 98,246 |
| Qwen3 P32 | 3,708 → 2,841 | 1,352 → 807 | 523 → 286 | 1,336 → 1,175 | 83,616 → 96,280 |
| Qwen2.5 D1 | 4,977 → 3,895 | 1,517 → 1,065 | 1,176 → 634 | 1,828 → 1,736 | 93,726 → 100,480 |

Qwen2.5 D1 执行从 11,249 降到 9,989 毫秒。提交段耗时下降约 22%，其中 MEM 降约 30%，C2C 降约 46%。整机跳过 100,480 拍，占探针记录的 1,902,377 拍的 **5.28%**。该分母含 171 拍诊断回读。大量收益发生在仍须推进的活跃拍上。

### 还有哪些优化空间

1. 分开测量队列唤醒、取指、同步通知和忙闲观测。Qwen3 D1 的分发探针本轮有所增加，需要多轮定位。
2. 为连续且可证明无冲突的路由预排交付事件，在首次发生反压、部分消费或路由变化时恢复逐拍判断。
3. 短任务分别统计常驻请求、冷启动和文件处理。优先减少装载准备成本，持续检查失败恢复和请求间隔离。

## 11　附录 A · 分阶段实测

以同一阶段的 Full 耗时除以 Fast 耗时。以下为原五组累计秒数，详细流水关闭。各阶段的机器负载、启动方式和采样轮次不同，不能把相邻两行之差全部归因于代码变化。点击阶段名称可查当时的测试方法与限制。

| 阶段 | 主要变化 | Full 秒 | Fast 秒 | 加速 |
|---|---|---:|---:|---:|
| [P0/P1](online_performance.zh-CN.md) | 分段计时与在线计数，保留数值 | — | — | 未启用 Fast |
| [P2](fast_timing.zh-CN.md) | MXM、VXM 固定延迟事件 | 50.188 | 21.296 | 2.36× |
| [P3](fast_events.zh-CN.md) | MEM、SR、DDR、DMA 事件和安全跳拍 | 40.023 | 5.568 | 7.19× |
| [P4](fast_dispatch.zh-CN.md) | MXM 时序和 ICU 分发，扩大执行期跳拍 | 47.373 | 3.462 | 13.68× |
| [P5](fast_chains.zh-CN.md) | VXM 整链事件、ICU 跨队列调度 | 45.852 | 1.939 | 23.65× |
| [P6](fast_performance.zh-CN.md) | VXM 握手、MEM 流水、队列休眠与批处理 | 48.769 | 1.537 | 31.72× |
| [P7 独立](fast_resident.zh-CN.md) | 减少初始化、文件读取和空队列扫描 | 44.307 | 1.412 | 31.37× |
| [P7 常驻](fast_resident.zh-CN.md) | 复用进程、只读拓扑和清空的缓冲 | 43.561 | 1.252 | 34.81× |
| [P8](fast_compatibility.zh-CN.md) | 静态兼容性预检、统一入口 | 50.329 | 1.331 | 37.81× |
| [P9](fast_optimizations.zh-CN.md) | 权重掩码、环形流水和活跃路径 | 47.436 | 1.324 | 35.83× |
| [P10](fast_transfer_events.zh-CN.md) | 连续传输批处理、事件唤醒与独立跳拍 | 52.872 | 1.208 | **43.78×** |

### 如何解读三个实验范围

- **常驻请求**在 P7 单独测试。双投影由独立启动的 16.22× 提升到常驻的 21.77×，五组常驻合计 34.81×。这组数据不能作为 P10 常驻的测量值。
- **扩展回归**从 P8 开始。40 组 Full 共 1,567.449 秒，Fast 共 40.328 秒，为 38.87×。P9 另做同轮 Fast 对照，P8 为 32.023 秒，P9 为 29.127 秒，快 1.099×。
- **P10 串行对照**中，40 组 P9 Fast 为 32.000 秒，P10 Fast 为 28.573 秒，快 1.120×，节省 10.71%。38 组加快。各例交替先启动 P9 或 P10，首轮每个版本各执行一次。

涉及性能选择时优先使用同一轮、同一清单和同样并发度的数据。下一节分别列出独立进程串行五组与四任务并发四十组。

## 12　附录 B · 五组串行与设备利用率

### P10 原五组独立进程实测

Windows x64，MSVC Release，LPU32，500 MHz，mem-buffered SXM，详细 DMA，BANKED DDR，外存峰值 51.2 GB/s，关闭 NVX2。每组各模式单独启动。自进程创建至退出，包含文件准备、装载、执行与结果写出。Full 写数值，Fast 写统计及实际程序。排除导入、编译、单独预检和离线比较。关闭详细流水与主机探针。

| 用例 | P9 Fast 秒 | P10 Fast 秒 | P10 Full 秒 | 较 P9 | 较 Full |
|---|---:|---:|---:|---:|---:|
| 双投影 | 0.113 | 0.107 | 1.687 | 1.05× | 15.72× |
| 非整齐矩阵乘 | 0.108 | 0.089 | 3.742 | 1.22× | 42.20× |
| FFN | 0.224 | 0.204 | 9.106 | 1.10× | 44.71× |
| 合成 Decode | 0.282 | 0.243 | 11.518 | 1.16× | 47.44× |
| GDN | 0.647 | 0.565 | 26.819 | 1.15× | 47.44× |
| **合计** | 1.376 | 1.208 | 52.872 | 1.14× | 43.78× |

### 两个窗口下的设备统计

每格先列含外存，再列净窗口。利用率单位为百分比。非整齐矩阵乘启用 4 个 MXM，其他为 2 个。每个 MXM 峰值为 1,024 MAC/拍。各例均为 16 个 VXM 槽。缺少逻辑 MAC 的项留空，不以零代替。

| 用例 | 总拍 / 净拍 | MXM % | VXM % | 有效 MAC % |
|---|---:|---:|---:|---:|
| 双投影 | 5,346 / 4,966 | 14.3659 / 15.4652 | 0.0000 / 0.0000 | 14.3659 / 15.4652 |
| 非整齐矩阵乘 | 12,628 / 10,380 | 0.5702 / 0.6936 | 0.0000 / 0.0000 | 0.5246 / 0.6382 |
| FFN | 44,709 / 34,950 | 0.9394 / 1.2017 | 0.0503 / 0.0644 | 0.9069 / 1.1601 |
| 合成 Decode | 80,174 / 70,779 | 0.4490 / 0.5086 | 0.2877 / 0.3258 | 0.1300 / 0.1473 |
| GDN | 124,492 / 115,725 | 0.0000 / 0.0000 | 1.5037 / 1.6176 | — |
| Qwen3 D1 | 1,015,682 / 991,495 | 0.9641 / 0.9876 | 0.1835 / 0.1880 | 0.7626 / 0.7812 |
| Qwen3 P32 | 1,291,894 / 1,266,094 | 19.1818 / 19.5726 | 0.5226 / 0.5333 | 19.1818 / 19.5726 |
| Qwen2.5 D1 | 1,902,206 / 1,876,807 | 1.2844 / 1.3018 | 0.0712 / 0.0722 | 1.2037 / 1.2200 |

[完整设备与耗时表](fast_p10_results.csv)含原始纳秒、槽拍、诊断回读和空闲等页拍。可按 name 关联[同一程序的逐单元明细](fast_p8_results.csv)。本次按 P10 实际运行报告复核，历史的主机耗时不参与 P10 比较。

## 13　附录 C · 四十组加速比（1–20）

四个任务同时运行，每个任务依次执行 P9 Fast、P10 Fast、P10 Full。表中 P9 和 P10 均指 Fast。加速比用对应基线的未舍入耗时除以 P10 Fast 耗时。低于 1 表示该例较基线慢。编号按[清单](fast_p8_cases.json)排列。

| 用例 | 总拍数 | P9 秒 | P10 秒 | Full 秒 | 较 P9 | 较 Full |
|---|---:|---:|---:|---:|---:|---:|
| pair | 5,346 | 0.078 | 0.079 | 1.647 | 0.98× | 20.79× |
| ragged | 12,628 | 0.100 | 0.095 | 3.882 | 1.05× | 41.07× |
| ffn | 44,709 | 0.224 | 0.193 | 8.592 | 1.16× | 44.46× |
| decode | 80,174 | 0.327 | 0.250 | 11.683 | 1.31× | 46.78× |
| gdn | 124,492 | 0.754 | 0.681 | 33.854 | 1.11× | 49.71× |
| dma-p7-operator-split-k | 29,723 | 0.198 | 0.175 | 7.453 | 1.13× | 42.47× |
| p7-run-recurrence-t1 | 5,797 | 0.069 | 0.056 | 1.151 | 1.24× | 20.69× |
| p7-run-history-t1 | 31,560 | 0.193 | 0.188 | 4.947 | 1.02× | 26.26× |
| p7-run-history-t32 | 201,207 | 1.429 | 1.197 | 55.585 | 1.19× | 46.43× |
| dma-p7-dma-p7-bound-fresh | 201,207 | 1.429 | 1.291 | 70.291 | 1.11× | 54.47× |
| dma-p6-operator-split-k | 29,723 | 0.182 | 0.175 | 7.413 | 1.04× | 42.47× |
| dma29-p4-dma29-p4-nk1 | 16,614 | 0.097 | 0.107 | 3.398 | 0.90× | 31.62× |
| dma-p5-operator-split-k | 33,118 | 0.192 | 0.178 | 7.482 | 1.08× | 42.05× |
| dma-p6-operator-ffn | 44,709 | 0.241 | 0.193 | 8.687 | 1.24× | 44.95× |
| p5-recurrence-t1 | 6,199 | 0.069 | 0.062 | 1.225 | 1.11× | 19.78× |
| dma-p5-operator-ffn | 47,740 | 0.275 | 0.225 | 9.065 | 1.22× | 40.24× |
| dma29-p4-coverage-split-k | 38,569 | 0.235 | 0.182 | 8.143 | 1.29× | 44.70× |
| dma29-p4-coverage-ffn | 53,303 | 0.279 | 0.232 | 9.512 | 1.21× | 41.05× |
| p5-history-t1 | 41,229 | 0.197 | 0.186 | 5.662 | 1.06× | 30.37× |
| p5-recurrence-t32 | 145,176 | 0.774 | 0.686 | 35.281 | 1.13× | 51.43× |

### 短程序的波动

本轮并发时双投影相对 Full 为 20.79×，串行五组中为 15.72×。首轮串行中 p7-run-recurrence-t1 和 p5-history-t32 较 P9 变慢。前者再测 7 轮的中位数为 55.79 → 62.34 毫秒，另测 31 轮为 74.77 → 57.56 毫秒。启动和系统负载会影响短任务，补测结果未替换首轮数据。

## 14　附录 C · 四十组加速比（21–40）

本页沿用上一页的测量方法。P32 和 D1 的单层结果包含外存装载。四任务并发时还有测试构建负载，实际耗时会随主机和调度变化。

| 用例 | 总拍数 | P9 秒 | P10 秒 | Full 秒 | 较 P9 | 较 Full |
|---|---:|---:|---:|---:|---:|---:|
| p5-history-t32 | 231,087 | 1.147 | 1.043 | 56.365 | 1.10× | 54.02× |
| dma-p5-dma-p5-bound | 231,087 | 1.486 | 1.181 | 66.332 | 1.26× | 56.15× |
| p7-run-chain-prefill | 119,483 | 0.517 | 0.448 | 23.431 | 1.15× | 52.33× |
| p7-run-chain-decode2 | 80,174 | 0.304 | 0.247 | 11.781 | 1.23× | 47.68× |
| p7-run-chain-decode3 | 80,238 | 0.312 | 0.276 | 11.276 | 1.13× | 40.89× |
| p6-chain-prefill | 122,412 | 0.534 | 0.484 | 25.061 | 1.10× | 51.75× |
| p5-chain-prefill | 123,885 | 0.548 | 0.476 | 23.961 | 1.15× | 50.38× |
| dma29-p4-chain-prefill | 124,597 | 0.564 | 0.448 | 25.665 | 1.26× | 57.29× |
| p6-chain-decode1 | 83,555 | 0.319 | 0.239 | 11.965 | 1.33× | 49.97× |
| p6-chain-decode2 | 83,555 | 0.325 | 0.259 | 12.335 | 1.25× | 47.59× |
| p6-chain-decode3 | 83,783 | 0.306 | 0.276 | 11.991 | 1.11× | 43.44× |
| p5-chain-decode1 | 83,873 | 0.332 | 0.281 | 11.459 | 1.18× | 40.74× |
| p5-chain-decode2 | 84,362 | 0.378 | 0.302 | 11.894 | 1.25× | 39.40× |
| p5-chain-decode3 | 84,362 | 0.382 | 0.329 | 11.990 | 1.16× | 36.43× |
| dma29-p4-chain-decode1 | 85,550 | 0.379 | 0.331 | 14.499 | 1.15× | 43.87× |
| dma29-p4-chain-decode2 | 85,628 | 0.397 | 0.322 | 14.838 | 1.23× | 46.12× |
| dma29-p4-chain-decode3 | 85,785 | 0.361 | 0.304 | 14.324 | 1.19× | 47.08× |
| p7-run-q3full-decode1 | 1,015,682 | 4.828 | 4.245 | 266.737 | 1.14× | 62.83× |
| p7-run-q3full-cache32 | 1,291,894 | 7.881 | 7.341 | 464.369 | 1.07× | 63.25× |
| p7-run-q25-decode | 1,902,206 | 10.663 | 9.833 | 502.984 | 1.08× | 51.15× |
| **全部 40 组** | **7,276,421** | **39.301** | **35.098** | **1,888.211** | **1.12×** | **53.80×** |

### 累计加速比怎样计算

**1,888.210541 ÷ 35.098274 = 53.80×**。分子和分母分别是 40 个 Full 进程和 40 个 Fast 进程的耗时之和。这个值会给长任务更高权重，不能用它推算四个任务并行跑完整批的实际等待时间。单例相对 Full 的结果为 **19.78× 到 63.25×**。

原始记录见 [P10 逐例数据](fast_p10_results.csv)、[主机探针](fast_p10_profile.csv)和[回归脚本](../../tools/benchmark_fast_versions.py)。
