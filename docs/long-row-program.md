# 长序列的行级编译与验证

行程序把一次 PyTorch 导入得到的计算图分成可独立装载的设备调用。分块单位是逻辑 token 行。MEM 的字宽、分片和地址由目标与后端决定。**只有无依赖的查询行能独立分块，非因果 Attention 每次都使用完整 K 和 V。**

## 支持范围

| 图 | 行间依赖 | 边界和约束 |
| --- | --- | --- |
| 打包的门控 FFN | 各 token 独立 | 输入、输出均为 BF16。保留权重量化块、K 归约和门控链已有的舍入位置。最后一块仅提交有效行。 |
| 投影型联合 Attention | 全局依赖 K/V，各头独立，O 横跨所有头 | 静态非因果 BSHD，包含 W8 投影、头归一化、多轴 RoPE、BF16 Q/K/V、FP32 归约、BF16 概率、PV 和 FP32 输出投影。每一条输出带必须拿到每一头的相应上下文。 |

两者都要求无跨请求持久状态。当前长 Attention 性能验收面向 MAX、FIFO、实验性 NVX2 与 BANKED DDR。LPU32 使用自己的目标与验证结果。遇到动态形状、未支持语义、资源不足或不合法的旧计划，按阶段查看编译器诊断。不能把行级执行用于近似局部注意力，也不能以补零的 key 改变 Softmax 分母。

## 各阶段的输入与输出

```text
torch.export → Kernel IR
  └─ 行程序识别与选择
       ├─ FFN 各行块
       └─ Q/K/V 投影 → 分头全长上下文 → 行内拼头 → O 投影
                  ↓
        共用 Kernel → Plan → Tensor → Stream → Schedule
                  ↓
        硬件资源检查 → 原生 ICU 镜像与真实物理输入
                  ↓
        单次调用或连接的 ModelSession → 校验依赖 → 组装输出
```

| 责任 | 主要实现 | 交付物及检查 |
| --- | --- | --- |
| 导入 | `ftlpu_frontend/pipeline.py` | PyTorch 和可信归档复用导入器。导出 Kernel、逻辑输入、来源与参数。模型夹具只创建输入、权重和参考。 |
| 候选与代价 | `row_tile_plan.hpp`、`RowTileProgram.inc`、`ProjectedRowProgram.inc` | 同一组目标参数。保留单字对照，按候选预算做真实 Plan 发射、独立重放和 ICU 发令检查。记录不可用的原因。 |
| 访问与活期 | `row_program.hpp`、`projected_attention_program.hpp`、`row_view.hpp`、`row_slots.hpp` | 检查生产者、源行距、目的偏移、逻辑头号、末次使用和覆盖范围。支持整行结果与选中输出行的依赖闭包。 |
| 片上流水 | `PanelQueryPipeline.inc`、`PanelColumnPairs.inc`、`PanelFifoPairing.inc`、`PhysicalResourceCalendar.hpp` | 物理端核对 MEM 行与 bank、ICU、SR 方向、FIFO、反馈、发令和传播时刻。任何无法证明的重叠保留原排程。 |
| 传输与链接 | `row_residency.hpp`、`RowSession.inc`、`planar_input_footprint.hpp` | 从真实镜像解出写区间。只有相同来源、字节、目标 ABI、布局和位置，且在交接点未被覆盖，才允许驻留。 |
| 文件执行 | `RowLaunch.inc`、`RowResults.inc`、`tools/row_device.py` | C++ 生成实际调用、组装并检查所有结果。驱动按已声明的顺序执行，留下流水、ICU、实发请求和计时。 |

外部逻辑槽位的字节预算约束中间张量与访问顺序。实际设备的 SRAM 容量另由物理规划检查。文件模式会保留各调用的结果和证据，磁盘占用可能高于槽位预算。当前 `direct_ddr=false`，跨包需要搬运的中间值要计费。

### 守住算术顺序

- QK 的独立完整波可以交替选择两套权重缓冲。后一个独立查询的 QK 与前一个查询的缩放和最大值归约可并发。PV 的各 K 段按原次序接续累加器。
- 归约可直接取得生产列的 FP32 结果。共享广播与私有数据条件成立时，两个独立乘法可以按同一采样时刻发令，各自保持原 BF16 转换。转置必须保留所需的实际读者与终端写入。
- 不同头需要分开的 Softmax 归约和状态。允许重排独立调用，禁止跨头合并归约。当前实现没有把同一查询的全局最大值改成运行最大值。
- 物理交接检查与代价估计分离。未知宏、动态页、隐式写入或缺少相同物理绑定时不能据此跳过输入。C2C 权重页仍受公共屏障和排空约束。保留地址与预取是不同机制。
- 在正反向权重通路独立的 NVX2 混合程序上，资源日历先保留已有接收通路。只有对应反向 SR 在整个程序都未被向量、激活、结果、MEM、映射或 SXM 使用，且同一发起拍能补齐全部目标队列，才追加通路。编译和运行时使用同一校验。旧的窄传输仍可重放。

### 解读成本

`--row-tile-trials` 限制额外编译候选数。预筛用的估计只用于排列候选。最终比较使用实际生成的镜像、有效计算工作量和传输估价。默认保留净计算利用率保护。FFN 和 Attention 共用以下规则。

1. 按实际物理字、镜像副本、尾块和量化分片记账。连接调用只扣除有物理证据的部分。按真实处理器编码器限制 C2C 可用通道数，低带宽时遵循运行时单通道限制。
2. 回传按 bank 分开，两个半球取较慢的一侧。每侧的最少批数取两项最大值，即同一 MEM 队列需要的 FIFO 轮次，以及所有队列的突发总数除以可用通道数后上取整。间隙、实际争用和 DDR 行冲突还可能增加用时。
3. 已知部署端有效服务率才指定 `--row-bandwidth-mbps`、`--row-ingress-mbps` 或 `--row-egress-mbps`。单位是十进制 MB/s。分方向的实测速率包含启动与同步代价，避免重复加价。覆盖参数只用于选型，不授权增加硬件通路。
4. Attention 选择记录中的周期以单头上下文为单位，计入交给 O 的结果。它不包含 Q/K/V/O 投影。FFN 末段输出就绪后的下载单列。所有候选价格和静态周期都不能代替执行流水。

## 使用公共入口

下列命令在 SOFTWARE 根目录执行。`$BUILD` 含编译器和 ICU 导出工具。`$OPT` 与 `$CC` 指向同目录中的 `ftlpu_opt` 和 `ftlpu-compile`。`$RANGES_BUILD` 指向独立加速构建的根目录，其下须有 `runtime/resident_stage_pair_runner` 和构建时生成的硬件头。两套工具在同一目录时可省略 `--package-build`。所用运行时工具会分别核对目标配置。不同配置分别构建，不能只替换目标 JSON。

已有可信 Attention 归档可用下列命令重放。FFN 不传 Attention 精度参数和 Attention 的会话存储预算。

```bash
python tools/export_hf.py --input-pt2 "$PT2" --backend-tool "$OPT" \
  --backend-pipeline ftlpu-row-program --target-config "$TARGET" \
  --sxm-architecture fifo --mxm-execution ws --icu-compression raw-macro \
  --attention-precision bf16_qkp --row-storage-bytes 1073741824 \
  --row-tile-trials 2 --output "$BUNDLE"
```

要从 H3 的权重和统一输入开始，仓库测试夹具可调用同一 `export_model` API。输入目录要有原始请求、对应的激活和来源文件。下例中 `$WEIGHTS` 指向 transformer 权重目录。

```bash
python compiler/tests/frontend_h3_video_attention_test.py \
  --weights "$WEIGHTS" --request "$REQUEST" --out "$RUN" \
  --opt "$OPT" --config "$TARGET" --row-storage-bytes 1073741824 --row-tile-trials 2
```

导出后先检查 `report.json`、`row_program.json`。Attention 还要检查 `row_program.json.d/program/program.json` 的调用、边和会话。**导出成功只代表编译通过。** 运行目录必须是新目录。

```bash
ulimit -s 65536
export FTLPU_SIM_MXM_THREADS=4
python tools/run_saved_hf_bundle.py --bundle "$BUNDLE" --device-build "$BUILD" \
  --package-build "$RANGES_BUILD" --target-config "$TARGET" \
  --package-trace off --output "$NUMERICAL"
```

日常数值对照用 `off`。每次调用仍校验输入摘要、驻留别名、传输计数、输出大小和拼接范围。没有流水时不产生利用率指标。数值误差另用下节的参考检查。正式验收请指定 `full` 和新的输出目录。

```bash
python tools/run_saved_hf_bundle.py --bundle "$BUNDLE" --device-build "$BUILD" \
  --package-build "$RANGES_BUILD" --target-config "$TARGET" \
  --package-trace full --output "$DEVICE"
```

本轮固定加速版的 CModel 为 `59823c2b`，配套运行时为 `5bac4e94`。适用 MAX FIFO32、NVX2、BANKED DDR。多次调用共享输入的 `@row-session-v1` 要求运行时支持该输入表。若固定程序只接受首图参数，用已核对的加速源码在独立目录合入该协议，先校验同包的输出、执行镜像及实际周期。保留共享程序和已有任务。启动脚本固定 FIFO 与 AUTO 权重布局，`--package-trace` 与 `--sim-mxm-threads` 优先于同名环境变量。为兼容原有验收命令，未明确指定模式时保留全追踪。

只有 `full` 可用完整归档。任务中断后，在相同命令中将 `--output` 指向新目录，追加 `--reuse-row-executions "$OLD_DEVICE"`。只使用可信的本地目录。工具会核对目标、工具、图、分块和选择范围，再用 C++ 重建每次物理请求。仅已完整记录的独立调用或整段驻留会话可以复用。运行日志、输入程序、执行镜像、实际流水和完整输出须通过摘要校验，并重新导出 ICU、重算时间窗。缺少完成标记时重新执行这一整段。若已记录的请求或证据不一致，命令会终止，以免混用基线。原目录保持只读。

`execution.json` 的 `new_device_launches` 和 `verified_archived_launches` 分别记录本次新启动和复核的次数。全部复用时 `device_execution` 为假。归档记录可以还原此前的设备周期，不代表这次又做了硬件仿真。数值验收仍要单独比对参考输出。

只验证首尾输出可追加 `--row-output-starts 0,14720`。这两个起点仅适用于本例的 14,896 行与 320 行输出条带。部分会话不能沿用原连接会话的驻留收益。C++ 会重新求所需的精确调用集合，输出为 `assembled/selected.bin`。完整模式输出 `assembled/output0.bin`。两者都要检查 `assembly.json` 和 `execution.json`，并对输出另做独立数值验证。

要分机执行，使用相同的程序、输入和同一套目标构建。只按已发出的任务交接权重与程序包。原生任务执行后才能推进其消费者。不要把 CPU 参考伪装成生产者结果。逐次重放可用 `--input-row-program`、`--row-call`、`--row-count` 与 `--row-results`。保留 `binding.json` 和 `row_launch.json`。会话以 `row_batch.json`、`row_session.json` 标记。完成后用 `--assemble-rows` 核对完整依赖与输出。

## 数值复核

运行结果会保留逻辑条带，因而可以分别检查投影、逐头上下文和最终输出。相同的 PyTorch 模型与输入也能直接生成两份 CPU 参考。下面沿用前面导出的 H3 夹具，此时 `BUNDLE="$RUN/bundle"`。

```bash
python compiler/tests/frontend_h3_video_attention_test.py \
  --weights "$WEIGHTS" --request "$REQUEST" --out "$CPU_NATIVE" \
  --native-reference --config "$TARGET"
python compiler/tests/frontend_h3_video_attention_test.py \
  --weights "$WEIGHTS" --request "$REQUEST" --out "$CPU_TORCH" --reference
python compiler/tests/frontend_projected_reference.py \
  --native "$CPU_NATIVE/native.json" --bundle "$BUNDLE" --device "$DEVICE"
python compiler/tests/frontend_projected_reference.py \
  --native "$CPU_NATIVE/native.json" --bundle "$BUNDLE" --device "$DEVICE" \
  --pytorch "$CPU_TORCH"
```

原生参考直接从 PyTorch 的量化权重、增益、位置和输入计算，整个归约轴都参与同一个 Softmax。它按硬件字宽记录 Q、K、V、各头上下文和 FP32 输出的指纹。参考计算可以分块，但生产程序只能使用编译器绑定的真实输入。检查时按图的逻辑行号和头号逐段比对，跨调用 K/V 不能截短。部分输出只检查其依赖闭包，结果的 `full` 字段为 `false`。

第一条比对要求原生输出逐位一致。第二条另外执行 H3 W8 的历史 PyTorch 阈值检查。逐元素容差为 `2e-5 + 0.008 × abs(reference)`，相对 L2 上限为 `0.001`，任何一项未满足都返回非零。两项结论分别记录。编译通过、历史运行复用和原生参考对齐，都不能替代 PyTorch 数值结论。

## 计时与验收

- `execution.json` 中的 `timing.input_to_output_ready` 以首个输入开始装载为起点，第一个程序到最后一个结果就绪之间的所有设备周期均计入。若单独启动多个进程，按已记录的设备时钟顺序拼接，包含中间程序的回读。另报最后一次 `diagnostic_readback`。不包含主机文件、编译和进程启动耗时。
- `compute_window` 按实际调用区间并集扣除有明确页等待且两类算术都空闲的周期。保留片上等待、未用槽位和传输重叠。独立条带汇总 `independent_stripes` 排除所有最终结果条带的诊断下载，不能用作整段分母。
- 按每个窗口内的实际 MXM Compute 槽拍、VXM 有效算术槽拍分别除以该类单元数和窗口拍数的乘积。排除 Bypass 和 NOP。有效 MAC 使用编译器给出的逻辑因子，排除填充。不要平均各次调用百分比。
- 保留 `runtime.pipeline.csv`、执行时加载的实际程序和各任务的 `runtime_icu_programs/index.csv`。复核原生参考与 PyTorch 参考要分列。命令导致额外执行、精度位置变化、丢失头或少算跨条带键，均不能验收。

### 定位长序列的瓶颈

`execution.json` 的 `stage_timing` 来自编译器声明的逻辑阶段与对应的实发流水。FFN 用 `ffn` 汇总。Attention 使用 `q`、`k`、`v`、`context` 和 `out`。部分查询只统计选择范围所需的调用。驻留会话的多次内部调用共用一条设备时间轴。

- 用各阶段的 `input_to_output_ready.cycles` 定位总时间大头。每阶段的贡献包含本阶段结果交给下游所需的回传，以及在最后一次输出就绪前已经发生的输出下载。各阶段相加等于全窗口，最后一次诊断回读只在全局 `diagnostic_readback` 列出。
- 逐阶段检查恒等式 `input_and_setup + output_transfers + pure_wait + compute_window.cycles = input_to_output_ready.cycles`。前两项来自调用外的实际时段。会话内子调用之间的回传计入本阶段且只计一次。统计不包含主机进程间的空闲墙钟时间。
- `fixed_work_bounds` 按每次启动的实发算术槽周期计算理论界限。分别以 MXM 数量和 VXM 槽数为分母向上取整，取两者较大值，再按阶段与全程序相加。`max_net_mxm` 是保留每次启动工作量与串行边界时的理论上限。未计依赖、发令、搬运和排空限制，不能当作实测或硬件通用上限。若目标高于该值，就要重新规划工作量或启动边界。
- `activity` 将净窗口分为只用 MXM、只用 VXM、两者同拍和无有效算术四类。`dma_in_flight` 是有首拍与就绪标记的预取在途区间并集，与算术可能重叠，不能再加到总周期。若 `unmarked_prefetch_records` 非零，在途统计只覆盖带标记的部分。判断预取有没有降低时延，应同时比较两窗和纯等页。
- 所有利用率均由本阶段的槽拍和实际分母计算。报告整层结果时重新汇总各阶段的分子与分母。保留独立对照的编译配置、运行器和绑定摘要。

## 用实发算术量检查目标

```bash
python -B tools/row_budget.py "$DEVICE/execution.json" --target-mxm-percent 85
```

`--target-mxm-percent` 是要检查的百分比。脚本从逐次启动的记录重新汇总两个窗口、各阶段、DMA 活动和算术下界，与原报告核对。它只分析已有记录，不发起仿真。输出中的利用率以 0 到 1 的比例表示。

- `allowed_cycles` 将固定的 MXM 有效槽拍换算为达到目标时允许的最长计时窗口，向下取整。`full_cycles_to_recover` 和 `net_cycles_to_recover` 给出两种窗口各自要省的拍数。`full_mxm_no_pure_wait` 只扣纯等页，仍然包含装载和交接。
- `min_vxm_slots_to_eliminate_net` 给出在现有串行启动边界下达到目标至少要减少的 VXM 有效算术槽拍。先给每次启动留足 MXM 所需的最少拍数，把同次 VXM 填入这些拍，再优先把剩余预算用在可填满 VXM 的拍上。每次最后一拍的未用槽不能借给其他调用。脚本忽略全部端口、传播和依赖约束，所以零只表示算术量允许，不能保证达到目标。
- `min_vxm_slots_with_overhead_fixed` 还固定装载、交接和纯等页开销。`null` 表示只考虑 MXM 工作量与保留的开销，目标已不可达。两项估算都要求 MXM 工作量和启动边界保持不变。它们不授权跳过算术或更改精度。
- 分阶段结果用本阶段的计数。`whole_net_mxm_if_only_this_stage_ideal` 单独回答一个整段问题。若这一阶段达到其算术下界，其他阶段耗时不动，整段的净 MXM 利用率最多能到多少。

## 快速检查

```bash
ctest --test-dir "$BUILD" -R 'row_tile_plan_test|panel_query_plan_test|projected_row_program_test|panel_fifo_pairing_test|row_stripe_io_test|row_residency_test|ftlpu_physical_resource_calendar_test|weight_ddr_layout_test' --output-on-failure
python -B compiler/tests/frontend_row_program_test.py --opt "$OPT" --target-config "$TARGET"
python -B -m unittest discover -s tools/tests -p 'test_row*.py'
```

S320 继续承担快速回归。长序列还要分别检查完整键轴、最后非整字、跨阶段逻辑行距、物理地址重放、目标开关、低内存预算、数值和端到端计时。不能由某一个头或部分查询的通过推断全图已通过。
