# Fast 静态时序仿真与 P8 回归

Fast 适合**已编译且执行路径固定**的程序。Full 仍为默认模式。先检查镜像，再提交带输入和持久状态的仿真。Fast 不提供数值结果、状态文件、详细流水或模型正确性验收。需要这些产物时使用 Full。此前 P0 至 P7 的报告记录各阶段行为，当前接口以本文为准。

## 入口

在 SOFTWARE 根目录使用同一套编译目标和 Release runner。以下示例使用已有的双投影程序。相对路径按调用进程的工作目录解析。

```powershell
$program = 'results/timing_p01/fixtures/pair/task0.ftlpu'
$inputs = 'results/timing_p01/fixtures/pair/inputs.txt'
python tools/run_model_tests.py simulate --build-dir out/dma29o --program $program --check-fast
python tools/run_model_tests.py simulate --build-dir out/dma29o --program $program --inputs $inputs --sim-mode fast --logical-macs 1572864 --output-root tmp/example
python tools/run_model_tests.py simulate --build-dir out/dma29o --program $program --inputs $inputs --sim-mode full --logical-macs 1572864 --output-root tmp/example
```

- `simulate` 自动选择 .ftlpu 或 .ftlpum 的入口，生成模式子目录和 stats.json。独立 Decode 通过 `--kv-prefix` 提供既有的 KV 状态前缀。数值验收命令 `run` 仍要求 Full。PyTorch API `tools/run_fx_device.py::run_device(..., sim_mode="fast")` 保留统一导入、编译与 ICU 导出，返回统计字典。默认 Full 返回 ABI 输出文件列表。
- 原生 runner 在位置参数前使用 `--sim-mode full|fast --stats-json PATH`。可选 `--profile-host`、`--logical-macs N`。指定统计时整机按 ModelSession 统计。单阶段、批请求、KV 链、DDR 交接、双程序驻留和模型包均使用相同字段。编译后的批请求使用 `compiled_batch_file_runner`，模型包使用 `resident_stage_pair_runner --sim-mode fast --stats-json PATH --package MODEL INPUTS OUT`。多包交接前几段追加 .stageN.json，最后一段使用 PATH。分段数字不能代替跨段统一窗口。
- `compiled_stage_file_runner` 保留单次、`--batch` 与[常驻服务](fast_resident.zh-CN.md)。KV 链与 DDR 交接的 trace 占位参数在 Fast 下填 `-`。DDR 交接的前段报告追加 .producer.json。每条常驻请求独立传入模式与统计路径。静态行表 attention 和直接 packed FP4 投影测试入口也接入相同选项，端到端验证范围见下文。
- 使用 `compiled_stage_file_runner --check-fast FILE` 或 `--check-fast --package FILE` 只读取镜像。兼容时输出 JSON，拒绝时返回非零并输出原因。运行时自动调用 [require_fast_compatible](../include/ftlpu/software/runtime/fast_compatibility.hpp)，检查目标 ABI、硬件配置、原生镜像、分页子块、普通队列、传输队列、重链接源与路由事件。模型包逐个检查可执行文件，包括惰性加载镜像。拒绝动态 Routing、TopK、设备索引和需要主机算子的路径。静态预检无法验证输入文件、外部索引绑定、执行期端口冲突或运行中才出现的数据依赖。运行失败时不得复用旧报告，无 Full 自动回退。
- 硬件执行仍走真实 raw-macro MEM/SXM、NMX2、NVX1、ICU、SR、DDR/C2C、DMA 和屏障。NVX2 仅适用于显式启用且目标配套的实验配置。激活量化时序在 CModel 接口验证，Software 尚无对应队列编码。未加入模型专用计算、调整 FU 延迟、改变容量或新增指令格式。动态 MoE、数据相关 LUT 端口共享、数值异常检查与快照不属于 Fast 验收范围。

[P10 传输事件与独立空闲时钟](fast_transfer_events.zh-CN.md)记录 40 组 P9、P10、Full 三模式验收和复测方法。

[P9 性能剖析与回归](fast_optimizations.zh-CN.md)记录同一批静态程序在两版 Fast 上的执行耗时和剩余热点。

## Full 加速版与连续模型包

与包含原生 MXM 分组执行的 CModel 配套时，先用相同硬件 JSON、DDR 和实验开关重新构建 runtime。默认 Full 仍会计算数值。`FTLPU_SIM_MXM_THREADS=4` 在主机上并行推进独立阵列。`FTLPU_PACKAGE_TRACE=off` 保留数值输出，`full` 额外导出实际 ICU 和流水。使用 `--stats-json` 时只采集在线指标，详细追踪请另跑一次，省略该选项。

一次 `--package` 可连续传入多组三元参数。下面假设两个相容包的输入清单已包含既有交接引用。每次运行使用新的输出目录。

```bash
ulimit -s 65536
export FTLPU_SIM_MXM_THREADS=4 FTLPU_PACKAGE_TRACE=off
for mode in full fast; do
  mkdir "$mode"
  "$runner" --sim-mode "$mode" --stats-json "$mode/stats.json" --package \
    "$a/model.ftlpum" "$a/launch.txt" "$mode/first" \
    "$b/model.ftlpum" "$b/launch.txt" "$mode/second"
done
```

`SessionReport::configure` 在首包加载前启用在线统计。后续包继续使用该 `ModelSession` 和同一块设备，按包重置计数并保留有效的 DDR 或 SRAM 交接。回归用 H3-Image S320 的 12 个顺序包验证每一段的 Full 和 Fast 设备统计。多包调用不接受单一的 `--logical-macs`，模型数值仍须从 Full 输出独立核验。

对 `Fp16MxmActivationPlanar`，直接上传和回读使用目标字宽、逻辑行步长及绑定半球。`weight_page_builder_test` 以 C2C 打包位置为独立对照，覆盖 32 和 320 字节字宽、西侧单独绑定和非单位步长。LPU32 的分布式 AXI 镜像必须匹配编译时 SRAM 深度。

## P8 实测

基线为 SOFTWARE 6ba7ba4 与 CMODEL 641f35b 上的本次工作树。Windows x64、MSVC Release、LPU32、500 MHz、mem-buffered SXM、详细 DMA 开、NVX2 关。40 份不同 SHA-256 的设备产物包括 38 个程序和 2 个包，部分来自相同图的不同编译版本。历史库存按目标和输入筛选，13 份旧镜像解码失败，未计为通过。候选中选择小图、KV 不同窗口、完整单层和编译版本组合，未穷举所有历史产物。没有重新部署完整多层模型。

**40/40 一致**。7,276,421 拍，447 个实际链接及执行前镜像逐文件相同。对比完整设备报告，包括各单元 busy、idle、连续区间数、墙钟与净窗口利用率、外存等待、装载、回读。按整拍区间并集统计，同一资源同拍只算一次。各单元利用率为 busy 除以窗口周期。非整齐矩阵乘启用 4 个 MXM，其余启用 2 个，均有 16 个 VXM 运算槽。具体包括每个 MXM 及其 Compute，东西两侧的 MEM、SXM、SR、DMA，整体 VXM 和各运算槽。DDR 等待归入外存时序，未单列 DDR 控制器忙闲计数。

独立进程每例每模式各一次，先 Fast 再 Full，关闭两者的详细流水。包括进程启动、输入准备、执行、输出和退出，排除预检子进程、编译及离线比较。分组并行运行，以下为各请求耗时相加，受主机负载影响。Full 1567.449 秒，Fast 40.328 秒，合计 **38.87×**，单例 9.63× 至 47.47×。增加动态绑定拒绝和前移目标检查后，最终 runner 复跑全部 40 份 Fast，与双跑报告和镜像逐项相同。另复跑五组 Full 与 Fast，合计 50.329 / 1.331 秒，37.81×。五组 Full 输出、状态和设备镜像与既有基准逐字节相同，双投影另用详细 CSV 复核在线统计。

表中利用率单位为百分比，先列含外存再列净窗口。含外存从首个输入装载到末次输出就绪。净窗口取调用区间并集，扣除无 MXM、VXM 运算的等页拍。有效 MAC 分母为 1024 × 实际 MXM 数 × 窗口周期，未提供逻辑 MAC 的图留空。诊断回读单列在[逐例计数与耗时](fast_p8_results.csv)。

| 用例 | 含外存 / 净拍数 | MXM % | VXM % | 有效 MAC % | Full / Fast 秒 | 加速 |
|---|---:|---:|---:|---:|---:|---:|
| pair | 5346 / 4966 | 14.3659 / 15.4652 | 0.0000 / 0.0000 | 14.3659 / 15.4652 | 1.288 / 0.078 | 16.59× |
| ragged | 12628 / 10380 | 0.5702 / 0.6936 | 0.0000 / 0.0000 | 0.5246 / 0.6382 | 3.044 / 0.086 | 35.45× |
| ffn | 44709 / 34950 | 0.9394 / 1.2017 | 0.0503 / 0.0644 | 0.9069 / 1.1601 | 8.161 / 0.233 | 35.05× |
| decode | 80174 / 70779 | 0.4490 / 0.5086 | 0.2877 / 0.3258 | 0.1300 / 0.1473 | 11.194 / 0.303 | 36.98× |
| gdn | 124492 / 115725 | 0.0000 / 0.0000 | 1.5037 / 1.6176 | — / — | 24.968 / 0.671 | 37.24× |
| p7-run-q3full-decode1 | 1015682 / 991495 | 0.9641 / 0.9876 | 0.1835 / 0.1880 | 0.7626 / 0.7812 | 190.465 / 4.754 | 40.06× |
| p7-run-q3full-cache32 | 1291894 / 1266094 | 19.1818 / 19.5726 | 0.5226 / 0.5333 | 19.1818 / 19.5726 | 388.849 / 8.191 | 47.47× |
| p7-run-q25-decode | 1902206 / 1876807 | 1.2844 / 1.3018 | 0.0712 / 0.0722 | 1.2037 / 1.2200 | 443.967 / 12.158 | 36.52× |

- [原五组](online_performance.zh-CN.md)覆盖双投影、非整齐矩阵乘、SwiGLU、合成 Qwen3 Decode 和 GDN。扩展用例包括 BF16 输入、INT8 权重的 8224→65 split-K，Qwen3 小层 P32 及 D1 至 D3，Qwen3 0.6B 单层宽 1024 的 P32/D1，Qwen2.5 1.5B 单层宽 1536 的 D1。两种大层均为 W8A16，Decode 载入 P32 后的 K/V。递归和带历史状态的子图覆盖 T1、T32，BF16 激活与 FP32 递归状态，保留原有状态 ABI。
- 另测单进程 P32 加三步 Decode 共 359886 拍，双请求批处理 11242 拍，递归及带历史状态的两组 DDR 交接逐段一致。以上未重复计入 40 例。常驻服务通过混合模式、错误恢复和输入隔离测试。Runtime 定向 CTest 15/15。静态行表 attention、旧 packed FP4 专用 runner、跨多包 DDR、PyTorch 新增 Fast 分支未做端到端实测。旧 FP4 fixture 在 emitPackedFp4Page 即拒绝生成镜像。未运行 RTL 对拍。
- [回归清单](fast_p8_cases.json)保留工作区内原始程序路径、摘要、输入清单和必要的 KV 前缀。MAC 分子按逻辑图形状或原始夹具的形状记录补充，Qwen 计算口径见 [compare_lpu32_dma.py](../../tools/compare_lpu32_dma.py)。复跑需要本地原始夹具，输入、权重和二进制不随仓库提交。原始报告位于 results/timing_p8 下的 graphs、kv、decoder 和 dense，含每例 full、fast、summary.json 及实际 ICU 镜像。

```powershell
cmake --build out/dma29o --target compiled_stage_file_runner compiled_batch_file_runner resident_stage_pair_runner
python -B tools/benchmark_fast_regression.py --runtime out/dma29o/runtime --manifest runtime/docs/fast_p8_cases.json --out tmp/p8-repeat
python -B tools/tests/test_fast_resident.py --runner out/dma29o/runtime/compiled_stage_file_runner.exe --reference results/timing_p7 --out tmp/p8-resident
```
