# MiniMax H3 第 0 层 Attention 的带宽感知分页

2026-12-26 在 Andromeda 用同一个 CModel 运行器做了四组对照。**从首次输入装载到 O 输出就绪，三页同步用 312,842 拍，带宽感知策略用 268,490 拍，减少 14.18%。** 权重页和计算量保持不变。按实测，优先在此配置上使用 `--projection-paging bandwidth`。默认路径和旧 Plan 仍可复现原有的 85.12% 静态 MXM。

[实际流水图](../../results/minimax_h3_fl2va_lpu_max/attention_nvx2_s320/frontend/latest/cmodel/paging-1226/output/pipeline.html) · [实际 ICU 索引](../../results/minimax_h3_fl2va_lpu_max/attention_nvx2_s320/frontend/latest/cmodel/paging-1226/output/task0/runtime_icu_programs/index.csv) · [逐页账目](../../results/minimax_h3_fl2va_lpu_max/attention_nvx2_s320/frontend/latest/cmodel/paging-1226/output/pages.json) · [分段数值](../../results/minimax_h3_fl2va_lpu_max/attention_nvx2_s320/frontend/latest/cmodel/paging-1226/output/comparison.json)

## 范围和口径

- 重放此前由 PyTorch 前端导出、绑定实际权重的 Kernel，SHA-256 前缀 `a40579ead386`。本次从该绑定图重新规划并生成程序，没有重新捕获前端。覆盖 DiT 第 0 层 Q/K/V 投影、头归一化、多轴 RoPE、QK、Softmax、PV 至 O 投影，无持久状态。未覆盖 FFN、完整层、整模型生成或其他序列长度。
- S320 含文本 32、音频 32、视频 256。56 头，每头 128 维。输入为合成 BF16 隐状态 [320,5376] 和 FP32 位置 [320,3]。官方权重按块 W8A16，FP32 归约和 O 累加，保留 BF16 旋转与概率舍入点。输出 FP32 [320,5376]。138 份物理输入的顺序和摘要逐份相同。
- LPU-MAX FIFO，NVX2，WS，raw-macro，双缓冲，PAGE_HOLD，分 bank DDR 时序，1 GHz，1,200 GB/s 峰值，读延迟 100 拍，DMA FIFO 深度 32。四组均为单任务 CModel，host_operations 为 0。K570 连接超时，换用此前授权的 Andromeda。下表均为模拟硬件周期，不使用服务器墙钟时间推导加速比。
- 总窗为 [0, 输出就绪)，初装 18,694 拍。净窗为 [18,694, 输出就绪) 扣除明确标记等页且 MXM、VXM 都没有有效运算的周期。计算重叠、片上交接、调度空泡和尾部 19 拍保留。回读发生在输出就绪后，单列。
- 每行均实测 525,568 个 MXM Compute 槽拍、280,120 个非 Bypass VXM 槽拍和 50,793,021,440 个逻辑 MAC。按 4 个 MXM、16 个 VXM 运算列及各自行数计，逐拍核对实际流水与运行时链接的 ICU。逻辑 MAC 分母为 4 × 320 × 320 × 窗口拍数。

## 同条件实测

| 策略 | 停点 | 静态拍 | 静态 MXM | QKV 等页 | O 等页 | 纯等页 | 总拍 | 诊断回读 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [三页同步](../../results/minimax_h3_fl2va_lpu_max/attention_nvx2_s320/frontend/latest/cmodel/paging-1226/control/summary.json) | 24 | 154,361 | 85.120% | 113,343 | 26,425 | 139,768 | 312,842 | 23,869 |
| [两页共享，尾页独立](../../results/minimax_h3_fl2va_lpu_max/attention_nvx2_s320/frontend/latest/cmodel/paging-1226/pair/summary.json) | 42 | 158,463 | 82.917% | 86,473 | 26,445 | 112,918 | 290,094 | 23,432 |
| [逐页，保留首对](../../results/minimax_h3_fl2va_lpu_max/attention_nvx2_s320/frontend/latest/cmodel/paging-1226/separate/summary.json) | 59 | 160,079 | 82.079% | 69,065 | 26,673 | 95,738 | 274,530 | 23,698 |
| [逐页并拆开 O 后两对](../../results/minimax_h3_fl2va_lpu_max/attention_nvx2_s320/frontend/latest/cmodel/paging-1226/output/summary.json) | 61 | 160,192 | 82.022% | 69,065 | 20,520 | 89,585 | **268,490** | 23,587 |

| 停点 | 总拍 | 总 MXM | 总 VXM | 总有效 MAC | 净拍 | 净 MXM | 净 VXM | 净有效 MAC |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 312,842 | 41.999% | 5.596% | 39.639% | 154,380 | 85.109% | 11.341% | 80.325% |
| 42 | 290,094 | 45.293% | 6.035% | 42.747% | 158,482 | 82.907% | 11.047% | 78.246% |
| 59 | 274,530 | 47.861% | 6.377% | 45.170% | 160,098 | 82.070% | 10.935% | 77.457% |
| 61 | 268,490 | **48.937%** | 6.521% | 46.187% | 160,211 | 82.012% | 10.928% | 77.402% |

四组输出与运行前冻结的原生 FP32 参考、历史设备输出均逐位一致，1,720,320 项无非有限值，输出 SHA-256 为 `9be110ae6aa3b4f6c976ae491e07d4deb024f91fc00e4061c21be0411ecc5afb`。对 PyTorch W8 的相对 L2 为 0.02686%，仍有 30,322 项超出原阈值（atol 2e-5，rtol 0.008）。相对原始 BF16 权重参考的 L2 为 4.31218%。看板保留在数值验证阶段。

## 收益来自哪里

权重仍为 64 页、1,024 个物理分段、167,731,200 字节。实际 DMA、接收或提交活动与算术同时发生的拍数从 25,368 增至 66,299。与算术同拍提交的字节从 27,604,080 增至 72,139,216。提前发出 DMA 后可能在 FIFO 等接收资源，因此不能把从发令到传完的整段都视为总线忙拍。未改变 DDR 的峰值和时序。

- 18 个 Q/K/V 输出带原本各有 3 个 K 分片，必须等三页一起就绪。带宽策略保留首组前两页共享，其余 17 组分别等到消费前放行。QKV 等页减少 44,278 拍。
- 后两对 O 投影各自保留独立停点，右页可提前接收的时长由 9、10 拍增至 3,614、3,929 拍。相对 59 停点版多出 113 拍净开销，少等 6,153 拍，总拍再少 6,040。前两对保留原有的 NVX2、FIFO 和上下文转置依赖。
- 对比三页同步，纯等页减少 50,183 拍，净开销增加 5,831 拍，合计节约 44,352 拍。旧版分段时长加 100 拍预热的预测为 270,819 拍，实测比预测再少 2,329 拍。预测只用于排序。

**剩余差距。** 纯等页占 33.37%，距 85,000 拍还差 4,585 拍，距总拍 260,000 还差 8,490 拍。在当前净窗和装载开销下，后者要求等页不超过 81,095 拍。下一步优先查 QKV 的首、中 K 分片，仍分别等 30,327 和 25,266 拍。单次最长等待是 O 首对 64/65 的 9,061 拍。可验证的假设是调整前序头归一化、旋转与 PV 的反向 SR 占用次序，为 O 权重提前腾出完整的接收通道。必须重做 MEM、SR、ICU、ACC 和页边界检查，以同输入的总拍下降、原生输出不变作为准入条件。

## 实现与重放

[规划器](../../compiler/src/Dialect/Kernel/Transforms/LogicalKernelGraphToSchedule.cpp) 只在目标与投影图满足条件时记录允许的策略。[调度器](../../compiler/src/Dialect/Schedule/Transforms/PairedPageIngress.inc) 根据绑定字节、两侧条带、bank、活期、流和实际发令证明候选合法，再用[传输时间和可重叠窗口](../../compiler/src/Dialect/Schedule/Transforms/ProjectionTripleIngress.inc)比较。证明不足时保留已有路径，不修改页租约检查和硬件。默认及旧 Plan 保留三页同步。显式 `bandwidth-local` 只尝试尾页独立，`bandwidth` 还评估中页及符合条件的 O 投影。

本地实验归档保存各组原始任务、实际流水、执行镜像、实际 ICU 和数值。SOFTWARE 为 18902af 加工作区增量，运行器基于服务器已有 SOFTWARE 1e67f6d 和 CModel 005569e 同步相关运行时、DDR 增量。见[同步清单](../../results/minimax_h3_fl2va_lpu_max/attention_nvx2_s320/frontend/latest/cmodel/paging-1226/sources.sha256)和[构建记录](../../results/minimax_h3_fl2va_lpu_max/attention_nvx2_s320/frontend/latest/cmodel/paging-1226/build.log)。运行器 SHA 前缀 `030c69204490`。

| 目录 | Plan 重放工具 | 包 SHA 前缀 | 任务 SHA 前缀 | 仿真秒数 |
|---|---|---|---|---:|
| control | 最终版重放旧 Plan | b1d89b5a2bf5 | 8409bac27da7 | 4238.5 |
| pair | 最终版 bandwidth-local | 077e5eff312f | ade341bd6d30 | 4321.4 |
| separate | 中间版 9aabbe4e1e8a | ee1aab051083 | 22e5513cb01a | 4335.1 |
| output | 最终版 c0136a024f47 | ff1452e78fbc | 840787ae3575 | 4305.8 |

前三组先用冻结编译器生成程序再用表列工具重放，任务、模型包和物理输入逐字节相同。59 停点版用于拆分收益分析，未增加独立模型入口。服务器同时运行多份仿真，单次墙钟时间不能用来推断硬件时延。

### 用集成版复现

以下命令从官方权重和已记录的两个输入开始。设置环境变量 FTLPU_BUILD、H3_WEIGHTS、H3_INPUTS 和 H3_OUTPUT，分别指向构建目录、官方 transformer 目录、输入目录和未使用的输出目录。输入目录包含 positions.f32 和 hidden.bf16，测试会检查摘要。编译器和运行器都使用 CModel 的 config/ftlpu-max-fifo32.json，CMake 设置 FTLPU_DDR_TIMING=BANKED，并启用 FTLPU_EXPERIMENTAL_VXM_COLUMNS、FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL、FTLPU_EXPERIMENTAL_VXM_FP32_IO 和 FTLPU_EXPERIMENTAL_PAGE_HOLD。默认 MAX 仍使用深度 16。历史数字只对应深度 32 的实验配置。

```powershell
$build = (Resolve-Path $env:FTLPU_BUILD).Path
$target = (Resolve-Path '../FTLPU-CMODEL/config/ftlpu-max-fifo32.json').Path
$cc = "$build/compiler/ftlpu-compile.exe"
$root = [IO.Path]::GetFullPath($env:H3_OUTPUT)
python -B compiler/tests/frontend_h3_attention_test.py --build-dir $build --weights $env:H3_WEIGHTS --inputs $env:H3_INPUTS --target-config $target --out $root
$base = @('--input-stage','kernel','--input',"$root/bundle/bound.kernel.mlir",'--target-config',$target,'--icu-compression','raw-macro','--sxm-architecture','fifo','--mxm-execution','ws','--require-resolved-handoffs')
$dir = New-Item -ItemType Directory -Path "$root/bandwidth"
Push-Location $dir
try {
    & $cc @base --projection-paging bandwidth --emit-plan --output plan.mlir
    & $cc @base --input-plan plan.mlir --emit-device-tasks --verify-icu-issues --device-task-inputs inputs.txt --output tasks.json
    & "$build/runtime/ftlpu_icu_program_export.exe" task0.ftlpu icu
    & "$build/runtime/nvx2_overlap_test.exe" task0.ftlpu
} finally { Pop-Location }
python -B compiler/tests/projected_attention_paging_test.py --compile $cc --input "$root/bundle/bound.kernel.mlir" --plan "$dir/plan.mlir" --legacy-plan "$root/device/plan.mlir" --target-config $target
python -B compiler/tests/h3_shared_page_test.py $dir --page-hold --require-qkv-pattern 1+1+1 --require-output-split
```

服务器复跑时，在私有输入目录核对 138 份物理输入和模型包摘要，按原有输入顺序生成服务器本地路径清单。在带宽感知程序目录使用对应构建的 resident_stage_pair_runner。编译器输出的输入清单可能包含本机绝对路径。

```bash
umask 077
ulimit -s 65536
run=$(mktemp -d)
FTLPU_SESSION_PROGRESS=1 FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=fifo FTLPU_WEIGHT_DDR_LAYOUT=AUTO \
  "$FTLPU_BUILD/runtime/resident_stage_pair_runner" --package model.ftlpum inputs.txt "$run"
```

### 归档验证范围

已核对 8 项 CModel 与运行时 CTest、Macro 域及 HOLD 代价单测。最终版拒绝 5 份错误或冲突的 Plan，静态审计拒绝 139 个分页、508 个头部和 147 个输出错误变体。Triton 原生设备用例要求 32 lanes，本次 MAX 目标跳过。未验证 LPU32 和其他模型的性能变化。


### 与 83ff10b 集成后的复核

MAX FIFO32 新工具重新捕获 PyTorch 图，并独立编译 Kernel 和重放 Plan。新图保留四个投影的显式 rhs_block_size=320。旧 Plan 仍搭配原绑定图重放。两套图的模型包、任务镜像和 138 份物理输入分别与历史对照相同。下表按四颗 MXM 的实际编译指令统计，未加入外存等待。

|策略|权重页|停点|静态周期|有效 Compute 槽拍|静态 MXM|任务 SHA-256 前缀|
|---|---:|---:|---:|---:|---:|---|
|默认|64|24|154,361|525,568|85.11995%|8409bac27da7|
|bandwidth|64|61|160,192|525,568|82.02157%|840787ae3575|

新工具完整 H3 的本轮验收止于静态编译和逐字节复核。上方 CModel 双窗口数据来自集成前的归档。PyTorch W8 参考的逐项差异仍然保留。
