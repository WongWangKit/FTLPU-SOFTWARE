# Wan2.2-TI2V-5B 第 0 层与 MAX FIFO SXM

## 数值验收边界

使用官方第 0 层的 27 个张量。权重版本为 `921dbaf3f1674a56f47e83fb80a34bac8a8f203e`。基准输入是固定种子 42 生成的块边界张量，包括视频 hidden、已经投影的 512 个文本 token 及时间调制向量。输出是该 DiT block 的 hidden，无跨调用持久状态。视频分辨率为 256×160，9 帧和 33 帧分别对应 120 和 360 个视频 token。

| 视频 token | 输出形状 | CPU FP32 对官方 CPU FP32 的最大绝对误差 | CPU W8A16 对 FP32 的相对 L2 |
|---:|---|---:|---:|
| 120 | 1×120×3072 | 0 | 2.2945% |
| 360 | 1×360×3072 | 0 | 2.4954% |

每个线性层使用一个 INT8 权重 scale。输入、scale、反量化权重及线性层输出经过 BF16 舍入，CPU 参考做 FP32 累加。目前的块参考以浮点算子计算归一化、注意力和残差，RoPE 相位以双精度计算。逐算子硬件验收需与实际 FU 的舍入和累加边界对齐；表中两项均为参考实现之间的比较。完整 block 在 MAX 上的 W8A16 对比仍待执行。

## 20 个 superlane 的交换网络

每侧 SXM 接受一条完整的 FIFO transpose 指令。每个 superlane 有两个 16×16 的本地转置 bank，每拍收 16 个双字节元素。相邻 superlane 的输入和输出都错开一拍。一个跨 SL 的包携带转置后的一行，即 16 个元素、256 bit。

输入延迟线将同一矩阵同拍到达交换网的包整理成一段连续区间。令源 SL 为 `s`，目的 SL 为 `d`，拍内列号为 `c`。相对发射拍，包在 `16 + 16 × (s+d) + c` 到达交换网，`c` 为 0 到 15。于是同一拍内该矩阵的所有包有相同的 `q = s+d`，其源端覆盖区间

```text
lo = max(0, q - 19)
hi = min(19, q)
目标 SL = q - 源 SL
```

这正是把区间内的包左右反转。交换网物理上有 20 级，每级 20 个包寄存器。偶数级连接 (0,1)、(2,3)…，奇数级连接 (1,2)、(3,4)…。每个区间执行与自身长度相同的级数；区间边界封闭，之后的级保持原位。每级只需选择本地或一个邻居的上一级寄存器。控制可携带区间编号 `q`（0 到 38，6 bit），随数据一起打拍。无需逐包配置 320 项的映射表。

例如 `q=4` 时，SL0…4 的包依次经过以下物理位置。其余位置可处理另一个互不相交的区间。

| 交换拍 | SL0 | SL1 | SL2 | SL3 | SL4 |
|---:|---|---|---|---|---|
| 入口 | A | B | C | D | E |
| 1 | B | A | D | C | E |
| 2 | B | D | A | E | C |
| 3 | D | B | E | A | C |
| 4 | D | E | B | C | A |
| 5 | E | D | C | B | A |

两条指令至少相隔 320 拍。两张矩阵同时出现在交换网入口时，区间编号至少相差 20，因此区间不相交。不同级可以同时处理不同输入拍。首个输出为发射后第 321 拍，SL19 的最后一拍为第 659 拍，下一条指令可在第 320 拍发射。这些数字是 SXM 本地时序，MEM 路由和 DDR 搬运另计。2 的幂数量的 superlane 采用二进制交换网络，同样移除两端公共延时。

| 单侧数据存储 | 槽位计算 | 数据字节 |
|---|---:|---:|
| 本地 bank | 20 × 2 × 16 × 16 × 2 B | 20,480 |
| 输入及输出延迟 FIFO | (2,850 + 2,850) × 32 B | 182,400 |
| 相邻交换寄存器 | 20 × 20 × 32 B | 12,800 |
| 合计 |  | 215,680（210.625 KiB） |

以上为数据位容量，valid、控制、FIFO 指针和 CModel 的调试标签另计。主要面积项是前后延迟 FIFO，后端可按深度映射为 SRAM 或寄存器；面积和时序收敛须经 RTL 综合验证。

## 复现

从工作区根目录在 PowerShell 执行。Python 环境需包含 NumPy 和 PyTorch；参考一致性检查加载本地固定版本的官方 `wan/modules/model.py`。

```powershell
$sw = "FTLPU-SOFTWARE"
$cm = "FTLPU-CMODEL"
$weights = "outputs/wan2_2_ti2v_5b/block0"
$out = "$sw/results/wan2_2_ti2v_5b_lpu_max"
python "$sw/compiler/tools/download_official_dense_layer.py" --model wan2_2_ti2v_5b --layer 0 --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e --output-dir $weights
foreach ($frames in 9,33) {
    python "$sw/compiler/tools/wan_ti2v_block_reference.py" --weights $weights --frames $frames --out "$out/block0_ref_frames$frames"
}
python "$sw/compiler/tests/wan_ti2v_reference_test.py" outputs/wan2_2_ti2v_5b/upstream/model.py $weights "$out/block0_ref_frames9" "$out/block0_ref_frames33"
python "$sw/compiler/tools/prepare_wan_q_projection.py" --weights $weights --reference "$out/block0_ref_frames9" --out "$out/q_projection_120"
& "$sw/tools/build_vs2026.cmd" -S $cm -B "$cm/build-max" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release "-DFTLPU_HARDWARE_CONFIG=$((Resolve-Path "$cm/config/ftlpu-max.json").Path)"
& "$sw/tools/build_vs2026.cmd" --build "$cm/build-max" --target sxm_fifo_transpose_test sxm_mem_transpose_test geometry_encoding_test
& "$cm/build-max/sxm_fifo_transpose_test.exe"
& "$cm/build-max/sxm_mem_transpose_test.exe" 2
& "$cm/build-max/sxm_mem_transpose_test.exe" 6
```

单元测试逐拍核对了双向传输、每条流的 valid、数据、末尾标志和标签，包括三张矩阵背靠背输入及指令间隔外加 7 拍两种情况。子系统测试在东西两侧各连续处理六张矩阵，并从 MEM 校验共 1,228,800 个双字节元素。包含 DDR 搬运的单矩阵回归使用独立的 Schedule 接口夹具，执行命令如下，结果写回固定目录。

```powershell
python "$sw/compiler/tests/sxm_fifo_matrix_runtime_test.py" --build "$sw/build-max" --target "$cm/config/ftlpu-max.json" --out "$out/fifo_320"
Push-Location $sw
python -c "from pathlib import Path; from tools.run_dense_pipelines import embedded_viewer; d=Path('results/wan2_2_ti2v_5b_lpu_max/fifo_320'); embedded_viewer(Path('tools/pipeline_viewer'),d/'runtime.pipeline.csv',d/'pipeline.html','LPU-MAX FIFO SXM 320x320')"
Pop-Location
```

该夹具读回 204,800 字节，两个字节平面均与转置参考及改动前的输出逐字节一致。前后均使用 LPU-Max 的 20×16 SXM 和同一输入。单侧数据 FIFO 从 201.875 KiB 降至 178.125 KiB，首拍从 C+359 提前至 C+321，下一块仍可在 C+320 启动。

实际流水从第 0 拍上传输入，到第 5000 拍开始回读。输入上传 4,154 拍，执行段 [4154, 5000) 共 846 拍，诊断回读 13,800 拍。含回读共 18,800 拍，旧记录为 14,958 拍，其中上传 4,860 拍、执行 884 拍、回读 9,214 拍。两次上传与诊断回读用时不同，SXM 改动的收益可在独立的执行段比较（884 → 846 拍）。SXM 在物理周期 4220 发射，首个输出在 4541；实际东侧 ICU 程序有一条转置，使用两个 96-bit iMEM 字。转置期间的 MAC 和 VXM 有效运算发射均为零。新时序的 ICU 程序须重新编译。

LPU32 另从逻辑图编译一个 64×32 输入的转置，分别导出前 1、7 和 32 行。BF16 和 FP32 共六个输出都与参考逐位相同。部分转置、从多个 MEM 区段采集的转置以及网格 RMSNorm 的转置现在共用 CModel 的首拍公式。可从工作区根目录复现这项回归。

```powershell
python "$sw/compiler/tests/partial_transpose_export_test.py" --build-dir "$sw/build-ftlpu-vs2026-direct" --target-config "$cm/config/ftlpu-lpu32.json" --output-dir "$sw/results/sxm_fifo_partial_transpose_lpu32"
```

## 第 0 层 self-attention Q 投影

输入为完成 LayerNorm 和 timestep 调制的视频 token，以及官方 `blocks.0.self_attn.q.weight`。输出为加 bias 前的 BF16 Q，无持久状态。本测试从这个算子边界开始。对齐用例取 360-token 样本的前 320 行、320 个输入通道和 640 个输出通道，三个用例使用同一个全矩阵 INT8 scale。

在 20×16 的 MAX 上，编译器把完整投影的 K 从 3072 补到 3200，额外权重为零。沿 N 的三个权重页分别覆盖 1280、1280、512 个有效输出通道，最后一页使用 640 个物理通道。每个计算块完成全部 K 的累加。360-token 输入按 204、156 行执行，每个激活行要占 10 个物理字，单个 bank 可用 2048 行。选用单列 IW 模式，通过一条权重 stream 装入 MXM，保持 MAX 配置中的 8 条权重 stream 预算。

同精度参考在 BF16 激活、BF16 scale 和反量化后的 BF16 权重上做 FP32 累加，最后舍入 BF16。验收要求相对 L2 ≤ 0.001，且每个元素满足 `abs(actual - ref) <= 0.00002 + 0.008 * abs(ref)`。另行计算与官方浮点权重、FP32 激活的相对 L2。每次运行在对应目录更新 `summary.json`、`pipeline.html`、`runtime.pipeline.csv` 和 `runtime_icu_programs/index.csv`。

多 M 块的普通 W8A16 投影由 C++ 图编译器选择循环顺序。对于外部激活和不可变权重，在启用分页乒乓、允许独立调度时，编译器比较重复从 DDR 读权重的估算周期与重新整理激活的片上开销。`graph_plan.json` 的 `strategy_selections` 记录选择和估算值；`weight_page_placements` 记录同一驻留页的首末消费者。若资源分配失败，编译器以原来的 token 行优先顺序重新规划。实际到页时间由 C2C 通知。

| M×K×N | 相对 W8A16 L2 | 相对 FP32 L2 | BF16 逐位一致 | 权重预取次数 |
|---|---:|---:|---:|---:|
| 320×320×640 | 0.00285% | 4.0214% | 204,778 / 204,800 | 1 |
| 120×3072×3072 | 0.00158% | 4.0470% | 368,581 / 368,640 | 3 |
| 360×3072×3072 | 0.00242% | 3.9390% | 1,105,713 / 1,105,920 | 3 |

三组均通过逐元素检查，均为实际 raw-macro 执行，host 算子数为 0。以下为 1 GHz、51.2 GB/s、DDR 读写基础延迟各 100 拍的实测周期。执行列含控制开销，权重等待列为 runtime 实际停等，两列相加得到 `Session.Invocation`。总周期还包含输入和诊断回读。

| M×K×N | 输入 | 执行 | 权重等待 | 诊断回读 | 总周期 |
|---|---:|---:|---:|---:|---:|
| 320×320×640 | 9,853 | 962 | 4,094 | 13,240 | 28,149 |
| 120×3072×3072 | 35,584 | 23,896 | 188,243 | 26,908 | 274,631 |
| 360×3072×3072，权重页优先 | 105,990 | 53,944 | 164,410 | 77,608 | 401,952 |
| 360×3072×3072，token 行优先 | 105,990 | 54,049 | 365,939 | 77,920 | 603,898 |

360-token 自动规划选中权重页优先，三页共预取 10,240,000 字节。每页各服务 204 行和 156 行两个分块，原来的行优先调度需要六次预取，共 20,480,000 字节。两种顺序的 1,105,920 个 BF16 输出逐位相同。总时延减少 33.44%，其中 201,529 拍来自权重等待的减少。120-token 用例只需一个 M 分块，两次测试的指令二进制、输出字节和实测周期均相同。

```powershell
$maxConfig = (Resolve-Path "$cm/config/ftlpu-max.json").Path
$mlirConfig = (Resolve-Path "$sw/build-mlir-vs2026/lib/cmake/mlir").Path
& "$sw/tools/build_vs2026.cmd" -S $sw -B "$sw/build-max" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release "-DFTLPU_HARDWARE_CONFIG=$maxConfig" "-DFTLPU_MLIR_DIR=$mlirConfig"
& "$sw/tools/build_vs2026.cmd" --build "$sw/build-max" --target ftlpu_graph_compile ftlpu_opt ftlpu_translate compiled_stage_file_runner ftlpu_icu_program_export
python "$sw/compiler/tools/prepare_wan_q_projection.py" --weights $weights --reference "$out/block0_ref_frames33" --aligned-tile 320 --out "$out/q_projection_aligned"
python "$sw/compiler/tools/prepare_wan_q_projection.py" --weights $weights --reference "$out/block0_ref_frames9" --out "$out/q_projection_120"
python "$sw/compiler/tools/prepare_wan_q_projection.py" --weights $weights --reference "$out/block0_ref_frames33" --out "$out/q_projection_360"
foreach ($case in "aligned", "120", "360") {
    python "$sw/compiler/tests/wan_q_projection_runtime_test.py" --build "$sw/build-max" --target "$out/target_51_2GBps.json" --out "$out/q_projection_$case"
    if ($LASTEXITCODE -ne 0) { throw "Q projection failed for $case" }
}
# 使用相同的权重、激活、硬件和 runtime 复现原来的循环顺序。
python "$sw/compiler/tests/wan_q_projection_runtime_test.py" --build "$sw/build-max" --target "$out/target_51_2GBps.json" --inputs "$out/q_projection_360" --out "$out/q_projection_360/token_rows_first" --row-first
```

## 第 0 层 self-attention 的 Q、K、V 输入

测试从调制后的 BF16 视频激活 `[S,3072]` 开始。三个投影共享激活，使用官方权重，各自按整矩阵量化为 INT8。MXM 反量化后做 FP32 累加，VXM 加 bias 后舍入到 BF16。Q 和 K 分别沿全部 3072 个通道做 RMSNorm，再按 24 个头做三轴 RoPE，每头的 64 对通道按时间、高度、宽度分为 22、21、21 对。读回张量的逻辑顺序为 `[1,S,24,128]`，Q、K 为 FP32，V 为 BF16。此边界无持久状态，后续注意力分数、softmax 和输出投影属于下一阶段。

正式 W8 CPU 参考从官方权重和 BF16 激活独立计算。每个 K 分块内按输入通道递增顺序做 FP32 累加，再把部分和加到 FP32 ACC。MAX 每块有 320 个通道。bias、RMSNorm 和 RoPE 在 CPU 上独立求值。Q、K、V 各自须同时通过相对 L2 上限 0.001 和逐元素误差 `2e-5 + 0.008 × abs(ref)`。同一份 CModel 读回还会与常规 PyTorch W8 和官方浮点权重的 FP32 结果比较。

在工作区根目录运行，沿用上文的权重、参考结果和 MAX 构建目录。

```powershell
foreach ($frames in 9,33) {
    $tokens = if ($frames -eq 9) { 120 } else { 360 }
    python "$sw/compiler/tests/wan_qkv_runtime_test.py" --weights $weights --reference "$out/block0_ref_frames$frames" --target "$out/target_1_2TBps.json" --out "$out/qkv_${tokens}_bw1200gbps"
    if ($LASTEXITCODE -ne 0) { throw "QKV failed for $tokens tokens" }
}
```

每个固定结果目录中的 `numerical_report.json` 列出三组参考的误差，`summary.json` 列出验收结论和分项周期，`pipeline.html` 展示实际运行，`runtime_icu_programs/index.csv` 索引各队列实际运行的程序。若需定位舍入发生在哪一步，可用同一入口的 `--endpoint accumulator` 或 `--endpoint bias`，并分别指定诊断结果目录。

两组官方权重测试均通过。下表报告相对 L2，每个单元格内按 Q、K、V 排列。对硬件顺序参考，4,423,680 个最终读回元素均满足逐元素阈值。单独读回三个投影的 FP32 累加值，以及加 bias 后的 BF16 值，两处也都与各自的硬件顺序参考逐位一致。

| 视频 token | 硬件顺序 W8 | PyTorch W8 | FP32 |
|---:|---|---|---|
| 120 | 2.30e-7 / 2.39e-7 / 0 | 2.08e-5 / 1.92e-5 / 1.93e-5 | 3.94% / 5.91% / 1.94% |
| 360 | 2.47e-7 / 2.23e-7 / 0 | 1.82e-5 / 1.60e-5 / 2.48e-5 | 3.84% / 6.03% / 1.95% |

常规 PyTorch W8 对照中，120 token 的 Q、K 分别有 1、2 项超出同一逐元素阈值，360 token 分别有 5、3 项。两组 V 均为 0 项。

| 视频 token 与 gamma 传输方式 | 初始输入 | 片上执行及控制 | 权重页等待 | 诊断回读 | 总周期 |
|---|---:|---:|---:|---:|---:|
| 120，片上广播 | 52,787 | 187,129 | 441,255 | 125,888 | 807,059 |
| 360，预展开 gamma 对照 | 471,329 | 334,338 | 396,148 | 373,321 | 1,575,136 |
| 360，片上广播 | 137,182 | 393,676 | 242,325 | 373,369 | 1,146,552 |

360 token 的两次运行使用相同权重、激活、精度、几何和外存设置，Q、K、V 三份读回文件逐字节一致。新调度用 FIFO 在芯片内广播 gamma，同时覆盖 RMSNorm 倒平方根的多个输入区间。与预展开版本相比，初始输入节省 334,147 拍，片上执行及控制增加 59,338 拍，权重页等待减少 153,823 拍。输入到输出就绪从 1,201,815 拍降至 773,183 拍，缩短 35.67%。三个程序均实际预取 9 页共 30,720,000 字节，host 算子数均为 0。

以上是配置读取修复前实测的 1 GHz、51.2 GB/s、基础读写延迟各 100 拍的对照。复现片上广播版本时，使用同一命令并指定 `--target "$out/target_51_2GBps.json" --out "$out/qkv_$tokens"`。当前公共编译器优先读取 MAX 配置的有效字节率，写入可执行程序；此字段已含接口效率，编译排程直接使用有效带宽。只有旧式字段的配置继续沿用原来的 MB/s 和调度效率。两档的编译参数可在 `command.mlir` 对照，新运行的 `summary.json` 同时记录 CModel 中生效的时钟与 DDR 带宽上限。

### MAX 在 1.2 TB/s 下的实测结果

两组都使用官方第 0 层权重、相同的边界激活、W8A16 和片上 gamma 广播。CModel 的 DDR 实例报告每秒 1,200,000,000,000 字节、LPU 时钟 1 GHz。两个长度的 Q、K、V 均通过硬件顺序 W8 验收，六份输出文件分别与 51.2 GB/s 对照逐字节一致。

| 视频 token | 初始输入 | 片上执行及控制 | 权重页等待 | 输入到输出就绪 | 诊断回读 | 含回读总周期 | 输出就绪加速比 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 120 | 10,503 | 187,129 | 5,086 | 202,718 | 25,170 | 227,888 | 3.36× |
| 360 | 27,637 | 393,991 | 5,086 | 426,714 | 57,858 | 484,572 | 1.81× |

120 token 继续预取 9 页，共 30.72 MB。360 token 的 Q、K、V 各有两个 token 行块，编译器在高带宽下改选行块优先。每个行块重新读三页权重，三个投影共 18 次预取、61.44 MB。尽管搬运字节翻倍，360 token 的实际权重页等待仍从 242,325 拍降至 5,086 拍。两个程序均无 host 算子。

高带宽诊断回读使用原有 MEM 同步读和 C2C TX 指令。runtime 将一次传输限制在 DMA FIFO 可接收的向量数，每批最多向同一 MEM ICU 提交一个同步读，上一批完成后再提交下一批。固定结果目录为 `qkv_120_bw1200gbps` 和 `qkv_360_bw1200gbps`，汇总文件 `qkv_bandwidth_comparison.json` 包含两档分项周期和六份输出的 SHA-256。
