# MiniMax-H3 条件编码和视频解码器第 0 层分段测试

这组测试使用官方 MiniMaxAI/MiniMax-H3 的固定 revision 和 LPU-MAX，范围不含 Omni DiT。权重按 320×320 分块量化为 W8，激活边界使用 BF16，矩阵乘累加、attention 分数和归约使用 FP32。每个阶段以经过校验的上一级 CModel 实际输出为输入，CPU 参考只用于比对。各段有额外的读取与装载，不能把各段时延之和当作连续推理时延。

## 输入与输出

- 条件侧使用官方文本 embedding 表的第 0 到 319 行，位置为 0 到 319。输入覆盖 320 个有效 token，不代表自然语言提示词。上游包含输入 RMSNorm、Q/K/V 投影、Q/K 逐头 RMSNorm 和纯文本 RoPE。context 从 64 个 Q 头、8 个 KV 头和 128 维头宽开始，输出 [1,320,64,128]。output 执行 O 投影和第一次残差，输出 [320,5120]。ffn 执行 RMSNorm、Gate、Up、SiLU、乘法、Down 和第二次残差，输出 [320,5120]。测试不更新持久 KV cache。
- 视频解码器输入为一个 7×16×16 latent 空间块的已验收 embedding，共 1792 个视频 token、4 个 register 和 1 个 CLS，宽度 2048。按行验证 Q/K/V 和按头验证非因果 attention 时，每个头均保留全部 1797 个 key。最终检查第 0 层的 attention、FFN 和残差输出。

## 重现

在 FTLPU-SOFTWARE 根目录执行。Python 环境需要 requests、PyTorch 和 NumPy。构建 build-max 时选择同一 MAX 配置并显式指定 FIFO。若本地已有历史 SHA256 为 602f5f4fdb0c2751a2b9f6744e459e01d6d35e8b198297e9883b76c4996a7fd7 的配置，可直接指定该文件。以下命令从 CModel 历史版本恢复该配置的 CRLF 字节，不修改 CModel 工作树。

```powershell
$root = 'D:/ftlpu-h3'
$target = "$root/ftlpu-max.json"
New-Item -ItemType Directory -Force $root | Out-Null
python -c "from pathlib import Path; import subprocess; Path('$target').write_bytes(subprocess.check_output(['git','-C','../FTLPU-CMODEL','show','a81c5b7^:config/ftlpu-max.json']).replace(b'\n',b'\r\n'))"
$rev = '12253298adb81e36757eabebb81d2ba1c0cc70cc'
$weights = "$root/weights/text_layer0_s320"
$visual = "$root/weights/visual_decoder_block0"
python compiler/tools/download_official_dense_layer.py --model minimax_h3_text_encoder_layer --revision $rev --embedding-rows 320 --output-dir $weights
python compiler/tools/download_official_dense_layer.py --model minimax_h3_visual_decoder_block --revision $rev --output-dir $visual
$entry = 'compiler/tests/minimax_h3_text_encoder_layer_test.py'
$base = 'results/minimax_h3_fl2va_lpu_max'
$source = "$base/text_encoder/projection_word_reuse_s320/shared"
$out = "$root/results/s320"
python $entry --target $target --source $source --stage block --weights $weights --out "$out/block" --emit-kernel
python $entry --target $target --source $source --stage context --out "$out/context"
python $entry --target $target --source "$out/context" --stage output --weights $weights --out "$out/output"
python $entry --target $target --source "$out/output" --stage ffn --weights $weights --out "$out/ffn"
python compiler/tests/minimax_h3_visual_block_chain.py --weights $visual --target $target --accepted-qkv "$base/video_vae/block0_7x16x16/segmented" --out "$root/results/s1797/segmented" --heads 4
```

若没有上述文本历史结果，可用 minimax_h3_text_encoder_qkv_test.py 传入 --stage rope --tokens 320 --weights、--target 和 --out 生成新边界。此入口还需要同一构建版本的 ftlpu_opt 和 ftlpu-translate。视频测试可省略 --accepted-qkv 重新执行六段 Q/K/V，仍需已通过的输入端 embedding。

## 验收

文本测试的 --emit-kernel 仅导出 Kernel IR，--compile-only 仅验证指令。只有实际执行后 summary.json 中 status 为 passed 才算通过数值验收。每段比较同精度独立硬件顺序参考，绝对容差 0.00002、相对容差 0.008，超限元素必须为零，相对 L2 不超过 0.001。fp32_same_input 表示同一分段输入的 FP32 对照。程序、流水和资源统计分别见 runtime_icu_programs/index.csv、runtime.pipeline.csv、pipeline.html 和 fu_utilization.json。统计使用含外存与扣除显式外存空等两个窗口，诊断回读单列。因果 attention 的有效 MAC 仅计可见的 query-key 对。

## 原生 MXM 的单头 QK 检查

`minimax_h3_text_qk_native_test.py` 复用公共 Kernel 转置和矩阵乘。文本使用已经通过验收的 RoPE 后 Q/K，视频使用六个已验收分段的 Q/K。每次都校验输入哈希。分数在缩放、掩码和 softmax 前读取，FP32 输出无持久状态。这里计算完整矩形，逻辑 MAC 包含掩码前的所有位置。FP32 偏差只比较同一组 BF16 边界输入。

从软件仓库根目录运行，使用含 PyTorch 的 Python 环境。目标 JSON 应与上游记录的哈希一致。视频命令覆盖第 0 头最后 17 行查询和全部 1,797 行 key。

```powershell
$base = "results/minimax_h3_fl2va_lpu_max"
$target = "tmp/encoder_idle_fifo/FTLPU-CMODEL/config/ftlpu-max.json"
$case = "compiler/tests/minimax_h3_text_qk_native_test.py"
python $case --target $target --source "$base/text_encoder/projection_word_reuse_s320/shared" --out "$base/text_encoder/layer0_s320/native_qk_head0_ii1"
python $case --target $target --visual --query-start 1780 --tokens 17 --source "$base/video_vae/block0_7x16x16/segmented_plan" --out "$base/video_vae/block0_7x16x16/native_qk_head0_tail17_ii1"
```

查看 `runtime_icu_programs/native_mxm_runs.csv` 中的 load、dequant、compute、backend 指令和发射间隔。传统 MXM 队列在 `index.csv` 中为空，MEM 等队列仍通过该索引查看。`runtime.pipeline.csv` 来自实际设备执行，`pipeline.html` 可直接打开。独立投影走公共 NMX2 入口，不涵盖整张图的 Plan 回放或完整 attention。

## S1797 视频解码器第 0 头完整 QK

在仓库根目录使用带 NumPy、PyTorch 的 Python 和上面的 MAX 构建。第 0 层的历史 Q/K/V 回读必须保留，程序按签名逐段核验。下面测试只覆盖缩放与 softmax 前的分数，输入为两个 [1797,64] BF16 矩阵，不更新持久状态。

```powershell
$base = 'results/minimax_h3_fl2va_lpu_max'
$target = 'tmp/encoder_idle_fifo/FTLPU-CMODEL/config/ftlpu-max.json'
$video = "$base/video_vae/block0_7x16x16"
python -B compiler/tests/minimax_h3_visual_qk_head_test.py --target $target --source "$video/segmented_plan" --out "$video/native_qk_head0_full"
```

默认每段最多 320 行查询，每段仍使用完整 K。追加 `--verify-existing` 可复核保留的六段输出、程序、输入和流水。汇总重新对照整张矩阵的独立硬件顺序参考，并单列相同 BF16 输入的 FP32 参考偏差。输出目录中的 `runtime.pipeline.csv` 和 `pipeline.html` 依次拼接六次真实调用，计入每次输入和前五次回读，最后一次诊断回读单列。这里没有计入测试脚本的墙钟时间。不要将这条时间轴作为单个连续设备程序的时延。用 `icu_index.csv` 查各段的原生 MXM、其他 ICU 和实际程序镜像。

## S320 条件侧编译分段检查

输入是前述 block 的 `graph.json`、`summary.json` 和全部已登记输入文件。导入原图已有的 BF16 边界，保留第一次残差到第二次残差的跨段依赖。attention 使用实际 Q/K/V，后三段仅作形状和指令容量检查。导入器要求每个参数绑定文件，故缺失的中间激活单独保存为 `*.shape-only.bf16`，数值固定为 1，禁止作为上游数值结果使用。权重与量化参数来自原图。

```powershell
$text = "$base/text_encoder/layer0_s320"
$test = 'compiler/tests/minimax_h3_text_plan_segments_test.py'
python -B $test --source "$text/block" --target $target --out "$text/plan_segments" --only text.attention
python -B $test --source "$text/block" --target $target --out "$text/plan_segments_ffn" --only residual1 mlp.product residual2
python -B $test --source "$text/block" --target $target --out "$text/plan_segments_ffn" --compare-existing --only residual1 mlp.product residual2
python -B $test --source "$text/block" --target $target --out "$text/plan_segments_ffn" --check-icu --only residual1 mlp.product residual2
```

每段依次生成 Kernel、独立导出 Plan、由新进程读取 Plan 并验证 ICU 发射等价性。第一条编译命令在旧格式 MXM issue 尚未接入 NMX2 时会返回非零。第二条命令独立检查另外三段，失败时继续记录剩余段的结果。第三条只针对已成功的段，重走一次性编译，对照物理绑定、排程和程序哈希。详情见各段 `summary.json` 和 `direct/comparison.json`。以上编译测试不执行模型。

第四条用正式 ICU 导出器逐一检查编译产物，记录在各段的 `icu_check.json`。导出器可在检查 VXM 之前写出 MXM 部分。只要任一队列被拒绝，整段就标记为阻塞并返回非零，不能拿部分输出作为可执行程序。

### 公共 VXM 流式策略对照

以下各目录单独保留原始策略和流式策略的证据。流式实验使用与公共 VXM 测试相同的 `vxm_output_each`、`vxm_rne_boundaries`，以及硬件流写回所需的 `vector_bf16_rne_spill=false`。流写回本身截断，必须核查显式转换是否保留了最近偶数舍入。仅作静态诊断，不将导出成功视为数值等价。

```powershell
python -B $test --source "$text/block" --target $target --out "$text/plan_segments_residuals_rne" --resident-rne --only residual1 residual2
python -B $test --source "$text/block" --target $target --out "$text/plan_segments_residuals_rne" --resident-rne --check-icu --only residual1 residual2
python -B $test --source "$text/block" --target $target --out "$text/plan_segments_ffn_rne" --resident-rne --only mlp.product
python -B $test --source "$text/block" --target $target --out "$text/plan_segments_explicit_rne" --resident-rne --explicit-add-boundary --only residual1 residual2
```

如果第三条成功，追加 `--check-icu` 核查指令。最后一条将原图要求的 FP32 残差加法及 BF16 舍入表达成两个 Kernel 操作，保留两段的 BF16 输入和输出形状，检查 Plan 是否能解析该转换的输出布局。无需修改硬件配置。

## H3 条件 Encoder 第 0 层 Q 投影的净 MXM 门槛

用例从已验收的 S320 RMSNorm 设备回读开始。输入为 BF16 [320,5120]，来自官方词表 ID 0–319 的 embedding 和第 0 层输入归一化。取同一官方 Q 权重的前 10 个连续头，每头 128 维。输出为 BF16 [320,1280]，无持久状态。仅覆盖这个 Q 子矩阵，不含 Q 逐头归一化、RoPE、K/V、attention 或 VAE。

在仓库根目录使用同一份 LPU-MAX 配置、FIFO SXM、4 颗 MXM、8 个 VXM 控制槽及 Release 编译器。先准备官方权重子集及 norm_after_s320 验收结果。将下方配置路径指向生成该结果所用的 MAX JSON，脚本校验其 SHA-256。

```powershell
$root = 'results/minimax_h3_fl2va_lpu_max/text_encoder'
$dir = "$root/layer0_s320/projection_utilization"
$test = 'compiler/tests/minimax_h3_text_projection_utilization_test.py'
$common = @('--weights','D:/ftlpu-h3/weights/text_layer0_s320','--norm',"$root/rmsnorm_comparison/norm_after_s320",'--target','tmp/encoder_idle_fifo/FTLPU-CMODEL/config/ftlpu-max.json')
python -B $test @common --out "$dir/baseline"
python -B $test @common --out "$dir/paired_output" --output-pieces
python -B $test @common --out "$dir/resident_k" --resident-k --require-target
python -B compiler/tests/net_mxm_budget_test.py
```

每次用独立进程导出 Kernel 和 Plan，重新读入后生成 raw-macro 并检查 ICU 发射等价性。以 `summary.json` 记录数值和性能，`runtime.pipeline.csv` 和 `pipeline.html` 为实际设备流水，`runtime_icu_programs/index.csv` 索引实际程序。配置和权重未变时可追加 `--verify-existing` 重算数值及性能。再加 `--require-target` 可让净利用率不足 85% 的测试返回非零。基线和只改并行写回的版本均应触发该门槛。

权重按 320×320 分块 W8，BF16 输入、FP32 累加，最后舍入到 BF16。独立同精度参考要求逐元素 rtol 0.008、atol 0.00002，超差数为零，且相对 L2 ≤0.001。另报原始权重 FP32 偏差。所有输入和权重从文件导入，布局、分页、地址和发射周期由 C++ 决定。

### 2026-12-16 同条件 CModel 实测

| 排程 | 输入 | 调用 | 显式外存空等 | 含外存拍数 | 净拍数 | MXM 含 / 净 | VXM 含 / 净 |
|---|---:|---:|---:|---:|---:|---|---|
| 原分段写回 | 33759 | 10992 | 3762 | 44751 | 7230 | 11.441% / 70.816% | 0% / 0% |
| 双路并行写回 | 33759 | 10673 | 3762 | 44432 | 6911 | 11.523% / 74.085% | 0% / 0% |
| 双路写回和 K 页共驻 | 33558 | 14303 | 8442 | 47861 | 5861 | 10.698% / 87.357% | 0% / 0% |

含外存从首输入开始计至输出就绪。净窗口是设备调用区间并集，仅扣除 MXM 和 VXM 同时空闲的显式页等待。三版诊断回读均另计 8720 拍，host 算子数均为 0。每颗 MXM 实算 5120 拍，每拍 320×320 MAC，合计 2097152000 个有效 MAC，无填充，两个窗口的有效 MAC 利用率与 MXM 占用率一致。净拍数需要 ≤6023 才满足目标。

三次实际输出逐位一致。相对硬件顺序参考的 L2 为 1.13708e-5，最大绝对误差 0.000244141，49 项 BF16 位模式不同，超差 0 项。相对原权重 FP32 参考的 L2 为 0.57318%。共驻版一次编译与读回 Plan 的物理分配、页位置和程序二进制一致。

`--resident-k` 同时允许输出分片并请求 `ftlpu.resident_projection_chain`。编译器检查同一条 ACC 归约链、两组独立写回端口、相邻页 WS 双缓冲相位、激活和 scale 端口，并在物理分配时检查页空间。实测三页分别放在 bank 0 行 [1024,1504)、bank 1 行 [1024,1504)、bank 0 行 [1504,1824)。使用同一个真实动态就绪点，保留每页的实际搬运。四颗 MXM 从 42504 拍起每 328 拍启动一次，连续 16 轮。净窗口中首算前 504 拍、轮间 15×8 拍、尾部 117 拍均保留。

三页共驻使外存空等增加 4680 拍，首算变晚。相对并行写回方案，净拍数减少 1050，输入少 201，含外存总时间仍增加 3429 拍。共驻保留为显式选项。后续需由更大图的上游计算掩盖首段权重装载，重新测量完整窗口。

### 完整 Q 投影，64 头，S320

复用上方脚本、权重和配置。以完整 Q 权重 [8192,5120] 生成单个 Kernel 图，输出 BF16 [320,8192]。范围止于 Q 线性层输出，未包含逐头 RMSNorm、RoPE、K/V 或持久状态。

```powershell
python -B $test @common --heads 64 --out "$dir/full_q64" --output-pieces
python -B $test @common --heads 64 --out "$dir/full_q64_resident" --resident-k --require-target --compare-to "$dir/full_q64"
```

两条命令均可追加 `--verify-existing` 复核已有数据。对照模式还检查目标、模型版本、输入和权重哈希，对全部 BF16 输出按连续列块逐位核对。先确认两份 summary.json 均为数值通过，再进行此项对照。默认构建目录为 build-max。并行构建时可以通过 `--build` 指定独立构建目录。

Kernel → Plan 保留每个列块的完整 ACC 归约，按权重行数确定哪些相邻列块可以共用一次同步。Plan → Tensor 检查页的生存期、物理行区间和激活、scale、写回端口。对当前 MAX 目标，两个权重平面组为 12–19 和 20–27，每侧各两 bank，每 bank 使用上半区 1024 行。一个完整列块的三张页分别用 480、480、320 行，三个完整列块可以共同驻留，每个槽用 960 行。实际分成三组，分别 3840、3840 和 512 列，仍由 runtime 等待真实传输完成。末组每侧只启用一颗 MXM，输出只回读有效列。全程以四颗 MXM 为分母，逻辑 MAC 数为 13,421,772,800。

2026-12-16，LPU-MAX，1 GHz，1.2 TB/s，W8A16，raw-macro CModel。四颗 MXM 和八个 VXM 控制槽的实测如下。

| 排程 | 输入 | 调用 | 显式页空等 | 含外存拍数 | 净拍数 | MXM 含 / 净 | VXM 含 / 净 | 有效 MAC 含 / 净 |
|---|---:|---:|---:|---:|---:|---|---|---|
| 分段基线 | 37526 | 60859 | 10897 | 98385 | 49962 | 33.826% / 66.611% | 0% / 0% | 33.306% / 65.586% |
| 分组共驻 | 35801 | 82980 | 44526 | 118781 | 38454 | 28.018% / 86.545% | 0% / 0% | 27.587% / 85.214% |

两版均有 133120 个 MXM 计算槽拍，净 MXM 门槛对应最多 39152 拍。两版的诊断回读均为 26400 拍，另计。无 host 算子。计时口径与前 10 头相同。分组共驻在 [35964,61626) 和 [77931,96795) 等待权重页。前两个计算组各连续发射 48 轮，间隔 328 拍。尾组只使用 E0 和 W0。四颗 MXM 同时计算的周期从 28800 增至 30720。净窗口减少 11508 拍，输入减少 1725 拍，页空等增加 33629 拍，合计含外存增加 20396 拍。若以单独 Q 投影的含外存时延为目标，本次分段基线更快。共驻继续作为显式请求，后续需要把首组预取与上游计算重叠。

两次完整回读 2621440 项逐位一致。与独立同精度参考比较，逐元素超差 0 项，266 项 BF16 位模式不同，相对 L2 为 1.55625e-5，最大绝对误差为 0.0009765625。最后 512 列相对 L2 为 3.95098e-6，超差 0 项。原权重 FP32 对照相对 L2 为 0.54188%。前 1280 列与原 10 头设备回读逐位一致。旧 10 头 Plan、64 头两版一体编译和共驻版 Plan 独立读回，分别核对了各自的物理绑定、权重页位置和程序 SHA-256。其他模型及其他配置未重新验收。
