# MiniMax H3 FL2VA 视频解码器两端验收

两项用例分别从固定种子的 BF16 张量开始，使用同一份官方 checkpoint。输入端接收 VAE 原生尺度的 latent，输出端接收最后一个解码器 block 的 hidden。batch 为 1，两项均无跨调用持久状态。

| 用例 | 输入 | 设备执行 | 输出 |
|---|---|---|---|
| input | `[24,T,H,W]` | token 化、1×1×1 post-quant 卷积、24→2048 投影、追加 4 个学习到的 register 和 1 个零 CLS | `[T·H·W+5,2048]` |
| output | `[T·H·W+5,2048]` | 取视频 token、FP32 affine LayerNorm、2048→3072 投影、按 patch 内的通道、时间、高、宽顺序重排 | BF16 RGB `[3,4T,16H,16W]` |

范围为视频解码器的两个独立边界。中间 36 个 Transformer block、块内位置编码和注意力、视频编码器、音频 VAE、视频分块拼接与像素后处理均在此次测试之外。[官方视频解码器](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/FL2VA/video_vae/vae_vit.py)

## 复现

从 FTLPU-SOFTWARE 根目录运行，Python 环境需含 NumPy、PyTorch 和 requests。硬件配置为相邻 CModel 仓库的 `config/ftlpu-max.json`。下载器仅提取本测试使用的官方权重。

```powershell
python compiler/tools/download_official_dense_layer.py --model minimax_h3_fl2va_video_vae --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc --output-dir ../outputs/minimax_h3_fl2va/video_vae_boundaries
tools/build_vs2026.cmd --build build-max --target ftlpu_graph_compile ftlpu_opt ftlpu_translate compiled_stage_file_runner ftlpu_icu_program_export
python compiler/tests/minimax_h3_video_vae_test.py input --grid 2 1 3
python compiler/tests/minimax_h3_video_vae_test.py output --grid 2 1 3
python compiler/tests/minimax_h3_video_vae_test.py input --grid 2 2 3
python compiler/tests/minimax_h3_video_vae_test.py output --grid 2 2 3
```

线性层和点卷积按 320×320 权重块量化为对称 INT8，激活采用 BF16，累加采用 FP32。硬件顺序的独立 CPU 参考采用相同的权重、舍入点和分块累加顺序。逐元素容差为 `2e-5 + 0.008 × |reference|`，相对 L2 上限为 0.001。另用相同边界输入和官方 FP32 权重计算量化偏差。

每个结果目录保存 `summary.json`、`fu_utilization.json`、实际运行的 `runtime.pipeline.csv`、`pipeline.html` 和分队列的 `runtime_icu_programs/index.csv`。计时窗口从首次输入装载到设备输出就绪，诊断回读单列。4 个 MXM 的 Compute 占用、8 个 VXM 控制槽占用取自 runtime pipeline，有效 MAC 按逻辑矩阵形状计算。

## 本轮实测

LPU-MAX，1 GHz，片外带宽配置 1.2 TB/s，种子 20261130。下列四次运行均通过了 raw-macro 发射等价检查，模型算子在 CModel 中执行。

仓库内可直接查看数值和利用率摘要：[6-token 输入](input_2x1x3/summary.json)、[6-token 输出](output_2x1x3/summary.json)、[12-token 输入](input_2x2x3/summary.json)、[12-token 输出](output_2x2x3/summary.json)。下表的流水图、CSV 和 ICU 链接在本地复现后可用。

| 测试与 latent 网格 | 输出形状 | 相对 W8 参考的最大绝对误差 | 相对官方 FP32 的 L2 偏差 | 输出就绪（µs） | 运行记录 |
|---|---|---:|---:|---:|---|
| 输入端 2×1×3 | 11×2048 | 0 | 0.797% | 7.088 | [流水图](input_2x1x3/pipeline.html) · [CSV](input_2x1x3/runtime.pipeline.csv) · [ICU](input_2x1x3/runtime_icu_programs/index.csv) |
| 输出端 2×1×3 | 3×8×16×48 | 0 | 1.199% | 119.514 | [流水图](output_2x1x3/pipeline.html) · [CSV](output_2x1x3/runtime.pipeline.csv) · [ICU](output_2x1x3/runtime_icu_programs/index.csv) |
| 输入端 2×2×3 | 17×2048 | 0 | 0.943% | 7.448 | [流水图](input_2x2x3/pipeline.html) · [CSV](input_2x2x3/runtime.pipeline.csv) · [ICU](input_2x2x3/runtime_icu_programs/index.csv) |
| 输出端 2×2×3 | 3×8×32×48 | 0 | 1.173% | 199.783 | [流水图](output_2x2x3/pipeline.html) · [CSV](output_2x2x3/runtime.pipeline.csv) · [ICU](output_2x2x3/runtime_icu_programs/index.csv) |

| 测试与 latent 网格 | 输入装载周期 | 调用执行周期 | 暴露的权重页等待周期 | 诊断回读周期 | MXM Compute 占用 | VXM 有效槽占用 | 有效 MAC 利用率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 输入端 2×1×3 | 1,651 | 5,437 | 0 | 1,312 | 0.169% | 0.053% | 0.0103% |
| 输出端 2×1×3 | 3,950 | 115,564 | 0 | 1,080 | 0.088% | 1.089% | 0.0771% |
| 输入端 2×2×3 | 1,951 | 5,497 | 0 | 1,388 | 0.322% | 0.101% | 0.0196% |
| 输出端 2×2×3 | 3,999 | 195,784 | 0 | 2,038 | 0.105% | 0.658% | 0.0923% |

输入端在单位 patch 上省去了两次互逆的 FIFO 转置。相同配置与 2×1×3 输入下，输出就绪由 9,372 降至 7,088 周期，节省 24.4%。MXM 占用由 0.128% 升至 0.169%，VXM 槽占用由 0.040% 升至 0.053%，有效 MAC 利用率由 0.0078% 升至 0.0103%。两次设备输出均与同精度参考逐位一致。

另对 2×1×3 的两个局部边界独立回读。LayerNorm 的 12,288 个 BF16 元素、投影加重排的 18,432 个 RGB 元素均与硬件顺序参考逐位一致。用整数坐标标签核对两种网格的 CPU 参考与官方 unpatchify，分别覆盖 18,432 和 36,864 个位置，坐标均一致。
