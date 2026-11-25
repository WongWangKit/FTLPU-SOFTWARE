# Wan2.2-TI2V-5B 的 DiT 输入与输出验收

测试使用 MAX 的 20 × 16 lanes、1 GHz、1.2 TB/s 和 FIFO SXM。固定边界张量使用随机种子 42，batch 为 1。运行记录来自 C++ graph lowering、raw-macro 翻译和 CModel ModelSession。输入侧包含 latent、已编码的文本和 timestep，输出侧单独注入第 29 层后的 hidden states 与 timestep embedding。测试范围止于 scheduler 接收的 latent，未串跑 30 层、VAE、文本编码器或采样循环。

| 用例目录 | 输入 | 输出与独立参考 |
| --- | --- | --- |
| patch_native | BF16 latent，C×T×H×W = 48×3×10×16 | 120×3072，卷积 patch 按 C、时间偏移、高度偏移、宽度偏移展开，FP32 对照用 PyTorch Conv3d |
| text | 已编码的 512×4096 文本特征 | 512×3072，官方两层投影和 tanh GELU |
| fourier | 120 个 FP32 timestep，含 0、1000、小数和重复值 | 120×256，前 128 维为 cos，后 128 维为 sin。另对照官方 FP64 三角函数转 FP32 |
| fourier_shared | 一个 FP32 timestep 317.25 | 120 行同一 embedding，按行广播 |
| fourier_replay | 替换 fourier 的运行时 timestep 缓冲 | 同一可执行文件的第二组输出，记录程序 SHA-256 与变化元素数 |
| time | 120 个动态 timestep | FP32 的 120×3072 时间 embedding 和 120×6×3072 调制投影，两项分别验收 |
| head | 独立的 120×3072 FP32 hidden states 和逐 token 时间 embedding | 每个 token 各自调制 shift 和 gain，经输出投影后，设备按 patch 偏移、通道顺序重排成连续的 48×3×10×16；CPU 参考用官方 einsum |

W8 权重逐矩阵量化，MXM 输入为 BF16 并以 FP32 累加。CPU 同精度参考对齐归约分组、舍入点和 VXM 查表。每个元素采用 `atol=2e-5, rtol=0.008`，另要求相对 L2 ≤ 0.001。官方 FP32 计算作为精度对照。各用例的 `summary.json` 记录结果，`pipeline.html`、`runtime.pipeline.csv` 和 `runtime_icu_programs/index.csv` 对应同一次执行。初期 `patch` 目录只覆盖已重排输入的投影，包含原始 latent 重排的用例是 `patch_native`。

## 已验收结果

下表以周期计时。输出就绪覆盖外部输入和运行时权重等待，诊断回读另列。表中各项对同精度独立参考的最大绝对误差均为 0。

| 边界 | 相对官方 FP32 的 L2 偏差 | 输入 | 执行 | 等待权重 | 输出就绪 | 诊断回读 | 实际执行记录 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 视频 patch embedding | 1.8735% | 1,112 | 18,797 | 0 | 19,909 | 8,236 | [流水图](patch_native/pipeline.html) · [ICU](patch_native/runtime_icu_programs/index.csv) |
| 文本 embedding | 3.5537% | 43,426 | 231,411 | 3,338 | 278,175 | 27,904 | [流水图](text/pipeline.html) · [ICU](text/runtime_icu_programs/index.csv) |
| 逐 token Fourier | 0.00564% | 1,303 | 13,736 | 0 | 15,039 | 3,424 | [流水图](fourier/pipeline.html) · [ICU](fourier/runtime_icu_programs/index.csv) |
| 标量 Fourier 广播 | 0.00547% | 1,303 | 15,148 | 0 | 16,451 | 1,712 | [流水图](fourier_shared/pipeline.html) · [ICU](fourier_shared/runtime_icu_programs/index.csv) |
| 动态 timestep 到时间 embedding 和六路调制（同次执行） | embedding 1.5913%，调制 0.5180% | 12,126 | 226,115 | 0 | 238,241 | 80,524 | [流水图](time/pipeline.html) · [流水 CSV](time/runtime.pipeline.csv) · [ICU](time/runtime_icu_programs/index.csv) |
| Head 与 unpatchify | 2.6567% | 33,286 | 65,200 | 0 | 98,486 | 1,320 | [流水图](head/pipeline.html) · [ICU](head/runtime_icu_programs/index.csv) |

动态回放沿用逐 token Fourier 的二进制，仅替换运行时绑定 2 的 480 字节输入。30,720 个输出全部改变，同精度参考逐元素一致；相对官方 FP64 转 FP32 的 L2 偏差为 0.00578%。[回放结果](fourier_replay/summary.json)

视频路径的 C2C 输入绑定是连续的 48×480 BF16。东西两侧 SXM 转置队列均有实际指令。输出 head 的最终物理布局是一个连续的 48×480 FP32 段，按 C、T、H、W 解释。

时间 MLP 联合验收逐一比较了 368,640 个 embedding 元素和 2,211,840 个调制元素。真实执行使用 20 个 epoch、19 次权重预取，传输了 70,656,000 字节权重。116 个活动 ICU 队列共执行 19,434 条 ICU 指令，展开为 2,177,812 次 FU issue。输出就绪为 238.241 µs，计入诊断回读后为 318.765 µs。[数值与计数器](time/summary.json)

## 复现

在 FTLPU-SOFTWARE 目录下，用安装了 PyTorch、NumPy 和 requests 的 Python 执行。权重来自官方 Wan-AI/Wan2.2-TI2V-5B 修订 921dbaf3f1674a56f47e83fb80a34bac8a8f203e，15 个张量组成的子集 SHA-256 为 7a441b3a738c4e7ff2dc513bc04e5c2be6c528ed9536114be21be6de265bdeac。

```powershell
python compiler/tools/download_official_dense_layer.py --model wan2_2_ti2v_5b --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e --wan-boundaries --output-dir ../outputs/wan2_2_ti2v_5b/boundaries
tools/build_vs2026.cmd --build build-max --target ftlpu_graph_compile ftlpu_opt ftlpu_translate compiled_stage_file_runner ftlpu_icu_program_export --parallel 3
$base = 'results/wan2_2_ti2v_5b_lpu_max/boundaries'
$test = 'compiler/tests/wan_boundary_runtime_test.py'
python $test patch --out "$base/patch_native"
python $test text --out "$base/text"
python $test fourier --out "$base/fourier"
python $test fourier --shared-timestep --out "$base/fourier_shared"
python $test fourier --replay-fourier "$base/fourier" --out "$base/fourier_replay"
python $test time --out "$base/time"
python $test head --out "$base/head"
```
