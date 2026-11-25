# DeepSeek V4.1 Flash layer1：独立 Engram 计算段

本文记录首次计算段验收。后续接入 host hash＋C2C 查表，以及 pass 融合和
MXM/VXM 重叠的最新测试见 [host table lookup](deepseek_v41_host_table_lookup.md)。

本测试覆盖 `lookup embedding → Wkv projection → 四路相关门控 → 残差更新`。
不覆盖 tokenizer、设备端 n-gram hash/随机查表、token_mask、mHC、SWA 或 FFN，
不能据此宣称完整 Engram、layer1 或模型部署完成。

## 输入输出与精度

- 模型：`deepseek-ai/DeepSeek-V4.1-Flash-1017`，固定 revision
  `1bae0e1088993b9b82de08f59de5be5a34e42170`。
- Batch 1，seq32，四个 residual stream，每个 stream hidden=5120。
- X `[32,4,5120]`：确定种子的 BF16 输入；并非 layer0 实际输出。
- embedding `[32,6144]`：从官方表中读取的真实行，使用明确记录的合成 compressed-ID 序列。
  它是计算段的外部输入，不把 Python 查表计作设备算子。
- Wkv `[25600,6144]`：原始 E4M3FN 权重；每 32×32 块独立 E8M0 scale。
  保留 BF16 激活，权重在 MXM 入口反量化成 BF16，按 K32 做 FP32 累加。
- projection 输出 BF16，拆成 K `[32,4,5120]` 和共享 V `[32,5120]`。
- q_weight、k_weight `[4,5120]`：真实 BF16 参数。
- 门控中间值和 gate `[32,4]` 为 FP32；更新后的 X 为 BF16。
- 无持久状态。特殊 ALU 使用现有 LUT/FP16 查表入口精度，不宣称 FP32 数学库精度。

## 正式设备路径

Python 只导入逻辑输入、权重和独立参考；C++ 决定物理布局、分页和排程。

`block_fp8_projection` 复用 dense 的公共投影实现。`engram_gate` 是编译器的
模型语义节点，由 C++ 展开到已有 VXM 运算；CModel 没有新增模型级计算。
逻辑 indexed view 拆分 K/V，输出使用 native pieces；布局为普通 planar。
运行使用 raw-macro，导出实际执行的 runtime ICU program。

每个 token、每个 stream 的公式为：

```
r = rsqrt(mean(X²) + 1e-20) * rsqrt(mean(K²) + 1e-20)
s = sum(X * q_weight * k_weight * K) * r / sqrt(5120)
g = sigmoid(copysign(sqrt(max(abs(s), 1e-6)), s))
Y = BF16(X + g * V)
```

一条向量的 32 个 lane 对应 32 个 token，按 hidden 行归约；不会把四个 stream
合起来求 RMS。V 由四路共享读取。signed sqrt 通过既有 max/negate/reciprocal/
rsqrt 指令实现；sqrt 输入乘 64、输出除 8，避免 1e-6 被 FP16 FTZ 清零。

## 复现

在仓库根目录、Visual Studio x64 开发环境中构建：

```powershell
cmake --build build-ftlpu-vs2026-direct --config Release --target ftlpu_compile compiled_stage_file_runner ftlpu_icu_program_export --parallel 4
$env:PYTHONPATH='compiler/tools;compiler/tests'
python compiler/tools/import_deepseek_v41_engram.py --output results/deepseek_v41_flash_layer1_engram_prefill/weights --cached-index tmp/deepseek41_official_index.json
python compiler/tests/deepseek_v41_engram_test.py --gate-only --hidden 32 --build-dir build-ftlpu-vs2026-direct --target-config ../FTLPU-CMODEL/config/ftlpu-lpu32.json --output-dir results/deepseek_v41_flash_layer1_engram_prefill/gate_smoke
python compiler/tests/deepseek_v41_engram_test.py --weights results/deepseek_v41_flash_layer1_engram_prefill/weights --build-dir build-ftlpu-vs2026-direct --target-config ../FTLPU-CMODEL/config/ftlpu-lpu32.json --output-dir results/deepseek_v41_flash_layer1_engram_prefill/compute
```

依赖 NumPy、SymPy；无需 PyTorch。导入器使用可恢复的 HTTP Range 缓存，
`weights/provenance.json` 记录来源、张量形状、文件哈希和查表 fixture。

固定结果目录下的 `summary.json` 是验收状态，包含数值误差、运行时间、外存等待、
初始输入及诊断回读时间和工具哈希。`runtime.pipeline.csv` 为实际流水，
`runtime_icu_programs/index.csv` 索引各 ICU 的实际指令。

验收阈值在运行前固定：投影与指定 K32 顺序的 BF16 参考逐位一致；最终输出
relative L2 < 1%、cosine > 0.9999；gate max abs < 0.002；host_operations=0。
这些是 BF16 激活部署参考，不是官方 FP8 激活路径的逐位等价验证。

当前阶段优先验证真实尺寸功能。后续仍需连接设备查表、验证 token_mask、接入
layer0 真实输出与更广输入分布，再对门控链融合和 MEM 搬运做同条件性能比较。

## 真实尺寸门控隔离验证

在完整测试准备好参考投影后，可独立复现 VXM 门控：

```powershell
python compiler/tests/deepseek_v41_engram_test.py --gate-only --hidden 5120 --gate-fixture results/deepseek_v41_flash_layer1_engram_prefill/compute --build-dir build-ftlpu-vs2026-direct --target-config ../FTLPU-CMODEL/config/ftlpu-lpu32.json --output-dir results/deepseek_v41_flash_layer1_engram_prefill/gate_real
```

2026-11-17 结果：passed；输出 relative L2=0.00121224、cosine=0.999999265；
gate max abs=0.000550628。172,432 invocation cycles，host_operations=0。
该隔离测试使用参考 K/V 输入，不能代替完整 MXM→VXM 测试。

## 完整计算段验收（2026-11-17）

`compute/summary.json`：passed。MXM 投影与 BF16 激活、官方 FP8 权重反量化、
K32 顺序 FP32 累加参考逐位一致；最终输出 relative L2=0.00121224、
cosine=0.999999265；gate max abs=0.000550628，与隔离门控测试结果一致。

500 MHz、51.2 GB/s 配置下：

| 项目 | 周期 | 时间 |
| --- | ---: | ---: |
| 静态计算/排程区间，含片上搬运与排程空隙 | 2,938,811 | 5.877622 ms |
| 动态权重运行时等待 | 20,993 | 0.041986 ms |
| 初始数据读入 | 204,592 | 0.409184 ms |
| 从初始读入到计算结束（含外存开销） | 3,164,396 | 6.328792 ms |
| 诊断回读 | 56,637 | 0.113274 ms |

80 次动态权重预取，共 157,286,400 bytes；81 execution epochs；
host_operations=0；native output archive copies=0。
实际 ICU 导出共 232 个文件，其中 140 个 active，含 1,340 条 MEM_WRITE_SYNC
和 1,308 条 SYNC。这里的计算时间不是单纯 MXM/VXM 活跃周期，不能直接当作利用率。

- [实际 runtime pipeline](http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/results/deepseek_v41_flash_layer1_engram_prefill/compute/runtime.pipeline.csv)
- ICU 文件索引：`results/deepseek_v41_flash_layer1_engram_prefill/compute/runtime_icu_programs/index.csv`
- 精确配置快照：同目录 `target_config.json`；源输入/编译器/程序哈希：`artifact_hashes.json`。

本轮是首次独立 Engram 功能验收，没有同范围优化前基线；门控隔离测试排除了投影，
不能把它当作完整计算段的性能对照。尚未覆盖零均方值、极小幅度等特殊 ALU 边界输入，
当前通过结果仅代表已记录输入 fixture，不宣称任意输入分布均通过。
