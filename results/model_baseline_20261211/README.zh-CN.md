# SOFTWARE 主线迁移前模型基线

冻结于 2026-12-11。测试脚本和历史证据取自 SOFTWARE `1f4dff59d571f9baef1cbe12b172f87bf273a0c4` 的 Git 归档（`source/`）。迁移前硬件取自 CMODEL `e2b409be09ada18e78f0fd40a30d579e6bb3b65a`（`hardware/`）。迁移目标为 CMODEL `274d4c4`。本目录保存可版本化的清单、测试命令和实测记录。本机详细编译日志、权重及设备产物位于原 SOFTWARE 工作区的 `out/model-baseline-1f4dff5/`。

## 历史数值验收

| 模型及固定权重 | 输入、比较方法及已验证范围 | 历史证据 |
|---|---|---|
| DeepSeek-V4.1-Flash-1017，`1bae0e1088993b9b82de08f59de5be5a34e42170` | MEM32 的 L0 mHC 使用四路不相等的 BF16 residual，S32、hidden 5120、20 轮 Sinkhorn。相对 L2 ≤ 0.01、cosine ≥ 0.9999，行列和相对参考误差 ≤ 0.01。SWA 另检 RoPE 和投影。L20 文档记录从四路输入至 MoE 输入的分段运行。CSA2 有独立合成分数和索引验收。 | [mHC 运行](../../results/mem_parameterization/mem32/deepseek_mhc/summary.json) · [SWA](../../results/mem_parameterization/mem32/deepseek_swa/summary.json) · [L20/L21 路径及命令](../../docs/deepseek-v41-decoder-validation.md) · [CSA2](../../results/csa2_top512/compiler_e2e_validation.json) |
| DiT / Wan2.2-TI2V-5B，`921dbaf3f1674a56f47e83fb80a34bac8a8f203e` | LPU-MAX，官方第 0 层权重，seed 42，视频 S120/S360，文本 512。输出 FP32，按硬件顺序的独立 W8 参考逐元素比较，绝对容差 2e-5、相对容差 0.008、相对 L2 ≤ 0.001。两种长度均零超差。历史 output-ready 为 1,768,617 / 3,572,091 拍。 | [整块验收与命令](../../results/wan2_2_ti2v_5b_lpu_max/full_block_acceptance.md) · [LPU32 的两个集成失败](../../results/wan2_2_ti2v_5b_lpu32/pre_ffn_acceptance.md) |
| MiniMax-H3 FL2VA，`12253298adb81e36757eabebb81d2ba1c0cc70cc` | LPU-MAX，官方 VAE 边界权重，seed 20261130。2×1×3 和 2×2×3 网格各有 input/output 两项。硬件顺序 W8 参考逐元素容差 2e-5 + 0.008×绝对参考值，相对 L2 ≤ 0.001。四项历史最大绝对误差均为 0。2×1×3 输入端输出为 11×2048，历史 output-ready 为 7,088 拍。 | [输入输出、命令、范围](../../results/minimax_h3_fl2va_lpu_max/video_vae/README.md) · [本机权重来源](minimax-weights.json) |
| Qwen3.5-0.8B，`2fc06364715b967f1860aea9cf38778875588b17` | 官方层、S32 prefill，decode 从设备产生的 recurrent/Conv 或 KV 状态继续一步。MEM32 线性层的 FP32 NumPy 参考采用相同 W8A16 权重，NRMSE ≤ 0.03、cosine ≥ 0.999。线性层和 full-attention 层分别记录。 | [线性层](../../results/mem_parameterization/mem32/qwen35_linear/summary.json) · [状态续算](../../results/mem_parameterization/mem32/qwen35_linear_decode/summary.json) · [全注意力](../../results/mem_parameterization/mem32/qwen35_planar_full_attention/summary.json) |
| GLM-4-9B，`8cd2b585357ba9e702647ac4e6fa4fafe5cc7bee` | 官方层 0 和前 32 个 embedding 行，S32 prefill，再对 batch1、past32/current1 检查 hidden 和 KV。MEM32 decode 的 NRMSE ≤ 0.05、cosine ≥ 0.999、新 KV 相对 L2 ≤ 0.03，历史 KV 要求逐位相同。 | [prefill](../../results/mem_parameterization/mem32/glm_planar_prefill/summary.json) · [decode](../../results/mem_parameterization/mem32/glm_decode/summary.json) |

三模型七配置的 84 项历史数值记录跨 20/24/28/32/36/40/44 个 MEM slices。另一次交付复核比较了 84 组程序和输入的等价性，其记录标注 CMODEL `36aacdc`。本表沿用每份报告自己的硬件配置、计时窗口和容差。主线保留的宿主参考、静态编译、单算子、单层和文件交接均按原范围解读。[历史数值清单](../../results/mem_parameterization/three_model_20_44/acceptance.json) · [交付复核](../../results/mem_parameterization/three_model_20_44/delivery_validation.json)

[盘点索引](inventory.json) 含按五个模型命名的测试及辅助源码、相关文档、逐项历史摘要的 SHA256 和仓库内路径。索引保留原始状态。Wan MAX 的两份 GELU 摘要通过 `mismatches` 记录数值，另有一份 overlap 结果标记 `running`。CSA2 的验证或性能记录使用各自的检查字段。权重版本、更多算子覆盖及原始命令可回查索引所列文件。

## 本次复跑与迁移前阻塞

测试脚本统一来自 SOFTWARE `1f4dff5`。该版本使用旧 CMODEL `e2b409b` 构建时，LPU32 的 Tensor lowering 在 `fixed_task_ports.hpp` 引用了缺少定义的 `MoeTilePorts` / `MoeTilePort`。LPU-MAX 的 runtime 首先触发 CSA2 对 4×8 lanes、MXM 尺寸和 SRAM scratch 地址的静态断言。独立构建 LPU32 的运行器和路由测试成功。这两个完整工具链的构建失败均发生在切换新 CMODEL 之前。

为复核模型数值，使用同一旧 CMODEL 分别从可构建的 SOFTWARE `2579cae` 编译 LPU32（`ref32`）及 LPU-MAX（`refmax`）工具。下表标明每项实际运行的范围。此次 LPU32 默认配置每半球有 52 个 MEM slices，历史 MEM32 用例为 32 个，二者周期须分别比较。

| 模型 | 工具及复跑范围 | 实测结果 |
|---|---|---|
| DeepSeek | 现有 `build-csa2-compiler` 编译并运行 CSA2，再单独换用 `1f4dff5` 的 LPU32 运行器 | 现有组合逐项通过 1,024 个分数和 512 个索引。主线运行器拒绝相同 SHA256 的计划，要求 FIFO full-tile SXM transpose。现有工具的源码提交未经确认，二进制和计划哈希已归档。 |
| DiT / Wan | `refmax`，GELU 尾块 3×321 | 全部 963 个 BF16 输出逐位一致，output-ready 为 1,535 拍。整块 S120/S360 结果见历史记录。 |
| MiniMax | `refmax`，官方 VAE 输入端，2×1×3 | 输出 11×2048，硬件顺序 W8 参考的最大绝对误差和相对 L2 均为 0。output-ready 为 6,985 拍，历史同网格记录为 7,088 拍。两份记录对应的工具链应分别追踪。 |
| Qwen | 主线 Python 参考及 LPU32 C++ 路由测试，另用 `ref32` 尝试两个缩小 decoder | DeltaNet prefill/decode 参考通过；Qwen3 路由器完成 32 tokens、256 次专家分派。分段 decoder 在 softplus 因 VXM group mux 失败，resident decoder 因 chain VXM 无法编码 explicit-SR 控制失败。两者均止于编译。 |
| GLM | 主线导入测试及 `ref32` 的合成 S32 dense causal prefill attention core | 导入通过。设备 context 相对 L2 为 0.0016132（上限 0.03），cosine 为 0.9999987。decode core 在构图时因中间 softmax 诊断要求 generic 策略而失败，layout 用例未满足两处 norm 均 materialize gamma 的断言。 |

[实测命令、二进制哈希、数值和失败摘要](runs.json)。后续迁移以同一输入、相同验证层级对比。Qwen、GLM 的历史官方权重整层验收保留在历史清单中，此次已有复跑范围在上表列出。

## 复跑约定

使用本机 Python、NumPy 和 PyTorch。运行 `replay.py` 时从空输出目录开始。脚本保存实际命令、进程退出码、日志和相关二进制哈希。在迁移后指定新的构建、profile 和测试源目录即可重放。DeepSeek 的 CSA2 和 Qwen 的缩小层从已编译工具取得目标，传入的 JSON 仅用于登记；这两项还须核对工具构建时的 `FTLPU_HARDWARE_CONFIG`。新目标的周期单列，数值按各自用例原判据比较。

本机工具链为 MSVC 19.44 Release、Ninja、已有 LLVM/MLIR，StableHLO 使用本机 `8a9a4f61`（在主线指针 `a2727e57` 上有一处 MSVC IFFT 构造修正）。旧 LPU32 为 4×8 lanes、8192 行/Bank；旧 LPU-MAX 为 20×16 lanes、2048 行/Bank。MiniMax 子集约 25.4 MB，SHA256 `0b9af67d33d8cf6c2c6421354c68056e069ef7ca4174012aa4e257c395c627ec`，与历史记录一致。MAX profile 的文件 SHA256 同样与历史记录一致。

| 重放名称 | 输入、参考和判据 |
|---|---|
| `deepseek` | CSA2 fixture，查询和键采用合成 BF16 数据，使用固定生成器；32 头、D128、1,024 个候选。运行器逐项验证 1,024 个分数和 512 个索引。主线另存有 16,384 候选规模的记录。 |
| `glm` | decode attention core，seed 56，两个独立请求、past32 + current1。独立 NumPy attention 输出相对 L2 < 0.03。更新后的 K/V 必须逐值相等，两个请求要分别通过隔离检查。 |
| `qwen` | Qwen3.5 缩小稠密 DeltaNet 单层，seed 3506，S32、hidden 64、FFN 128，W8A16。各阶段对照 NumPy；最终 residual 的 rtol 0.03、atol 0.008。运行时按阶段做 host 布局交接。 |
| `wan` | GELU 尾块，3×321 个 BF16，输入在 −16 和 16 间等距取值。硬件顺序的 CPU 参考与 CModel 输出逐个比较 BF16 位模式。 |
| `minimax` | 官方 VAE 输入端，固定 2×1×3 网格和种子；检查 6 个视频 token、4 个 register 和 1 个 CLS。权重、profile 和参考容差见上表。 |
| `qwen-reference` / `glm-import` | 分别验证 S32 prefill 与 32 次单步 decode 的 NumPy 状态一致性，以及 GLM 权重/bias、partial RoPE 与 IR 导入。两者均在 host 执行。 |

旧硬件目录可用 `git archive e2b409b` 导出。对 SOFTWARE 分别使用干净源码、独立的 32 和 MAX 构建目录，在 MSVC 开发者终端执行 CMake。配置时给出 `-G Ninja -DCMAKE_BUILD_TYPE=Release -DFTLPU_CMODEL_DIR=<旧硬件目录> -DFTLPU_HARDWARE_CONFIG=<对应的配置文件> -DMLIR_DIR=<MLIRConfig.cmake所在目录> -DLLVM_DIR=<LLVMConfig.cmake所在目录> -DFTLPU_STABLEHLO_SOURCE_DIR=<StableHLO源码>`。32 档需要构建 `ftlpu_compile ftlpu_opt ftlpu_graph_compile compiled_stage_file_runner csa2_indexer_radix_test`；MAX 档需要构建 `ftlpu_graph_compile ftlpu_opt ftlpu_translate compiled_stage_file_runner ftlpu_icu_program_export`。固定 MiniMax 权重子集的下载命令见上方 VAE 文档。

以下命令在本机原始基线工作目录执行；使用归档分支中的脚本时，将相对路径替换成对应的源码、构建、权重和输出路径。迁移复测时保留同名用例、输入和容差，向 `--source`、`--build`、`--target` 传入待验版本的真实路径，输出指向新的目录。安装了 PyTorch 和 NumPy 的 Python 可以直接执行；本机缓存依赖在 SOFTWARE 的 `.cache/frontend-python`，运行视频用例时将其加入 `PYTHONPATH`。

```powershell
python replay.py deepseek --source source --build ../../build-csa2-compiler --target hardware/config/ftlpu-lpu32.json --output rerun/deepseek
python replay.py deepseek --source source --build ../../build-csa2-compiler --runner-build build32 --target hardware/config/ftlpu-lpu32.json --output rerun/deepseek-main-runtime
python replay.py glm-prefill --source source --build ref32 --target hardware/config/ftlpu-lpu32.json --output rerun/glm-prefill
python replay.py glm --source source --build ref32 --target hardware/config/ftlpu-lpu32.json --output rerun/glm-decode
python replay.py qwen --source source --build ref32 --target hardware/config/ftlpu-lpu32.json --output rerun/qwen
python replay.py qwen-resident --source source --build ref32 --target hardware/config/ftlpu-lpu32.json --output rerun/qwen-resident
python replay.py wan --source source --build refmax --target hardware/config/ftlpu-max.json --output rerun/wan
python replay.py minimax --source source --build refmax --target hardware/config/ftlpu-max.json --weights weights/minimax-vae --output rerun/minimax
```
