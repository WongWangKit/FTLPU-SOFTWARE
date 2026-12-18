# Kernel 前端迁移验证

## 主线合并复核（2026-12-18）

合入 `19a47ab` 和 `d362c64` 后，使用 CModel `09374a5`、`ftlpu-max.json`、FIFO、VS 2026、Ninja Release 和独立目录 `build-kf18-merge`。本次只复核单次调用的 BF16 输入矩阵乘，输出为 FP32，无持久状态。Qwen3.5 仅取 0.8B 第 0 层 in_proj_a 的前 128 个归约元素。两个输入都走 torch.export、Kernel、公共后端和 raw-macro CModel，`host_operations=0`。Qwen 参考按导出器记录的 NMX2 Compute 运行和每 tile 16 lane 的顺序累加，逐字节比较。

```powershell
$b = "build-kf18-merge"
python -B compiler/tests/aten_import_test.py --build-dir $b --target-config ../FTLPU-CMODEL/config/ftlpu-max.json --out "$b/aten_verified" --device-case matmul --device-case qwen35_slice --qwen-weights tmp/models/Qwen3.5-0.8B-layer0/model.safetensors
python -B compiler/tests/test_native_icu_export_check.py
```

`aten_verified/{matmul,qwen35_slice}/` 内有 `runtime.pipeline.csv`、`runtime_icu_programs/native_mxm_runs.csv`、实际镜像 `actual.runtime.ftlpu` 和输出。以下每对数值均为含外存 / 净窗口。总窗口从第 0 拍装载起，净窗口为设备调用区间，调用内无空闲等页。MXM 按 4 单元、VXM 按 16 槽、有效 MAC 按每 MXM 每拍 320 × 320 计算。两项的窗口及利用率与下方同输入的合并前记录一致。

|算子 M×K×N|精确项|窗口拍数|净区间|MXM Compute 区间|MXM %|VXM %|有效 MAC %|另计回读拍|
|---|---:|---:|---|---|---:|---:|---:|---:|
|ATen MatMul 8×128×8|64|1228 / 659|[569,1228)|[1103,1111)|0.162866 / 0.303490|0 / 0|0.001629 / 0.003035|170|
|Qwen3.5 32×128×16|512|1416 / 715|[701,1416)|[1267,1299)|0.564972 / 1.118881|0 / 0|0.011299 / 0.022378|436|

**范围限制**　保留默认完整测试。将上述选择参数分别替换为 `--device-case linear` 或 `--device-case fx_sdpa`，并使用独立输出目录，可复现带偏置 Linear 和视频 SDPA 仍发射已退役分布式计算队列的问题。两者在编译阶段失败，尚无合并后设备数值。15 项 CTest 中 14 项通过，`program_load_runtime_test` 的 BARR 权重夹具在 MAX 上违反 SRAM 几何要求。`triton_native_device_test` 要求 32 通道，未在 MAX 上执行。6 项原生 ICU 导出检查通过。

## 合并前的验证

> 以下为合并前的本地验证记录，含并行开发中的后端改动。不能据此推断合并后原生 NMX2 路径的覆盖范围或性能。

2026-12-18 在 Windows x64、VS 2026、Ninja Release、LLVM/MLIR 上使用独立目录 `build-kernel-only`。软件仓库 `8d5d9c2` 和 CModel `09374a5` 均含本地改动。LPU-MAX 使用 `../FTLPU-CMODEL/config/ftlpu-max.json`，SHA-256 为 `ab2cd9ebc585dac6af0095de097b3166f60c55eb89e6db6b2f75cc21ad9dcd73`。旧基线为软件 `d213134` 和 CModel `c5ba286` 的本地构建。

## 复现

从软件仓库根目录按[前端说明](../../compiler/FRONTENDS.zh-CN.md)依次执行构建、QK 回归和两条视频命令。数值测试使用本地 PyTorch CPU 环境与 Qwen3.5 第 0 层权重。构建前没有检出旧前端子模块。检查 `build-kernel-only/build.ninja` 确认不包含旧库。补充命令如下。

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
ctest --test-dir build-kernel-only -C Release --output-on-failure -R '^(kernel_frontend_test|kernel_matmul_320_to_ftlpu_kernel_mlir_test|smollm2_135m_attention_kernel_ir_test|lpu_target_bandwidth_test|model_test_entrypoint_test|hf_frontend_protocol_test|glm4_decoder_importer_test|dense_decoder_family_importer_test|qwen3_0_6b_importer_test|qwen3_5_importer_test|qwen3_moe_importer_test)$'
ctest --test-dir build-kernel-only -C Release --output-on-failure -R '^native_projection_device_test$'
$env:PYTHONPATH = (Resolve-Path tmp/kernel-migration/deps).Path
& D:/Apps/anaconda3/envs/ccc/python.exe -B compiler/tests/frontend_archive_test.py --backend-tool build-kernel-only/compiler/ftlpu_opt.exe
python -B results/kernel_frontend/verify.py
```

前 11 项 CTest 与原生投影设备测试通过。Windows 的 NumPy/MKL 在 pytest 捕获文件描述符时曾间歇报错，改用 `--capture=sys` 后协议测试连续通过。直接执行协议测试时 39 项通过，2 项因可选依赖跳过。归档测试使用 PyTorch 2.7.1 和临时安装的 ml_dtypes 0.7.0，已安装依赖时省略 PYTHONPATH 行。FP32 与 BF16 Linear 均完成保存、重载和数值复核，后者还验证了图导入及 Plan 生成。

`verify.py` 针对本机存档，必须保留本次和基线的回归目录。它核对文件摘要、ICU 程序、设备输出、运行流水和利用率。新跑的回归使用新的时间戳目录。

## 真实 raw-macro CModel

所有结果均为独立调用，无持久 KV 状态，host operations 为 0。QK 是 BF16 Q 乘 BF16 K 的转置，输出 FP32，尚未缩放。视频使用 BF16 Q/K/P/V、FP32 打分、Softmax 和累加，输出 BF16，随机种子 7124。下表各对数值按含外存 / 净窗口排列，利用率单位为百分比。总窗口从输入装载至输出就绪，净窗口为调用并集减去明确的空闲等页时间，本次调用内空闲等页均为 0。按实际流水统计 4 个 MXM 和 16 个 VXM 槽，有效 MAC 使用逻辑乘加数除以 `4 × 320 × 320 × 窗口拍数`。最后的诊断回读单列。

|入口和逻辑形状|精确项|周期|MXM %|VXM %|有效 MAC %|回读拍|
|---|---:|---:|---:|---:|---:|---:|
|H3-JOINT-QK-MAX 8×128×8|64|2737 / 516|0.073073 / 0.387597|0 / 0|0.000731 / 0.003876|212|
|Q4-QK-MAX 4×128×513|2052|5089 / 832|0.039300 / 0.240385|0 / 0|0.012601 / 0.077073|212|
|DS-QK-MAX 32×128×513|16416|5231 / 860|0.305869 / 1.860465|0 / 0|0.098069 / 0.596512|1200|
|ATen MatMul 8×128×8，FP32|64|1228 / 659|0.162866 / 0.303490|0 / 0|0.001629 / 0.003035|170|
|ATen Linear 32×64×32，含偏置，BF16|1024|1870 / 1184|0.427807 / 0.675676|0.213904 / 0.337838|0.008556 / 0.013514|372|
|Qwen3.5 投影切片 32×128×16，FP32|512|1416 / 715|0.564972 / 1.118881|0 / 0|0.011299 / 0.022378|436|
|图与 ATen SDPA 各一次，Q=9，KV=327，D=64|各 576|33343 / 29007|0.341151 / 0.392147|0.983340 / 1.130331|0.002758 / 0.003171|176|
|同形视频旧基线，两个入口|各 576|35770 / 31434|0.318004 / 0.361869|0.916620 / 1.043058|0.002571 / 0.002926|176|

[QK 对照和实测路径](comparison.json)中各 `path` 相对软件仓库。三个 QK 项的输出、程序、实际流水与每项 17 个 ICU 文件均与旧基线一致。[图入口对照](graph_performance.json)中的键相对此目录。MatMul、Linear 和权重切片的输出、程序和流水摘要未变。两条视频路径实际执行的 55 个 ICU 二进制文件逐一相同，输出也与旧基线一致。视频程序和周期有变化，同期公共后端有改动，无法单独归因于前端。

各实测目录内有 `runtime.pipeline.csv`、`pipeline.html`、`actual.runtime.ftlpu` 和 `runtime_icu_programs/index.csv`。本机可查看 [H3 流水](../../out/model-regression/20261218T063141398303Z/H3-JOINT-QK-MAX/data/pipeline.html)、[H3 ICU](../../out/model-regression/20261218T063141398303Z/H3-JOINT-QK-MAX/data/runtime_icu_programs/index.csv)、[视频流水](video/pipeline.html)与[视频 ICU](video/runtime_icu_programs/index.csv)。

## 覆盖边界

另测独立 FP32 Softmax [32,64]，捕获、归档和 Kernel 导入通过。LPU-MAX 在 Plan 阶段报告 `softmax.q0.prob0.token_major` 缺少交接和布局，未执行设备数值测试。此限制与完整视频 Attention 的执行路径分开记录。

[21 个样例](fixtures.json)按旧导入器输出与新输入规范化后的函数体比较，排除模块级目标属性，摘要全部相同。SmolLM2、Qwen2.5、Qwen3 和通用 decoder 的新生成图通过 Plan 检查。Qwen3 生成结果与旧样例经规范化后完全相同。上述结果不涵盖完整模型、持久状态或完整视频生成。

在同一 LPU-MAX 上另跑下列 5 项，保留原断言，均失败。对同一 Kernel 输入用旧编译器重跑也得到相同诊断。Depthwise Conv1d 结果分配超出 MEM，Gated Delta Rule 固定端口要求 32 lanes，320×320 INT8 的 Tensor、Stream、Command 三项均无法在东半球分配参数 0。

```powershell
ctest --test-dir build-kernel-only -C Release --output-on-failure -R '^(kernel_matmul_320_to_ftlpu_(tensor|stream|command)_mlir_test|depthwise_conv1d_direct_lowering_test|gated_delta_rule_ir_lowering_test)$'
```
