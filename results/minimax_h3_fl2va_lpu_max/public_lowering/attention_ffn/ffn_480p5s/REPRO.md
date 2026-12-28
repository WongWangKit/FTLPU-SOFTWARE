# H3 第 0 层 FFN 的 480p 五秒输入

[全长结果](automatic/RESULTS.md)和[自动分块步骤](automatic/REPRO.md)对应一层无状态 FFN。输入、输出均为 BF16 [14896, 5376]。序列长度来自本例的 832×480 视频、音频和[提示词](prompt.json)。默认激活为固定种子 12253298 的合成数据。官方 BF16 权重在本地量化为 W8，Up 和 Gate 分开定标。原始权重与输入的 SHA256 记录在 [full.json](full.json)，其中 output 是早期 FP64 参考摘要，当前验收使用[原生顺序参考](automatic/exact-reference.json)。

## 在干净工作树重建

从 FTLPU-SOFTWARE 根目录运行，以下示例使用 VS 2026 x64 开发环境、PowerShell 7 和 Ninja。指定配套的 LLVM、MLIR 构建与 CModel。历史实跑使用当时本机的 ftlpu-max.json，当前 CModel 的 e0a63a78 提交将同一配置保存在 ftlpu-max-fifo32.json。核对配置摘要可避免误用 16 深度的默认档。

~~~powershell
$s=(Get-Location).Path
$cm=(Resolve-Path ../FTLPU-CMODEL).Path
$t="$cm/config/ftlpu-max-fifo32.json"
if ((Get-FileHash $t).Hash -ne '6831C87EE9BCFC01F9BD148CC99A6553BAEF719C997F9DA9C50F41B4E246ADD3') { throw 'Target differs' }
$b="$s/build-h3-rows"
$llvm="$s/build-mlir-vs2026/lib/cmake"
cmake -S . -B $b -G Ninja -DCMAKE_BUILD_TYPE=Release "-DFTLPU_CMODEL_DIR=$cm" "-DFTLPU_LLVM_SOURCE_DIR=$s/third_party/llvm-project" "-DFTLPU_MLIR_DIR=$llvm/mlir" "-DMLIR_DIR=$llvm/mlir" "-DLLVM_DIR=$llvm/llvm" "-DFTLPU_HARDWARE_CONFIG=$t" -DFTLPU_DDR_TIMING=BANKED -DFTLPU_EXPERIMENTAL_PAGE_HOLD=ON -DFTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL=ON -DFTLPU_EXPERIMENTAL_VXM_COLUMNS=ON -DFTLPU_EXPERIMENTAL_VXM_FP32_IO=ON
if ($LASTEXITCODE) { throw 'CMake configuration failed' }
cmake --build $b --target ftlpu_opt ftlpu_compile ftlpu_icu_program_export resident_stage_pair_runner -j 3
if ($LASTEXITCODE) { throw 'Build failed' }
~~~

## 导出完整 Kernel

自行准备 [MiniMax-H3 固定版本](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc) 的第 0 层 FFN 权重与 tokenizer。用独立空目录保存此次运行。在下文和自动分块步骤中统一替换缓存、构建和产物路径。原测试使用 PyTorch 2.7.1 CPU、NumPy 2.2.6、safetensors 0.8、ml_dtypes 0.7、tokenizers 0.23.3。

~~~powershell
$o='results/minimax_h3_fl2va_lpu_max/public_lowering/attention_ffn/ffn_480p5s'
$w='D:/ftlpu-test-archive/h3-ffn-480p5s-recheck'
$cache='D:/Downloads/FTLPU-model-cache/minimax_h3_fl2va'
$py='D:/Apps/Anaconda3/envs/ccc/python.exe'
$source=@('--weights',"$cache/block0_ffn",'--out',$w,'--prompt',"$o/prompt.json",'--tokenizer',"$cache/tokenizer/tokenizer.json",'--opt',"$b/compiler/ftlpu_opt.exe")
& $py -B compiler/tests/h3_ffn_video_request.py @source
if ($LASTEXITCODE) { throw 'Logical Kernel verification failed' }
& $py -B compiler/tests/h3_ffn_video_request.py @source --target-config $t --plan-rows 14896
~~~

第二条命令先绑定输入并生成 `plan14896/bound.kernel.mlir`，随后尝试不分段的单图规划。原版单图在 Plan 阶段[拒绝](plan14896.json)。若同样触及容量限制，核对绑定文件和日志后，以该 Kernel 作为自动分块入口。完整验收需要自动分块编译成功并对所有请求进行数值和流水核验。

真实激活可另建目录，两次导出都传 `--input`。输入为同一请求、同一步、同一条件分支在 FFN 前调制之后的连续小端 BF16 数据，共 160,161,792 字节。替换输入后须重算参考并单独登记来源。
