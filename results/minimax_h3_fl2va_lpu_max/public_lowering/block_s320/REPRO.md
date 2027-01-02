# 复现 H3-BLOCK 的 S320 测试

只执行第 0 层一次。输入是固定种子的合成 BF16 hidden，32 个文本、32 个音频、256 个视频 token。六个包在同一进程顺序执行，权重经 W8 分块量化。层外预计算固定位置和 AdaLN 表，层内所有激活和残差走真实指令，没有跨次调用状态。

## 固定文件与环境

- FTLPU-SOFTWARE 的编译器、运行时和设备测试入口对应 `111143e454c3459a4a3eb60ad9ade6889f781918`。固定输入诊断和控制组重放脚本对应 `ecb84c8392ed6655996e67fc41edec129b01ecc3`。离线 Viewer 对应 `5378fe0751ed793f74ca2d546f468a670134b1c8`，列视图核验对应 `7fd82338b683a7fb899ed4469bec996421500670`。FTLPU-CMODEL 为 `e0a63a78cec8928f4b67e06735719ac698756e5b`。配置 `config/ftlpu-max-fifo32.json` 的 SHA-256 为 `6831c87ee9bcfc01f9bd148cc99a6553baef719c997f9da9c50f41b4e246add3`。
- 使用 [MiniMaxAI/MiniMax-H3 的固定版本](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc/transformer) 中的 `transformer/config.json` 和 `diffusion_pytorch_model-00001-of-00014.safetensors`。只读时间编码与第 0 层所需的 16 个张量。`manifest.json` 给出源数据摘要。稀疏缓存同时核对 `.ranges` 的连续覆盖和分块摘要。
- 主机为 Windows，使用 MSVC 14.51、Ninja、Release、CPython 3.12.11、PyTorch 2.7.1+cpu、NumPy 2.2.6、safetensors 0.8.0。使用仓库的 MLIR 与 LLVM 安装。官方参照使用 [Diffusers f53d5520](https://github.com/huggingface/diffusers/tree/f53d552036a0d1bd5570782a39cd40cfabf112bc)，源码目录内含 `src/diffusers`。保留 LF 换行以复验源码摘要。CPU 的 SDPA 选择 math 路径，固定三线程。Andromeda 使用 Ubuntu、G++ 11.4.0、CMake 3.22.1、Python 3.10.12。
- 下列命令从 SOFTWARE 根目录开始。`$R` 用新的绝对路径。请将已取得的同版本模型、Diffusers、构建目录及 CModel 路径写入对应的环境变量。`H3_TRANSFORMER` 指向包含 `config.json` 和权重分片的 `transformer/` 目录。使用未设置其他 `FTLPU_*` 覆盖项的开发者终端。所有结果以命令成功退出和本次文件摘要为准。运行目录和 CPU 用时会影响个别元数据文件的摘要。

## 构建与金标

```powershell
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true
$R = $env:H3_WORK
$M = $env:H3_TRANSFORMER
$B = $env:MAX_BUILD
$C = $env:CMODEL_ROOT
$T = "$C/config/ftlpu-max-fifo32.json"
$S = (Get-Location).Path
$A = "$S/results/minimax_h3_fl2va_lpu_max/public_lowering/block_s320"
$test = "$S/compiler/tests"
$env:PYTHONPATH = "$S/compiler/tools;$test;$S/tools"
$env:OMP_NUM_THREADS = "3"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "3"
New-Item -ItemType Directory -Path $R
cmake -S . -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DFTLPU_BUILD_COMPILER=ON "-DFTLPU_MLIR_DIR=$env:MLIR_DIR" "-DLLVM_DIR=$env:LLVM_DIR" `
  "-DFTLPU_CMODEL_DIR=$C" "-DFTLPU_HARDWARE_CONFIG=$T" -DFTLPU_DDR_TIMING=BANKED `
  -DFTLPU_EXPERIMENTAL_PAGE_HOLD=ON -DFTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL=ON `
  -DFTLPU_EXPERIMENTAL_VXM_COLUMNS=ON -DFTLPU_EXPERIMENTAL_VXM_FP32_IO=ON
cmake --build $B --target ftlpu_compile ftlpu_opt resident_stage_pair_runner ftlpu_icu_program_export planar_ddr_link_test
Push-Location $R
cl.exe /O2 /nologo /std:c++20 /EHsc /fp:precise /arch:AVX2 /openmp /LD "$test/h3_ffn_reference_dot.cpp" /Fe:native_dot.dll
Pop-Location
python -B "$test/h3_ffn_reference_dot_test.py" --library "$R/native_dot.dll"
python -B "$test/h3_block_inputs.py" --weights $M --out "$R/fixture"
python -B "$test/h3_block_reference.py" --weights $M --fixture "$R/fixture" --library "$R/native_dot.dll" --out "$R/ref"
$base = $env:PYTHONPATH
$env:PYTHONPATH = "$env:DIFFUSERS_ROOT/src;$base"
$env:HF_HUB_OFFLINE = "1"
python -B "$A/layout_check.py" --weights $M --fixture "$R/fixture" --out "$R/layout.json"
python -B "$test/h3_block_diffusers_check.py" --weights $M --fixture "$R/fixture" --reference "$R/ref" `
  --out "$R/official-layer.json" --isolated "$R/isolated.json"
$env:PYTHONPATH = $base
python -B "$test/h3_block_attention_diagnostic.py" --weights $M --fixture "$R/fixture" --reference "$R/ref" `
  --library "$R/native_dot.dll" --isolated "$R/isolated.json" --out "$R/attention-diagnostic.json"
```

`h3_block_reference.py` 从 hidden 独立算到最后一次残差。原生参考按 16 lane 共指数点积、FP32 累加、原生归约和舍入位置计算。每次矩阵乘另用整数实现检查首末元素。官方 BF16 和 W8 反量化参照各自独立前向一次，用原版 `MiniMaxH3TransformerBlock` 的六处输出验证。`--isolated` 只在另一次 CPU 诊断中固定投影两端，用于区分投影误差和残差舍入。它不写任何设备输入。`h3_block_attention_diagnostic.py` 要求重算的全部 FP32 O 与 W8 原生参考逐位一致，再单独改变 QK 点积、softmax 或 PV 路径。各次诊断都从同一份输入出发，差异不可相加。

## 编译和装包

```powershell
python -B "$test/h3_block_compile.py" --weights $M --fixture "$R/fixture" --target $T --build $B --out "$R/imported"
python -B "$test/h3_block_link.py" "$R/imported" --bundle "$R/launch.tgz"
python -B "$test/h3_block_import_check.py" --compiled "$R/imported" --fixture "$R/fixture" --reference "$R/ref" --out "$R/import-audit.json"
```

六段分别经过 `torch.export`、统一前端 `export_model`、Kernel、Plan、Tensor、Stream、Schedule、Command 和 raw-macro 编码。逐段的 `commands.jsonl` 保存命令。第一次用 `--emit-plan`，再用 `--input-plan --emit-device-tasks --verify-icu-issues`。关键选项是 `--icu-compression raw-macro --sxm-architecture fifo --mxm-execution ws --projection-paging bandwidth --require-resolved-handoffs`。编译时动态边只用全零形状占位，打包时检查占位内容、逻辑列范围与 Plan 视图，拒绝用输入文件替代动态边。`launch.json` 逐文件固定全部六包、任务、绑定清单与外部输入。重编的 SHA 以本次清单为准，编译器与导出路径也记录在本地命令文件。

两个直接 Kernel 对照使用单独的 `block-vector-controls.tgz`。它只含四个向量测试图、原始 Plan、逻辑依赖和摘要，SHA-256 为 `248263f17ea0684973d801e16c36a8ee2e7ea268dde71a6955bc116f67406cec`。原件在 `andromeda:timesintelli/h3-block-1228/block-vector-controls.tgz`。将它放到 `$A` 下并对照摘要。第一条重放未融合的四个向量 Plan，第二条使用同一逻辑图重新生成融合 Plan。两条都复用上述同一对投影设备包并核对每个文件的摘要。这两个对照只验证后端策略。主结果要求六次 PyTorch 导入全部成功。

```powershell
$common = @("--compiled","$R/imported","--archive","$A/block-vector-controls.tgz","--build",$B,"--target",$T,"--fixture","$R/fixture")
python -B "$test/h3_block_controls.py" @common --out "$R/unfused" --unfused --bundle "$R/unfused.tgz"
python -B "$test/h3_block_controls.py" @common --out "$R/fused" --bundle "$R/fused.tgz"
```

## 单进程实跑

将本次要运行的归档传至 Andromeda 的独立工作目录。`S` 为同版本 SOFTWARE，`C` 为匹配的 CMODEL。`R` 指向 Linux 的工作目录。运行时只读输入和原生程序，CModel 执行不需要 CPU 参考。离线评估可在执行结束后单独完成。

```bash
set -euo pipefail
T="$C/config/ftlpu-max-fifo32.json"
cmake -S "$S" -B "$R/b2" -DCMAKE_BUILD_TYPE=Release -DFTLPU_BUILD_COMPILER=OFF \
  -DFTLPU_CMODEL_DIR="$C" -DFTLPU_HARDWARE_CONFIG="$T" -DFTLPU_DDR_TIMING=BANKED \
  -DFTLPU_EXPERIMENTAL_PAGE_HOLD=ON -DFTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL=ON \
  -DFTLPU_EXPERIMENTAL_VXM_COLUMNS=ON -DFTLPU_EXPERIMENTAL_VXM_FP32_IO=ON
cmake --build "$R/b2" --target resident_stage_pair_runner ftlpu_icu_program_export \
  planar_ddr_link_test weight_ddr_layout_test -j5
mkdir "$R/imported"
tar -xzf "$R/launch.tgz" -C "$R/imported"
cd "$R/imported"
"$R/b2/runtime/weight_ddr_layout_test"
"$R/b2/runtime/planar_ddr_link_test" msa attention res1 mlp ffn res2
bash "$S/compiler/tests/h3_block_run.sh" "$R/b2/runtime" batch1
```

对照运行可将 `FTLPU_DISABLE_DDR_HANDOFF_BATCH=1` 传给脚本并换用全新执行目录。同样方式在 `unfused.tgz` 和 `fused.tgz` 的解压根目录运行。实测前三个对照使用批处理改动前的 runner `e2dbcc4a64fd`，可在原始目录 `b/runtime` 找到。最后一版用 `b2/runtime` 的 `b6f471a514c2`。两版使用同一 CModel 和导出工具 `b7c4d9d657bd`，未将环境变量回放冒充原二进制实测。

脚本先逐个检查全部输入摘要，再用一次 `resident_stage_pair_runner --package` 传入六组三元组。每一组含 `model.ftlpum`、`launch.txt`、新的输出目录。`@embedded` 使用包内权重。`@ddr-columns` 使用已提交的 DDR 输出和静态列号。五次中间写回都要供后续 DMA.Load 读取，输出的诊断文件不参与传递。`task0/actual.runtime.ftlpu` 为链接后程序，`task0/icu` 是结合真实 pre-execution 导出的 ICU，`actual.ddr_store_icu.tsv` 记录中间写回时执行的程序。

## 从实测记录重新核算

把各轮的运行目录与各自的 `launch.json` 一起取回，保持目录层级。下面以 `$R/actual/imported/batch1` 为例，紧邻的父目录中放 `launch.json`。

```powershell
$run = "$R/actual/imported/batch1"
python -B "$test/h3_block_bindings_test.py" $run
python -B "$test/h3_block_evidence.py" $run --ref "$R/ref" --out "$R/summary.json" `
  --trace "$R/runtime.pipeline.csv" --ranges "$R/ranges.json" --icu-index "$R/icu-index.csv"
python -B "$A/review.py" --run $run --ref "$R/ref" --official "$R/official-layer.json" --measured "$R/summary.json" --out "$R/check.json"
python -B "$A/timeline.py" --run $run --measured "$R/summary.json" --out "$R"
python -B tools/pipeline_viewer/standalone.py "$R/runtime.pipeline.csv" "$R/pipeline.html" `
  --title "H3 · S320" --ranges "$R/ranges.json" --metrics "$R/summary.json"
node tools/pipeline_viewer/standalone_test.cjs "$R/runtime.pipeline.csv"
```

`timeline.py` 由 trace 重新计算页传输和实际发令的交集，并按 load 地址核对来源。输出 `phases.csv`、`links.csv` 和 `pages.csv`。若多页共享停点，`additional_wait` 只收录本页比前一到达时刻额外增加的等待。重新核对时保留文件换行和目录层次。实测的 Linux 核算环境为 Python 3.11.7 和 NumPy 1.26.4。

可直接用四个实跑归档复核。对照归档需要各自独立的父目录，防止不同清单互相覆盖。在下列命令前先按 [README](README.md) 比对 SHA-256。`$env:H3_ARCHIVES` 指向四个包所在目录。主组 `batch-observed.tgz` 解压到 `$R/actual/imported` 后即可使用上一节的命令。其余三组如下。

```powershell
foreach($pair in @("unfused/live1","fused/run1","frontend/run1")){
 $label, $leaf = $pair.Split("/")
 $directory = "$R/actual/$label"
 New-Item -ItemType Directory -Path $directory
 tar -xzf "$env:H3_ARCHIVES/$label-observed.tgz" -C $directory
 $extra = @()
 if($label -eq "unfused"){$extra += "--unfused"}
 python -B "$test/h3_block_bindings_test.py" "$directory/$leaf"
 python -B "$test/h3_block_evidence.py" "$directory/$leaf" --ref "$R/ref" --out "$R/$label.json" @extra
 python -B "$A/timeline.py" --run "$directory/$leaf" --measured "$R/$label.json" --out "$directory"
}
python -B "$A/review.py" --run $run --ref "$R/ref" --official "$R/official-layer.json" --measured "$R/summary.json" `
  --out "$R/comparison.json" --controls "$R/unfused.json" "$R/fused.json" "$R/frontend.json"
```

脚本复算两处残差和三种模态的逐项差异，独立检查输入、投影程序及双窗口分解。命令成功只表示核算完成，原始 BF16 和 W8 CPU 的误差判定保存在 `end_to_end_threshold_pass` 和 `residuals`。

在当前版 Edge 或 Chrome 中直接打开 `pipeline.html`。文件内含实际 CSV、资源脚本、指标和区间选择器，无需 HTTP 服务。每个标为 execution 的区间只裁去该段的装载和输出传输，保留页等待。切到全程可查看包间传输和最后的诊断回读。

## 公共回归

MAX 的四段向量图同时检查绑定重放和全新规划。以下复用前面的主机变量，`$reg` 和 `$bb` 为新的输出目录。

```powershell
$reg = "$R/regression"
New-Item -ItemType Directory -Path $reg
$env:FTLPU_OPT = "$B/compiler/ftlpu_opt.exe"
python -B -m pytest -q -p no:cacheprovider "$test/frontend_bundle_test.py" "$test/frontend_archive_bundle_test.py" `
  "$test/frontend_unified_test.py" "$test/frontend_entry_test.py" "$test/frontend_weights_test.py"
cmake --build $B --target weight_ddr_layout_test native_compute_image_test program_load_runtime_test ftlpu_physical_resource_calendar_test
ctest --test-dir $B --output-on-failure -R '^(weight_ddr_layout|native_compute_image|program_load_runtime|macro_domain_lowering|ftlpu_physical_resource_calendar)_test$'
python -B "$test/column_affine_test.py" --build $B --target $T --out "$reg/affine" --run
New-Item -ItemType Directory -Path "$reg/linked"
tar -xzf "$R/launch.tgz" -C "$reg/linked"
Push-Location "$reg/linked"
& "$B/runtime/planar_ddr_link_test.exe" msa attention res1 mlp ffn res2
Pop-Location
$Root = "$reg/chain-replay"
foreach($stage in @("msa","res1","mlp","res2")){
 $case = "$R/imported/$stage/device"
 $kernel = "$R/imported/$stage/bundle/bound.kernel.mlir"
 if(Test-Path "$case/kernel.mlir"){if((Get-FileHash "$case/kernel.mlir").Hash -ne (Get-FileHash $kernel).Hash){throw "Kernel mismatch"}} else {Copy-Item -LiteralPath $kernel -Destination "$case/kernel.mlir"}
 foreach($policy in @("saved","fresh")){
  $opt = @()
  if ($policy -eq "fresh"){$opt += "--fresh-plan"}
  python -B "$test/connected_tensor_handoff_test.py" --case $case --out "$Root/$stage/$policy" --compile "$B/compiler/ftlpu-compile.exe" --target-config $T --opt "$B/compiler/ftlpu_opt.exe" @opt
  if ($LASTEXITCODE){exit $LASTEXITCODE}
 }
}
```

对六包的第二次独立编译，使用全新输出目录重复 `h3_block_compile.py`、`h3_block_link.py` 与 `h3_block_import_check.py`。逐项比较两次 `launch.json` 的 `sources`、每包的 `plan.mlir`，以及将各自根目录替换为 `$RUN` 后的 `bundle/bound.kernel.mlir` 和 `device/decoder_layer.schedule.mlir`。`regression.json` 记录命中、负例及相关摘要。产物中的绝对路径不参与跨机判等。

旧目标以 LPU32、FLAT、默认 VXM 另建目录，检查 FFN、MoE、非法时序、打包 FP4 拒绝与 Triton 命中和回退。这里只验证公共能力，H3 整层只跑 MAX。

```powershell
$bb = "$reg/lpu32"
$tc = "$C/config/ftlpu-lpu32.json"
cmake -S . -B $bb -G Ninja -DCMAKE_BUILD_TYPE=Release -DFTLPU_BUILD_COMPILER=ON `
  "-DFTLPU_MLIR_DIR=$env:MLIR_DIR" "-DLLVM_DIR=$env:LLVM_DIR" "-DFTLPU_CMODEL_DIR=$C" `
  "-DFTLPU_HARDWARE_CONFIG=$tc" -DFTLPU_DDR_TIMING=FLAT
cmake --build $bb --target ftlpu_compile ftlpu_opt compiled_stage_file_runner ftlpu_icu_program_export
$env:FTLPU_OPT = "$bb/compiler/ftlpu_opt.exe"
$flags = @("--compile","$bb/compiler/ftlpu-compile.exe","--opt",$env:FTLPU_OPT,"--target-config",$tc)
python -B "$test/device_schedule_replay_test.py" @flags
python -B "$test/triton_native_device_test.py" @flags --runner "$bb/runtime/compiled_stage_file_runner.exe" `
  --exporter "$bb/runtime/ftlpu_icu_program_export.exe" --output-dir "$reg/triton"
```

## 查看本机看板

将主组实际生成的 `pipeline.html` 和 `runtime.pipeline.csv` 放在本文件所在的结果目录。两个文件均保留在本机。只在复现实测结果与摘要相符时关联原档案。然后在仓库根目录执行下列命令。

```powershell
python -B tools/model_status/status.py validate
python -B tools/model_status/status.py build
node tools/model_status/test_dashboard.cjs
```

在离线看板中打开 [H3-BLOCK 档案](../../../../out/model-status/index.html#case=minimax_h3/H3-BLOCK)，检查两个窗口、官方 BF16 误差和流水链接。统一回归 R07 的状态仍单独显示。
