# 自动选择无状态 FFN 的行分块

目标为 MAX，1 GHz，4 颗 MXM，16 个 NVX2 算术单元，FIFO 32，分 Bank DDR。使用[原输入与参考流程](../REPRO.md)导出的完整 Kernel。第 0 层独立 FFN 的输入和输出都是 BF16 [14896, 5376]，没有持久状态。使用合成激活，官方权重在本地按 Up 和 Gate 两半分别量化为 W8，K 和 N 分块宽度为 320。保留 FP32 累加顺序和两次 BF16 RNE。

## 原生数值参考

使用[输入和权重准备步骤](../REPRO.md)的边界文件。本轮保留原始 full.bf16 作为 FP64 历史对照。复现当前参考时，用下面的独立输出目录。完成后两版实包各执行一次全量逐字节校验。输入合成方式、权重、K 归约顺序和两处 BF16 RNE 固定。

~~~powershell
$s=(Get-Location).Path
$w='D:/ftlpu-test-archive/h3-ffn-480p5s-recheck'
$d='D:/ftlpu-test-archive/h3-auto-20261227/repro-reference'
$cache='D:/Downloads/FTLPU-model-cache/minimax_h3_fl2va'
$py='D:/Apps/Anaconda3/envs/ccc/python.exe'
$env:PYTHONPATH="$w/libs"
$env:OMP_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='1'
New-Item -ItemType Directory -Path $d
Push-Location $d
cl.exe /O2 /nologo /std:c++20 /EHsc /fp:precise /arch:AVX2 /openmp /LD "$s/compiler/tests/h3_ffn_reference_dot.cpp" /Fe:native_dot.dll
Pop-Location
& $py -B compiler/tests/h3_ffn_reference_dot_test.py --library "$d/native_dot.dll"
if ($LASTEXITCODE) { throw 'Dot control failed' }
& $py -B compiler/tests/h3_ffn_long_reference.py --library "$d/native_dot.dll" --weights "$cache/block0_ffn" --input "$w/boundary.bf16" --output "$d/full-v2.bf16"
if ($LASTEXITCODE) { throw 'Native reference failed' }
~~~

## 编译与重放

在 FTLPU-SOFTWARE 根目录按[基线配置](../REPRO.md)配置构建。以下为 PowerShell 7 命令，运行时选择新输出目录。D 盘路径为本机位置。

~~~powershell
$w='D:/ftlpu-test-archive/h3-ffn-480p5s-recheck'
$a='D:/ftlpu-test-archive/h3-auto-20261227'
$b="$s/build-h3-rows"
$t=(Resolve-Path ../FTLPU-CMODEL/config/ftlpu-max-fifo32.json).Path
cmake --build $b --target ftlpu_compile ftlpu_opt row_tile_plan_test row_stripe_io_test hold_page_traffic_test ftlpu_icu_program_export native_compute_image_test program_load_runtime_test -j 2
ctest --test-dir $b -R '^(row_tile_plan_test|row_stripe_io_test|hold_page_traffic_test|macro_domain_lowering_test|native_compute_image_test|program_load_runtime_test)$' --output-on-failure
$flags=@('--target-config',$t,'--input-stage','kernel','--icu-compression','raw-macro','--sxm-architecture','fifo','--mxm-execution','ws','--require-resolved-handoffs')
$out="$a/reproduce"
& "$b/compiler/ftlpu-compile.exe" @flags --input "$w/plan14896/bound.kernel.mlir" --emit-row-program --row-tile-trials 2 --output "$out/rows.json"
if ($LASTEXITCODE) { throw 'Compile failed' }
python -B compiler/tests/row_program_audit.py --manifest "$out/rows.json" --input "$w/boundary.bf16"
if ($LASTEXITCODE) { throw 'Binding audit failed' }
python -B compiler/tests/row_program_compute.py --manifest "$out/rows.json"
if ($LASTEXITCODE) { throw 'Static Compute audit failed' }
python -B compiler/tests/row_program_review.py "$out/rows.json"
if ($LASTEXITCODE) { throw 'Score check failed' }
# 本机原始 auto6 编译归档可用时，另外检查两版的发令与队列。
python -B compiler/tests/h3_ffn_long_schedule_test.py --manifest "$out/rows.json" --control "$a/auto6/rows.json"
if ($LASTEXITCODE) { throw 'Long-row overlap check failed' }
$choice=Get-Content "$out/rows.json" -Raw|ConvertFrom-Json
$tile="$out/rows.json.d/m$($choice.main_rows)"
$replay="$out/replay"
& "$b/compiler/ftlpu-compile.exe" @flags --input "$tile/kernel.mlir" --input-plan "$tile/plan.mlir" --emit-device-tasks --verify-icu-issues --device-task-inputs "$replay/inputs.txt" --output "$replay/tasks.json"
if ($LASTEXITCODE) { throw 'Replay failed' }
Get-FileHash "$replay/task0.ftlpu","$tile/task0.ftlpu"
Set-Content -Encoding ascii "$out/unrelated.mlir" 'module { func.func @identity(%a: tensor<16x16xbf16>) -> tensor<16x16xbf16> { return %a : tensor<16x16xbf16> } }'
python -B compiler/tests/row_program_cli_test.py --compile "$b/compiler/ftlpu-compile.exe" --kernel "$w/plan14896/bound.kernel.mlir" --target-config $t --unrelated "$out/unrelated.mlir"
if ($LASTEXITCODE) { throw 'Expected rejection not observed' }
~~~

`--emit-row-program` 只处理已验证无状态、逐行独立、直接 sigmoid 的成对门控线性层。编译器核对两个投影、切片顺序、转置与还原、BF16/FP32 类型和连接。序列归约、含状态子图、拆分精度合同不明或其它数据流均拒绝。仅生成单任务样板。已有普通 Kernel、外部 Plan 和 Tensor 编译入口继续使用原合同。

`--row-tile-trials` 在单字基线之外限制试编候选数。C++ 估算以设备时钟计，物理字宽由目标读取，长行步长为 8，保留两套累加上下文。枚举后先挑低估价方案，也给较小容量需求的候选机会。每个不同的 M 在本次编译中仅试一次。可用 `--row-bandwidth-mbps 955890` 设置基线实测的十进制 MB/s，默认根据目标 DDR 曲线估计。不修改目标配置或运行时带宽。

每个候选须通过 Kernel → Plan → Tensor → Stream → Schedule → raw-macro 及 ICU 校验。按实包的静态时长、页字节数、相邻就绪时间差和预估冷启动、等待及中间输出传输作二次比较。接收端租约、真实 DDR 冲突和传输启动相位由设备决定。清单中的估算和静态周期不能替代实际流水统计。若候选失败，保留错误记录，绝不调低精度或省略保留区检查。最终输出是一份清单和同名 .d 目录，包含试编结果、可复用模板、逐请求输入和有效行区间。当前输入清单保留编译机绝对路径。

默认保留单个物理字行高的静态净 MXM 下限。仅成本模型对照可显式指定 --row-allow-net-regression。--row-ingress-mbps 和 --row-egress-mbps 分别指定初装与回传的估计有效速率，使用十进制 MB/s。三者均未用于本次最终自动决策。

## 完整请求复现

下列命令先在编译机上把原生 W8 参考按清单切成摘要。参考在实机运行前固定，不能用实际输出生成。

~~~powershell
$scripts='results/minimax_h3_fl2va_lpu_max/public_lowering/attention_ffn/ffn_480p5s/automatic'
python -B "$scripts/run_program.py" --manifest "$out/rows.json" --reference "$d/full-v2.bf16" --hashes "$out/reference.json"
~~~

将 `rows.json`、`reference.json` 和 `rows.json.d` 按原目录结构复制到 Linux 测试目录。保留清单指向的每个 `requestN` 和所有选中模板，模板至少含 `task0.ftlpu`、`model.ftlpum` 与 `input*.bin`。可省略未选中的模板。测试脚本和同目录的 `run_tile.sh` 一并复制，使用 LF 换行。在 Linux 测试目录下执行以下命令，`build` 和 `scripts` 指向同配置的构建和脚本目录。实际执行走正式 CModel 的 `--package` 入口。

~~~bash
python3 -Bu "$scripts/run_program.py" --manifest rows.json --hashes reference.json --build "$build" --outputs actual --jobs 1
~~~

`--jobs` 仅指定独立仿真进程个数。每个请求仍独立冷启动，成本按清单顺序串接。脚本逐请求校验输出字节数、有效行摘要和 ICU 导出。缺失任何一段时不会写出汇总 `actual/checked.json`。将 `actual` 复制回编译机后，在软件仓库根目录核对全部实际流水和两种窗口。这个步骤只适用于已融合的 NVX2 H3 路径。

~~~powershell
python -B compiler/tests/row_program_windows.py --manifest "$out/rows.json" --outputs "$out/actual"
~~~

## 单个请求复现

每次调用均为独立的冷启动。具体请求对应的 package 和 inputs 路径以 rows.json.d 目录为基准。Linux 上用同版 runner 和目标配置，保留模板目录名和请求目录名，执行 [run_tile.sh](run_tile.sh)。它只重定位已生成的输入文件，保留清单顺序。

~~~bash
bash run_tile.sh "$build" "$root/$package" "$root/$inputs" "$outputs/request$i"
python3 -B compiler/tests/row_program_timing.py --rows "$physical" --live-rows "$live" --device "$outputs/request$i"
~~~

这里 `package` 取请求中模型包的父目录，例如 `m320`。全部输出回到编译机后用同一清单校验。

~~~powershell
python -B compiler/tests/row_program_audit.py --manifest "$out/rows.json" --input "$w/boundary.bf16" --outputs "$out/actual" --reference "$d/full-v2.bf16"
~~~

## 本次实际归档

Andromeda 的运行目录为 ~/timesintelli/h3-tile320-1227/batch6 和 auto8，分别使用 8 和 24 个并发作业启动。初次检查沿用原版 FP64 摘要，因第 2、14 个请求中的舍入反例未通过。batch6 早期驱动在首项失败后取消未启动的后续请求，原版请求 13 到 23 用同一 run_tile.sh 和原始清单补齐。新版驱动等待所有请求结束再汇报失败。两个目录的原始日志仍保留。本次验收使用重新计算的独立整数参考和原始输出，未将历史失败记录改写为已通过。下述命令在服务器上的相应目录复查，exact.json 为 [24 份整数参考摘要](exact-hashes.json)，reference.json 为 [旧版摘要](reference.json)。

~~~bash
cd ~/timesintelli/h3-tile320-1227
for run in batch6 auto8; do
  python3 -B verify_run.py --directory "$run" --reference exact.json --legacy "$run/reference.json"
  "$HOME/anaconda3/envs/python3.10/bin/python" -B FTLPU-SOFTWARE/compiler/tests/row_program_windows.py --manifest "$run/rows.json" --outputs "$run/actual"
done
~~~

本机两份设备证据分别在 D:/ftlpu-test-archive/h3-auto-20261227/auto6/device 和 auto8/device。各目录的 cmodel-evidence.tgz 保留 24 份实际输出、流水、运行日志、链接镜像与 ICU，摘要见[全长对照](actual-comparison.json)。本地使用原编译目录的 rows.json 和 device/actual 再做一遍输入、输出和计时核验。离线查看器由以下命令从已验证样本生成，依赖本地保存的 S320 查看器模板。Git 仅包含文本记录和复现脚本。完整流水、ICU 和自包含 HTML 存放在实测机的对应结果目录。

~~~powershell
python -B "$scripts/publish_samples.py" --device "$a/auto8/device" --viewer "$scripts/../../ffn_s320/nvx2-bw-hold-20261225/balanced/viewer.html"
~~~

含外存从第一个输入到最后一个输出就绪，包含各次初装、等待以及中间输出回传，最后诊断回读单列。净窗口仅扣掉设备调用中 MXM 和 VXM 同时无有效算术的显式等页。按总槽数和窗口总拍求比率，有效 MAC 仅计逻辑行。独立请求只能报告串接的设备成本，排除各进程主机启动时间。
