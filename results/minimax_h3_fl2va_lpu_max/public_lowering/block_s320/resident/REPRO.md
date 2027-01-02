# 复现单层 S320 片上交接

固定范围为 MiniMax-H3 FL2VA 的第 0 个 DiT Block。无跨调用状态。32 文本、32 音频和 256 视频 token 的合成输入使用 [原始记录](../REPRO.md) 的同一份 fixture，沿用原始 timestep、位置和离线 AdaLN 系数。投影使用本地 W8 量化，FP32 计算，按图中原始位置做 BF16 舍入。六个包按真实激活相连，计时过程中不读取中间值。

## 版本与输入

- 本页对应方案 151。编译器代码 `b304f1cdb0b20a3f7e64b9f70317bac5efbbab74`，运行时 `02d4427ebc41a3c4acc65b1bc0d444ed46f1d423`。实际程序、runner、模型来源、合成输入及每个输出的摘要在 [ledger.json](ledger.json)、[launch.json](launch.json) 与 [import-audit.json](import-audit.json)。复现时路径不同会改变部分调试元数据。
- 仿真器固定为 2026-12-30 的 ranges 加速版 `59823c2ba58273f88c12d5eda4376e21bbf4686f`，使用 `config/ftlpu-max-fifo32.json`，SHA-256 为 `6831c87ee9bcfc01f9bd148cc99a6553baef719c997f9da9c50f41b4e246add3`。核对新的运行没有混入其他目标生成的头文件。
- 使用 [原复现步骤中的固定文件、环境与金标构建](../REPRO.md) 取得同版本官方分片、`$R/fixture`、`$R/ref` 与 `$R/official-layer.json`。`reference.json` 的 `outputs` 需要包含 `native`、`bf16`、`w8`、`w8_contiguous`。早期只含前三种比较的参考缺少最后一组，需按当前脚本重新生成。使用下列命令替换原“编译和装包”及其后的执行步骤。仅比较相同输入和硬件配置的运行，保持环境中无额外 `FTLPU_*` 覆盖。W8 矩阵和向量输入从源权重及固定表导入，动态激活在链接后由前一包提供。
- Windows 上使用同样的 MSVC Release＋MLIR 构建。下列 PowerShell 在 SOFTWARE 根目录运行，沿用上述 `$test`、`$A`、`$T`、`$B`、`$M`。保留新建的独立结果目录，遇到非零返回值立即停止。

```powershell
$P = "$R/resident"
cmake --build $B --target ftlpu_compile ftlpu_opt
python -B "$test/h3_block_compile.py" --weights $M --fixture "$R/fixture" --target $T --build $B --out $P --resident --retain-hidden --segment-conditions --checkpoint-gain
python -B "$test/h3_block_link.py" $P --resident --retain-hidden --bundle "$R/resident.tgz"
python -B "$test/h3_block_import_check.py" --compiled $P --fixture "$R/fixture" --reference "$R/ref" --out "$R/import-audit.json"
python -B "$test/h3_block_resident_compile_test.py" --programs $P --opt "$B/compiler/ftlpu_opt.exe" --config $T --out "$R/resident-replay"
Get-FileHash "$R/resident.tgz","$P/launch.json"
```

## 单进程计时与独立诊断

确认远端 CPU、内存、磁盘和已有任务后，在 gpu01 的独立目录匹配源码、配置和输入摘要。共享可执行程序未包含本层使用的 @sram-input 和 @sram-columns 接口。使用独立的 SOFTWARE 运行时加载六段，保留交付包原版仿真器、DDR 时序、线程库与硬件配置。`S`、`C`、`R` 在下列 Bash 命令中为服务器上的绝对路径。C 指向解包后的 ftlpu-cmodel-ranges-20261230 目录，S 指向运行时提交，R 使用本机临时空间保存逐条导出的 ICU 证据。`$R` 中放入本次的 resident.tgz。先核对归档摘要再解包。每个 run 使用不同的空目录。

```bash
set -euo pipefail
ulimit -s 65536
export FTLPU_SIM_MXM_THREADS=4 FTLPU_PIN_MXM_RESULT_STREAMS=0
export FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=fifo FTLPU_WEIGHT_DDR_LAYOUT=AUTO
export FTLPU_PACKAGE_TRACE=off
bash "$S/compiler/tests/h3_block_ranges_build.sh" "$C" "$R/build"
ln -s "$R/build/b" "$R/b"
mkdir "$R/resident"
tar -xzf "$R/resident.tgz" -C "$R/resident"
cd "$R/resident"
sha256sum launch.json "$R/b/runtime/"{resident_stage_pair_runner,ftlpu_icu_program_export}
for stage in attention ffn; do
  "$R/b/runtime/nvx2_overlap_test" "$stage/task0.ftlpu" >"$stage-nvx2.csv"
done
python3 "$S/compiler/tests/h3_block_resident_runtime_test.py" --runner "$R/b/runtime/resident_stage_pair_runner" --launch "$PWD" --out "$R/preflight"
unset FTLPU_SESSION_DIAGNOSE_RESIDENT FTLPU_SESSION_VALIDATE_FP16
FTLPU_PACKAGE_TRACE=off bash "$S/compiler/tests/h3_block_run.sh" "$R/b/runtime" off
export FTLPU_PACKAGE_TRACE=full
bash "$S/compiler/tests/h3_block_run.sh" "$R/b/runtime" run1
FTLPU_SESSION_DIAGNOSE_RESIDENT=1 bash "$S/compiler/tests/h3_block_run.sh" "$R/b/runtime" diag1
cmp off/res2/output0.bin run1/res2/output0.bin
cmp run1/res2/output0.bin diag1/res2/output0.bin
```

`run1` 给出正式计时、实际流水和 ICU。仅在 `diag1` 逐段取得中间值，两次均要得到相同最终输出。额外读取不能用于计时。加速版构建目录为 `gpu01:~/timesintelli/h3-block-1230-ranges/wave38`。计时和诊断的起止、秒数和归档摘要见 [ledger.json](ledger.json) 的方案 151。

## 核算与查看

将含三次运行记录、启动文件和程序的目录取回到本机新路径 `$R/observed`，不要复用旧运行输出。使用本次 SOFTWARE 的验证工具。诊断与计时混用、输入或输出不一致、绑定缺失和时间窗不闭合均应拒绝。

```powershell
$r = "$R/observed"
$report = "$A/resident"
$run = "$r/run1"
python -B "$test/h3_block_bindings_test.py" $run
python -B "$test/h3_block_evidence.py" $run --diagnostic "$r/diag1" --ref "$R/ref" --out "$r/summary.json" `
  --trace "$r/runtime.pipeline.csv" --ranges "$r/ranges.json" --icu-index "$r/icu-index.csv"
python -B "$test/h3_block_resident_trace_test.py" $run --measured "$r/summary.json" --out "$r/mem.json"
python -B "$A/review.py" --run $run --diagnostic "$r/diag1" --ref "$R/ref" --official "$R/official-layer.json" --measured "$r/summary.json" --out "$r/check.json"
python -B "$A/timeline.py" --run $run --measured "$r/summary.json" --out "$r"
python -B "$report/modulation.py" $r $P "$r/measured-modulation.json"
python -B "$report/transition.py" $r $P "$r/transition.json"
python -B "$report/held.py" $r $P "$r/held.json"
python -B "$report/receivers.py" $r "$r/receivers"
python -B "$report/terminal.py" $r $P "$r/terminal.json"
python -B "$report/focus.py" $r
foreach ($part in @("msa","mlp")) {
  python -B "$test/resident_fifo_reduction_trace_test.py" "$run/$part" 5376 "$r/$part-fifo.json"
}
python -B tools/pipeline_viewer/standalone.py "$r/runtime.pipeline.csv" "$r/pipeline.html" `
  --title "H3 · S320 · SRAM" --ranges "$r/viewer-ranges.json" --metrics "$r/summary.json"
node tools/pipeline_viewer/standalone_test.cjs "$r/runtime.pipeline.csv"
```

[各轮原始归档](ledger.json) 存放在本机 `D:/ftlpu-test-archive/h3-block-1229` 的 `obs编号-服务器名.tgz` 中。同目录 `obs编号` 保存展开后的核验结果，0 号为 DDR 基线。大文件、权重、流水 CSV 和生成的离线页面不入库。使用本机完整档案可从仓库根目录复核全部版本及看板。

```powershell
$w = "D:/ftlpu-test-archive/h3-block-1229"
python -B "$report/ledger.py" $w "$report/cases.json" "$R/ledger.json" --selected 151
python -B "$report/verify_ranges.py" $w "$R/ranges-qualification.json" 134=23 135=26 136=29 137 138 139=138 143 146 149 151
python -B "$report/page_changes.py" $w "$R/page-changes.csv" 138 143 146 149 151
python -B tools/model_status/status.py validate
python -B tools/model_status/status.py build
node "$report/viewer_test.cjs" $report "$R/viewer-check.json" "$S/out/model-status/index.html"
```

看板生成需要已安装 openpyxl 的 Python。浏览器测试需要 Playwright 和本机 Edge，`NODE_PATH` 和 `EDGE_EXE` 指向对应安装。检查看板链接、完整时间轴、各段计算区间与诊断区间，并重新导出 CSV 对比摘要。

## 归约回归

运行 `python -B "$test/resident_column_affine_test.py" --build $B --target $T --out "$R/term51"`。四个用例验证 CPU 原生参考、独立绑定重放以及无效广播拒绝。具体设备记录见 [gpu02 四例](verified-micro51.json)。把各用例 `device` 内文件和 `golden.bin` 复制到独立运行目录，保持原次序将 `inputs.txt` 中的每行路径改为该目录的相对文件名。使用相同加速版配置，从各用例目录执行下列命令。

```bash
export FTLPU_PACKAGE_TRACE=off
"$R/b/runtime/resident_stage_pair_runner" --package model.ftlpum inputs.txt off
cmp golden.bin off/output0.bin
# Run the following only for the direct case, in a fresh directory.
FTLPU_PACKAGE_TRACE=full "$R/b/runtime/resident_stage_pair_runner" --package model.ftlpum inputs.txt actual
cmp golden.bin actual/output0.bin
d=actual/task0
"$R/b/runtime/ftlpu_icu_program_export" "$d/actual.runtime.ftlpu" "$d/icu" --pre-execution-dir "$d/actual.pre_execution" --compute-imem-segments
python3 -B "$S/compiler/tests/resident_fifo_reduction_trace_test.py" actual 1536 direct-fifo.json
```

计时和窗口以整层为准。独立用例只验证路由和数值。1536 列的 5 个词必须全部直连。旧版重放和其他宽度保留原路径。错误端口、漏字节、地址和相位错误均在读取实际 ICU 后用内存副本施加，不修改原始证据。

## 独立复核方案 151 的换页限制

保留方案 151 原版模拟器和运行时镜像。使用新增了 `--explain` 的 `nvx2_overlap_test` 单独读取未链接计算镜像。相同源代码下，不带该选项的输出须逐行匹配原来的 `*-nvx2.csv`。附加模式用运行时自己的日历验证接口，逐条反查在给定停点之前哪些端口可以提前使用。所有测试均在实际运行之外完成。

```bash
# S 为包含诊断扩展的 SOFTWARE，R 为单独的加速版构建，在第 151 版启动目录中执行。
# 在加速版构建的独立副本中，仅重编这个软件测试目标。
cp "$S/runtime/tests/runtime/nvx2_overlap_test.cpp" "$R/rt/runtime/tests/runtime/"
cmake --build "$R/b" --target nvx2_overlap_test --parallel 1
"$R/b/runtime/nvx2_overlap_test"
for stage in attention ffn; do
  "$R/b/runtime/nvx2_overlap_test" --explain "$stage/task0.ftlpu" > "$stage-limits.csv"
done
```

下例中的 `$r` 包含 151 的 `run1`、`receivers.csv`、`pages.csv` 和原始的两份 `*-nvx2.csv`。`$P` 指这一版的正式编译产物。将新生成的两份 `*-limits.csv` 放到 `$limits`。

```powershell
python -B "$report/page_ports.py" $r $P $limits "$limits/page-limits-151"
```

校验脚本复查同一物理页、队列和流，按实际执行 PC 重建 320 行的读写时间并定位对应 QK 头。报告中 `advance_without_mem` 假定 MEM 端口可立即使用，同时保持先前页面的释放、该段 DMA 的实际起点和原有整组 SR 的准入时刻。`advance_one_route` 仅检查第一条可用路由和原 MEM 端口，不能用作八路传输的发令时间。二者都是诊断量。
