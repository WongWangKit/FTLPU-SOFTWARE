# Run from the SOFTWARE root. 'prepare' freezes the compiler and runtime for all cases.
param(
    [Parameter(Mandatory)][ValidateSet('prepare','q25','q3full','q3','chain','recurrence','history')][string]$Case,
    [ValidatePattern('^[A-Za-z0-9_-]+$')][string]$RunName = 'recheck',
    [string]$CompilerBuild = 'out/dma29',
    [string]$RuntimeBuild = 'out/dma29o',
    [string]$TargetConfig = '../FTLPU-CMODEL/config/ftlpu-lpu32.json',
    [string]$RunRoot = 'tmp/dma29-p4'
)
$ErrorActionPreference = 'Stop'
if (Test-Path .cache/frontend-python) { $env:PYTHONPATH = (Resolve-Path .cache/frontend-python).Path }
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$cfg = (Resolve-Path $TargetConfig).Path
$work = [IO.Path]::GetFullPath((Join-Path $RunRoot $RunName), $PWD.Path)
$build = "$work/tools"
if($case -eq "history") {$build="$work/history-tools"}
$out = "$work/final"
if($case -eq "prepare") {
 if (Test-Path "$work/tools/manifest.json") { throw "Use a fresh RunName for a new run" }
 foreach($suffix in @('tools','history-tools')){
   $dest = "$work/$suffix"
   New-Item -ItemType Directory -Force "$dest/runtime","$dest/compiler",$out | Out-Null
   $m = @{files=[ordered]@{}}
   foreach($rel in 'compiler/ftlpu_opt.exe','compiler/ftlpu-compile.exe','runtime/compiled_stage_file_runner.exe','runtime/ftlpu_icu_program_export.exe') {
     if ($rel.StartsWith('runtime')) {$src = (Resolve-Path "$RuntimeBuild/$rel").Path}
     else {$src = (Resolve-Path "$CompilerBuild/$rel").Path}
     Copy-Item -LiteralPath $src -Destination "$dest/$rel"
     $m.files[$rel]=@{source=$src;sha256=(Get-FileHash -LiteralPath "$dest/$rel").Hash.ToLower()}
   }
   $m | ConvertTo-Json -Depth 8 | Set-Content "$dest/manifest.json" -Encoding utf8
 }
 exit 0
}
$device = @('--target-config', $cfg, '--compile', "$build/compiler/ftlpu-compile.exe",
    '--runner', "$build/runtime/compiled_stage_file_runner.exe",
    '--exporter', "$build/runtime/ftlpu_icu_program_export.exe")
if (Test-Path "$out/$case") {throw 'existing results'}
$env:FTLPU_VERIFY_EXECUTABLE_WEIGHTS='1'
switch($case){
 'q25' { python -X utf8 -B compiler/tests/qwen2_5_native_cache_test.py @device --suite both --out "$out/q25" }
 'q3full' { python -X utf8 -B compiler/tests/qwen3_native_cache_test.py --target-config $cfg --build $build --output-dir "$out/q3full" }
 'q3' { python -X utf8 -B compiler/tests/triton_qwen_cache_device_test.py @device --native-only --output-dir "$out/q3" }
 'chain' { python -X utf8 -B compiler/tests/triton_qwen_cache_device_test.py @device --native-only --decode-steps 3 --output-dir "$out/chain" }
 'recurrence' { python -X utf8 -B compiler/tests/fx_gated_delta_rule_test.py --target $cfg --build $build --verify-ddr --out "$out/recurrence" }
 'history' { python -X utf8 -B compiler/tests/fx_gated_delta_rule_test.py --target $cfg --build $build --verify-ddr --with-history --out "$out/history" }
 default {throw 'unknown case'}
}
if ($LASTEXITCODE) {throw "$case failed"}
