# Qwen3 缓存与原生 Triton 候选回归

2026-12-18，software `f35f848` 加当前未提交改动，CModel `c5ba286` 干净快照，Release LPU32 FIFO。仅验证合成小图。硬件配置见 [target.json](target.json)。Triton 3.8 离线导出 TTIR，导入器校验计算和布局后输出候选清单。C++ 从 Kernel IR 选候选，生成 Plan、Tensor 和原生 NMX2、NVX1、SXM、MEM 程序，ModelSession 执行。未导入端到端 HF 模型。

## 数值和范围

- Qwen3 单层 decoder，B1 H128 Q2 KV1 D128 I256，Prefill 32 行，Decode 1 行，历史 32 行。两次调用分别运行，第二次通过文件接收第一次实际回传的 K、V。每份缓存为 planar BF16 [64,128]，K 在 QK Norm 和 RoPE 之后保存。输入输出 BF16，投影 INT8 权重、FP32 累加，Gate/Up 在 FP32 做 SwiGLU 后转 BF16，softmax 归约用 FP32。Prefill 的 Q 旋转使用无偏置、FP32 乘积的双头 TTIR，单头 K 和 Decode 走原生旋转。Q、K、V、O、Gate、Up、Down 共七个投影都检查了所选分块。
- 三档 Prefill 的 NRMSE 均为 0.0000754932，最大绝对误差 0.00390625。第 33 行输出误差为零。阈值为 NRMSE < 0.03。每次检查两份缓存的全部有效行逐位匹配、未来槽保持零、主机算子计数为零。旧窗口 Plan 和缺失 Decode 状态均拒绝。无缓存 Qwen3 缩小图同样通过。
- Linear M64 K256 N256 的 16,384 个 BF16 输出逐位匹配。FFN M32 K64 I128 N128 的 4,096 个输出相对 L2 为 0.0000661424。两者均为 INT8 权重。显式命中、调优表选择、缺失候选或目标不匹配回退、Plan 重放已检查。选择器单元测试中的构造周期不参与下表。
- Qwen3-Next 风格独立 BF16 MoE，5 个 token、4 个路由专家、Top-2 加 1 个共享专家，H=F=32。Gate/Up 的 BF16 输出经 FP32 SwiGLU 转回 BF16，再执行 Down。10 个路由 ID 全对，15 行 SwiGLU 和最终输出与原排程逐位一致。参考相对 L2 为 0.00197624，最大绝对误差 0.000244141，分别满足 0.025 和参考峰值 3% 的原阈值。
- NMX2 的 RCU 任务按专家合并 1 至 4 行，一次权重装载供多行使用。任务数 9 → 6，Gate/Up 的 MXM.E0.Load 次数 18 → 12，权重 SRAM 读取 1152 → 768，权重 C2C 都是 31,360 字节。未引入跨任务命中指令或放宽硬件约束。[实测表](measured.json) 自动选择的程序与四行候选逐字节相同。另测 E65、T3、K2、H32/64、F96 的原生分组分页及 Plan 重放，保持单行路径。

## 同条件实测

下表按含外存 / 净窗口排列。含外存从输入或 KV 开始装载到输出和持久状态就绪。净窗口取 Session.Invocation 并集，扣除明确标记且两个 FU 都空闲的等页周期，本组为零。时间差包括装载和交接，不能全归为外存等待。最后的回读另列。两侧共 2 个 MXM Compute 和 16 个 VXM 有效槽，逻辑 MAC 按实际形状计，包含注意力 QK、PV 或 MoE 路由与专家投影。每项链接同目录还保存 runtime.pipeline.csv、Plan 和源程序。缓存与通用算子使用 result.runtime.ftlpu，MoE 使用实际交给路由执行器的 moe.ftlpu 和 tasks.csv。

| 用例 | 周期 | MXM % | VXM % | 有效 MAC % | 回读拍 |
|---|---:|---:|---:|---:|---:|
| [Linear 默认](linear/summary.json) | 12047 / 4240 | 17.00008 / 48.30189 | 0.00000 / 0.00000 | 17.00008 / 48.30189 | 7850 |
| [Linear BN64](block/summary.json) | 12047 / 4240 | 17.00008 / 48.30189 | 0.00000 / 0.00000 | 17.00008 / 48.30189 | 7850 |
| [Linear 32×64×64](tiled/summary.json) | 12375 / 4568 | 16.54949 / 44.83363 | 0.00000 / 0.00000 | 16.54949 / 44.83363 | 7850 |
| [FFN 默认](ffn/summary.json) | 9952 / 6436 | 5.14469 / 7.95525 | 0.96463 / 1.49161 | 5.14469 / 7.95525 | 1954 |
| [FFN BN128](ffn-hit/summary.json) | 10198 / 6682 | 5.02059 / 7.66238 | 0.94136 / 1.43670 | 5.02059 / 7.66238 | 1954 |
| [Prefill 默认](cache32-0/summary.json) | 119059 / 95675 | 2.79525 / 3.47844 | 0.62878 / 0.78247 | 2.79525 / 3.47844 | 2336 |
| [Prefill BN64](cache32-64/summary.json) | 119098 / 95714 | 2.79434 / 3.47703 | 0.62858 / 0.78215 | 2.79434 / 3.47703 | 2336 |
| [Prefill BN128](cache32-128/summary.json) | 119616 / 96232 | 2.78224 / 3.45831 | 0.62586 / 0.77794 | 2.78224 / 3.45831 | 2336 |
| [Decode 默认](decode1-0/summary.json) | 79222 / 56222 | 0.45442 / 0.64032 | 0.29111 / 0.41020 | 0.13159 / 0.18543 | 102 |
| [Decode BN64](decode1-64/summary.json) | 79402 / 56402 | 0.45339 / 0.63828 | 0.29045 / 0.40890 | 0.13129 / 0.18483 | 102 |
| [Decode BN128](decode1-128/summary.json) | 79290 / 56290 | 0.45403 / 0.63955 | 0.29086 / 0.40971 | 0.13148 / 0.18520 | 102 |
| [MoE 二行](moe-baseline/summary.json) | 32918 / 32855 | 0.07595 / 0.07609 | 0.04557 / 0.04566 | 0.06954 / 0.06967 | 104 |
| [MoE 四行](moe-reuse/summary.json) | 32069 / 32006 | 0.07796 / 0.07811 | 0.04677 / 0.04687 | 0.07138 / 0.07152 | 104 |

同一形状比较，默认排程在缓存 Prefill、Decode 和 FFN 上最快，Linear BN64 与默认持平。保持原默认值。缓存两档强制候选中，Prefill 以 BN64 较快，Decode 以 BN128 较快。每档 Decode 使用同档 Prefill 的缓存。[周期和镜像大小](tuning.json) 中 0 代表默认排程。MoE 合并四行在该固定路由上节省 849 拍，约 2.58%，此收益取决于路由分布。

## 复现

在已安装 Triton 的环境导出候选。仅运行 Windows 设备回归时可使用仓库内已校验的 JSON。

```sh
python -B compiler/tests/triton_qwen_cache_device_test.py --prepare tmp/qwen-cache/reproduce
python -B compiler/tests/triton_native_device_test.py --prepare tmp/qwen-cache/native
python -B compiler/tools/triton_moe_expert.py --output-dir tmp/qwen-cache/moe4 --reuse-gate-weight
```

仓库根目录，使用按同一份配置编译的 Release 工具。下列命令直接使用上述导出物。

```powershell
$d = 'tmp/qwen-cache'
$t = 'results/qwen_kernel_nmx2/phase2/target.json'
$cc = 'out/c5fifo/compiler/ftlpu-compile.exe'
$opt = 'out/c5fifo/compiler/ftlpu_opt.exe'
$runner = 'out/c5fifo/runtime/compiled_stage_file_runner.exe'
$moe = 'out/c5fifo/runtime/ftlpu-moe-run.exe'
python -B compiler/tests/triton_qwen_cache_device_test.py --manifests "$d/reproduce" --compile $cc --runner $runner --target-config $t --output-dir "$d/final"
python -B compiler/tests/triton_attention_device_test.py --compile $cc --runner $runner --target-config $t --case qwen3 --output-dir "$d/cold"
python -B compiler/tests/triton_moe_experiment.py --compiler $cc --runner $moe --target-config $t --manifest "$d/moe4/triton-kernels.json" --output-dir "$d/session" --tuning-table results/qwen_kernel_nmx2/phase2/measured.json
python -B compiler/tests/native_moe_plan_test.py --compile $cc --opt $opt --runner $moe --target-config $t --output-dir "$d/regression"
$env:FTLPU_FILE_RUNNER_MODEL_SESSION = '1'
python -B compiler/tests/triton_native_device_test.py --manifest "$d/native/triton_native_w8a16.json" --opt $opt --compile $cc --runner $runner --target-config $t --output-dir "$d/session-ffn"
foreach ($n in 'linear','block','tiled') {
  $f = "$d/session-ffn/$n"
  & $runner "$f/device.ftlpu" "$f/inputs.txt" "$f/result" "$f/session.csv"
}
Remove-Item Env:FTLPU_FILE_RUNNER_MODEL_SESSION
& out/c5fifo/runtime/ftlpu_icu_program_export.exe "$d/final/64/cache32/result.runtime.ftlpu" "$d/icu0" --native-block 0
```

缓存测试可加 `--exporter out/c5fifo/runtime/ftlpu_icu_program_export.exe` 逐块导出 ICU。三组新状态记录分别是 Q3-KV32、Q3-KVD1、Q3-MOE5。此前完整尺寸 Qwen、SmolLM2 和其他模型记录仍对应旧版本，需各自复测。尚未覆盖多步连续 Decode、跨页 KV、完整尺寸专家复用、旧 bias RoPE 的配对流水和系数复用调优、完整模型及真实权重。
