# Qwen3 多面板专家与连续 Decode

2026-12-18，software `1545a7b` 加当前未提交改动，CModel `c5ba286` 干净快照，Release，LPU32 FIFO。使用合成输入和权重，两个独立用例。Triton 离线生成 TTIR，导入器核验后形成候选清单。C++ 负责 Kernel IR 选择、Plan、Tensor、排程和原生程序生成。全部用例均检查 Plan 重放和硬件执行。

## 多面板专家

Qwen3-Next 风格 BF16 MoE 单层，5 个 token、4 个路由专家、Top-2 加一个共享专家，H64、F64。每个 Gate/Up 输出面板用两个 32 列 K 面板完成 FP32 归约，转 BF16 后做 FP32 SwiGLU，再转 BF16 输入 Down。两张输出面板和两个归约面板共用一次任务的有效行。TTIR 导入检查各面板实际访问、完整 K 归约和 1 至 4 行的掩码。

| 实测 | 两行任务 | 四行任务 |
|---|---:|---:|
| 专家任务数 | 9 | 6 |
| Gate/Up 的 MXM.E0.Load | 72 | 48 |
| 权重 SRAM 读 | 4608 | 3072 |
| 权重 C2C 字节 | 123520 | 123520 |
| 整段周期 | 89996 | 88136 |

含外存时间缩短 1860 拍（2.07%）。复用发生在同一专家任务内，路由分布会影响收益。路由 ID 10/10，分配、路由权重、15 行 SwiGLU 和输出在两种排程间逐位一致。逐行按照真实任务顺序比对 SwiGLU 参考（rtol 0.01，atol 1e-6）。最终输出相对 L2 为 0.00166420，最大绝对误差 0.000244141，满足相对 L2 < 0.025 且最大误差 < 参考峰值的 3%。H32 F32 旧例同样通过，32918 → 32069 拍。旧形状的清单用于新图时拒绝编译，旧形状的调优表回退到两行。64 维实测表自动选择的镜像同四行候选逐字节一致。

## 单会话连续 Decode

Qwen3 合成单层 decoder，B1 H128 Q2 KV1 D128 I256。输入为固定种子生成的 BF16 隐藏向量，投影权重 INT8，累加 FP32，SwiGLU 转 BF16 后进入 Down。K 在 QK Norm 和 RoPE 后保存，V 在投影后保存，两个 planar BF16 [64,128] 状态。一个 ModelSession 复用权重和状态，按静态 past 长度分别编译。每步快照只用于检查，后续调用直接读取会话状态。Prefill 使用 BN64 和双头 Q RoPE，Decode 使用 BN128 和原生单行旋转。每个图均有七个 TTIR 投影分块，含 QKVO、Gate/Up 和 Down。通过 ICU 校验，71 个实际程序块，状态读入与写回各 8 次，主机算子为零。跳过一个位置的负例在执行前被拒绝。

| 窗口 | 开始拍 | 就绪拍（不含） | 回读拍 | 输出 NRMSE |
|---|---:|---:|---:|---:|
| Prefill 32 | 0 | 119098 | 2336 | 0.0000754932 |
| Decode 33 | 121434 | 200701 | 103 | 0 |
| Decode 34 | 200804 | 280138 | 99 | 0 |
| Decode 35 | 280237 | 359667 | 102 | 0 |

输出 NRMSE 上限 0.03，Prefill 最大绝对误差 0.00390625。每次调用后逐位检查 K 和 V 全部有效行与参考一致，未使用位置仍为零。首步与前版独立文件交接结果逐位相同。未覆盖动态位置单镜像、多页 KV、跨专家组复用、官方权重或整模型自回归生成。

## 资源与证据

下表依次列含外存 / 净窗口，设备 2 个 MXM Compute 和 16 个 VXM 槽。总窗口从首次输入或状态装载至最后一个输出和状态就绪，含中间回读。净窗口为 Session.Invocation 并集，明确标记且双 FU 空闲的等页周期均为 0。总窗口与净窗口之差还包括交接和装载。有效 MAC 按路由和各专家投影、或 decoder 投影与 QK、PV 的逻辑形状计算。

| 摘要 | 周期 | MXM | VXM | 有效 MAC | 最终回读拍 |
|---|---:|---:|---:|---:|---:|
| [原排程](moe-baseline/summary.json) | 89996 / 89927 | 0.10556% / 0.10564% | 0.03333% / 0.03336% | 0.10087% / 0.10095% | 180 |
| [四行复用](moe-reuse/summary.json) | 88136 / 88067 | 0.10779% / 0.10787% | 0.03404% / 0.03406% | 0.10300% / 0.10308% | 180 |
| [Prefill 连续三步](chain/summary.json) | 359667 / 264902 | 1.22558% / 1.66401% | 0.40176% / 0.54548% | 1.01246% / 1.37466% | 102 |

各摘要同目录保留本机 runtime.pipeline.csv。MoE 使用实际执行的 moe.ftlpu 和 tasks.csv，连续 Decode 的 [ICU 镜像清单](chain/icu.txt) 按调用顺序列出四个 result.runtime.ftlpu 文件及 SHA256。大文件不提交。

## 复现

以下命令从仓库根目录执行。离线导出需要 Triton 环境，Windows 设备回归可直接使用 tests/Inputs 的已校验清单。

```sh
python -B compiler/tools/triton_moe_expert.py --reuse-gate-weight --hidden 64 --intermediate 64 --output-dir tmp/qwen-multi/ttir64x64
python -B compiler/tests/triton_qwen_cache_device_test.py --prepare tmp/qwen-multi/qwen-ttir
```

```powershell
$d = 'tmp/qwen-multi'
$t = 'out/audit-d213134-c5ba286/lpu32-fifo.json'
$cc = 'out/c5fifo/compiler/ftlpu-compile.exe'
python -B compiler/tests/triton_moe_experiment.py --compiler $cc --runner out/c5fifo/runtime/ftlpu-moe-run.exe --target-config $t --hidden 64 --intermediate 64 --manifest compiler/tests/Inputs/triton_moe_reuse_64x64.json --output-dir "$d/moe"
python -B compiler/tests/triton_qwen_cache_device_test.py --compile $cc --runner out/c5fifo/runtime/compiled_stage_file_runner.exe --target-config $t --manifests compiler/tests/Inputs --decode-steps 3 --output-dir "$d/chain"
& out/c5fifo/runtime/ftlpu_icu_program_export.exe "$d/chain/decode3/result.runtime.ftlpu" "$d/icu3" --native-block 0
```
