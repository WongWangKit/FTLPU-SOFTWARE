# Triton Kernel 与 NMX2 完整计算图验证

2026-12-18，software `2ee3926` 加未提交的完整图改动，CModel `c5ba286` 干净快照，LPU32 FIFO，Release。实测的是 Kernel IR 单层冷启动 Prefill 和独立 Attention，使用固定种子的合成权重，无跨步 KV 状态。没有覆盖官方权重、Decode、整模型或性能调优。

## 结果

所有用例均为 batch 1。投影是 BF16 激活、逐张量 INT8 权重和 FP32 累加。QK、PV 直接使用 BF16，RMSNorm 和 softmax 内部以 FP32 计算，按 BF16 输出边界与 NumPy 参考比较。FFN 的 Gate/Up 保留 FP32，SwiGLU 结果转 BF16 后送入 Down。通过条件为 NRMSE 小于 0.03，禁止主机算子。

| 用例 | 形状 | NRMSE | 最大绝对误差 | 主机算子 | 程序块 | 预取页 |
|---|---|---:|---:|---:|---:|---:|
| [Qwen2.5 Attention](attention/summary.json) | S32 H1536 12/2×128 | 0 | 0 | 0 | 54 | 24 |
| [Qwen2.5 decoder](qwen25/summary.json) | S32 H1536 12/2×128 I8960 | 2.742716e-05 | 0.00390625 | 0 | 275 | 354 |
| [Qwen3 decoder](qwen3/summary.json) | S32 H1024 16/8×128 I3072 | 0.0004622258 | 0.015625 | 0 | 120 | 64 |
| [SmolLM2 Attention](prefix128/summary.json) | S128 H576 9/3×64 | 8.781394e-05 | 0.015625 | 0 | 56 | 6 |

Qwen2.5 Attention 若改用旧实验的浮点参考，NRMSE 为 0.004006637。同一输出按中间 BF16 边界计算的误差见表。

## 运行周期和利用率

从首个输入装载至输出就绪计总窗口。净窗口取设备调用并集并扣除运行时标明的空闲等页周期。调用外时间涵盖装载与交接，最后的诊断回读另计。利用率依次为含外存 / 净窗口，按 2 个 MXM Compute 和 16 个 VXM 槽位统计。逻辑 MAC 使用投影、QK 和 PV 的逻辑稠密形状。128 token 跳过全遮挡的块，因此逻辑 MAC 比例可高于物理 Compute 占用率。

| 用例 | 总拍数 | 净拍数 | 调用外 | 空闲等页 | 回读 | MXM | VXM | 有效 MAC |
|---|---:|---:|---:|---:|---:|---|---|---|
| Qwen2.5 Attention | 985043 | 460835 | 524208 | 0 | 26629 | 8.8881% / 18.9986% | 0.2071% / 0.4426% | 8.8881% / 18.9986% |
| Qwen2.5 decoder | 11707524 | 3394438 | 8313086 | 0 | 28210 | 6.2581% / 21.5845% | 0.0847% / 0.2922% | 6.2581% / 21.5845% |
| Qwen3 decoder | 2647924 | 1161378 | 1486546 | 0 | 18738 | 9.3586% / 21.3374% | 0.2550% / 0.5814% | 9.3586% / 21.3374% |
| SmolLM2 Attention | 680018 | 558154 | 121864 | 0 | 39931 | 8.9786% / 10.9389% | 0.5089% / 0.6200% | 9.4868% / 11.5581% |

## 编译与复现

修复前同一配置拒绝旧 MXM 直接装载。原尺寸 Qwen2.5 首次执行又在第 189 个局部周期触发 ACC bank 冲突。29 行与 31 行的独立投影均可复现。修复后两者分别通过 928 和 992 个 FP32 元素逐位检查。旧基线不能形成完整有效的性能对照。

Triton 离线导出 TTIR 后由导入器提取 W8A16 候选，QKV 命中 BLOCK_N=64、BLOCK_K=32。C++ 负责 Plan、分块、分页和 ICU 生成。O 和 decoder FFN 复用原生生成器。三个 Qwen 原尺寸图和独立长序列图均验证 Plan 重放、发射等价与实际镜像。缩小版 Attention 候选命中和自动回退输出逐位一致，总窗口均 80,466 拍，净窗口均 60,572 拍。显式要求不匹配的候选或复用过期 Plan 会拒绝编译。

在安装了 Triton 的环境中可用 `python -B compiler/tests/triton_attention_device_test.py --prepare tmp/qwen-ttir` 重新生成清单。当前使用的十个条目已同离线导出结果比较。以下命令在仓库根目录执行。

```powershell
$common = @('--compile', 'out/c5fifo/compiler/ftlpu-compile.exe', '--runner', 'out/c5fifo/runtime/compiled_stage_file_runner.exe', '--target-config', 'results/qwen_kernel_nmx2/attention/target.json')
python -B compiler/tests/triton_attention_device_test.py @common --output-dir tmp/qwen-regression
python -B compiler/tests/triton_attention_device_test.py @common --full --output-dir tmp/qwen-full
python -B compiler/tests/triton_attention_device_test.py @common --full --case prefix128 --output-dir tmp/qwen-full
out/c5fifo/runtime/ftlpu_icu_program_export.exe results/qwen_kernel_nmx2/attention/result.runtime.ftlpu tmp/attention-block-0 --native-block 0
```

用例对应的执行镜像和流水记录保留在本机。逐块导出时将最后一个参数设为从 0 到程序块数减 1 的编号。

- Qwen2.5 Attention 的 [Kernel](attention/kernel.mlir)、[Plan](attention/plan.mlir)、[设备日志](attention/run.log)、[流水记录](attention/runtime.pipeline.csv) 和 [实际执行镜像](attention/result.runtime.ftlpu)。SHA-256 为 `e86d7ad4097001bf30f27a506c30446ca72752262d054897b9186fc2de26d978`。
- Qwen2.5 decoder 的 [Kernel](qwen25/kernel.mlir)、[Plan](qwen25/plan.mlir)、[设备日志](qwen25/run.log)、[流水记录](qwen25/runtime.pipeline.csv) 和 [实际执行镜像](qwen25/result.runtime.ftlpu)。SHA-256 为 `ad9273835176a3ca0b35c9025761b1f03012085d2fbb8ee466dceb5dde5cbdf2`。
- Qwen3 decoder 的 [Kernel](qwen3/kernel.mlir)、[Plan](qwen3/plan.mlir)、[设备日志](qwen3/run.log)、[流水记录](qwen3/runtime.pipeline.csv) 和 [实际执行镜像](qwen3/result.runtime.ftlpu)。SHA-256 为 `59537970c6120092eefc8f7ffc3a7ecfc23329fea1212a40367a68ead947a63f`。
- SmolLM2 Attention 的 [Kernel](prefix128/kernel.mlir)、[Plan](prefix128/plan.mlir)、[设备日志](prefix128/run.log)、[流水记录](prefix128/runtime.pipeline.csv) 和 [实际执行镜像](prefix128/result.runtime.ftlpu)。SHA-256 为 `d9c8462d8f2a54e55f26f57da8191343fb863e9fa12036de000260a596eda95a`。

本次未重跑 DeepSeek CSA2、DiT、MiniMax H3、GLM、Qwen MoE 和跨步 KV 图。共用的尾块 ACC 调度和原生投影接口变更需要这些用例后续复核。
