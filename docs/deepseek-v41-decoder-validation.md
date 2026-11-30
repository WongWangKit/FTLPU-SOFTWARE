# DeepSeek V4.1 Flash 文本 decoder 验证

在 FTLPU-SOFTWARE 根目录使用 PowerShell。权重来自 `deepseek-ai/DeepSeek-V4.1-Flash-1017` 的固定版本 `1bae0e1088993b9b82de08f59de5be5a34e42170`。Python 准备权重、逻辑图与独立参考。物理布局和排程由 C++ 编译器生成，运行使用 raw-macro ICU 指令。

```powershell
$env:PYTHONPATH="compiler/tools;compiler/tests;tmp/official_dense_deps"
$dsPython="D:/Apps/Anaconda3/python.exe"
$dsBuild="build-ftlpu-vs2026-direct"
$dsTarget="results/deepseek_v41_flash_layer1_pre_moe_prefill/target_config.json"
$dsIndex="tmp/deepseek41_official_index.json"
$dsCommon=@("--build-dir",$dsBuild,"--target-config",$dsTarget)
$dsKV="results/deepseek_v41_flash_layer20_global_kv"
$dsIndexer="results/deepseek_v41_flash_layer20_indexer"
```

## 代表层与 MoE 的验收边界

代表层从本层四路 residual、incoming pre_mix 及适用的历史状态起算，验收到 FFN 归一化后的 MoE router 输入。Prefill 和 decode 分列，分别核对该层负责写入的缓存或应当复用的 KV、索引来源。报告注明连续执行或分段文件交接，并用该次实际执行计算周期和利用率。

文本主干的 MoE 统一记入状态表的 `DS-MOE`。沿用来源层实际产生的 hidden、该层路由及专家权重，核对 384 选 6 的 ID 和权重、dispatch、按需加载、六路专家与共享专家、加权合并。Prefill 检查同一专家接收多个 token 后的写回位置，decode 检查单 token 的路径。合并后的 FFN mHC post 和下一层四路交接单列为集成检查。DSpark 的预测头使用独立配置，见其专项目录。

## L20 全局 KV 与 Indexer

S32 输入为归一化层输出接口上的合成 BF16 激活，形状为 `[32,5120]`。ratio=1，每个 token 发布一行 512 维全局 KV。T1 从位置 32 开始，重新载入 S32 运行产生的设备缓存。验收比较当前行、全部有效行以及写入范围之外的原始位。Indexer 使用同一上游设备运行的 RoPE 前 latent。单步 Indexer 同时接收上次输出的索引 K。

```powershell
& $dsPython compiler/tools/import_deepseek_v41_compressor.py --layer 20 --cached-index $dsIndex --output "$dsKV/weights"
& $dsPython compiler/tests/deepseek_v41_decoder_global_kv_test.py @dsCommon --weights "$dsKV/weights" --output-dir "$dsKV/prefill"
& $dsPython compiler/tests/deepseek_v41_decoder_global_kv_test.py @dsCommon --weights "$dsKV/weights" --previous "$dsKV/prefill" --tokens 1 --output-dir "$dsKV/decode32"
& $dsPython compiler/tools/import_deepseek_v41_indexer.py --layer 20 --cached-index $dsIndex --cached-header "$dsKV/weights/shard_header.json" --output "$dsIndexer/weights"
& $dsPython compiler/tests/deepseek_v41_indexer_test.py @dsCommon --stage full --weights "$dsIndexer/weights" --compressor "$dsKV/prefill" --output-dir "$dsIndexer/prefill"
& $dsPython compiler/tests/deepseek_v41_indexer_test.py @dsCommon --stage full --weights "$dsIndexer/weights" --compressor "$dsKV/decode32" --previous-indexer "$dsIndexer/prefill" --output-dir "$dsIndexer/decode32"
& $dsPython compiler/tests/deepseek_v41_indexer_test.py @dsCommon --stage topk --tokens 1 --candidates 513 --topk 512 --position 512 --topk-ratio 1 --output-dir "$dsIndexer/decode_top512"
```

全局 KV 以 BF16 保存，另测同一缓存按官方每 16 个值一组、E4M3 scale 的 FP4 量化误差。Indexer 的 Q/K 也采用 BF16，并用每 32 个值一组、E8M0 scale 的官方 FP4 量化对照分数及排序。S32 容得下全部可见位置。独立的 C513 测试用合成分数验证首次淘汰，不能用于估计真实权重在长上下文的 TopK 变化率。

## 跨层复用

L21 使用本层真实 Q 和滑窗 KV 投影权重、独立的合成归一化输入，以及 L20 设备输出的全局 KV。在 S32 窗口内，编译器可以提前给出完整因果行集。测试还将每个查询的实际读取行与 L20 发布的索引逐项比较。两个阶段分别计时。

```powershell
$dsL21="results/deepseek_v41_flash_layer21_attention"
& $dsPython compiler/tools/import_deepseek_v41_sparse_attention.py --layer 21 --cached-index $dsIndex --output "$dsL21/weights"
& $dsPython compiler/tests/deepseek_v41_layer2_qkv_test.py @dsCommon --weights "$dsL21/weights" --output-dir "$dsL21/qkv"
& $dsPython compiler/tests/deepseek_v41_sparse_attention_test.py @dsCommon --fixture decoder-reuse --consumer-weights "$dsL21/weights" --qkv-run "$dsL21/qkv" --global-kv "$dsKV/prefill" --indexer "$dsIndexer/prefill" --output-dir "$dsL21/core"
foreach ($dsLayer in 24,36) {
    $dsDir="results/deepseek_v41_flash_layer${dsLayer}_indexer"
    & $dsPython compiler/tools/import_deepseek_v41_indexer.py --layer $dsLayer --cached-index $dsIndex --output "$dsDir/weights"
    & $dsPython compiler/tests/deepseek_v41_indexer_test.py @dsCommon --stage full --weights "$dsDir/weights" --shared-indexer "$dsIndexer/prefill" --output-dir "$dsDir/prefill"
    & $dsPython compiler/tests/deepseek_v41_indexer_test.py @dsCommon --stage full --weights "$dsDir/weights" --shared-indexer "$dsIndexer/decode32" --output-dir "$dsDir/decode32"
}
```

L24 和 L36 各用自身的 Q 和 head 权重，读取 L20 实际执行生成的索引 K。两层的输入分别生成。短前缀上所有可见块都在候选集内，长前缀的候选块裁剪单独验收。上述隔离测试均不覆盖跨层四路 residual、通用 MoE 和主干 logits。

L20 使用和本层 compressor 完全相同的归一化激活。L39 使用自身的投影权重、L20 的全局 KV 和 L36 的重选结果。单步 Q/KV 测试从各层 S32 的实际滑窗继续，在物理环形窗口中检查写入行、历史行与未触及行。

```powershell
foreach ($dsLayer in 20,21,39) {
    $dsDir="results/deepseek_v41_flash_layer${dsLayer}_attention"
    & $dsPython compiler/tools/import_deepseek_v41_sparse_attention.py --layer $dsLayer --cached-index $dsIndex --output "$dsDir/weights"
    $dsIngress=@()
    $dsFixture="decoder-reuse"
    $dsSource="$dsIndexer/prefill"
    if ($dsLayer -eq 20) { $dsIngress=@("--input-run","$dsKV/prefill"); $dsFixture="csa-owner" }
    if ($dsLayer -eq 39) { $dsSource="results/deepseek_v41_flash_layer36_indexer/prefill" }
    & $dsPython compiler/tests/deepseek_v41_layer2_qkv_test.py @dsCommon @dsIngress --weights "$dsDir/weights" --output-dir "$dsDir/qkv"
    & $dsPython compiler/tests/deepseek_v41_sparse_attention_test.py @dsCommon --fixture $dsFixture --consumer-weights "$dsDir/weights" --global-kv "$dsKV/prefill" --indexer $dsSource --qkv-run "$dsDir/qkv" --output-dir "$dsDir/core"
    if ($dsLayer -eq 20) { $dsIngress=@("--input-run","$dsKV/decode32") }
    & $dsPython compiler/tests/deepseek_v41_layer2_qkv_test.py @dsCommon @dsIngress --previous-qkv "$dsDir/qkv" --weights "$dsDir/weights" --output-dir "$dsDir/qkv_decode32"
    $dsStepSource="$dsIndexer/decode32"
    if ($dsLayer -eq 39) { $dsStepSource="results/deepseek_v41_flash_layer36_indexer/decode32" }
    & $dsPython compiler/tests/deepseek_v41_sparse_attention_test.py @dsCommon --fixture $dsFixture --consumer-weights "$dsDir/weights" --global-kv "$dsKV/decode32" --indexer $dsStepSource --qkv-run "$dsDir/qkv_decode32" --output-dir "$dsDir/core_decode32"
}
```

同一 DDR 会话的交接测试在运行中执行 L20 的 Global KV 写回，然后由 L21 读取。以下命令检查最后一个 query 的 64 个头和完整前缀。

```powershell
& $dsPython compiler/tests/deepseek_v41_sparse_attention_test.py @dsCommon --fixture decoder-reuse --link-global-producer --last-query --consumer-weights "$dsL21/weights" --qkv-run "$dsL21/qkv" --global-kv "$dsKV/prefill" --indexer "$dsIndexer/prefill" --output-dir "$dsL21/native_handoff"
```

## L21 复用 L20 缓存至 MoE 输入

L21 的同范围 S32 测试复用 L20 的 `connected/global` 与 `connected/indexer` 产物。L21 使用独立的非对称四路 BF16 输入、非 one-hot 的 incoming pre_mix 和自己的真实参数。独立参考从这四路输入及 L20 的参考 KV 重算至 L21 的 MoE 输入。每个 query 的设备读行另与 L20 发布的索引对齐。S32 所有可见行均在 Top-512 内，长上下文剪枝单列。运行结果在 `layer21_attention/connected`，包括五段按执行顺序拼接的 runtime 流水和各阶段 ICU 程序路径。

```powershell
$dsL21="results/deepseek_v41_flash_layer21_attention"
& $dsPython compiler/tools/import_deepseek_v41_layer_attn.py --layer 21 --output-side --cached-header "$dsL21/weights/shard_header.json" --model-config results/deepseek_v41_flash_assessment/official_config.json --cached-index $dsIndex --output "$dsL21/output_weights"
& $dsPython compiler/tests/deepseek_v41_mhc_test.py @dsCommon --stage entry --weight-branch attn --weights "$dsL21/output_weights" --output-dir "$dsL21/entry"
& $dsPython compiler/tests/deepseek_v41_layer2_chain_test.py --layer 21 --build-dir $dsBuild
& $dsPython tools/lpu32_trace_utilization.py "$dsL21/connected"
```

## L20 四路输入到 MoE 入口

本用例从四路非对称 BF16 residual 和非 one-hot 的 incoming pre_mix 开始。mHC 合流和 RMSNorm 的实际输出同时供给主 Q/滑窗、全局 KV 和索引分支。投影输出经 mHC post、FFN mHC 和 FFN RMSNorm 形成 MoE 输入。跨程序张量通过文件交接。独立参考从原始四路输入重算输出、混合系数以及三种缓存。各阶段的实际 ICU 程序保存在本阶段的运行目录。

```powershell
$dsOwner="results/deepseek_v41_flash_layer20_attention"
& $dsPython compiler/tools/import_deepseek_v41_layer_attn.py --layer 20 --output-side --cached-header "$dsKV/weights/shard_header.json" --model-config results/deepseek_v41_flash_assessment/official_config.json --cached-index $dsIndex --output "$dsOwner/output_weights"
& $dsPython compiler/tests/deepseek_v41_mhc_test.py @dsCommon --stage entry --weight-branch attn --weights "$dsOwner/output_weights" --output-dir "$dsOwner/entry"
& $dsPython compiler/tests/deepseek_v41_layer2_chain_test.py --layer 20 --build-dir $dsBuild
```

S32 四路输入至 MoE 输入的端到端相对 L2 为 0.5665%，cosine 为 0.999984。`connected/summary.json` 记录各类输出和持久缓存的误差，`connected/runtime.pipeline.csv` 按顺序拼接七段实际运行。排除每段末端诊断回读后共 5,433,279 周期。L19 产生的四路 residual 和 L20 的最终层输出需要另行联测。

### L20 MoE 路由、共享专家和 routed expert 权重入口

路由和共享专家读取 `connected/tail/actual.0.bin` 中的 32 行真实设备输出。使用相同的目标配置，RCU 运行器与指令导出器须来自同一版本。下面的 packed FP4 用例取实际路由到专家 186 的 token，分别检查 W1（Gate）和 W3（Up）的前 32 行和前两个 K32。C++ 测试夹具初始化 SRAM，并描述 MEM、MXM 指令域。`ftlpu-compile --input-stage command --icu-compression raw-macro` 生成测试实际加载的二进制。两次测试各自检查权重缓冲和累加器。完整专家的 Kernel IR lowering 和 DDR 权重分页需单独验收。

```powershell
$dsTail="$dsOwner/connected/tail"
$dsRouter="results/deepseek_v41_flash_layer20_router_prefill"
$dsShared="results/deepseek_v41_flash_layer20_shared_expert_prefill"
$dsExpert="results/deepseek_v41_flash_layer20_routed_expert_prefill"
$dsTarget="$dsOwner/entry/target_config.json"
& $dsPython compiler/tools/import_deepseek_v41_router.py --layer 20 --cached-index $dsIndex --output "$dsRouter/weights"
& $dsPython compiler/tests/deepseek_v41_layer0_router_test.py --layer 20 --input-run $dsTail --build-dir $dsBuild --target-config $dsTarget --routing-build tmp/build-encoder-127x
& $dsPython compiler/tools/import_deepseek_v41_expert.py --layer 20 --shared --cached-index $dsIndex --output "$dsShared/weights"
& $dsPython compiler/tests/deepseek_v41_shared_expert_test.py --input-run $dsTail --build-dir $dsBuild --target-config $dsTarget --output-dir $dsShared
& $dsPython compiler/tools/import_deepseek_v41_expert.py --layer 20 --expert 186 --cached-index $dsIndex --output "$dsExpert/weights"
& $dsPython compiler/tests/deepseek_v41_packed_fp4_ingress_test.py --weights "$dsExpert/weights" --router $dsRouter --build-dir $dsBuild --output-dir "$dsExpert/packed_ingress"
& $dsPython compiler/tests/deepseek_v41_packed_fp4_ingress_test.py --weights "$dsExpert/weights" --router $dsRouter --build-dir $dsBuild --projection w3 --output-dir "$dsExpert/packed_ingress_up"
```

路由通过原生 RCU 选出全部 192 个专家 ID，包含 bias 的选路和去掉 bias 后的权重归一化均已比对。共享专家的 Gate、Up 和同输入的 Down 与局部参考逐位一致，从 MoE 输入到共享专家输出的相对 L2 为 0.2186%。路由三段的合成时间线在 `$dsRouter/combined`，共享专家的时间线和各 ICU 指令在 `$dsShared`。

在分开构建编译器和运行器的工作区，FP4 测试的 `--compiler` 指定编译器可执行文件，`--build-dir` 指定一起编译的运行器和 ICU 导出器。可用 `cmake --build <build> --config Release --target packed_fp4_weight_file_runner ftlpu_icu_program_export` 构建这两个目标。

专家 186 的 Gate 和 Up 共用同一个 1,703 字节的程序镜像。每次装入 64 个逐行 E8M0 参数向量和 64 个 E2M1 权重向量，检查 2,048 个 BF16 权重与 32 个 FP32 累加结果，全部逐位一致。每次用时 1,472 周期，扣除启动加载后为 1,087 周期，其中东侧 MXM 发出两次 Compute，VXM 为零。这个利用率只描述该驻留权重入口测试。目录中的 `runtime.pipeline.csv` 对应实际执行，`runtime_icu_programs/index.csv` 索引每个物理队列。

### 单个 routed expert 输出页的完整 K 归约

下列用例沿用上述路由和 checkpoint。输入为专家 186 收到的 BF16 token、32 个输出通道的原始 packed E2M1 权重和每行每 K32 的 E8M0 scale。选取 Gate 的列 0–31 和 Up 的列 32–63，两者的归约维度均为 5,120。每页向设备传输 81,920 字节权重、5,120 字节 scale 和 10,240 字节激活。SXM 在片上展开 scale，MXM 用 BF16 乘和 FP32 分组累加。

```powershell
$dsBuild="build-ftlpu-vs2026-direct"
$dsPage=@("--weights","$dsExpert/weights","--router",$dsRouter,"--build-dir",$dsBuild,"--compiler","$dsBuild/compiler/ftlpu-compile.exe")
cmake --build $dsBuild --config Release --target ftlpu_compile compiled_stage_file_runner packed_fp4_weight_file_runner ftlpu_icu_program_export
& $dsPython compiler/tests/deepseek_v41_compact_fp4_projection_test.py @dsPage --projection w1 --output-dir "$dsExpert/compact_gate"
& $dsPython compiler/tests/deepseek_v41_compact_fp4_projection_test.py @dsPage --projection w3 --first-column 32 --output-dir "$dsExpert/compact_up"
& $dsPython compiler/tests/deepseek_v41_compact_fp4_projection_test.py @dsPage --kernel --projection w1 --output-dir "$dsExpert/kernel_gate"
& $dsPython compiler/tests/deepseek_v41_compact_fp4_projection_test.py @dsPage --kernel --projection w3 --first-column 32 --bf16-output --output-dir "$dsExpert/kernel_up"
& $dsPython compiler/tests/deepseek_v41_compact_fp4_projection_test.py @dsPage --kernel --projection w2 --first-column 5088 --bf16-output --output-dir "$dsExpert/kernel_down"
```

`compact_gate` 和 `compact_up` 经 Command IR 发射真实 raw-macro，分别检查 32 个 FP32 累加器结果。每份结果的 `summary.json` 记录输入哈希、实际执行命令和校验结果，`runtime.pipeline.csv` 与 `runtime_icu_programs/index.csv` 包含启动 C2C 传输及计算。全通道 Gate、Up、SwiGLU 和 Down 的连续用例见下文。

`--kernel` 从具有三个逻辑张量输入的 `ftlpu.kernel.packed_fp4_projection` 编译同一页。普通 `compiled_stage_file_runner` 使用 ModelSession，执行编译器指定的布局、C2C 输入、计算和输出回读。`actual.runtime.ftlpu` 与 `actual.pre_execution` 为实际加载的程序，导出的 ICU 索引覆盖二者。Gate 验 FP32 输出，Up 验 BF16 写回，参考值都按 160 个 K32 分组累加。两个测试均记录 MXM 点积发射率，ACC_READ 单列。每页的 `summary.json` 同时记录冷启动时间、ICU 逻辑周期和输出诊断回读时间。

Down 的独立用例检查 W2 最后 32 个输出通道（5,088–5,119），覆盖全部 K=2,304。输入夹具取同一个设备 token，按官方 W1/W3 计算 BF16 Gate 和 Up，应用模型配置中的裁剪及设备实际选中的路由系数，得到 BF16 的 weighted SwiGLU 向量。设备执行 W2 的 72 个 K32 并写回 BF16。这个用例可定位 Down 的权重、scale 和输出写回问题。下文连续用例直接消费设备生成的全部 2,304 个通道。

500 MHz、51.2 GB/s 下，ModelSession 三个单输出页的设备回读均有 32 项与参考逐位相同。下表首个周期来自首个 C2C 输入，末端诊断回读另计。MXM 以东西两个阵列的点积发射槽为分母。每个用例另有一次 ACC_READ。

| 投影 | C2C 输入字节 | 入口周期 | ICU 逻辑周期 | 入口至计算结束周期 | 诊断回读周期 | 净 MXM | 净 VXM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gate | 97,280 | 3,080 | 92,403 | 95,483 | 54 | 0.0866% | 0% |
| Up | 97,280 | 3,080 | 92,403 | 95,483 | 54 | 0.0866% | 0% |
| Down | 43,776 | 1,471 | 41,715 | 43,186 | 51 | 0.0863% | 0% |

### 单个 routed expert 的设备内连续执行

用同一个 CModel 实例执行专家 186 实际收到的 token。入口取 L20 的 MoE hidden，以及 RCU 已选中该专家的路由系数。两侧 MXM 分别执行 Gate 和 Up，按 N32 分页直接写入公共 SwiGLU 图的输入地址，另一半球的副本由无 ALU 的 SR 路径补齐。VXM 完成限幅、SiLU、逐元素乘和路由加权，Down 读取其 BF16 planar 输出。权重使用原始 E2M1 字节和每输出行、每 K32 的 E8M0 scale。MXM 在片上反量化，BF16 乘、FP32 分组累加。Gate、Up、加权激活和最终输出各有一次 BF16 写回。

```powershell
cmake --build $dsBuild --config Release --target ftlpu_compile ftlpu_link_packed_expert packed_fp4_weight_file_runner ftlpu_icu_program_export
$dsRoot = "results/deepseek_v41_flash_layer20_routed_expert_prefill"
$dsArgs = @("--weights","$dsRoot/weights","--router","results/deepseek_v41_flash_layer20_router_prefill","--build-dir","build-ftlpu-vs2026-direct")
$env:PYTHONPATH = "compiler/tools;compiler/tests;tmp/official_dense_deps"
& $dsPython compiler/tests/deepseek_v41_native_expert_test.py @dsArgs --smoke --output-dir "$dsRoot/native_smoke"
& $dsPython compiler/tests/deepseek_v41_native_expert_test.py @dsArgs --output-dir "$dsRoot/complete_expert"
& $dsPython tools/export_icu_image_series.py "$dsRoot/complete_expert" "build-ftlpu-vs2026-direct/runtime/ftlpu_icu_program_export.exe"
```

`--smoke` 取 checkpoint 子矩阵，H=128、I=64，覆盖两轮 Gate/Up 和两轮 Down。完整用例 H=5,120、I=2,304。C++ 链接器 `ftlpu-link-packed-expert` 从向量图的实际绑定生成 `expert.plan`（分段及 DDR 字节范围）、`expert.bindings.ftlpu`（物理布局）和 `linked/`（每阶段的 raw-macro 程序）。运行器读取该计划。每页 C2C 数据入口、iMEM 加载、原生 ICU 执行在同一时钟上计时，中间张量驻留 SRAM。独立指标检查 Gate、Up 和设备加权激活驱动的 Down 逐位一致，另检查整个专家的相对 L2。以各目录实际生成的 `summary.json` 判定通过。`images/index.csv` 给出实际装载镜像，`runtime_icu_programs/index.csv` 按阶段和物理 ICU 关联解码后的指令 CSV 与 iMEM 字节，相同队列内容共享文件。`runtime.pipeline.csv` 对应多页设备执行，`trace/` 下可逐页查看，`egress.txt` 单列最终 C2C 回读区间。MXM 利用率只统计点积 Compute，AccumulatorRead 的发射次数单列。

在 500 MHz / 51.2 GB/s 下，S32 的 token 31、slot 2 路由到 L20 专家 186。该专家的 Gate/Up 共 72 页，加权 SwiGLU 一段，Down 共 80 页。Gate、Up 各 2,304 个 BF16 结果逐位一致。加权激活和最终输出的相对 L2 分别为 0.1233% 和 0.2145%，均在原定 0.30% 阈值内。以设备加权激活驱动独立 W2 参考，5,120 个 Down 输出全部逐位一致。

| 实测范围 | 周期 | 净 MXM 点积发射率 | 净 VXM 有效发射率 |
|---|---:|---:|---:|
| 完整专家，从首次 C2C 输入到结果驻留 | 11,142,320（22.28464 ms） | 0.1732% | 0.00126% |

上述净利用率的分母为 9,975,646 个计算窗口周期。东西两侧合计发射 34,560 次点积，另有 304 次 ACC_READ。C2C 入口传输 18,822,016 字节，耗时 229,324 周期，其余窗口外的 937,350 周期为各页程序装载至逻辑执行开始的开销。末端 C2C 诊断回读另耗时 1,314 周期。这里测量一个 token 的单个专家；共用 MoE 的六专家、共享专家及合并有独立的验收项。

## 长上下文候选块与 DSpark

候选测试给入 16,385 个合成打分，L20 每 8 个位置取块内最大值，保留 2,048 块。最新部分块强制入选。这组输入恰好需要淘汰一个旧块。DSpark 的独立用例给入 5 个草稿位置的 hidden 和 Markov embedding，检查最后一级的 FP32 置信度输出。

```powershell
& $dsPython compiler/tests/deepseek_v41_candidate_blocks_test.py @dsCommon --output-dir results/deepseek_v41_flash_layer20_candidate_blocks/decode16385
$dsDraft="results/deepseek_v41_flash_dspark_confidence"
& $dsPython compiler/tools/import_deepseek_v41_dspark_confidence.py --cached-index $dsIndex --output "$dsDraft/weights"
& $dsPython compiler/tests/deepseek_v41_dspark_confidence_test.py @dsCommon --weights "$dsDraft/weights" --output-dir "$dsDraft/decode"
```

## 周期和利用率

运行目录中的 `summary.json` 保存命令行、局部验收、输入来源和时序。以 `status=passed` 作为该子段数值验收依据。`runtime.pipeline.csv` 是执行流水，`runtime_icu_programs` 内是每个实际运行 ICU 队列的程序。

```powershell
& $dsPython tools/lpu32_trace_utilization.py "$dsKV/prefill" "$dsKV/decode32" "$dsIndexer/prefill"
```

状态表主列以冷启动至计算结束为分母，包含外存访问与等待，扣除末端诊断回读。MXM 按东西两个 Compute 单元取均值。VXM 按八组镜像 ALU 通道取均值，剔除 NOP 和 Bypass。单次 invocation 的周期若能严格拆成净执行、权重页等待与 iMEM 重载，明细再给出净执行口径。多段执行的利用率须按同一时间轴重新统计。
