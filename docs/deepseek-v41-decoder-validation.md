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

## L20 四路输入到 MoE 入口

本用例从四路非对称 BF16 residual 和非 one-hot 的 incoming pre_mix 开始。mHC 合流和 RMSNorm 的实际输出同时供给主 Q/滑窗、全局 KV 和索引分支。投影输出经 mHC post、FFN mHC 和 FFN RMSNorm 形成 MoE 输入。跨程序张量通过文件交接。独立参考从原始四路输入重算输出、混合系数以及三种缓存。各阶段的实际 ICU 程序保存在本阶段的运行目录。

```powershell
$dsOwner="results/deepseek_v41_flash_layer20_attention"
& $dsPython compiler/tools/import_deepseek_v41_layer_attn.py --layer 20 --output-side --cached-header "$dsKV/weights/shard_header.json" --model-config results/deepseek_v41_flash_assessment/official_config.json --cached-index $dsIndex --output "$dsOwner/output_weights"
& $dsPython compiler/tests/deepseek_v41_mhc_test.py @dsCommon --stage entry --weight-branch attn --weights "$dsOwner/output_weights" --output-dir "$dsOwner/entry"
& $dsPython compiler/tests/deepseek_v41_layer2_chain_test.py --layer 20 --build-dir $dsBuild
```

验收完成后，`connected/summary.json` 记录从同一四路输入计算出的最终相对 L2 与 cosine；`connected/runtime.pipeline.csv` 按顺序拼接各次真实运行。L19 产生的 residual、MoE 路由与专家、最终层输出属于后续验收。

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
