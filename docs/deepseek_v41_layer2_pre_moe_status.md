# Layer2 到 MoE 前：设备链状态与两个编译边界

状态：2026-11-18。权重已就绪并交叉校验；两个编译边界都已定位并解决，layer2 输出侧
（逆 YaRN RoPE → 分组 O_A → O_B → attention mHC post → FFN mHC → FFN norm）现在作为
**单个程序**编译、在 CModel 上执行并数值通过。前端（mHC 入口到 Q/KV 与 Indexer）仍缺
一个整层单程序，原因见文末。

## 已完成的层型判断

`model_inventory.json` 的 `layer_plan` 与官方 `config.json` 一致：layer2 为
`causal_encoder` / `attention_mode=full` / `compress_ratio=2`，且同时是
`kv_source_layer_ids=[2,8,14,20]` 与 `index_source_layer_ids=[2,8,14,20,24,28,32,36]`
的成员。因此 layer2 是完整的 KV 与 Index 产出层，要跑 compressor、compressed-position
RoPE、Global KV、Indexer 和 TopK 全链路，不是 `reuse` 消费层。

官方 `inference/model.py` 的 `DecoderLayer.forward` 明确了顺序，本次据此实现：

```
residual = x
attn_pre, attn_post, attn_comb = hc_mixes(x, hc_attn_*)
x = hc_pre(x, pre_mix)          # incoming pre
x = attn_norm(x)                # 之后的 compressor / indexer / Q,KV 都用这个归一化结果
x = attn(x, start_pos, ...)
x = hc_post(x, residual, attn_post, attn_comb)
residual = x
ffn_pre, ffn_post, ffn_comb = hc_mixes(x, hc_ffn_*)
x = hc_pre(x, attn_pre)         # 注意是 attn_pre，不是 incoming
x = ffn_norm(x)
x = ffn(x, image_mask)
x = hc_post(x, residual, ffn_post, ffn_comb)
```

同时确认了两点此前不确定的语义：`Compressor` 读的是 `attn_norm` 之后的 X 并自带
`compressor.norm`（`RMSNorm(head_dim=512)`）；`Indexer` 的 `weights_proj` 与
`wq_a` 也读同一份归一化 X，而 `wq_b` 读的是 `q_norm(wq_a(x))`。

`config.json` 的 `compress_ratios` 为 `[0,0,2,2,...,2,1,1,...,1,0,0,0]`：
layer0/1 为0（无压缩）、layer2–19 为2、layer20–39 为1。这印证了
`compress_ratio=1` 表示不压缩，decoder 段没有 compressor，KV 全部由 layer20 产出。

## 权重：29 个角色，已交叉校验

`compiler/tools/assemble_deepseek_v41_layer2_weights.py` 把三处已验证的导入汇编到
`results/deepseek_v41_flash_layer2_pre_moe_prefill/weights_combined`：

- `layer2_attn_prefill`：21 个角色（attn_norm、q/kv norm、wq_a/wkv/wq_b、
  wo_a/wo_b 及各自 E8M0 scale、attn_sink、ffn_norm、hc_attn_*、hc_ffn_*）
- `layer2_compressor_prefill`：`comp_wkv`、`comp_wgate`、`comp_norm`（BF16）
- `layer2_indexer_prefill`：`idx_wq_b`、`idx_wq_b_scale`、`idx_weights_proj`、
  `idx_wk`、`idx_k_norm`

Indexer 与 attention 各自独立导入过共享的 query 通路，汇编时逐字节比对并断言一致，
结果记入 `provenance.json` 的 `shared_query_duplicates`：

```
attn_wq_a       == Indexer:wq_a       (bit identical)
attn_wq_a_scale == Indexer:wq_a_scale (bit identical)
attn_q_norm     == Indexer:q_norm     (bit identical)
```

每个角色都记录 `assembled_from={directory, role, file, sha256}`，全程重算 SHA256。
汇编脚本可重复执行：已存在的角色只有在字节完全相同时才跳过，否则直接失败。

## 设备链与两个编译边界

layer2 的前端无法作为一个 `program.ftlpu` 编译，实测两个独立边界。

### 边界一：produced 16 行矩阵不能作为 MXM 左操作数

把 mHC 入口、attn norm、Q/KV、YaRN RoPE、Compressor、Global KV 和 Indexer 放进同一张图，
编译器在 MXM 的 K 分片打包拷贝处失败：

```
error: packed MEM copy requires lane-preserving words;
       materialize the logical matrix before transpose: idx_k_raw.batch0.row0.k0
```

三种写法都复现：权重按 `[N,K]` 走设备端 `transpose`；权重按 `[K,N]` 预转置成图输入；
以及先过一次 `vector_alu` 恒等。最小复现（只有 `csa_compressor` 输出直接喂
`matmul(latent[16,512], wk^T[512,128])`）同样失败。

对照：`deepseek_v41_indexer_test.py` 的同形状 `matmul(16×512, 512×128)` 通过，
差别只在它的 `latent` 是**图输入**。因此这是「produced 张量 → MXM 打包拷贝」的限制，
不是形状问题。`compiler/src/.../LogicalKernelGraphToSchedule.cpp:4551` 是抛出点，
其上方注释明确写了被动 SR 传输只能整字搬运、不能把源 lane 换到目标 lane。

### 边界二：图 SRAM 预算不足 —— 已按 head 分组 tile 解决

只保留输出侧时，编译器报：

```
error: graph SRAM allocation failed for -2:2 rows=32768
```

诊断打印出的关键一行是：

```
graph: binding context_inverse_rope.input bytes=2097152
```

失败的不是 `context_flat`，而是**逆 RoPE 的输入 binding**。`context` 是外部图输入，
编译器把它落成一份 2 MB 的 planar binding；`32×64×512 = 1048576` 个 bf16 = 32768 行，
而一个 region 就是一个 slice 的一个 bank：`8192` 行 × 2 个字节平面 = `16384` 行。
`context_flat` 是 `reshape` 出来的别名，被折叠进同一个 binding，所以删掉它也不解决问题
（这也解释了此前"把 `context_flat` 从导出列表移除、错误完全相同"的现象）。

逆旋转逐 head 独立，所以 tile 轴就是 head 轴。取 `HEADS_PER_TILE = HEADS / o_groups = 8`：

- `context` 拆成 8 个 `[32,8,512]` 图输入（拼接后与上游张量逐字节相同，脚本内断言）；
- 8 个 `rope` 各自 `heads=8`，binding 变成 `262144` 字节 = 4096 行，有 4 倍余量；
- `context_flat` 用 `indexed_view` 显式 gather 拼回 `[32,32768]`。它是纯逻辑视图：
  `IndexedViewOp` 的 lowering 只重映射 element refs（`t.refs[i] = src.refs.at(index)`），
  不为 32768 行分配 home，因此不触发容量上限；
- 8 个 head 一组正好对上 `o_groups=8`，所以每个 tile 恰好喂给分组 O_A 的一个 group，
  分组边界与 tile 边界对齐，`attn_wo_a` 不需要任何权重切片。

改完后 `structure.json`：358 节点、`o_a` 16 页、`o_b` 20 页、
`native_output_archive_copies=0`、无 `distributed16`。

两个控制实验排除了"编译器变了"和"YaRN 的问题"：同一个 `ftlpu-compile.exe` 复跑 layer0
的 `kernel.mlir` 退出码 0；把逆旋转从 YaRN 换成 `theta=1e4` 的普通 RoPE 错误完全相同。

### 验收结果（`results/deepseek_v41_flash_layer2_pre_moe_prefill/summary.json`）

`status=passed`，1,579,403 周期，`host_operations=0`，`weight_page_runtime_wait_cycles=0`，
36 次权重页预取、3 次 imem 重载。限值 `relative_l2<1%`、`cosine>0.9999`。

| 输出 | relative_l2 | cosine |
|---|---|---|
| `o_a` | **0（逐位一致）** | 1.0 |
| `o_b` | **0（逐位一致）** | 1.0 |
| `attn_post` | 0.055% | 0.99999985 |
| `ffn_pre` | 0.087% | 0.99999962 |
| `ffn_comb` | 0.107% | 0.99999944 |
| `attn_pre` | 0.114% | 0.99999939 |
| `ffn_post` | 0.116% | 0.99999933 |
| `moe_input` | 0.269% | 0.99999638 |
| `attention_residual` | 0.281% | 0.99999606 |
| `attn_comb` | 0.311% | 0.99999519 |

局部校验（都用设备自己的中间结果当输入，因此只考验被检算子）：`o_a` 对"参考逆旋转 +
同一分组投影"逐位一致、`o_b` 对同一 O_A 逐位一致、`attention_post`（`hc_post` 展开）
`relative_l2 = 0`、逆旋转往返 `relative_l2 = 1.77e-4`。

`o_a`/`o_b` 逐位一致是这次 tile 最强的证据：它同时证明逆 YaRN 调度、head 分块、
`indexed_view` 拼装和分组投影四件事都对，任何一处错位都会破坏逐位相等。


### 已通过的既有程序（layer2 链路可直接引用）

| 环节 | 结果目录 | 状态 |
|---|---|---|
| mHC 入口 | `results/deepseek_v41_flash_layer2_mhc_entry_prefill` | passed |
| Compressor（cr=2，pre-RoPE） | `results/deepseek_v41_flash_layer2_compressor_prefill` | passed |
| compressed RoPE + Global KV | `results/deepseek_v41_flash_layer2_global_kv_prefill` | passed |
| Indexer + TopK | `results/deepseek_v41_flash_layer2_indexer_prefill` | passed |
| 稀疏注意力核（TopK→地址→C2C→共享核） | `results/deepseek_v41_flash_layer2_sparse_attention_prefill` | passed |
| Q/KV + YaRN（无 mHC、无 attn_norm） | `results/deepseek_v41_flash_layer2_qkv_prefill` | 仅权重，无 summary |

稀疏核的 `acceptance.json` 里 `dynamic_selection.identical_instruction_programs=true`
且 `changed_scores=true`、32 个 query 全部换选，这是「同一编译产物、输入改变后选择改变」
的现有证据，可作为 MoE 阶段同类验收的参照。

## 一个必须记住的 fixture 约束：hc_mixes 的 Sinkhorn 只在真实激活上稳定

第一次跑通时（`residual_in` 还是 `rng.normal` 合成的四流噪声），32 个 token 里 31 个
`attn_comb` 误差 ≤0.55%，但 token 25 偏离 **9.5%**，把 `attention_residual` 顶到 1.41%、
`moe_input` 顶到 1.76%，超出 1% 限值。

诊断过程与结论：

- token 25 的 4×4 logits 动态范围是 `-42.25 … +9.50`，softmax 后最小列和只有 `0.0127`；
  Sinkhorn 20 次迭代结束时行和仍在 `[0.9927, 0.9810, 1.0506, 0.9724]` 漂移，即**没有收敛**。
  设备停在漂移轨迹上的另一个点，不是算错。
- 排除了舍入：把参考的 Sinkhorn 从 float64 换成 float32，`relative_l2 = 6.1e-8`；
  对 bf16 投影做随机 ±1 ULP 扰动 12 次，`attn_comb` 变化上限 0.6%（token 25 上限 0.4%）；
  换迭代次数 18/19/20/21/22 也匹配不上设备。
- 排除映射错误：设备的 32 个 token 逐个自匹配到同一 token（对角最优），
  token 25 与转置的 `relative_l2 = 1.17`。

所以问题不在 tile，也不在 `hc_mixes`，而在**输入条件数**：合成噪声造出了一个近乎退化的
4×4。改用 layer1 已验收程序的真实四流残差后，最小初始列和从 `0.0127` 升到 `0.0492`，
`attn_comb` 落到 0.311%，全链路通过。这条约束已写进测试脚本：`--residual` 是必填参数，
测试不再合成 `residual_in`。

## 未完成的部分

- 前端（mHC 入口 → attn norm → Q/KV → YaRN → Compressor → Global KV → Indexer → TopK）
  仍没有整层单程序。旧尝试 `results/deepseek_v41_flash_layer2_pre_moe_prefill/front`
  卡在 `graph SRAM allocation failed for -3:9 rows=32768`，那是**导出**的 `q_rope`
  （`[32768,32]`）超出一个 region 的容量。修法与输出侧同源：`wq_b` 按 8 个 head 组各做
  一次投影（`n=4096`），每块单独 RoPE、单独导出，代价是导出契约从 1 个张量变成 8 个分片。
  注意该目录的 `summary.json` 来自旧版本脚本（命令行里的 `--stage front` 已不存在），
  不能当作当前状态。
- MoE 路由、专家、MoE 后 mHC post 未做。
- layer2 的端到端（前端 + 稀疏核 + 输出侧串成一层）还没有单程序数值结果；上表只覆盖
  输出侧这一段。

## 复现

```powershell
D:\Apps\Anaconda3\python.exe compiler\tools\import_deepseek_v41_layer_attn.py --layer 2 `
  --endpoint https://hf-mirror.com/ `
  --output results/deepseek_v41_flash_layer2_attn_prefill/weights
D:\Apps\Anaconda3\python.exe compiler\tools\assemble_deepseek_v41_layer2_weights.py `
  --output results/deepseek_v41_flash_layer2_pre_moe_prefill/weights_combined
$env:PYTHONPATH='compiler/tools;compiler/tests'
D:\Apps\Anaconda3\python.exe compiler\tests\deepseek_v41_layer2_pre_moe_test.py `
  --build-dir build-ftlpu-vs2026-direct `
  --target-config ../FTLPU-CMODEL/config/ftlpu-lpu32.json `
  --weights results/deepseek_v41_flash_layer2_pre_moe_prefill/weights_combined `
  --model-config tmp/deepseek_v41_assessment_20261104/config.json `
  --context-run results/deepseek_v41_flash_layer2_sparse_attention_prefill/core `
  --residual results/deepseek_v41_flash_layer1_pre_moe_prefill/attention_residual.expected.npy `
  --output-dir results/deepseek_v41_flash_layer2_pre_moe_prefill
```

整轮约 26 分钟（编译约 6 分钟，仿真 1,579,403 周期）。加 `--prepare-only` 只编译，
加 `--reuse-program` 复用已编译产物只重跑仿真（会先比对源码、目标和可执行文件哈希）。
`summary.json` 记录 `status`、每个输出的 `metrics`、`local_metrics` 和 `runtime` 计数；
`compile.log` 里 `graph: binding ...` 行可以直接看到每个输入 binding 的行数。
