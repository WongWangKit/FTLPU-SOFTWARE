# Layer0 到 MoE 前：模型入口层独立 prefill 验收

状态：2026-11-18 完整 raw-macro 执行与数值验收通过，`summary.json` 为 `passed`。

范围为 DeepSeek-V4.1-Flash-1017 固定 revision `1bae0e10` 的 layer0，batch1、seq32、起始位置0。
layer0 在 `model_inventory.json` 的 `layer_plan` 中为 `role=causal_encoder`、
`attention_mode=swa_only`、`compress_ratio=0`、`engram=false`，不产出 KV 给其他层、
也不是任何层的 `kv_owner`/`index_owner`。因此本层只走 dense SWA，不含 compressor、
indexer、TopK 稀疏寻址和 Engram 查表。

layer0 是模型入口层，没有上游 FFN 为其生成四路 incoming pre mix。本次固定采用
模型初始 one-hot fixture：流0 承载 BF16 X `[32,4,5120]`，其余三路为零；
incoming pre mix 为每 token `[1,0,0,0]`。这与 layer1 用非对称合成 X 加非 one-hot
incoming pre 的约定不同，二者不可互换：layer1 的 pre 必须来自 layer0 的 FFN 输出。

逻辑顺序：

1. 从 X 计算 attention mHC mixes；用 one-hot incoming pre 折叠四路。
2. attention RMSNorm、Q_A/KV、各自 RMSNorm、Q_B、部分 RoPE。
3. 带 sink 的 causal SWA、逆 RoPE、分组 O_A、O_B。
4. attention mHC post，得到新的四路 residual `[32,4,5120]`。
5. 从该 residual 计算 FFN mHC mixes；用本层 attention 生成的 attn_pre 折叠四路。
6. FFN RMSNorm，输出 MoE 输入 `[32,5120]`。

不执行 MoE 路由、专家或 MoE 后的 mHC post。不宣称完整 layer0、完整 encoder
或完整模型。保留 MoE 前 residual、FFN post/comb、传给 layer1 的 FFN pre，
以及 BF16 KV `[32,512]`、位置为32；这次不执行 decode。

精度沿用已确认策略：BF16 激活；官方 FP8 投影权重（E4M3FN）与每 32×32 块 E8M0
scale 在 MXM IW 入口反量化为 BF16，FP32 累加；mHC 参数离线 BF16 RNE，FP32 内部
计算，mix 边界 BF16。原有特殊 ALU 精度不变。

端到端及所导出局部输出要求 relative L2 <1%、cosine >0.9999；失败时修实现或报告
误差，不自动放宽阈值。

Python 只负责导入、逻辑图和独立参考，C++ 编译器负责布局、分页、融合、排程，
CModel 使用真实 raw-macro 执行。整个图不经 host 中转中间算子输出，
`host_operations=0`。

固定目录：`results/deepseek_v41_flash_layer0_pre_moe_prefill`。

编译结构：390 个节点，无页间重叠组，无激活 FP8 QDQ，无 native projection 输出
归档复制。五类投影均使用共用 MXM lowering，分页数为 Q_A 4 / KV 2 / Q_B 21 /
O_A 16 / O_B 20，合计63 页，与运行时 63 次权重页预取一致。
静态排程最大周期为 2,561,511（`program.ftlpu.resource_plan.json` 的
`original_max_cycle` 与 `max_cycle` 相同，`extra_compute_schedule_cycles=0`），
加末尾 drain 后程序在 2,561,639 周期完成。静态排程不是包含外存等待的运行时延。

```powershell
# 1) 导入 layer0 的 ffn_norm 与 FFN mHC 参数（huggingface.co 被挡时走镜像）
D:\Apps\Anaconda3\python.exe compiler\tools\import_deepseek_v41_layer0_pre_moe.py `
  --endpoint https://hf-mirror.com/ `
  --output results/deepseek_v41_flash_layer0_pre_moe_prefill/weights
# 2) 把已验证的四个 layer0 权重目录按规范名汇编进同一目录，全程校验 SHA256
D:\Apps\Anaconda3\python.exe compiler\tools\assemble_deepseek_v41_layer0_weights.py
# 3) 编译 + 执行 + 数值验收
D:\Apps\Anaconda3\python.exe compiler\tests\deepseek_v41_layer0_pre_moe_test.py `
  --build-dir build-ftlpu-vs2026-direct `
  --target-config ../FTLPU-CMODEL/config/ftlpu-lpu32.json `
  --weights results/deepseek_v41_flash_layer0_pre_moe_prefill/weights `
  --model-config tmp/deepseek_v41_assessment_20261104/config.json `
  --output-dir results/deepseek_v41_flash_layer0_pre_moe_prefill
```

可先加 `--prepare-only` 检查编译，再用相同参数加 `--reuse-program` 执行。
输出为实际 `runtime.pipeline.csv`、`runtime_icu_programs/index.csv`，以及数值/
计算周期/初始入口/外存等待/诊断回读的 `summary.json`。
`compile_manifest.json` 记录 kernel.mlir、目标配置、三个可执行文件、
21 个权重文件和 `provenance.json` 的 SHA256。

## 验收结果

18 个输出全部通过 relative L2 <1%、cosine >0.9999 的原定要求。
与设备实际输入对应的 Q_A、KV、Q_B、O_A、O_B 投影结果，以及 attention mHC post
的五个局部输出（attn_pre/post/comb、attention_rmsnorm、attention_residual）
在 `local_metrics` 中 relative L2 为0、cosine 为1，即逐位一致。
以下端到端指标包含上游误差传播，参考为本次约定的 BF16 部署精度。

| 输出 | 相对 L2 | Cosine |
|---|---:|---:|
| MoE 输入 `[32,5120]` | 0.194462% | 0.999998116 |
| attention 四路 residual `[32,4,5120]` | 0.268276% | 0.999996425 |
| KV state `[32,512]` | 0.245532% | 0.999996986 |
| FFN pre `[32,4]` | 0.106331% | 0.999999470 |
| FFN post `[32,4]` | 0.255271% | 0.999996773 |
| FFN comb `[32,4,4]` | 0.115963% | 0.999999366 |

所有输出中相对 L2 最大的是 O_A：0.467164%，仍在阈值内；其局部投影结果逐位一致，
误差来自上游 Q_B/context 的 BF16 传播。context_flat 为 0.364288%，
O_B 为 0.452985%。

执行使用 64 个 epoch、63 个动态权重页，共 126,615,552 字节（120.8 MiB）。
本轮不涉及 C2C 查表：`table_input_rows=0`、`table_input_cycles=0`、
`table_address_plan_us=0`。host 模型算子数为0。

## 设备时延与剩余开销

500 MHz / 51.2 GB/s，以下取自本次真实执行：

| 项目 | 周期 | 毫秒 |
|---|---:|---:|
| 初始输入、常驻数据和程序准备 | 199,460 | 0.398920 |
| 静态计算排程及末尾 drain | 2,561,639 | 5.123278 |
| 运行时权重页等待 | 6,794 | 0.013588 |
| 6 次 iMEM 重载 | 55,962 | 0.111924 |
| 冷启动至计算完成（以上合计） | **2,823,855** | **5.647710** |
| 18 个输出的诊断回读，另计 | 428,124 | 0.856248 |
| 包含诊断回读的 trace 总长 | 3,251,979 | 6.503958 |

静态排程包含算子所需 MEM/SR 搬运和依赖间隔，不等于 FU 纯运算活跃周期。
`invocation_cycles=2,624,395` 等于静态排程加页等待加重载，可与 layer1 同口径对比。

layer0 的权重页等待只有 6,794 周期（0.0136 ms），相对 layer1 的 3,063,956 周期
（6.128 ms）低三个数量级。可观察到的结构差异是：layer0 没有 Engram 的80 页
projection，`overlap_groups` 为0（layer1 为64），且首段投影之前没有 C2C 查表链。
但这只是现象级对照，具体是预取释放时机还是首次 consumer 同步造成的差别，
需要在 trace 层逐页核对，本轮不做结论。带宽、FU 延迟、队列和 iMEM 容量均未改动。

这是首次通过的 layer0 pre-MoE 整图，没有同范围的旧版完整数值基线。
layer0 与 layer1 的静态排程比约为 1:2.1（2,561,511 对 5,434,458），节点数比
390:918，差异主要来自 layer1 多出的 Engram 路径；两者不可直接当作同构层的缩放系数。

## 流水与 ICU 文件

- [实际 runtime pipeline](http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/results/deepseek_v41_flash_layer0_pre_moe_prefill/runtime.pipeline.csv&v=layer0_pre_moe_20261118)
- `runtime.pipeline.csv`：125,323,503字节，903,516条压缩事件，42种资源；含初始读入、计算、等待、重载和诊断回读。
- `pipeline_validation.json`：使用现有 viewer 流式解析器通过，`patterns=903516`、`resources=42`、`trace_end_exclusive=3251979`。
- `runtime_icu_programs/index.csv`：每个 ICU 的程序索引，232 个文件、182 个 active，含 pre-execution 和实际计算 iMEM 分段。
- `actual.runtime.ftlpu`：实际执行程序；`actual.pre_execution/`：运行前传输程序。
- ICU 导出统计：548,557 条 coarse instruction，32,732,993 次展开 FU issue，197,849 个 iMEM word；包含1,512 条 MEM_WRITE_SYNC、1,250 条普通 SYNC、252 条 LAUNCH_SYNC。
- 主要事件构成：`Paging.Activity` 331,182、`MXM.{E0,W0}.Load` 各 63,008、`MXM.{E0,W0}.Compute` 各 63,008、`MXM.{E0,W0}.Dequant` 各 61,824、`MEM.W.Read` 62,018、`MEM.E.Read` 60,514。

未做浏览器截图验收；未执行 MoE、layer1 之后的层或完整模型生成，也未验证续接 decode。
