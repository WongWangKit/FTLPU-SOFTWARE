# DeepSeek V4.1 layer1：host hash 与 C2C 查表

## 本轮范围

Batch 1、seq32、四路 hidden=5120。输入是官方 tokenizer 产生的 token IDs，
以及独立测试使用的合成 BF16 residual X `[32,4,5120]`。输出是 Engram 更新后的
四路 residual。设备计算复用已有 Wkv projection、gate、residual lowering。
本测试不覆盖 layer1 的 mHC/SWA/FFN，不代表完整层或完整模型部署。

用户确认的存储方案：静态 embedding 表在导入时将 E4M3FN＋每 32 个值的 E8M0
scale 离线解码到 BF16，采用一行低字节平面接一行高字节平面的普通 planar 格式。
运行时没有 host 反量化或 host payload gather。Wkv 继续保留官方 FP8 权重，
激活为 BF16，计算精度和验收阈值沿用计算段测试。

完整 BF16 表为 384,006,168×256×2 = 196,611,158,016 bytes。
当前 CModel fixture 只初始化本次访问的 504 行，保留完整表中的真实地址；
没有在本机分配整张表，也没有验证实际部署板卡/host 的完整内存容量。

## 分工和状态

1. 官方 tokenizer 的规范化映射、层级 primes/multipliers 作为静态模型元数据导入。
   压缩词表大小为 99,092，原 token 2 对应 compressed pad ID 2。
2. C++ `EngramHashState` 在 host 上计算 2/3/4-gram、每种 8 个 head 的整数 hash。
   状态只保存最近 3 个 compressed IDs 和当前位置；不同序列应使用不同状态对象。
   支持分块连续调用以及 DEAD token 阻断历史。host mask 测试不等于设备 gate 的
   token_mask 功能已接入，当前完整设备测试的所有 token 都有效。
3. C++ runtime 接收行索引和外存表描述，依据编译器 binding 生成传输地址。
   复用 binding packer 处理符号地址索引，不读取 embedding 值到 host 激活缓冲。
4. C2C DMA 从外存行地址读取数据；原有 MEM_WRITE_SYNC 使用地址步长直接写到
   MXM 激活布局。按 iMEM 容量分批执行入口程序，不交错执行不同 MEM ICU 指令。
5. LPU 执行原有 Engram 计算段。没有新增 CModel 模型运算，也没有扩展硬件能力。

这里的 `host_operations=0` 仅表示设备计算未使用 host 算子回退。
**hash 和地址生成明确属于 host 工作**，单独记录 `host_hash_us`、
`table_address_plan_us`，不能把这一方案称为纯 LPU Engram。

## 复现

在仓库根目录运行；构建命令需要 Visual Studio x64 开发环境。

```powershell
cmake --build build-ftlpu-vs2026-direct --config Release --target ftlpu_compile ftlpu_engram_hash compiled_stage_file_runner ftlpu_icu_program_export engram_hash_test model_session_row_table_test row_table_compiled_binding_test --parallel 3
$env:PYTHONPATH='compiler/tools;compiler/tests;tmp/official_dense_deps'
python compiler/tools/prepare_deepseek_v41_engram_lookup.py --reference-dir tmp/engram_host_lookup_reference --output-dir results/deepseek_v41_flash_layer1_engram_prefill/host_lookup
build-ftlpu-vs2026-direct/runtime/ftlpu_engram_hash.exe results/deepseek_v41_flash_layer1_engram_prefill/host_lookup/hash_config.txt results/deepseek_v41_flash_layer1_engram_prefill/host_lookup/token_ids.txt results/deepseek_v41_flash_layer1_engram_prefill/host_lookup/hash.actual.u64.bin
python compiler/tools/import_deepseek_v41_engram_rows.py --weights results/deepseek_v41_flash_layer1_engram_prefill/weights --lookup-dir results/deepseek_v41_flash_layer1_engram_prefill/host_lookup
python compiler/tools/prepare_deepseek_v41_engram_bf16_table.py --lookup-dir results/deepseek_v41_flash_layer1_engram_prefill/host_lookup
python compiler/tests/deepseek_v41_engram_test.py --weights results/deepseek_v41_flash_layer1_engram_prefill/weights --lookup-source results/deepseek_v41_flash_layer1_engram_prefill/host_lookup/lookup.expected.bf16.bin --table-manifest results/deepseek_v41_flash_layer1_engram_prefill/host_lookup/table_input.txt --projection-vector-overlap --build-dir build-ftlpu-vs2026-direct --target-config results/deepseek_v41_flash_layer1_engram_prefill/compute/target_config.json --output-dir results/deepseek_v41_flash_layer1_engram_prefill/host_lookup/compute
```

依赖 NumPy、SymPy、tokenizers；`tmp/official_dense_deps` 是本工作区已有的
tokenizers 依赖目录。也可使用已安装这些包的 Python 环境。导入器固定 checkpoint
revision `1bae0e1088993b9b82de08f59de5be5a34e42170`，保存源码、tokenizer 和表行哈希。

`lookup.expected.bf16.bin` 仅供编译输入描述和独立参考。编译器导出的
`input_sources` 将逻辑 lookup 参数关联到具体 binding，执行前该输入替换为
`@table:.../table_input.txt`；runner 不把 gathered reference 上传到设备。

## 验证和计时口径

- C++ hash 与独立参考：普通、带 mask 两组共 1,536 个索引逐项一致；分块结果一致。
- `engram_hash_test`：非法 ID、mask 长度、历史状态、行界限和地址溢出。
- `model_session_row_table_test`：64 次远距离、重复行查表，BF16 输出逐字节一致。
- `row_table_compiled_binding_test`：使用真实编译后的 binding 比较预先拼好输入与
  C2C 查表输入；两者输出都必须逐字节等于独立参考。该比较只度量入口。
- 完整计算：投影逐位一致，输出 relative L2 < 1%、cosine > 0.9999，gate max abs < 0.002。

实际流水为 `host_lookup/compute/runtime.pipeline.csv`，入口单列 `C2C.TableLookup`。
实际 ICU 文件在 `host_lookup/compute/runtime_icu_programs/`，含入口 DMA/RX/MEM_WRITE_SYNC。
host 毫秒数是测试机器墙钟时间；设备周期是 CModel 时间，二者不混写为统一硬件测量。
表行离线导入、下载与 CModel fixture 初始化不计入每次请求时延。

## 查表入口验证结果（2026-11-17）

同一份编译 binding、相同 BF16 数据、相同硬件配置下，独立运行两种入口，
设备回读均与参考逐字节一致。以下不包含后续 Wkv/gate/residual：

| 入口 | 设备周期 | 500 MHz 时间 | C2C 物理字节数 |
| --- | ---: | ---: | ---: |
| 预先拼好的连续输入 | 18,568 | 37.136 µs | 786,432 |
| 按外存表行地址查表 | 42,725 | 85.450 µs | 786,432 |

查表增加 24,157 周期（48.314 µs），没有增加传输字节数或 MEM→MEM 搬运。
物理字节数包含东西两侧投影输入副本。768 次逻辑行访问涉及 504 个唯一表行；
当前实现保留重复访问，没有做行缓存或去重广播。

Host 初始化 hash 状态并计算 32 个 token 共用 789.1 µs；这个计时包含静态
token map 的复制与校验，不等于纯 hash 内核时间。通用 binding 地址计划在本次
入口测试中生成用 92,022 µs；当前每次输入都会重新生成，尚未缓存符号地址映射。
这是明确的 host 性能瓶颈，
不能用 85.450 µs 的设备时间代表整个查表请求时延。两者为本机墙钟测量，
不是部署 CPU 的性能预测。

入口实测流水与 ICU 导出分别在
`host_lookup/ingress_compare/table/runtime.pipeline.csv` 和
`host_lookup/ingress_compare/table/runtime_icu_programs/index.csv`。
后者包含实际加载执行的入口程序：3,072 条 MEM_WRITE_SYNC、4 条 SYNC，
以及对应 DMA/RX 指令；完整 Engram 运行的结果单独记录在 compute 目录。

## 首次完整 Engram 验收结果（融合前，2026-11-17）

`host_lookup/compute/baseline_before_fusion/summary.json` 保存初版 `passed` 结果。
以下数据为融合前基线。真实 tokenizer/hash/表行经过
C2C 输入，接原有 projection/gate/residual 编译与 raw-macro 执行路径：

| 检查项 | 实测 | 固定验收要求 |
| --- | ---: | --- |
| Wkv projection | 逐位一致，relative L2 = 0 | 逐位一致 |
| 四路 residual 输出 relative L2 | 0.1198855% | < 1% |
| 四路 residual 输出 cosine | 0.9999992815 | > 0.9999 |
| gate 最大绝对误差 | 0.0008422732 | < 0.002 |

硬件配置为 500 MHz、51.2 GB/s DDR 峰值带宽、90% 调度效率，配置快照在
`host_lookup/compute/target_config.snapshot.json`。本次时延分项：

| 项目 | 周期 | 500 MHz 时间 |
| --- | ---: | ---: |
| 静态计算排程（含内部排程间隙） | 2,938,811 | 5.877622 ms |
| 执行期间额外权重等待 | 21,027 | 0.042054 ms |
| 初始输入/权重入口 | 228,921 | 0.457842 ms |
| 从初始入口到计算完成 | 3,188,759 | **6.377518 ms** |
| 诊断输出回读（单列） | 56,639 | 0.113278 ms |

其中表行入口为 42,783 周期（0.085566 ms），已包含在初始入口内，不能再次
相加。其与独立入口测试的少量周期差异来自运行上下文及 DDR 延迟随机状态，
独立入口比较才是同条件对照。80 个权重页共传输 157,286,400 bytes；完整运行
没有 host 计算算子回退，也没有输出归档复制。诊断回读包括 projection 和 gate
中间结果，不能等同于实际部署仅回传最终 residual 的输出开销。

完整运行中 host 地址计划实测 **130.421 ms**，高于独立入口测试的 92.022 ms；
二者都单独报告，不计入设备的 6.377518 ms。当前实现尚未缓存布局地址映射，
因此不能宣称端到端请求已达到约 6.4 ms。数值功能跑通后的主要 host 优化项是
把不随 token IDs 变化的 binding 地址模板预计算、复用，每次只更新 DDR 行地址。

实际 ICU 导出含 4,408 条 MEM_WRITE_SYNC、1,310 条 SYNC 和 320 条 launch sync；
`runtime_icu_programs/index.csv` 按每个物理 ICU 队列列出实际装载程序。
文件中的入口 load_id/pc 是对应加载段的局部指令位置，跨段绝对时间以
`runtime.pipeline.csv` 为准。

本结果只验收 layer1 Engram 子模块，且 residual 输入仍是合成 BF16 X。
不包含 mHC/SWA/FFN、实际前层输入、完整模型生成，也未验证完整 196.6 GB 表的
实际部署容量。完整计算测试所有 token 有效；带 mask 的 hash 检查已通过，但
设备 gate 的 token_mask 语义不在本轮范围内。

## Pass 融合与 MXM/VXM 重叠

融合在 C++ 逻辑 lowering 阶段表达为普通 `vector_alu` SSA 链，再由公共
VXM emitter 生成 ICU 指令，不经过 FU 指令反向压缩，也没有新增硬件能力。

- `K × weighted_X → sum_hidden`：乘积直接进入 FP32 累加器，取消整块乘积写回。
- `mean → epsilon → rsqrt`：形成一个归一化系数链。
- signed-sqrt：保留原有 FP32 运算顺序和缩放，仅按可用特殊 ALU 列分成较短的链。
  没有把独立 max/negate/reciprocal 的语义换成新硬件指令。
- `gate × V → +X`：复用公共 scale-add chain，乘积不落 MEM；仍是 FP32 乘后加，
  没有改成不同舍入语义的 FMA。最终只写 BF16 输出。
- 四路共享 V 的 materialized planar 输入只准备一次，各 stream 复用同一份。

重叠由 `ftlpu.projection_vector_overlap` 控制，测试命令显式加
`--projection-vector-overlap` 才启用。通用图规划器把只依赖 external input 的
纯逐元素计算提前到 FP8 投影期间执行。本例为四路 `q_weight × k_weight`，
不把依赖 K 的归约提前到 K 尚未产生的周期。

完整组在 liveness/内存规划之前形成，随后验证 MEM ICU 队列、SR、权重预取
slice 和实际准备搬运的资源；无法证明独立就回退串行。FP8 页尾 iMEM drain
移到整个并行组结束后，不能在 MXM 尚未完成时重载指令。

相同输入与硬件配置下的静态图检查；后两行使用同一版编译器，仅切换重叠开关：

| 配置 | 图节点 | 最后一条图节点 nominal_end |
| --- | ---: | ---: |
| 优化前 | 232 | 2,938,684 |
| 融合＋V 复用，重叠关闭 | 153 | 2,788,131 |
| 融合＋V 复用，重叠开启 | 153 | 2,780,039 |

最后一页投影区间为 `[2467986,2498766)`，四路系数计算区间从 2,467,986 到
2,488,651，排程区间跨度为 20,665 周期。计入准备和分配变化后，重叠开关的净排程
收益为 **8,092 周期**，不能把被覆盖区间全部当成总时延收益。表内 nominal_end
是编译期图边界，完整 runtime 时延需另看实测汇总。

独立回归 `compiler/tests/engram_projection_overlap_test.py` 同时运行开/关两种
模式，三个输出逐字节一致；invocation 从 5,026 降至 4,880 周期。真实尺寸
门控隔离测试为 126,645 周期，输出和 gate 均与优化前完整测试回读逐字节一致。

尚未融合的部分包括 `q_weight×k_weight` 与后续 `×X`；K 的布局整理仍保留，
K 相关归约也没有与前面的投影页并行。这里不宣称所有 MEM 搬运或排程空隙已消除。

独立 A/B 回归和完整结果审计的复现命令：

```powershell
$env:PYTHONPATH='compiler/tools;compiler/tests'
python compiler/tests/engram_projection_overlap_test.py --build-dir build-ftlpu-vs2026-direct --target-config results/deepseek_v41_flash_layer1_engram_prefill/compute/target_config.json --output-dir results/deepseek_v41_flash_layer1_engram_prefill/gate_overlap_smoke
python tools/audit_engram_fusion.py --result-dir results/deepseek_v41_flash_layer1_engram_prefill/host_lookup/compute
```

审计读取实际 runtime CSV，统计 MXM Compute 与 VXM 算术活动同时发生的周期，
不把 bypass 算成算术重叠。`baseline_before_fusion` 保存本轮优化前的实测输出、
summary、配置与流水；审计要求三个输出文件逐字节相同，并生成
`fusion_comparison.json`。Python 在此只分析测试记录，不参与设备 lowering。

## 融合后的完整实测（2026-11-17）

本节为上一版独立系数重叠的历史结果，现已归档到
`host_lookup/compute/baseline_independent_overlap`；主目录已更新为下节的页间流水。

完整 `host_lookup/compute/summary.json` 与 `fusion_comparison.json` 均为 `passed`。
本次仍为 seq32、四路 5120 维 residual 的 Engram 子模块；真实表行与 FP8 Wkv、
BF16 激活、FP32 中间计算和原数值阈值均保持不变。三个回读文件（最终 residual、
gate、projection）与融合前逐字节一致：projection relative L2 = 0，最终输出
relative L2 = 0.1198855%、cosine = 0.9999992815，gate max abs = 0.0008422732。

相同输入与硬件配置，实际 raw-macro 运行结果如下。融合前后使用各自对应的编译器
产物；另有上文同版编译器的重叠开关静态对照与小规模运行 A/B。

| 项目 | 融合前 | 融合后 |
| --- | ---: | ---: |
| 静态排程执行周期（含内部间隙） | 2,938,811 | 2,780,166 |
| 执行期间额外权重等待 | 21,027 | 21,027 |
| 初始输入/权重入口 | 228,921 | 228,921 |
| 初始入口至计算完成 | 3,188,759 | **3,030,114** |
| 上项按 500 MHz 换算 | 6.377518 ms | **6.060228 ms** |
| 诊断回读 | 56,639 | 79,876 |
| 含诊断回读总时间 | 6.490796 ms | 6.219980 ms |
| 实际 ICU 指令总数（含多次装载） | 498,034 | 491,294 |
| iMEM words 总数（非单队列峰值） | 215,071 | 212,156 |
| 展开 FU issue 总数 | 37,285,016 | 36,389,956 |
| MXM/VXM 同时算术活动周期 | 0 | **20,439** |

初始入口至计算完成减少 **158,645 周期（0.317290 ms，4.9751%）**。
没有减少权重传输量：仍为 80 页、157,286,400 bytes；没有 host 算子回退。
诊断回读增长需单列，不能将计算完成的收益直接套用到带全部诊断输出的测试总时间。
Host 地址计划本次墙钟为 86.806 ms；本轮未优化该代码，其与基线 130.421 ms 的
差异不能算作设备融合的性能收益，也不能把设备 6.060228 ms 宣称为 host-inclusive
端到端请求时间。

运行时同时算术活动位于 `[2717976,2738577)` 内，共 20,439 个周期；这里统计
至少一个 MXM Compute 和至少一个非 bypass VXM 算术操作同时活跃的周期并集，
不是所有单元满载率。四路系数计算覆盖在最后一页投影内，同一 ICU 队列仍顺序
执行各条 ICU 指令，没有依靠多 context 交错。

- [历史 runtime 流水图](http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/results/deepseek_v41_flash_layer1_engram_prefill/host_lookup/compute/baseline_independent_overlap/runtime.pipeline.csv&v=engram_fused_20261117)
- [历史 MXM/VXM 重叠区间](http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/results/deepseek_v41_flash_layer1_engram_prefill/host_lookup/compute/baseline_independent_overlap/runtime.pipeline.csv&v=engram_fused_20261117&start=2717800&end=2738800)
- 实际装载执行的 ICU：`host_lookup/compute/runtime_icu_programs/index.csv`，232 个队列文件，148 个有活动。
- 完整数字及配置哈希：`host_lookup/compute/fusion_comparison.json`。

## 投影页到门控统计的流水（2026-11-17）

新增 `--projection-consumer-overlap`，同时启用 C++ 的
`ftlpu.projection_page_statistics` 和 `ftlpu.projection_consumer_overlap`。
此前的开关只重叠独立系数计算；新开关重叠有真实生产者依赖的 K 页统计：

```text
MXM:  projection page 0 | projection page 1 | projection page 2 | ...
SXM/VXM:               | K page 0 prep/stat | K page 1 prep/stat | ...
```

每页统计 `sum(X²)`、`sum(K²)`、`sum(X × q_weight × k_weight × K)`。
三项先保存 FP32 页内部分和，随后按 head 汇总，继续原来的 inverse-RMS、
signed-sqrt、sigmoid 和 `X + gate × V`。本轮没有更改存储或计算精度；与旧版
完整 hidden 归约相比，FP32 加法的结合顺序发生变化，不能据此要求与旧版逐字节
相同。仍使用原数值阈值，并要求分页统计的串行/重叠两版三个输出逐字节一致。

调度和资源约束：

- 先按投影原生页边界建立统计域，再做图重排、liveness、布局和 ICU 发射；
  不从 FU 指令反向切分或压缩。只在前一页已经完成后启动其统计。
- seq32、Wkv `[25600,6144]` 仍为 80 页，其中 64 页产生 K、16 页产生 V；
  64 组 K 页统计分别放到下一投影页期间。
- 投影输入在整个 family 保持常驻，每次复用前检查期间是否有写入覆盖，
  并避开权重分页和并行消费者队列。
- 投影激活使用 forward SR20/21，结果使用 reverse SR10/11（packed 42/43），
  权重使用 SR31；通用被动搬运根据并行投影占用选择其他 SR。
- 页统计临时存储避开权重分页 slice 的两个 bank。实际发射的准备搬运也检查
  MEM ICU 队列和 SR 冲突，不能只检查算子本体；证明失败则回退串行。
- 页末 iMEM drain 放到整个并行组完成后；同一 ICU 队列仍顺序执行指令。
- K 原生投影布局到 token-lane 归约布局仍需要一次 wide SXM 转置；每页只
  准备一次并供 K² 与点积共同读取。本轮没有宣称消除了该必要转置。

独立真实依赖测试 `compiler/tests/engram_page_pipeline_test.py`：T=32、D=128、
投影 K=1024、官方格式 FP8 权重、BF16 激活，强制 10 个投影页、8 组统计。
三种模式均通过 raw-macro 执行和原数值门限，分页串行/重叠输出逐字节一致。

| 小规模回归 | 旧整块统计 | 分页统计串行 | 分页统计重叠 |
| --- | ---: | ---: | ---: |
| invocation 周期 | 25,755 | 29,093 | 20,400 |
| 初始入口到计算完成 | 34,448 | 38,340 | 29,647 |
| MXM 与 VXM 归约同时活跃周期 | 0 | 0 | 1,016 |

分页本身有额外的小域开销；应以完整执行时间选择策略。上表不是仅扣除可见空泡
得到的估计，而是三个模式各自的实际 runtime CSV。

复现命令（Python 仅生成逻辑输入、权重、参考与验收）：

```powershell
$env:PYTHONPATH='compiler/tools;compiler/tests'
python compiler/tests/engram_page_pipeline_test.py --build-dir build-ftlpu-vs2026-direct --target-config results/deepseek_v41_flash_layer1_engram_prefill/compute/target_config.json --output-dir results/deepseek_v41_flash_layer1_engram_prefill/page_pipeline_smoke
python compiler/tests/deepseek_v41_engram_test.py --weights results/deepseek_v41_flash_layer1_engram_prefill/weights --lookup-source results/deepseek_v41_flash_layer1_engram_prefill/host_lookup/lookup.expected.bf16.bin --table-manifest results/deepseek_v41_flash_layer1_engram_prefill/host_lookup/table_input.txt --projection-consumer-overlap --build-dir build-ftlpu-vs2026-direct --target-config results/deepseek_v41_flash_layer1_engram_prefill/compute/target_config.json --output-dir results/deepseek_v41_flash_layer1_engram_prefill/host_lookup/compute
python tools/audit_engram_page_pipeline.py --result-dir results/deepseek_v41_flash_layer1_engram_prefill/host_lookup/compute
```

上一版独立系数重叠的实测保存在 `host_lookup/compute/baseline_independent_overlap`；
`serialized_page_statistics` 仅作为同版编译器、真实尺寸的关闭重叠静态对照，
不能当作已执行结果。完整实测验收以主目录 `summary.json` 和
`page_pipeline_comparison.json` 的 `passed` 状态为准。

### 页间流水完整验收结果

真实权重 seq32 raw-macro 运行、结果审计和 Pipeline Viewer CSV worker 检查均为
`passed`。本次 projection、gate、最终 residual 三个输出与归档上一版逐字节一致；
虽然 FP32 归约顺序有变化，本组数据的可观察输出未变化。Projection 与参考完全
一致；最终输出 relative L2 为 **0.1198855%**、cosine **0.9999992815**；
gate max abs 为 **0.0008422732**，没有放宽原阈值。

| 同配置真实运行指标 | 上一版独立系数重叠 | 页间生产/消费流水 |
| --- | ---: | ---: |
| 静态执行周期（含内部间隙） | 2,780,166 | 2,564,658 |
| 执行中额外权重等待 | 21,027 | 8,730 |
| 初始输入/权重入口 | 228,921 | 240,709 |
| 初始入口到计算完成 | 3,030,114 | **2,814,097** |
| 上项按 500 MHz 换算 | 6.060228 ms | **5.628194 ms** |
| 诊断回读（包含中间结果） | 79,876 | 102,242 |
| 含诊断回读总时间 | 6.219980 ms | **5.832678 ms** |
| 实际 ICU 指令总数 | 491,294 | 512,654 |
| iMEM words 总数（非峰值） | 212,156 | 226,949 |
| 展开 FU issue 总数 | 36,389,956 | 36,555,916 |
| MXM/VXM 同时算术活动周期 | 20,439 | 102,400 |
| MXM 与 VXM 页内归约同时活动周期 | 0 | **61,248** |

含入口和外存等待的设备计算时延减少 **216,017 周期（0.432034 ms，7.1290%）**。
权重传输仍为 80 页、157,286,400 bytes，execution epochs 仍为 81，host 算子回退为 0。
初始入口和诊断回读略增，ICU 数量也增加；本方案以完整执行时间改善作为收益，
不宣称指令数或全部搬运量都下降。FP32 页部分和引入最后的合并加法，VXM 算术
活动并集由 122,920 增至 123,100 周期；额外工作没有被隐藏在统计口径之外。

64 个完整页统计域都落在下一页投影的静态区间内。实际运行中页内归约的
61,248 个活动周期全部与 MXM Compute 重叠；实际算术重叠并集为 102,400 周期，
覆盖 `[295783,2249695)` 内多个页区间，不能把该外包区间的所有周期算成重叠。
输入常驻复用记录为 79 页，输出归档复制为 0，必要的每页 K 布局转置仍保留。

真实尺寸同版编译器的静态对照：分页串行末周期 2,851,819，页间流水末周期
2,564,531，净减少 287,288；这项只编译，实际开关 A/B 已由小规模回归覆盖。
Host 表地址计划本次墙钟为 **193.809 ms**，单列且未优化，不纳入设备 5.628194 ms，
也不将它相对上一轮的波动归因于设备流水优化。

- [当前完整 runtime 流水图](http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/results/deepseek_v41_flash_layer1_engram_prefill/host_lookup/compute/runtime.pipeline.csv&v=engram_page_pipeline_20261117)
- [放大第一组投影页/统计流水](http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/results/deepseek_v41_flash_layer1_engram_prefill/host_lookup/compute/runtime.pipeline.csv&v=engram_page_pipeline_20261117&start=292500&end=324500)
- 实际执行的 ICU：`host_lookup/compute/runtime_icu_programs/index.csv`。
- 验收和逐项比较：`summary.json`、`page_pipeline_comparison.json`、`pipeline_parser_validation.json`。

本结果仍仅覆盖 layer1 Engram 子模块，使用真实 FP8 权重、真实查表行和合成 BF16
residual X，不代表 mHC、SWA、FFN 或完整模型部署完成。
