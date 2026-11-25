# Layer1 到 MoE 前：独立 prefill 验收

状态：2026-11-18 完整 raw-macro 执行与数值验收通过，`summary.json` 为 `passed`。
另用 `--reuse-program --verify-only` 复核输出、输入指纹及投影 bit pattern，未重跑仿真。

范围为 DeepSeek-V4.1-Flash-1017 固定 revision 的 layer1，batch1、seq32、起始位置0。
layer1 的 compress ratio 为0，复用 SWA；Engram 层号包含1。
用户确认入口采用非对称合成 BF16 X `[32,4,5120]`，以及非 one-hot BF16
incoming pre mix `[32,4]`。该 mix 在实际模型中来自 layer0 FFN，不能用本层
attention 生成的 pre 替代，也不能沿用模型初始层的 one-hot。

逻辑顺序：

1. 既有 host hash/地址 fixture、C2C BF16 embedding 查表、Engram Wkv、gate、residual。
2. 从 Engram 更新后的 X 计算 attention mHC mixes；用 incoming pre 折叠四路。
3. attention RMSNorm、Q_A/KV、各自 RMSNorm、Q_B、部分 RoPE。
4. 带 sink 的 causal SWA、逆 RoPE、分组 O_A、O_B。
5. attention mHC post，得到新的四路 residual。
6. 从该 residual 计算 FFN mHC mixes；使用 attention 生成的 attn_pre 折叠四路。
7. FFN RMSNorm，输出 MoE 输入 `[32,5120]`。

不执行 MoE 路由、专家或 MoE 后的 mHC post。不宣称完整 layer1 或完整模型。
保留 MoE 前 residual、FFN post/comb、传给后续层的 FFN pre，以及 BF16 KV
`[32,512]`，位置为32；这次不执行后续 decode。Engram 表仍采用先前确认的离线
BF16 表，fixture 只初始化实际读取行，不代表部署完整196.6GB表已验收。

精度沿用已确认策略：BF16 激活；官方 FP8 投影权重与块 scale 在 MXM 入口
反量化为 BF16，FP32 累加；mHC 参数离线 BF16 RNE，FP32 内部计算，mix 边界 BF16；
Engram gate/intermediate FP32。原有特殊 ALU 精度不变。
端到端及所导出局部输出要求 relative L2 <1%、cosine >0.9999；Engram gate
max abs <0.002。失败时修实现或报告误差，不自动放宽阈值。

Python 只负责导入、逻辑图和独立参考，C++ 编译器负责布局、分页、融合、排程，
CModel 使用真实 raw-macro 执行。整个图不经 host 中转中间算子输出。

固定目录：`results/deepseek_v41_flash_layer1_pre_moe_prefill`。

编译结构：918 个节点，Engram 64 组 projection/vector 页间重叠，
无激活 FP8 QDQ、无 native projection 输出归档复制。六类投影均使用共用 MXM lowering。
静态排程为 5,434,459 个周期（末周期编号 5,434,458），不是包含外存等待的运行时延。
整图超过单次 iMEM 容量时，使用编译器声明的安全 drain 分段重载。
页统计内部的转置 drain 延至并行投影组结束；不在仍有 ICU 指令执行时重载。
小尺寸 legacy/serialized/overlap 三路径回归通过，serialized 与 overlap 输出逐字节一致。
完整测试使用本目录 `toolchain/` 中冻结的三个可执行文件与 `target_config.json`，
哈希记录在 `compile_manifest.json`。配置为 500 MHz、51.2 GB/s。

```powershell
$env:PYTHONPATH='compiler/tools;compiler/tests'
python compiler/tools/import_deepseek_v41_pre_moe.py --layer 1 --cached-index tmp/deepseek41_official_index.json --output results/deepseek_v41_flash_layer1_pre_moe_prefill/weights
python compiler/tests/deepseek_v41_pre_moe_test.py --build-dir results/deepseek_v41_flash_layer1_pre_moe_prefill/toolchain --target-config results/deepseek_v41_flash_layer1_pre_moe_prefill/target_config.json --weights results/deepseek_v41_flash_layer1_pre_moe_prefill/weights --engram-weights results/deepseek_v41_flash_layer1_engram_prefill/weights --lookup-dir results/deepseek_v41_flash_layer1_engram_prefill/host_lookup --model-config tmp/deepseek_v41_assessment_20261104/config.json --output-dir results/deepseek_v41_flash_layer1_pre_moe_prefill
```

可先加 `--prepare-only` 检查编译，再用相同参数加 `--reuse-program` 执行。
输出为实际 `runtime.pipeline.csv`、`runtime_icu_programs/index.csv`，以及数值/
计算周期/初始入口/外存等待/诊断回读的 `summary.json`。

## 验收结果

21 个输出全部通过 relative L2 <1%、cosine >0.9999 的原定要求；
Engram gate 最大绝对误差为 0.000508785，低于 0.002。
与设备实际输入对应的 Engram Wkv、Q_A、KV、Q_B、分组 O_A、O_B
投影结果逐位一致；attention mHC post 的局部输出也数值完全一致。
以下端到端指标包含上游误差传播，参考为本次约定的 BF16 部署精度。

| 输出 | 相对 L2 | Cosine |
|---|---:|---:|
| MoE 输入 `[32,5120]` | 0.362361% | 0.999993435 |
| attention 四路 residual `[32,4,5120]` | 0.284461% | 0.999996005 |
| KV state `[32,512]` | 0.255930% | 0.999996729 |
| FFN pre `[32,4]` | 0.233238% | 0.999997449 |
| FFN post `[32,4]` | 0.122815% | 0.999999246 |
| FFN comb `[32,4,4]` | 0.139045% | 0.999999083 |

所有输出中相对 L2 最大的是 O_A：0.515062%，仍在阈值内；其局部投影结果逐位一致。
执行使用 144 个 epoch、143 个动态权重页，共 283,901,952 字节。
通过真实 C2C 查表读取 768 行，传输 786,432 字节；host 模型算子数为0。
`table_fixture_manifest.json` 固定 hash IDs、行地址及实际 BF16 表行的文件指纹。

## 设备时延与剩余开销

500 MHz / 51.2 GB/s，以下取自本次真实执行：

| 项目 | 周期 | 毫秒 |
|---|---:|---:|
| 初始输入、常驻数据和程序准备 | 409,296 | 0.818592 |
| 静态计算排程及末尾 drain | 5,434,586 | 10.869172 |
| 运行时权重页等待 | 3,063,956 | 6.127912 |
| 7 次 iMEM 重载 | 162,834 | 0.325668 |
| 冷启动至计算完成（以上合计） | **9,070,672** | **18.141344** |
| 21 个输出的诊断回读，另计 | 745,201 | 1.490402 |
| 包含诊断回读的 trace 总长 | 9,815,873 | 19.631746 |

静态排程包含算子所需 MEM/SR 搬运和依赖间隔，不等于 FU 纯运算活跃周期。
表地址规划另记录 host 软件墙钟 72.863 ms，未计入上述设备周期；该测量也不包括
此前生成的 host hash fixture、编译和独立参考计算，不能把18.141344 ms当作完整模型 TTFT。
当前权重等待仍有6.127912 ms，不能宣称外存已完全隐藏；后续应沿 trace 检查预取释放和
首次 consumer 同步的衔接。本轮未改变带宽、FU 延迟、队列或 iMEM 容量。

这是首次通过的 layer1 pre-MoE 整图，没有同范围的旧版完整数值基线。
修复 drain 后的小尺寸 Engram 回归覆盖 legacy/serialized/overlap，串行与重叠输出逐字节一致；
同配置冷启动设备周期分别为34,448 / 38,340 / 29,647，仅用于该回归的比较，
不与本次大尺寸完整链路直接比较。

## 流水与 ICU 文件

- [实际 runtime pipeline](http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/results/deepseek_v41_flash_layer1_pre_moe_prefill/runtime.pipeline.csv&v=layer1_pre_moe_20261118)
- `runtime.pipeline.csv`：239,030,068字节，1,719,125条压缩事件，43种资源；含初始读入、计算、等待、重载和诊断回读。
- `runtime_icu_programs/index.csv`：每个 ICU 的程序索引，含 pre-execution 和实际计算 iMEM 分段。
- `actual.runtime.ftlpu`：实际执行程序；`actual.pre_execution/`：运行前传输程序。
- ICU 导出统计：1,066,225 条记录，70,289,193 次展开 FU issue；包含6,624条 MEM_WRITE_SYNC 和2,914条普通 SYNC。
- `pipeline_validation.json`：使用现有 viewer 流式解析器通过；viewer 和 CSV 的 HTTP HEAD 均返回200。

未做浏览器截图验收；未执行 MoE、后续层或完整模型生成，也未验证续接 decode。

## 2026-11-24 · Engram 设备寻址入口

本次单独验证 layer1 编译产物的输入 binding 2。一个请求含 32 个 token、
768 个行号，每行 256 个 BF16，输出为普通 planar BF16 输入矩阵 `[32,6144]`。
host 负责 token hash 并提供 3 KiB 的小端 uint32 行号。C2C DMA 从 DDR 读取行号，
检查表界限，按 `table_base + (row_id << 9) + plane_offset` 读取表行。
两个半球通过已有 RX、SR 和 MEM_WRITE_SYNC 写入编译器选定的位置。
行号 DDR 常驻后开始入口计时，测试夹具初始化、host hash 及诊断回读单列在该口径之外。

同一次构建中，host 绝对寻址和设备间接寻址分别用了 42,725 和 77,108 个入口周期。
地址规划的单次 host 墙钟分别为 176.051 ms 和 0.422 ms。
两个模式的 393,216 字节均与参考逐字节相同。把行号顺序反转后输出也通过，
两段 pre-execution ICU 程序的 SHA-256 各自保持一致。当前每个半球、每个字节平面
各取一次索引，3,072 次 32 字节索引读已计入设备周期。此处测量范围止于查表入口。

在仓库根目录、已构建编译器和 runtime 的环境中复现本次测试：

```powershell
$layer = 'results/deepseek_v41_flash_layer1_pre_moe_prefill'
$case = "$layer/indexed_ingress"
$lookup = 'results/deepseek_v41_flash_layer1_engram_prefill/host_lookup'
New-Item -ItemType Directory -Force $case | Out-Null
& build-ftlpu-vs2026-direct/compiler/ftlpu-compile.exe --input "$layer/kernel.mlir" --input-stage kernel --target-config "$layer/target_config.json" --icu-compression raw-macro --mxm-execution ws --output "$case/program.ftlpu"
python compiler/tests/deepseek_v41_indexed_ingress_test.py --build-dir tmp/build-engram-index --program "$case/program.ftlpu" --lookup-dir $lookup --output-dir $case
```

`--build-dir` 可指定任何按 LPU32 配置构建了 `row_table_compiled_binding_test` 和
`ftlpu_icu_program_export` 的目录。结果目录下的 `summary.json` 记录 program 指纹和
各组测量，`indexed/table/runtime.pipeline.csv` 和 `indexed/table/runtime_icu_programs/`
包含实际流水和入口 ICU 程序。
