# 模型适配验收矩阵

看板默认展示 Qwen4-35B-A3B、DeepSeek V4.1 Flash 和 MiniMax H3。Qwen2.5、Qwen3.5 和旧版覆盖表仅保留在源档案。旧 R01–R04 可按 ID 单独回归，不计入当前范围。

| 模型 | 场景 | LPU32 | LPU-MAX | 首要风险 |
|---|---:|---:|---:|---|
| Qwen4 | 19 | 19 | 19 | 四路残差、GDN 状态、PLE 和超预算 QSA |
| DS | 30 | 30 | 30 | 全局 KV 复用、Engram、滑窗、专家与真实层间交接 |
| H3 | 12 | 不适用 | 12 | 模态边界、连续去噪、音视频编解码与同步 |

矩阵按同一场景比较两个配置。分母包括待接入项，不包含其他专项档案。点击单元格可查验收要求、负责人、硬件指纹、最近运行和本机流水。硬件不适用时不记失败。独立硬件测试、预检、历史通过和当前版本通过分别统计。归档时保留本机原始 CSV 与 ICU，Git 只共享小型文本。计算资源验收须记录含外存与净窗口的分母、MXM、VXM、有效 MAC 和末次回读。

## 检查与执行

当前两个配置都使用 FIFO 转置。回归入口核对目标 JSON 与实际运行时，MEM 记录仅供历史对照。FP32 基本运算必须保留次正规数，TopK 临界测试使用最小正次正规数作为分数差。新旧 CModel 和 RTL 分别验证，保留各自版本和结果。

在 SOFTWARE 根目录执行。以下使用本机已配置的构建目录。新机器可从同版本的 LPU32 配置单独生成 FIFO 目标，保留原硬件文件。将生成文件的绝对路径传给 CMake 的 `FTLPU_HARDWARE_CONFIG` 并重新构建工具和运行时。MAX 文件路径由对应构建的 CMakeCache 指定。

```powershell
python -B -c "import json,pathlib as p; d=json.loads(p.Path('../FTLPU-CMODEL/config/ftlpu-lpu32.json').read_bytes()); d.setdefault('sxm',{})['transpose_architecture']='fifo'; f=p.Path('out/model-regression/r0102-fifo-build/ftlpu-lpu32-fifo.json'); f.parent.mkdir(parents=True,exist_ok=True); f.open('x', encoding='utf8').write(json.dumps(d,indent=2,ensure_ascii=False))"
```

已有配置时直接运行下列命令。

```powershell
python -B tools/model_status/status.py validate
python -B tools/model_status/regression.py check --profile LPU32 --build-dir build-ftlpu-r0102-fifo-1215
python -B tools/model_status/regression.py check --profile LPU-MAX --build-dir build-max
python -B tools/model_status/status.py build
```

每次检查一个构建。未指定 profile 时读取目标 JSON 的拓扑。尚缺入口或材料时 check 返回 1，仍可生成离线看板。运行按 case 显式选择可减少耗时。每次创建独立的 out/model-regression 目录，生成快照时不下载权重。完整模型运行前需固定权重版本、精度、输入、状态、数值阈值和性能基线。

```powershell
python -B tools/model_status/regression.py run --profile LPU32 --build-dir build-ftlpu-r0102-fifo-1215 --case Q4-QK-32 --case DS-QK-32
python -B tools/model_status/regression.py run --profile LPU-MAX --build-dir build-max --case Q4-QK-MAX --case DS-QK-MAX --case H3-JOINT-QK-MAX
python -B tools/model_status/status.py build
```

QK 单算子使用合成 BF16 输入、FP32 输出，从 PyTorch 模块经公共导入、编译和 ModelSession 执行，将实际结果与独立的精确整数点积逐字节比较。按目标、工具、输入及运行产物摘要校验，并检查零主机算子、实际流水与 ICU 指令。性能由输入载入、设备调用、最终回读边界及拓扑自动计算。Qwen4 和 DS 采用 513 个候选，分别使用 4 和 32 个查询向量。H3 使用 S8 单头。仅覆盖缩放前点积，不能推断已完成打分聚合、Top512、稀疏 KV 或联合注意力。

### 短回归边界

公共静态算子测试通过 tools/run_fx_device.py 调用 export_model，使用 materialize_inputs=True 按绑定顺序落盘。执行器加载程序和绑定，调用 ModelSession 并导出实际 ICU。请为每次运行选择新的空路径。QK、小型 HC 投影和单头 QK 共享此实现。真实权重投影仍须另外准备经过校验的分片或合法上游 QKV。

下列命令测试 LPU32 上给定 Q、K、V、衰减、更新门和非零初态的两头递推。S32 与 S1 均以 BF16 输出、FP32 状态验收。第二次调用读入上次设备状态文件。该测试不含投影、卷积或卷积状态，不计入 Qwen4 完整 GDN 通过数。

    python -B compiler/tests/fx_gated_delta_rule_test.py --build <LPU32构建目录> --target <FIFO目标JSON> --out tmp/recurrence-smoke

构建目录与目标文件应替换为本机配对的配置。上述命令和五个 QK 用例依赖可用的 PyTorch 环境。只接受精确匹配的静态递推图，改变循环内舍入或状态类型必须重新验证。

### 保留的专项入口

DS 的 R05 与 DS-P-L0-MAX 验证 Prefill 到 MoE 输入。R06 复用 L14 的逻辑参考输入，只允许转置架构区别于旧夹具，实际编译与执行显式传入 FIFO 目标并单独保存结果。对应 MAX 用例需独立夹具。R07 仍需 H3 完整 DiT 块执行入口。其余已有专项脚本或历史结果若没有统一证据检查器，仍标待接入。硬件 L0 和公共算子 L1 使用同一命令加 `--case L0 --case L1`，按配置独立显示。修改公共 lowering 后两配置都要复测。

## 验收顺序

- P0 优先核对核心算子、状态、路由及层内衔接。Qwen4 以层 0–3 为混合周期，past2052 加一个 token 强制超过 512 组的选择预算。分别核验完整组与末尾不足四个 token 的处理。DS 分别验证产生、复用与重新选择 KV 的层。H3 用 S319、320、321 检查分块边界。
- P1 侧重连续生成、变批重排、长序列和端到端。P2 覆盖图文和视频输入。每项以矩阵中记录的输入形状和验收合同为界，未覆盖的长度和模态不计通过。若容量不足，记录拒绝阶段、所需容量和真实限制。
- L2 子图须核验局部输出与持久状态。L3 完整层须含专家或 FFN 和残差。L4 需真实权重和最终输出。不可用宿主机重算缺失算子或把分段时间相加充当连续性能。只要源码工作区未固定，成功执行归入历史供复核。

## 如何扩展

在 model_status/test_plan.json 的 matrix 中每个场景只定义一次形状、精度和验收要求。keys 映射的每个用例独立持有负责人、进度和证据。新增场景用 status.py new 建立对应 JSON，随后登记计划。不要将另一配置的历史数值复制到新行。准备好脚本后在 regression.py 显式接入受信任入口和结果核验逻辑。验证程序检查模型、层级、硬件组合与引用，命令行拒绝跨配置运行。

Qwen4 规格依据[官方模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)和[官方配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)。DS 和 H3 延续本仓库的代表层记录与[分段验证说明](../../compiler/tests/minimax_h3_segmented.md)。

## 性能复核

运行成功后，在本机根据实际硬件描述、输入/权重、输出就绪日志和逻辑张量形状整理一个 JSON。缺依据时保留“未评估”。

| 字段 | 内容 |
|---|---|
| mxm_per_side、vxm_slots、mac_per_mxm_cycle | 每侧 MXM 数、整机 VXM 槽数、单 MXM 每拍峰值 MAC |
| ready_exclusive、readback_cycles | 最后一个输出就绪的绝对周期右边界、之后的诊断回读拍数 |
| logical_macs | 逻辑矩阵乘的 MAC 总数，排除填充和重复计算 |
| inputs_sha256 | 按固定顺序对输入、权重及初始持久状态清单取 SHA-256，64 位小写十六进制 |
| source | 边界、设备参数、输入清单和逻辑算量的来源，供复核 |

```powershell
python -B tools/model_status/regression.py measure <运行ID> R05 <元数据.json> --baseline <基线运行ID>
python -B tools/model_status/status.py build
```

把尖括号替换为实际值。首次建立基线省略 `--baseline` 和其参数。每次运行的性能文件只生成一次。工具核对实际 CSV 指纹，按首个输入至输出就绪统计含外存窗口，取设备调用区间并集扣除纯外存页等待作为净窗口。与计算重叠的等待、片上操作和排程空泡保留。VXM 排除旁路。多段只用对齐后的时间轴。单元数、边界、算量与输入清单由复核人确认，不可根据旧利用率反推。比较要求同用例、测试计划、目标、输入、逻辑工作量和单元数。性能记录包含两种分母与 MXM、VXM、有效 MAC 占用率，没有性能阈值时只记录变化。

## 本机分项复核

看板可以附带读取 `out/model-regression/local_checks.json`。本机复核和统一回归各自判定。单个算子通过仅表示该分项有数值证据。即使多个算子分别通过，也不能合并成整层通过。删除本机记录或更换测试计划后再构建，看板不再加载这批数据。

文件包含 `schema=1`、批次名 `label`、当前计划文件的 SHA-256 `plan_hash` 和数组 `checks`。每条记录以验收项 `id` 和 `profile` 定位，包含 `name`、`scope`、`state`、`config`、`reason`、`command` 和 `detail`。状态可用 `ok`、`error`、`pending` 或 `deferred`。实测记录提供 `evidence` 和其 SHA-256 `sha256`。通过记录还需提供实际运行的 `trace` CSV 和 `icu` 索引。路径均为仓库相对路径，限于本地 results 或 out/model-regression 目录。证据变更或通过项缺流水、ICU 时降为待复核。筛选“本机有通过记录”可查看实测边界，不能用于发布验收。

### DS 原生 VXM 子项

以下示例使用与硬件配置匹配的本机 Release 构建，需已生成 mHC 权重目录。输出目录按批次隔离。对 mHC 应分别执行 pre 和 post，检查四路残差折叠与展开。独立 TopK 使用合成 FP32 分数，校验可见范围、严格胜者和索引，不含分数生成、KV 访问或注意力。

```powershell
$build = 'build-ftlpu-r0102-fifo-1215'
$target = 'out/model-regression/r0102-fifo-build/ftlpu-lpu32-fifo.json'
foreach ($stage in 'pre','post') {
    python -B compiler/tests/deepseek_v41_mhc_test.py --build-dir $build --target-config $target --weights results/deepseek_v41_flash_layer0_mhc/weights --stage $stage --tokens 32 --hidden 5120 --resident-vxm --output-dir "results/ds-native/mhc-$stage"
}
python -B compiler/tests/deepseek_v41_indexer_test.py --build-dir $build --target-config $target --resident-vxm --stage topk --tokens 4 --candidates 513 --topk 512 --position 1025 --output-dir results/ds-native/topk-s4
```

临界并列测试使用 32 个查询、位置 1023、513 选 512，分别追加 `--topk-cutoff-ties` 和 `--topk-normal-ties`，使用不同输出目录。两项均须检查严格胜者与索引顺序，前者强制验证 FP32 次正规数。

### DS mHC 入口的自动选路回归

使用原有 FIFO 构建与对应的目标配置。入口测试使用 LPU32，先用同一份权重跑小形状，再验证完整隐藏维。以下示例依赖第 20 层的本地权重清单，输出目录应为空。要复测其他层，须同时换成对应的权重、随机种子和输入夹具。

```powershell
$weights = 'results/deepseek_v41_flash_layer20_attention/output_weights'
foreach ($hidden in 32,5120) {
    python -B compiler/tests/deepseek_v41_mhc_test.py --build-dir $build --target-config $target --weights $weights --weight-branch attn --stage entry --tokens 32 --hidden $hidden --seed 415020 --expect-native --output-dir "results/ds-native/entry-l20-d$hidden"
    if ($LASTEXITCODE -ne 0) { throw "mHC D$hidden failed" }
}
```

`--expect-native` 只检查编译和执行结果。输入图不指定 VXM 实现，编译器选择物理路径。检查编译产物、运行时链接镜像、实际执行的 VXM 算术、两侧 MXM Compute 和 ICU 导出。原有 `--resident-vxm` 用于显式选路对照，两者互斥。仅编译或仅找到镜像标记都不能判定数值通过。

入口读取 BF16 四路残差和独立的 incoming_pre。使用 20 次 FP32 Sinkhorn 迭代，逐项验证 pre、post、comb、projection 和 collapsed 五个 BF16 输出。该测试没有持久状态，未执行 attention、FFN 或完整 decoder。即使来自 decode 记录，32 行独立入口也不代表单 token 解码通过。

LPU32 和 LPU-MAX 可以分别使用配套的构建和目标，以 `--stage pre` 和 `--stage post` 单独验证四路折叠与展开，保持 `--expect-native`。这些结果不能替代 MAX 的带投影入口。

在同一编译器构建上复用已通过的自动选路目录，检查分阶段编译。下面的命令重新导出并加载 Plan，验证程序与已执行版本逐字节一致，再分别删除输出和舍入策略，确认编译器拒绝不完整的 Plan。此步骤只检查编译一致性，不增加模型数值通过数。

```powershell
python -B compiler/tests/mhc_auto_plan_test.py --compiler "$build/compiler/ftlpu-compile.exe" --source-dir results/ds-native/entry-l20-d32 --output-dir tmp/mhc-plan-l20-d32
```

### Qwen4 官方权重

使用 Qwen4-35B-A3B 修订 c93e56b88723044caa5fb44d752795e41f7a0cc8。该版配置 ple_layer_ids 为 [2]，权重索引的 PLE 参数在 `model.language_model.layers.1.ple`。按权重键定位，保留看板的既有用例 ID。QSA 的第一组参数位于 `layers.3.self_attn`。第 0 层 HC 升维投影可以独立验证。指定本地模型目录、两种 FIFO 目标各自的构建与输出目录。默认只取前 256 个输出通道，输入是 32 行合成 BF16，检查 FP32 结果，不含门控或状态。

```powershell
python -B compiler/tests/qwen4_weight_projection_test.py --model-dir $model --build-dir $build --target-config $target --output-dir results/qwen4-hc-fifo32
python -B compiler/tests/qwen4_weight_projection_test.py --model-dir $model --build-dir $build --target-config $target --projection hc-up --outputs 8192 --output-dir results/qwen4-hc-up-full-fifo32
python -B compiler/tests/qwen4_weight_projection_test.py --model-dir $model --build-dir $build --target-config $target --projection hc-down --output-dir results/qwen4-hc-down-fifo32
python -B compiler/tests/qwen4_weight_projection_test.py --model-dir $model --build-dir $build --target-config $target --projection qsa-index --output-dir results/qwen4-qsa-index-fifo32
```

每次使用空的新输出路径。MAX 需更换构建、目标与结果目录。HC 降维是 32×8192 到 32×256，QSA 合并索引投影是 4×2048 到 4×640，两项使用第 32 号分片，升维使用第 33 号分片。按权重索引和 SHA-256 核对文件，再以每行一正一负两个非零输入验证 FP32 输出。降维和索引投影特意选择首尾 K 分块的输入，检验跨块累加。该测试没有验证稠密激活的舍入误差、门控、QSA 归一化、打分或缓存。

分页由公共 NMX2 路径按硬件字宽、bank 深度和累加器容量选择。优先按完整的输出通道组分配页面，单组超出深度时沿 K 维完整物理块切分。逻辑形状和权重文件不变。查看 `runtime.pipeline.csv` 及 `runtime_icu_programs/index.csv`，其中每个分页调用都有独立 ICU 目录，输入装载仅在首个目录导出一次。

## 自测

```powershell
python -B -m unittest discover -s tools/tests
python -B -m unittest discover -s tools/model_status
python -B tools/model_status/status.py build
node tools/model_status/test_dashboard.cjs
```

以上测试检查工具、证据判定和前端交互，不产生模型通过记录。
