# 模型部署约定

以下约定由用户于 2026-11-05 确认，适用于本工作区的模型部署开发，包括 `FTLPU-SOFTWARE` 和 `FTLPU-CMODEL`。每轮工作先明确交付范围和验收标准；后续用户明确调整的要求优先。

## 1. 先明确本轮交付的输入输出

写清模型、层类型、序列长度、权重精度，以及输入输出张量和持久状态。区分单算子、完整 attention、完整 decoder 层、完整模型；没有覆盖的部分不能宣称已经部署完成。

## 2. 以确认过的硬件规格为固定约束

遵守真实 MEM 容量、端口、SR 路由、ICU 队列、iMEM 容量和 FU 延迟。同一 ICU 队列不能交错执行不同 ICU 指令。不能为了让测试通过，暗中放宽硬件限制。需要新增硬件能力时，先给出具体方案由用户确认。

## 3. 只走正式编译和执行路径

Python 只负责模型导入、权重、输入和参考结果；布局、分页、融合、排程和 ICU 指令由 C++ 编译器生成。CModel 只模拟硬件，不加入模型级计算。使用真实 raw-macro 指令执行，不能用 host 计算替代模型算子。

### 3.1 统一 PyTorch 模型导入

- `tools/export_hf.py` 只封装 CLI。`compiler/tools/ftlpu_frontend/pipeline.py::export_model` 负责捕获、加载和打包。HF 模型与 `nn.Module` 通过 `torch.export.export` 捕获，可信 `.pt2` 通过 `torch.export.load` 恢复，已有 `ExportedProgram` 直接复用。
- 每次从 PyTorch 生成 Kernel IR 都只调用一次 `importer.py::import_exported_program`。直接使用 Python API 也复用此实现。FX 表达生产者和消费者关系，ATen overload 定义同一张图上的节点语义。禁止按模型、输入格式或 CLI 另写图遍历和转换器。
- 统一使用 `kernel.py` 的 `KernelBuilder`、公共绑定和 `ftlpu-verify-kernel`。显式声明权重、运行时输入、输出及跨调用状态（如 KV cache）。禁止用 Python 拼接或替换 MLIR 文本来绕过导入。
- 保留显式手工测试入口。逻辑图经 `ftlpu-graph-compile --emit-kernel` 生成 Kernel IR，手写 Kernel IR 可直接测试后端。两者均不得接管导入失败的模型。仅捕获、校验已有包、手工构图和底层设备测试都不能作为 PyTorch 全链路通过的证据。

### 3.2 统一算子注册与扩展

先检查已有语义和支持范围，按缺口修改对应层。以下 Python 路径相对于 `compiler/tools/ftlpu_frontend/`。

1. 单算子在 `ops.py` 用 `@register` 注册到具体 ATen overload。一个 overload 只允许一个处理器，重复注册必须报错。多个等价 overload 可共享实现。
2. 组合语义在 `patterns/` 识别，检查形状、外部消费者、共享值、精度和舍入位置。模型特有的权重变换或外部 ABI 差异放在 `adapters/`，由公共导入器匹配调用。禁止复制公共算子或把整层计算藏进模型专用接口。
3. 已有 Kernel 语义缺少形状、布局或目标支持时，扩展公共 C++ lowering。确需新语义时，在 `compiler/include/ftlpu/compiler/Dialect/Kernel/IR/KernelOps.td` 定义，并同步补齐校验、导入映射、下游实现及正反例。禁止在 Stream 层再注册一套同义算子。
4. 保留显式精度边界。例如带 Bias 的 BF16 Linear 用 FP32 累加并加 Bias，最后一次按 RNE 舍入到 BF16。原图若为输出 BF16 的 MatMul 再 Add，必须保留中间舍入。

### 3.3 统一公共 lowering 与 IR 职责

公共单算子、连接图和固定设备 ABI 共用下列链路。`ftlpu_opt`、`ftlpu-compile` 和中间 IR 重放复用相同的后续 pass。禁止新增从 Graph、Kernel、模型脚本或固定 ABI 直接生成 Schedule、Command 或 ICU 程序的旁路。

```text
Kernel → Plan → Tensor → Stream → Schedule → 校验 → Command → 编码为 .ftlpu → runtime
```

| IR | 本层负责的决定与交付 |
|---|---|
| Kernel | 逻辑算子、形状、类型、数值语义、SSA 依赖和状态接口。保持与物理地址和周期无关。 |
| Plan | 融合、分块、分页、逻辑顺序、生命周期和生产者到消费者的数据交接。每个消费端口都要有明确来源。 |
| Tensor | 根据 Plan 绑定物理存储、布局、地址、工作区和端口，检查容量、冲突和生存期。 |
| Stream | 保存已绑定的物理数据流，包括区域、SSA 源区间、视图、驻留、路由、队列租约及输入输出信息。表达依赖顺序，不指定绝对发令周期。 |
| Schedule | 根据实际绑定和硬件时延确定传输、发令周期与屏障，校验 MEM、SR、FU、ICU 队列及页切换约束。 |
| Command | 将已校验的 Schedule 转为设备命令和原生镜像，交给编码器。禁止在此重新规划或修补时序。 |

- Graph lowering 在交付 Stream 前解决计算规划和物理绑定。连接图的 `ftlpu-stream-to-schedule` 必须能在独立进程中仅凭已绑定 Stream 和匹配的目标配置重放。禁止回读原模型、权重目录、Kernel 或 Plan，也禁止重新搜索图输出地址或依赖上次编译的内存对象。
- 使用保存的 Plan 时核对 Kernel、目标和编译选项。重放已绑定 Tensor 或 Stream 时校验并沿用已有绑定。生成或修改 Schedule 后必须通过 `ftlpu-verify-schedule` 或同一校验实现，禁止靠声明输入已校验跳过检查。
- MEM/SXM 使用 raw Macro，MXM 使用 NMX2，基线 VXM 使用 NVX1。实验性 NVX2 列程序仅在显式开启 `FTLPU_EXPERIMENTAL_VXM_COLUMNS`、选中对应策略且目标与 CModel 配套时使用，结果与基线分开登记。禁止恢复旧式 VXM 调度、StableHLO 依赖或转换链、硬件 3D Loop 包及编码器、专用 CLI 旁路和对应的正向测试。保留编译期多维分块、仿射地址分析和分页。

### 3.4 防止静默回退

- 允许在同一语义和精度下选择合法候选。前端模式未命中时按原图逐节点导入，Triton 经 TTIR 提供候选，未命中时走公共 Kernel lowering。新规划可按既定策略尝试其他合法放置。记录实际选中的路径和候选未采用的原因。
- 遇到不支持的算子、无合法实现的形状或精度、未解析的数据交接、重放不匹配或校验失败时，停止该次编译并报告阶段、节点或端口、相关形状、精度、目标及原因。禁止捕获错误后换导入器、改目标、降精度、转 host 计算或复用旧产物报成功。
- 修改入口、算子或 pass 时，在回归中同时证明预期路径被执行、非法输入被拒绝。交付时列出实际入口、关键 IR 或 pass 证据和未覆盖项。跳过的测试、历史文档和旧性能记录不能代替本版验收。
- 前端检查 `hf_frontend_protocol_test` 中的 `frontend_unified_test.py`，覆盖四种输入的导入次数、CLI/API 一致性及缺失规则。固定 ABI 用 `device_schedule_replay_test` 比较直接编译和分阶段重放的程序字节。
- 连接图用 `compiler/tests/connected_tensor_handoff_test.py` 分别覆盖保存的 Plan 和新规划（`--fresh-plan`）。传入 `--opt <ftlpu_opt 路径>` 才会执行独立 Stream 重放，核对其物理图和调度与从已绑定 Tensor 生成的结果一致。
- 修改前端或指令生成时，至少检查 `triton_native_device_test`、`macro_domain_lowering_test`、`native_compute_image_test`、`program_load_runtime_test`。修改资源时序时加查 `ftlpu_physical_resource_calendar_test`。涉及模型的数值与性能仍按第 5～7 节实测。

实现细节见[前端扩展规则](compiler/FRONTENDS.zh-CN.md)、[连接图调度](compiler/docs/connected_graph_schedule.zh-CN.md)、[绑定与重放](compiler/docs/bound_tensor_handoff.zh-CN.md)和[实验性列程序](compiler/docs/vxm-columns.zh-CN.md)。

## 4. 实现应适用于明确支持的形状范围

可以按形状选择编译策略，但不能依赖测试文件名、特定权重数值或手写周期补丁。公共算子优先复用已有 lowering；模型差异集中在图识别和必要的算子语义上。

适配新模型或新 LPU 配置时，先用现有公共算子表达模型，再定位缺少的语义、形状范围或目标能力。已有语义缺少支持时，扩展原算子的 lowering。编译器根据张量形状、精度和目标描述选择布局、分块与排程。同一硬件约束由编译器与 CModel 共用其定义。新增排程策略时，保留既有模型或配置的回归用例，并用触发该策略的新形状或配置验证。

## 5. 数值要求提前固定

明确存储精度、计算精度和精度转换位置。既检查局部算子，也检查端到端输出及持久状态。不得通过放宽阈值掩盖错误；改变精度策略需要说明并确认。

## 6. 优化以完整执行时间为目标

优先消除不必要的 MEM→MEM 搬运，让上下游直接兼容或形成流水。正确处理依赖和队列约束，不要求为了图上“无空泡”而增加重复计算。报告包含外存开销的时延，同时单列计算、外存等待和诊断回读。

模型测试的验收记录和优化前后对照应包含计算资源利用率。用实际 runtime pipeline 统计 MXM Compute 和 VXM 有效运算槽位的占用率，注明单元数和计时起止。对矩阵乘另列按逻辑张量形状计算的有效 MAC 利用率；整段指标使用从输入装载到输出就绪的周期数。

状态表、验收结果和性能对照同时记录含外存的 MXM、VXM 利用率，以及扣除外存等待的 MXM、VXM 利用率，并注明两种分母各有多少拍。

- **含外存的窗口**从首个输入开始装载计至最后一个输出就绪，期间的 DDR/C2C 装载、等待和段间交接均计入。最后一次输出就绪后的诊断回读单列。
- **扣除外存等待的窗口**取实际设备调用区间的并集，扣除运行时明确标记为等待外存页且 MXM、VXM 同时无有效运算的周期。与计算重叠的外存传输、片上 MEM/SR 操作和调度空泡保留在净窗口内。

每项利用率按对应窗口内的有效运算槽周期数除以“单元数 × 窗口周期数”。多段测试按整条时间轴核算总窗口，按实际调用区间核算净窗口。

## 7. 每次交付都可复现

提供运行命令、配置、数值结果、实际 runtime pipeline、实际执行的 ICU program，以及优化前后的同条件比较。固定结果目录更新，标清测试范围和剩余问题。

## 8. 边界内自主推进

常规布局、地址分配、融合、排程和修复直接完成。只有改变硬件契约、模型语义、精度要求或交付范围时，才需要用户决策。

## 9. 默认数据布局（2026-11-11）

除非用户明确要求，不再为新实现或本轮改造选择 distributed16 数据格式；优先采用普通 planar 布局与上下游直接流水。此约定也适用于中间缓存，不能只修改输入输出的布局名称。已有路径的兼容支持可以保留，但不要把历史选择视为新的授权。

## 10. 共享模型适配状态

本仓库中的模型适配任务遵守上述约定。个人工作区外层的补充约定也应一并检查。

- 开工前检查分支和未提交改动，查阅 model_status/README.md、相关 JSON、覆盖度与待补项，先核实已有公共能力、负责人和依赖。遇到并行实现先协调。不要覆盖他人的工作或擅自切换分支、拉取合并、推送。
- 以 model_status/cases 下的相对路径为唯一键。Prefill、Decode、不同形状、精度和硬件配置分开登记。一次修改限于负责的用例。认领、进度、阻塞和下一步写 tracking，实际结果写 data，证据链接和批注写 meta。交接须双方确认。
- 完成实测后，依据真实摘要和运行产物更新，标明版本、未提交状态、复现命令、数值、适用范围、计时、两个窗口分母和 MXM/VXM 结果、有效 MAC、流水图与 ICU。历史通过不能替代本版验收。无证据就标为待复核或待测。不得为了填满字段推算缺失结果。
- 公共算子或目标描述变化后列出受影响用例与待回归项。对他人负责的用例先协调。遇到同一用例冲突，核对版本和证据，禁止整文件强行覆盖。
- 交付前在仓库根目录运行 python tools/model_status/status.py validate，随后运行 python tools/model_status/status.py build。缺少 openpyxl 时可用 html 生成看板并说明未导出 Excel。仅提交规则、工具及本轮相关文本记录。生成物、权重和大体积运行产物不随状态表提交。

## 11. 测试产物生命周期

- 执行新的模型实验时，临时调试放在独立的 tmp/运行名 中。正式验收和性能基线沿用已有 results 路径，并保留真实证据。避免把临时构建和保留材料放进同一个运行目录。
- 长时运行可在运行目录放 .lpu-active，结束后由创建者移除。没有标准摘要的验收和对照实验分别用 .lpu-acceptance 和 .lpu-baseline 标明。特殊保留项用 .lpu-keep。标记仅用于本机存储管理，不表示数值验收通过。
- 生成或更新模型测试产物后，运行 python tools/artifact_lifecycle/lifecycle.py scan --run results/实际目录（临时任务使用 tmp/实际目录，可重复 --run）。空间预警或用户要求盘点时省略 --run 做全量扫描。报告候选大小和保护异常，日常任务只预览。
- 仅在用户要求清理时按 tools/artifact_lifecycle/README.md 核对清单并执行适用动作。不得按年龄递归删除整个目录。清理后复核状态表和本机流水图。不要提交 out 下的本机清单或日志。
