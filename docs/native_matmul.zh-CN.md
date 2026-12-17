# 原生 MatMul 的物理实现

新增模型时用已有 Kernel MatMul 表达矩阵形状、权重方向、精度、scale 和布局约束。模型导入和 Python 测试不指定发射周期、MXM 编号或跨页累加指令。

## 编译与执行的边界

`ftlpu_compiler` 使用 [ftlpu_native_codegen](../compiler/native/CMakeLists.txt)，后者依赖 `ftlpu_software` 提供的二进制 ABI 和序列化接口。生成器不依赖 MLIR，因此独立测试和需要现场编译的示例也能显式链接它。`ftlpu-moe-run` 和 `compiled_stage_file_runner` 只依赖 Runtime 与 CModel。部署端加载预编译程序、绑定数据、维护动态页和路由状态，不能回调编译器。

- 驻留投影与 FFN 经过 Kernel → Plan → Tensor。Plan 负责决定分块、分页、跨页累加、权重双缓冲和生产消费交接。Tensor 使用公共分配器为每个端口绑定 slice、bank、起始行和单元，再由[驻留发射器](../compiler/native/native_projection.cpp)生成指令。带外部物理绑定的整图继续经过 Schedule → Command，专家任务由[模板生成器](../compiler/native/moe_tile_program.cpp)处理。三者共用物理规划规则和 NMX2 发射器。
- [CSA2](../compiler/native/csa2_program.cpp) 在编译时生成 dot 和 score 程序。Runtime 保留 CSA2 文件的读写和形状检查。
- CMake 为执行程序、指令检查工具和运行库设置 `FTLPU_USES_CODEGEN=FALSE`。生成库声明相应接口值为真，直接或通过中间库把生成器链接到这些目标时，CMake 会在生成阶段报错。测试夹具及现场编译示例可以显式使用编译库。
- 权重由 Runtime 按已编译的绑定格式装填，运行时就绪事件控制执行。装填过程中不重新选择 MXM、分块或指令。

## 驻留 MatMul 使用的 SR

`ftlpu.plan.resident_matmuls.mxm_streams` 记录激活、量化权重、参数和结果四组字节流的起始编号。每个组在自己的方向上连续占用。MEM 指令、NMX2 程序头和 Compute 从同一条 Plan 读这些编号。原生 BF16 权重仍使用硬件指定的两个流。

| 默认选择 | 激活 | W8 | 参数 | FP32 结果 |
| --- | --- | --- | --- | --- |
| 单投影或无向量重叠 | E8–9 | E0 | E1–5 | W16–19 |
| 与上批 SwiGLU 重叠 | E8–9 | E10 | E11–15 | W20–23 |

重叠时要保留向量读写的流。BF16 原始权重与向量结果的固定流重合时，前者在最后一拍结果通过后才使用该流。检查规则见 [ResidentMxmPorts](../compiler/include/ftlpu/compiler/Native/resident_matmul_ports.hpp)。两次编译之间可以调整 Plan 中的合法选择。测试把激活改至 E10–11，结果改至 W20–23，分别执行直接加载和 ModelSession，并验证碰撞或缺字段会在生成二进制前报错。

## 分组 MoE 的模板

[MoE 分析](../compiler/src/Dialect/Plan/Analysis/MoeMatmulPlan.cpp)在绑定物理端口前保存 `ftlpu.plan.moe_matmuls`。它记录 T、H、F、E、Top-K、是否分组、每次专家任务行数、每组 token 上限、F 方向每页列数上限。回放允许收窄上限。若某个专家集合的真实 RCU 描述符超出容量，编码器只能向下收窄该集合的物理页，不得扩大 Plan 上限。最终选中的集合、组长和页数以设备执行记录为准。

全局 SELECT 之后的每个候选程序由一条或多条连续专家页组成，最后一页带 Combine。第一组为单 token、K 个不同专家的回退程序。Compiler 按可用部分和行数限制 token 数，按 RCU 权重描述符数量限制不同专家数，排除不可能的组合，再分别生成每组指令和分页。各组复用同一块 DDR 暂存区。容器的静态周期字段沿用全局路由加一次回退调用，不能把互斥模板的时长相加作为实测延迟。

[Runtime](../runtime/src/runtime/moe_tile_execution.cpp) 用各组首个 SelectVxm 的 token 数与不同专家数建立索引。全局排序完成后，按原 token 顺序选择能匹配已编译程序的最长连续窗口。实际专家 ID、权重和激活在运行时绑定。缺少某个大窗口时可以选较短窗口。旧包只有单行程序时逐行执行，旧加载器无法执行带多组模板的新包。增加模板会扩大磁盘上的程序和可选调试映射，设备每次只加载所选程序的一页。

诊断时用 `--emit-operator-map` 生成静态映射。`MoE.Page` 和 `MoE.Task` 带有本次执行的 `template_block`，以第一条专家页为零点，对应静态映射中的 page、task 编号。原来的 `page` 仍是窗口内的局部页号。Viewer 也能读取旧流水和旧的实例映射。

### 识别运行时等待

按程序的事件来源区分 PageCommit 和 Routing。全局等页及显式权重页提交等待进入 `ICU.PageReadyWait`，路由完成等待进入 `ICU.RoutingWait`，无明确定义的事件进入 `ICU.EventWait`。计算净窗口只扣除与 MXM 和 VXM 均不重叠的显式等页，路由等待计入分母。对修复前的 MoE 流水要重放原始设备程序，避免把路由等待误当作外存。

## 新增能力放在哪里

| 决策 | 入口 | 约束 |
| --- | --- | --- |
| 上下游交接、分块和地址 | Kernel → Plan → Tensor | 先选交接，再落实物理地址。整图继续依据端口、带宽和活跃区间排程。 |
| K/N 尾块、权重条带、整列所需行数 | [Shape 和 WeightLayout](../compiler/include/ftlpu/compiler/Native/native_matmul.hpp) | 同一块的逻辑有效范围和物理移入长度分开计算。权重页以完整物理块为单位。 |
| MXM 分配、行切分、权重分页、部分和位置、访存顺序 | [matmul::plan](../compiler/include/ftlpu/compiler/Native/matmul_plan.hpp) | 调用者提供可绑定的端口、ACC、MEM、下游容量和可用流水方式。 |
| 跨页部分和 | native_matmul.hpp 的 `Reduction::part` | 先标记本页是否含全局首尾，再细分到页内各 K 块。只有全局尾块可以窄化并发出结果。 |
| 整图 Schedule 节点 | [emitMatmulTile](../compiler/include/ftlpu/compiler/Dialect/Schedule/IR/native_matmul.hpp) | 保留现有 `ftlpu.schedule.native_w8_tile` 文本名，覆盖 INT8、FP8 E4M3FN、直接 BF16。 |
| NMX2 五流及单行仿射重复 | [matmul::append](../compiler/include/ftlpu/compiler/Native/native_matmul.hpp) | 整图、独立投影、驻留 FFN 和专家任务共用。最终程序仍由 CModel 的校验器检查容量、地址和同队列冲突。 |

原生路径的激活为 BF16，部分和为 FP32，输出为 BF16 或 FP32。量化投影允许每块加载 BF16 scale，驻留 INT8 投影可一次加载 FP32 scale 并跨块复用。直接 BF16 不发 Parameter。两套 scale 约定由输入语义决定，不做隐式换算。

| 全局首块 | 全局尾块 | Backend | 结果 |
| --- | --- | --- | --- |
| 是 | 是 | DirectOut | 直接输出 |
| 是 | 否 | Store | 初始化部分和 |
| 否 | 否 | AccStore | 累加并保留 |
| 否 | 是 | AccOut | 累加并输出 |

整图与驻留程序仍有各自的入口和 MEM 排程。驻留程序受绑定的权重平面、外部任务表和动态行数约束，整图可配对同半球多个 MXM。不要把某一入口的固定搬运间隔作为所有目标的硬件延迟。旧非原生 3D 指令不在这个接口内。

LPU32 的双头 BF16 `head_matmul` 在两个输入均为外部数据、无后处理时，可在编译器打包输入时将右矩阵按 K 列字存储。逻辑下标通过逆视图保留，Plan 记录 `read_mxm_weight_columns`，物理端按逆序送入 MXM。图内动态生成的右矩阵仍需依据生产者的真实布局规划交接。

## 独立验证 Plan

示例使用 `ftlpu.kernel.matmul` 表达的单投影或 Gate、Up、Swish、Multiply、Down。权重可以是 KN 或显式 NK 转置。下面的命令需要对应硬件构建目录、Kernel 输入和 target JSON。

```powershell
$cc = "$build/compiler/ftlpu-compile.exe"
$opt = "$build/compiler/ftlpu_opt.exe"
$flags = @('--target-config', $target, '--icu-compression', 'raw-macro')
$inputFlags = @('--input', $kernel, '--input-stage', 'kernel')
& $cc @flags @inputFlags --emit-plan --output plan.mlir
& $opt @flags --pipeline ftlpu-verify-plan --input plan.mlir --kernel-input $kernel --output checked.mlir
& $opt @flags --pipeline ftlpu-plan-to-tensor --input plan.mlir --kernel-input $kernel --output bound.mlir
& $cc @flags @inputFlags --input-plan plan.mlir --verify-icu-issues --emit-operator-map --output replay.ftlpu
& $cc @flags @inputFlags --verify-icu-issues --emit-operator-map --output direct.ftlpu
Get-FileHash replay.ftlpu, direct.ftlpu
```

- 在 `plan.mlir` 检查 `ftlpu.plan.resident_matmuls` 和每条 handoff 的 `resident_value`。这一步只选择逻辑缓冲区、方向、页、行带、权重缓冲数和交接策略。地址在 `bound.mlir` 的任务和分配记录中可见。独立回放保留合法的非默认分块，发现目标、角色、精度或端口不一致时拒绝继续。
- `stripe_rows` 受累加器和 MEM 限制。只有一个驻留权重页时，M 超过 ACC 容量仍可在一次调用内循环用完各行带。跨 K 页时，同一行带完成全部归约后才释放 ACC。运行时使用实际的页就绪事件。
- 驻留 FFN 的 `panel_batch` 表示每批参与 Gate、Up 和 SwiGLU 的隐藏维列块数。默认在完整 K 的一页内比较不同批量。估算使用 MXM 双缓冲时序、VXM 链深度、重复次数和共享流约束。估算不包括外存等待，不写入设备等待指令。显式 `--ffn-schedule fused` 每批一块，`--ffn-schedule tail` 集中处理一页。K 被分页时，先完成两个投影的 FP32 累加。
- `overlap_swiglu` 允许下一批投影在上一批激活期间开始。MEM 队列完成整条读取才能写入。W8 单独选择权重、scale 和结果流。BF16 权重必须等镜像结果离开 E6/E7。每个非累加的 VXM 命令用 `output_each` 顺序写回，单条最多 1023 行。
- [分页回放测试](../compiler/tests/resident_matmul_plan_test.py)在同一目标上把 4×96×39 的 W8 投影从一页改为两页和三页。每页 64 行时，第二页先完成第一个输出块的累加，再开始第二块。设备必须保持 FP32 部分和，只读取六个物理权重块。若把 `keep_acc` 清零或伪造页数，编译器必须拒绝回放。
- 当前单组连续驻留权重只提供一个独立入口，使用 West 侧一颗 MXM。多 MXM 的整图按条带分配权重和出口。两种布局继续共享物理规划和 NMX2 编码，驻留 FFN 基准不能代表整图四 MXM 效率。

## Indexer 和 MoE Router 的投影

两者都在入口提供了驻留操作数。该差异只影响输入输出的绑定和外存页的归属。投影内部沿用 [ResidentTimeline](../compiler/include/ftlpu/compiler/Native/native_matmul.hpp)，每个 M 行在独立的 ACC 行中保留 FP32 部分和，连续行的 Compute 间隔为一拍。装载下一 K 块的时间由权重流、目标缓冲区最后一次读取和反量化延迟共同决定。双缓冲时交替使用两个物理缓冲区。MoE 专家任务自身仍使用 RCU 派发的实际行数和权重槽。

- MoE 的 `router_weight_buffers` 记录路由投影使用的权重缓冲数。预编译专家备选程序和全局路由都沿用这个上限。
- CSA2 在 Plan 中保存 `groups_per_page` 和 `weight_buffers`。同一组包含 32 个候选，页宽允许在合法范围内缩小。Tensor 阶段校验物理端口，再由 [CSA2 生成器](../compiler/native/csa2_program.cpp)将 Query、Key 和 Dot 的布局交给公共投影。打分与选择之间的 FP32 平面直接复用。
- 新写出的 `FTLPU-CSA2-2` 在头部 dimension 和 first_round 之间记录实际每页组数。无打分任务时该字段为零。旧 `FTLPU-CSA2-1` 按原格式隐含的最大宽度读取。旧加载器不能读取新格式。变更前导出的 Plan 文本若缺少新的必选参数，需要从 Kernel 重新产生。

## 原生 FP32 向量链

[emit_fp32_vector](../compiler/include/ftlpu/compiler/Native/resident_vector_program.hpp) 为 Indexer 向量点积、加权求和和 Radix 比较生成统一的 MEM 宏和 NVX1 驻留命令。按 term、output、group 三种步长取数，累加只在末项写回，逐行变换用 `output_each`。FP32 低高半部先后经过同一对字节流。

原生 VXM 在配置后的有效窗口里采样，输入流不带逻辑张量标签。编译器用首拍目标数据到达时间反推发令时刻，防止上一段 SXM 的有效尾部进入本次计算。融合多个 Radix 片段时同步平移原生 VXM 的命令时间和 MEM、SXM 的绝对发射时间。组合后再次核查 iMEM，不能把两条命令交错塞进同一个 ICU。

Radix 的严格比较结果使用整数位型 0 或 1。用当前 CModel 保留 FP32 非正规数的能力，按最小正非正规数截断正差得到该位型。等号两侧有正负零时都返回假。阈值为无穷时单独处理，避免同号无穷相减。测试覆盖正负零、最小非正规数、最大有限值、正负无穷以及相邻桶里的并列值。输入不包含 NaN。

```powershell
cmake --build $build --target ftlpu_compile ftlpu_opt csa2_indexer_radix_test csa2_radix_select_test
ctest --test-dir $build --output-on-failure -R '^(csa2_compiler_test|native_csa2_indexer_roundtrip|csa2_indexer_.*radix.*|csa2_radix_select_.*)$'
```

`csa2_compiler_test.py --radix-trace-dir <目录>` 将同一轮的两段实际流水分别写到 `indexer/runtime.pipeline.csv` 和 `runtime.pipeline.csv`。前者从已驻留 SRAM 的首个打分任务开始，后者包含指令 DMA 和 Radix 控制往返。两个文件分别从零计时。每段的 `submission_*.bin` 可以用 `ftlpu_icu_program_export` 解码。前者不能单独当作含 Q/K 片外装载的时延。

## 从 ICU 导出核对权重缓冲与累加器

`native_mxm_runs.csv` 保留原有列。`weight_buffer` 是设备镜像头里的任务绑定值，仅对设置了 `task_weight_buffer` 的指令覆盖原字段。排查乒乓行为时看 `effective_weight_buffer`。导出器对 Load 和 Compute 复用 CModel 的 `mxm_run_word` 解码，给出已绑定程序实际使用的编号。若导出的是尚未派发的模板，编号只表示该模板当前绑定，具体派发仍要核对实例记录。

- `activation_stream` 是 Compute 的激活字节流起点。`parameter_buffer` 是 Parameter 写入或 Dequant 读取的参数缓冲，直接 BF16 不使用。
- `backend_op` 区分直接输出、初始化、累加后保留、累加后输出。`acc_base_row` 为首个 ACC 行，后续行由 `address_step` 推导。DirectOut 不访问 ACC，字段留空。
- 分页时检查相邻页最后一条和第一条 Backend，或在同一页寻找 `AccOut` 后的 `Store`。只有换输出块后才应重新初始化部分和。

## 回归

在已配置的 LPU32 构建目录下执行以下命令。LPU-Max 也应运行 `native_matmul_test` 和 `native_projection_parity_test`。测试使用构建目录对应的实际硬件配置。

```powershell
cmake --build $build --target native_matmul_test native_projection_parity_test ftlpu_icu_program_export ftlpu_compile ftlpu_graph_compile ftlpu_opt compiled_stage_file_runner ftlpu_moe_run
ctest --test-dir $build --output-on-failure -R '^(native_projection_parity_device_test|native_projection_parity_test|native_matmul_test|resident_matmul_plan_test|resident_ffn_geometry_test|native_projection_device_test|native_bf16_head_matmul_test|native_ffn_device_test|native_moe_plan_test|native_moe_tile_test)$'
```

[单独投影与内嵌投影的一致性测试](../compiler/tests/native_projection_parity_test.cpp)覆盖两种权重（BF16、W8）、两种输出（BF16、FP32）和单双缓冲的八种组合。M=3，N 比一个 tile 多一列，BF16 的 K 末块缺一列。去掉外部输入输出绑定后，要求整份设备程序的序列化字节一致。测试还解码 NMX2，检查每拍发射、缓冲索引及下一次装载相对 Compute 的时间。测试按实际 tile 宽度构建，目标需支持 NMX2 且每 bank 至少容纳四个权重块。[设备测试](../compiler/tests/native_projection_parity_device_test.py)将以上相同程序交给 `compiled_stage_file_runner`，逐字节核对独立参考，再检查导出的缓冲交替和累加操作。用 `-DFTLPU_BUILD_COMPILER=OFF` 配置时也可以单独构建这三个测试所需的原生生成器、runner 和导出器。

[MoE Plan 测试](../compiler/tests/native_moe_plan_test.py)在 H=64 时固定专家分组和页宽，仅切换路由投影的权重缓冲。另用 [CSA2 编译测试](../compiler/tests/csa2_compiler_test.py) 的 `--check-standalone` 分别改动缓冲数和每页组数。两者都要观察到独立程序变化并在 CModel 上通过参考校验。

H3 第 0 层 S320 FFN 使用原始 `kernel.mlir` 和相同目标，两次独立调用编译器。将 `ftlpu.artifact_directory` 指向独立工作目录，保留图中的输入文件绑定。执行下列命令时位于该目录。

```powershell
$flags = @('--input','kernel.mlir','--input-stage','kernel','--target-config',$target,'--sxm-architecture','fifo','--icu-compression','raw-macro')
& $compiler @flags --emit-plan --output plan.mlir
New-Item -ItemType Directory -Force images | Out-Null
& $compiler @flags --input-plan plan.mlir --emit-device-tasks --device-task-inputs images/inputs.txt --output images/manifest.json --verify-icu-issues
python -B "$repo/compiler/tests/minimax_h3_ffn_handoff_test.py" .
```

等价重构需对照设备镜像、输入、模型包和图计划。输入清单与 Schedule 文本允许输出目录变化。若指令或输入有变化，需重新跑设备模拟和数值验收，不能把上次流水图当作新版本实测。


## 物理规划接口

1. 用 `Shape{m,k,n,tile}` 表达逻辑维度。由目标和权重布局确定 `WeightLayout` 的条带数。调用者把可见的权重槽行数、激活 bank 行数、累加行数、半球数和每侧可用 MXM 数传给 `Resources`。
2. 用 `Constraints` 声明此交接允许的策略。整图使用 Striped，每个列组覆盖所有参与半球。独立投影用 Balanced 平衡末页，驻留 FFN 和专家用 FullPanels 尽量保留完整 K。专家先为恢复部分和的单位阵留空间，再用实际编码验证 RCU 描述符大小。FP8 页同时受镜像指令容量限制。
3. `PhysicalPlan` 返回每侧单元数、M 行容量、每页列宽、K 分段和部分和位置。连续权重通过 `page(i).k_tiles(panel)` 取得全局 K 块区间，跨页时必须先完成当前行带。条带权重按列带和 K 段访问，不能套用连续权重的地址算法。Plan 回放仍要遵守已保存的分段和交接方式。
4. 对允许跨行复用权重的整图，`traversal` 比较避免重读权重所节省的传输拍数和额外激活读写开销。只有节省更多时才按权重页优先遍历。估算只用于选序，实际页就绪依赖运行时同步。发射前再用 `UnitMap` 和 `Planes` 检查下一次装载的单元和端口。
5. `ColumnOrder` 使用目标 tile 宽度，在普通和复合投影中为权重、块 scale 和输出提供一致的列映射。单行 decode 符合条件时优先按半页配对，其余按成对的完整头重排。无法整分时保留原列顺序。

驻留绑定只声明一个可用 MXM，不能借用未绑定的端口。物理地址仍由图分配器或驻留 ABI 落实。专家路由、SwiGLU 的消费顺序、跨算子交接和 VXM 排程仍由对应调用者维护。公共策略的单测见 [native_matmul_test.cpp](../compiler/tests/native_matmul_test.cpp)，需在不同 tile 宽度的构建中运行。
