# FTLPU 编译器架构

公共计算图与固定设备 ABI 都经过 Kernel → Plan → Tensor → Stream → Schedule → Command。MEM/SXM 使用 raw macro，MXM/VXM 使用 NMX2 和 NVX1。旧实验的布局及性能数据仅供追溯。

[English](compiler_architecture.md) | [简体中文](compiler_architecture.zh-CN.md)

本文确定第一阶段 LPU 后端的编译器分层：

```text
Kernel generators / supported torch.export graphs
  -> FTLPU kernel IR
  -> FTLPU Plan IR
  -> FTLPU tensor IR
  -> FTLPU stream IR
  -> FTLPU schedule IR
  -> FTLPU command IR
  -> .ftlpu 二进制
  -> runtime / CModel / 硬件
```

## Pass pipeline 与 IR 边界

![FTLPU IR 与 pass pipeline](images/ftlpu-pass-pipeline.zh-CN.svg)

各阶段的 CLI 对应下表。独立算子也经公共 Kernel lowering。图中旧的算子专用 Stream task 已移除。

| 需要停留的产物 | `ftlpu-opt --pipeline` | 实际 pass 顺序 |
| --- | --- | --- |
| Kernel IR | `ftlpu-verify-kernel` | P1 |
| Plan IR | `ftlpu-kernel-to-plan` | P2a |
| Tensor IR | `ftlpu-kernel-to-tensor` | P2a → P2b |
| Stream IR | `ftlpu-kernel-to-stream` | P2a → P2b → P3 |
| 已验证的 Schedule IR | `ftlpu-kernel-to-schedule` | P2a → P2b → P3 → P4 → P5 → P6 |
| Command IR | `ftlpu-kernel-to-commands` | P2a → P2b → P3 → P4 → P5 → P6 → P7 |
| 从 Schedule IR 生成 Command IR | `ftlpu-schedule-to-commands` | P5 → P6 → P7 |


## Kernel、Plan 和物理 Tensor

编译从以下三个阶段开始。 Kernel → Plan → Tensor。普通函数的 Plan 记录融合组、参数端口、存储类别和最后使用点。带逻辑输入的整图还记录 tile 顺序、每个结果的消费者、公开输出和相对寻址方式。使用保存的 Plan 时，物理分配必须满足相应的布局和端口约束。资源冲突会报告出错的端口或对象，供重新规划。

以下命令分别保存 Plan、物理 Tensor、排程和可执行程序。第二条命令写出已绑定的 tile、输入输出和临时缓冲。请在各次调用中使用相同的目标配置和策略。

```sh
ftlpu_opt --pipeline ftlpu-kernel-to-plan --input kernel.mlir --output plan.mlir --mxm-execution ws --icu-compression raw-macro --target-config target.json
ftlpu_opt --pipeline ftlpu-plan-to-tensor --input plan.mlir --kernel-input kernel.mlir --output physical.tensor.mlir --mxm-execution ws --icu-compression raw-macro --target-config target.json
ftlpu_opt --pipeline ftlpu-tensor-to-schedule --input physical.tensor.mlir --output schedule.mlir --mxm-execution ws --icu-compression raw-macro --target-config target.json
ftlpu-compile --input-stage schedule --input schedule.mlir --output run/from_tensor.ftlpu --mxm-execution ws --icu-compression raw-macro --target-config target.json
```

对于由独立 FP8 投影、K32 激活量化及 RMSNorm 组成的投影图，第一条命令可直接读取只有类型和 SSA 的 Kernel。Plan 中每个投影的 `fp8_weight_pages` 给出每组输出通道数、每页宽度、页数以及权重和 scale 的 DDR 行跨度。第二条命令可追加 `--logical-input-list parameters.txt` 绑定实际参数，继续使用同一份 Kernel 和 Plan。清单按函数参数顺序每行给出一个二进制文件，相对路径从清单所在目录解析。

```sh
ftlpu-compile --input-stage kernel --input kernel.mlir --mxm-execution ws --icu-compression raw-macro --target-config target.json --input-plan plan.mlir --output run/model.ftlpu
```

对于融合的 W8A16 FFN，Plan 的 `ffn_interface` 描述激活端口、Down 分块和结果端口。单 MXM WS、多 MXM WS 和 native4 IS 都在这里指定 Gate、Up 和 Down 权重的布局及逻辑行数，每页实际占用的 MEM 行由物理分配确定。VXM 链在 Plan 中保存选中的运算阶段和端口形状。

VXM 链的首个运算记录该组的 ALU 列，后续运算的列列表为空。绑定阶段在已选组内校验端口和数据依赖。临时值的生存期和最终发射都读取同一组边界。例如，在 FP32 中间值处把 sigmoid 的 negate 与后续三步拆开，会增加该中间值的写回和读入。

整图的物理 Tensor 用 `ftlpu.bound_output_allocations` 按分配顺序记录图结果的 slice、bank 和起始行。Tensor → Schedule 按记录占用对应地址，并校验候选布局、可用行数和生存期冲突。两次独立调用应产生相同的物理绑定，破坏已绑定的输出地址应当触发诊断。

每个公开结果的 `ftlpu.tensor.bound_result_view` 记录读出地址或原址分片、导出形状和 `requires_gather`。需要汇集的多个结果在最后一个 tile 排空后同时占用各自的 MEM 行，直至主机读出。宽 SXM 整图的 `ftlpu.plan.peer_relay` 描述同侧传输需要经另一半球中转的条件。物理 Tensor 用 `ftlpu.bound_peer_relays` 逐 tile 记录每个容量区间可用的 slice、bank 和起始行。排程按传输长度读取绑定，校验在途数据和 MEM ICU 占用。最后一个容量表条目覆盖公开输出的汇集阶段。跨半球解包先在源侧 SXM 展开向量，再向目的半球传输。当源 MEM 队列与默认中转位置冲突时，物理绑定会记录避开这些队列的地址。排程重放只能使用已绑定的地址。连续前端的双侧 L2 输入、跨侧 Conv 通道汇集以及 FP32 收缩的独立读端口都在 Plan 中显式表示。

对于 FP32 紧凑向量链，Plan 保存向量读的相对行映射和同时读取的端口。提前捕获的操作数可以和后续流式操作数共用 MEM ICU；两个同时流式读取同一生产者的操作数需要各自的端口。C2C 分配入口时也遵守这些约束，绑定阶段会在导出物理 Tensor 前检查直读能否实现。

对于固定 VXM 端口上的逐行乘法，形如 `[M,C] × [M,1]` 的 FP32 输入可沿通道打包。以 LPU32 上的 `[8,2304]` 为例，每行激活占 72 个向量字，同一行的路由系数向 32 个 lane 广播。Kernel → Plan 按这一占用选择 tile 和读端口，保留乘法结果声明的精度。下游投影若需要补行或改变通道次序，Plan 会记录对应的输入汇集，Plan → Tensor 再绑定源地址和目的地址。

DeepSeek router 的 FP32 logits 按输出列分给多个 MXM tile，每个 tile 的结果又分布在两个半球。VXM 按完整的通道行读取时，Plan 为每个源保留逻辑元素区间，多个 `gather_partitioned_vector` 交接共享一个目的端口。后续 bias 加法读取完整的 `sqrtsoftplus` 结果时，若生产者输出和读端口都是双侧四平面 FP32，Plan 选择 `read_fp32_matrix`。物理 Tensor 的该输入复用生产者地址，并标记为已驻留。

Top‑K 权重归一化沿行对 `[K,32]` 求和，每个 lane 保留一个 token 的分母。双侧 FP32 输出占一个四平面向量字。计算倒数时可以原址读取该字，后续逐行相乘时也可原址读取倒数，由 VXM 复用于 K 行。

对于 GDN 递推，`ftlpu.plan.delta_rule_resources` 保存递推策略、分头方式、State 精度对应的端口，以及每个输入、输出和工作缓冲所需的半球、字节平面和行数。逐 token 路径在固定 VXM 端口上归约。chunk32 原生路径在 MXM 上执行六个矩阵乘，通过 FIFO SXM 展开系数，在 VXM 上完成逐元素计算和前代。独立的 Plan → Tensor 进程读取以上约束并绑定 MEM 地址。同一个 State 还要对外输出或供其他消费者读取时，后续 token 需要独立可写的 State。

出现 `existing_lowering` 表示布局或交接仍待决定。缺少符号端口的 tile 会在规划阶段报错。

在 LPU32 的下三角求解路径中，Kernel → Plan 为系数双缓冲、反馈向量和分块乘积分别记录布局、字平面数和向量字数。若上游生成完整的双半球四平面 FP32 矩阵，求解器通过 `read_mirrored_solve_matrix` 原址读取；逆矩阵的按头分区与后续矩阵乘端口一致时使用 `read_serial_identity`。Plan → Tensor 校验并绑定这些端口及工作区。可用 `unit_lower_solve_runtime_test.py --produced-rhs` 对照分阶段和一次性编译的原始指令，并以 FP64 解检查设备输出。

对于成对执行的 BF16 batch matmul，K=32 的分块在 Plan 中记录镜像操作数的读取方式，以及下一个分块从哪个半球读取 FP32 部分和。尾块补齐造成重复行时，可直接读取的行序写成相对 MEM read 域，需要整理的行显式记录搬运方式。Plan → Tensor 根据保存的决定绑定 MEM 端口，并校验累加结果的半球归属。

窄 FP32 系数矩阵按行广播时，Plan 以生产者、输出端口、源行标识可共享的 wide SXM 广播表。每个消费者记录起始 head、head 步长和每个 head 的重复行数。表保留至生产者的生命周期结束。需要从多个源行取系数的操作数显式记录 gather。

Kernel → Plan 在导出前校验交接和输出布局，Plan → Tensor 在分配物理地址前检查保存的决策。重新规划以及从已绑定的 Tensor 进入排程也会检查 Plan。独立校验可使用 `ftlpu_opt --pipeline ftlpu-verify-plan --input plan.mlir --kernel-input kernel.mlir --output checked.mlir`，并传入编译时的目标配置。已有脚本可以继续传入 `--require-resolved-handoffs`。

Flash attention 的 Q 端口可直接读取生产者的完整通道字。K、V 分别记录 lane 方向、head 归属和可复用的前一 tile。长 K 的 BF16 分块矩阵乘保存左右输入端口、RHS 的相对读区间以及 FP32 部分和的半球归属。物理分配检查同时活动的队列、容量和复用期限。

常规 QK / softmax / PV 的 `ftlpu.plan.dense_attention_resources` 记录 Q 和 K 的归约分段、V 的 x16 端口、score、mask、概率转置暂存以及 context 的字平面数。采用按 head block 紧凑排列时，单 KV 头分块只需一对 context 字节平面。Plan → Tensor 为各角色分配 slice、bank、base_row，K 的位置改变时同步更新两个分段。

## 各层职责

表中的组合 pipeline 名称只是 driver 选择，不是额外 pass。decoder-layer runtime 流程可以停在任意中间 IR 做测试；完整路径通过 P7 到达 Command IR，再调用 `ftlpu-translate` 写出二进制。


### FTLPU Kernel IR

Kernel IR 是第一层由 FTLPU 自有的编译器 IR，负责：

- 把模型计算 规范化为小规模、面向 LPU 的 kernel 集合；
- 将每个 kernel 映射到 MXM、VXM 等具体 LPU 功能单元；
- 使用可复用的 `matmul`、`batch_matmul`、`rope`、`softmax`、`transpose`、`swish` 和 elementwise 等计算原语；
- 验证 LPU 支持的静态 shape 和元素类型；
- 显式保留 quantization 与 layout 元数据。

公开的 Kernel IR 使用这些原语组成 FFN 和 Attention 图，不再把两者表示成不可拆分的大 op。融合由后续优化 pass 决定。Attention 现在以 primitive graph 直接跨过 Kernel-to-Tensor 边界：`kernel::AttentionGraph` 负责识别并校验 Q/K/V projection、RoPE、QK、softmax、PV 和 output projection 组成的 SSA 子图，Kernel-to-Tensor 直接为该图分配物理内存，不再生成 `ftlpu.kernel.attention` 兼容 op。FFN 采用相同设计：`kernel::FfnGraph` 识别 gate/up projection、Swish、multiply 和 down projection，Kernel-to-Tensor 直接 lower 该图。原有 `ftlpu-compose-kernel-plans`、`ftlpu.kernel.ffn` 和 `ftlpu.tensor.ffn` 兼容路径均已删除。

#### 选择 Triton W8A16 实现

`ftlpu-compile --triton-kernels manifest.json` 为 Kernel IR 输入启用可选实现。`ftlpu-opt` 接受同一参数，可导出 Kernel、Stream、Schedule 和 Command IR。选择 pass 在 Kernel IR 上匹配独立 Linear、FFN 和 Attention 的 Q/K/V 投影，校验静态 `M/N/K`、BF16 激活、INT8 权重、逐张量 scale、分块和目标布局。TTIR 描述每个 kernel 的计算与逻辑分块，FTLPU lowering 决定 SRAM、流路由、权重缓冲和指令时序。

离线使用 Triton 3.8 生成 TTIR 和 JSON。示例中的 scale 应取自模型里对应投影。`--programs` 是 `N / BLOCK_N`，可重复使用 `--candidate TTIR PROGRAMS` 导入其他分块或投影。Gate/Up + SwiGLU 模板用 `--scale` 指定 Gate scale，再加 `--up-scale` 指定 Up scale。

```powershell
python compiler/tools/triton_w8a16_kernel.py linear.ttir --m 32 --n 256 --k 128 --block-n 256 --scale 0.00087738037109375
python compiler/tools/import_triton_w8a16.py linear.ttir manifest.json --programs 1
ftlpu-compile --input projection.kernel.mlir --output projection.ftlpu --mxm-execution vector --triton-kernels manifest.json
```

选择层按目标 ABI 和形状使用实测候选，优先选周期更低的实现，周期相同时优先选指令体积更小的实现。缺少实测候选时回退到现有调度。`--triton-block-n 64|128|256` 用于强制验证候选，形状、scale、分块或布局不符时会报错。FFN Down 通过同一接口接收 Linear 配置。分页 Down 以硬件输出波为边界，首版实测 Down 保留现有执行时序。Gate/Up 两路主结果仍经 MEM，VXM 链保留 Gate 原值，可省去额外的 Gate 临时副本。

从仓库根目录执行下面的实验。`$build` 指向已构建 `ftlpu_compile`、`ftlpu_opt`、`ftlpu_graph_compile` 和 `compiled_stage_file_runner` 的 CMake 构建目录。实验用固定版本的官方 checkpoint 权重和固定随机种子的 BF16 激活，对照现有调度与独立 NumPy 参考。也可用 `--package` 直接读取现有 Qwen3.5 W8A16 decoder package。输出目录保留 `summary.json`、各阶段 IR、二进制和 CModel trace。

```powershell
$target = '../FTLPU-CMODEL/config/ftlpu-lpu32.json'
$work = 'out/triton-kernel-v1'
foreach ($model in 'dense', 'expert') {
    python tools/extract_qwen_triton_ffn.py $model "$work/$model"
    python compiler/tests/triton_qwen_ffn_experiment.py --weights "$work/$model" --build-dir $build --target-config $target --output-dir "$work/$model-ab" --block-n 256
}
python compiler/tests/triton_qwen_projection_experiment.py --weights "$work/expert/up.bf16" --provenance "$work/expert/provenance.json" --opt "$build/compiler/ftlpu_opt.exe" --compile "$build/compiler/ftlpu-compile.exe" --runner "$build/runtime/compiled_stage_file_runner.exe" --target-config $target --output-dir "$work/linear-ab" --block-n 64 128 256
```

##### 独立 Linear 三维分块对照

`--block-m` 将模板切换为 M×N 二维网格。导入时用 `--programs N/BLOCK_N` 和 `--row-programs M/BLOCK_M` 传入网格大小，三个逻辑块分别整除 M、N、K。编译时加 `--triton-loop-order nmk`，顺序按外到内指定，接受 `mnk` 的六种排列。调度每次处理一个 M×N 面板，两个 MXM 固定切 N，物理步长为 `32×64×32`。K 在内层时，`BLOCK_K` 控制一个发射循环包含的 K 步数。K 在外层时，逻辑 K 块仍按 32 的物理步长推进。

所有顺序使用交替权重缓冲和末段 K 直接写回。K 内侧的 M/N 循环需要同时保留部分和，K 外侧的循环可以在当前输出完成后复用累加器。K 在最内层时，每个 MXM 只需一组 32 行累加器。M 在最内层时，可以单独加 `--triton-reuse-weights`，让同一 `(N,K)` 权重块驻留并服务多个 M 块。

```powershell
python compiler/tools/triton_w8a16_kernel.py linear.ttir --m 64 --n 256 --k 256 --block-m 64 --block-n 128 --block-k 64 --scale 0.015625
python compiler/tools/import_triton_w8a16.py linear.ttir manifest.json --programs 2 --row-programs 1
ftlpu-compile --input projection.kernel.mlir --output projection.ftlpu --mxm-execution vector --target-config $target --triton-kernels manifest.json --triton-loop-order knm
python compiler/tests/triton_linear_tiling_experiment.py --build-dir $build --target-config $target --output-dir out/triton-linear-tiling/small --suite small
```

实验脚本的 `boundary`、`small`、`large` 分别覆盖同策略下的 64/128/256 输出分块、六种顺序与单变量对照，以及 `128×1024×2048` 的多块矩阵乘。`large-m` 和 `large-k` 在同一大形状上分别扫描 `BLOCK_M` 和 `BLOCK_K`。`large-m` 固定 `nkm` 并开启权重驻留，`large-k` 固定 `nmk`，两组均固定 `BLOCK_N=128`。每组保留 Schedule IR、编译与运行日志、CModel trace 和 `summary.json`。读次数按调度中的激活 SRAM slice 分类。

`--suite contention` 在 `64×256×256` 上固定 `BLOCK_N=128`、`BLOCK_K=64`、`nkm` 和权重驻留，仅对比 `BLOCK_M=32/64`。另跑一组并加 `--sram-pressure`，用模块属性 `ftlpu.linear_weight_bank_reservation` 向东侧第一块权重 SRAM 的同一 bank 注入周期性读，每 64 周期占 60 周期。两档都执行这批背景指令。末次 MEM 写回衡量 Linear 的完成时刻，读数按激活、权重和背景流分别记录。该属性用于构造显式争用实验。

`--suite contention-order` 复用同一形状和背景流，固定 `BLOCK_M/N/K=64/128/64`，扫描六种循环顺序。分别用两个输出目录运行有无 `--sram-pressure` 的对照。两套争用实验均从 CModel trace 核对背景读窗口、权重读所在的 bank 和两个 MXM 的启动间隔。

##### 离线调参与编译时选择

用 `--tune-shape M N K` 枚举 LPU32 上整除且容量合法的 Linear 分块。脚本覆盖六种循环顺序、M 内层权重驻留和原有单 N 分块。K 在外层时，`BLOCK_K` 不改变物理调度，枚举只保留一档。FFN 用 `--tune` 枚举 Gate/Up + SwiGLU 的 `BLOCK_N`，基线与候选均用同一 Down 调度。通过数值和调度验证的运行写入 `tuning.json`。Linear 用末次 MEM 写回计分，FFN 用 `Session.Invocation` 的长度计分。

`--triton-tuning` 与 TTIR manifest 一起使用。编译器校验目标 ABI、目标 JSON 摘要、算子形状和执行场景，对有匹配 TTIR 的候选按周期、指令镜像大小、MEM 读次数、累加器占用排序。周期须优于原 FTLPU。目标或场景不匹配、候选缺少匹配 TTIR 或周期持平时走原调度。分页 FFN 还要求 Down 输出宽度和 `tail/fused` 策略匹配。Attention 以完整子图调用周期比较单独 Q、K、V 及 QKV 联合配置，每次选择一组整体测过的投影。验证场景为 32-token prefill、串行 Projection/RoPE 和双权重缓冲。手工测量用 `--triton-block-n` 指定同一 N 分块，用 `--triton-attention-projections q|k|v|qkv` 指定投影，省略投影选项时沿用 V。权重 scale 由 manifest 和 Kernel IR 精确绑定。

下面的命令以一个 Linear 和一个稠密 FFN 为例。`--manifest-output` 合并的是实验输入的 TTIR 描述。编译其它模型时传入对应实际权重 scale 的 manifest。工作区的初始热点表见 [LPU32 W8A16 配置](../config/triton_w8a16_lpu32.json)。

```powershell
$tune = 'out/triton-w8a16-tuning'
python compiler/tests/triton_linear_tiling_experiment.py --build-dir $build --target-config $target --output-dir "$tune/linear-64x256x256" --tune-shape 64 256 256
python compiler/tests/triton_qwen_ffn_experiment.py --weights "$work/dense" --build-dir $build --target-config $target --output-dir "$tune/dense" --tune
$sweeps = @("$tune/linear-64x256x256/tuning.json", "$tune/dense/tuning.json")
python compiler/tools/make_triton_tuning_table.py --target-config $target --output "$tune/table.json" --manifest-output "$tune/manifest.json" @sweeps
ftlpu-compile --input "$tune/linear-64x256x256/projection.kernel.mlir" --output "$tune/linear.ftlpu" --mxm-execution vector --target-config $target --triton-kernels "$tune/manifest.json" --triton-tuning "$tune/table.json"
python compiler/tests/triton_tuning_selection_test.py --build-dir $build --target-config $target --table "$tune/table.json" --manifest "$tune/manifest.json" --output-dir "$tune/verify" @sweeps
```

#### Kernel-to-Tensor 实现结构

Kernel-to-Tensor pass 由编排层和按计算类型拆分的 lowering 模块组成：

- `KernelToTensor.cpp` 负责识别 primitive graph、计算 SSA last-use、分配普通函数输入，并分派 lowering；
- `AttentionToTensor.cpp` 负责 Attention 图的物理内存规划和 task 生成；
- `FfnToTensor.cpp` 负责 FFN 图的物理内存规划和 task 生成；
- `MatmulToTensor.cpp` 和 `SwigluToTensor.cpp` 负责独立 primitive；
- `KernelToTensorLowering.{hpp,cpp}` 提供共享的 row allocator、placement builder 和 lowering 接口。

各 lowerer 返回 `LogicalResult`，并在根 op 上输出诊断，但不直接控制 pass 失败状态。这样图相关策略不会重新堆积到 pass driver 中，各类 lowering 也可以独立测试和演进。

### FTLPU Tensor IR

Tensor IR 负责 MEM 分配和 tensor 放置：

- 为 activation、weight、intermediate 和 output 分配 MEM 范围；
- 选择 MEM column/bank 和基础地址；
- 描述引用已选 kernel 的 tile plan；
- 显式记录 layout 和元素大小。

已实现的 `ftlpu.tensor.matmul` 和 `ftlpu.tensor.swiglu` 使用物理 rank-6 MEM 地址元组 `[device, hemisphere, slice, bank, word, byte]`。共享的 `FTLPU-CMODEL/config/ftlpu-lpu32.json` target 每个 hemisphere 包含52个 slice，每个 slice 有两个8192-row、32-byte 的 SRAM bank：每 slice 512 KiB、每 hemisphere 26 MiB、东西半球共52 MiB。compiler profile JSON 只保存调度或 placement 覆盖项，物理 SRAM 和 MXM accumulator 容量统一来自共享硬件 JSON。分配器按 tensor role 使用 east hemisphere 的 SRAM row pool。函数输入在入口处存活，每个 SSA tensor 保留到最后一次使用；失效的 row range 会合并并通过 first-fit 策略复用。当前 operand 失效之前先分配 output，避免功能单元覆盖仍在读取的输入。

Matmul placement 同时记录 CModel 所需的 row geometry。通用独立 matmul 路径的 MXM weight 采用 `mxm_weight_striped`，分布在 MEM slice 0..15；activation 使用从 slice 32 开始的 `vector` placement；int32 result 使用 slice 40..43 上的四个 `int32_byte_planar` plane。这些数值描述通用 matmul allocator，不代表下文当前 W8A16 SmolLM2 decoder profile。每个 placement 记录 slice 列表、基础 SRAM row、指令数和有符号地址 stride。通用 CModel matmul 约定 stride 为 16 row；weight Read 命令反向遍历 row。

FFN 在这一层表示为通用的物理 task 图：两个 `ftlpu.tensor.matmul_task` projection、一个 `ftlpu.tensor.swish_task`、一个 `ftlpu.tensor.elementwise_task` 和一个 down projection matmul task。每个 matmul 分别记录 operand 和 result 的 allocation 列表。空的 result allocation 表示数据仍停留在 MXM accumulator 或 stream 中，不写入 MEM。elementwise 的结果带有东西半球两份 allocation，down projection 同时消费这两份 hidden 存储。地址、placement、字节数和量化参数由实际使用它们的 primitive op 携带，不再隐藏在单个 `ftlpu.tensor.ffn` 中。

Tensor 层记录 Attention 的物理分配。规划确定计算分区和分块，Stream 连接端口，Schedule 分配周期。

#### 地址规划边界

编译器地址规划为单个函数或算子图生成物理 binding 模板，并不全局放置所有层的常量。各作用域如下：

| 作用域 | Owner | 算法或约束 |
| --- | --- | --- |
| 普通 SSA value | `FunctionMemoryPlanner` + `RowAllocator` | 为 operation 编号，计算 value last-use，在按角色区分的 row pool 中 first-fit，释放过期的非外部 allocation，并合并相邻 free interval |
| Attention scratch | `PhysicalMemoryAllocator` | 从有序 candidate slice 中选择连续窗口；只有半开 lifetime 重叠、存在公共 slice 且 row 重叠时才冲突，除非任一 allocation 预留整个 slice port |
| 算子 profile | RMSNorm、Attention 和 W8A16 FFN lowerer | 选择硬件数据路径要求的 target-derived slice group 和固定 row 区域 |
| 整模型 resident/state | Runtime `SessionMemoryPlanner` | 保持编译器给出的 layout/slice/shape，只跨 invocation relocation `base_row` |
| Cycle 资源 | `ResourceScheduler` 和 Schedule verifier | 在空间 placement 后检查 MEM queue/port、stream、功能单元和 transport latency |

普通 value 的 output storage 会在当前 operand 失效前分配，因此不能 alias 仍在被该 operation 消费的 input。由专用 profile 显式绑定的 allocation 标记为 externally managed，不会归还通用 row pool。Compiler binary 还会发布保守的逐 slice memory floor，因为匿名 command scratch 不会全部表示成普通 input/output binding。

因此 compiler 负责 layout 合法性、slice 选择、row span、有符号 address stride、算子 scratch 和 relocation metadata。Runtime 可以把可 relocation 的 resident binding 移到相同 ABI/hemisphere/slice 上另一个公共 `base_row`，但不能静默改变 layout 或 slice topology。Package 级算法见[地址规划与 relocation](../../runtime/docs/model_package.zh-CN.md#地址规划与-relocation)。

#### 历史 SmolLM2-135M decoder-layer profile

以下地址和布局只用于解释旧产物。当前编译器不使用此表作为默认布局或验收基线。

完整 decoder-layer 测试使用手写的 Kernel IR 函数：序列长度 128、hidden size 576、9 个 query head、3 个 KV head、head dimension 64，以及 1536 维 FFN hidden。当前计算图为：

```mermaid
flowchart TB
    Input["输入激活<br/>128 x 576 FP16"]
    Norm1["RMSNorm 1<br/>VXM feedback + MEM/SXM"]
    Q["Q projection<br/>四个 MXM"]
    K["K projection<br/>四个 MXM"]
    V["V projection<br/>四个 MXM"]
    RQ["Q 的 RoPE<br/>VXM/SXM"]
    RK["K 的 RoPE<br/>VXM/SXM"]
    QK["Q x K transpose<br/>MXM"]
    Softmax["Causal mask + softmax<br/>VXM + MEM"]
    ProbT["Probability transpose/pack<br/>SXM"]
    ValueT["Value transpose/pack<br/>SXM"]
    PV["Probability x V<br/>MXM"]
    OutProj["Output projection<br/>四个 MXM"]
    Residual1["Residual add 1<br/>VXM"]
    Norm2["RMSNorm 2<br/>VXM feedback + MEM/SXM"]
    Gate["Gate projection<br/>MXM"]
    Up["Up projection<br/>MXM"]
    Swish["SiLU / Swish<br/>VXM"]
    Multiply["Swish(gate) x up<br/>VXM"]
    Down["Down projection<br/>MXM"]
    Residual2["Residual add 2<br/>VXM"]
    Output["Decoder-layer 输出<br/>128 x 576 FP16"]

    Input --> Norm1
    Norm1 --> Q
    Norm1 --> K
    Norm1 --> V
    Q --> RQ --> QK
    K --> RK --> QK
    QK --> Softmax --> ProbT --> PV
    V --> ValueT --> PV
    PV --> OutProj --> Residual1
    Input --> Residual1
    Residual1 --> Norm2
    Norm2 --> Gate --> Swish --> Multiply
    Norm2 --> Up --> Multiply
    Multiply --> Down --> Residual2
    Residual1 --> Residual2
    Residual2 --> Output
```

RoPE 在公开 primitive 图中是独立 task，但 Schedule planner 会在相应 Q 或 K projection block 就绪后立即执行，不必等待完整 Q、K tensor 全部落地。

每个 Q/K/V projection 一次处理两个 logical head：east hemisphere 负责第一个，west hemisphere 负责第二个。每个 hemisphere 内的两个 local MXM 分别计算 64-element head 的两个32-column half，因此完整的 two-head group 会让四个物理 MXM 同时工作。随后循环18个 hidden-dimension reduction block（`576 / 32`）和 4个 token block（`128 / 32`）；最后一个落单的 Q 或 KV head 只使用 east MXM pair。进入下一个 weight tile 之前，同一 weight buffer 会服务全部4个 token block。

当前 W8A16 decoder 是上述各作用域的具体实例：编译期选择 target-derived slice set 和算子专用固定 row 区域，runtime 再对 resident data relocation `base_row`。下表描述共享的8192-row硬件 target；resident variant 可以使用不同的 target-selected slice set，但必须保持相同 layout contract。

持久化的 distributed activation ABI 使用两个 16-slice 组。下表 slice 编号是 hemisphere 内的 local slice，顺序是当前物理 lane 顺序：

| 逻辑 value | Slice group | Base row | Layout |
| --- | --- | ---: | --- |
| Layer input | A = `36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51` | 4096 | `fp16_mxm_distributed_16` |
| RMSNorm 1 result | A | 5632 | `fp16_mxm_distributed_16` |
| Attention residual | B = `0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15` | 4096 | `fp16_mxm_distributed_16` |
| RMSNorm 2 result | A | 5632 | `fp16_mxm_distributed_16` |
| Layer output | A | 4096 | `fp16_mxm_distributed_16` |

`vxm-feedback` RMSNorm profile 使用 base row 4608 保存转置后的 feedback scratch；distributed gamma 从 row 5120 开始（该 shape 的第二个 norm 位于 row 5192）；row 5632 保存 normalized scratch 和最终 MXM-oriented 结果。scratch slice group 会避开仍然存活的 input/result group。当前 schedule 包含 `rmsnorm.transpose_input`、`rmsnorm.feedback` 和 `rmsnorm.restore_layout` timeline。最后的 FP32-to-FP16 VXM 步骤同时写入东西半球；`restore_layout` 修复 VXM-to-MXM 元素顺序，而不是执行半球复制。

Attention 权重采用 W8A16 striped layout：

| Weight | Base row | 指令数 | Local slices |
| --- | ---: | ---: | --- |
| Q | 0 | 720 | `0,4,8,12,16,20,24,28` |
| K | 720 | 288 | `0,4,8,12,16,20,24,28` |
| V | 1008 | 288 | `0,4,8,12,16,20,24,28` |
| Output projection | 1296 | 648 | `0,4,8,12,2,18,24,28` |

主要 Attention scratch 区域为：Q/IW row 7600、K row 0、packed V row 7800、RoPE table row 7000、QK/softmax score plane row 3000、probability pack row 6000、causal-mask tile row 8128，以及 context row 2000。Block8 target 还会分配 target 自动选择的 16-slice Q/K-to-RoPE staging FIFO、input row 区域之后的 distributed O-projection activation staging，以及不重叠的 distributed result 区域。FIFO 为 projection kind、head、half、token block 和 Block8 row 分配不同地址；half 1 的物理 slice 映射循环偏移两路，使 RoPE 的两个操作数可以同 cycle 读取。legacy Vector target 仍使用四 slice planar result。slice 集合或逻辑 lifetime 不相交时，row 编号相同是合法的。

FFN 将 gate、up、down 权重放在八个 W8A16 striped slice 的 base row 10000、11728 和 13456。Gate/up 的 FP32 结果只短暂存在于 MXM accumulator 或 stream。融合后的 FP16 hidden 写入 target 配置的 row 8192，使用四个独立的 target-selected local slice（当前 profile 为 `21,22,23,31`），并分布在两个 hemisphere。down projection result 使用 slice 24 至 27，最后由 residual 写入持久化 distributed-16 output。

Hugging Face 的 SmolLM2-135M/Instruct checkpoint 本身不是 INT8 模型。Importer 读取 BF16 checkpoint，并对 linear weight 做 symmetric per-tensor INT8 量化；activation 保持 16-bit，因此编译后是 W8A16 profile。

30 层结构相同，并不需要保存 30 份独立 command program。当前常驻模型包使用 5 个 slice-placement executable 变体，每个变体复用 6 层，并 relocation 270 个层常量。`ModelSession::load` 只上传一次这些常量，后续 30 次 invocation 不再产生 host weight traffic。52-slice target 的总 SRAM 为 208 MiB；当前完整 prefill 路径已经跑通 30 次 decoder invocation、final RMSNorm 和 tied LM head。测量 golden 与 resident allocator 约束见 [runtime model-package 文档](../../runtime/docs/model_package.zh-CN.md)。

Prefill 与 token decode 应该分别做 shape-specialized compilation：prefill 调度较大的 M tile 并建立初始 KV cache；decode 调度 M=1（或很小 token batch），读取并扩展持久 KV state。当前端到端编译 decoder stack 是 sequence-length-128 prefill 路径；persistent KV state 和 relocation 支持已经存在，但完整 token-decode executable 尚没有作为已实现路径写入文档。常驻 target 当前使用 2048-token KV profile；8192-token BF16 KV cache 单独就约为 180 MiB，更长 context 需要 paged 或 off-chip KV storage。

### FTLPU Stream IR

`ftlpu-kernel-to-stream` 和 `ftlpu-tensor-to-stream` 在分配绝对周期前停止。运行 `ftlpu-verify-stream` 做结构检查。普通图用 `ftlpu-stream-to-schedule` 继续，或用 `ftlpu-compile --input-stage stream` 重放。原有 `ftlpu-tensor-to-schedule` 内部串联相同两步。

| 表达 | 物理约束 |
|---|---|
| `stream.region`、`stream.write` | 引用 Tensor 分配的端口、scratch 和输出视图。SSA 与 routes 记录生产者、元素区间和驻留或传输关系。 |
| `stream.route`、`stream.mxm` | 显式的端点、方向、SR 和延迟，或带绑定配置的 W8A16 投影。投影端口按两侧激活、结果和权重排列。 |
| `stream.vxm` | 已绑定的向量运算和运算链。保留精度边界、归约顺序和端口。 |
| `stream.sequence`、`stream.step` | 有序的向量读写。视图字段为行偏移、步长、首平面、平面数。写后读顺序包含递推状态。 |

`ConnectedTensorGraph.inc` 导出物理布局和已绑定的输入镜像。`TensorToStream.cpp` 生成 SSA 边及物理路由。连接图 Stream 文件携带输入字节，应按模型数据保管。将该文件单独复制到新目录并保持目标配置一致即可重放。`SchedulePhysicalGraph.cpp` 读取带版本的绑定信息，检查源区间，在输出目录恢复输入文件。`ScheduleStreamRegions.inc` 负责跨区域流水和传输时序。此阶段无需读取 Kernel、Plan 或原始参数文件。

常驻矩阵、FFN、Attention、CSA2 和动态 MoE 统一经过 Stream → Schedule → Command。导出常驻设备 ABI 时指定 `--icu-compression raw-macro`，保持目标和权重策略一致。`DeviceSchedule.cpp` 为各次启动建立时序表，核对目标模板，并在编码前再次检查时序。专家仍由设备动态选择。编译器能识别 packed FP4 页 ABI，因缺少原生 MXM 量化支持会明确拒绝编译。

```sh
ftlpu_opt --input layer.stream.mlir --pipeline ftlpu-stream-to-schedule --target-config target.json --icu-compression raw-macro --output layer.schedule.mlir
ftlpu_opt --input layer.schedule.mlir --pipeline ftlpu-schedule-to-commands --target-config target.json --icu-compression raw-macro --output layer.command.mlir
ftlpu-compile --input layer.command.mlir --input-stage command --target-config target.json --icu-compression raw-macro --output layer.ftlpu
```

### LPU Target Model

`LPUTargetModel` 是编译器侧唯一的硬件参数来源，包含：MEM geometry、每个方向 32 条 stream、64 个 packed selector、12 个 MEM 边界 register column、额外的 SXM-to-MXM column、MXM 维度和吞吐、支持的 endpoint route、register mapping 及 transport latency。Latency 表示从 producer 发射到 consumer 可见，并包含 CModel tick phase；lowering pass 必须查询 target model，不能嵌入补偿 cycle。

#### 历史 MXM 策略与当前约束

下列早期策略参数仅用于阅读旧实验。当前入口以工具帮助为准，MXM 使用 NMX2，VXM 使用 NVX1。

`MxmExecutionStrategyPlanner` 根据 tensor 类型、矩阵尺寸、结果放置要求和 `LPUTargetModel` 能力选择执行策略。对于满足约束的 BF16 activation、INT8 weight projection，planner 会原子地选择 `Int8DequantBF16` 权重输入和 `Block8` compute：Schedule 使用 8 条原始 INT8 weight stream、MXM 本地反量化、16 条分布式 BF16 activation stream，并对每个 32 行输出块发射 4 次 8 行 compute。如果硬件能力、数据类型、对齐、stream 宽度或 accumulator 结果放置的任一条件不满足，planner 会完整回退到 VXM dequant、Direct16 load 和 Vector compute，不会产生硬件不支持的混合策略。

相关 target 参数包括 `mxm_int8_load_streams_per_cycle`、`mxm_block_rows`、`mxm_local_dequant_enabled`、`mxm_block_compute_enabled`、`mxm_local_load_to_compute_latency` 和 `mxm_block_group_interval`。这些参数属于 target ABI schema 7，并参与 compiler/runtime 兼容性哈希。

`mxm_block_compute_enabled` 是硬件能力位。`--mxm-execution auto|legacy|block8` 只表达编译策略：`auto` 仅在 target 和算子都合法时选择 Block8，`legacy` 禁用该优化，`block8` 要求目标支持该能力，但不能在不支持的硬件上凭空开启 Block8。

通用 W8A16 linear projection、FFN 和 Attention projection 都已接入该策略。Attention 的 Q/K/V 与 O projection 使用 MXM 本地 INT8 反量化和 Block8 compute；激活乘激活的 QK、PV 仍使用 Vector compute。projection 的两个 32-column half 分别使用独立 weight buffer，并以 4-cycle Block8 issue 交错执行。wavefront IW 只在上一条 compute 已经消费某一 weight column 后才覆盖该列，因此 dequant/load 可以与 compute 重叠且不会破坏在途 tile。最后一个 partial 使用 MXM accumulator 内建的 BF16 `stream + clear` 路径。Q/K 将 MXM 的 16 条 westbound result stream 写入 MEM staging FIFO，RoPE 再以每 cycle 一个 token 的速度排水，同时下一段 MXM projection 继续运行；RoPE 的 VXM 结果使用 east streams 20..23，避开并行 MXM 的生产流。Query RoPE 直接写入共享 KV head 所在半球，删除原有的 projection 尾部 VXM pass。标准 FTLPU Kernel IR 中的 Q/K projection bias add 会在 MXM 结果舍入为 BF16 后，由两个独立 multiply 列产生乘积，再由 add/subtract 列完成 RoPE 组合；VXM ISA 不提供融合乘加或融合乘减。无 bias 的 V projection 仍可直接写入 distributed16 placement；存在 V bias 时，BF16 MXM 结果先经过 VXM add/bypass chain，再由 VXM 输出写入 distributed16 MEM。PV context 只重排一次成为可复用的 distributed16 O-projection input，O result 保持 distributed16，供后续 residual/RMSNorm 消费。O projection 让两个半球并发执行，singleton output group 在两个权重 buffer 间交替，下一 pair 的权重预取与上一 pair 的结果写回重叠，并把每个 Block8 结果直接写入源半球分片。SmolLM2-135M、seq_len=128 的完整 Attention schedule 从 127,907 cycle 降至 38,215 cycle，减少 70.12%；Q/K/V+RoPE、causal softmax、PV 和 O projection 均通过 CModel 数值基线。32x64x64 projection 在 CModel 上与 BF16 golden 完全一致，Schedule 从 legacy 的 195 cycle 降至 136 cycle。真实 SmolLM2-135M、4096 列 LM-head shard 从 83,136 cycle 降至 44,544 cycle，减少 46.42%，CModel 结果完全一致。

公共 RMSNorm 按形状和精度选择分解。Tensor 绑定输入、权重和临时区，Stream 记录归约、向量数据流及精度边界。固定程序中的归一化随所属设备区域一起生成。新增实现优先使用 planar 布局。

架构探索期间可以通过 JSON 覆盖 target 参数：

```text
ftlpu_opt --target-config compiler/examples/targets/exploration_40_streams.json ...
```

Binary v16 不再只保存 target 名称和 ABI hash，而是携带解析完成的完整硬件配置。每个 CModel 端到端测试都必须显式传入 `--target-config`；runtime 在装载 ICU queue 前，会先验证 binary 中的字段能够重新计算出相同 ABI。CModel 静态库表示物理容量上限，每个 `TspSliceSystem` 在 load 时选择自己的逻辑配置。目前可动态选择 SRAM 有效深度、每半球 1 或 2 个 MXM、MXM weight buffer 数、VXM ALU 数，以及 Block8、本地反量化和传输重叠能力；runtime 会把 executable 的逻辑 MXM queue 映射到物理 queue。

stream 数、tile geometry、矩阵阵列尺寸、传输宽度和固定 latency 等结构/时序参数仍必须与 CModel 精确一致，容量参数必须非零且不超过物理上限。因此 `exploration_40_streams.json` 仍是 compiler 调度回归配置：它可以生成不同的 Schedule IR，但默认 32-stream CModel 会以明确字段错误拒绝其 binary。要执行这类结构探索配置，仍需先实现对应的物理 CModel。

JSON 可以覆盖 `memory`、`streams` 和 `throughput` 三组字段；未指定字段继续使用与默认 CModel 兼容的值。解析后的完整配置会序列化为 module 上的 `ftlpu.target` dictionary，因此每个中间 MLIR 文件都携带可复现后续 lowering 所需的硬件参数。Kernel-to-Tensor、Tensor-to-Stream 和 Stream-to-Schedule 都会从该属性恢复同一份 target model。配置校验会拒绝非正维度、超过方向 stream 容量的功能单元宽度、越界 MEM slice base 和不兼容的 tile geometry。

`exploration_40_streams.json` 是一份回归配置：每个方向使用 40 条 stream，并修改 MXM/VXM latency。通用 W8A16 FFN 必须能 lower 到 Schedule IR，且调度结果应不同于默认 target。若要继续生成并执行非默认 Command/Binary，runtime 和 CModel 也必须使用相同 target ABI；不能把探索配置生成的 binary 静默交给默认硬件执行。

### FTLPU Schedule IR

Schedule IR 是已调度的底层 target IR，包含：

- 显式 cycle number；
- MEM/SXM 队列及 NMX2、NVX1 原生程序
- 显式 NOP 和 repeat 机会；
- `mem_read_weight`、`mem_read_activation`、`mxm_load`、`mxm_compute`、`mem_write` 等 stage-level op；queue command 展开属于 Command lowering。

Schedule dialect 使用 `ftlpu.schedule.mem_read`、`ftlpu.schedule.mxm_load`、`ftlpu.schedule.mxm_compute` 和 `ftlpu.schedule.mem_write`。每个 op 带有 ICU 发射 `cycle` 和 `duration`。Scheduler 会预留每个 MEM slice queue、方向内 stream、选定 MXM unit 的 load/compute queue 及选定 weight buffer。`mxm_load` 和 `mxm_compute` 显式保留两个 id。Producer 与 consumer window 之间计入固定 transport latency，SSA consumer 不能在 producer MEM write 完成之前读取数据。

Attention 不再生成 compound `ftlpu.schedule.attention`。它的硬件程序只包含与其他 workload 共用的 MEM/MXM/VXM/SXM primitive schedule op。通用 `ftlpu.schedule.binding` 保存 runtime 可见的输入、输出和内部常量；`ftlpu.schedule.timeline` 保存六个具名阶段区间，用于检查和可视化。Schedule-to-Command 统一翻译 binding，不再包含 Attention 特判。更细的 projection 与 QK/PV work-wave plan 保留为 compiler analysis 对象，并由 planner 单元测试覆盖，不再复制进可执行 IR。

当前 320x320 int8 GEMM 的 CModel 对齐基线为：weight MEM read 根据 MEM 边界从 cycle 5..8 启动；IW 在 `[18,38)` 运行；`E16` activation MEM Read 在 `[33,353)` 运行；Compute 发射在 `[38,358)`；第一个 MXM result 在 cycle 57 出现；四个 int32 byte-plane MEM write 在 `[59,379)` 运行。20 个物理 tile row 排空期间，output stream 在完整 339-cycle MXM result window 内保持占用。

对于 160x320x640x320 FFN fixture，共享 activation startup 在两个 hidden pass 中都按 CModel 路径分为三个 segment（`E16`、`E30`、`E0`）。正确性优先的 schedule 在 cycle 58/73/77 计算 pass 0，在 318/333/337 计算 pass 1。第一个 MXM result 与 VXM 消费之间有 12 个 stream-register transport cycle。两条 SwiGLU pipeline 分别在 cycle 89 和 349 启动，并在 cycle 110 和 370 向 slice 40/41 写入 160 行 i8 数据。Down weight 在 cycle 538 和 558 装入 buffer 0；两个 MXM 在 cycle 590 从 `E0` 和 `E16` activation stream 开始计算。六级 VXM AddQuant 在 cycle 621 启动，最终 slice-42 result 在 cycle 638 写回。当前 schedule 有意采用串行方式；buffer-1 ping-pong 留作独立性能优化。

### FTLPU Command IR

Command IR 是编译器与运行时之间的边界。 `ftlpu-schedule-to-command` 将原生计算程序编码为 `ftlpu.command.native_mxm_program` (NMX2) 和 `ftlpu.command.native_vxm_program` (NVX1)。输入输出由 `ftlpu.command.binding` 描述。

Plan 根据算子和目标选择原生向量策略，回放时检查输出方式与 BF16 舍入边界。每个 `ftlpu.schedule.native_vxm_frames` 操作描述连续帧。外层每帧占一条 NVX1 命令，帧内 resident repeat 不增加指令数。编译器在任务切分时检查整个重复区间。Linear 的 FP32 累加值先加偏置，再显式转为 BF16，采用最接近偶数舍入。

普通 command 对应 ICU queue 的一条功能指令和可选的单指令 Repeat 或 Repeat2D control。多指令 affine pattern 在 macro 模式下使用自包含的 coarse ICU descriptor 表示，不再使用依赖历史指令的控制命令。320x320 GEMM 生成 16 条 weight MEM command、1 条 activation MEM command、4 条 result MEM command、1 条 IW command 和 1 条 Compute command。VXM command 携带 ALU opcode、带类型的 stream/ALU/immediate operand、cast target、output stream 和 repeat 元数据。Command op 被显式标记为有 side effect，因此 MLIR canonicalization 不会删除硬件工作。

Binary emission 按 queue 对扁平 command stream 分组，并根据绝对 cycle 推导 queue-local NOP，无需重建调度决策。`ftlpu-translate` 将该层序列化为 `.ftlpu` 二进制版本 2。Runtime 在时钟启动前把绑定输入放入 SRAM 并加载全部 ICU queue，随后推进 `TspSliceSystem::tick()` 并还原绑定输出。320x320 回归将全部 102,400 个 int32 result 与 CPU GEMM 比较。

### 测试产物

编译器测试按照测试名称分别保存生成的 IR：

```text
build-ftlpu-vs2026/compiler/ftlpu_lower/<测试名>/
```

完整 FFN lowering 测试保留每个可见边界：`ffn.kernel.mlir`、`ffn.tensor.mlir`、`ffn.stream.mlir`、`ffn.schedule.mlir` 和 `ffn.commands.mlir`。Runtime 测试使用另一个目录并额外生成 `ffn.ftlpu`，因此并行或重复运行测试不会覆盖其他测试的产物。

## IREE 的作用

IREE 展示了成熟的 MLIR 编译器工程模式：

- 前端 import 边界；
- Flow dispatch formation；
- Stream 风格调度和资源建模；
- pass pipeline 组织；
- 树外 target/backend 插件结构。

仓库可以保留使用 IREE 的参考路径测试：

```text
ONNX -> IREE importer -> IREE Flow IR
```

这些测试用于对比和 sanity check。主后端路径应为：

```text
FTLPU kernel IR -> FTLPU tensor IR -> FTLPU stream IR
          -> FTLPU schedule IR -> FTLPU command IR
```

## 近期里程碑

1. 保留 ONNX 到 IREE Flow 测试作为参考覆盖。
2. 增加 matmul 和 elementwise op 的 FTLPU Kernel IR fixture 测试。
3. 定义文本形式的 `ftlpu.kernel`、`ftlpu.tensor` 和 `ftlpu.stream` 示例。
4. 将 FTLPU Kernel IR matmul lower 到 MXM kernel、MEM allocation 和显式 stream。
5. 将 FTLPU Kernel FFN SwiGLU lower 到 CModel 对齐的 schedule。
6. 将 FTLPU stream/schedule program lower 到 `.ftlpu`。
