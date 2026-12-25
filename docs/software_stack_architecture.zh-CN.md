# FTLPU 软件栈架构与迁移决策

2026-12-24 · 评审稿 v1.1 · 适用 SOFTWARE、CMODEL 及与 VMODEL 的接口

**模型开发从模型源码和输入开始，Kernel IR 是编译器内部交接点。** 新增模型优先复用统一导入器和公共算子。新增硬件主要改目标描述和原生实现。第 1、5、6 节保留 12 月 22 日的历史快照和迁移提案，当前入口及验证范围以下文为准。

### 当前默认入口

整模型使用原始配置、权重和输入。子图使用对应 PyTorch 模块，注明截取边界、输入来源、精度和状态。命令行走 [export_hf.py](../tools/export_hf.py)，Python 调用 `ftlpu_frontend.export_model`。两者共用 [FX/ATen 导入器](../compiler/tools/ftlpu_frontend/importer.py)。模型、输入和结果的归属见 [统一导入说明](../compiler/FRONTENDS.zh-CN.md)。

```text
模型 / nn.Module + 输入和状态
  → torch.export → ExportedProgram（FX 图、ATen 算子）← 可信 PT2 重放
  → import_exported_program → Kernel IR + 绑定
  → Plan → Tensor → Stream → Schedule → Command / ICU
  → ModelSession → CModel → 输出、状态、实际流水
```

| 入口或阶段 | 能证明的范围 | 失败时保留 |
|---|---|---|
| 原模型或子模块捕获 | 指定输入下的模型语义、导出签名和归档重放 | 版本、输入、权重来源和首个捕获错误 |
| 可信 PT2 或 ExportedProgram | 已捕获图的导入、绑定、Kernel 校验 | FX 节点、ATen 重载、形状、精度、导入诊断 |
| Kernel 及之后的独立入口 | 后端编译、计划与重放一致性 | 首处分歧、目标配置、程序和物理输入 |
| 设备执行 | 该边界的数值、状态与双窗口性能 | 实际 ICU、流水、原生参考与框架参考的差异 |

从中间阶段复现时，记录原始导出包和起点。手写图保留为后端测试。某一级失败时停止该条验收，不用另一条路径补记成功。

**12 月 24 日核验。** SOFTWARE `18902af`、CMODEL `d188800`。结构拆分 `ed4a383` 已在主线。第 5 节的两处历史问题已用原有触发条件复核。两个工具默认导出的 Plan 相同，显式缺失清单均被拒绝。BF16 Linear 带偏置及其舍入边界已通过 MAX FIFO 设备仿真。详见 [前端到设备的回归脚本](../compiler/tests/frontend_sdpa_replay_test.py) 和本机 `out/model-regression/front-entry-20261224/`。

**H3 FFN 已切到统一入口。** [第 0 层回归](../compiler/tests/frontend_h3_ffn_test.py) 从官方 BF16 权重和显式分块 W8 的 PyTorch 模块开始。公共导入器识别封闭的反量化和静态 `chunk/getitem`，原始 Up、Gate 次序由 FX 使用关系决定。物理分块、分页、融合和时序留给 C++。同一套目标参数用于导出 Plan、独立编译和重放。S320 完整宽度下，旧 Kernel 与新入口同配置重编的 219 份物理输入、两组共 2,295 个尺度和排程已核对。二进制保留各自的绑定与时间线名称。设备数据按实跑范围单列。

**分块 W8 的两种数值契约共用一个前端。** 连续量化与独立 Up、Gate 量化分别保留原始尺度网格。直接 Sigmoid 由 PyTorch 计算表达式识别。[公共策略选择](../compiler/src/Dialect/Kernel/Transforms/GatedProjectionStrategy.inc) 校验投影和门控的生产消费关系、硬件端口和分页能力，再把同一份列流选择传给区域划分。分块、资源分配和发令继续使用公共实现。标准配置不自动改变数值策略，独立基线见[分块 W8 说明](../compiler/FRONTENDS.zh-CN.md#分块-w8-和门控子图)。

**阶段交接已有独立回归。** 两种宽度都从可信 PT2 恢复样例，按输入树绑定，核对模块和归档产生的 Plan。随后在独立进程依次执行 Plan → Tensor、Tensor → Stream、Stream → Schedule 和 Schedule → 设备包。核对全部物理输入、任务清单、程序与模型包。两档实测路径均记录 `ffn_subgraphs=0`，走通了连接图的公共路径。当前证据只覆盖这两种形状和 MAX FIFO，不能据此删除其他 FFN 实现。见 [分阶段测试](../compiler/tests/frontend_stage_replay_test.py) 和 [H3 前端验收记录](../model_status/reviews/h3-frontend-20261224.md)。

### 一页决策

1. **对模型开发者提供统一前端。** 模型和示例输入进入统一捕获与导入流程。前端交付带精度和状态签名的 Kernel。直接编译、分步编译、重放共用策略入口。同样的逻辑语义允许按目标选不同物理实现。
2. **对应用开发者提供一个执行边界。** 离线生成模型包，在线通过会话绑定输入与状态，提交并取回结果。应用无需知道页序、片号、SR 方向或仿真器对象。
3. **对后端开发者固定两类决定。** 图规划选择数据流和算法。资源规划与流水调度共同证明具体映射可执行。局部原生实现提供需求及合法时序，统一调度决定跨区域先后。
4. **对发布设置一条证据链。** 同一份包在指定的设备能力、输入和 runner 上产生可追溯的输出与性能。软件优化和实验硬件分开验收。

## 1　历史快照与基线（12 月 22 日）

| 快照 | 已核实的内容 | 集成决策 |
|---|---|---|
| 远端 SOFTWARE `b00a1ee`、CMODEL `09374a5` | 两个 main 通过只读远端查询核对。常规路径使用 MEM/SXM raw Macro、MXM NMX2、VXM NVX1 | 将这对提交作为本次发布比较起点。保留真实目标、构建选项和输入指纹 |
| 工作区主目录 `568106a` | 比远端少 51 个提交，另有已暂存、未暂存和未跟踪内容 | 将本机证据与远端源码分开。不得整目录覆盖或据此直接发布 |
| 本地独立提交 `ed4a383` | 从 `b00a1ee` 拆出连接图策略、规划、绑定与资源日历。主调度入口从 14,859 行缩至 272 行，代码还分布在多个实现片段 | 首个集成候选，先复验，再吸收后续增量。行数只描述拆分规模 |
| `bound-stage-20261221` 工作树 | 按实际文件内容比较，含未跟踪文件、归一化换行后，compiler 对 `ed4a383` 有 11 个文件差异，含物理资源规划器和 FIFO 捕获 | 用文件差异审核。不要把整组历史补丁在已拆分代码上重复应用 |
| 列程序实验分支 SOFTWARE `7396558`、CMODEL `ab87f22` | 继承结构提交，含 NVX2、实验调度和目标能力。与上述 11 个文件重合的是 `ConnectedGraphLink.cpp`、`GraphRegionPlacement.inc` | 先集成通用结构。按独立能力位、构建目录、程序和证据维护实验。两处重合按函数核对 |

### 现有执行路径

```text
模型脚本 / torch.export / HF / graph.json / 直接 Kernel
                       ↓
              Kernel 语义与输入绑定 ← TTIR 候选
                       ↓
          入口工具与 PlanPasses 选择路径
       ┌───────────────┼──────────────────┐
   连接图分块和交接    本地/驻留任务       部分专用任务
   全图绑定及链接      绑定 → Stream       直接原生发射
   局部原生排程        → Schedule          入口受限
       └───────────────┴──────────────────┘
           Command 或经校验的原生设备镜像
                       ↓
    设备程序 .ftlpu / 模型包 .ftlpum → ModelSession
                       ↓
    地址绑定、分页及最终链接 → CModel → 输出和状态
                       ↓
     实际 ICU / pipeline / 参考结果 → 档案与本机看板
```

**结构性问题主要在交界处。** 模型构图散在工具和测试中，入口对相同参数的处理会分叉。Plan 已能表达不少选择，仍有局部布局和资源决定在发令前后补做。运行时还承担部分硬件链接和模拟器访问。单次成功难以说明换入口、换配置或独立重放能否复现。

| 可复核现象 | 直接风险 | 依据 |
|---|---|---|
| 两个 Linear 构图器在 bias 之前分别产生 BF16 和 FP32 | 相同模型换入口可能改变数值 | `compiler/tools/ftlpu_frontend/torch_export.py`、`kernel_ir.py` 与 `ftlpu_frontend/aten.py`，见第 5 节 |
| 指定缺失的候选清单，两个 Kernel→Plan 入口一个通过、一个拒绝 | 重放时无法知道是否真的执行了候选选择 | `compiler/tools/ftlpu_opt.cpp` 的独立 Plan 早返回，`ftlpu_compile.cpp` 的 emit_plan 分支 |
| `usesLocalPlan` 选择 native 或 connected，部分绑定后任务只能经原生发射 | 文档中的单一路径不能覆盖所有入口 | `compiler/src/Dialect/Plan/Transforms/PlanPasses.cpp`、`compiler/tools/ftlpu_opt.cpp` 的 bound_native_tensor 分支 |
| 同进程可复用资源证明，独立 Tensor v1 首先覆盖输出分配，私有暂存、其余端口和页租约仍需重建核验 | 后续模块可能重复选择，或者忽略旧决定 | 结构工作树 `compiler/docs/bound_tensor_handoff.zh-CN.md`、`BoundMemoryPlan.hpp` |
| 运行时直接依赖 CModel，存在模拟器 SRAM 复制及主机 embedding、LM head 等分支 | 单看 host_operations 计数不能证明整个模型都在设备执行 | `runtime/src/runtime/model_session.cpp` 的 execute_invocation、run，`cmodel_runtime.cpp` 的 DeviceCopy 相关实现。具体用例需查实际路径 |

## 2　目标结构和责任边界

**主干保留六级 IR。** Kernel 定义算什么，Plan 记录选择，Tensor 固定物理位置，Stream 说明如何传输，Schedule 固定发令时序，Command 编码。原生任务可直接生成等价的受验证结果，必须提供相同的资源与追溯信息，无需为了形式统一再造一套 IR。

```text
模型适配  原模型 · 权重 · 输入 · 形状 · 持久状态 · 参考
                      ↓
           torch.export → 统一 FX/ATen 导入
                      ↓
             Kernel IR + 逻辑输入绑定
                      ↓
        算子语义、形状推导、图匹配 ← 可选 TTIR 候选
                      ↓
    公共 Lowering   MatMul / Vector / Reduce / Layout
                      ↓
    Symbolic Plan   分块、布局、数据流、融合、搬运候选
                      ↓                        ↑
    资源规划        按活期分配、绑定页和端口 ────┤ 仅新规划能重试
                      ↓                        │
    Physical Tensor → Stream 路由与传输要求     │
                      ↓                        │
    流水调度        生成原生时序需求、统一日历放置 ┘ 冲突与代价
                      ↓
    Verified Schedule → Native Emitter → Command / ICU
                      ↓
    设备程序 .ftlpu → 模型包 .ftlpum
                      ↓
    Session → 最终链接 → 设备执行接口 → CModel / 后续板卡
                      ↓
    输出、状态、已执行 ICU、实际流水 → 验收 → 成本校准

    贯穿各层的目标契约    几何、能力、编码、时序、容量、ABI
    贯穿各层的追溯链      逻辑值 → tile → binding → task → 实际发令
```

| 层与代码归属 | 输入和唯一决定 | 给下一层的输出 | 不在该层做的事 |
|---|---|---|---|
| 模型与导入 · `compiler/tools/ftlpu_frontend`、模型适配器 | 权重、模型配置、输入样例、状态读写、参考。把两版导入归档规整为同一逻辑语义 | Kernel SSA、逻辑参数表、量化块与尺度对应、状态签名 | Python 不选物理片、分页、发令或周期 |
| 语义与图匹配 · Kernel IR / Analysis | 推导形状、数据类型、舍入和副作用。识别 FFN、Attention、MoE、归一化与残差组合 | 合法算子与融合候选、禁止跨越的精度及状态边界 | 不预定具体 bank、SR、发令拍 |
| 公共算子 Lowering · Kernel / Plan | 将语义分解为矩阵、逐元素、归约、视图及数据移动需求。TTIR 只提供候选 | 可行实现、分块范围、端口和时延要求 | 不用模型名、测试名或权重值选择物理实现 |
| 图规划 · Plan | 选择组合、tile、生命周期关系、页切分、直接读或显式搬运，记录原因及可替换方案 | Symbolic Plan，包含生产者与消费者共同认可的边 | 不提前锁死物理地址，不让各消费者独立猜布局 |
| 资源规划 · Tensor / Analysis | 按目标与活期分配 MEM、端口、临时区、页槽和路由候选，验证物理别名 | 已绑定 Tensor、实际占用范围、选择记录或可诊断的冲突 | 不把逻辑阶段序号当作设备周期 |
| 路由和流水 · Stream / Schedule | 明确端点与方向，组合局部时序，校验 MEM、SR、ICU、FU、页停点、排空、指令容量 | 可验证的发令顺序、窗口与资源占用，失败返回限制原因 | 不重分配已绑定地址，不把预计页就绪当成实际完成 |
| 发射与打包 · Command / Target | 按已验证布局和时刻编码，合法切任务，核对 ABI | `.ftlpu` 程序及绑定、重定位与分页信息，`.ftlpum` 汇集权重、程序、调用与状态 | 不再融合、改精度或改写调度策略 |
| 运行时 · Session / Link / Device | 管会话状态，在许可范围内绑定实际地址、事件、传输和屏障，按完成事件推进 | 最终执行镜像、输出、状态和真实周期 | 不重新决定算子布局。正式设备路径拒绝隐式主机计算与中途替算 |
| 验收 · `compiler/tests`、`runtime/tests`、`tools/model_status` | 固定输入与参考，校验数值、状态、实际命令和两种时间窗 | 版本化用例记录、流水、失败归因和回归范围 | 不把静态编译、同包历史实测和本版实跑混记 |

**FIFO 的归属。** 模型声明 transpose、reshape、slice 等语义。Layout lowering 提出普通 planar 视图、直读或转置需求。Stream 在目标允许时选 FIFO 路由，Schedule 校验相位、末拍和完整排空。FIFO 是本轮支持的物理实现。LPU32 默认配置含 MEM-buffered，须显式确认生效的 FIFO 配置。两类硬件结果分列。

**目标契约的归属。** 保留 CMODEL 的目标 JSON、生成头和公共编解码定义。SOFTWARE 的 `LPUTargetModel` 读取相同事实并给出代价。CModel 独立执行和校验，VMODEL 用于核对真实硬件能力。调度策略留在编译器。目标指纹应覆盖生效的 SXM 类型、指令族、拓扑、时序、端口及编译开关，仅比较 JSON 文件名不够。

### 源码归属和依赖方向

沿用当前仓库。以下是模块归属建议，括号内为待分离的职责。先通过接口和构建依赖形成边界，再考虑物理迁移。

```text
FTLPU-SOFTWARE/
  compiler/tools/ftlpu_frontend/     导入、版本兼容、模型适配
  compiler/tools/                    薄驱动，共用编译流程
  compiler/src/Dialect/
    Kernel/                          语义、图匹配、公共算子分解
    Plan/                            候选、策略、分块、交接和重放
    Tensor/                          物理绑定和生命周期
    Stream/                          传输端点、方向和路由
    Schedule/                        资源占用、流水、队列与合法性
    Command/                         原生指令物化与验证
  compiler/src/Analysis/             通用内存、资源日历和冲突分析
  compiler/src/Target/、native/      目标几何、原生时序要求及编码
  runtime/include/、runtime/src/     包格式、会话、最终链接、设备适配
  compiler/tests/、runtime/tests/    独立参考、分层回归、负例
  model_status/、tools/              用例、证据索引、回归与流水查看
FTLPU-CMODEL/                        共享硬件定义、指令语义、逐拍执行
FTLPU-VMODEL/                        RTL、接口及边界验证
```

三条可通过构建检查的约束如下。

- H3 FFN 的模型构图统一经 PyTorch 导入器。`minimax_h3_fl2va_ffn_test.py` 仅保留归档重评和参考函数，`h3_independent_w8.py` 只生成 CPU 参考，`h3_vxm_column_test.py` 只检查已有排程和重放拒例。
- 公共资源算法只读目标参数和类型化请求，不读模型名、测试路径、环境变量和 MLIR 文本。保留 `FifoCaptureAnalysis.inc` 收集事实、`FifoCapturePlanner.hpp` 作决定、`PlanarFifoTranspose.inc` 发令的分工。
- 公共包读取和会话调用层最终应能独立于 MLIR 与具体模拟器编译。当前 `model_session.hpp` 构造函数仍直接接收 `TspSliceSystem` 或 `C2cDmaSystem`。迁移时保留旧构造入口，内部转接设备实现。

## 3　必须先固定的接口

以下字段是逻辑契约，优先复用现有 dialect 属性、记录和校验器。新增持久字段须版本化。第一阶段不要求改二进制格式。

| 交接 | 必须能回答的问题 | 失败处理 |
|---|---|---|
| 模型 → Kernel | 值 ID、形状、实际有效区、存储与累加类型、量化块、归约顺序、舍入点、输入和状态的读写关系是什么 | 未表达的语义或状态副作用在入口拒绝，保留原归档语义 |
| Kernel → Plan | 同一目标、输入绑定、策略、TTIR 清单及调优表会选择哪条实现，为什么 | 显式文件不存在或无效立即拒绝。合法可选候选未命中才允许退回公共 lowering，并记录原因 |
| Plan 边 → Tensor | 哪个结果的哪段给哪个操作数，逻辑范围、有效列、尾行、分片、步长、方向、别名、末读者和共享条件是什么 | 生产者与所有读者共用同一边描述。直接读无法证明时仅在新规划中选择显式搬运 |
| Tensor → Stream / Schedule | 实际片、bank、行、预留和扩容、端口排他、临时区、页槽、所有读者活期和所需 SR 是否一致 | 独立重放校验既有绑定。未知版本、漏项、重排、碰撞或错配拒绝，禁止悄悄另选地址 |
| Schedule → Command | 每次发送的资源、方向、占用、传播、延迟写、补充和排空区间，任务切点与镜像是否装得下 | 先证明后发令。同一 ICU 队列禁止交错。未建模访问保留屏障，无合法保守路径则失败 |
| 编译包 → 运行时 | 目标是否兼容，哪些页允许提前、最早在哪启动、何时消费与释放，是否有合法串行停点 | 链接器只可在证明范围内选择具体动作。页未就绪须等待，无许可不得跨屏障 |
| 设备 → 验收 | 最终实际执行了哪份镜像，读写了什么状态，哪些周期在计算、等页、搬运和回读 | 输出、状态、流水或实际 ICU 缺失时按已覆盖范围标记，禁止升级成整层或整模型通过 |

### 资源统一的实现方式

空间分配与时间排程共享资源身份和占用规则，分别保留两个求解步骤。分配器按逻辑活期验证地址与别名。时序规划器按实际发令和传播区间验证同片跨 bank 端口、行依赖、SR 正反向、ICU 队列、MXM/VXM/SXM 以及 C2C 页租约。运行时还要核对真实到达、消费和排空事件。**逻辑活期、静态周期、动态设备周期分开记录。**

新规划可以依据结构化冲突更换候选，记录失败资源、时间区间、相关 tile 和已试策略，禁止重复同一失败状态。保存的 Plan 固定已有策略和边，允许绑定尚未选择的物理位置。已绑定 Tensor 固定已记录的位置和路由。无版本旧文件沿用旧校验，不能声称已具备新字段的证明能力。

### 运行时的实现方式

保留 `ModelSession` 对外入口和已有包。向内依次分离会话与状态、设备程序链接、设备提交三个责任。设备接口提供能力查询、上传下载、镜像装载、启动、完成与排空、计数器。先用 CModel 实现，板卡后端待接入。硬件模型不加入 FFN、Attention 或模型状态计算。

会话持有 invocation 之间的状态，编译器管理单次任务的片上临时值。模型包需要提供状态的类型、最大容量、初始值、读写范围、原址覆盖许可及重置语义。只有在设备完成且更新可见后，下一次调用才能消费该版本。失败时把本次受影响的状态标为不可继续使用，不能把半写入的 KV 当作成功结果。无状态的 H3 FFN 不承担这部分验收。

验收区分预装程序、经 DDR 的程序冷启动以及任务切换。现有 `ModelSession` 通常调 `load`，`load_timed` 才通过 ProgramLoader 计程序装载。即使有权重页和输入装载计时，也须单列程序装载模式。记录最终链接后镜像与所有启动块。主机参考、调试复制、正式设备执行分开统计。

## 4　FFN 先行，按实际调用收敛

保留子图匹配、融合候选和跨算子数据流。公共后端掌握布局、页、端口和周期。**一个 FFN 可以形成一个规划区域，也可以包含许多 tile 和任务。** 不能要求它永远拆成五次独立算子调用，也不能要求所有形状都进入一个专用调度器。

| 图型 | 现有入口 | 应保留的能力 | 收敛方法 |
|---|---|---|---|
| 独立 Gate / Up / Down | `FfnGraph.cpp`、`ResidentMatmulPlan.cpp`、`BindResidentMatmuls.cpp` | 相同输入、激活后单次窄化、双侧复用与跨页依赖 | 把 gate/up/down 作为角色，生成公共投影与向量的边、成本和约束。保留旧 Plan 的读取与重放 |
| Stream 原语的 W8A16 FFN | `StreamToSchedule.cpp` 调用 `collectPrimitiveFfnSchedulePlans` 和 `lowerFfnSchedule` | 旧图语义、权重布局和支持形状 | 对有实际调用的形状做双路径差分测试。暂保留原入口和拒绝条件 |
| H3 打包 W1 → 门控 → W2 | 连接图、`ProjectionGraphLowering.inc`、向量和 FIFO 路径 | 共享投影、有效列、分块尺度、完整 K 归并顺序及两个 BF16 舍入点 | 移出依赖测试脚本的公共构图。将跨算子重叠约束交给公共资源规划和时序检查 |

本机 H3 S320 FFN 的 `lowering_path.json` 记录 `ffn_subgraphs=0`。其 731 个节点中无 `native_ffn=true`，W1、W2 使用 `projection_k_pages`。这只能证明该图没有选中上述专用 FFN 路径。连接图里仍有门控分带、投影和激活的协同逻辑。删除旧实现前还要核查不同入口、形状、权重格式、命令行选项和历史 Plan。

第二个贯通用例选 H3 第 0 个 DiT Block。先取得同一输入来源的条件调制、归一化、Attention、门控残差与 FFN 联合 Kernel 以及各边界参考。当前两段各自读原始 hidden，不能直接拼接成绩。其后用 Qwen4 和 DeepSeek 的双档有状态用例验状态交接，至少覆盖一次写入、后续消费及重置。

## 5　历史证据（12 月 22 日）

### 两个入口反例

1. **候选文件被静默忽略。** 用结构工作树的同一套 MAX FIFO 工具，对 `compiler/examples/iree_frontend/simple_kernel.mlir` 生成 Plan。无清单时两份 Plan 的 SHA256 均以 `3920cfaa1b26` 开头。给定相同的不存在的 `--triton-kernels` 文件后，`ftlpu_opt --pipeline ftlpu-kernel-to-plan` 仍返回 0 并产出同一 Plan，`ftlpu-compile --emit-plan` 返回 1 且没有 Plan。复现限此构建和输入。这个反例足以要求共用参数校验及候选选择步骤。
2. **带 bias 的 Linear。** 实际调用两套构图器生成 BF16 [1,32] × [32,32] 的投影和 [32] 偏置，确认中间类型分别为 BF16、FP32。用可精确表示的两项构造点积 `1 + 2^-8`，偏置为 `2^-8`，其余项为零。按 BF16 就近偶数舍入，先窄化再加得到 1，先加再窄化得到 1.0078125。此处验证了 IR 和数学边界，没有跑设备。应保留两种显式语义，按原模型和参考选择。未经确认不改默认精度。

本轮命令与产物在本机 `out/stack-review-20261222/`。其中 `driver/driver.json` 记录编译命令、工具和 Plan 摘要，`bias.json` 记录两段 IR，`catalog.json` 记录看板统计。以下命令使用已有工具和目标，输出目录需是新的目录，缺失清单是有意设计的拒绝用例。

```powershell
$src = 'compiler/examples/iree_frontend/simple_kernel.mlir'
$common = @('--input', $src, '--target-config', $target, '--icu-compression', 'raw-macro', '--mxm-execution', 'ws', '--sxm-architecture', 'fifo')
$bad = @('--triton-kernels', "$fresh/missing-manifest.json")
& $opt --pipeline ftlpu-kernel-to-plan @common --output "$fresh/opt.mlir"
& $compiler --input-stage kernel --emit-plan @common --output "$fresh/compile.mlir"
& $opt --pipeline ftlpu-kernel-to-plan @common @bad --output "$fresh/opt-bad.mlir"
& $compiler --input-stage kernel --emit-plan @common @bad --output "$fresh/compile-bad.mlir"
```

### H3 性能对照的适用范围

以下摘自既有 CModel 记录。第 0 层完整 FFN，S320，输入输出 BF16 [320,5376]，W1 分块 W8 [5376,28672]，门控宽 14336，W2 分块 W8 [14336,5376]，无持久状态。表中每对数值均为含外存 / 净窗口，按 4 颗 MXM 和 16 个 VXM 算术槽位计，逻辑计算量 73,987,522,560 MAC。原生参考比对 1,720,320 项逐位一致。未在本轮重跑整图。

| 配置与来源 | 周期 | MXM | VXM | 有效 MAC | 初装 / 纯等页 / 回读 |
|---|---:|---:|---:|---:|---:|
| MAX FIFO NVX1 结构重构同包历史实测 | 659,508 / 535,601 | 27.84% / 34.28% | 2.34% / 2.88% | 27.39% / 33.73% | 13,189 / 110,718 / 14,690 |
| 同硬件共帧候选，独立工作树 | 654,770 / 530,863 | 28.04% / 34.59% | 2.43% / 2.99% | 27.59% / 34.03% | 13,189 / 110,718 / 14,690 |
| 实验 NVX2，II=8 分批装载 | 429,273 / 375,385 | 42.77% / 48.91% | 3.38% / 3.87% | 42.08% / 48.12% | 15,593 / 38,295 / 15,580 |
| 实验 NVX2，II=1 加本侧直读 | 366,834 / 290,419 | 50.05% / 63.22% | 3.96% / 5.00% | 49.24% / 62.20% | 15,593 / 60,822 / 14,320 |

总窗从首输入装载到末输出就绪。净窗取实际调用区间并集，仅扣明确的外存等页且 MXM、VXM 同时无有效算术的周期。诊断回读另计。原硬件两行相差 4,738 拍。实验两行相差 62,439 拍，包含硬件与软件变化，不可折算成正式硬件纯软件收益。实验设备包对应 SOFTWARE `249d8a7` 和 CMODEL `ab87f22` 的记录，VMODEL `036af86` 仅有局部验证。

一个直接影响策略选择的例子是实验记录中的独立 SR 版本。MXM Compute 并集减少 7,040 拍，但含外存从 421,159 增至 427,116 拍。因此策略排序先检查语义和硬件可行性，再比较端到端关键路径，拆出纯等页、搬运、补充和排空。不要把可重叠开销直接累加，也不要按峰值利用率单独排序。成本预测与实测偏差应能追溯到具体 tile 和页。

本机依据为 `model_status/reviews/h3-structure-20261221.md`、`model_status/reviews/h3-vxm-ii1-ffn_s320.md`、`out/model-regression/bound-stage-20261221/fifo-verification.json` 和 `tmp/bound-stage/fifo/FFN/`。共帧和实验记录来自本机，其他工作树可能没有对应文件。历史流水和已执行 ICU 的路径以各用例原始记录为准。

### 覆盖与发布

本轮执行 `python -B tools/model_status/status.py validate` 和 `build --out <同盘新目录>`。两版均通过结构校验，主线快照 176 份档案，E 盘本地工作区 186 份。统一测试矩阵均为 Qwen4 19×2、DS 30×2、H3 12×1，共 61 个场景和 110 个适用配置。现有统一脚本能接 8 项，其余 102 项未接入。本机 8 项为 5 个历史通过、3 个旧失败，均待当前版本复核。独立工作树缺少本机执行证据，8 项显示未检查。不能用这些数字计算全项目通过率。

按 L0 硬件契约、L1 算子、L2 子图、L3 完整层、L4 整模型记录。以既有 case 相对路径为键，附 SOFTWARE、CMODEL、目标与构建、输入与参考、Kernel、Plan、程序、runner 的版本和摘要。编译、重放、实跑、历史复用、实验硬件分列。设备验收核对实际 ICU、流水、主机路径、数值与持久状态。Git 共享小型证据和复现命令。流水 CSV 只在本机存在时显示。

## 6　原迁移提案与准出条件（12 月 22 日）

工作量是规划估计，按熟悉代码的一人开发和已有工具估算，不含大图仿真排队。各阶段独立提交、独立回退。未确认硬件或精度变更不进入本轮范围。

| 顺序和责任 | 当前问题与动作 | 收益 | 实施与维护成本 | 风险、回退及验收 |
|---|---|---|---|---|
| P0.1 集成维护 | 多份基线重叠。在干净分支复验 `ed4a383`，随后按 11 文件差异拆资源、FIFO 增量 | 团队回到同一可复现起点 | 1–2 人日。以后每批保存工具及产物摘要 | 防止误带实验能力。逐批回退。两档构建，H3 五图和已有双档用例等价，旧 Tensor 可读、非法绑定拒绝 |
| P0.2 编译入口 | 两个入口候选选择不同。共用 C++ 参数归一、候选选择和 Plan 生成。前端另锁定两种偏置语义 | 同一 Kernel 换入口可复现 | 2–3 人日。维护一组入口差分测试 | 默认值漂移。先保留旧选项映射。无清单、命中、合法未命中、清单缺失、损坏和目标不匹配逐一核验 |
| P0.3 数据与资源 | 输出之外的证明仍分散。先补临时区、页和端口的重放，再迁移 `placePanelsInReduction` 这类局部提前 | 错误能定位到同一条数据边和资源 | 首条链 3–5 人日。维护共享校验器与版本读法 | 过度保守导致退化。保留合法串行路径。篡改地址、活期、SR 方向、页释放、ICU 间隔各一项必须被拒，旧合法图不变 |
| P0.4 运行与验收 | 会话直连模拟器，分项证据孤立。先接入一个 H3 FFN 及两档有状态哨兵，审计最终链接与传输 | 可区分编译、装载、设备和测量问题 | 首批 2–4 人日。后续新增用例登记同一套字段 | 禁止把主机补算计入通过。核正式程序、状态、输入、回读及两窗，缺证明确列出 |
| P1.1 策略与旧路径 | FFN 有多套实现。先列调用者、形状、硬件和旧 Plan 依赖，再迁成本选择和同形实现 | 统一策略并减少维护分支 | 每族 3–5 人日。维护成本样本和调用清单 | 隐藏入口退化。保留显式适配器，待无有效调用、替代路径及负例齐全再删 |
| P1.2 模型接入 | 构图器依赖测试，H3 整层未连通。抽取共享构图，取得同源联合 Kernel | 新模型只补缺失语义、输入及状态 | 首个适配器 2–4 人日。整层代价依赖输入和参考 | 形状相同但来源不同。联合图用同一状态链逐段比对，未跑完整层继续标 L2 |

### 首七天只验证一个判断

**同一个 H3 FFN 在结构收敛后，能否通过两种编译入口和独立阶段重放，产出一致且可追溯的设备程序。** 这次以兼容性为目标，暂不同时引入新优化。

- 第 1 天固定两仓版本、目标、编译选项、工具、219 份物理输入及输出摘要，记录适用的对照包。区分旧主线、结构候选和实验分支。
- 第 2–3 天复验结构提交及资源、FIFO 两个增量，先用小 Kernel 复现清单分歧并统一处理。沿用 `triton_native_device_test`、`macro_domain_lowering_test`、`native_compute_image_test`、`program_load_runtime_test`。
- 第 4–5 天复用 `connected_tensor_handoff_test.py`。从 Kernel 直编、另存 Plan 再绑定、独立 Tensor 重放三路比对。先跑 S319/320/321 裁剪及 13 个既有篡改拒例，再检查 S320 全 FFN。MAX Attention 与两档已有回归只作兼容检查。
- 第 6–7 天在同配置 runner 实跑一次 S320 完整 FFN，留存链接后 ICU、流水、数值与双窗口。将这条 L2 用例接回统一回归。超时标为待实跑，不能用旧包成绩代填。

准出要求为等价输入的计划决策相同，固定配置下任务、程序和物理输入一致，非法显式输入一致拒绝，零主机替算，1,720,320 项对原生顺序参考逐位一致。若时延变化，先解释首个差异，再决定是否接受。任一不满足时回到最近通过批次，保留失败证据。

后续维护以 [前端支持范围](../compiler/FRONTENDS.zh-CN.md)、[编译器 IR 说明](../compiler/docs/compiler_architecture.zh-CN.md)、[测试计划](../model_status/test_plan.json)、[协作与证据约定](../model_status/README.md) 为入口。旧 [软件栈开发规范](software_stack_spec.zh-CN.md) 保留历史背景。
