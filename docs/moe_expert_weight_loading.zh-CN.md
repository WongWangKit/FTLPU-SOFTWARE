# 设备端专家权重间接加载

第二部分在 ExpertTaskController 后接单个 ExpertWeightLoader。任务的专家编号由 RCU 产生；加载器在设备时钟内查表、提交真实 DDR DMA/C2C RX/MEM Write，全部权重写入后发布带完整任务身份的 WEIGHT_READY。CPU 只配置、装载和初始化数据，不逐任务选择地址或确认完成。

## 配置和编码

不增加可执行 ISA 指令。Routing 描述符增加 WeightTable 配置记录（类型 5，不能编码成指令），Routing 能力为 v3，容器继续为 v41。SELECT/PLAN/ADDR/DISPATCH 的编码不变；v1/v2 程序没有权重表时保持原行为。

每个程序只有一张表、一个工作集。配置记录包含 workset_id、experts、segments、word_count 和小端 u32 数据。每专家两字：first_segment、segment_count；每段八字：DDR 地址低/高 32 位、vector_count、hemisphere、slice、bank、base_row、fabric_stream。搬运单位为原生 32 B 物理向量，DDR 和 SRAM 都连续步进；不隐式转换权重布局。

全局最多 1024 个专家、256 个物理段；与其余 Routing 描述符共同受现有 4096 个 u32 容量约束。每个专家必须引用非空合法段集合，同一专家的目标段不能重叠；不同专家允许复用同一缓冲。

表位于既有有限 Routing 描述符 RAM，而非数据 SRAM。通过现有 ProgramLoader 描述符映像提交，不增加数据 SRAM 读端口或新的装载通路。运行时只有一个表读请求和一个返回槽，逐周期读取一个 u32；条目和段扫描均计入 table_reads。不会一次性遍历主机描述符数组来选择和搬运专家。

```cpp
RoutingProgramBuilder b(program);
// 配置 SELECT、PLAN、地址模板及 DISPATCH。
b.weight_table(workset_id, entries, segments); // 配置记录，不发射指令
```

## 执行与同步

```text
INPUT_READY
 → 查专家表项
 → 扫描并保留该专家所需 bank
 → 逐段读取、配置 RX、提交 DMA
 → RX 通知逐向量触发普通 MEM Write
 → 最后一段最后一个 SRAM tile 提交、流水排空
 → WEIGHT_READY
 → 消费者完成后 TASK_DONE
```

每段复用真实 C2cDmaEngine 和 C2cRxSlice。内部接收适配器最多允许一个向量在途，使用 RX 通知、入口寄存器和 West SR 传播距离决定 MEM Write 时刻；写入四个 tile 并排空后才发下一个接收信用。MEM 提交计数和向量标签检查防止提前通知或错误数据消费。

WEIGHT_READY 是设备消费者端口的任务级通知，不是可被下一块重复使用的公共 QCTL 锁存事件，也不表示 TASK_DONE。只有消费者明确完成后，任务控制器才推进。

单驻留标签包含程序 generation、plan_epoch、专家身份，以及当前不可变工作集配置。同专家后续块复用权重，不再次 DMA。搬运期间权重 bank 由加载器独占；就绪后切换为只读驻留保护，允许普通 MEM Read 供专家计算消费，拒绝其他写入和 RCU 覆盖。保护保留到该专家最后一个块的消费者完成、读流水排空，随后释放并使标签无效；切换专家重新加载。加载状态、bank 使用权、DMA/RX 和 MEM 流水都参与程序排空判断。

## 首版约束

- 单任务、单驻留权重工作集；一次工作集必须放得下 SRAM，不生成自动权重 tile 遍历。
- 权重 bank 必须与激活源和输入缓冲的 bank 分离，避免跨块保留权重时与 Gather 互相等待。
- 使用 lane 0 和配置的 West SR（默认 W30），程序须保留对应通路；普通 C2C TX/RX/DMA 队列不能与本功能混用。独立 MEM bank 仍可运行。
- 不预取、不多专家缓存、不新增量化/解包/转置。段表描述的是既有物理权重布局。
- 测试消费者等待输入和权重均准备完成后模拟后续完成，尚未接入真实专家 macro。

地址溢出、向量数为零、段表越界、同专家目标重叠、与激活 bank 冲突、能力不匹配均拒绝。内部 DMA 完成只由适配器消费，不向普通 ICU 泄漏完成令牌。

## 精简验证

新增三组权重用例，共享已有 [3,3,1] 专家任务和工具：驻留复用、真实两段 DDR/RX/MEM 搬运及最后提交、旧任务身份/非法表/忙时程序切换。预期三次 WEIGHT_READY、四次段 DMA、六个物理向量写入、一次驻留命中。只运行受影响的定向回归。

2026-11-04，Windows / MSVC / Release 验证通过：routing_runtime_test（包含新增三组、第一部分三组和原有直接/定时装载用例）、subsystem.routing.control、unit.mem.array、subsystem.c2c.dma_ddr4、binary_queue_control_test、program_load_runtime_test。新增权重用例使用直接装载，最终数据逐字节一致；均记录四次段加载、六个已提交向量、一次驻留命中、68 次描述符字读取。第二组还通过真实 MEM Read 验证就绪后的读访问，并确认覆盖写入被拒绝。未重跑全部算子数值回归，未接入实际专家计算。

## NMX2 的 Qwen3-Next 分组执行

LPU32（cmodel 274d4c4）每个 BF16 专家占用 10 个物理段。单表可容纳 24 个路由专家和 1 个共享专家。超过该容量时，编译器生成带有全局路由前缀和驻留专家页的 v44 容器。每次启动仍使用一张物理表。

1. NMX2 每次投影最多 32 列路由权重，将所有分块写入同一个分数张量。最后一块完成后，RCU 对全部专家执行一次 SELECT。
2. 运行时按 token 原顺序扩展当前组，直到再加入一个 token 会使路由专家并集超过 24，或使 Down 部分和超过 SRAM 容量。每组最多容纳 `floor(8192 / ((H / 32) × (K + 1)))` 个 token。按全局 ID 升序映射并集，再追加共享专家，保留并列分数的全局 ID 顺序。
3. 主机按组生成驻留页，单 token 尾组复用预置模板。文件缓存保留相邻组共同使用的路由专家矩阵，整次调用只读一次共享矩阵。组内设备按专家聚合任务，同页连续任务复用 SRAM 权重。切换组或页后重新执行 C2C 搬运。
4. 每页在设备上重算入选分数并执行 SelectVxm、归一化、共享门控和专家调度。运行时逐页核对全局 ID 和分数。Down 部分和保留在设备 SRAM，最后一页执行 Combine。各组输出按原 token 顺序拼接。

该路径要求归一化 softmax、sigmoid 共享专家、相同的路由和共享 F，且 H、F 为 32 的倍数。每个 tile 至多 32 个 token。全局 SELECT 可使用全部 1024 个路由专家编号。局部 PLAN 为共享专家预留一个 Top-K 槽，限制为 K ≤ 15，实际每页宽度还受 SRAM 和描述符容量约束。

完整尺寸单 token 测试使用确定性合成 BF16 权重，参数为 H=2048、F=512、E=512、K=10。准备一个尚不存在的输出目录，预留约 3.3 GB 空间。从软件仓库根目录运行以下命令，将路径替换为对应的 Release 构建和硬件配置。

```text
python compiler/tests/native_moe_tile_test.py --compile <ftlpu-compile> --runner <ftlpu-moe-run> --target-config <ftlpu-lpu32.json> --full-qwen <output-dir>
```

`verification.json` 中的 `expert_operand_bytes` 统计从文件读取的专家矩阵字节数，不含输入、路由矩阵和共享门控向量。该用例预期为 11 × 6 × H × F = 69,206,016 字节。`weight_c2c_bytes` 单独统计设备权重传输，包含跨页恢复和零平面。`physical_cycles` 不含主机文件读取时间。

### 在 ModelSession 中使用

构造启用路由的 C2cDmaSystem，使用新编译的程序，使父程序的输入输出绑定描述完整的 T×H 张量。模型调用将隐藏激活绑定到输入 0，输出 0 可供后续调用或主机读取。执行器从输入 0 生成路由输入。若另行指定输入 1，它须引用同一值。

```cpp
ModelSession session(system);
session.load(std::move(package));
session.set_moe_operands(invocation_index, operand_path);
session.set_input("x", hidden_bytes);
session.run();
const auto &output = session.value("y");
```

每次 load 后为对应调用注册文件。BF16 文件按 X、路由矩阵、全部路由专家 Gate/Up、全部路由专家 Down、共享 Gate/Up、共享 Down、共享门控向量排列。会话跳过文件的 X 区域，以实时绑定的激活为准。专家文件独立于模型包。本路径使用完整的无状态原生调用，不与同一次调用的通用权重分页或最终队列重编码混用。

### 32 token Prefill 验证

```text
python compiler/tests/native_moe_tile_test.py --compile <ftlpu-compile> --runner <ftlpu-moe-run> --target-config <ftlpu-lpu32.json> --full-prefill <output-dir>
```

该用例在 512 个候选专家中轮换 12 个热点专家，每个 token 选择 10 个。完整尺寸用例通过 ModelSession 执行，检查全部路由、共享门控、任务覆盖、SwiGLU、会话输出和权重流量。运行器在每组完成后写出截至该组的累计输出和统计，前两组分别保存在 through-token-11、through-token-22。常规小尺寸回归还会对比独立运行器和会话的 BF16 输出及复用统计。运行前需为操作数与逐周期日志预留空间。实际模型的流量取决于路由分布。

`group_tokens` 和 `group_pages` 逐组记录 token 数和权重页数，兼容字段 `weight_pages` 表示首组页数。分组可以有不同的页宽。统计命中时按每组每页实际任务数减去活跃专家数计算，包含共享专家。统计周期不包含主机读取、组模板构建和组间激活整理。
