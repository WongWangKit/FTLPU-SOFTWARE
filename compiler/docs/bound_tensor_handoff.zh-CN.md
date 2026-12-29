# 连接图的 Tensor 与 Stream 交接

本说明覆盖连接图从已选 Plan 到设备任务的编译。原生单任务沿用自己的入口。此处只检验编译结果与跨进程重放，设备时延和数值另行验收。

## 分配与重放

同一次编译和独立进程都走 Tensor → Stream → Schedule。独立的 `ftlpu-stream-to-schedule` 只读取已绑定的 Stream 和目标配置。它不调用 Kernel lowering、`planMemory` 或片对搜索来重选图输出。排程仍负责验证实际路由、时序和队列。

| 阶段 | 输入与职责 |
| --- | --- |
| Plan → Tensor | 从 Kernel 和指定 Plan 分配输出、工作区及传输资源。连续候选不足时，允许分散片对的 BF16 端口可选用同一 bank 和首行的合法片对。 |
| Tensor → Stream | 将已放置的任务和源区间转换为 Stream 区域、端口和路由。物理图随文件保存输入数据、布局、生命周期、队列租约及输出信息。 |
| Stream → Schedule | 从 `ftlpu.physical_graph` 恢复物理图。核对目标、区域输出与缓存布局、SSA 源区间及公开输出的收集方式，按实际绑定发令。 |

保持上游 Stream 原格式。`ftlpu.bound_output_allocations` 记录分配尝试，未选中连续区域时可能只有名称。重放对其中的首行检查硬件范围。实际端口地址来自物理图和区域绑定。资源规划器提供的 `reserveBinding` 可独立检查指定路由、行范围、生命周期与队列区间，Stream 重放不使用它重建候选表。生命周期和队列区间是半开编译阶段区间，设备外存等待需另从 runtime 流水统计。

## 验收

使用同一版本策略生成的对照目录，保留 kernel.mlir、plan.mlir、graph_plan.json、tasks.json、任务镜像、model.ftlpum 和 inputs.txt。Kernel 的外部输入路径必须仍然可读。每次指定新的输出目录。

```powershell
python -B compiler/tests/connected_tensor_handoff_test.py --compile $compiler --case $ffn --target-config $target --out $freshFFN
python -B compiler/tests/connected_tensor_handoff_test.py --compile $compiler --opt $opt --case $crop320 --target-config $target --fresh-plan --out $freshCrop
cmake --build $build --target ftlpu_bound_memory_plan_test
ctest --test-dir $build -R "^ftlpu_bound_memory_plan_test$" --output-on-failure
```

第一项从既有 Plan 编译并逐文件比较物理图、任务表、设备包、镜像和输入。第二项重新生成 Plan，另在独立目录对比 Tensor 直接转 Schedule 与分进程经 Stream 转 Schedule 的全部排程操作和物理图。测试分别篡改分配记录首行、实际输出地址、目标端口、交付方式、公开输出收集标记及物理图属性，检查诊断和拒绝时无排程输出。可用 `--legacy-stream` 或 `--legacy-tensor` 加测同图同布局的旧版文件，文件需已包含上游物理图。

C++ 单测强制连续分配失败，再释放原冲突区，验证固定片对和连续地址的保留及非法绑定拒绝。`check.json` 的秒数仅为主机编译时间。

## 跨可执行程序的片上列交接

这里支持一条由若干单次调用组成的无状态链，生产者和消费者在同一台设备的同一个 `ModelSession` 中依序运行。前一程序完全排空后才能装入下一程序。列交接可以消除中间结果的 DDR 写回和重读，调用之间没有计算重叠。模型输入、条件表、动态权重页和末次下载仍分别通过 C2C 传输。

### 编译顺序与输入

先编译提供物理约束的相邻程序。在目标图的 Plan → Tensor 阶段传 `--resident-interface <json>`。接口文件中的目录相对于该文件解析。以下是一个带两个读者的跳连，当前向量图从前一份投影结果取得参数 1，把本次结果放在另一份投影运行期间也不会被覆盖的位置。系数参数 2 每 32 行存一个值。

```json
{
  "sources": [{"directory": "../producer/device", "argument": 1}],
  "preserve_across": {"directory": "../intervening/device"},
  "broadcast": [{"argument": 2, "repeat": 32}]
}
```

| 字段 | 编译器约束 |
|---|---|
| `sources` | 每项给出当前图的逻辑参数号与生产者目录。生产者只允许一个输出。读取 `task0.ftlpu`，按逻辑序展开到具体的侧别、bank、片和行。 |
| `destination` | 给出消费者目录和消费者的逻辑参数号。按 `graph_plan.json` 的输入来源及任务镜像的输入绑定放置生产者输出。每个通道字都要有唯一的写者。 |
| `preserve_across` | 与 `destination` 互斥。按中间程序的全部 SRAM 区间、两侧输入端口及动态权重队列找空位。运行时仍逐条检查实际装载和写指令。 |
| `broadcast` | 只接受可整分的重复行，打包前核实同组行逐位相等。已驻留的输入不能再声明为广播。 |

物理布局使用普通二维 BF16 双平面或 FP32 四平面。独立的单侧字、镜像字、双侧交替列和分片描述按每个叶绑定解码。一个 tile 内的行必须连续、同侧、同 bank 且字节平面相邻。尾字按实际列数定义，填充位不计入逻辑输出。相邻程序约束进入原有分配器，不能绕过端口、容量、队列和生存期检查。此入口只接受已识别的闭合列算术图，且仅有一个 BF16 结果。独立 Stream 重放直接检查绑定，无需重新读取相邻目录。

### 可重放的排程

- `ftlpu.plan.channel_affine` 保留按列展开的 RMSNorm 和调制，按原位置执行 FP32 计算和 BF16 舍入。`paired_norm_inputs` 允许两侧同时转置，独立的完整字可以合用一个 NVX2 帧。尾字单独按有效宽度累加。
- `ordered_column_adds` 把相邻的 FP32 加法放进同一帧，按原先的先后顺序串接，保留每次加法的舍入。归约与转置位置由物理资源日历验证。
- 在产生新 Plan 时，`--split-affine-rows` 可为没有额外类型转换的残差尾段选择四个等长行带，形成 `ftlpu.plan.split_affine_rows`。只在实际源连续并且端口合法时才能绑定。重放沿用保存的选择。
- 末端逐字检查输出地址和两侧可能读取的副本，按可用 MEM 队列、SR 对及 ALU 列合并独立的运算链。保留每条链的转换顺序和输出方向。旧 Plan 缺少新策略标志时不会自动开启对应策略。

### 启动与检查

`resident_stage_pair_runner --package` 接受连续的三元组，每组给出包、输入清单和独立输出目录。清单中的 `@sram-columns:2:0:80:320` 表示从第 2 个程序（自 0 编号）的输出 0 起取行 80、列 320 处的数据。行和列均是逻辑坐标，视图尺寸由消费者的输入绑定确定。使用同一组参数将入口改成 `--verify-resident` 可先检查布局，此模式不执行设备程序。

运行时跟踪最后一个读者。在需要跨越当前程序保留数据时，按实际 MEM 队列展开写入地址，同时检查宿主上传和动态权重目的片。缺失生产者、ABI 不同、读取不存在的副本、地址不等、提前覆盖或链末残留都应失败。只有生产者完成、设备排空且所有约定平面都存在实际写入，才能发布描述。无页的驻留向量段可在上传前按 bank 分组，先校验全部区间再发起传输。

性能运行不下载中间结果。独立设置 `FTLPU_SESSION_DIAGNOSE_RESIDENT=1` 运行同一组包可额外取得每段结果。验证两次的实际指令，只允许为此前诊断下载保留 DDR 空间产生的等量权重 DMA 基址偏移。时间以性能组的运行流水为准。详见 [S320 复现步骤](../../results/minimax_h3_fl2va_lpu_max/public_lowering/block_s320/resident/REPRO.md)。
