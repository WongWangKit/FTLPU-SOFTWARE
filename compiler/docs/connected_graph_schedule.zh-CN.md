# 连接图调度与 H3 回归

## 模块职责

原入口 `LogicalKernelGraphToSchedule.cpp` 负责导入、组织 Kernel 到 Plan 和 Tensor 的转换及处理错误。Tensor 绑定后由 Stream IR 保存可独立重放的物理程序。修改策略时应同时检查新规划、已保存 Plan 和已绑定 Tensor 三个入口。

| 模块 | 唯一负责的决定 | 交付给下一步 |
|---|---|---|
| `runConnectedGraphStage` | 分块策略的保存和读取，资源失败后的降级顺序 | 可用的局部放置选择 |
| `GraphPatternMatcher.inc`、`GraphFeatureSelection.inc` | 根据算子、使用关系、形状、精度和目标判断适用性，核对保存的选择 | 各 lowering 共用的策略标志 |
| `Planner`、`SymbolicTileOrder.inc` | 将逻辑操作分解成 tile，恢复合法顺序，连接端口 | 逻辑生产者、消费者和视图 |
| `GraphOperandHandoff.inc` | 描述消费者端口、逐个来源的读取方式及约束 | 同一份描述用于生成、校验和绑定 |
| `GraphBindingPreparation.inc`、`GraphMemoryPlanning.inc` | 组织输入、驻留分配及输出绑定 | 物理 Tensor |
| `GraphInputBinding.inc`、`GraphOutputBinding.inc`、`GraphPublicOutputs.inc` | 绑定输入、内部资源和最终导出片段 | 输入和输出描述 |
| `GraphMemoryAllocation.inc`、`GraphResidentPlacement.inc` | 选择合法地址和队列 | 存储区及有效期 |
| `PhysicalStreamGraph.inc`、`SchedulePhysicalGraph.cpp` | 从 Stream 恢复物理绑定，确定传输与发令时序 | 设备 Schedule |
| `PhysicalResourceCalendar.hpp` | 检查 MEM 队列、行、SR、执行单元、跨区依赖与屏障 | 可用起拍、限制资源和排空边界 |

资源日历负责时序。存储地址及生存期由现有 `MemoryResourcePlanner` 检查。分配偏好只能改变合法候选顺序，也允许偏好失败后保留原候选。最终仍校验发令、页租约、物理绑定和 ICU 队列。未建模的访问保留屏障。

## 修改规则

- 新增模型支持时，先在匹配器检查完整算子关系和精度边界，再在选择入口启用共用 lowering。短序列与分带视觉块共用有偏置注意力的图识别。分带保留 FP32 归并顺序、显式 BF16 舍入及末带有效行，禁止把五个特殊 token 当成填充。
- 增加交接方式时，同时声明视图、布局、排他队列和来源。保存的直接读取与显式搬运必须按原决定重放。外部输入不能伪造内部来源视图。
- 绑定前的局部放置失败可以依次减少优化。跨图重规划只由允许重新规划的入口触发。已经绑定的 Tensor 必须重现地址和指令约束。策略重试不得重复同一个失败状态。
- FIFO 提前读要检查首段、续读段和后续读者的地址及队列。优先避让下一次捕获的源片和第二读者的左输入，保留原合法候选。分带视觉路径保留普通地址顺序，以免跨行带的暂存挤占 W2 归并位置。
- 连接图编译及排程共享内部头文件和实现片段。CMake 的包含依赖要追加在全库 `OBJECT_DEPENDS` 赋值之后。更换硬件档位时应使用不同的构建目录及其配套的生成头文件。

## 验收

在已配置目标硬件的构建目录执行以下命令。命令中的路径参数均由调用者提供。外部数据集及设备证据独立保存。

```powershell
cmake --build $build --target ftlpu_compile ftlpu_physical_resource_calendar_test
ctest --test-dir $build -R '^ftlpu_physical_resource_calendar_test$' --output-on-failure --no-tests=error
python -B compiler/tests/resident_operand_handoff_test.py --compile $exe --kernel $kernel --target-config $target --plan $plan --expected-image $expected --out $fresh
python -B compiler/tests/resident_visual_block_plan_test.py --case $s17 --compile $exe --out $freshVisual
python -B compiler/tests/resident_visual_block_plan_test.py --case $s1029
python -B compiler/tests/h3_ffn_runtime_test.py --baseline $before --candidate $after --reference $nativeF32 --output $report
```

`resident_operand_handoff_test.py` 使用有页归并的 MAX FIFO W8 FFN 测试输入，负例不能生成设备任务。视觉块目录应包含编译器生成的 Plan、物理图、Schedule 和任务表。拒绝用例还需要原 Kernel 和 target_config.json。

运行时验收限定 H3 DiT 第 0 层独立 FFN，S320，BF16 [320,5376] 进出，无持久状态。W1 逻辑宽 28672，SwiGLU 后宽 14336，W2 恢复 5376。使用 MAX FIFO、W8 分块权重和 FP32 累加。每个运行目录提供 device-audit.json 和 actual 目录或 runtime-evidence.zip。使用相同 runner、目标、输入与原生参考，核对 1720320 项逐位结果、四路 MXM Compute、16 个 VXM 槽和实际 ICU 时刻。

总窗口从首个输入到输出就绪。净窗口仅在实际调用中扣掉明确等页且两类算术均空闲的周期。保留片上搬运、运算空隙和已与计算重叠的传输，诊断下载另列。性能门禁要求总窗口和净窗口均不退化。若更改了 W8 分块或交错两次投影，应重新验证分段归因。

Attention、FFN、S17 视觉块、各视频边界和 S1029 长序列分开验收。缺少门控残差与调制归一化的联合 Kernel 时，两张独立图无法证明 DiT 整层。静态重放也不能证明长图运行时的数值正确性。
