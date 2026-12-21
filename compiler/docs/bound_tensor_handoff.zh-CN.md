# 已绑定 Tensor 到排程的交接

本改动覆盖连接图。独立原生投影、已绑定原生任务和单独导出的 Tensor 继续使用各自的入口。硬件、数值、页租约和设备格式均不变。

## 同一次编译

驱动通过 `create_connected_tensor_passes` 一次创建分配和排程两个 pass。两者可以由不同的 pass manager 执行。分配会话在成功选定输出地址、临时区和队列之后，交付以下结果。

- Tensor MLIR 记录端口、结果、临时区、已放置任务和公开输出。源 Kernel 与最终接受的 Plan 继续随 Tensor 保存。
- 本次编译的内存对象 `PreparedSchedule` 持有暂时无法完整序列化的分配证明和输入数据。它拥有 Planner、Linker 和 PreparedBindings，Linker 引用的 Planner 最后销毁。

交接按函数隔离。排程从本对 pass 的交接表取出该函数唯一的证明，检查父模块属性和完整函数结构，包括源、计划和物理绑定。资源证明缺失、重复消费、任一不一致都直接报错。执行 `bindPhysicalTensor` 后以实际绑定的 Tensor 任务发令，并经过与旧入口相同的排程校验。不会重新调用 `planner.lower` 或 `planMemory`。未消费的证明随本对 pass 销毁。没有进程全局缓存。

## 磁盘重放

单独启动 `ftlpu_opt --pipeline ftlpu-tensor-to-schedule` 时，编译器仍从随附的 Kernel 和 Plan 重建资源约束。连接图的输出 MEM 分配由 `BoundMemoryPlan` 交接。每次分配尝试对应一项有序记录，包括可选暂存区分配失败的情形。

| 阶段 | 输入 | 输出与拒绝条件 |
| --- | --- | --- |
| 首次分配 | 已核对的图、候选路由、活期和队列区间 | 最终选中的物理区域。允许独立片对的 BF16 端口在连续候选失败后，记录最终片对。 |
| 写出 Tensor | 最终区域及原请求 | 函数属性 `ftlpu.bound_memory_version = 1 : i64` 和 `ftlpu.bound_output_allocations`。记录两侧掩码、片、bank、首行、请求与实际行数、分散片对数、活期、队列预留及各次访问区间。 |
| 读回 Tensor | 版本、记录和从图重建的请求 | `MemoryResourcePlanner::reserveBinding` 按原地址检查路由、容量与冲突。扩大暂存区时必须在同址再次证明可用。拒绝未知版本、不匹配的物理字段、错误顺序和未消费的记录。 |
| 发令前 | 已验证的资源和 Tensor 任务 | 再比较任务、端口、结果、暂存与公开输出的一致性。保留原有的时序和资源检查。 |

活期和队列区间采用半开区间，单位是编译器阶段。它们不表示设备上外存页就绪的周期。对未带版本号的旧文件保留原有读法。旧文件在连续分配失败后只有名称，允许独立片对的端口仍须重新寻找片对并核对最终任务。版本 1 的输出分配不再走这条搜索路径。私有临时资源、其它端口和页租约仍依赖随附图及其验证流程。

## 验收

在已配置 MAX FIFO 的构建目录编译 `ftlpu_compile` 和 `ftlpu_opt`。对照目录使用同版本分配策略生成的已验证产物，包含 kernel.mlir、plan.mlir、graph_plan.json、tasks.json、任务镜像、model.ftlpum 和 inputs.txt。Kernel 的外部张量路径必须仍然可读。每次使用新的输出目录。

```powershell
python -B compiler/tests/connected_tensor_handoff_test.py --compile $compiler --case $ffn --target-config $target --out $freshFFN
python -B compiler/tests/connected_tensor_handoff_test.py --compile $compiler --opt $opt --case $crop320 --target-config $target --fresh-plan --out $freshCrop --legacy-tensor $oldTensor
cmake --build $build --target ftlpu_bound_memory_plan_test
ctest --test-dir $build -R "^ftlpu_bound_memory_plan_test$" --output-on-failure
```

第一项从既有 Plan 开始，要求一次成功交接且物理图、任务表、设备包、镜像及输入字节一致。第二项从 Kernel 开始，比较独立进程重放与同进程生成的 Schedule 操作。可选的 `--legacy-tensor` 需要同图旧版文件。另对首行、整数位宽、片对数、请求和实际行数、活期、队列区间、队列预留标记及版本逐一篡改，要求全部拒绝且不写出排程。

含扩大暂存区的图还要验证把实际行数改回请求行数会被拒绝。多条记录的图另测追加、遗漏和调换顺序。C++ 单测强制连续分配失败，在重放时释放原冲突区，检查仍采用原片对。测试的秒数是主机编译时间。设备性能必须依据对应镜像、输入和目标的实际运行记录核算。
