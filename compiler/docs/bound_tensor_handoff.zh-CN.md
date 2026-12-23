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
