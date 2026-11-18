# 排空边界上的计算 iMEM 分段重载

2026-11-17 用户确认将原 VXM/SXM 重载扩展到 MEM、MXM Load、MXM Compute、MXM Dequant。各队列物理深度、字宽、取指带宽、Active Context 容量和 FU 延迟保持不变。

## 编译与加载

- `plan_compute_imem_segments` 选择物理 iMEM 溢出的计算队列。C2C 队列、MEM transport 队列和全局同步表常驻。
- 仅在编译器声明的 `imem.drain.*` 边界切分，Macro 和 VXM run 不能跨边界。相邻小段在容量允许时合并，避免逐算子重载。
- 每个段重新编码真实 packed Macro / VXM Native 图像并独立检查容量。段内时间从零开始，全局逻辑时间和分页同步时间不重置。
- runtime 在边界检查 FU／SR 中没有待消费的计算数据，冻结计算时钟，并等待在途 transport 和 DDR 排空。
- `ProgramLoader` 只替换已完成的目标队列图像；SRAM、MXM 权重缓冲、累加器、常驻队列 PC、同步表及事件状态保留。
- 重载复用原指令 DMA、路由、iMEM 写入延迟和前端预热，完成后继续执行。不扩容，也不交错执行同一 ICU 的不同指令。
- 在后续段尚未提交时，当前段完成不会触发整个程序的 `kernel_done`。

当前 runtime 自动分段入口是 common-barrier 的 direct 初始加载路径；不支持把 transport 或 QCTL 控制队列随计算图像一起切分。含嵌入式同步控制、无法按已声明排空边界分割的队列会明确拒绝，而不是删除控制指令。

## 时间与交付

`imem_reload_cycles` 包括边界 transport 排空、指令 DMA、写入和预热的等待，单列于权重页等待。`runtime.pipeline.csv` 的 `ICU.Reload` 标出实际区间。首次 direct 指令装载仍不计 DMA 时间，不能把该模式的报告称为包含首次指令下载的完整冷启动时间。

使用 `ftlpu_icu_program_export --compute-imem-segments` 导出与实际加载采用相同规划器和编码器的各段图像，以及 `compute_imem_segments.csv`。这里是实际链接程序的可复现图像导出，不是硬件取指总线采样。

## 回归

```powershell
& tools/build_vs2026.cmd --build build-swa-long --target imem_capacity_test program_load_runtime_test --parallel 2
& build-swa-long/runtime/imem_capacity_test.exe
& build-swa-long/runtime/program_load_runtime_test.exe results/mem_mxm_imem_reload
& build-swa-long/runtime/ftlpu_icu_program_export.exe results/mem_mxm_imem_reload/program.ftlpu results/mem_mxm_imem_reload/runtime_icu_programs --compute-imem-segments
python tools/audit_imem_reload.py results/mem_mxm_imem_reload
node tools/pipeline_viewer/validate_runtime_csv.cjs results/mem_mxm_imem_reload
```

覆盖容量和时序保持、MEM 跨段数据、MXM 累加器跨段结果与连续执行逐值一致，以及中间段不能提前报告整个程序完成。模型长序列结果以对应 `results` 目录的 `summary.json` 和实际数值验证为准；硬件回归通过不等同于完整模型部署完成。

2026-11-17 回归实测：三段图像、两次重载；连续执行 449 周期，分段执行 1421 周期，其中 972 周期用于重载。扣除物理重载区间 `[200,681)`、`[881,1372)` 后，243 次 FU 发射的资源、顺序和逐周期时序与连续执行完全一致；32 个 FP32 累加器值逐值相同。测试通过降低测试程序允许的每段容量强制产生重载，没有扩大任何硬件容量。原始执行图、指令图像和审计记录在 `results/mem_mxm_imem_reload`。

同时覆盖：活动 ICU 图像不能被替换、错误 generation 与 transport 图像不能重载、拒绝操作不修改原程序，以及后续段没有任务的 VXM 队列以零长度 Native 图像清空。指令装载期间流水图使用 `ICU.ImemLoadWait`，不会将冻结队列残留的发射记录重复计入 FU 利用率。
