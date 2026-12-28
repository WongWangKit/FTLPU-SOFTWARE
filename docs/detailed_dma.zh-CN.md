# LPU32 详细 DMA 联调

当前 D 口接收时序与完整指标见 [RX128 修正前后对照](lpu32_dma_rx.zh-CN.md)。初次迁移、旧 FIFO16 模型和 DeepSeek 编译限制见 [Prefill 和 Decode 迁移对照](lpu32_dma_regression.zh-CN.md)。

本次适配从 SOFTWARE `dd48a4f` 开始，配套 CModel 从 `e0a63a7` 开始的 `codex/dma-hz-port` 改动。默认关闭详细 DMA，沿用原有硬件 JSON。编译器、运行时和 CModel 必须使用同一份配置及相同开关重建。启用详细模式后重新生成程序、计划和物理排程。

| 构建选项 | 运行行为 |
|---|---|
| `FTLPU_DETAILED_DMA=OFF` | 沿用原 DMA 和装载入口，保留原传输 ABI。`FTLPU_DDR_TIMING` 可按原配置选 FLAT、BANKED 或 AUTO，MAX 也使用此模式。 |
| `FTLPU_DETAILED_DMA=ON`、`FTLPU_DDR_TIMING=BANKED` | 支持现有 rtl-lpu32 和 lpu32。它们分别有每 Bank 2048 和 8192 行，均为 32 B 向量、500 MHz、51.2 GB/s、256 个 DDR 请求项。D RX 每口共享 128 格，I RX 与 D TX 各 16 格。SOFTWARE 默认选用 lpu32。 |
| 详细模式配 FLAT、无法解析为 BANKED 的 AUTO 或 MAX | 配置阶段拒绝。MAX 的 320 B 向量仍沿用主线按条带分配 DDR 地址的逻辑。 |

详细模式下，16 个数据端口和 4 条指令链竞争同一 DDR。每拍控制器最多服务 16 个请求，实际字节数还受通道预算、Bank 和端口状态限制。规划器通过 `projection_transfer.hpp` 的读请求采样估计搬运成本，保留 90% 调度效率字段。控制器直接使用物理带宽，不重复乘效率。

旧配置的 `external_memory.dma_fifo_depth_vectors=16` 保持不变。详细模式下，Plan 的搬运采样、Schedule 的预取估算、运行时的 D 口检查及 CModel 统一按 `AxiProfile` 的 D RX 容量执行。两个读上下文共用同一份预算，不能再叠加 16 格。数据布局、指令格式和外存峰值均未变。重新编译时估算变化可能影响候选选择，比较时应核对实际执行镜像。

## 编译和验收

在有 C++20 的 SOFTWARE 构建环境运行。下面以两个仓库并列放置为例，使用独立工作树时将 `$cm` 指向本轮配套的 CModel 根目录。若只验运行时，可加 `-DFTLPU_BUILD_COMPILER=OFF`。完整编译链还需提供 `LLVM_DIR` 和 `MLIR_DIR`。

~~~powershell
$cm = (Resolve-Path ../FTLPU-CMODEL).Path
cmake -G Ninja -S . -B out/dma-sw -DCMAKE_BUILD_TYPE=Release "-DFTLPU_CMODEL_DIR=$cm" "-DFTLPU_HARDWARE_CONFIG=$cm/config/ftlpu-lpu32.json" -DFTLPU_DETAILED_DMA=ON -DFTLPU_DDR_TIMING=BANKED
cmake --build out/dma-sw --config Release --target weight_ddr_layout_test program_load_runtime_test native_compute_image_test c2c_weight_ping_pong_test runtime_common_barrier_test binary_barrier_test schedule_trace_weight_page_test model_session_c2c_io_test model_session_c2c_weight_pages_test model_session_executable_c2c_weight_test model_session_row_table_test routing_runtime_test csa2_indexer_radix_test
ctest --test-dir out/dma-sw -C Release --no-tests=error --timeout 1200 --output-on-failure -R '^(weight_ddr_layout_test|program_load_runtime_test|native_compute_image_test|c2c_weight_ping_pong_test|runtime_common_barrier_test|binary_barrier_test|schedule_trace_weight_page_test|model_session_c2c_io_test|model_session_dual_state_test|model_session_c2c_high_bandwidth_readback_test|model_session_c2c_weight_pages_test|model_session_executable_c2c_weight_test|model_session_row_table_test|routing_runtime_test|csa2_dma_roundtrip_test)$'
~~~

编译链另需构建编译器、规划器测试、物理资源日历测试、程序导出器和设备执行工具，运行 `attention_projection_planner_test`、`ftlpu_physical_resource_calendar_test`、`device_schedule_replay_test`、`macro_domain_lowering_test` 和 `triton_native_device_test`。连接图使用 `compiler/tests/connected_tensor_handoff_test.py`，传入 `--opt`，分别以已保存的 Plan 和 `--fresh-plan` 重放。基线在单独目录以 `-DFTLPU_DETAILED_DMA=OFF` 构建。仅加载、回读或手写镜像成功不能代替完整编译链验证。

`csa2_dma_roundtrip_test` 独立检查参数上传、同步回读、融合回读和程序装载。完整 `csa2_indexer_radix_test` 还需要 FIFO 方式的 SXM 转置，在现有 mem-buffered 配置下不能作为 DMA 回归的通过依据。保留原测试及其架构校验。

## 路径和计时

- `runtime/include/ftlpu/software/runtime/c2c_packet_routes.hpp` 把物理 lane 和 SR 分开。D0 到 D7 使用 SR24–29、18、19，P0 和 P1 使用 30、31。调度器、权重分页、可重叠区间校验、输入与回读按实际连接分配和反查。计算可以使用没有时空冲突的 SR。
- `LPUTargetModel` 和 `target_abi.hpp` 绑定相同的时序与接线标识。程序装载检查镜像、端口、对齐和实际 FIFO。旧程序需用匹配的工具链重新生成。延迟加载的包在规划前额外读取一次镜像元数据，避免重新链接时覆盖不兼容的目标标识。规划阶段的 DDR 采样只估算传输时间，不能代替运行时的末 tile 写入。
- `ModelSession(C2cDmaSystem&)` 正常执行时，先做输入、常量、分页链接和最终镜像校验，然后通过 `load_timed_resident` 在数据区之外装载该次实际 ICU 镜像。使用已交付输入，避免二次覆盖 SRAM。单独调用 `CModelRuntime::load_timed` 时仍须声明输入就绪。仅连接、截断周期诊断、直接装载和独立输入输出队列有各自的计时边界。
- 跨段传递 DDR 快照时，在接收端调用 `load(package, producer.first_free_ddr_address())` 后再绑定输入。保留区必须包含整个快照。加载器在写入模型权重页之前核对总空间，执行器在上传每份局部权重镜像之前检查剩余地址范围。
- BARR 或 QCTL 的设备内页面依赖由对应的屏障或 WAIT 阻止消费者。它们可以在逻辑第零拍阻塞计算。装载器只在镜像和外部输入等条件满足后启动设备，随后由 MEM 提交释放页面。外部控制的启动条件依然有效。
- `ModelSessionStats::instruction_load_cycles` 记录请求接受至全部镜像提交，`instruction_startup_cycles` 记录同一起点至程序启动，后者包含前者，不能相加。另记录装载次数及实际传输字节数。详细模式的 `Paging.Activity` 统计每拍全部 D 口的 DDR 服务，排除 I 链和主机访问。`dma_bytes` 计入每个片段的实际字节，`dma_beats` 只在完整向量的尾片计一次。RX 和 MEM 提交独立记录。
- 回读按合法连续段或仿射段发送同步指令，保留行步长、序号、有限 TX 信用和写响应。高带宽夹具只检查压力下的数据正确性。实际模型验收仍须分别提供全程与扣除外存空等的利用率、ICU 程序和运行流水。

## 从 PyTorch 复测两层投影

[联调脚本](../compiler/tests/detailed_dma_projection_test.py) 只使用公共导入器、已编译的设备工具和当前目标的实际执行结果。它从构建缓存读取配置，要求详细 DMA、BANKED 和 `ftlpu-lpu32`。使用 Ninja 单配置构建目录，主机侧需要 Python 3.11+ 和 NumPy。若当前 Python 已有 PyTorch，省略下面的两个 WSL 参数。

~~~powershell
$b = 'out/dma-sw'
cmake --build $b --target ftlpu_compile ftlpu_opt compiled_stage_file_runner ftlpu_icu_program_export ftlpu_physical_resource_calendar_test attention_projection_planner_test weight_ddr_layout_test
ctest --test-dir $b -C Release --no-tests=error --output-on-failure -R '^(attention_projection_planner_test|ftlpu_physical_resource_calendar_test|device_schedule_replay_test|macro_domain_lowering_test|triton_native_device_test|weight_ddr_layout_test)$'
python -X utf8 -B compiler/tests/detailed_dma_projection_test.py --build $b --out tmp/dma27-pytorch `
  --wsl-distro FTLPU-XLA --wsl-python /opt/ftlpu-xla/venv/bin/python
python tools/artifact_lifecycle/lifecycle.py scan --run tmp/dma27-pytorch
~~~

- 输入为 BF16 `[32,64]`，两层 `BlockLinear` 的 INT8 权重为 `[256,64]` 和 `[128,256]`，32×32 分块的缩放系数分别是 1/64 和 1/32。中间结果 `[32,256]` 和最终结果 `[32,128]` 均为 BF16，无持久状态。固定种子 821，导入验证的绝对及相对容差均为 0，设备输出与 PyTorch eager 逐位比对。
- 使用 `nn.Sequential` → `export_model` → `torch.export.export` → Kernel → Plan → Tensor → Stream → Schedule → 校验 → Command → 设备镜像。编译参数包括 `--mxm-execution ws --icu-compression raw-macro --require-resolved-handoffs --emit-device-tasks --verify-icu-issues`。图重放两次均传入 `--opt`。实际运行通过 `FTLPU_FILE_RUNNER_MODEL_SESSION=1` 执行，导出本次链接后的 `actual.runtime.ftlpu`，包含执行前装载和计算指令。
- 每次生成独立的 `projection-*` 目录。`summary.json` 记录重放、数据和计时，`saved/check.json`、`fresh/check.json` 记录正反例，`base/runtime.pipeline.csv` 与 `base/runtime_icu_programs/index.csv` 是实测流水和指令入口。输入到输出就绪窗口包含外存，净窗口以设备调用区间为基础，只扣除显式等页且 MXM 和 VXM 均无有效运算的拍。诊断回读单列。

## 2026-12-27 本地验收

对应 CModel `4e2ff52` 与 SOFTWARE `66b5fa3` 的代码和测试。主线起点分别是 `e0a63a7` 和 `dd48a4f`。本机在 SOFTWARE 主工作区的 `out/dma27/` 下使用独立源树 `sw`、编译器与详细运行时 `sd`、基线运行时 `sb`。MSVC 19.44、Ninja Release，编译工具和调试复核用 /Od，优化运行时用 /O1。配置为原始 `ftlpu-lpu32.json`，SXM 采用 mem-buffered，未调整精度或硬件容量。

**两层投影的设备输出与 PyTorch 2.9.0+cpu 逐位一致。** 4096 个 BF16 输出，不匹配元素为 0，最大绝对误差为 0。两次独立重放各 681 个操作，任务、模型包、物理图、程序和输入均一致。两次均拒绝篡改行地址、放置、目标、数据交接、导出包和图的六种输入。模型会话实际执行 3 个 epoch，预取两页共 49,152 B，记录 1536 次同步写入，host 算子数为 0。

| 窗口 | 分母（拍） | MXM Compute | VXM 有效槽 | 有效 MAC |
|---|---:|---:|---:|---:|
| 首个输入开始装载至输出就绪 | 6289 | 12.2118% | 0% | 12.2118% |
| 设备调用并集扣除无运算的外存等页 | 5510 | 13.9383% | 0% | 13.9383% |

- 2 个 MXM 共使用 1536 个 Compute 单元拍，峰值为每单元每拍 1024 MAC，逻辑工作量 1,572,864 MAC。总窗口从第 0 拍开始，包含输入 471 拍和调用 5818 拍。调用内无运算等页 308 拍，输出就绪后诊断回读另计 250 拍。
- VXM 分母按目标配置的 `vxm.alus` 取 16。运行时按 SL0 的 `arithmetic_stages` 逐列记录 `VXM.C0` 至 `VXM.C15`，8 是控制队列数。原始摘要沿用了旧版 8 槽默认值。按 16 槽复核同一份流水，总窗口和净窗口均为 0 个有效 VXM 槽拍，表中利用率不变。
- 逻辑程序长 2268 拍。请求到镜像全部提交为 3171 拍，请求到启动为 3242 拍，包含前一项。ICU 导出 52 个活跃程序，530 个 iMEM 字，9644 次展开后的 FU 发令。检查新旧文件不能替代实际运行，以上统计均来自本轮的 ModelSession、流水和已链接镜像。
- 本机证据在 `sw/tmp/dma27-pytorch/projection-66ppg1u3/`。包含 `capture.json`、`summary.json`、`execution.log`、两份重放检查、实际机器程序、ICU 和流水。此图只验 W8A16 双投影，没有 attention、完整 decoder、KV 状态或全模型。公共路由和装载的影响还包括 LPU32 分页、MoE 专家、跨段状态和回读。登记模型留给各用例负责人按原始配置独立回归。

### 运行时与传输兼容性

两份运行时优化构建使用完全相同的测试选择和 1200 秒单项时限。配置切换同时改变了 DDR 时序与端点，以下拍数仅用于复现各自的行为。

| 路径 | CTest | 196,608 B 输入 / 回读 | BF16 行表，64 行共 131,072 B | 3 次预取的首次等待 |
|---|---:|---:|---:|---:|
| `sbo`，FLAT，OFF | 15/15 | 4109 / 6762 拍 | 3705 拍 | 62 拍 |
| `sdo`，BANKED，ON | 15/15 | 4547 / 4773 拍 | 1955 拍 | 66 拍 |

- 单项结果在 `sbo-final.log`、`sdo-final.log`。覆盖地址布局、二进制与公共屏障、原生计算镜像、权重页轨迹和生命周期、程序装载、乒乓复用、会话 I/O、双状态、高带宽回读、行表、路由、CSA2 DMA。初次 /Od 基线并行构建时大尺寸 I/O 达到 1200 秒上限，独立 /O1 构建同用例用 138.74 秒通过。详细模式 /O1 用 196.93 秒通过。主机运行秒数与模拟设备拍数分开记录。
- 程序装载测试检查错误或缺失 ABI、非法 SR、禁用口、非对齐地址及带 MEM 通知的 Peer TX。在 OFF 和 ON 各写入一个 NOP 镜像，当前模式都能加载，交换后两边均在 DMA 前拒绝，设备拍号、程序代次、DDR 读写字节数仍为零。可查 `cross-check.ps1`、`crosssb.log`、`crosssd.log`。
- 预取测试按最终链接后的程序长度对齐物理时钟。独立推进边界等待时在 tick 前取起点，以 tick 后的边沿标记就绪。跨调用样例初始程序为 96 拍，链接后实际执行 122 拍，按实际启动拍和等待拍核对最终时间，避免多记一拍。
- 独立 CLI 夹具分别核对三个 4096 B 权重页，详细模式每页 519 拍。两种模式各完成 192 次专家分配、48 个任务，验证 12,288 B 权重和缩放数据。OFF / ON 分别用 26,278 / 27,524 拍。CSA2 传输用例各上传 1024 B、回读 2048 B、装载指令 1056 B。可查本机 `verify-io.ps1`、`sd-current-page*.log` 和 `sw/tmp/dma27-{sb,sd}-final/`。不包含依赖 FIFO 转置的完整 CSA2 radix 流水。
- 共享状态表 `validate` 和 `build` 均成功，186 个记录中 67 个已有双窗口数据。本机缺 110 份历史流水 CSV，看板省略相应链接。此次没有改动其他用例的认领、状态或验收证据。

### 最终复核

- `sd-checked-comp.log` 中编译器 5/5 通过，包含 `device_schedule_replay_test`、`triton_native_device_test`、`macro_domain_lowering_test`、`ftlpu_physical_resource_calendar_test` 和 `attention_projection_planner_test`。Triton 的非法循环顺序、保存计划的 tile 不匹配和不支持的跨分页屏障按预期被拒绝。
- 重新编译并链接全部受影响的工具及运行时后，`sd-checked-runtime.log`、`sb-checked-runtime.log` 均为 15/15。大尺寸 I/O 在详细和基线 /Od 构建中分别用 885.92 秒、853.02 秒通过，单项超时仍为 1200 秒。首轮边构建边修改时，装载反例曾被接受，最终两档构建均通过对应拒绝与状态不变断言。连同 /O1 两次运行，15 个用例共 60 项次。
- 本轮 5 个临时目录的生命周期扫描未报告保护异常，可清理及压缩候选均为 0。只执行了扫描。未将临时构建、模型数据或生成的状态看板提交到代码仓库。
