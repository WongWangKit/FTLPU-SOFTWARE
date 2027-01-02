# 从绑定的 Stream 生成 NVX3 分组程序

## 适用范围

本轮目标为 LPU-MAX，20 SL × 16 lane，4 个 MXM，FIFO SXM，FLAT DDR。每 lane 有 8 组，每组独立配置两个基本 ALU 和一个 SFU。每拍总输入 64 B，总输出 32 B。独立模式的组入口上限为 4 条 16 位轨道，出口为 2 条。FP32 在同侧两个对齐轨道中传送。跨组外部数据每拍过一个边界，内部结果以 FP32 转发。存储和中间 BF16 舍入均由指令指明。

两项 S320 实验均以 MiniMax H3 DiT block 0 为边界，使用官方权重和相同的固定种子 BF16 hidden。无 KV cache 或持久状态，不覆盖残差、整层 DiT 或完整生成模型。

| 算子 | 输入、精度与输出 |
| --- | --- |
| 全宽 FFN | BF16[320,5376]，Up 和 Gate 采用独立 W8 网格，投影至 2 × 14336，FP32 Sigmoid SiLU 在乘 Up 前舍入到 BF16，乘积再舍入到 BF16。Down 用连续 W8，FP32 部分和按原序相加，输出 BF16[320,5376]。 |
| 完整 Attention 至 O | FP32[320,3] 坐标和 BF16[320,5376]，32 文本、32 音频、256 视频。56 头 × 128，W8A16 Q/K/V/O，含 Q/K RMSNorm、三轴 RoPE、QK、Softmax 和 PV。保留 BF16 旋转和概率边界，FP32 累加，输出 FP32[320,5376]。 |

## 选择与执行

- 现行目标统一生成 NVX3。本地流与独立组共用物理槽位。早期的列描述仅在排程中表达候选，不能装载到 ICU。旧 NVX1、NVX2 二进制须重新编译。
- 复用公共 PyTorch 导出和 C++ Plan、Tensor、Stream。权重、物理输入摘要、量化网格、MXM 布局和分页策略保持相同。Stream 到 Schedule 先利用已有向量链候选的运算依赖和端口绑定。完成跨区域融合后，[GroupSchedule.inc](../src/Dialect/Schedule/Transforms/GroupSchedule.inc) 在同一个 pass 中把这些候选映射到分组。独立重放时只需要绑定后的 Stream 和目标。
- [GroupBinding.hpp](../src/Dialect/Schedule/Transforms/GroupBinding.hpp) 依据物理距离、每组输入输出宽度和各槽占用选择组。Gate 原值可随 FP32 运算链传给乘法器，省去列首尾回送。若相邻的两个等长点运算从相反半区取数，槽位、MEM、SR 和写回对互不冲突，可以合并发射。同侧写回为第二条链分配独立输出对。不能合法合并的链各自发令。多行反馈只把末行写回 MEM。
- 读请求边沿为发射拍减采样寄存器和实际 SR 距离。写回边沿为退休拍加实际 SR 距离。编译器据此重排各字节平面的 MEM 域，通过相邻队列及同号流的时间差约束保留顺序。若 MEM 在 VXM 结果到达写回列前向同一方向、同一字节注入数据，按该注入列的抵达时间做互斥。delay3 读请求相对普通写回每 SL 多两拍，截止时间覆盖最后一个 SL。非向量域固定。队列预留一次完整的取指和蓄水池填充，允许准入前瞻与发射重叠。物理队列限制保持原值，以实际 raw Macro 校验和 CModel 为准。这里没有重新优化 MXM、分页或后继的全部时间表，局部并行带来的空闲时间可能被矩阵运算或外存覆盖。
- `ftlpu-verify-schedule` 验证组图、发射时间、行流、反馈和命令排空。Schedule 到 Command 只做已绑定字段的一致性检查与编码。独立组镜像使用按首次出现顺序编号的模板。头、运行记录、模板内容和引用均计入 6144 个 32 位字上限。非法混排、超限、未解析源和无解时序会失败。
- 运行时按独立组最后一个外部结果检查全 SL 排空。暂停换页仅用于具备一拍 HOLD 窗口、传输重叠协议和匹配 SR/MEM 租约的指令。C2C 端口检查覆盖两侧同号字节的并集。实际执行使用 `resident_stage_pair_runner --package`。导出 `actual.runtime.ftlpu` 和预执行镜像，`vxm_program.csv` 索引物理字，`vxm_groups.csv` 列出各槽的采样、发射、退休、舍入及目的端。

## 早期双版本实验复现（历史分支）

下列构建开关和测试名仅适用于原实验版本。当前分支的目标配置、旧版基线工作树和实测命令见 [NVX3 统一回归](../../model_status/reviews/nvx3-only.md)。

在 SOFTWARE 临时工作树根目录运行。假定已设置 MSVC x64、Ninja、MLIR、LLVM、Python 前端依赖，`$cm` 为 CModel 临时工作树的绝对路径。基线使用同一配置、关闭 GROUPS，只生成原列程序。本轮留存的基线是在接入分组映射前构建，使用原 NVX2 编码器与执行器。默认 MAX 的通道配置和 FLAT 外存与早先的 DMA 深度 32、BANKED 实验不同。

```powershell
$target = "$cm/config/ftlpu-max.json"
$options = @("-DFTLPU_CMODEL_DIR=$cm","-DFTLPU_HARDWARE_CONFIG=$target","-DCMAKE_BUILD_TYPE=Release","-DCMAKE_TRY_COMPILE_CONFIGURATION=Release","-DFTLPU_EXPERIMENTAL_VXM_COLUMNS=ON","-DFTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL=ON","-DFTLPU_EXPERIMENTAL_VXM_FP32_IO=ON","-DFTLPU_EXPERIMENTAL_PAGE_HOLD=ON","-DFTLPU_DDR_TIMING=FLAT","-DCMAKE_CXX_FLAGS=/DWIN32 /D_WINDOWS /EHsc /bigobj /utf-8")
foreach ($b in "base","groups") {
  $enabled = if ($b -eq "groups") {"ON"} else {"OFF"}
  cmake -S . -B "build/$b" -G Ninja @options "-DFTLPU_EXPERIMENTAL_VXM_GROUPS=$enabled"
  cmake --build "build/$b" --parallel 2 --target ftlpu_compile ftlpu_opt resident_stage_pair_runner ftlpu_icu_program_export nvx2_overlap_test
}
```

`$weights` 指向官方 revision `12253298adb81e36757eabebb81d2ba1c0cc70cc` 的配置、首个 transformer 权重分片和 FFN 的 block 0 子集及来源文件。`$inputs` 包含 `hidden.bf16` 和 `positions.f32`。输入由 NumPy 默认生成器使用种子 20261126 生成 float32 标准正态再转 BF16，坐标来自 `packed_grid(32,16,4,8,8)`。前端脚本核对哈希。以下各输出目录须为本轮的新目录。

```powershell
$base = @("--weights",$weights,"--target-config",$target,"--build-dir","build/base")
python -B compiler/tests/h3_independent_w8.py --input "$inputs/hidden.bf16" --weights $weights --out tmp/ff-ref
$ref = "tmp/ff-ref/native_order_w8.f32"
$ffn = @("--input","$inputs/hidden.bf16","--reference",$ref,"--independent-gate","--out","tmp/ff")
python -B compiler/tests/frontend_h3_ffn_test.py @base @ffn
python -B compiler/tests/frontend_h3_attention_test.py @base --inputs $inputs --out tmp/att
python -B compiler/tests/frontend_h3_ffn_test.py @base @ffn --execute
$env:FTLPU_SESSION_PROGRESS="1"
$env:FTLPU_FILE_RUNNER_SXM_ARCHITECTURE="fifo"
$env:FTLPU_WEIGHT_DDR_LAYOUT="AUTO"
New-Item -ItemType Directory tmp/att/device/actual
build/base/runtime/resident_stage_pair_runner.exe --package tmp/att/device/model.ftlpum tmp/att/device/inputs.txt tmp/att/device/actual > tmp/att/device/actual/execution.log 2>&1
$common = @("--build","build/groups","--target-config",$target,"--archive","results/minimax_h3_fl2va_lpu_max/nvx3_s320")
python -B compiler/tests/h3_groups_test.py @common --base tmp/ff --case ffn --reference $ref --out tmp/ff3
python -B compiler/tests/h3_groups_test.py @common --base tmp/att --case attention --out tmp/att5
```

比较工具也支持单独运行 `--stage compile`、`--stage verify`、`--stage execute` 和 `--stage audit`。两版都从同一绑定 Kernel 重放到已验证的设备镜像。FFN 用独立 W8 原生顺序参考，Attention 核对冻结的原生输出摘要，另将两版设备输出逐元素按位比较，同时报告与 PyTorch W8 的差异。独立报告框架结果，阈值为 atol 2e−5、rtol 0.008、相对 L2 不高于 0.001，超差数必须为零。原生一致性和框架精度分别判定。

统计读取实际 `runtime.pipeline.csv`。4 个 MXM 按 Compute 占用，NVX2 以 16 个非旁路列槽计，NVX3 以 16 个基本槽加 8 个独立 SFU 计，并分列各自占用。统计 SL0，所有 SL 以固定偏移执行。有效 MAC 取逻辑形状，峰值分母为 4 × 320² × 窗口拍数。总窗口从首个输入装载到最后一个输出就绪，净窗口从设备调用区间扣除显式等待外存且所有计算槽均空闲的拍。诊断回读单列。

## 重放与拒绝测试

在两版实际包上做比较时，`compile.json` 保存编译器、优化器、硬件、输入、Kernel、Plan 和设备镜像的摘要。FFN 与 Attention 必须分别使用同一份绑定图和物理输入。执行前检查实际包，执行后用链接镜像中的操作、重复数和槽号复算每个槽的发射次数，并与运行时逐槽比对。对缩短排空的反例只改已生成 Schedule，检查 `ftlpu-verify-schedule` 的明确错误。原始 Kernel 不参与改写。

```powershell
$build = "build/groups"
cmake --build $build --target ftlpu_group_binding_test
ctest --test-dir $build -R "ftlpu_group_binding_test|nvx2_overlap_test" --output-on-failure
foreach ($pair in @(@("ff","ff3"),@("att","att5"))) {
  $name,$run = $pair
  $case = "tmp/$run/device"
  & "$build/runtime/nvx2_overlap_test.exe" "$case/task0.ftlpu"
  Copy-Item "tmp/$name/bundle/bound.kernel.mlir" "$case/kernel.mlir"
  $test = @("--compile","$build/compiler/ftlpu-compile.exe","--opt","$build/compiler/ftlpu_opt.exe","--case",$case,"--target-config",$target)
  python -B compiler/tests/connected_tensor_handoff_test.py @test --out "tmp/$run-saved"
  python -B compiler/tests/connected_tensor_handoff_test.py @test --out "tmp/$run-fresh" --fresh-plan
}
```

本地使用的 Python 包为 PyTorch 2.14.1 CPU、NumPy 2.3.5、safetensors 0.8.0。FFN 入口使用 2 个线程，Attention 使用 1 个。Torch 对照取本次导出包的 `validation/reference_0.npy`，不沿用其他机器的误差统计。归档保存前端清单、数值参考、实际 trace、ICU、输出和运行日志。权重和大型运行产物不随源码入库。
