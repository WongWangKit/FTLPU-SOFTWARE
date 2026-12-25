# H3 第 0 层 FFN 通过 PyTorch 和公共 Planner 生成 NVX2 程序

## 范围和精度

本次复现已有高利用率配置。MiniMax-H3 DiT 第 0 层，官方 BF16 权重子集，固定的合成调制后输入。输入和输出均为 BF16 [320,5376]，双分支投影宽度 28672，隐藏宽度 14336，无持久状态。范围不含调制、残差、Attention、其他层或完整视频生成。

W1 按 [Up, Gate] 分半后分别做 320 × 320 分块 W8，W2 连续分块。显式保留尺度和反量化权重的 BF16 舍入，矩阵乘按原生顺序做 FP32 累加。Gate 使用直接 Sigmoid，激活和随后与 Up 相乘分别保留 BF16 边界。两种 W1 网格有 22,944,649 个 INT8 码值不同。普通连续量化和稳定 SiLU 的 [NVX1 结果](h3-frontend-20261224.md) 继续单列，不用于计算本次迁移的加速比。

**硬件范围为 MAX FIFO 的实验列程序配置**。4 个 MXM，16 个 VXM 算术槽，固定目标摘要 `ab2cd9ebc585`。配套 CModel 具有全列专用运算、列式 FP32 输入输出和页保持能力。硬件 JSON 的摘要不足以证明二进制支持这些特性，需同时核对构建参数及工具摘要。本轮未改硬件或 CModel。

## 入口与职责

1. [PyTorch 权重层和激活](../../compiler/tools/ftlpu_frontend/block_linear.py) 表达独立量化域和直接 Sigmoid。常规 SiLU 与连续量化保留原行为。导入器识别完整的计算链，在 Kernel 记录 `ftlpu.rhs_independent_halves` 和 `ftlpu.silu_algorithm`。模型不填分页、流水或端口参数。
2. [公共策略选择](../../compiler/src/Dialect/Kernel/Transforms/GatedProjectionStrategy.inc) 核对分支次序、舍入和生产消费关系，根据硬件能力和分页策略选择物理实现。区域划分直接读取同一选择。无法保持指定计算语义时拒绝编译。只有旧 Kernel 的兼容读取仍解析实验开关。
3. Plan 记录列程序和投影选择。物理 Tensor 分配、Stream、Schedule 和设备发令沿用公共路径。调用记录为 `ffn_subgraphs=0`，没有进入独立 FFN 子图入口。旧脚本仅保留参考、重评和审计，手写图、Kernel 拼接和策略注入已移除。

## 验收

| 同一硬件和工作量 | 拍数 | MXM Compute | VXM 有效槽 | 有效 MAC |
| --- | ---: | ---: | ---: | ---: |
| 存档专用入口，含外存 | 331,175 | 55.43897% | 2.21031% | 54.54325% |
| PyTorch 公共入口，含外存 | 331,175 | 55.43897% | 2.21031% | 54.54325% |
| 存档专用入口，净 | 193,108 | 95.07633% | 3.79062% | 93.54020% |
| PyTorch 公共入口，净 | 193,108 | 95.07633% | 3.79062% | 93.54020% |

两次实跑使用相同的 215 个物理输入、1,530 + 765 个尺度、同一 runner 和同一目标。设备二进制往返序列化后仅 541 处绑定与时间线名称不同。22,589 行 Schedule 仅规范化名称、产物路径及旧入口显式策略属性。两次运行的 230 份实际 ICU 导出二进制、105 页传输记录和输出均一致。

- 总窗口从首次装载开始到最后输出就绪，区间 [0,331175)。设备调用 [13189,331175)。初装 13,189 拍，诊断回读另计 15,440 拍。
- 净窗口只扣除调用内明确等页且两类单元均无有效运算的 124,878 拍。保留片上传输、交接、空闲和已重叠的传输。按 4 个 MXM 和 16 个 VXM 的逐拍流水统计，占用分别为 734,400、117,120 槽拍。两类算术同时活跃 17,695 拍。有效 MAC 按 3 × 320 × 5376 × 14336 除以 4 × 320² × 窗口拍数。
- 输出 1,720,320 项与独立原生 W8 参考逐位相同。与 PyTorch W8 的差异为 11,556 项，相对 L2 为 0.00017987176，最大绝对误差为 32。相对未量化 BF16 参考的 L2 为 2.69528%，有 1,397,456 项超原阈值。未调整阈值，不能按原 BF16 精度验收。无主机算子。
- PT2 重读与 PyTorch 源模块核对输入、逻辑权重、语义 Kernel、Plan 和框架输出。Plan → Tensor → Stream → Schedule → 设备包逐段重放，215 个物理输入和包完全相同。另测 K=3520、H=2560 和 2816，两组分别为 14 页 8 帧与 16 页 9 帧，仅验证编译和重放。
- 42 项前端单测与 7 项指令导出检查通过。10 个语义和策略拒例、14 个旧计划篡改拒例分别通过，两套拒例有重复。普通配置与旧存档的同包情况见 `guardproof.json`。未运行完整视频、其他模型或 LPU32 设备回归。

[复现步骤](../../compiler/docs/vxm-columns.zh-CN.md#选择和重放) 给出所需编译选项和工具。用于验收的源代码为 SOFTWARE `18902af` 上包含并行改动的本地工作区。首次实跑工具为 `155c8f33a126` 和 `f53474d93fe1`。后续收紧一元 SiLU 的读取和 FP32 属性类型检查，编译器 `b2a3afcac152` 和 `e857313e5deb` 单独出包核对。使用同一实验 runner `c88cd0fef612` 和导出器 `abe5c97495e8`。

### 本地重放

在 SOFTWARE 根目录用具备 PyTorch、safetensors 和导入器依赖的 Python 运行。以下是本机验证用路径。其他机器需提供相同版本的工具、权重与输入。新输出目录须尚未存在。

```powershell
$b = 'tmp/front-plan-1224'
$out = "$b/reproduce"
$build = "$b/guard"
$rt = 'tmp/ffn-strict/b-all/runtime'
$target = '../FTLPU-CMODEL/config/ftlpu-max.json'
$weights = 'D:/Downloads/FTLPU-model-cache/minimax_h3_fl2va/block0_ffn'
$x = 'D:/Downloads/FTLPU-model-cache/minimax_h3_fl2va/ffn_s320_integrated/ffn.input.bf16'
$q = "$b/reproduce-reference"
python -B compiler/tests/h3_independent_w8.py --input $x --weights $weights --out $q
$opts = @('--weights',$weights,'--input',$x,'--target-config',$target,'--build-dir',$build,'--runtime-dir',$rt,'--out',$out,'--independent-gate','--reference',"$q/native_order_w8.f32")
python -B compiler/tests/frontend_h3_ffn_test.py @opts
python -B compiler/tests/frontend_gated_policy_test.py --case $out --build-dir $build --target-config $target --check-shapes
python -B compiler/tests/frontend_stage_replay_test.py --case $out --build-dir $build --target-config $target --evidence "$b/reproduce-stages"
python -B compiler/tests/frontend_h3_ffn_test.py @opts --execute
python -B compiler/tests/h3_vxm_column_test.py --case $out --target $target --check-rejections "$build/compiler/ftlpu-compile.exe" --reference "$q/native_order_w8.f32" --quantization-audit "$q/audit.json"
```

实测材料在 `results/minimax_h3_fl2va_lpu_max/public_lowering/attention_ffn/ffn_s320/frontend-nvx2-20261224`。其中 `actual/runtime.pipeline.csv` 为设备流水，`actual/task0/runtime_icu_programs/index.csv` 为指令索引。共享仓库仅保存文字结果和复现命令。缺少本机证据时不显示流水。
