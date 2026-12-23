# 实验性 VXM 列程序

两个仓库最初的列流水实验分支均为 `codex/vxm-columns-20261221`。SOFTWARE 基于 `b00a1ee` 及 H3 调度器、绑定阶段的本地增量，CMODEL 基于 `09374a5`。使用相同的 MAX JSON 描述片数、行数和时序。扩展只在构建时显式开启，禁止把实验结果计为基线硬件的成绩。

## 选择和重放

在 SOFTWARE 现有 MLIR 构建参数上添加以下选项，使用独立构建目录。CMODEL 路径必须指向配套工作树，所有编译和运行时目标共用同一宏。

```text
-DFTLPU_BUILD_COMPILER=ON
-DFTLPU_EXPERIMENTAL_VXM_COLUMNS=ON
-DFTLPU_CMODEL_DIR=<配套 CMODEL 工作树>
-DFTLPU_HARDWARE_CONFIG=<配套 CMODEL 工作树>/config/ftlpu-max.json
```

```powershell
cmake --build $build --config Release --target ftlpu_compile resident_stage_pair_runner ftlpu_icu_program_export
python -B compiler/tests/h3_vxm_column_test.py --kernel $kernel --target $target --compiler $compiler --out $out --runner $runner --exporter $exporter --reference $reference
```

使用原 S320 Kernel 和对应原生顺序的 BF16 文件或以 FP32 无损展开的 `.f32`。测试使用新目录，传入 `--legacy` 可生成未标记的对照组。省略运行工具时仅检查静态结果。输入为 BF16 [320,5376]，上投影 W8 [5376,28672]，输出投影 W8 [14336,5376]，输出 BF16 [320,5376]，无持久状态。测试只覆盖 FFN，未覆盖 attention、残差或整层。

函数标记 `ftlpu.experimental_vxm_columns` 选择新图策略。Plan 记录 `ftlpu.plan.vxm_columns`。只有单用途、同形状的 BF16 SiLU 和需要 FP32 计算的乘法可以形成该融合。物理绑定要求普通 planar 的两个镜像输入、一个镜像输出。编译器按依赖、功能单元时延、SR 跨列距离和超行数确定发令相位。Schedule 携带经验证的列程序，转 Command 时重验并与同一任务的普通 VXM 帧混合编码。实验指令使用 NVX2，纯旧帧保持 NVX1。

## 一遍的定义

每个向量的 Gate 和 Up 各送入 VXM 一次。中间值从列间寄存器转发，SiLU 结果经过 BF16 RNE 后重新扩展，最后一次乘法后再作 BF16 RNE。没有中间张量回写再进入 VXM。最终结果向另一半球的镜像复制、入口重排和后续 W2 仍计入总时延和流量。单遍不代表单拍，物理列数、指令帧数与算术占用分别核算。

|物理列|运算|
|---|---|
|2、3、4、5|求负、取最大值得到绝对值、乘 −0.5、EXP|
|6、7|同源平方得到 t，加 1 得到 d|
|8、9|计算 x·t，与 x 取最大值得到分子|
|11、12、13、14|r = reciprocal(d)，计算 d·r、2 − d·r 和修正倒数|
|15、0、1|分子乘修正倒数，加正零并舍入，乘 Up 后舍入|

列 10 空闲。15 到 0 的返回路径经过 15 段寄存器。输入延迟有上限，不能以普通 SR 任意缓存。ALU、LUT、端口、重复间隔、排空与镜像写回都参与验证。CModel 的指令级实验不证明 RTL 已实现或可在原频率收敛。

## 复核与边界

运行测试脚本后用同一 runner 的两份设备输出做独立检查。对照使用未标记 Kernel，实验使用同一 Kernel 开启列程序。H3 完整宽度的物理绑定顺序可能随排程改变，可先比较输入摘要的多重集合。保留 K 分组和累加顺序，物理链接器仍须证明每个激活字两侧的实际位置和端口。

```powershell
python -B compiler/tests/h3_vxm_column_evidence.py --candidate $new --baseline $old --reference $reference
cl /std:c++20 /O2 /EHsc /MD /DNDEBUG /DFTLPU_EXPERIMENTAL_VXM_COLUMNS=1 /I"$build/generated/include" /I"$cmodel/include" compiler/tests/h3_vxm_column_rounding.cpp "$build/runtime/ftlpu_cmodel_static.lib" /link /STACK:16777216
./h3_vxm_column_rounding.exe "$new/actual/task0/runtime_icu_programs/nvx2_0.imem.bin"
```

最后一项在独立 MAX 整机夹具中读取实测镜像的第一条列指令，将起点设为零，以固定的测试 MEM 地址检查全部 20 个超行。验证 Gate=0xbf80、Up=0x3f87 输出 0xbe92，以及正负零。整图性能只依据原始模型包的实跑流水。旧程序用 NVX1。开启列模式的程序需要配套 CMODEL，不能用于默认硬件的成绩。

## 投影流水实验

在列程序测试命令上附加 `--pipeline`，对应 Kernel 的 `ftlpu.experimental_vxm_pipeline` 和 Plan 的 `ftlpu.plan.vxm_pipeline` 两个 UnitAttr。未命中的图保留原路。单独开启流水、伪造属性类型、删除保存的策略或破坏窗口锚点都应拒绝。读取已有 Plan 时验证完整 K 组、输入依赖和相邻窗口，禁止在归约中间切入。

编译器按实体输入来源首次使用顺序提交 W1 的完整 ACC 链。有完整的 Down Projection 输入时，按原序优先提交就绪的 W2 链，与当前独立列程序共享窗口。物理分配优先让 W2 结果分带与列程序的两个输入分开，仍由原资源日历决定能否并行。锚点后首条列指令避开停点至本页权重就绪的闭区间。列指令按全部重复及最晚结果核对停点保护时间，两字节输入输出 SR 全程保留。旧可停顿指令仍按串行规则审核，证明失败时保留串行装载。

H3 的 W1 每个原生 W8 尺度覆盖一个 320×320 块。Up 的 14,336 列占 44 个完整字及 256 列。第一个 Gate 字取跨界字的后 64 列和下一字的前 256 列。把 Gate 平移到另一半球的整字边界，会让一个物理块需要两套独立尺度。整字对侧生产仍需跨字拼接，两侧各两颗 MXM 已同时生产四个输出字。因此该实验保留原页、原尺度和真实 FIFO 对齐，按依赖交错生产。未为两侧分别复制带零掩码的 W8 块，也未修改量化。

用同一配置分别运行无流水和有流水的列程序。复核完整 S320 时使用下列命令。输出包括每块 Up 和 Gate 的写入、就绪、首次读取与实际消费，及逐页停点、纯等待、链接 ICU 和实测窗口。W2 首算减 W1 末算为负时代表两个阶段交错，交错区的等待只能计一次。就绪时刻包含按硬件推导的末超行偏移。

```powershell
python -B compiler/tests/h3_vxm_column_overlap.py $serial $pipeline --require-live
python -B compiler/tests/h3_vxm_column_evidence.py --candidate $pipeline --baseline $serial --reference $reference
```

## 同半球 W1 配对与输入搬运

在上述流水配置上使用 `--pair-w1`，可将同一半球的两颗 MXM 分给 Up 与 Gate。再加 `--pair-overlap` 允许输入准备与后续独立的首个 K 页并行。两个开关均默认关闭，Kernel 和 Plan 必须记录相同的策略。复现时用三份全新输出目录，传入同一未标记的 Kernel、目标与原生参考。

```powershell
$common = @('--kernel',$kernel,'--target',$target,'--compiler',$compiler,'--runner',$runner,'--exporter',$exporter,'--reference',$reference,'--pipeline')
python -B compiler/tests/h3_vxm_column_test.py @common --out $pipeline
python -B compiler/tests/h3_vxm_column_test.py @common --pair-w1 --out $paired
python -B compiler/tests/h3_vxm_column_test.py @common --pair-w1 --pair-overlap --out $overlapped
python -B compiler/tests/h3_vxm_column_overlap.py $pipeline $paired $overlapped --require-live --require-paired
```

投影须来自外部 BF16 激活和带逐块尺度的 W8 权重，保留完整 K 累加，在末页转 BF16。行数等于物理字宽，每带四字，每半宽有正偶数个整字，余数为零或大于半字。其余形状沿用已有布局。配对后物理顺序为 E0、W0、E1、W1。每个 W8 字的所有 K 块尺度随字移动，在 SSA 引用中恢复逻辑列序。S320 的第 44 字含 Up 最后 256 列和 Gate 最初 64 列，它与第 89 字独立成带。完整带中的两颗同侧 MXM 在可广播时共读激活，最后一次 K 运算按共用结果端口的时序错开。核验应同时检查打包后权重和每行尺度，不能用物理文件同哈希代替逻辑等价。

输入搬运按真实依赖识别连续的两次 Gate FIFO 转置与一次 Up 跨侧镜像。三段保持原有相对时距，整组进入可容纳它的独立首 K 页。检查动态权重片、MEM 片互斥、上下游发令边界、双向 SR 与整段排空。保留所有停点，在链接时复核真实 C2C 端口。无合格窗口时保留串行位置。首 K 页内的转置和复制重叠与 MXM、VXM 有效算术同拍分开统计。

## 独立 MXM 返回流和单拍列流水

在相同的输入、W8 码、分块尺度与参考下，以下各项按顺序叠加。仅为实验构建，默认不开。Plan 中的选项必须与 Kernel 一致。

* `--split-results` 给每侧两颗 MXM 分别分配 SR44..47 和 SR40..43。W1 的两路 BF16 结果分别占各自前两条 SR，写同片不同 bank。两个权重流分别使用 24 和 26，两个单元共用激活。末次 K 也可广播。W2 写 FP32，保留对 MEM 和 ACC 的独立检查。
* `--aligned-weights` 在编译期分别打包两个逻辑半宽，按原 KN 的列号取 W8 码。S320 的半宽为 14,336，Gate 的每个完整 320 列先用原块尾部的 64 列，再用下一块的 256 列。Load 按列反向，故先反量化 256 再反量化 64。第二个参数装入空闲参数 bank，保持一次连续 Load。末字低 256 列有效，补零不参与导出。W2 直接读取已证实补零的完整物理字。该布局无需 SXM，原始未对齐布局仍保留 FIFO 路径。
* `--ii1` 在支持流水的 CModel 上每拍送入一行，保留特殊函数八级延迟、所有依赖与占用检查。每块一个 NVX2 帧，320 行各经过 15 级。SiLU 和最终门控乘积分别做 BF16 RNE。W2 的 36 帧另计。实验运行时可把超过同侧 RX 端口数的输入拆为多页，保持原有端口数。对照应使用同一运行时。
* `--local-inputs` 在同侧两个合法的 BF16 结果 bank 直接读取，同一字的四个输入字节使用东侧 SR32..35 或西侧 SR48..51。完整的 44 个块无额外输入复制，跨侧末块保留两次搬运。此模式仍经 MEM 存储。双半球均满速产生时每拍有两对结果，当前完整的单个列程序每拍消费一对，不能把普通 SR 当成可无限等待的队列。

实验分支为 `codex/vxm-columns-20261221`。使用 CModel ab87f22f 或兼容版本。沿用上文的实验编译器和运行时构建方法，使用原始无标记 Kernel 和各自独立的输出目录。

```powershell
$pair = @('--pair-w1','--pair-overlap','--split-results')
python -B compiler/tests/h3_vxm_column_test.py @common @pair --aligned-weights --out $ii8
python -B compiler/tests/h3_vxm_column_test.py @common @pair --aligned-weights --ii1 --out $ii1
python -B compiler/tests/h3_vxm_column_test.py @common @pair --aligned-weights --ii1 --local-inputs --out $local
python -B compiler/tests/h3_vxm_column_evidence.py --baseline $ii8 --candidate $local --reference $reference --require-same-runner --require-ii1 --require-local-inputs
python -B compiler/tests/h3_vxm_column_overlap.py $ii8 $ii1 $local --require-live --require-same-runner --require-aligned-weights --require-ii1 --require-local-inputs
```

完整 FFN 的核验包括 W1 原始码和尺度边界、W2 归约顺序、实际 ICU、SXM 发令、双窗口和逐项结果。单独的双 MXM 直送试验仅验证单侧链路，使用 BF16 减法。RTL 独立试验仅验证双 tile 的特殊函数单元。完整 FFN 的测量范围为 CModel。

## Up 和 Gate 分别量化的可选对照

权重来源为 MiniMax-H3 第 0 层的 BF16 子集。先按输出列切半，再在各自域内用同一 320×320 量化器。逻辑 W1 宽度保持 28,672，左右各 14,336 列。编译器将每半尾字补齐至 320，在每个 320×320 块上仅用一组尺度。保留原有 W2 及全部累加和舍入边界。

输入的 W1 MatmulOp 需要 `ftlpu.rhs_independent_halves`，函数需要 `ftlpu.experimental_vxm_independent_scales` 与对齐的配对策略，Plan 持久化 `ftlpu.plan.vxm_independent_scales`。原版和独立版恰有相同数量的逻辑尺度，不能仅靠大小区分。无此输入声明的旧图继续使用原版。原始输入和 W2 必须与 CPU 记录一致，原始和独立量化各自按专属 CPU 原生参考逐位核验。另列两种结果对同一 BF16 全链和 FP32 参考的误差。

```powershell
python -B compiler/tests/h3_independent_w8.py --kernel $kernel --weights $officialSubset --out $q
$run = @('--compiler',$compiler,'--target',$target,'--runner',$runner,'--exporter',$exporter,'--pipeline','--pair-w1','--pair-overlap','--split-results','--aligned-weights','--ii1','--local-inputs','--quantization-audit',"$q/audit.json")
python -B compiler/tests/h3_vxm_column_test.py @run --kernel $kernel --reference "$q/original_w8.f32" --out $old
python -B compiler/tests/h3_vxm_column_test.py @run --kernel "$q/kernel.mlir" --reference "$q/native_order_w8.f32" --out $new --independent-scales
python -B compiler/tests/h3_vxm_column_overlap.py $old $new --require-live --require-same-runner --require-local-inputs --require-ii1 --require-independent-scales
```

CPU 参考使用单线程 PyTorch。checkpoint.bf16 用 BF16 的线性层、SiLU 和逐项乘法计算。checkpoint_fp32.f32 将原模型参数扩展到 FP32 计算。两者均由本地生成。输入为已导出的 S320 BF16 调制边界，不覆盖上游调制。

## 同一投影窗口内的两次列调用

启用本侧输入和流水列后，新规划允许两个相邻、完整、各自输入已就绪的列调用共用外部激活投影的 ACC 末页。两个调用都须通过 localColumnPair 的逐元素来源校验，且生产者严格早于锚点。下游投影仍只接收一次调用。后者的 FP32 结果流比 BF16 占用更多反向 SR。

这一步只选择候选。物理调度仍检查实际绑定、存储寿命、MEM、VXM、SR 及动态权重预取。第二次调用可在第一次的镜像回写期间开始。按调用首拍对应实际 NVX2 命令，并独立检查两路输入、算术和镜像传输。共享窗口不保证与 MXM Compute 有效同拍，需单列流水交集。

沿用已保存的 Plan 顺序与窗口归属。只接受紧接锚点的第一块和满足相同本侧条件的连续第二块，跨页重挂必须拒绝。用上节 S320 两个入口测试，另可用 h3_vxm_column_overlap.py 在相同量化域内比较新旧排程。

## 公共屏障换页实验

从包含 CMODEL 提交 `d188800` 的源码构建运行时。SOFTWARE 的三个开关默认关闭。在 MAX 目标上同时指定 `-DFTLPU_EXPERIMENTAL_VXM_COLUMNS=ON`、`-DFTLPU_EXPERIMENTAL_VXM_FP32_IO=ON` 和 `-DFTLPU_EXPERIMENTAL_PAGE_HOLD=ON` 后，满足资格的混合程序可以在换页时冻结计算域。旧程序仍使用排空屏障。权重的接收队列与计算域必须互斥。公共屏障生效后，独立 C2C 继续推进，计算在页就绪后从原拍恢复。

编译器通过 Stream 保留列流水的必要配置。在物理排程阶段，`LoadedPanelPipeline.inc` 连接已装载的面板，`ColumnPageReduction.inc` 组织归并，`ElasticPageCuts.inc` 校验可用的换页边界。正式发令和运行时分别检查合法性。

H3 S320 完整 FFN 的对照见 [换页实测记录](../../model_status/reviews/h3-vxm-hold-ffn_s320.md)。在 SOFTWARE 仓库根目录执行以下命令复核两个本地归档。两个目录都需包含实际 ICU 和流水文件，或对应的证据压缩包。

```powershell
$base = 'results/minimax_h3_fl2va_lpu_max/public_lowering/attention_ffn/ffn_s320'
python -B compiler/tests/h3_page_hold_evidence.py --baseline "$base/vxm-sum-20261223/device" --candidate "$base/vxm-hold-20261223/device" --reference "$base/vxm-hold-20261223/reference.f32" --require-net-90
```

## 单块 Attention 与 NVX2 行流水

在实验配置 `FTLPU_EXPERIMENTAL_VXM_COLUMNS=ON` 下，给联合 Attention 的 Kernel 入口添加 UnitAttr `ftlpu.experimental_vxm_flash`。编译器只接受常驻旋转位置编码路径及单个完整的 key-major 查询与键块。测试形状为 MAX 的 S320、头宽 128。Plan 保存 `ftlpu.plan.column_flash`，缺失、伪造或类型错误均拒绝。未启用时沿用原策略。

QK 和 PV 在 MXM 上执行。中间块留在片上，NVX2 按 Key 遍历，向量每个 lane 对应一个 Query。每头有五条 320 行指令和两条单行指令。依次是缩放、最大值、减最大值后乘半并取 Exp 再平方、求和、倒数、一次修正、乘逆和并舍入为 BF16。指数链将前一级结果同时接到乘法的两个输入。单拍 Add 和 Max 的右端自引用通过末行输出实现轴零归约。所有指令的发起间隔为一拍，完整发令、受限延迟和排空仍按硬件检查。FP32 使用四个 SR，BF16 使用两个。

这是一块覆盖全部 Key 的实验。仍有片上的 FP32 分数、指数、BF16 概率和 FIFO 转置。没有引入跨块在线归一化，也没有在舍入前把概率乘进 V。多块支持需要独立审查归约次序及舍入误差。

按原 Kernel、MAX 配置及相同的 W8A16 输入分别执行 `ftlpu-compile --input-stage kernel --input kernel.mlir --target-config <MAX> --icu-compression raw-macro --sxm-architecture fifo --mxm-execution ws --require-resolved-handoffs --emit-plan --output plan.mlir`。第二次保留相同的目标参数，用 `--input-plan plan.mlir --emit-device-tasks --verify-icu-issues --device-task-inputs inputs.txt --output tasks.json` 替换生成 Plan 的参数。使用配套实验版 `resident_stage_pair_runner --package model.ftlpum inputs.txt actual` 和 `ftlpu_icu_program_export`。记录清单格式见 `compiler/tests/h3_flash_attention_evidence.py`，以该脚本对照两次实跑。基线和候选须使用同一 runner、目标和物理输入，并独立对照原生参考。

## Q/K 投影后的归一化与旋转

在 MAX 实验构建的独立 Q/K Kernel 入口设置 UnitAttr `ftlpu.experimental_vxm_qk`，Plan 保存 `ftlpu.plan.column_qk`。入口包含隐藏状态、位置、两组 W8 矩阵和 FP32 增益，输出两份 BF16。已验证的完整字形状为 S320，56 头，头宽 128。没有 V、Attention 或持久状态。未标注的 Kernel 保留原路径。

每头的七条 NVX2 命令执行增益乘法、平方和、单行归一化因子、缩放舍入、余弦乘法、正弦乘法及相加。平方和使用有序 FP32 加法反馈。归一化因子用列间转发复用方差与倒平方根初值，保留一次 Newton 修正的运算顺序。缩放结果以及旋转的两个乘积、最终加法各自按原位置舍入。旋转只处理前 96 维，剩余 32 维直通。

编译器根据真实来源确定头的就绪顺序，推迟到下一条独立投影链的末个 K 页时才允许交叠。中间页保留 ACC 依赖和预取。跨字头需要的聚合先完成。已绑定存储和时序仍检查 MEM 队列、SR 租约、动态权重和排空。按实际算术发令求交，不把窗口长度当作收益。

在软件仓库根目录，令 `$q` 指向 `results/minimax_h3_fl2va_lpu_max/qk_nvx2_s320`，令 `$cc` 和 `$target` 分别指向实验编译器和 MAX 配置。使用空的新输出目录，每次运行的实际命令与 SHA256 在两份 `audit.json` 中。

```powershell
python -B compiler/tests/h3_qk_columns_test.py "$q/baseline/kernel.mlir" tmp/qk-check --compiler $cc --target $target
python -B compiler/tests/h3_qk_columns_test.py "$q/baseline/kernel.mlir" tmp/qk-reference --reference-only
python -B compiler/tests/h3_flash_attention_evidence.py "$q/baseline" "$q/candidate"
```

第一项复编两版并验证四种非法 Plan。第二项需 PyTorch 和原始逻辑输入，使用原生顺序参考。第三项逐条核对两份实跑 ICU 与流水，检查两组输出、每头七步、发起间隔和逐页重叠。重新执行时要使用同一个实验 runner，在各自目录按 `--package model.ftlpum inputs.txt actual` 独立执行并导出已链接镜像。

### Q/K 独立回写与跨 K 页排程（仅编译）

在 MAX 的 NVX2 Q/K 入口额外指定 UnitAttr `ftlpu.experimental_vxm_split_results`。同侧 MXM 共读激活，分别经 SR44/45、40/41 回写两个 bank。三字尾页保留四字物理权重和原 scale，只启用三颗 MXM。每条 ACC 链按原序推进，只有前一个已完成列带的独立归一化和 RoPE 可以插入后续 K 页。优先让可直接读的头先行，给权重尺度和旋转表选择互不冲突的队列。行列指令的首采样按实际输入路径和完整 ICU refill 计算，沿用原有时序验证。无此标记时保留旧选择。

下面只比较编译后的排程。使用上述同一未标记 Kernel、MAX 配置和实验工具链，令 $export 指向 ftlpu_icu_program_export。输出目录须为空且尚未创建。

```powershell
python -B compiler/tests/h3_qk_columns_test.py "$q/baseline/kernel.mlir" tmp/qk-split --compiler $cc --target $target --split-results
& $export tmp/qk-split/candidate/task0.ftlpu tmp/qk-split/candidate/icu
python -B compiler/tests/h3_qk_static_trace.py tmp/qk-split/candidate tmp/qk-split/candidate/icu tmp/qk-split/trace.json
```

同图去掉 --split-results 另跑一次可得到 NVX2 原排程。静态分母为 [0,max_cycle+1)，VXM 按 16 列非旁路操作发令计。不能将静态数据替换进实跑双窗口，不含主机装载、运行时额外等待、最终排空和回读。尚待运行时数值验证。

### Q/K 乘积融合与可选 V 投影

实验 MAX，S320，W8A16。输入为 FP32 位置 [320,3]、BF16 隐层 [320,5376]、两套 i8 [5376,7168] 权重与分块尺度、两份 FP32 [128] 增益。Q/K 分别返回 BF16 [320,56,128]。可选的 V 读取同源第三套权重和尺度，导出原始 BF16 行视图 [17920,128]。无跨调用状态，也不包含注意力打分、softmax、PV 或输出投影。

在上述双返回策略上增加 UnitAttr `ftlpu.experimental_vxm_qk_products`。每头运行有序平方和、归一化系数、缩放、旋转四条 II=1 程序。缩放先做 FP32 增益乘法，再乘系数，结果舍入到 BF16。旋转前 96 维，东侧读原序与余弦，西侧读交换后的两组 48 行与带符号正弦。两个乘积分别舍入到 BF16 后相加并再舍入，尾 32 维沿用缩放结果。只对已证明来自双侧的独立端口分开检查。

给三输出图加 `ftlpu.experimental_vxm_qkv_overlap`，已有列带的头可进入后续完整 ACC 链的物理窗口。完整词的转置依然占用 SXM。V 的输出由双侧按银行交替导出，末 128 列只读东侧。保存的 Plan 必须匹配发起时的选择。以下命令中 $joint 指向原始 H3 S320 联合图的 kernel.mlir，仅提取 V 投影、转换和行视图。直接运行编译器时设置以上属性就能启用相应路径。

```powershell
python -B compiler/tests/h3_qk_columns_test.py "$q/baseline/kernel.mlir" tmp/qk-products --compiler $cc --target $target --split-results --fuse-products
python -B compiler/tests/h3_qk_columns_test.py "$q/baseline/kernel.mlir" tmp/qkv --compiler $cc --target $target --split-results --fuse-products --project-v $joint
foreach ($d in "tmp/qk-products/candidate","tmp/qkv/baseline","tmp/qkv/candidate") {
  & $export "$d/task0.ftlpu" "$d/icu"
  python -B compiler/tests/h3_qk_static_trace.py $d "$d/icu" "$d/trace.json"
}
```

静态分析从原始程序展开 Compute 和非旁路列操作，核对旋转的读址、系数舍入点和导出地址，末写取最后一条输出 MEM 发令的排他末界。原实验分支的 Q/K 为 180246 拍，四颗 MXM 34.71%。相同 QKV 图从 228061 降至 218909 拍，MXM 41.15% 提至 42.87%，K 末写 182962 早于最终 Compute 末界 218807。仍有 16087 拍 VXM 有效算术未被 MXM 计算覆盖。54 页各有 99 拍保护和 341 拍首算等待，当前分页下限 121680 拍，超过 80% 对应的 117300 拍。没有运行 CModel，数值及运行期双窗口均未验收。

### 合入 Stream 主线的静态复核

以 SOFTWARE `b26cb72` 合入 `4cf19eb`，配套 CMODEL `d188800`。MAX Release 开启 `FTLPU_EXPERIMENTAL_VXM_COLUMNS`，保持页冻结和终端投影归并实验开关关闭。使用当前编译器重新生成 Plan，按上面的命令重放和导出。

| S320 范围 | 静态拍数 | 四颗 MXM | 十六列 VXM | 有效 MAC | Q/K 末写超过末次 Compute |
|---|---:|---:|---:|---:|---:|
| Q/K | 178707 | 35.01% | 4.17% | 33.69% | 18721 拍 |
| QKV | 218909 | 42.87% | 3.40% | 41.26% | 0 拍 |

两图各有 448 个原生列帧、112 处旋转，分别核对 81 和 117 个输入。QKV 任务镜像与原实验分支逐字节相同。Q/K 独立任务从最后一组归一化开始的排程有变化。8 个非法 QKV Plan 均按预期拒绝。以上为离线 ICU 统计，不包含运行期等页和回读。没有执行完整 attention 或设备数值回归。
