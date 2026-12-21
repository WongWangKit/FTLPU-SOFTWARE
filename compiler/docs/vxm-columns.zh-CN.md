# 实验性 VXM 列程序

两个仓库的实验分支均为 `codex/vxm-columns-20261221`。SOFTWARE 基于 `b00a1ee` 及 H3 调度器、绑定阶段的本地增量，CMODEL 基于 `09374a5`。使用相同的 MAX JSON 描述片数、行数和时序。扩展只在构建时显式开启，禁止把实验结果计为基线硬件的成绩。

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
