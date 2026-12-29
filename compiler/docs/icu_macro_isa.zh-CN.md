# ICU Macro ISA（当前实现）

本文记录通用 Macro 机制。当前 LPU32 的 MXM 另走原生 [NMX2 二维描述符](../../docs/lpu32_mxm_2d.zh-CN.md)，VXM 使用 NVX1。SXM 的转置入口按目标选择。

## 指令与队列

| ICU 队列 | 当前编码 | 物理 iMEM word | LPU32 Macro context |
| --- | --- | --- | --- |
| MEM，每 slice / bank 独立 | packed Macro + 同步/传输控制 | 96 bit | 256 bit |
| MXM Load / Compute / Parameter / Dequant / Backend | NMX2 | 32 bit | 每流 40 个上下文 |
| SXM Transpose | MEM 缓冲模式使用原生单次或循环，FIFO 模式另支持 packed Macro | 96 bit | 原生循环独占队列 |
| SXM Permute，与 Transpose 独立 | 原生单次或模旋转循环 | 96 bit | 原生循环独占队列 |
| VXM | NVX1 逐条配置或镜像内模板调用 | 32 bit | resident controller |
| C2C 与 common barrier | 原有传输/同步控制 | 96 bit | 不使用计算 Macro |

已移除独立的 Repeat2D、MEM/MXM 2D/3D 短包及长包、MEM WRITE_READ_2D、
STREAM_ND、MEM slice program、SXM tile program 和 SXM/VXM RUN_2D/RUN_3D。
旧产物需要重新编译；没有运行时将这些旧包转换为 Macro 的兼容执行器。
底层测试使用的单次 FU / Repeat1D helper 不代表编译器计算队列的另一种部署格式。
MEM_READ_SYNC、MEM_WRITE_SYNC、SYNC 等传输/同步语义保留。

## 编译与压缩

C++ Schedule 中的多维仿射域是编译器的数学表示，不是硬件 2D/3D ISA。
`MacroCommandMaterializer` 直接从这些域产生 `ftlpu.command.macro`：合并可展平轴，
按时间顺序划分剩余轴，解析 blocked 地址、weight-buffer 切换和末次 accumulator 行为。
无需先展开全部 FU 指令再反向压缩。MEM 读写对成为显式读 Macro 和写 Macro。

Macro 包含 FU 模板、起始周期、inner/outer 次数与周期步长，以及适用 FU 的操作数归纳。
这些是 Macro 自身的压缩字段，不是重新引入的 RUN_2D 或 READ_3D 指令。
物理编码使用 compact/extended 描述符、delta 字典及 run；最终重定位后再打包为 iMEM bitstream。
容器中的 semantic descriptor 数、物理 word 数和实际 FU issue 数分别统计，不能混为指令大小。

默认 `--icu-compression raw-macro`，`macro` 为同义参数。
`none`、`control` 和旧 `--mem-slice-program` 模式不再支持。
## MEM、SXM 和 VXM 的物理压缩

MEM 在最终重定位后可对相邻同模板的线性或二维地址序列合并描述符。带运行时专家参数绑定的程序保留描述符编号。普通紧凑头仍为 11 位，对角访问和 delay3 可使用 16 位扩展紧凑头，长模板保留。

在 MEM 缓冲模式下，SXM 的 T/P 队列分别发出 LocalTranspose 和 VectorRotate。一个循环在一个 96 位原生字内记录固定端口、内外层计数、内层间隔、外层周期以及可选的旋转步长和模数。外层每次重置到初始位移。循环内部不插入别的指令。FIFO 转置的 packed Macro 仍经原有的有界前端。

NVX1 可按镜像复用除起拍外全部字段一致的 24 字配置。模板调用可对相同配置的等间隔起拍作循环编码，每次调用都保持原有 resident 命令边界。物理存储按实际写入的模板、调用和镜像头计费。模板调用和原生 SXM 循环都要求配套解码器。

实现、计时和回归数据见 [LPU32 指令压缩](../../docs/lpu32_icu_compression.zh-CN.md)。

## 排程与同步约束

同一 ICU 队列只执行一条 Macro。后一条的首次 FU issue 必须晚于前一条末次 FU issue；
不能利用前一条内部空闲周期交错执行另一条 Macro。编译、打包和 CModel 都检查此约束。
前端可预取/预译码后续描述符；多个已缓存 context 不等于多个交错执行的 Macro。
超过物理窗口、带宽、iMEM 或 context 位宽时明确报错，不自动放宽硬件。

DDR/C2C 仍经 common barrier 与 MEM 同步传输控制协同；Macro 计算队列在 barrier 处同步。
执行导出的 ICU CSV 包括同步控制以及真正装载的 packed image；runtime pipeline 由实际 FU issue 产生。

## 验证与复现

关键回归覆盖 packed bitstream 往返与真实译码、FU 逐周期等价、SXM stream/map 字段、
重定位、同步分页、iMEM 容量、队列禁止交错、wide transpose 数值和原生 RoPE 数值。
`direct_raw_macro_cli_test` 覆盖默认/显式 Macro、Command/Kernel IR 入口与小 FFN 数值。

```powershell
ctest --test-dir build-ftlpu-r-direct --output-on-failure -R "macro_bitstream|macro_queue_link|direct_raw_macro|issue_inspector|sxm_binary|vxm_sequential"
```

CModel 单独构建后执行 `ctest --test-dir build-macro-only --output-on-failure`。
模型回归仍需同时检查完整输出、时延、runtime pipeline 和实际 ICU program。
本次 DeepSeek SWA 回归仅覆盖 seq32 的 attention 前端与 SWA core，不包含 mHC、输出投影或 FFN。
