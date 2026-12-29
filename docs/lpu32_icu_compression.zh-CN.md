# LPU32 的 MEM、SXM 与 VXM 指令压缩

**11 项 P6/P7 配对用例全部通过，输出和持久状态逐字节一致。** 四个完整尺寸单层用例的 iMEM 装载减少 26.51%～50.88%，总周期减少 2.75%～10.37%。小 Q3 连续 P32+D1×3 的总周期减少 13.42%。GDN 加卷积的 D1 减少 27.53%。另有两个 DeepSeek 用例和一项图编译测试仍受整块转置限制，详见文末。

11 项扣除指令装载与启动后的净周期均未变。Q25 P32 节省 90,590 拍装载、12,346 拍启动，数据等待多 22 拍，合计少 102,914 拍。Q3 D1 的装载和启动原先占总周期 20.36%，Q25 P32 仅占 9.70%。Q3 D1 的指令流量也压缩得更多，因此总周期降幅更大。Q25 D1 的数据等待增加 421 拍，权重窗口利用率仍由 76.025% 升至 76.222%。每组权重页绑定及非指令流量相同，等待拍数受传输所处时段影响。

按实际对齐字节，四个完整尺寸单层用例中 MEM 均节省最多。SXM 字数降幅最大，原始占比则较低。GDN P32 主要受益于 VXM，768 条逻辑命令在启用字典的镜像中只需 8 个模板，VXM 字数下降 91.65%。小模型的整段 DDR 利用率有时下降，是因为指令字节下降比例超过了总周期降幅。

## 范围和验收口径

以 [P6](lpu32_mxm_2d.zh-CN.md) 留存的实际程序、输出和流水为基线。本轮用 P7 工具重编译、重放并执行，按输入、输出、持久状态和逻辑发令对齐。SOFTWARE 为 main 的 `96cdd01` 加本机 P4～P7，CModel 为 main 的 `3efb112` 加 P6～P7。共用 `config/ftlpu-lpu32.json`，500 MHz、51.2 GB/s、详细 DMA、BANKED DDR、MEM-buffered SXM、两台 MXM、16 个 VXM 槽。没有调整 iMEM、队列、写端口、DDR、FU 延迟或精度。新镜像要求配套解码器，旧版解码器不能直接使用。这里仅验证了 CModel，未验证 RTL 的面积、时序或模板读取端口。

- Q25、Q3 对应 Qwen2.5-1.5B、Qwen3-0.6B 的一个完整尺寸 decoder 层，沿用既有 Kernel IR 和合成 W8A16 数据。B1，激活、KV 和输出为 BF16，点积用 FP32 累加。输入和输出为 [T,H]，H 分别为 1536、1024，K、V 各为 [256,2,128]、[64,8,128]。P32 处理 32 个 token，D1 在各自 P32 的 KV 上追加一个。小 Q3 使用 H128 和 [64,1,128] 的 KV，另测同一会话连续 P32+D1×3。
- PyTorch GDN 双头递归模块使用 BF16 Q、K、V 和输出 [T,64]，FP32 门控 [T,2]、状态 [64,32]。带卷积的变体包含 BF16 输入 [T,32]、V [T,64] 和卷积历史 [3,32]。状态经 DDR 交接。未测正式权重、堆叠整模、其他上下文长度或其他硬件配置。

## 共用实现与限制

压缩发生在已校验 Schedule 之后。所有入口共用 C++ 物理镜像生成、容量检查和装载，按队列内容选择编码，不读取模型名、权重值或测试路径。模型仍须经公共 lowering 生成合法的队列。新格式不能让目标执行原本不支持的算子。

- **P7.0 装载跟踪**　[model_session.cpp](../runtime/src/runtime/model_session.cpp) 记录每个非空镜像的 `ICU.ImageLoad`，包含链号、队列、字数、请求、首尾数据、首尾写和提交偏移。四链可以同拍工作，按完整 `ICU.ProgramLoad` 区间计费，避免把并行区间相加。零数据控制目录的收尾单独计入总装载。可查写间隙和首数据延迟，未把它们全归为队首阻塞。
- **P7.1 复用现有循环**　[macro_bitstream.cpp](../runtime/src/runtime/macro_bitstream.cpp) 在重定位完成后评估原队列、线性合并、二维折叠及先合并再折叠。只合并模板、端口、标志及时间和地址增量匹配的连续记录，比较对齐传输量、物理字数和描述符数。内层最多 2048，外层最多 512。保留 VXM 原有 resident repeat 和每次接受边界，避免改变归约初始化、立即数、输出或舍入。
- **P7.2 MEM**　沿用 raw Macro 的形状和增量字典。对角读写和 delay3 可走保留操作码 2 引导的 16 位紧凑头，保留方向、形状、流号和标志。超出范围仍用长模板。CModel 的 `core/instruction_codec.hpp` 与 `icu/macro_bitstream_decoder.hpp` 通过原取指窗口解码。
- **P7.3 SXM**　[sxm_run_compression.hpp](../runtime/include/ftlpu/software/runtime/sxm_run_compression.hpp) 把静态 T/P 流的等间隔操作和模旋转编为每条 96 位的原生循环。内层 2～256 次，间隔 1～256 拍，外层最多 4096 次，周期最多 65535 拍。首拍发令，外层回到初始位移。保留不规则操作与尾部 NOP。FIFO、事件和已有 raw Macro 路径不混用。CModel 的 `sxm/native_packet.hpp` 与 `icu/distributed_queue.hpp` 更新单个活跃上下文。
- **P7.4 VXM**　共用 CModel 的 `vxm/program.hpp` 编解码，`system/icu.hpp` 安装镜像。NVX1 逻辑条数的高位选择字典。去掉起拍后，24 字完全相同才共享模板。调用用 2 字记录起拍、编号与次数，等间隔重复另加 1 字周期。模板和调用合计更小时才采用，保留普通 NVX1。按原接受拍逐次检查 ready、per-token 次数和归约边界。没有启用实验性 NVX2。
- **P7.5 装载与验证**　[icu_program.cpp](../runtime/src/runtime/icu_program.cpp) 仅在首组 iMEM 目标相互独立、对齐且无前序等待时，优先长镜像并按各链累积负载交错装载。不跨越控制、传输或原生计算分组。带运行时专家绑定的程序保留 MEM/SXM 描述符编号，避免重排后参数指向错误。容量检查和 [ICU 导出](../runtime/examples/icu_program_export.cpp) 采用相同物理编码。

## 计时和审计

总窗口从首次输入装载到最后输出就绪，末次诊断回读另列。净窗口取设备调用区间并集，扣除明确标记为页等待且两个计算单元均空闲的周期。两种利用率均取实际有效槽拍除以单元数乘窗口拍数。有效 MAC 以 2048 MAC/拍为峰值。外存数据等待列与指令装载分开，段间内部回读另计。P7 同时改变编码和独立镜像装载顺序，没有单独测量两项各自对总周期的贡献。

[独立审计](../tools/verify_lpu32_compression.py) 比较 MEM 发令拍、地址和标志，SXM 发令拍、操作数及队列时长，NVX1 每条逻辑命令，以及 NMX2 原始字节和五流发令。逐次校验对齐后的指令字节和装载流水，检查非指令 DDR 流量、权重页绑定、有效计算槽拍与数值。预执行搬运归入数据路径。延迟执行的 MEM_READ_SYNC 在装载时由两字同步包替为一字 NOP，两侧都按实际装载量记账。

## P6 → P7 实测

以下每行使用相同输入和参考。各列均按 P6 → P7 排列，计时单位为拍。

| 用例 | 总周期 | 变化 | 全部 iMEM 装载 | 装载变化 | Prime 与启动 | 外存数据等待 | 诊断回读 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q25 P32 | 3,745,226 → 3,642,312 | -2.75% | 341,682 → 251,092 | -26.51% | 21,782 → 9,436 | 30,770 → 30,792 | 4,063 → 4,072 |
| Q25 D1 | 1,993,256 → 1,902,206 | -4.57% | 224,532 → 141,532 | -36.97% | 12,920 → 4,449 | 24,978 → 25,399 | 171 → 171 |
| Q3 P32 | 1,391,621 → 1,291,894 | -7.17% | 206,674 → 111,166 | -46.21% | 9,031 → 4,751 | 25,739 → 25,800 | 2,851 → 2,676 |
| Q3 D1 | 1,133,247 → 1,015,682 | -10.37% | 221,713 → 108,899 | -50.88% | 9,008 → 4,467 | 24,397 → 24,187 | 133 → 133 |
| Q3 小 P32 | 131,399 → 119,483 | -9.07% | 25,420 → 13,799 | -45.72% | 988 → 685 | 9,568 → 9,576 | 370 → 370 |
| Q3 小 D1 | 93,865 → 80,174 | -14.59% | 27,275 → 13,896 | -49.05% | 980 → 669 | 9,396 → 9,395 | 62 → 62 |
| 小 Q3 P32+D1×3 | 415,656 → 359,886 | -13.42% | 109,115 → 54,654 | -49.91% | 3,928 → 2,692 | 37,736 → 37,662 | 63 → 63 |
| GDN P32 | 149,577 → 125,104 | -16.36% | 31,394 → 6,733 | -78.55% | 77 → 77 | 9,000 → 9,187 | 0 → 0 |
| GDN D1 | 7,482 → 5,970 | -20.21% | 3,082 → 1,679 | -45.52% | 55 → 55 | 954 → 845 | 329 → 306 |
| GDN+卷积 P32 | 238,831 → 201,921 | -15.45% | 46,870 → 9,960 | -78.75% | 88 → 81 | 4,097 → 4,106 | 0 → 0 |
| GDN+卷积 D1 | 43,701 → 31,671 | -27.53% | 17,060 → 5,012 | -70.62% | 55 → 55 | 1,331 → 1,349 | 724 → 726 |

### 实际装载字数与压缩率

各单元按 1 − P7 物理字数 / P6 物理字数计算，含镜像头。MEM 与 SXM 每字 12 B，VXM 与 MXM 每字 4 B。最后两列按每个镜像分别对齐到 32 B，计入 C2C 指令。未调用的单元标为 —。

| 用例 | MEM | SXM | VXM | MXM | 指令 DDR 字节 | 减少 |
| --- | --- | --- | --- | --- | --- | --- |
| Q25 P32 | 62,988 → 37,012 (41.24%) | 7,680 → 376 (95.10%) | 54,394 → 15,271 (71.93%) | 35,798 → 35,798 (0.00%) | 1,437,376 → 904,672 | 37.06% |
| Q25 D1 | 49,106 → 21,026 (57.18%) | 10,560 → 496 (95.30%) | 32,023 → 13,074 (59.17%) | 12,422 → 12,422 (0.00%) | 1,021,952 → 491,040 | 51.95% |
| Q3 P32 | 54,002 → 23,514 (56.46%) | 14,016 → 752 (94.63%) | 44,796 → 15,795 (64.74%) | 9,820 → 9,820 (0.00%) | 1,114,112 → 478,752 | 57.03% |
| Q3 D1 | 59,820 → 20,998 (64.90%) | 17,856 → 912 (94.89%) | 41,496 → 16,274 (60.78%) | 6,371 → 6,371 (0.00%) | 1,198,080 → 420,448 | 64.91% |
| Q3 小 P32 | 7,097 → 3,100 (56.32%) | 1,920 → 108 (94.38%) | 5,617 → 2,392 (57.41%) | 990 → 990 (0.00%) | 143,200 → 61,216 | 57.25% |
| Q3 小 D1 | 7,847 → 2,796 (64.37%) | 2,400 → 128 (94.67%) | 5,367 → 2,461 (54.15%) | 675 → 675 (0.00%) | 155,040 → 54,240 | 65.02% |
| 小 Q3 P32+D1×3 | 30,646 → 11,496 (62.49%) | 9,120 → 492 (94.61%) | 21,718 → 9,775 (54.99%) | 3,015 → 3,015 (0.00%) | 608,320 → 223,936 | 63.19% |
| GDN P32 | 4,216 → 4,188 (0.66%) | — | 19,203 → 1,604 (91.65%) | — | 128,544 → 57,888 | 54.97% |
| GDN D1 | 368 → 352 (4.35%) | — | 603 → 240 (60.20%) | — | 8,320 → 6,336 | 23.85% |
| GDN+卷积 P32 | 7,240 → 7,106 (1.85%) | — | 28,003 → 2,548 (90.90%) | — | 200,800 → 97,056 | 51.67% |
| GDN+卷积 D1 | 2,566 → 2,558 (0.31%) | — | 9,403 → 1,208 (87.15%) | — | 70,592 → 37,536 | 46.83% |

### DDR 数据量与时间窗口

整段 DDR 统计每次实际搬运的指令与数据，总字节除以总周期得到 B/拍，51.2 GB/s 对应 102.4 B/拍。权重窗口仅以预取批次的区间并集为分母。两者都受装载和排程变化影响。

| 用例 | MEM 指令 B | SXM 指令 B | VXM 指令 B | MXM 指令 B | 整段 DDR 字节 | 整段 GB/s | 整段利用率 | 权重窗口利用率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q25 P32 | 900,416 → 612,928 | 92,160 → 4,864 | 219,264 → 61,344 | 146,688 → 146,688 | 90,150,592 → 89,617,888 | 12.035 → 12.302 | 23.507% → 24.028% | 76.094% → 76.289% |
| Q25 D1 | 672,512 → 337,792 | 126,720 → 6,400 | 128,608 → 52,736 | 52,224 → 52,224 | 48,352,256 → 47,821,344 | 12.129 → 12.570 | 23.689% → 24.551% | 76.025% → 76.222% |
| Q3 P32 | 710,656 → 349,696 | 168,192 → 10,240 | 180,352 → 63,904 | 40,576 → 40,576 | 17,437,184 → 16,801,824 | 6.265 → 6.503 | 12.236% → 12.701% | 71.633% → 71.847% |
| Q3 D1 | 775,232 → 300,864 | 214,272 → 12,288 | 166,912 → 65,632 | 27,328 → 27,328 | 17,457,664 → 16,680,032 | 7.702 → 8.211 | 15.044% → 16.038% | 71.651% → 71.931% |
| Q3 小 P32 | 93,376 → 45,920 | 23,040 → 1,504 | 22,688 → 9,696 | 4,096 → 4,096 | 414,560 → 332,576 | 1.577 → 1.392 | 3.081% → 2.718% | — |
| Q3 小 D1 | 101,696 → 39,648 | 28,800 → 1,760 | 21,664 → 9,952 | 2,880 → 2,880 | 418,464 → 317,664 | 2.229 → 1.981 | 4.354% → 3.869% | — |
| 小 Q3 P32+D1×3 | 398,464 → 164,864 | 109,440 → 6,784 | 87,680 → 39,552 | 12,736 → 12,736 | 1,669,952 → 1,285,568 | 2.009 → 1.786 | 3.923% → 3.488% | — |
| GDN P32 | 51,712 → 51,456 | — | 76,832 → 6,432 | — | 726,560 → 655,904 | 2.429 → 2.621 | 4.744% → 5.120% | — |
| GDN D1 | 5,888 → 5,376 | — | 2,432 → 960 | — | 42,368 → 40,384 | 2.831 → 3.382 | 5.530% → 6.606% | — |
| GDN+卷积 P32 | 88,768 → 86,848 | — | 112,032 → 10,208 | — | 369,376 → 265,632 | 0.773 → 0.658 | 1.510% → 1.285% | — |
| GDN+卷积 D1 | 32,960 → 32,704 | — | 37,632 → 4,832 | — | 113,472 → 80,416 | 1.298 → 1.270 | 2.536% → 2.480% | — |

### P7 编码命中与实际写入

各列按执行次数累计。MEM 描述符只含 raw Macro，不含同步搬运。命中为增量字典命中次数。VXM 的逻辑命令包括全部镜像，模板与外循环只统计启用字典的镜像。最后四列是写入字数，同拍可以多条链并行。

| 用例 | MEM 描述符 | 紧凑扩展 / 长模板 | 字典命中 | SXM 循环 / NOP | VXM 逻辑命令 / 模板 / 外循环 | 链 0 | 链 1 | 链 2 | 链 3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q25 P32 | 305,568 → 38,630 | 12236 / 0 | 30584 | 188 / 188 | 2158 / 321 / 59 | 24269 | 108 | 57008 | 13184 |
| Q25 D1 | 168,588 → 26,952 | 12682 / 0 | 22062 | 248 / 248 | 1270 / 93 / 59 | 17372 | 56 | 22418 | 10426 |
| Q3 P32 | 85,156 → 32,760 | 14828 / 0 | 28650 | 376 / 376 | 1782 / 355 / 123 | 22195 | 284 | 14716 | 13814 |
| Q3 D1 | 87,176 → 34,934 | 18668 / 0 | 30980 | 456 / 456 | 1650 / 329 / 123 | 20706 | 168 | 10567 | 14242 |
| Q3 小 P32 | 5,552 → 4,289 | 1991 / 0 | 3716 | 54 / 54 | 223 / 58 / 18 | 3288 | 46 | 1440 | 1816 |
| Q3 小 D1 | 5,924 → 4,633 | 2465 / 0 | 4090 | 64 / 64 | 213 / 56 / 18 | 3115 | 28 | 1057 | 1860 |
| 小 Q3 P32+D1×3 | 23,324 → 18,188 | 9386 / 0 | 15986 | 246 / 246 | 862 / 226 / 72 | 12633 | 130 | 4619 | 7396 |
| GDN P32 | 15,104 → 13,576 | 0 / 0 | 13496 | — | 768 / 8 / 128 | 3698 | 0 | 2094 | 0 |
| GDN D1 | 472 → 392 | 0 / 0 | 312 | — | 24 / 8 / 4 | 416 | 0 | 176 | 0 |
| GDN+卷积 P32 | 24,516 → 22,780 | 0 / 0 | 22602 | — | 1120 / 18 / 128 | 5550 | 502 | 3004 | 598 |
| GDN+卷积 D1 | 6,840 → 6,148 | 0 / 0 | 5996 | — | 376 / 19 / 4 | 2400 | 76 | 1192 | 98 |

### P7 单镜像装载时序

各单元列为平均首数据等待拍数 / 累计写间隙拍数。首数据从发出请求算起。写间隙为单个镜像首写至末写的闭区间长度减去写入字数，再按单元累计。不同链可并发，等待和间隙不能直接相加推算总周期。控制尾拍为每次程序装载结束与最后一个非空镜像提交的差值之和。P6 没有同粒度事件。

| 用例 | 程序装载次数 | 非空镜像数 | MEM | SXM | VXM | MXM | C2C | 控制尾拍 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q25 P32 | 282 | 10,062 | 47.7 / 7,172 | 43.6 / 116 | 49.9 / 830 | 48.3 / 3,762 | 54.3 / 2,124 | 0 |
| Q25 D1 | 171 | 5,848 | 48.7 / 4,434 | 55.8 / 422 | 54.0 / 395 | 49.8 / 313 | 49.6 / 80 | 0 |
| Q3 P32 | 127 | 4,018 | 47.5 / 3,711 | 40.4 / 82 | 46.6 / 1,741 | 48.2 / 1,158 | 51.2 / 82 | 0 |
| Q3 D1 | 127 | 3,986 | 48.0 / 5,085 | 51.0 / 58 | 42.5 / 996 | 49.2 / 344 | 49.8 / 291 | 0 |
| Q3 小 P32 | 18 | 504 | 49.0 / 614 | 41.0 / 0 | 43.2 / 77 | 68.7 / 76 | — | 0 |
| Q3 小 D1 | 18 | 500 | 50.1 / 698 | 45.1 / 0 | 44.4 / 165 | 41.7 / 89 | — | 0 |
| 小 Q3 P32+D1×3 | 72 | 2,004 | 48.1 / 2,721 | 46.5 / 8 | 44.1 / 279 | 48.4 / 114 | — | 0 |
| GDN P32 | 1 | 81 | 47.4 / 2,273 | — | 46.0 / 280 | — | — | 2 |
| GDN D1 | 1 | 81 | 51.8 / 0 | — | 35.0 / 0 | — | — | 2 |
| GDN+卷积 P32 | 1 | 121 | 48.8 / 4,460 | — | 52.0 / 338 | — | — | 2 |
| GDN+卷积 D1 | 1 | 121 | 45.1 / 1,121 | — | 52.0 / 313 | — | — | 2 |

### 实际计算槽与计时分母

每个 MXM 程序都核对了五条流的逐拍操作。表中两种窗口均计入指令装载。扣启动后净拍为净分母减 ProgramLoad 和 ProgramStart，仍含片上搬运、执行与排空。前后槽拍完全相同，只列一次。

| 用例 | 总分母 | 净分母 | 扣启动后净拍 | MXM 槽拍 | VXM 槽拍 | MXM 总 | VXM 总 | MXM 净 | VXM 净 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q25 P32 | 3,745,226 → 3,642,312 | 3,714,456 → 3,611,520 | 3,350,992 → 3,350,992 | 1,465,344 | 158,692 | 19.5628% → 20.1156% | 0.2648% → 0.2723% | 19.7249% → 20.2871% | 0.2670% → 0.2746% |
| Q25 D1 | 1,993,256 → 1,902,206 | 1,968,278 → 1,876,807 | 1,730,826 → 1,730,826 | 48,864 | 21,668 | 1.2257% → 1.2844% | 0.0679% → 0.0712% | 1.2413% → 1.3018% | 0.0688% → 0.0722% |
| Q3 P32 | 1,391,621 → 1,291,894 | 1,365,882 → 1,266,094 | 1,150,177 → 1,150,177 | 495,616 | 108,028 | 17.8071% → 19.1818% | 0.4852% → 0.5226% | 18.1427% → 19.5726% | 0.4943% → 0.5333% |
| Q3 D1 | 1,133,247 → 1,015,682 | 1,108,850 → 991,495 | 878,129 → 878,129 | 19,584 | 29,820 | 0.8641% → 0.9641% | 0.1645% → 0.1835% | 0.8831% → 0.9876% | 0.1681% → 0.1880% |
| Q3 小 P32 | 131,399 → 119,483 | 121,831 → 109,907 | 95,423 → 95,423 | 6,656 | 11,978 | 2.5327% → 2.7853% | 0.5697% → 0.6266% | 2.7317% → 3.0280% | 0.6145% → 0.6811% |
| Q3 小 D1 | 93,865 → 80,174 | 84,469 → 70,779 | 56,214 → 56,214 | 720 | 3,690 | 0.3835% → 0.4490% | 0.2457% → 0.2877% | 0.4262% → 0.5086% | 0.2730% → 0.3258% |
| 小 Q3 P32+D1×3 | 415,656 → 359,886 | 377,426 → 321,729 | 264,383 → 264,383 | 8,816 | 23,120 | 1.0605% → 1.2248% | 0.3476% → 0.4015% | 1.1679% → 1.3701% | 0.3829% → 0.4491% |
| GDN P32 | 149,577 → 125,104 | 140,386 → 115,725 | 108,915 → 108,915 | 0 | 29,952 | 0.0000% → 0.0000% | 1.2515% → 1.4964% | 0.0000% → 0.0000% | 1.3335% → 1.6176% |
| GDN D1 | 7,482 → 5,970 | 6,528 → 5,125 | 3,391 → 3,391 | 0 | 936 | 0.0000% → 0.0000% | 0.7819% → 0.9799% | 0.0000% → 0.0000% | 0.8961% → 1.1415% |
| GDN+卷积 P32 | 238,831 → 201,921 | 234,528 → 197,611 | 187,570 → 187,570 | 0 | 44,864 | 0.0000% → 0.0000% | 1.1741% → 1.3887% | 0.0000% → 0.0000% | 1.1956% → 1.4189% |
| GDN+卷积 D1 | 43,701 → 31,671 | 42,370 → 30,322 | 25,255 → 25,255 | 0 | 1,960 | 0.0000% → 0.0000% | 0.2803% → 0.3868% | 0.0000% → 0.0000% | 0.2891% → 0.4040% |

### 数值、逻辑 MAC 与可复核证据

两组输入、输出与持久状态逐字节相同，表中只列一次对参考的误差。Qwen 的 KV 与原生计算顺序参考逐字一致，另列相对原始浮点参考的 K/V 不同字数。连续组各步按先后顺序列出。GDN 另查递归状态和卷积历史。

| 用例 | NRMSE | 输出最大绝对误差 | 参考 K/V 不同字数 | 状态 | 有效 MAC 总 | 有效 MAC 净 | P7 本机产物 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q25 P32 | 0.02640% | 0.00390625 | 1,653 / 596 | 原生 K/V 错字 0 / 0 | 19.5628% → 20.1156% | 19.7249% → 20.2871% | [流水](../results/lpu32_dma/p7-run/final/q25/prefill/pipeline.csv) · [程序](../results/lpu32_dma/p7-run/final/q25/prefill/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p7-run/final/q25/prefill/icu) |
| Q25 D1 | 0.03373% | 0.00390625 | 50 / 3 | 原生 K/V 错字 0 / 0 | 1.1487% → 1.2037% | 1.1633% → 1.2200% | [流水](../results/lpu32_dma/p7-run/final/q25/decode/pipeline.csv) · [程序](../results/lpu32_dma/p7-run/final/q25/decode/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p7-run/final/q25/decode/icu) |
| Q3 P32 | 0.04629% | 0.015625 | 5 / 13 | 原生 K/V 错字 0 / 0 | 17.8071% → 19.1818% | 18.1427% → 19.5726% | [流水](../results/lpu32_dma/p7-run/final/q3full/cache32/pipeline.csv) · [程序](../results/lpu32_dma/p7-run/final/q3full/cache32/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p7-run/final/q3full/cache32/icu) |
| Q3 D1 | 0.09528% | 0.0078125 | 5 / 13 | 原生 K/V 错字 0 / 0 | 0.6835% → 0.7626% | 0.6986% → 0.7812% | [流水](../results/lpu32_dma/p7-run/final/q3full/decode1/pipeline.csv) · [程序](../results/lpu32_dma/p7-run/final/q3full/decode1/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p7-run/final/q3full/decode1/icu) |
| Q3 小 P32 | 0.00755% | 0.00390625 | 0 / 0 | 参考 K/V 全部一致 | 2.5327% → 2.7853% | 2.7317% → 3.0280% | [流水](../results/lpu32_dma/p7-run/final/q3/cache32/pipeline.csv) · [程序](../results/lpu32_dma/p7-run/final/q3/cache32/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p7-run/final/q3/cache32/icu) |
| Q3 小 D1 | 0.00000% | 0 | 0 / 0 | 参考 K/V 全部一致 | 0.1111% → 0.1300% | 0.1234% → 0.1473% | [流水](../results/lpu32_dma/p7-run/final/q3/decode1/pipeline.csv) · [程序](../results/lpu32_dma/p7-run/final/q3/decode1/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p7-run/final/q3/decode1/icu) |
| 小 Q3 P32+D1×3 | 0.00755% / 0.00000% / 0.00000% / 0.00000% | 0.00390625 / 0 / 0 / 0 | 0 / 0 | 参考 K/V 全部一致 | 0.8761% → 1.0118% | 0.9648% → 1.1319% | [流水](../results/lpu32_dma/p7-run/final/chain/pipeline.csv) · [程序0](../results/lpu32_dma/p7-run/final/chain/prefill/result.runtime.ftlpu) · [程序1](../results/lpu32_dma/p7-run/final/chain/decode1/result.runtime.ftlpu) · [程序2](../results/lpu32_dma/p7-run/final/chain/decode2/result.runtime.ftlpu) · [程序3](../results/lpu32_dma/p7-run/final/chain/decode3/result.runtime.ftlpu) · [ICU](../results/lpu32_dma/p7-run/final/chain) |
| GDN P32 | — | 0 | — | 递归最大误差 0 | — | — | [流水](../results/lpu32_dma/p7-run/final/recurrence/ddr/producer/runtime.pipeline.csv) · [程序](../results/lpu32_dma/p7-run/final/recurrence/ddr/producer/actual.runtime.ftlpu) · [ICU](../results/lpu32_dma/p7-run/final/recurrence/ddr/producer/runtime_icu_programs) |
| GDN D1 | — | 0 | — | 递归最大误差 0 | — | — | [流水](../results/lpu32_dma/p7-run/final/recurrence/ddr/consumer/runtime.pipeline.csv) · [程序](../results/lpu32_dma/p7-run/final/recurrence/ddr/consumer/actual.runtime.ftlpu) · [ICU](../results/lpu32_dma/p7-run/final/recurrence/ddr/consumer/runtime_icu_programs) |
| GDN+卷积 P32 | — | 0 | — | 递归最大误差 0，历史错字 0 | — | — | [流水](../results/lpu32_dma/p7-run/final/history/ddr/producer/runtime.pipeline.csv) · [程序](../results/lpu32_dma/p7-run/final/history/ddr/producer/actual.runtime.ftlpu) · [ICU](../results/lpu32_dma/p7-run/final/history/ddr/producer/runtime_icu_programs) |
| GDN+卷积 D1 | — | 0 | — | 递归最大误差 0，历史错字 0 | — | — | [流水](../results/lpu32_dma/p7-run/final/history/ddr/consumer/runtime.pipeline.csv) · [程序](../results/lpu32_dma/p7-run/final/history/ddr/consumer/actual.runtime.ftlpu) · [ICU](../results/lpu32_dma/p7-run/final/history/ddr/consumer/runtime_icu_programs) |

## 复现和覆盖边界

- [编译器与设备](../tmp/dma-p7/guard.log)、[MoE](../tmp/dma-p7/moe.log)、[投影及 FFN](../tmp/dma-p7/extra-compiler.log)、[运行时](../tmp/dma-p7/guard-runtime.log)、[状态和搬运](../tmp/dma-p7/extra-runtime.log)、[导出校验](../tmp/dma-p7/exports.log)、[独立 CModel](../tmp/dma-p7/cmtests.log) 均有本机记录。上列各组分别通过 5、4、6、6、12、9、8 项。CModel 直接写入 SXM 循环字，检查连续发令、间隔发令、跨外层复位、后续指令及坏周期拒绝。软件侧另测 MEM 负步长、对角操作、delay3、绑定编号和 VXM 归约边界、非法编号、截断及周期溢出。
- Q25 P32 从 [Stream、Schedule、Command 重放](../tmp/dma-p7/recheck.log) 的镜像逐字节一致，拒绝了别名、分片数、SR 和 NMX2 字数错误。连接图经[保存 Plan](../tmp/dma-p7/verify-saved/check.json)和[重新规划](../tmp/dma-p7/verify-fresh/check.json)两条路径独立重放 Stream。[分页设备测试](../tmp/dma-p7/operator.log) 覆盖非整块 N、冷启动和转置 split-K，三项逐值相同，FFN 相对 L2 为 3.01544e-08，四项都观察到 MXM 与 WriteSync 重叠。
- 首次设备重放暴露了 MoE 专家模板按描述符编号绑定的问题，修复后重新构建并通过相关测试。11 项计时使用修复前已冻结的 P7 工具。它们均无运行时路由描述符。使用[最终构建复核程序](../tmp/dma-p7/check.cpp)重新生成[九项镜像](../tmp/dma-p7/match-nine.log)和[Q25 镜像](../tmp/dma-p7/match-q25.log)，共 819 次设备调用、27,326 个非空镜像均与实际导出的文件逐字节一致。未将重复生成镜像算作重新执行模型。
- **未通过的范围**　DeepSeek V4.1 缩小版 Pre-MoE，H64、FP8 权重和 E8M0 缩放，T32 与 B4 past3+1，均在 [P6](../tmp/dma-p6/ds.log) 和 [P7](../tmp/dma-p7/ds.log) 的整块转置宏物化阶段失败。独立的 BF16 矩阵乘加偏置测试 `nvx1_lowering_test` 在 [P6](../tmp/dma-p7/p6-nvx1.log) 和 [P7](../tmp/dma-p7/ctests.log) 也触发此限制。现有 `MacroCommandMaterializer.cpp` 只接受 FIFO 整块转置宏，MEM 缓冲架构要先安排局部转置、暂存和路由。问题发生在新格式编码之前。未切到 FIFO 或跳过校验，这些用例无可比较的时延和数值。

在 SOFTWARE 根目录的 MSVC 开发环境下，复用已配置的 LPU32 构建目录，详细 DMA 开启，DDR 为 BANKED。使用未占用的运行名，并保留 P6 基线。

```powershell
cmake --build out/dma29 --target ftlpu_compile ftlpu_opt -j 2
cmake --build out/dma29o --target compiled_stage_file_runner ftlpu_icu_program_export -j 2
$name = 'p7-recheck'
$run = "results/lpu32_dma/$name"
$cfg = '../FTLPU-CMODEL/config/ftlpu-lpu32.json'
foreach ($case in 'prepare','q25','q3full','q3','chain','recurrence','history') {
    pwsh -NoProfile -File tools/run_lpu32_dma_regression.ps1 $case -RunRoot results/lpu32_dma -RunName $name
    if ($LASTEXITCODE) { throw $case }
}
python -B -X utf8 tools/compare_lpu32_dma.py --before results/lpu32_dma/p6/final --after "$run/final" --models q25 q3full q3 chain recurrence history --out "$run/comparison.json"
python -B -X utf8 tools/verify_lpu32_compression.py "$run/comparison.json" --out "$run/compression.json"
python -B -X utf8 compiler/tests/test_native_icu_export_check.py
python -B -X utf8 compiler/tests/native_dma_overlap_test.py --compile "$run/tools/compiler/ftlpu-compile.exe" --opt "$run/tools/compiler/ftlpu_opt.exe" --runner "$run/tools/runtime/compiled_stage_file_runner.exe" --target-config $cfg --out "tmp/$name/operator"
cmake -S ../FTLPU-CMODEL -B out/dma-p7-cmodel -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release "-DCMAKE_CXX_FLAGS_RELEASE=/Od /bigobj /utf-8 /DNDEBUG" -DFTLPU_HARDWARE_CONFIG=../FTLPU-CMODEL/config/ftlpu-lpu32.json
cmake --build out/dma-p7-cmodel --target mem_delay3_test native_vxm_system_test sxm_mem_vector_rotate_test program_loader_test icu_queue_control_test icu_macro_schedule_test icu_raw_macro_decoder_test icu_sxm_tile_program_test -j 1
ctest --test-dir out/dma-p7-cmodel -R "^(unit.mem.delay3|subsystem.vxm.native|subsystem.sxm.mem_vector_rotate|subsystem.program.loader|unit.icu.queue_control|unit.icu.macro_schedule|unit.icu.raw_macro_decoder|unit.icu.sxm_tile_program)$" --output-on-failure
```

以下命令复现上述已知限制，当前返回非零。

```powershell
$env:PYTHONPATH = (Resolve-Path .cache/frontend-python).Path
python -B -X utf8 compiler/tests/fx_model_blocks_test.py --target $cfg --build "$run/tools" --out "tmp/$name/ds" --case pre_moe --case decode --decode-batch 4
python -B -X utf8 compiler/tests/nvx1_lowering_test.py --target-config $cfg --compile "$run/tools/compiler/ftlpu-compile.exe" --opt "$run/tools/compiler/ftlpu_opt.exe"
```

本机保留 [P6 基线](../results/lpu32_dma/p6/comparison.json)、[P7 工具哈希](../results/lpu32_dma/p7-run/tools/manifest.json)、[卷积历史组工具哈希](../results/lpu32_dma/p7-run/history-tools/manifest.json)、[数值与时延](../results/lpu32_dma/p7-run/comparison.json)、[物理字数、发令和流量](../results/lpu32_dma/p7-run/compression.json)。数值表链接指向各用例的实际流水、运行程序和 ICU 导出。
