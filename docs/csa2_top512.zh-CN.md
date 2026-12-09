# CSA2 精确 Top-512 的 LPU32 CModel 验证

输入是单次查询对应的 `N` 个 FP32 索引分数和隐含的全局行号 `0..N-1`。返回 `min(N,512)` 个 U32 行号。分数越大越优先，同分时行号越小越优先。验证器先检查分数排名，再检查最终按行号升序输出的结果。测试覆盖正负零、次正规数和正负无穷，输入约定排除 NaN。

## 编译器接入 · Indexer 与 Top-512

`ftlpu-opt` 从规范 StableHLO 子图分别识别 `ftlpu.kernel.indexer_score` 和 `ftlpu.kernel.top512_indices`。前者匹配 BF16 输入扩展到 FP32 后的点积、ReLU、头权重乘法及跨头求和。后者匹配对分数和原始位置做稳定降序排序、截取前 512 项、再按位置升序输出。

`ftlpu-compile` 支持分别降低这两个 kernel，也支持直接相连的单函数。CSA2 执行计划包含 Indexer 的 MXM/VXM 分块程序和首轮 Radix 指令片段。后续 Radix 轮由运行时根据每轮选桶记录继续调度。连接执行时，VXM 把 FP32 分数写到 West SRAM bank 0 的 slice 40–43，Radix 从同一地址读取。合成用例的中间分数在最终索引回传后才读回做诊断。

当前目标是 LPU32 的 local SXM，支持已转为 BF16 的查询和索引键。候选数支持 512～16,384 且按 128 对齐，头数支持 4～32，维度支持 32、64、96 或 128。验证入口 `csa2_indexer_radix_test --compiled` 加载编译产物并提供与 v0.1 相同的固定输入。

```powershell
cmake --build build-csa2-compiler --target ftlpu_compile ftlpu_opt csa2_indexer_radix_test
python compiler/tests/csa2_compiler_test.py --opt build-csa2-compiler/compiler/ftlpu_opt.exe `
  --compile build-csa2-compiler/compiler/ftlpu-compile.exe `
  --runner build-csa2-compiler/runtime/csa2_indexer_radix_test.exe --output out/csa2-compiler-e2e
```

全量回放逐项匹配 16,384 个分数和 512 个索引。Radix 往返仍为 181,393 个设备周期，装载 10 页。[编译器端到端验证结果](../results/csa2_top512/compiler_e2e_validation.json)

## v0.1 · Indexer 到 Top-512 的 CModel 原型

初版入口是 [csa2_indexer_radix_test.cpp](../runtime/tests/runtime/csa2_indexer_radix_test.cpp)。Host 生成固定种子的合成 E2M1 查询、索引键与头权重，将查询和键反量化为 BF16。LPU 用 MXM Direct16 计算逐头点积，VXM 做 ReLU、加权与跨头归约，FP32 分数直接写入四个 SRAM 字节平面。随后，4 位 Radix Select 读取这些平面并返回 512 个升序 KV 行号。

`fused-radix` 把每轮分桶、跨 lane 累加、选桶与 C2C 回传放在同一段中，依据各 ICU 的 i-MEM 容量检查实际分页。Host 根据回传的桶、名次和候选数决定更新掩码、压紧或提前结束。保存用例在第 4 轮首次压紧，候选数降至 7。第 5 轮直接读回唯一候选的完整 FP32 分数，再用该阈值从原始输入提取全部 Top-512 行号。

| 16,384 候选、32 头、128 维 | 指令页 | 装载周期 | Radix 往返周期 |
| --- | ---: | ---: | ---: |
| 逐小程序装页 | 387 | 437,369 | 605,298 |
| v0.1 合并提交，单候选提前结束 | 10 | 44,372 | 181,393 |

另测得 MXM 打分 93,165 周期，VXM 跨头归约与写回 20,297 周期。表中计时从 FP32 分数已在 SRAM 开始，到最终索引回传至模拟 DDR 为止，包含参数 DMA、指令 DMA、设备执行和 C2C。Host CPU 与访问模拟 DDR 暂存区的时间未计入。16,384 个分数、实际执行的 5 轮选桶及最终阈值均已和 CPU 参考核对，512 个索引也与旧版逐项一致。

| 集成阶段 | v0.1 状态 |
| --- | --- |
| DeepSeek V4.1 Flash 前端导入 | CSA2 官方权重、模型图和缓存输入尚未接入。本用例使用合成输入。 |
| Kernel IR 与图识别 | CSA2 模式匹配及 Indexer、Top-K、稀疏注意力的编译器级连接尚未接入。 |
| 后端 lowering 与执行 | 测试程序用 C++ 构造 MXM、VXM、SXM、MEM、C2C 的 `BinaryProgram`，经现有 runtime 和整机 CModel 装载执行。编译器到这些程序段的 lowering 和模型级调用仍待接入。 |
| 完整 CSA2 注意力 | learned KV 压缩、Full/Reindex/Reuse 的缓存所有权、按 Top-512 动态取 KV，以及与局部窗口合并后的主注意力尚未在此链路验证。 |
| 索引精度 | Host E2M1 → BF16 路径已验证。原生 FP4 索引数据通路与反量化待接入。 |

在已配置 C++20 工具链的环境中，从仓库根目录复现。默认从相邻的 `FTLPU-CMODEL` 目录读取模型代码和 LPU32 配置。

```powershell
cmake -S . -B build-csa2 -G Ninja -DFTLPU_BUILD_COMPILER=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-csa2 --target csa2_indexer_radix_test csa2_radix_select_test
ctest --test-dir build-csa2 -R '^csa2_(radix_select_|indexer_)' --output-on-failure
& .\build-csa2\bin\csa2_indexer_radix_test.exe 16384 32 128 mxm adjacent-verify defer=64 fused-radix
```

[初版完整测量](../results/csa2_top512/radix_fused_roundtrip_validation.json) · [逐小程序往返基线](../results/csa2_top512/radix_timed_host_roundtrip_validation.json) · [V4.1 Flash 整体适配阶段](../compiler/docs/deepseek_v41_flash_adaptation.md)

## 指令与中间结果

1. 把候选数补齐到不小于 16 的二次幂。补齐项的分数为负无穷，行号大于所有真实行号，即使真实分数也是负无穷，真实项也排在前面。
2. 每 16 项用现有 VXM Top-K 取满 16 项，以原始全局行号作为随分数传递的 32 位数据。再用 RCU 的稳定 `SELECT` 按同一顺序输出分数。后续每条记录都有分数和原始行号。
3. 相邻的有序段两两归并。把右段的 8 项块按相反顺序配对，再逐级缩短配对距离。每次用 RCU 把两个 8 项块排成 16 项，得到较大的 8 项和较小的 8 项。为了在不同块之间处理同分，先按行号排，再稳定地按分数排。每个键需要分别导出分数和行号，因此一次块比较需要 4 条 `SELECT`。
4. 一旦两边各有 512 项，第一次比较分开上下两半后，只为前 512 项继续发射后续排序指令。某个段已经排在第 513 名之后的项，在与任何其他段合并后也进不了前 512。
5. 最终按行号升序重排这批入选项。输出由 SRAM 中的块视图表示，每个视图给出行和起始 lane，调用方按顺序读取。归并计划只取决于形状，主机无需读取分数或中间排名来决定下一条指令。

整机路径按最多 32 个路由描述符分程序页，并在切页后保留数据 SRAM。513 项整机用例一共执行了 215 页，包含组内排序、归并和最终行号排序。使用 runtime 的直接程序加载模式，周期从每页装好开始计数，包含运行时的描述符读取和 ICU 发射。程序从 DDR 装页、输入初始化和读回验收的时间另计。

## 测量边界

目标为 `ftlpu-lpu32`，在 CModel 中启用现有可选 Routing 单元。整机模式逐周期运行整个模型。选用 `--isolated-merge` 时，组内排序仍走整机，随后的归并和行号排序仅对真实 RCU 状态机和它使用的 MEM 控制端口逐周期求值，直接提交同一批静态 SELECT 描述符。它省去 ICU 发射、描述符读取和无关部件的模拟。64 项随机输入分别用两种模式运行，整机的 RCU 忙周期和独立测得的周期均为 88,560。

| 输入 | 计时范围 | 16 项组内排序 | 分数归并 | 最终行号排序 | 归并数据 SRAM |
|---|---|---:|---:|---:|---:|
| 513，多处同分 | 整机 | 86,994 | 7,474,688 | 970,912 | 36,096 B |
| 513，多处同分 | 归并和行号排序仅计 RCU＋MEM | 86,994 | 6,798,848 | 896,992 | 36,096 B |
| 16,384，随机 FP32 | 归并和行号排序仅计 RCU＋MEM | 1,391,904 | 125,746,688 | 896,992 | 558,336 B |

数据 SRAM 按固定 bank 布局所占的完整物理行计算，一行为 32 B。设 `G = 补齐后的候选数 / 16`。双缓冲的分数和行号占 `16G` 行，构造行号比较键的常量占 `G` 行，临时分数和行号占 8 行，四种 lane 掩码共占 32 行，归并合计 `32 × (17G + 40)` 字节。组内 VXM 数据打包另预留 8,192 B，因此 16,384 项的整个程序共预留 566,528 B。统计范围是算子显式保留的数据 SRAM，指令存储器、描述符表和功能单元内部状态另计。当前分配器让全部输入片上驻留，在每个 bank 有 8,192 行的目标上，布局上限是 131,072 个分数。

## 复现

从 SOFTWARE 仓库根目录执行，确保同级目录包含本次配套的 FTLPU-CMODEL。在已配置 C++20 编译器和 Ninja 的终端中运行以下命令。Windows 的可执行文件带 `.exe` 后缀。

```sh
cmake -S . -B build-csa2 -G Ninja -DFTLPU_BUILD_COMPILER=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-csa2 --target csa2_top512_test routing_runtime_test
ctest --test-dir build-csa2 -R '^(routing_runtime_test|csa2_top512.*)$' --output-on-failure
./build-csa2/runtime/csa2_top512_test 513 ties
./build-csa2/runtime/csa2_top512_test 513 negative-infinity --isolated-merge
./build-csa2/runtime/csa2_top512_test 1024 cluster --isolated-merge
./build-csa2/runtime/csa2_top512_test 1025 ties --isolated-merge
./build-csa2/runtime/csa2_top512_test 16384 random --isolated-merge --dump-ids
```

每次运行都使用独立的 CPU 全排序参考逐项核对，两次比对都通过后才输出 JSON。去掉 `--isolated-merge` 可对指定规模做整机测量。`--dump-ids` 同时输出从 CModel SRAM 读回的完整最终索引。

## 独立 VXM 全局排名

第二种实现让每轮原生 `VXM TOPK` 看完整的 16,384 列。第一轮输出全局前 16 名，每轮更新有效性掩码，累计 32 轮取满 512 项。分数排名、轮间比较和最终行号排序都使用独立 VXM 指令。MEM 提供片上数据，SXM 转置、广播并排布字节流。单查询的分数在 32 个物理 lane 上复制，使第 16 名的分数和列号可以直接作为下一阶段所有并行比较的共同输入。

设本轮最后一个入选项是分数 `cut`、原始行号 `last`。对于位置 `i`，下一轮的准入条件为：

```text
score[i] < cut  或者  (score[i] == cut 且 i > last)
```

设备用两个输入取 Top-1 时，同分选择第 0 列。返回索引为 1 即表示第 1 列严格大于第 0 列。由此产生三个布尔量 `less = score[i] < cut`、`greater = score[i] > cut`、`later = i > last`。第四次比较得到 `later > greater`。SXM 将 `less` 和第四次比较结果放在同一个掩码字的两个字节里。VXM 的掩码判断是非零即有效，因此该掩码恰好满足上面的准入条件。在非 NaN 的 FP32 输入上，即便分数为正负无穷或存在大量同分，边界也具有确定的含义。

最后将 512 个已入选的全局行号按原始位置升序整理。本阶段的比较对象只有行号，使用 VXM 对每对 8 项块取满 16 项即可，无需维护分数和行号两个字段。全程通过真实的整机指令队列和 SRAM 运行。测试框架在计算前准备输入和常量，运行期间只读回结果做断言；下一页的地址、指令和形状与断言结果无关。

从前述 Ninja 构建目录执行：

```sh
cmake --build build-csa2 --target csa2_vxm_top512_test
./build-csa2/runtime/csa2_vxm_top512_test 16384 32 random
./build-csa2/runtime/csa2_vxm_top512_test 1024 32 ties
./build-csa2/runtime/csa2_vxm_top512_test 1024 32 equal
./build-csa2/runtime/csa2_vxm_top512_test 16384 32 layout
```

前三条可执行文件命令分别验证随机 FP32（含特殊值）、大量同分、所有分数为负无穷。每轮按分数排名核验，最后按行号升序核验。最后一条命令枚举各程序页的实际 MEM 地址和初始化占用的物理行，并检查每页编码的 i-MEM 容量。周期从每页指令直接装好开始，包含片上数据整理、掩码更新和各队列排空。模型上游产生索引分数、主机装页和 DDR 传输时间另计。

### 16,384 项整机实测

| 阶段 | 周期 |
|---|---:|
| 原始 FP32 分数排布到 VXM 输入 | 49,848 |
| 32 轮全局 Top-16 | 2,072,512 |
| 31 次轮间掩码比较 | 2,383,528 |
| 31 次掩码转置与广播 | 772,644 |
| 入选行号升序整理 | 205,637 |
| **合计** | **5,484,169** |

最终 512 个索引逐项匹配 CPU 全排序和旧方案存档。数据 SRAM 共占 4,657,408 B，其中原生 VXM 分数输入和掩码各占 2 MiB。所有 211 页均通过物理指令容量检查，单页最大指令存储为 15,564 B。旧方案的整个算子预留 566,528 B 数据 SRAM。

16,384 项旧方案记录的三个阶段合计为 128,035,584 周期，组内排序计整机，后两段计 RCU＋MEM。该数字与新方案整机周期之比为 23.35。另用同一组 1,024 项同分输入做完整整机对照，旧方案用 8,532,594 周期，新方案用 552,769 周期，周期比为 15.44，512 个输出索引一致。

[完整 512 个实测索引、分阶段计数与交叉核验](../results/csa2_top512/vxm_validation.json)

## 直接 Radix Select

算法每轮在当前 FP32 位前缀内计算累计桶计数，再缩小到包含第 512 名的桶。VXM 将原始字节解释为 FP32 次正规数的整数倍，用减法、Max 和逐 lane 累加实现各桶边界的计数。主机汇总部分计数并下发下一轮前缀。由于 MEM 地址仍为固定序列，VXM 会在所有轮次扫描原始输入，前缀掩码控制哪些数据参与计数。

最终阈值得出后，VXM 生成高于阈值和低于阈值的两个标记。主机用片上标记确定同分配额和提取地址，SXM/MEM 从原始行号数组提取，向数据 SRAM 顺序写出 512 个行号。主机在选择过程中读取 48,128 B 部分计数和标记。报告的周期为各页装好后的整机周期之和，涵盖设备端计算、前缀掩码和索引写回。主机操作、片上结果回传和装页的时间另计。

在 CModel 的同一组 16,384 项随机 FP32 输入上，4 位方案用 405,574 周期和 511,616 B 数据 SRAM 返回精确的 512 个索引。前缀掩码用 277,354 周期，分桶用 72,240 周期，最终阈值比较和索引写回共用 55,980 周期。整机设备周期和数据 SRAM 分别为全 VXM 排名方案的约 1/13.52 和 1/9.10。

| 单轮分桶输入 | 4 位周期 | 8 位周期 | 4 位数据 SRAM | 8 位数据 SRAM |
|---|---:|---:|---:|---:|
| 1,024 项，均匀或单桶 | 1,830 | 31,110 | 10,368 B | 41,088 B |
| 16,384 项，均匀 | 9,030 | 153,510 | 133,248 B | 163,968 B |

每个累计计数占用一行四字节平面 SRAM。一轮 4 位有 15 个边界，8 位有 255 个。在这种逐边界扫描实现上，实测周期相差 17 倍，而完整 FP32 选择的轮数只由 8 减为 4。

```sh
cmake --build build-csa2 --target csa2_radix_select_test
ctest --test-dir build-csa2 -R '^csa2_radix_select_' --output-on-failure
./build-csa2/runtime/csa2_radix_select_test 4 histogram 16384 uniform
./build-csa2/runtime/csa2_radix_select_test 8 histogram 16384 uniform
./build-csa2/runtime/csa2_radix_select_test 4 select 16384 random
```

[分桶、完整索引与 CModel 对照记录](../results/csa2_top512/radix_validation.json)

### 边界桶的片上压紧

压紧版从第二轮开始使用紧凑的片上分数数组。每轮输入已经共享上一轮的前缀，因此 VXM 只比较当前字节的桶边界。主机根据片上边界标记发出搬运计划，SXM/MEM 在片上按选中位置抽取分数，再用转置将每八项写成一个 tile。每个物理行有 32 项，两块 SRAM 交替接收压紧后的数据。计数掩码只处理末行的填充。某轮没有淘汰候选时，下一轮直接复用当前数组。最终筛选从原始分数和行号布局写出升序结果。

| 同一组 16,384 项随机 FP32 | 全行掩码 | 边界桶压紧 |
|---|---:|---:|
| 分桶 | 72,240 | 19,080 |
| 前缀比较、生成标记与压紧 | 277,354 | 58,072 |
| 最终阈值比较与索引写回 | 55,980 | 55,980 |
| 整机设备周期 | **405,574** | **133,132** |
| 数据 SRAM | 511,616 B | 458,752 B |

逐页解码分桶用的 MEM 宏后，分数读取行数从每个桶边界的 `512, 512, 512, 512, 512, 512, 512, 512` 变为 `512, 32, 3, 1, 1, 1, 1, 1`。8 轮共读取 61,440 或 8,280 个分数平面行。该统计专指分桶阶段的分数读取，搬运和最终筛选另计。边界比较用 1,816 周期，SXM/MEM 压紧用 56,256 周期。压紧版比基线多读取 27,175 B 主机控制标记，设备周期仍从程序页装好开始计数，主机处理、回传和装页时间另计。

```sh
./build-csa2/runtime/csa2_radix_select_test 4 compact 16384 random
./build-csa2/runtime/csa2_radix_select_test 4 select 16384 random
```

[片上压紧实测结果和 512 个索引](../results/csa2_top512/radix_compaction_validation.json)
