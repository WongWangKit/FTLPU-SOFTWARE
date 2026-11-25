# DeepSeek V4.1 Flash layer2：第一步 mHC 入口

2026-11-18，固定结果目录：`results/deepseek_v41_flash_layer2_mhc_entry_prefill`。

## 范围与接口

独立入口子图，batch=1、seq=32、4 路残差流、hidden=5120。使用官方固定版本
`1bae0e1088993b9b82de08f59de5be5a34e42170` 的 layer2 `hc_attn_fn/scale/base`。
沿用已确认的 mHC BF16 策略：原 FP32 权重保留在导入目录，同时生成 BF16 RNE 权重；
激活、输入混合系数和输出边界为 BF16，投影累加、归一化统计和 Sinkhorn 中间值为 FP32。

输入 X `[32,4,5120]` 和 incoming_pre `[32,4]` 是四路不相同的独立测试数据，
没有声称来自已执行的 layer1。输出为合并后的 X_attn `[32,5120]`、
Hpre/Hpost `[32,4]`、Hres `[32,4,4]`，另导出归一化后的投影 `[32,24]` 供诊断。
X 是后续 attention 残差混合所需的原输入；本步骤不更新 KV 等持久状态。

不包含 attention 输入 RMSNorm、attention、本层 mHC post 展开和 FFN。

## 官方连接关系

官方 `Block.forward` 先从 X 生成当前 attention 分支的三组 mHC 系数，
再用**上一层 FFN 传来的 incoming_pre** 合并 X。当前生成的 Hpre 将供当前层 FFN 使用；
Hpost/Hres 在当前 attention 输出完成后用于展开和残差混合。
不能把新生成的 Hpre 误接到本次 attention 输入合并。

下一步是 `X_attn -> layer2.attn_norm -> Q/KV projection`。

## LPU 映射

普通 planar 排布，一条 32 元向量的 lane 对应 32 个 token；特征和 stream 作为向量行。
没有 distributed16，也没有以 host 算子替代设备计算。

|过程|运算和形状|映射|
|---|---|---|
|mHC 归一化统计|每个 token 对 20480 个元素求均方，再求 rsqrt|VXM 平方、沿特征行累加、乘 1/20480、加 epsilon、rsqrt；各 token 独立|
|混合系数投影|W `[24,20480]` × X^T `[20480,32]`|公共 BF16 MXM batch matmul；K 分成东西两侧各 10240，FP32 部分和合并后乘归一化因子，输出 BF16|
|Hpre/Hpost|24 个投影值中前 4 个和随后 4 个，分别 affine+sigmoid，再加 epsilon/乘 2|VXM；得到 `[32,4]` 两组系数|
|Hres|剩余 16 个投影值构成每 token 的 4×4 矩阵，稳定行 softmax 后执行官方 20 轮行/列规范化|VXM 的 add/max/exp/reciprocal/multiply 链；FP32 中间值，最终 BF16|
|四路输入合并|X_attn[t,d] = sum_s incoming_pre[t,s] × X[t,s,d]|VXM，首路乘法，后续三路乘加链；READ3D 重复读取紧凑系数地址，无需展开整张系数表|

投影的 24 个有效输出用 MXM 的 32 宽 tile 承载，8 个位置为填充。
复用 `MhcGraphLowering.inc` 和公共矩阵乘 lowering；本次仅为已有测试增加 `--stage entry`，
没有新增模型计算路径或硬件能力。

## 本次结果

数值阈值保持 relative L2 <1%、cosine >0.9999；所有输出通过。

|输出|相对 L2|
|---|---:|
|归一化投影|0.138068%|
|Hpre|0.127410%|
|Hpost|0.197155%|
|Hres|0.127924%|
|四路合并 X_attn|0，逐位一致|

Sinkhorn 保持官方有限 20 轮；本次 Hres 行和最大偏差为 0.037005，独立参考为
0.036947。验收比较同算法参考，并单列有限轮次的收敛程度，没有强称完全双随机。
导入时 BF16 策略相对原始 FP32 的差异另列在 summary.json 的
`cpu_bf16_policy_difference_from_original_fp32`。

500 MHz、51.2 GB/s 峰值 DDR、90% 调度效率：

- 首次输入/权重 C2C：127677 周期。
- 程序执行：81985 周期，0.163970 ms。运行中权重等待为 0。
- 从首次读入至计算完成：209662 周期，0.419324 ms。
- 诊断回读：56931 周期，0.113862 ms。
- 完整 trace：266593 周期，0.533186 ms。

该计时是模拟器数据通路周期，ModelSession 未计时的初始指令镜像加载不包含在内，
也不代表整层 TTFT。没有同条件旧 layer2 入口基线，不用 layer0 all-stage 测试宣称加速。
这是正确性基线；仍存在编译器安排的中间搬运，未宣称所有搬运或等待都已消除。

## 流水和实际 ICU

[完整 runtime 流水图](http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/results/deepseek_v41_flash_layer2_mhc_entry_prefill/runtime.pipeline.csv&v=layer2_mhc_entry_20261118)

[只看计算区间](http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/results/deepseek_v41_flash_layer2_mhc_entry_prefill/runtime.pipeline.csv&v=layer2_mhc_entry_20261118&start=127677&end=209662)

实际执行的指令来自 `actual.runtime.ftlpu` 和 `actual.pre_execution/`，导出至
`runtime_icu_programs/`；不是仅导出静态编译镜像。Viewer 原有 CSV worker 已成功解析
42316 个图形记录、27 个资源，完整 trace 终点与运行报告相同。

## 复现

在 `E:/timesintelli/workspace2/FTLPU-SOFTWARE` 执行：

```powershell
python compiler/tools/import_deepseek_v41_mhc.py --layer 2 --branch attn --cached-index tmp/deepseek41_official_index.json --output results/deepseek_v41_flash_layer2_mhc_entry_prefill/weights
python compiler/tests/deepseek_v41_mhc_test.py --build-dir build-ftlpu-vs2026-direct --target-config results/deepseek_v41_flash_layer2_compressor_prefill/target_config.json --weights results/deepseek_v41_flash_layer2_mhc_entry_prefill/weights --output-dir results/deepseek_v41_flash_layer2_mhc_entry_prefill --stage entry --tokens 32 --hidden 5120
node tools/pipeline_viewer/validate_runtime_csv.cjs results/deepseek_v41_flash_layer2_mhc_entry_prefill
```

summary.json 保存命令、输入输出契约、硬件参数、编译器/runner/program 签名及数值结果；
weights/provenance.json 保存每个官方张量的来源、范围和校验值。
