# Wan2.2-TI2V-5B 第 0 层在 LPU32 上的 FFN 前验收

使用标准配置 `ftlpu-lpu32.json`，4 个 superlane、每个 8 lane，500 MHz，DDR 峰值 51.2 GB/s。输入、权重与 MAX 测试相同，隐藏宽度为 3072，24 个头，每头 128 维，文本长度为 512。整图从固定种子的 hidden、投影后的文本和时间条件开始，终点为调制后的 FP32 FFN 输入，无持久状态。

### 整图验收记录

120 token 的首版排程在首个可换页区间需要 2,432 个 VXM 指令槽，目标深度为 2,048。在 LayerNorm 和 RoPE 的中间结果落入 MEM 后声明换页点，下一次翻译把剩余超限定位到交叉注意力区间，其中一条 MXM compute 队列需要 110,165 个槽，目标深度为 65,536。两个数字都是单个不可拆区间的容量需求。随后给不带 RoPE 的 RMSNorm 也加了可换页边界。静态排程不提供端到端实测时延。

两个入口都保留了同一官方 checkpoint 的 revision、摘要和同精度参考阈值。只有执行得到 FFN 输入、完成数值比对并记录 `status=passed` 才算整图通过。[120 token 验收状态](pre_ffn_120/integrated/summary.json) · [360 token 验收状态](pre_ffn_360/integrated/summary.json) · [120 token 区间容量记录](pre_ffn_120/probe/after_norm_drain.log)

补上交叉注意力 RMSNorm 的换页边界后，两个长度的整图均生成了通过物理容量检查的 raw-macro 程序。120 token 有 55,046 个物理调度域，二进制往返解码校验比对了 127,364,452 次 FU 发射。360 token 有 164,742 个物理调度域，比对了 265,092,300 次 FU 发射，送入 CModel 的二进制与通过指令校验的文件 SHA-256 相同。两档整图均在自注意力 Q 的 RMSNorm/RoPE 输出阶段触发运行时保护。120 token 在逻辑周期 1,152,648（token96.output），360 token 在 3,255,342（token352.output）。编译器声明可以换载 iMEM 时，CModel 检测到 FU/SR 仍有在途计算数据，两组均未写出 FFN 输入。MAX 的 PV 权重预取版本通过同一端点验收，120 和 360 token 的输出就绪时间分别为 1.333113 ms 和 2.598802 ms。[120 token 指令校验](pre_ffn_120/integrated/ftlpu-translate.log) · [360 token 指令校验](pre_ffn_360/integrated/ftlpu-translate.log) · [120 token 运行日志](pre_ffn_120/integrated/compiled_stage_file_runner.log) · [360 token 运行日志](pre_ffn_360/integrated/compiled_stage_file_runner.log)

### 独立设备用例

单头从同一组官方权重参考记录的 Q/K/V 开始。Q/K/P/V 以 BF16 进入 MXM，32 维分块内及跨块均按硬件顺序 FP32 累加。各头的 context 与该 CPU 参考逐项相同。下表的输出就绪周期包含初始输入和换页，诊断回读另计。

| 视频 token | Attention | 输出就绪（拍） | iMEM 换页次数 | iMEM 换页（拍） | 实际流水图 | 实际 ICU 程序 |
|---:|---|---:|---:|---:|---|---|
| 120 | 自注意力 | 77,857 | 0 | 0 | [流水](pre_ffn_120/self_attention_head0/pipeline.html) | [队列](pre_ffn_120/self_attention_head0/runtime_icu_programs/index.csv) |
| 120 | 交叉注意力 | 232,363 | 0 | 0 | [流水](pre_ffn_120/cross_attention_head0/pipeline.html) | [队列](pre_ffn_120/cross_attention_head0/runtime_icu_programs/index.csv) |
| 360 | 自注意力 | 399,920 | 1 | 2,521 | [流水](pre_ffn_360/self_attention_head0/pipeline.html) | [队列](pre_ffn_360/self_attention_head0/runtime_icu_programs/index.csv) |
| 360 | 交叉注意力 | 522,836 | 2 | 15,640 | [流水](pre_ffn_360/cross_attention_head0/pipeline.html) | [队列](pre_ffn_360/cross_attention_head0/runtime_icu_programs/index.csv) |

120 token 的自注意力输出投影含 bias，通过 W8 数值验收，动态搬入 5 个权重页，共 9,437,184 字节，输出在 663,872 拍就绪。[数值与运行记录](pre_ffn_120/self_output_projection/summary.json) · [流水图](pre_ffn_120/self_output_projection/pipeline.html)

360 token 的同一输出投影也通过验收。五个权重页共 9 MiB，输出在 1,944,265 拍（3.889 ms）就绪。[数值与运行记录](pre_ffn_360/self_output_projection/summary.json) · [流水图](pre_ffn_360/self_output_projection/pipeline.html) · [实际 ICU 程序](pre_ffn_360/self_output_projection/runtime_icu_programs/index.csv)

各用例的周期分项和参考偏差如下。独立用例各自搬入边界张量，其时延不能相加作为整图运行时间。最后两列为相对 L2 误差。

| 视频 token | 用例 | 输入搬入（拍） | 计算（拍） | 指令换页或权重等待（拍） | 诊断回读（拍） | PyTorch W8 | FP32 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 120 | 自注意力第 0 头 | 7,569 | 70,288 | 0 | 5,080 | 0.0327% | 2.269% |
| 120 | 交叉注意力第 0 头 | 22,336 | 210,027 | 0 | 5,092 | 0.0839% | 2.865% |
| 360 | 自注意力第 0 头 | 21,965 | 375,434 | 2,521 | 15,202 | 0.0205% | 2.490% |
| 360 | 交叉注意力第 0 头 | 27,305 | 479,891 | 15,640 | 15,208 | 0.1230% | 3.875% |
| 120 | 自注意力完整输出投影 | 35,474 | 607,297 | 21,101 | 48,628 | 0.0020% | 2.131% |
| 360 | 自注意力完整输出投影 | 105,549 | 1,817,677 | 21,039 | 131,334 | 0.0027% | 1.915% |

### 相同输入与 MAX 的对照

逐字节核对了四组单头图的输入常量，测试形状和精度相同。下表使用两档各自配置的频率和带宽，比较从初始搬入到 context 就绪的实测时间。

| 视频 token | 第 0 头 | LPU32（ms） | MAX（ms） | LPU32 / MAX 时延 |
|---:|---|---:|---:|---:|
| 120 | 自注意力 | 0.155714 | 0.016837 | 9.25× |
| 120 | 交叉注意力 | 0.464726 | 0.032203 | 14.43× |
| 360 | 自注意力 | 0.799840 | 0.045319 | 17.65× |
| 360 | 交叉注意力 | 1.045672 | 0.049759 | 21.01× |

### 复现

从 `FTLPU-SOFTWARE` 根目录用已配置的 LPU32 Release build 和已有官方参考运行，将 `120,9` 替换成 `360,33` 即可切换视频长度。

```powershell
$n,$frames = 120,9
$dir = "results/wan2_2_ti2v_5b_lpu32/pre_ffn_$n"
$ref = "results/wan2_2_ti2v_5b_lpu_max/pre_ffn_ref_qkp_bf16_frames$frames"
$opts = @("--build","build-ftlpu-vs2026","--target","../FTLPU-CMODEL/config/ftlpu-lpu32.json","--reference",$ref)
python compiler/tests/wan_pre_ffn_test.py @opts --out "$dir/integrated"
foreach ($a in "self","cross") {
    python compiler/tests/wan_bf16_attention_test.py @opts --attention $a --out "$dir/${a}_attention_head0"
}
python compiler/tests/wan_qkv_runtime_test.py @opts --branch self_out --endpoint bias --out "$dir/self_output_projection"
```
