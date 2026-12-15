# MiniMax-H3 条件编码和视频解码器第 0 层分段测试

这组测试使用官方 MiniMaxAI/MiniMax-H3 的固定 revision 和 LPU-MAX，范围不含 Omni DiT。权重按 320×320 分块量化为 W8，激活边界使用 BF16，矩阵乘累加、attention 分数和归约使用 FP32。每个阶段以经过校验的上一级 CModel 实际输出为输入，CPU 参考只用于比对。各段有额外的读取与装载，不能把各段时延之和当作连续推理时延。

## 输入与输出

- 条件侧使用官方文本 embedding 表的第 0 到 319 行，位置为 0 到 319。输入覆盖 320 个有效 token，不代表自然语言提示词。上游包含输入 RMSNorm、Q/K/V 投影、Q/K 逐头 RMSNorm 和纯文本 RoPE。context 从 64 个 Q 头、8 个 KV 头和 128 维头宽开始，输出 [1,320,64,128]。output 执行 O 投影和第一次残差，输出 [320,5120]。ffn 执行 RMSNorm、Gate、Up、SiLU、乘法、Down 和第二次残差，输出 [320,5120]。测试不更新持久 KV cache。
- 视频解码器输入为一个 7×16×16 latent 空间块的已验收 embedding，共 1792 个视频 token、4 个 register 和 1 个 CLS，宽度 2048。按行验证 Q/K/V 和按头验证非因果 attention 时，每个头均保留全部 1797 个 key。最终检查第 0 层的 attention、FFN 和残差输出。

## 重现

在 FTLPU-SOFTWARE 根目录执行。Python 环境需要 requests、PyTorch 和 NumPy。构建 build-max 时选择同一 MAX 配置并显式指定 FIFO。若本地已有历史 SHA256 为 602f5f4fdb0c2751a2b9f6744e459e01d6d35e8b198297e9883b76c4996a7fd7 的配置，可直接指定该文件。以下命令从 CModel 历史版本恢复该配置的 CRLF 字节，不修改 CModel 工作树。

```powershell
$root = 'D:/ftlpu-h3'
$target = "$root/ftlpu-max.json"
New-Item -ItemType Directory -Force $root | Out-Null
python -c "from pathlib import Path; import subprocess; Path('$target').write_bytes(subprocess.check_output(['git','-C','../FTLPU-CMODEL','show','a81c5b7^:config/ftlpu-max.json']).replace(b'\n',b'\r\n'))"
$rev = '12253298adb81e36757eabebb81d2ba1c0cc70cc'
$weights = "$root/weights/text_layer0_s320"
$visual = "$root/weights/visual_decoder_block0"
python compiler/tools/download_official_dense_layer.py --model minimax_h3_text_encoder_layer --revision $rev --embedding-rows 320 --output-dir $weights
python compiler/tools/download_official_dense_layer.py --model minimax_h3_visual_decoder_block --revision $rev --output-dir $visual
$entry = 'compiler/tests/minimax_h3_text_encoder_layer_test.py'
$base = 'results/minimax_h3_fl2va_lpu_max'
$source = "$base/text_encoder/projection_word_reuse_s320/shared"
$out = "$root/results/s320"
python $entry --target $target --source $source --stage block --weights $weights --out "$out/block" --emit-kernel
python $entry --target $target --source $source --stage context --out "$out/context"
python $entry --target $target --source "$out/context" --stage output --weights $weights --out "$out/output"
python $entry --target $target --source "$out/output" --stage ffn --weights $weights --out "$out/ffn"
python compiler/tests/minimax_h3_visual_block_chain.py --weights $visual --target $target --accepted-qkv "$base/video_vae/block0_7x16x16/segmented" --out "$root/results/s1797/segmented" --heads 4
```

若没有上述文本历史结果，可用 minimax_h3_text_encoder_qkv_test.py 传入 --stage rope --tokens 320 --weights、--target 和 --out 生成新边界。此入口还需要同一构建版本的 ftlpu_opt 和 ftlpu-translate。视频测试可省略 --accepted-qkv 重新执行六段 Q/K/V，仍需已通过的输入端 embedding。

## 验收

文本测试的 --emit-kernel 仅导出 Kernel IR，--compile-only 仅验证指令。只有实际执行后 summary.json 中 status 为 passed 才算通过数值验收。每段比较同精度独立硬件顺序参考，绝对容差 0.00002、相对容差 0.008，超限元素必须为零，相对 L2 不超过 0.001。fp32_same_input 表示同一分段输入的 FP32 对照。程序、流水和资源统计分别见 runtime_icu_programs/index.csv、runtime.pipeline.csv、pipeline.html 和 fu_utilization.json。统计使用含外存与扣除显式外存空等两个窗口，诊断回读单列。因果 attention 的有效 MAC 仅计可见的 query-key 对。
