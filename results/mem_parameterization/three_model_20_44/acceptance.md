# 三模型 MEM 配置数值验收

实际通过 **84 / 84** 项。

每半球 20/24/28/32/36/40/44 slices；每组 4 slices。Prefill seq32；decode 为当前 1 token，状态型测试接同配置实际 prefill 的非零历史。
Qwen3.5/GLM4 为已声明完整 decoder 层；DeepSeek 为已声明 mHC、attention 子图，未覆盖完整 MoE decoder。

| 测试 | 阶段 | 20 | 24 | 28 | 32 | 36 | 40 | 44 |
|---|---|---|---|---|---|---|---|---|
| Q35-L | prefill | [passed](../mem20/qwen35_linear/summary.json) | [passed](../mem24/qwen35_linear/summary.json) | [passed](../mem28/qwen35_linear/summary.json) | [passed](../mem32/qwen35_linear/summary.json) | [passed](../mem36/qwen35_linear/summary.json) | [passed](../mem40/qwen35_linear/summary.json) | [passed](../mem44/qwen35_linear/summary.json) |
| Q35-F-PLANAR | prefill | [passed](../mem20/qwen35_planar_full_attention/summary.json) | [passed](../mem24/qwen35_planar_full_attention/summary.json) | [passed](../mem28/qwen35_planar_full_attention/summary.json) | [passed](../mem32/qwen35_planar_full_attention/summary.json) | [passed](../mem36/qwen35_planar_full_attention/summary.json) | [passed](../mem40/qwen35_planar_full_attention/summary.json) | [passed](../mem44/qwen35_planar_full_attention/summary.json) |
| GLM-P-PLANAR | prefill | [passed](../mem20/glm_planar_prefill/summary.json) | [passed](../mem24/glm_planar_prefill/summary.json) | [passed](../mem28/glm_planar_prefill/summary.json) | [passed](../mem32/glm_planar_prefill/summary.json) | [passed](../mem36/glm_planar_prefill/summary.json) | [passed](../mem40/glm_planar_prefill/summary.json) | [passed](../mem44/glm_planar_prefill/summary.json) |
| DS-MHC | prefill | [passed](../mem20/deepseek_mhc/summary.json) | [passed](../mem24/deepseek_mhc/summary.json) | [passed](../mem28/deepseek_mhc/summary.json) | [passed](../mem32/deepseek_mhc/summary.json) | [passed](../mem36/deepseek_mhc/summary.json) | [passed](../mem40/deepseek_mhc/summary.json) | [passed](../mem44/deepseek_mhc/summary.json) |
| DS-NORM | prefill | [passed](../mem20/deepseek_norm/summary.json) | [passed](../mem24/deepseek_norm/summary.json) | [passed](../mem28/deepseek_norm/summary.json) | [passed](../mem32/deepseek_norm/summary.json) | [passed](../mem36/deepseek_norm/summary.json) | [passed](../mem40/deepseek_norm/summary.json) | [passed](../mem44/deepseek_norm/summary.json) |
| DS-SWA | prefill | [passed](../mem20/deepseek_swa/summary.json) | [passed](../mem24/deepseek_swa/summary.json) | [passed](../mem28/deepseek_swa/summary.json) | [passed](../mem32/deepseek_swa/summary.json) | [passed](../mem36/deepseek_swa/summary.json) | [passed](../mem40/deepseek_swa/summary.json) | [passed](../mem44/deepseek_swa/summary.json) |
| Q35-L-D | decode | [passed](../mem20/qwen35_linear_decode/summary.json) | [passed](../mem24/qwen35_linear_decode/summary.json) | [passed](../mem28/qwen35_linear_decode/summary.json) | [passed](../mem32/qwen35_linear_decode/summary.json) | [passed](../mem36/qwen35_linear_decode/summary.json) | [passed](../mem40/qwen35_linear_decode/summary.json) | [passed](../mem44/qwen35_linear_decode/summary.json) |
| Q35-F-D | decode | [passed](../mem20/qwen35_full_attention_decode/summary.json) | [passed](../mem24/qwen35_full_attention_decode/summary.json) | [passed](../mem28/qwen35_full_attention_decode/summary.json) | [passed](../mem32/qwen35_full_attention_decode/summary.json) | [passed](../mem36/qwen35_full_attention_decode/summary.json) | [passed](../mem40/qwen35_full_attention_decode/summary.json) | [passed](../mem44/qwen35_full_attention_decode/summary.json) |
| GLM-D | decode | [passed](../mem20/glm_decode/summary.json) | [passed](../mem24/glm_decode/summary.json) | [passed](../mem28/glm_decode/summary.json) | [passed](../mem32/glm_decode/summary.json) | [passed](../mem36/glm_decode/summary.json) | [passed](../mem40/glm_decode/summary.json) | [passed](../mem44/glm_decode/summary.json) |
| DS-MHC-D | decode | [passed](../mem20/deepseek_mhc_decode/summary.json) | [passed](../mem24/deepseek_mhc_decode/summary.json) | [passed](../mem28/deepseek_mhc_decode/summary.json) | [passed](../mem32/deepseek_mhc_decode/summary.json) | [passed](../mem36/deepseek_mhc_decode/summary.json) | [passed](../mem40/deepseek_mhc_decode/summary.json) | [passed](../mem44/deepseek_mhc_decode/summary.json) |
| DS-NORM-D | decode | [passed](../mem20/deepseek_norm_decode/summary.json) | [passed](../mem24/deepseek_norm_decode/summary.json) | [passed](../mem28/deepseek_norm_decode/summary.json) | [passed](../mem32/deepseek_norm_decode/summary.json) | [passed](../mem36/deepseek_norm_decode/summary.json) | [passed](../mem40/deepseek_norm_decode/summary.json) | [passed](../mem44/deepseek_norm_decode/summary.json) |
| DS-SWA-D | decode | [passed](../mem20/deepseek_swa_decode/summary.json) | [passed](../mem24/deepseek_swa_decode/summary.json) | [passed](../mem28/deepseek_swa_decode/summary.json) | [passed](../mem32/deepseek_swa_decode/summary.json) | [passed](../mem36/deepseek_swa_decode/summary.json) | [passed](../mem40/deepseek_swa_decode/summary.json) | [passed](../mem44/deepseek_swa_decode/summary.json) |

Q35-L / Q35-F-PLANAR：Qwen3.5-0.8B 的 layer0 linear / layer3 full-attention 完整 decoder 层；GLM-P-PLANAR：GLM-4-9B layer0 完整 decoder 层。
DS-MHC / DS-NORM / DS-SWA：DeepSeek-V4.1-Flash-1017 的 mHC、attention 输入/Norm/QKV、连接的 QKV/Norm/RoPE/SWA 子图；后缀 D 表示对应单 token decode。
Qwen/GLM 沿用 W8 权重策略；DeepSeek 投影使用原始 E4M3FN 权重与 E8M0 block32 scale。具体精度、阈值和输出误差见各格数值 summary。

`passed` 才表示数值和实际运行产物齐全；其他状态均未完成验收。
每格的工具链、回执、数值 summary、runtime pipeline 和实际 ICU program 路径见 [acceptance.json](acceptance.json)。

最终编译器：`v93`。84 项均完成同版本验证，实际执行产物 SHA-256 已封存于 acceptance.json。
