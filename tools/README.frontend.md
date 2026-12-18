# Kernel IR 和 PyTorch 前端

编译入口是 FTLPU Kernel IR。构建编译器只需要项目指定的 LLVM、MLIR 和 CModel。
旧版非 Kernel 输入需要从原始模型重新生成，修改扩展名不能转换算子。
HF 模型和受支持的静态 ATen 图共用 `compiler/tools/kernel_ir.py` 中的投影、变形、偏置与激活构图逻辑。
`torch.export` 仍保存模型、权重和签名，供参考回放。以 `forward.meta` 的 `kernel` 字段区分是否生成了完整的 Kernel IR。

Triton Kernel 通过 TTIR 生成候选清单，使用 `--triton-kernels` 配合 Kernel IR 输入。
候选未命中时使用公共 lowering。编译期保留分块和分页，MEM/SXM 使用 raw Macro，
MXM/VXM 使用 NMX2/NVX1 原生镜像。硬件 3D Loop 已删除。

## 直接编译

在仓库根目录运行以下命令。将 build 和 target.json 换成本地构建目录和构建时使用的硬件配置。

```powershell
build/compiler/ftlpu_opt --input compiler/examples/smollm2_135m_ffn/ffn.kernel.mlir --pipeline ftlpu-kernel-to-tensor --output build/ffn.tensor.mlir
build/compiler/ftlpu-compile --input compiler/examples/smollm2_135m_ffn/ffn.kernel.mlir --target-config target.json --verify-icu-issues --output build/ffn.ftlpu
```

从 [Kernel 生成器](../compiler/tools/kernel_ir.py) 或已迁移的 [示例](../compiler/examples) 开始。
`ftlpu-verify-kernel` 校验 IR。原生投影和 FFN 通过 `ftlpu-compile` 生成 NMX2 和 NVX1，
查看伴随输出的 `.resource_plan.json` 可区分常驻和分页策略。分页程序用支持 C2C 的 ModelSession 执行。

## 从本地 HF 检查点导出

只在导出和参考回放时需要 PyTorch。可在虚拟环境安装
[Python 依赖](requirements.frontend.txt)，或在 Linux 使用 [安装脚本](setup_frontend_linux.sh)。
Windows 的 [WSL 启动脚本](run_frontend.ps1) 默认使用 WSL 默认发行版和 `/opt/ftlpu-frontend`。如需复用已有环境，可通过 `FTLPU_FRONTEND_DISTRO` 和 `FTLPU_FRONTEND_HOME` 指定发行版和 Linux 环境根目录。

复制 [配置示例](configs/smollm2_program.json)，将 model 指向本地检查点，离线时设置
`load_options.local_files_only` 为 true。在仓库根目录运行以下命令。

```powershell
python tools/export_hf_program.py --config local.json --output out/hf --verify-numerics
python tools/export_hf_program.py --validate-bundle out/hf
```

`functions/forward.pt2` 保存 PyTorch 导出的计算图，可用于参考回放。只加载可信来源的归档。
静态、单输出的 Linear、矩阵乘、SiLU 和同形状加乘子集还可生成
`functions/forward.mlir`。可用 `--backend-tool build/compiler/ftlpu_opt` 请求额外校验。
不支持的图在请求后端时会报错。导出归档成功本身无法证明模型可以在设备运行。

## 归档与后端选择

两种清单由同一个校验器读取。`tools/export_hf_program.py` 写版本 1，保存 `functions/forward.pt2`、权重与签名。`tools/export_hf.py` 写版本 2，保存 `capture.pt2` 与捕获签名。两者都能通过 `tools/run_saved_hf_bundle.py --bundle 目录` 重放已校验的可信归档。重放仅检查 PyTorch 参考结果。

指定 `--backend-tool` 后，版本 1 优先使用已生成的 Kernel MLIR，默认校验 IR。无直接 MLIR 的图和版本 2 通过 [ATen 导入器](../compiler/FRONTENDS.zh-CN.md)生成逻辑图，再调用同目录中的 `ftlpu-graph-compile`。版本 2 默认输出 Plan。视频 SDPA 要求显式指定 `--attention-precision bf16_qkp`。不支持的图在导入时报告失败节点。


## 编译链路回归

在已配置的 LPU32 FIFO 构建目录上运行以下命令。设备测试使用仓库内的 TTIR 候选清单和合成输入。
若要验证实际权重提取和参考回放，请在已安装 PyTorch 和 Transformers 的环境运行最后一条命令。

```powershell
cmake --build build --target ftlpu_compile ftlpu_opt ftlpu_icu_program_export compiled_stage_file_runner ftlpu_moe_run native_compute_image_test program_load_runtime_test imem_capacity_test weight_page_plan_test
ctest --test-dir build --output-on-failure -R "^(macro_domain_lowering|mem_macro_blocked_outer|native_compute_image|program_load_runtime|imem_capacity|weight_page_plan)_test$"
ctest --test-dir build --output-on-failure -R "^(native_projection_device|native_ffn_device|triton_native_device|triton_attention_device|triton_qwen_cache_device|triton_qwen_decode_chain|triton_moe_multi_panel|native_moe_plan|native_moe_tile)_test$"
python -B -m pytest -q compiler/tests/frontend_entry_test.py compiler/tests/frontend_bundle_test.py compiler/tests/frontend_weights_test.py compiler/tests/frontend_capture_test.py compiler/tests/frontend_decoder_profile_test.py
```

分段回归在编译器标记的排空边界切分 Macro，依次用 C2C 装载完整镜像。它验证跨段 SRAM 保留、装载顺序和非法切分拒绝。当前加载器不支持运行中追加镜像。
