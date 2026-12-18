# Kernel IR 和 PyTorch 前端

编译入口是 FTLPU Kernel IR。构建编译器只需要项目指定的 LLVM、MLIR 和 CModel。
旧版非 Kernel 输入需要从原始模型重新生成，修改扩展名不能转换算子。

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
