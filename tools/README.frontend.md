# Kernel IR 和 PyTorch 前端

编译入口是 FTLPU Kernel IR。构建编译器只需要项目指定的 LLVM、MLIR 和 CModel。
已有的 StableHLO 文件需要重新生成，修改扩展名不能转换算子。旧归档也需要重新导出。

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
Windows 的 [WSL 启动脚本](run_frontend.ps1) 沿用已有的发行版和虚拟环境目录。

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
