# Kernel IR 和 PyTorch 前端

编译入口是 FTLPU Kernel IR。构建编译器只需要项目指定的 LLVM、MLIR 和 CModel。
旧版非 Kernel 输入需要从原始模型重新生成，修改扩展名不能转换算子。
HF 配置、PyTorch 模块、ExportedProgram 和本地 PT2 均经 [统一 FX 导入器](../compiler/tools/ftlpu_frontend/importer.py) 生成 Kernel IR。
Bundle v2 使用 `manifest.json` 中的 `kernel` 字段索引已校验的 Kernel IR 和绑定。仅捕获的归档没有该字段。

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
python tools/export_hf.py --config local.json --output out/hf --capture-only --verify-numerics
python tools/export_hf.py --validate-bundle out/hf
python tools/export_hf.py --input-pt2 out/hf/capture.pt2 --output out/kernel --backend-tool build/compiler/ftlpu_opt
```

捕获可单独保存完整 HF 模型。最后一条仅适用于目前支持的静态图，遇到未支持的算子会报告失败。直接导出 Kernel 时省略 `--capture-only`，并通过 `--backend-tool`、`FTLPU_OPT` 或 PATH 提供 C++ 校验器。详见[统一前端说明](../compiler/FRONTENDS.zh-CN.md)。

新归档写版本 2。已完成数值对照并封存的版本 1、2 可信归档均可通过 `python tools/run_saved_hf_bundle.py --bundle 目录` 重放。此处校验 PyTorch 参考结果，设备执行需另行验证。
