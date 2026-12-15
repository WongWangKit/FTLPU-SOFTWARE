# 模型测试产物的本机管理

在 FTLPU-SOFTWARE 根目录运行。使用 Python 3.9 及以上和 Git，原位压缩还需要 Windows NTFS 和系统自带的 compact.exe。报告写入已忽略的 out/artifact-lifecycle/。每台机器独立判断实际拥有的产物，不需要网络、服务器或共享 CSV。

## 日常检查

```powershell
python tools/artifact_lifecycle/lifecycle.py scan --run results/w1_native_overlap
python tools/artifact_lifecycle/lifecycle.py scan
```

第一条只检查指定运行目录，多个目录可重复给出 --run。第二条做全量检查。命令生成同名 Markdown 预览和 JSON 计划，文件名为 UTC 时间，报告正文为本地时间。剩余磁盘空间低于 50 GiB 时提示预警。日常只生成清单，无后台任务。候选大小按文件逻辑长度统计，不保证能腾出相同的物理空间。

按 results 和 tmp 的一级子目录划分运行。根目录散放文件、其他仓库、正式工具链、模型目录和本机 out 不在清理范围内。遇到链接、嵌套仓库、依赖、模型、权重等目录时跳过相应子树并保护所属运行。报告里跳过的内容不计入容量。

## 为产物确定用途

| 场景 | 识别线索 | 默认动作 |
|---|---|---|
| 正在运行、需要特别保留 | .lpu-active 或 .lpu-keep | 整个运行保留 |
| 验收材料 | acceptance*.json 或 .lpu-acceptance | 保留 |
| 性能对照 | comparison.json、baseline、before 标识或 .lpu-baseline | 保留 |
| 状态表关联 | 工作簿快照、用例 JSON 中出现运行路径，含流水图参数和批注 | 保留 |
| 实测或参考材料 | summary.json、provenance.json、实际流水图、ICU、golden 或 reference | 保留 |
| Git 记录 | HEAD 或索引中包含此运行下的文件 | 保留 |
| 临时调试 | tmp 中的运行或带 debug、scratch、smoke、probe 标识的运行，且没有更高优先级依据 | 按下表处理 |
| 未识别 | 缺少以上依据 | 等待人工判断，不处理 |

这些是存储保护依据。目录归入验收材料或性能基线，不证明结果正确或当前版本已验收。目录可能有多个信号，分类只展示优先级最高的一项。将正式产物和临时输出混放时，整组都会被保护。

创建临时测试时优先使用 tmp/本次运行名/，把构建缓存放在内部 CMakeFiles 或 *.dir 目录。做性能对比时保留对照版本、配置、结果和证据。没有标准摘要的运行，可以创建空白标记文件，例如在运行目录内放 .lpu-baseline。长任务用 .lpu-active，在结束后移除该临时标记，未正常退出时先核实状态。不同机器请基于各自工作区进行保护。

## 明确要求清理时

| 动作 | 运行目录最近一次更新 | 允许处理 |
|---|---|---|
| compress | 至少 14 天 | 未压缩且不小于 1 MiB 的 .mlir、.csv、.json、.log、.map。原路径保留，执行前后校验 SHA-256 |
| clean | 至少 30 天 | 仅 tmp 下 CMakeFiles 或 *.dir 中的 .obj、.pch、.ilk、.iobj、.ipdb、.dtmp。删除后需重新编译 |

阈值在 lifecycle.py 的 POLICY 中。按整组目录和文件的最新修改时间判断。工具不删除 results 中的文件，也不删除权重、脚本、可执行程序、CSV 或 ICU。应用前停止对应写入任务。检查预览的目录分类和每项候选路径，使用 scan 输出的计划文件名，省略目录。

```powershell
python tools/artifact_lifecycle/lifecycle.py apply <计划文件名.json> --action compress
python tools/artifact_lifecycle/lifecycle.py apply <新计划文件名.json> --action clean
```

上面两条是独立操作示例，尖括号及其中内容整体替换。执行一项后重新 scan 并核对新计划，再决定下一项。计划限本工作区和 24 小时内使用。工具重新读取 Git、状态表和相应目录，检查候选、大小、时间和保护条件。路径含链接、硬链接或文件变化时跳过或停止。日志按文件记录开始和完成。执行过程不是事务，已完成项不会自动撤销。如遇中断，先查同目录的 JSONL 日志，再扫描。NTFS 压缩可以通过系统 compact.exe /U 对单个文件解除。

完成后重新执行 scan，检查可用空间，再用以下命令复核本地状态表和流水图入口。若有文件本就不在本机，以清理前后差异为准。

```powershell
python tools/model_status/status.py validate
python tools/model_status/status.py build
```

工具测试命令为 `python tools/artifact_lifecycle/test_lifecycle.py`，只使用临时 Git 仓库，硬链接测试需要所在文件系统支持创建硬链接。
