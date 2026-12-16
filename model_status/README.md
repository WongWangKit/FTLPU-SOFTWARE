# 模型适配状态协作

默认看板与 Excel 展示 Qwen4-35B-A3B、DeepSeek V4.1 Flash 和 MiniMax H3。Qwen4、DS 分别验 LPU32 与 LPU-MAX，H3 只验 LPU-MAX。旧 Qwen2.5、Qwen3.5 的记录仍由校验器检查，默认不显示。矩阵以测试场景为行，按配置分别检查运行证据。[双配置命令与验收范围](../tools/model_status/REGRESSION.md)。

在 FTLPU-SOFTWARE 根目录操作。两台电脑使用同一 Git 分支的最新已合并状态。各自生成的文件在 out/model-status/，不用交换 Excel 或部署服务。版本差异以 Git 提交为准。HTML 在文件生成后可离线打开，无法自动取得另一台机器尚未发布的修改。

## 第一次使用

需要 Python 3.9 或更新版本。只看 HTML 不需安装依赖。Excel 导出及迁移另需 openpyxl，已验证 3.1.5，可用团队内网的 Python 环境。

```powershell
python tools/model_status/status.py validate
python tools/model_status/status.py build
```

打开 `out/model-status/index.html` 或 `out/model-status/LPU模型适配协作表.xlsx`。只要 HTML 可把 build 换成 html。刷新前请关闭正在使用的导出 Excel，生成后刷新浏览器。矩阵顶部数字随筛选变化，表底显示场景数与适用配置数。点击用例查看文件路径、复核、计时说明、批注和证据。MXM/VXM 及周期列按含外存值排序，缺失值排在末尾。

## 两个人如何分工

1. 先看 `git status --short --branch` 和 `git log -1 --oneline`。按团队现有流程同步状态分支，保留未提交的开发工作。未合并分支上的认领不会出现在另一方的看板。
2. 按模型、形状、硬件、精度和阶段检索，先核对公共算子与已有实现。用例键为 cases/ 下省略 .json 的相对路径。以下示例中请换成自己的负责人名称和实际任务。
3. 认领后及时发布小提交，再开始耗时开发。Git 没有跨机器实时锁。两人同时认领同一用例时，先核对最新提交并协调归属。禁止用强制推送或整份覆盖解决冲突。
4. 测试完成后只编辑本人负责的 JSON，填写描述、结论和实际验收证据。校验通过后重新生成两份快照。提交前逐个检查变更，避免带上其他工作。对方同步后运行 build 即可查看。
5. 其他人的记录需回归时，先列出受影响的用例并协调。交接前双方确认，再直接修改 tracking.owner 和 updated。用 git log -- 跟踪历史。

```powershell
python tools/model_status/status.py claim deepseek41/prefill/DS-L0 --owner "成员甲" --stage 回归验证 --next "核对新版本输出"
python tools/model_status/status.py claim deepseek41/decode/DS-L0 --owner "成员乙" --stage 数值验证 --blocker "等待对应配置"
python tools/model_status/status.py validate
python tools/model_status/status.py build
git diff -- model_status/cases/deepseek41/prefill/DS-L0.json
```

claim 只改指定记录的协作字段和当地日期，检查当前本地文件是否已被别人认领。解除阻塞可在 JSON 中将 blocker 改回空字符串。用例的源文件路径和内容决定归属，命令不执行 Git 拉取、提交或推送。

可直接交给 Codex 的日常指令如下。

> 遵守仓库 AGENTS.md 和 model_status/README.md。先检查工作区和最新已同步用例，汇报我负责的用例、相关重叠工作和阻塞。完成这次适配后，依据实测更新对应 JSON，标出待复核部分，运行 validate 和 build，再列出本轮应提交文件。不要代替他人更新或推送。

## 新增用例和模型

当前分组为 extra/qwen4、minimax_h3、deepseek41/prefill 和 deepseek41/decode。qwen25、qwen35 仅作历史归档。一个用例对应一种配置、形状和精度，变更条件需换 ID，例如追加硬件型号和序列长度。新增命令从空白结果开始，不继承其他用例的历史通过、链接或批注。

```powershell
python tools/model_status/status.py new extra/qwen4 Q4-EXAMPLE-S64-32 --model Qwen4-35B-A3B --scope "单层 prefill" --shape "B1 S64" --target LPU32 --precision W8A16
```

新增模型时，在 groups/ 下增加一个 UTF-8 文件，例如 `groups/example-prefill.json`，只写 `{"title":"Example Prefill"}`。标题使用唯一的合法 Excel 表名。将上面命令中的 extra/qwen4 改为 extra/example-prefill，指定实际 ID 和条件。连同组定义一起提交。新记录按 order 和用例键排序，独立新增不会修改总表。

## 数据和口径

| 文件或字段 | 更新要求 |
|---|---|
| workbook.json | 保存原表 SHA-256、明细表头、迁移 ID 清单和四张辅助表快照。快照反映迁移时点，不会自动重算就绪度或覆盖率。 |
| sheet / order | 工作表名与展示顺序。原有记录不要变更路径或 ID。 |
| tracking | owner、stage、updated（YYYY-MM-DD）、blocker、next_action、reviewer。未登记与未开始含义不同。 |
| tracking 中的验收证据 | software、cmodel 记录实际提交及 dirty 状态。evidence、icu、command、mac 分别记录报告路径、执行程序、命令和有效 MAC 利用率。 |
| data | 原明细 27 列。result 为记录结论，review 为当前版本复核，progress 和 todo 分别是进展和待补项。不要把部分通过扩大为完整模型验收。 |
| meta | 以字段名保存 url、comment 和 Excel 数字格式。更新实测数据时同步更新旧批注和链接，杜绝新值配旧证据。 |

协作阶段可选未登记、未开始、模型分析、算子适配、编译通过、数值验证、性能优化、回归验证、待复核、已验收。标记设备已验收前须有实测、流水图、ICU、版本、复现命令与复核人。校验器只做字段与基本一致性检查，无法判定证据是否真实或替代数值验收。文件核验等不适用设备性能口径的记录保留在记录结论中。

- total_window、net_window 分别存两个正整数分母，cycles 可能是旧的分段记录，不可混用。mxm、vxm 分别用百分比对，例如 `12.300% / 15.100%`。严格遵守 AGENTS.md 第 6 节。缺失值保留 null 或明确待核。双窗口齐全只表示有成对利用率和两个分母。
- 原表部分利用率列只存单值。仅当计时说明明确给出两组含外存和净窗口百分比，且与两项原值一致时，汇总视图读取说明。明细始终保留原值。
- 流水图仅看本机。生成 HTML 和 Excel 时按当前仓库检查 CSV，缺少文件则保留文字、移除入口。流水图 HTML 取同目录 runtime.pipeline.csv，有 CSV 但缺 HTML 时改用本地 Viewer。添加或移走 CSV 后重新生成。原表相对链接按工作区根目录解析，仓库内文件以 FTLPU-SOFTWARE/ 开头。原始批注中的本机路径仅作历史记录。
- 需要查看本机 Viewer 链接时，如果 8765 端口没有现成的服务，在仓库根目录单独运行 `python -m http.server 8765 --bind 127.0.0.1`，查看结束按 Ctrl+C 停止。仅本机访问，无需共享 CSV。外部资料链接保留供溯源。不要提交密钥、权重和大型 trace。

## 验证与重建

```powershell
python tools/model_status/test_status.py
node tools/model_status/test_dashboard.cjs
```

前者使用临时数据副本，后者是可选的模板逻辑测试，需要先生成 HTML。初次迁移审计可在原始布局下设置环境变量 `LPU_SOURCE_XLSX` 为源文件绝对路径后运行 Python 测试。此项在临时目录重新导入和导出旧表，逐格检查迁移过程。默认看板的在用模型与新记录另行验证。

仅在复查旧格式时才需要 `python tools/model_status/status.py migrate ../LPU模型测试状态.xlsx out/fresh-import`。目标必须是尚不存在的目录。请勿用历史 Excel 反向覆盖已协作的 JSON。导出工作簿重新设计了样式和筛选，保留原表数据、批注、公式及有效链接，不复刻原条件格式和下拉校验。
