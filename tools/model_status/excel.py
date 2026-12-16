"""Create a new Excel snapshot from validated records only."""
import math
import unicodedata
from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter as letter
from openpyxl.worksheet.table import Table, TableStyleInfo

NAVY, TEAL, WHITE = "112B40", "007C76", "FFFFFF"


def color(rgb):
    return PatternFill("solid", fgColor=rgb)


def put(cell, value, meta):
    cell.value = value
    if "url" in meta:
        cell.hyperlink = meta["url"]
    if "format" in meta:
        cell.number_format = meta["format"]
    if "comment" in meta:
        cell.comment = Comment(*meta["comment"])
        cell.comment.width, cell.comment.height = 400, 180


def style(ws, widths, freeze, table=None):
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 85
    ws.freeze_panes = freeze
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.sheet_properties.tabColor = TEAL if ws.title == "协作总览" else "416685"
    ws.print_title_rows = "1:5"
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[letter(i)].width = w
    for i in range(1, 5):
        if not any(c.value is not None for c in ws[i][1:]):
            ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=len(widths))
        c = ws.cell(i, 1)
        strong = i == (1 if ws["A1"].value else 2)
        c.fill = color(NAVY if strong else "E5F1F2")
        c.font = Font(name="Microsoft YaHei", color=WHITE if strong else NAVY,
                      size=15 if strong else 10, bold=strong)
        c.alignment = Alignment(vertical="center", indent=1, wrap_text=True)
        ws.row_dimensions[i].height = (36 if strong else 30) if c.value else 6
    for row in ws.iter_rows(min_row=5):
        lines = 1
        for c, w in zip(row, widths):
            header = c.row == 5
            link = c.hyperlink or c.data_type == "f"
            body = "F1F6F9" if c.row % 2 else WHITE
            c.fill = color((TEAL if c.column < 28 else "375978") if header else body)
            c.font = Font(name="Microsoft YaHei", size=10, bold=header or c.column == 1,
                          color=WHITE if header else "006DA5" if link else NAVY,
                          underline="single" if link else None)
            c.alignment = Alignment(vertical="center", wrap_text=True, horizontal="left")
            if not link and c.value is not None:
                lines = max(lines, sum(max(1, math.ceil(sum(2 if unicodedata.east_asian_width(ch)
                    in ("W", "F") else 1 for ch in part) / (w * .85))) for part in str(c.value).split("\n")))
        ws.row_dimensions[row[0].row].height = 42 if header else min(405, max(42, lines*17+10))
    ref = f"A5:{letter(len(widths))}{ws.max_row}"
    if table:
        t = Table(displayName=table, ref=ref)
        t.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=False)
        ws.add_table(t)
    else:
        ws.auto_filter.ref = ref


def export(book, cases, labels, fields, path):
    wb = Workbook()
    ws = wb.active
    ws.title = "协作总览"
    core = {r["key"]: r for r in (book.get("regression") or {}).get("core", [])}
    state = dict(ready="预检通过", gap="缺入口", blocked="阻塞", unchecked="未预检", stale="需重检",
                 unrun="未运行", passed="通过", failed="失败", historical="历史通过", incomplete="证据不足")
    ws.append(["LPU    /    模型适配协作总览"])
    ws.append([f"{len(cases)} 个用例    ·    {sum(c['dual'] for c in cases)} 条双窗口数据齐全    ·    Qwen4 与 DS 双配置 · H3 仅 LPU-MAX"])
    ws.append(["本表由 Git 中的 JSON 生成。请修改对应的用例文件后重新生成。配置矩阵区分本机验证与计划。"])
    ws.append(["利用率依次为含外存 / 扣除外存等待。原有本机链接需要本地数据和查看服务。"])
    ws.append(["用例 ID", "模型分组", "负责人", "协作阶段", "更新日期", "阻塞项", "下一步", "测试范围",
               "原表结论 / 记录结论", "当前版本复核", "含外存（拍）", "净窗（拍）", "MXM 利用率",
               "VXM 利用率", "双窗口", "用例文件（model_status/cases 下）",
               "核心回归", "本机预检", "本机功能验收", "本机性能证据", "回归总窗（拍）", "回归净窗（拍）",
               "回归 MXM 总 / 净", "回归 VXM 总 / 净", "回归有效 MAC 总 / 净", "本机执行 ID","硬件配置","优先级","层级","验收要求"])
    for c in cases:
        d, t = c["data"], c["tracking"]
        r = core.get(c["key"], {})
        perf = r.get("performance")
        recent = (r.get("profiles") or [{}])[0]
        verdict = state.get(r.get("result"))
        if r.get("result") == "failed" and recent.get("stage"):
            verdict = recent["stage"] + " · " + recent["reason"]
        ratios = ([f"{perf['total'][k]:.3%} / {perf['net'][k]:.3%}" for k in ("mxm","vxm","mac")]
                  if perf else [None]*3)
        ws.append([d["id"], c["sheet"], t["owner"] or "待认领", t["stage"], t["updated"], t["blocker"],
                   t["next_action"], d["scope"], d["result"], d["review"], d["total_window"],
                   d["net_window"], c["metrics"]["mxm"], c["metrics"]["vxm"],
                   "齐全（计时说明）" if c["from_note"] else "齐全" if c["dual"] else "未齐", c["key"]+".json",
                   r.get("id"), state.get(r.get("readiness")), verdict,
                   (("已采集" if r.get("current") else "历史数据") if perf else "未评估") if r else None,
                   perf["total"]["cycles"] if perf else None, perf["net"]["cycles"] if perf else None,
                   *ratios, r.get("run"),d["target"],r.get("priority"),r.get("level"),r.get("contract")])
        for idx in [11, 12]:
            ws.cell(ws.max_row, idx).number_format = "#,##0"
    style(ws, [28,26,16,16,17,32,34,45,28,74,18,18,28,28,14,54,15,16,20,20,19,19,25,25,26,32,28,12,12,65],
          "C6", "Collaboration")
    plan = book.get("regression")
    if plan:
        ws = wb.create_sheet("配置矩阵")
        ws.append(["模型适配验收矩阵"])
        ws.append(["每行一个测试场景。两种硬件分别运行，H3 仅验 LPU-MAX。"])
        ws.append(["通过数仅包含本版本已核验的本机执行。缺入口表示尚未纳入统一回归。"])
        ws.append(["合成单算子仅验证对应计算。完整层须含全部持久状态，整模型须覆盖最终输出。"])
        ws.append(["模型","优先级","层级","场景","输入与形状","精度","LPU32","LPU-MAX","验收要求"])
        def cell_for(key):
            if not key:
                return "不适用"
            row = core[key]
            status = row["readiness"] if row["result"] == "unrun" else row["result"]
            return row["id"]+" · "+state.get(status,status)+(" · 未执行" if status=="ready" else "")
        for spec in plan["matrix"]:
            ws.append([spec["family"],spec["priority"],spec["level"],spec["name"],spec["shape"],
                       spec["precision"],*(cell_for(spec["keys"].get(p)) for p in ("LPU32","LPU-MAX")),
                       spec["contract"]])
        style(ws,[14,12,10,37,35,27,32,32,66],"E6","HardwareMatrix")
    for s in book["sheets"]:
        ws = wb.create_sheet(s["title"])
        for row in s["rows"]:
            ws.append(row)
        for pos, m in s["meta"].items():
            put(ws[pos], ws[pos].value, m)
        if s["group"]:
            for idx, title in enumerate(labels.values(), len(fields)+1):
                ws.cell(5, idx, title)
            for c in cases:
                if c["sheet"] != s["title"]:
                    continue
                row = ws.max_row + 1
                for col, k in enumerate(fields, 1):
                    put(ws.cell(row, col), c["data"][k], c["meta"].get(k, {}))
                for col, k in enumerate(labels, len(fields)+1):
                    ws.cell(row, col, c["tracking"][k])
            widths = [29,28,48,42,27,42,30,20,18,18,28,28,55,18,16,56,45,75,45,26,26,24,24,42,26,18,18]
            widths += [17,17,17,32,36,16,30,30,48,48,56,25]
        else:
            widths = {11:[14,38,18,14,28,18,45,40,47,25,40], 6:[37,19,19,21,18,60],
                      8:[16,28,24,28,28,22,20,25]}[ws.max_column]
        style(ws, widths, "C6" if s["group"] else "B6", s["tables"][0] if s["tables"] else None)
    wb.save(path)
    # Reopen the temporary export before replacing a previous good snapshot.
    check = load_workbook(path)
    for ws in wb:
        for row in ws:
            for c in row:
                other = check[ws.title][c.coordinate]
                value = c.value if c.value != "" else None
                same = (value == other.value or (isinstance(value, (int,float)) and
                        isinstance(other.value, (int,float)) and math.isclose(value, other.value, rel_tol=1e-15)))
                if not same or c.hyperlink != other.hyperlink or c.comment != other.comment:
                    raise ValueError(f"Excel 回读不一致 {ws.title}!{c.coordinate}")
    check.close()
