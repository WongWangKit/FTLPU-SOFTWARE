"""Offline, per-case model status. Python 3.9+. Only Excel operations need openpyxl."""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "model_status"
OUT = ROOT / "out" / "model-status"
GROUPS = {"Qwen2.5": "qwen25", "Qwen3.5": "qwen35", "H3": "minimax_h3",
          "DeepSeek4.1": "deepseek41/prefill", "DeepSeek4.1 Decode": "deepseek41/decode"}
FIELDS = """id model scope shape target precision result error cosine cycles mxm vxm timing
container_kib host_ops progress todo review detail pipeline segments step2 step3 trace_scope idle
total_window net_window""".split()
TRACK = dict(owner="负责人", stage="协作阶段", updated="更新日期", blocker="阻塞项",
             next_action="下一步", reviewer="复核人", software="SOFTWARE 版本", cmodel="CModel 版本",
             evidence="验收目录或报告", icu="ICU 程序", command="复现命令", mac="有效 MAC 利用率")
STAGES = "未登记 未开始 模型分析 算子适配 编译通过 数值验证 性能优化 回归验证 待复核 已验收".split()
FORMULA = re.compile(r'=HYPERLINK\("([^"]+)","([^"]+)"\)', re.I)
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}")
PAIR = re.compile(r"\s*(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%\s*")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def unique(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, f"重复 JSON 字段 {k}")
        result[k] = v
    return result


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def tracking():
    return {k: STAGES[0] if k == "stage" else "" for k in TRACK}


def check_id(value):
    require(isinstance(value, str) and ID.fullmatch(value) and not value.endswith(".")
            and not re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", value),
            f"非法 ID {value!r}")


def key_of(group, ident):
    check_id(ident)
    return group + "/" + ident


def cell_meta(c):
    m = {}
    if c.hyperlink:
        m["url"] = c.hyperlink.target
    if c.comment:
        m["comment"] = [c.comment.text, c.comment.author]
    if c.number_format != "General":
        m["format"] = c.number_format
    return m


def migrate(source, dest):
    from openpyxl import load_workbook
    require(not dest.exists(), "迁移目录必须不存在，禁止覆盖现有状态")
    w = load_workbook(source)
    require(set(GROUPS) <= set(w.sheetnames), "缺少模型表")
    manifest = {"version": 1, "source": source.name,
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "sheets": []}
    cases = {}
    for s in w:
        group = GROUPS.get(s.title)
        sheet = {"title": s.title, "group": group, "rows": [], "meta": {},
                 "tables": [s.tables[k].name for k in s.tables]}
        manifest["sheets"].append(sheet)
        if group:
            require(s["A5"].value == "用例ID" and s.max_column == len(FIELDS), s.title)
        for i, row in enumerate(s.rows, 1):
            if not group or i <= 5:
                sheet["rows"].append([c.value for c in row])
                for c in row:
                    if m := cell_meta(c):
                        sheet["meta"][c.coordinate] = m
                continue
            data = dict(zip(FIELDS, (c.value for c in row)))
            key = key_of(group, data["id"])
            require(key not in cases, f"重复用例 {key}")
            cases[key] = {"sheet": s.title, "order": i, "tracking": tracking(), "data": data,
                          "meta": {k: m for k, c in zip(FIELDS, row) if (m := cell_meta(c))}}
        if group:
            sheet["import_ids"] = [c.value for c in s["A"][5:]]
    w.close()
    save(dest / "workbook.json", manifest)
    for k, obj in cases.items():
        save(dest / "cases" / (k + ".json"), obj)
    load(dest)


def check_url(url):
    u = urlsplit(url)
    require(url and not any(ord(c) < 32 or c in '\\<>"' for c in url)
            and ((u.scheme in ("http", "https") and u.hostname and not u.username)
                 or (not u.scheme and not url.startswith("/") and ".." not in u.path.split("/"))),
            f"仅支持相对路径或 HTTP(S) 地址 {url!r}")


def check_cell(v):
    require(v is None or type(v) in (str, int, float), "字段应为文本、数字或 null")
    if isinstance(v, str):
        require(len(v) <= 32767, "Excel 单元格过长")
        if v.startswith("="):
            m = FORMULA.fullmatch(v)
            require(m, "只支持原表的 HYPERLINK 公式")
            check_url(m[1])
    elif v is not None:
        require(math.isfinite(v), "非有限数值")


def display_metrics(d):
    """Only use an explicit paired annotation that agrees with both raw fractions."""
    values = {k: d[k] for k in ("mxm", "vxm")}
    note = str(d["timing"])
    if not re.search(r"含外存\s*/\s*净", note):
        return values
    pairs = {}
    for k, x in values.items():
        m = re.search(k.upper()+r"(?:\s*槽)?\s+(\d+\.\d+)%\s*/\s*(\d+\.\d+)%", note)
        if not m or type(x) not in (float, int) or abs(x*100-float(m[1])) > .0005:
            return values
        pairs[k] = f"{m[1]}% / {m[2]}%"
    return pairs


def complete(d):
    a, b = d["total_window"], d["net_window"]
    metrics = display_metrics(d)
    return (all(type(x) in (int, float) and x > 0 and int(x) == x for x in (a, b))
            and b <= a and all((m := PAIR.fullmatch(str(metrics[k]))) and
                               max(map(float, m.groups())) <= 100 for k in ("mxm", "vxm")))


def validate_case(c, sheet, key):
    require(set(c) == {"sheet", "order", "tracking", "data", "meta"}, "用例结构不符")
    d, t = c["data"], c["tracking"]
    require(set(d) == set(FIELDS) and set(t) == set(TRACK), "缺少或多出字段")
    require(key_of(sheet["group"], d["id"]) == key, "路径和用例 ID 或工作表不一致")
    require(all(isinstance(d[k], str) and d[k].strip() for k in ("model", "scope")), "缺少模型或测试范围")
    require(type(c["order"]) is int and c["order"] >= 6, "order 应为 >= 6 的整数")
    require(set(c["meta"]) <= set(FIELDS), "未知元数据字段")
    for v in list(d.values()) + list(t.values()):
        check_cell(v)
    for m in c["meta"].values():
        if "url" in m:
            check_url(m["url"])
    require(all(isinstance(v, str) and not v.startswith("=") for v in t.values()), "协作字段必须为文本")
    require(t["stage"] in STAGES, "协作阶段无效")
    if t["updated"]:
        date.fromisoformat(t["updated"])
    if t["stage"] != STAGES[0] or t["owner"] or t["blocker"]:
        require(t["owner"].strip() and t["updated"], "需登记负责人和更新日期")
    if t["stage"] == "已验收":
        required = "reviewer software cmodel evidence icu command".split()
        require(all(t[k].strip() for k in required) and not t["blocker"].strip(), "验收信息不全或尚有阻塞")
        require(not any("dirty" in t[k].lower() for k in ("software", "cmodel")), "工作区含未提交改动")
        require(not re.search(r"未开始|待测|尚待|待复核|需复核|失败|未通过|待按|待验收|历史记录",
                              str(d["result"]) + str(d["review"])), "复核内容与已验收冲突")
        require(complete(d) and d["timing"] and d["review"] and d["result"]
                and any(type(d[k]) in (int, float) for k in ("error", "cosine"))
                and all(d[k] for k in ("shape", "precision", "target"))
                and (c["meta"].get("pipeline", {}).get("url") or FORMULA.fullmatch(str(d["pipeline"]))),
                "设备验收缺双窗口、数值、复核或流水图")


def load(dest=DATA):
    book = read(dest / "workbook.json")
    require(book["version"] == 1, "工作簿版本不兼容")
    groups = dest / "groups"
    for file in sorted(groups.glob("*.json")):
        check_id(file.stem)
        title = read(file)["title"]
        require(0 < len(title) <= 31 and not re.search(r"[\\/*?:\[\]]", title)
                and title.casefold() not in {"协作总览", *(s["title"].casefold() for s in book["sheets"])},
                f"非法或重复工作表名 {title}")
        header = [None] * len(FIELDS)
        rows = [header, [title]+header[1:], book["sheets"][0]["rows"][2], header,
                book["sheets"][0]["rows"][4]]
        book["sheets"].append(dict(title=title, group="extra/"+file.stem, rows=rows, meta={},
                                   tables=[], import_ids=[]))
    sheets = {s["title"]: s for s in book["sheets"] if s["group"]}
    need = set()
    for s in book["sheets"]:
        for row in s["rows"]:
            for v in row:
                check_cell(v)
        for meta in s["meta"].values():
            if "url" in meta:
                check_url(meta["url"])
        if s["group"]:
            require(len(s["rows"][4]) == len(FIELDS), "明细列数不符")
            need.update(key_of(s["group"], i) for i in s["import_ids"])
    cases, seen = [], set()
    base = dest / "cases"
    for path in sorted(base.rglob("*.json")):
        key = path.relative_to(base).as_posix()[:-5]
        try:
            c = read(path)
            validate_case(c, sheets[c["sheet"]], key)
            require(key.lower() not in seen, "用例路径大小写冲突")
        except (TypeError, KeyError, ValueError, AttributeError) as exc:
            raise ValueError(f"{key}: {exc}") from exc
        seen.add(key.lower())
        need.discard(key)
        cases.append(dict(c, key=key))
    require(cases and not need, f"缺失历史用例 {sorted(need)}")
    cases.sort(key=lambda c: (list(sheets).index(c["sheet"]), c["order"], c["key"]))
    print(f"{len(cases)} cases | {len(sheets)} groups | {sum(complete(c['data']) for c in cases)} dual-window records")
    return book, cases


def local_csv(name):
    """Resolve a viewer's repo-relative CSV on the machine building the snapshot."""
    if not name or "\\" in name or ":" in name or name.startswith("//"):
        return None
    try:
        path = (ROOT / name.lstrip("/")).resolve()
        if path.is_relative_to(ROOT) and path.suffix.lower() == ".csv" and path.is_file():
            return path
    except (ValueError, OSError, RuntimeError):
        pass
    return None


def pipeline_link(csv):
    return ("http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/" +
            quote(csv.relative_to(ROOT).as_posix()))


def link(url, out):
    u = urlsplit(url)
    if u.path.endswith("/pipeline_viewer/index.html") or u.hostname in ("127.0.0.1", "localhost"):
        csv = local_csv(parse_qs(u.query).get("csv", [""])[0])
        return pipeline_link(csv) if csv else None
    if u.scheme:
        return url
    prefix = "FTLPU-SOFTWARE/"
    target = ROOT / url[len(prefix):] if url.startswith(prefix) else ROOT.parent / url
    if target.name == "pipeline.html":
        csv = local_csv(target.with_name("runtime.pipeline.csv").resolve().relative_to(ROOT).as_posix())
        if not csv:
            return None
        if not target.is_file():
            return pipeline_link(csv)
    return Path(os.path.relpath(target, out)).as_posix()


def active_view(book, cases):
    """Keep the imported ledger intact. Publish only the current adaptation scope."""
    excluded = {"qwen25", "qwen35"}
    sheets = [s for s in book["sheets"] if s["group"] not in excluded and
              s["title"] not in ("部署就绪度","覆盖度矩阵")]
    order = {"Qwen4":0, "H3":1, "DeepSeek4.1":2, "DeepSeek4.1 Decode":3}
    book["sheets"] = sorted(sheets, key=lambda x: order.get(x["title"],4 if x["group"] else 5))
    titles = {s["title"] for s in sheets}
    # Extra sheets can contain several model generations. Keep each source
    # record for validation, and filter by its model as well as its sheet.
    archived = re.compile(r"(?<![a-z0-9])qwen[ _-]?[23]\.5(?!\d)", re.IGNORECASE)
    selected = [c for c in cases if c["sheet"] in titles and
                not archived.search(str(c["data"].get("model") or "")) and
                (c["sheet"] != "H3" or str(c["data"]["target"]).startswith("LPU-MAX"))]
    selected.sort(key=lambda c: order.get(c["sheet"],4))
    for sheet in sheets:
        if sheet["title"] in order:
            sheet["rows"][2][0] = ("按配置独立验收。旧结果仅供复核。利用率按含外存 / 净窗口排列，"
                                   "两个分母见 Z、AA 列。双窗口齐全不等于模型通过。")
    return selected


def materialize(book, cases, out):
    hidden = 0

    def fix(meta):
        nonlocal hidden
        if "url" in meta:
            target = link(meta.pop("url"), out)
            if target:
                meta["url"] = target
            else:
                hidden += 1
    for s in book["sheets"]:
        for m in s["meta"].values():
            fix(m)
    for c in cases:
        for m in c["meta"].values():
            fix(m)
        for k, v in c["data"].items():
            if m := FORMULA.fullmatch(str(v)):
                target = link(m[1], out)
                if target:
                    c["data"][k] = '=HYPERLINK("' + target + '","' + m[2] + '")'
                else:
                    c["data"][k] = m[2]
                    hidden += 1
        c["dual"] = complete(c["data"])
        c["metrics"] = display_metrics(c["data"])
        c["from_note"] = c["metrics"]["mxm"] != c["data"]["mxm"]
    print(f"Local pipeline links omitted (missing CSV): {hidden}")


def render(book, cases):
    import regression
    import local_checks
    book["regression"] = regression.dashboard(cases)
    local_checks.attach(book["regression"], ROOT, regression.OUT,
                        regression.runner.digest(regression.PLAN), pipeline_link)
    for row in (book["regression"] or {}).get("core", []):
        if row.get("trace") and Path(row["trace"]).is_relative_to(ROOT):
            row["pipeline"] = pipeline_link(Path(row["trace"]))
    payload = dict(book=book, cases=cases, fields=FIELDS, labels=TRACK, stages=STAGES)
    js = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    return (HERE / "dashboard.html").read_text(encoding="utf-8").replace("/*DATA*/", js)


def publish(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as f:
        tmp = Path(f.name)
    try:
        writer(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def claim(dest, cases, key, owner, stage, blocker=None, next_action=None):
    c = next((x for x in cases if x["key"] == key), None)
    require(c is not None, "找不到用例，请使用看板中的相对路径并省略 .json")
    t = c["tracking"]
    require(owner.strip() and owner.strip() == owner, "负责人不能为空或带首尾空格")
    require(not t["owner"] or t["owner"] == owner, f"现有负责人为 {t['owner']}，请先协调交接")
    path = dest / "cases" / (key + ".json")
    original = {k: v for k, v in c.items() if k != "key"}
    updated = dict(original, tracking=dict(t, owner=owner, updated=date.today().isoformat()))
    for k, v in (("stage", stage), ("blocker", blocker), ("next_action", next_action)):
        if v is not None:
            updated["tracking"][k] = v
    validate_case(updated, {"group": key.rsplit("/", 1)[0]}, key)
    def write(tmp):
        tmp.write_text(json.dumps(updated, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        require(original == read(path), "用例已在本地被其他编辑器修改，请重新读取")
    publish(path, write)
    print(f"{key} | {owner} | {updated['tracking']['stage']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    p = parser.add_subparsers(dest="action", required=True)
    m = p.add_parser("migrate")
    m.add_argument("source", type=Path)
    m.add_argument("new_directory", type=Path)
    for name in ("validate", "build", "html", "claim", "new"):
        sub = p.add_parser(name)
        sub.add_argument("--data", type=Path, default=DATA)
        if name == "new":
            sub.add_argument("group")
            sub.add_argument("id")
            for flag in ("model", "scope", "shape", "target", "precision"):
                sub.add_argument("--" + flag, required=True)
        if name == "claim":
            sub.add_argument("key")
            sub.add_argument("--owner", required=True)
            sub.add_argument("--stage", choices=STAGES)
            sub.add_argument("--blocker")
            sub.add_argument("--next", dest="next_action")
        if name in ("html", "build"):
            sub.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.action == "migrate":
        migrate(args.source, args.new_directory)
        return
    book, cases = load(args.data)
    if args.data.resolve() == DATA.resolve() and args.action in ("validate", "html", "build"):
        import regression
        regression.catalog(cases)
    if args.action == "validate":
        return
    if args.action == "new":
        sheet = next((s for s in book["sheets"] if s["group"] == args.group), None)
        require(sheet, "未知分组，请检查组名或在 model_status/groups 登记新组")
        key = key_of(args.group, args.id)
        require(all(c["key"].lower() != key.lower() for c in cases), "已有同名用例")
        data = dict.fromkeys(FIELDS)
        data.update({k: getattr(args, k) for k in FIELDS[:6]})
        c = dict(sheet=sheet["title"], order=10000, tracking=tracking(), data=data, meta={})
        validate_case(c, sheet, key)
        save(args.data / "cases" / (key+".json"), c)
        print(key)
        return
    if args.action == "claim":
        claim(args.data, cases, args.key, args.owner, args.stage, args.blocker, args.next_action)
        return
    out = args.out.resolve()
    if (args.data/"test_plan.json").is_file():
        cases = active_view(book, cases)
        print(f"看板收录 {len(cases)} 条档案")
    materialize(book, cases, out)
    html = render(book, cases)
    publish(out / "index.html", lambda path: path.write_text(html, encoding="utf-8"))
    if args.action == "build":
        from excel import export
        publish(out / "LPU模型适配协作表.xlsx", lambda path: export(book, cases, TRACK, FIELDS, path))
    print(out)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as exc:
        sys.exit(str(exc))
