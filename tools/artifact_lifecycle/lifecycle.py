"""Local lifecycle policy for FTLPU-SOFTWARE test outputs. No external packages."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import time
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
OUT = Path("out/artifact-lifecycle")
DAY = 86400
GIB = 1024 ** 3
POLICY = {"cold_days": 14, "cache_days": 30, "plan_hours": 24,
          "min_compress_bytes": 1024 ** 2, "low_disk_gib": 50}
CACHE = {".obj", ".pch", ".ilk", ".iobj", ".ipdb", ".dtmp"}
TEXT = {".csv", ".mlir", ".log", ".map", ".json"}
SKIP = {".git", ".venv", "weights", "models", "third_party", "node_modules"}
MARKERS = {".lpu-active": "active", ".lpu-keep": "keep",
           ".lpu-acceptance": "acceptance", ".lpu-baseline": "baseline"}
PRIORITY = ("active", "keep", "acceptance", "baseline", "referenced", "evidence",
            "tracked", "excluded", "debug")
LABELS = dict(active="运行中", keep="手工保留", acceptance="验收材料", baseline="性能基线",
              referenced="状态表引用", evidence="实测材料", tracked="Git 已跟踪",
              excluded="跳过", debug="临时调试", review="待判断")
SIGNALS = {"comparison.json": "baseline", "baseline.json": "baseline",
           "summary.json": "evidence", "runtime.pipeline.csv": "evidence",
           "runtime_icu_programs": "evidence", "provenance.json": "evidence"}
SIGNALS.update(MARKERS)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def linked(st):
    return stat.S_ISLNK(st.st_mode) or getattr(st, "st_file_attributes", 0) & 1024


def checked_path(root, rel, directory=True):
    """Never follow symlinks, junctions or traversal components."""
    p = root
    for part in rel.split("/"):
        check(part not in ("", ".", "..") and not any(x in part for x in "\\:*?"),
              f"非法路径 {rel}")
        p = p / part
        check(not linked(p.lstat()), f"拒绝链接 {p}")
    check(p.resolve(strict=True) == p, f"路径解析不一致 {p}")
    if directory:
        check(p.is_dir(), f"目录不存在 {p}")
    return p


def safe_output(root):
    p = root
    for name in OUT.parts:
        p = p / name
        p.mkdir(exist_ok=True)
        check(not linked(p.lstat()) and p.resolve() == p, f"输出目录是链接 {p}")
    return p


def write_new(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def protection(root):
    """Load both staged and committed paths. Treat the whole run as protected."""
    tracked = set()
    for args in (["ls-files", "-z"], ["ls-tree", "-r", "--name-only", "-z", "HEAD"]):
        paths = subprocess.check_output(["git", "-C", str(root), *args, "--", "results", "tmp"])
        for name in paths.decode("utf-8", "surrogateescape").split("\0"):
            if name:
                tracked.add("/".join(name.split("/")[:2]).casefold())
    references = []
    book = checked_path(root, "model_status/workbook.json", False)
    directory = checked_path(root, "model_status/cases")
    cases = sorted(directory.rglob("*.json"))
    check(cases, "未发现状态表用例，停止扫描")
    catalog = json.loads(book.read_text(encoding="utf-8-sig"))
    expected = {s["group"]+"/"+i for s in catalog["sheets"] if s.get("group")
                for i in s["import_ids"]}
    check(expected <= {p.relative_to(directory).as_posix()[:-5] for p in cases},
          "缺失已迁移用例，停止扫描")
    for path in [book, *cases]:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if path != book:
            check(all(k in raw for k in ("tracking", "data", "meta")), f"状态表用例不完整 {path}")
        references.append(unquote(json.dumps(raw, ensure_ascii=False)).replace("\\", "/").casefold())
    return tracked, re.sub(r"/+", "/", "\n".join(references))


def run_name(value):
    parts = value.split("/")
    check(len(parts) == 2 and parts[0] in ("results", "tmp")
          and parts[1] not in (".", "..", "") and parts[1].casefold() not in SKIP
          and not re.search(r"[\\:*?]", value), "运行目录须为 results/名称 或 tmp/名称")
    return value


def discover(root):
    for name in ("results", "tmp"):
        p = root / name
        if not p.exists() and not p.is_symlink():
            continue
        checked_path(root, name)
        with os.scandir(p) as entries:
            for e in entries:
                if e.name.casefold() not in SKIP and (e.is_dir(follow_symlinks=False) or e.is_symlink()):
                    yield name + "/" + e.name


def signals(name):
    name = name.casefold()
    if name in SIGNALS:
        return SIGNALS[name]
    if name.startswith("acceptance") and name.endswith(".json"):
        return "acceptance"
    if re.search(r"(^|[_.-])(baseline|before)([_.-]|$)", name):
        return "baseline"
    if name.endswith((".pipeline.csv", ".icu.csv")) or re.search(
            r"(^|[_.-])(golden|reference)([_.-]|$)", name):
        return "evidence"


def describe(root, key, guards, now):
    """Report whole-run age, never the age of an individual stale object in a live run."""
    run_name(key)
    tracked, references = guards
    flags = set()
    if key.casefold() in tracked:
        flags.add("tracked")
    if key.casefold() in references:
        flags.add("referenced")
    if key.startswith("tmp/") or re.search(r"(^|[-_.])(debug|scratch|smoke|probe)([-_.]|$)",
                                            key.split("/")[1].lower()):
        flags.add("debug")
    checked_path(root, key.split("/")[0])
    top = root / key
    info = dict(run=key, files=0, bytes=0, compressed_bytes=0, skipped=0, latest_ns=0)
    potential = []
    if linked(top.lstat()) or top.name.casefold() in SKIP:
        flags.add("excluded")
        info["skipped"] += 1
        todo = []
    else:
        checked_path(root, key)
        info["latest_ns"] = top.stat().st_mtime_ns
        todo = [(str(top), key)]
        if reason := signals(top.name):
            flags.add(reason)
    while todo:
        folder, rel = todo.pop()
        with os.scandir(folder) as entries:
            for e in entries:
                st = e.stat(follow_symlinks=False)
                name = e.name.casefold()
                if linked(st) or name in SKIP:
                    flags.add("excluded")
                    info["skipped"] += 1
                    continue
                if "baseline" not in flags or "evidence" not in flags or name.startswith((".", "acceptance")):
                    if reason := signals(name):
                        flags.add(reason)
                info["latest_ns"] = max(info["latest_ns"], st.st_mtime_ns)
                if stat.S_ISDIR(st.st_mode):
                    todo.append((e.path, rel + "/" + e.name))
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                info["files"] += 1
                info["bytes"] += st.st_size
                attr = getattr(st, "st_file_attributes", 0)
                if attr & 2048:
                    info["compressed_bytes"] += st.st_size
                if "debug" not in flags or attr & 1:
                    continue
                ext = os.path.splitext(name)[1]
                # Delete only compiler intermediates under CMake build subtrees.
                if (key.startswith("tmp/") and ext in CACHE and
                        any(p.lower() == "cmakefiles" or p.lower().endswith(".dir")
                            for p in rel.split("/")[2:])):
                    action = "clean"
                elif (ext in TEXT and st.st_size >= POLICY["min_compress_bytes"]
                      and not attr & 2048 and os.name == "nt"):
                    action = "compress"
                else:
                    continue
                # Windows DirEntry.stat caches a zero placeholder for the link count.
                if (st.st_nlink or os.stat(e.path, follow_symlinks=False).st_nlink) != 1:
                    continue
                potential.append(dict(path=rel+"/"+e.name, bytes=st.st_size, mtime_ns=st.st_mtime_ns,
                                      action=action))
    role = next((flag for flag in PRIORITY if flag in flags), "review")
    age = int((now-info["latest_ns"]/1e9)//DAY) if info["latest_ns"] else None
    info.update(role=role, signals=sorted(flags), age_days=age)
    actions = []
    if role == "debug" and age is not None:
        for a in potential:
            if age >= POLICY["cache_days" if a["action"] == "clean" else "cold_days"]:
                actions.append(a)
    return info, sorted(actions, key=lambda a: a["path"])


def scan(root, only=None):
    now = time.time()
    guards = protection(root)
    runs, actions = [], []
    for key in sorted(set(only or discover(root))):
        info, proposed = describe(root, key, guards, now)
        runs.append(info)
        actions.extend(proposed)
    return dict(schema=1, root=str(root), policy=POLICY, created=now,
                free_bytes=shutil.disk_usage(root).free, runs=runs, actions=actions)


def save_plan(root, plan):
    out = safe_output(root)
    stamp = datetime.fromtimestamp(plan["created"], timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = out / (stamp+".json")
    write_new(path, plan)
    roles = Counter(r["role"] for r in plan["runs"])
    report = ["# 测试产物清单", "", "本地生成时间 "+datetime.fromtimestamp(plan["created"]).isoformat(timespec="seconds"),
              "", f"共 {len(plan['runs'])} 个运行目录。容量为逻辑大小，压缩候选大小不代表可释放空间。",
              "", f"当前剩余空间 {plan['free_bytes']/GIB:.2f} GiB。"]
    if plan["free_bytes"] < POLICY["low_disk_gib"]*GIB:
        report.append("**剩余空间低于预警值，建议检查候选清单。**")
    report += ["", "  \n".join(f"{LABELS[k]} {n}" for k,n in sorted(roles.items())), "",
               f"状态表关联目录共 {sum('referenced' in r['signals'] for r in plan['runs'])} 个，"
               "部分同时属于验收或性能基线。", ""]
    for action, label in (("clean", "可清理缓存"), ("compress", "可原位压缩")):
        items = [a for a in plan["actions"] if a["action"] == action]
        report.append(f"{label} {len(items)} 个文件，合计 {sum(i['bytes'] for i in items)/GIB:.3f} GiB。")
    print("\n".join(report))
    if plan["actions"]:
        report += ["", "## 候选明细", "", "|操作|文件|MiB|", "|---|---|---:|"]
        for a in sorted(plan["actions"], key=lambda a: -a["bytes"]):
            report.append(f"|{a['action']}|{a['path']}|{a['bytes']/1024**2:.2f}|")
    report += ["", "## 按运行目录查看"]
    report += ["", "只列 results 和 tmp 下的一级运行目录。信号表示保留依据，不能用来判断测试是否通过。",
               "", "|目录|分类|逻辑 GiB|最近更新距今天数|文件数|信号|",
               "|---|---|---:|---:|---:|---|"]
    for r in sorted(plan["runs"], key=lambda r: -r["bytes"]):
        report.append(f"|{r['run']}|{LABELS[r['role']]}|{r['bytes']/GIB:.3f}|"
                      f"{r['age_days'] if r['age_days'] is not None else '—'}|{r['files']}|"
                      f"{', '.join(r['signals'])}|")
    with path.with_suffix(".md").open("x", encoding="utf8") as f:
        f.write("\n".join(report)+"\n")
    print(f"预览 {path.with_suffix('.md')}\n计划 {path.name}")
    return path


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.digest()


def apply_plan(root, filename, action):
    check(action in ("compress", "clean"), "未知动作")
    check(re.fullmatch(r"\d{8}T\d{12}Z\.json", filename), "请提供 scan 打印的计划文件名")
    out = safe_output(root)
    path = checked_path(root, OUT.as_posix()+"/"+filename, False)
    plan = json.loads(path.read_text(encoding="utf8"))
    check(plan["schema"] == 1 and plan["root"] == str(root) and plan["policy"] == POLICY,
          "工作区或规则已变化，请重新扫描")
    check(0 <= time.time()-plan["created"] <= POLICY["plan_hours"]*3600, "计划已过期，请重新扫描")
    items = [a for a in plan["actions"] if a["action"] == action]
    if not items:
        print("没有符合条件的文件。")
        return
    keys = {run_name("/".join(a["path"].split("/")[:2])) for a in items}
    # Scan again even if an action list has been copied or edited. Never trust input paths.
    current = scan(root, keys)
    check([a for a in current["actions"] if a["action"] == action] == items and
          current["runs"] == [r for r in plan["runs"] if r["run"] in keys],
          "运行目录、保护依据或文件已变化，未执行，请重新扫描")
    journal = out / (path.stem+"-"+action+".jsonl")
    # Journals are exclusive so a partial execution cannot be blindly replayed.
    with journal.open("x", encoding="utf8") as log:
        for a in items:
            p = checked_path(root, a["path"], False)
            st = p.lstat()
            check(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_size == a["bytes"]
                  and st.st_mtime_ns == a["mtime_ns"], f"文件已变化 {p}")
            for folder in p.parents:
                if folder == root:
                    break
                check(not any((folder / mark).exists() for mark in MARKERS), f"新增保护标记 {folder}")
            log.write(json.dumps(dict(a, status="start"), ensure_ascii=False)+"\n")
            log.flush()
            if action == "clean":
                p.unlink()
            else:
                digest = file_sha(p)
                subprocess.run(["compact.exe", "/C", "/A", str(p)], check=True, stdout=subprocess.DEVNULL)
                check(p.stat().st_file_attributes & 2048 and file_sha(p) == digest, f"压缩核验失败 {p}")
            log.write(json.dumps(dict(a, status="done"), ensure_ascii=False)+"\n")
            log.flush()
    print(f"完成 {len(items)} 项。日志 {journal}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest="cmd", required=True)
    view = cmds.add_parser("scan", help="只生成预览和计划，不改动产物")
    view.add_argument("--run", action="append", type=run_name, help="仅检查一个运行目录，可重复")
    apply = cmds.add_parser("apply", help="重新核验后执行选定类型")
    apply.add_argument("filename", help="仅传入计划文件名")
    apply.add_argument("--action", required=True, choices=["compress", "clean"])
    args = cli.parse_args()
    if args.cmd == "scan":
        save_plan(ROOT, scan(ROOT, args.run))
    else:
        apply_plan(ROOT, args.filename, args.action)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"操作停止。{exc}")
