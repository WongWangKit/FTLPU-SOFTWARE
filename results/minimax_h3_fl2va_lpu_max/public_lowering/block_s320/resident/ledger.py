"""Reconcile each measured H3 layer with its stage timings and archived evidence."""
import argparse
import csv
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path


STAGES = ("msa", "attention", "res1", "mlp", "ffn", "res2")
N = 320 * 5376


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_clock(path):
    raw = path.read_text(encoding="ascii").strip()
    for fmt in ("%a %b %d %I:%M:%S %p UTC %Y", "%a %b %d %H:%M:%S UTC %Y", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    raise ValueError(f"Invalid clock {raw}")


def elapsed(root):
    start, finish = (read_clock(root / (k + ".utc")) for k in ("start", "finish"))
    check(start < finish, "invalid wall time")
    return dict(start=start.isoformat(), finish=finish.isoformat(),
                seconds=int((finish - start).total_seconds()))


def rows(filename):
    with filename.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(name, host, archive, root):
    m = read(root / "summary.json")
    launch = read(root / "launch.json")
    if "transport" not in m:
        check(launch.get("transport", "ddr") == "ddr" and m["all_ddr_load"] > 0 and
              m["handoff_store"] > 0, "missing transport proof")
        m["transport"] = "ddr"
    check(digest(root / "launch.json") == m["execution"]["manifest"], "launch changed")
    check(digest(root / "icu-index.csv") == m["icu_index_sha256"], "ICU index changed")
    check(digest(root / "runtime.pipeline.csv") == m["pipeline_sha256"], "trace changed")
    check(m["host_operations"] == m["native_bit_differences"] == 0, "native result mismatch")
    check(list(m["packages"]) == list(STAGES) == [x["name"] for x in launch["parts"]], "order")
    check(len(rows(root / "pages.csv")) == 169, "weight pages")
    spans = rows(root / "phases.csv")
    check([r["package"] for r in spans] == list(STAGES), "stage report")
    cursor = 0
    stage_slots = {"mxm_slots": 0, "vxm_slots": 0}
    measured = {}
    for report in spans:
        stage = report["package"]
        item = m["packages"][stage]
        t = item["timing"]
        for k in (*stage_slots, "input", "net", "invocation", "pure_wait", "simultaneous", "net_idle"):
            check(int(report[k]) == t[k], f"timing for {stage} {k}")
        for k in stage_slots:
            stage_slots[k] += t[k]
        check(cursor == int(report["begin"]) and int(report["invocation_start"]) == cursor + t["input"],
              f"start of {stage}")
        check(int(report["ready"]) == int(report["invocation_start"]) + t["invocation"] and
              t["net"] + t["pure_wait"] == t["invocation"], f"end of {stage}")
        cursor = int(report["end_including_store"])
        result = item["result"]
        check(result["elements"] == N and result["native_bit_differences"] == 0, f"{stage} native")
        result_run = "diag1" if m["transport"] == "sram" and stage != STAGES[-1] else "run1"
        path = root / result_run / stage / "output0.bin"
        check(path.is_file() and digest(path) == result["sha256"], f"output {stage}")
        measured[stage] = dict(output=result["sha256"], package=next(
            x["package"] for x in launch["parts"] if x["name"] == stage),
            host_input=t["host_input"], wait=t["pure_wait"], net=t["net"],
            mxm_slots=t["mxm_slots"], vxm_slots=t["vxm_slots"],
            frames=item["icu"]["vxm_frames"], batch=item.get("host_batch"),
            simultaneous=t["simultaneous"], net_idle=t["net_idle"])
    check(all(m[k] == v for k, v in stage_slots.items()), "stage slots")
    check(m["packages"]["ffn"]["icu"]["swiglu_blocks"] == 45, "incomplete gated FFN")
    check(m["mxm_slots"] == 1259968 and m["logical_mac"] == 124780544000, "matrix work changed")
    check(m["net"]["cycles"] == sum(x["net"] for x in measured.values()), "net interval")
    check(m["total"]["cycles"] == int(spans[-1]["ready"]) ==
          m["all_host_input"] + m["all_ddr_load"] + m["handoff_store"] + m["pure_wait"] + m["net"]["cycles"],
          "missing wall time")
    for w in ("net", "total"):
        n = m[w]["cycles"]
        for k, v in (("mac", m["logical_mac"] / (4 * 320**2)),
                     ("mxm", m["mxm_slots"] / 4), ("vxm", m["vxm_slots"] / 16)):
            check(math.isclose(m[w][k], v/n, abs_tol=1e-12), f"{w} {k}")
    if m["transport"] == "sram":
        check(m["all_ddr_load"] == m["handoff_store"] == 0, "external handoff")
        check(read(root / "mem.json")["measured"] == m["pipeline_sha256"], "residency proof mismatch")
    residuals = read(root / "check.json")["residuals"]
    for stage in ("res1", "res2"):
        check(residuals[stage]["bf16"]["all"]["outside"] ==
              m["packages"][stage]["result"]["reference"]["native_vs_bf16"]["outside"], "BF16 report")
    row = {k: m[k] for k in ("transport", "total", "net", "first_input", "all_host_input", "all_ddr_load",
        "handoff_store", "pure_wait", "diagnostic_readback", "mxm_slots", "vxm_slots", "logical_mac", "frames",
        "simultaneous", "net_idle", "native_bit_differences", "pipeline_sha256", "icu_index_sha256",
        "target", "synthetic_hidden", "checkpoint")}
    row.update(name=name, server=host, timing_run=elapsed(root / "run1"), execution=m["execution"],
               archive=archive.name, sha256=digest(archive), stages=measured,
               bf16={s: residuals[s]["bf16"]["all"] for s in ("res1", "res2")})
    if (root / "diag1").is_dir():
        row["diagnostic_run"] = elapsed(root / "diag1")
    return row


def compare(a, b):
    keys = ("all_host_input", "all_ddr_load", "handoff_store", "pure_wait")
    d = {k: a[k] - b[k] for k in keys + ("diagnostic_readback",)}
    d["net"] = a["net"]["cycles"] - b["net"]["cycles"]
    d["total"] = a["total"]["cycles"] - b["total"]["cycles"]
    d["by_stage_net"] = {s: a["stages"][s]["net"] - b["stages"][s]["net"] for s in STAGES}
    check(sum(d[k] for k in keys) + d["net"] == d["total"] and
          sum(d["by_stage_net"].values()) == d["net"], "unattributed change")
    d["same_runner"] = a["execution"]["runner"] == b["execution"]["runner"]
    d["same_server"] = a["server"] == b["server"]
    d["same_packages"] = all(a["stages"][s]["package"] == b["stages"][s]["package"] for s in STAGES)
    return d


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sweep", type=Path, help="Root with obs<id> and obs<id>-<server>.tgz")
    cli.add_argument("cases", type=Path, help="Ordered JSON mapping from id to name, server")
    cli.add_argument("out", type=Path)
    cli.add_argument("--selected", help="Explicitly choose the measured release instead of the last trial")
    a = cli.parse_args()
    records = {}
    for tag, (label, host) in read(a.cases).items():
        check(re.fullmatch(r"\d+", tag) and host in ("andromeda", "gpu01", "gpu02"), tag)
        key = "obs" + tag
        current = summarize(label, host, a.sweep / (key + "-" + host + ".tgz"), a.sweep / key)
        if records:
            orig = next(iter(records.values()))
            check(all(current[k] == orig[k] for k in ("target", "synthetic_hidden", "checkpoint")), "fixture")
            check(all(current["stages"][s]["output"] == orig["stages"][s]["output"] for s in STAGES),
                  "different stage result")
        records[tag] = current
        print(tag, label, current["total"]["cycles"], current["net"]["cycles"], flush=True)
    path = list(records)
    deltas = {f"{i}_{j}": compare(records[i], records[j]) for i, j in zip(path, path[1:])}
    selected = a.selected or path[-1]
    check(selected in records, "selected case not measured")
    report = dict(selected=selected, variants=records, adjacent=deltas,
                  overall=compare(records[path[0]], records[selected]))
    for key in records:
        if (key != selected and records[key]["server"] == records[selected]["server"] and
                records[key]["execution"]["runner"] == records[selected]["execution"]["runner"]):
            report.setdefault("matched_runtime", {})[key] = compare(records[key], records[selected])
    a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
