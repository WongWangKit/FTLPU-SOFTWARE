"""Audit the independent page waits on the measured S320 Attention path.

The old bandwidth Plan is replayed through the current compiler. This
test accepts changes to the receiver deadlines only. Both captures must
use the same runtime and the same external inputs.
"""
import argparse
from collections import Counter
from itertools import zip_longest
import json
from pathlib import Path
import re

from compare import aggregate, delta
from h3_block_evidence import STAGES, fields, load, records, require, sha
from leases import link_costs, page_times


def clean(line):
    return re.sub(r'ftlpu\.artifact_directory = "[^"]+"', "ftlpu.artifact_directory", line)


def audit_compiler(reference, replay, candidate):
    folders = reference, replay, candidate
    plans = [p / "plan.mlir" for p in folders]
    expected = plans[0].read_bytes()
    token = b"ftlpu.plan.stagger_page_receivers, "
    require(plans[1].read_bytes() == expected and plans[2].read_bytes().count(token) == 1
            and plans[2].read_bytes().replace(token, b"") == expected, "unexpected Plan edits")
    for name in ("graph_plan.json", "tasks.json", "task0.ftlpu", "model.ftlpum"):
        require(sha(reference / name) == sha(replay / name), f"legacy {name} changed")
        if name.endswith("json"):
            require(sha(reference / name) == sha(candidate / name), f"placement changed in {name}")
    files = sorted(f.name for f in reference.glob("input*.bin"))
    require(files and all(sorted(x.name for x in r.glob("input*.bin")) == files for r in folders),
            "incomplete input list")
    for name in files:
        require(len({sha(r / name) for r in folders}) == 1, f"physical input changed in {name}")
    changes, counts, points = {}, Counter(), {}
    lines = 0
    schedules = [p / "decoder_layer.schedule.mlir" for p in folders]
    with (schedules[0].open(encoding="utf-8") as old, schedules[1].open(encoding="utf-8") as saved,
          schedules[2].open(encoding="utf-8") as new):
        for lines, (a, b, c) in enumerate(zip_longest(old, saved, new), start=1):
            require(None not in (a, b, c), "number of operations changed")
            require(a == b or clean(a) == clean(b), f"legacy replay changed line {lines}")
            if a == c:
                continue
            if lines <= 2:
                require(clean(a) == clean(c).replace("ftlpu.stagger_page_receivers, ", ""),
                        "schedule header changed")
            elif 'name = "c2c.window.binding:' in a:
                mask = r"(start|end) = \d+ "
                require(re.sub(mask, r"\1 ", a) == re.sub(mask, r"\1 ", c), f"window at {lines}")
                binding = int(re.search(r"c2c.window.binding:(\d+)\.", a)[1])
                ranges = [tuple(int(re.search(k + r" = (\d+) ", value)[1])
                                for k in ("start", "end")) for value in (a, c)]
                require(binding not in points and all(y - x == 1 for x, y in ranges),
                        f"duplicate or invalid window for {binding}")
                points[binding] = [y for _, y in ranges]
            elif 'opcode = "read"' in a and "weight_ready_cycle" in a:
                mask = r"weight_ready_cycle = (\d+) "
                require(re.sub(mask, "", a) == re.sub(mask, "", c), f"physical MEM changed at {lines}")
                binding = int(re.search(r"address_binding = (\d+) ", a)[1])
                pair = [int(re.search(mask, value)[1]) for value in (a, c)]
                require(pair == changes.setdefault(binding, pair), "different deadlines in one bank")
                counts[binding] += 1
            else:
                raise ValueError(f"unexpected schedule change at line {lines}")
    require(changes.keys() == points.keys() == {5, 65, 69} and sum(counts.values()) == 464,
            "unexpected S320 page changes")
    for i in changes:
        margin = [r - s for r, s in zip(changes[i], points[i])]
        require(margin[0] == margin[1] > 0 and points[i][0] < points[i][1], "invalid ready margin")
    return dict(readiness_fields=counts, ready=changes, stop=points, input_files=len(files), lines=lines,
                program=[sha(p / "task0.ftlpu") for p in folders],
                plan=[sha(p) for p in plans], schedule=[sha(s) for s in schedules])


def audit_device(folders, compiled):
    base = load(folders["joint"] / "summary.json")
    base_files = load(folders["joint"] / "launch.json")["sources"]
    summary = {}
    runs, ffn = {}, {}
    for ix, (tag, folder) in enumerate(folders.items()):
        e = load(folder / "summary.json")
        files = load(folder / "launch.json")["sources"]
        require(files.keys() == base_files.keys(), "different S320 manifest entries")
        expected_changes = {"attention/task0.ftlpu", "attention/model.ftlpum"} if ix else set()
        require({k for k in files if files[k] != base_files[k]} == expected_changes, "external input changed")
        require(files["attention/task0.ftlpu"] == compiled["program"][-1 if ix else 0],
                "executed a different nominal task")
        for job in ("run1", "diag1"):
            policy = fields((folder / f"{job}.policy").read_text())
            require(policy.get("FTLPU_PIN_MXM_RESULT_STREAMS") == "0"
                    and policy.get("diagnose") == str(int(job == "diag1")), f"{tag}/{job} policy")
        require(all(e["execution"][k] == base["execution"][k] for k in ("runner", "exporter")),
                "different executables")
        require(all(e[k] == base[k] for k in (
            "checkpoint", "synthetic_hidden", "target", "logical_mac", "mxm_slots", "vxm_slots", "net",
            "host_operations", "native_bit_differences", "transport", "source_thresholds",
            "end_to_end_threshold_pass", "frames", "simultaneous", "net_idle")), "computation changed")
        for name in STAGES:
            x, y = e["packages"][name], base["packages"][name]
            require(x["icu"]["native_images"] == y["icu"]["native_images"]
                    and x["result"] == y["result"] and x["timing"]["net"] == y["timing"]["net"],
                    f"unexpected computation change at {name}")
        table = {int(r["binding"]): r for r in records(folder / "attention-nvx2.csv")}
        runs[tag] = page_times(folder, "attention", table)
        ffn[tag] = page_times(folder, "ffn", {int(r["binding"]): r for r in records(folder / "ffn-nvx2.csv")})
        summary[tag] = aggregate(folder, tag, e, folder / "run1")
    a, b = runs["joint"], runs["independent"]
    require(a.keys() == b.keys() and len(a) == 64, "attention leases")
    changed = {}
    for i in a:
        old, new = a[i], b[i]
        require(all(old[k] == new[k] for k in ("bank", "physical_bytes")), "page changed")
        if i in compiled["stop"]:
            require([old["logical_stop"], new["logical_stop"]] == compiled["stop"][i]
                    and [old["ready"], new["ready"]] == compiled["ready"][i], f"unverified change {i}")
        else:
            require(all(old[k] == new[k] for k in ("logical_stop", "ready", "lease")), f"unrelated cut {i}")
        if old["additional_wait"] != new["additional_wait"] or i in compiled["stop"]:
            changed[i] = dict(joint=old, independent=new, saved=old["additional_wait"] - new["additional_wait"])
    changes = delta(summary["joint"], summary["independent"])
    x, y = ffn["joint"], ffn["independent"]
    require(x.keys() == y.keys() and len(x) == 105, "FFN leases")
    ffn_wait = {}
    for i in x:
        require(all(x[i][k] == y[i][k] for k in ("logical_stop", "ready", "lease", "bank", "physical_bytes",
                                                  "streams")), f"FFN page {i} changed")
        if x[i]["additional_wait"] != y[i]["additional_wait"]:
            ffn_wait[i] = x[i]["additional_wait"] - y[i]["additional_wait"]
    waiting = dict(attention=sum(r["saved"] for r in changed.values()), ffn=sum(ffn_wait.values()))
    changes["upload_by_stage"] = link_costs(summary["joint"], summary["independent"], changes, waiting)
    return dict(variants=summary, savings=changes, affected=changed, ffn_wait=ffn_wait)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "legacy", "after", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("joint", "independent"):
        parser.add_argument("--" + name, type=Path)
    opts = parser.parse_args()
    static = audit_compiler(opts.before, opts.legacy, opts.after)
    print(static["readiness_fields"], static["stop"])
    report = {"static": static}
    if opts.joint or opts.independent:
        require(opts.joint and opts.independent, "supply both runs")
        report.update(audit_device({"joint": opts.joint, "independent": opts.independent}, static))
        print(report["savings"])
    opts.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
