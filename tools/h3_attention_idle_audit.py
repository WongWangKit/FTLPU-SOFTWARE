"""Audit every jointly idle issue cycle of a connected H3 attention CModel run."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import shutil

import numpy as np

from lpu32_idle_cycles import mark, spans
from run_dense_pipelines import embedded_viewer


def activity(resource, detail, active):
    if resource in active:
        if resource.startswith("VXM.") and detail.split()[0] in {"bypass", "nop", "noop"}:
            return "VXM bypass"
        return resource
    if resource == "ICU.PageReadyWait":
        return "page wait" if detail.startswith("wait=page_ready ") else None
    if resource == "ICU.Reload":
        return "reload"
    if resource.startswith("SXM."):
        return "SXM"
    if resource.startswith("MXM."):
        return "MXM " + resource.split(".")[-1]
    if resource.startswith("MEM."):
        return "MEM " + resource.split(".")[-1]
    if resource.startswith("C2C."):
        return "C2C"
    return None


def timeline_labels(directory, cycles):
    plan = json.loads((directory / "graph_plan.json").read_bytes())
    fallback = [("operator boundary", 0, cycles)]
    fallback.extend((n["name"], n["nominal_start"], n["nominal_end"])
                    for n in plan["nodes"] if "nominal_start" in n)
    command = (directory / "command.mlir").read_text()
    pattern = r'command.timeline \{end = (\d+) : i64, name = "([^"]+)", start = (\d+)'
    events = defaultdict(list)
    for end, name, start in re.findall(pattern, command):
        events[int(start)].append((name, 1))
        events[int(end)].append((name, -1))
    labels = []
    index = {}
    def intern(name):
        if name not in index:
            index[name] = len(labels)
            labels.append(name)
        return index[name]
    ids = np.zeros(cycles, np.int32)
    for name, start, end in fallback:
        ids[start:end] = intern(name)
    open_names = Counter()
    prev = 0
    for t, changes in sorted(events.items()):
        if t > prev and open_names:
            ids[prev:t] = intern(" | ".join(sorted(open_names)))
        for name, change in changes:
            open_names[name] += change
            if not open_names[name]:
                del open_names[name]
        prev = t
    return ids, labels


def audit(directory):
    report = json.loads((directory / "summary.json").read_bytes())
    if report["status"] != "passed":
        raise ValueError("Expected a numerically accepted execution")
    rt, usage = report["runtime"], report["compute_utilization"]
    ready, trace_end = rt["output_ready_cycle"], rt["total_cycles_including_readback"]
    trace = directory / "runtime.pipeline.csv"
    alignment = json.loads((directory / "runtime_phase_alignment.json").read_bytes())
    if alignment["minimum_enabled_clock_offset"] or alignment["maximum_enabled_clock_offset"]:
        raise ValueError("This trace needs a piecewise nominal time mapping")
    units = usage["active"]
    masks = {k: np.zeros(trace_end, np.uint8) for k in units}
    with trace.open(newline="") as f:
        for row in csv.DictReader(f):
            key = activity(row["resource"], row["detail"], units)
            if key is None:
                continue
            if key not in masks:
                masks[key] = np.zeros(trace_end, np.uint8)
            mark(masks[key], *(int(row[k]) for k in ("start", "end", "inner_count", "inner_interval",
                                                      "outer_count", "outer_interval", "skip_first")))
    mxm = np.zeros(ready, np.uint8)
    vxm = np.zeros(ready, np.uint8)
    for name, n in units.items():
        assert masks[name].sum() == n
        counts = mxm if name.startswith("MXM.") else vxm
        counts += masks[name][:ready]
    busy = (mxm != 0) | (vxm != 0)
    idle = ~busy
    context = np.zeros(ready, np.uint8)
    context[:rt["input_cycles"]] = 1
    for i, key in enumerate(("page wait", "reload"), 2):
        if key in masks:
            context[masks[key][:ready] != 0] = i
    counts = np.bincount(context, minlength=4)
    enabled_cycles = rt["invocation_cycles"] - rt["weight_page_runtime_wait_cycles"] - rt["imem_reload_cycles"]
    assert list(counts) == [enabled_cycles, rt["input_cycles"], rt["weight_page_runtime_wait_cycles"],
                            rt["imem_reload_cycles"]]
    nominal, names = timeline_labels(directory, enabled_cycles)
    owner = np.empty(ready, np.int32)
    owner[context == 0] = nominal
    for i, key in enumerate(("input load", "global weight wait", "iMEM reload"), 1):
        owner[context == i] = len(names)
        names.append(key)
    evidence = np.zeros(ready, np.uint32)
    keys = sorted(set(masks) - set(units))
    for bit, key in enumerate(keys):
        evidence |= masks[key][:ready].astype(np.uint32) << bit
    output = directory / "idle_audit"
    output.mkdir(exist_ok=True)
    # Give each input-to-ready cycle exactly one cell, even when multiple
    # heads or ALUs issue together. This differentiates useful overlap from
    # merely assigning more rates to an unchanged elapsed time.
    vxm_count=sum(name.startswith("VXM.") for name in units)
    occupancy=np.bincount(mxm.astype(np.int64)*(vxm_count+1)+vxm)
    with (output/"resource_concurrency.csv").open("w", newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["mxm_compute_units","effective_vxm_slots","cycles"])
        for i in np.flatnonzero(occupancy):
            writer.writerow([*divmod(int(i), vxm_count+1), int(occupancy[i])])
    assert occupancy.sum()==ready and occupancy[0]==idle.sum()
    histogram = Counter()
    cycles_by_phase = Counter()
    longest = []
    cuts = np.r_[0, np.flatnonzero((idle[1:] != idle[:-1]) | (owner[1:] != owner[:-1]) |
                                    (evidence[1:] != evidence[:-1])) + 1, ready]
    gap_count = 0
    with (output / "idle_intervals.csv").open("w", newline="") as f, \
         (output / "idle_evidence.csv").open("w", newline="") as g:
        intervals, details = csv.writer(f), csv.writer(g)
        intervals.writerow(["gap", "start", "end_exclusive", "cycles", "previous_compute", "next_compute"])
        details.writerow(["gap", "start", "end_exclusive", "cycles", "compiler_interval", "runtime_activity"])
        for a, b in spans(idle):
            if not idle[a]:
                continue
            gap_count += 1
            previous = " | ".join(k for k in units if a and masks[k][a-1])
            next_issue = " | ".join(k for k in units if b<ready and masks[k][b])
            intervals.writerow([gap_count, a, b, b-a, previous or "first input", next_issue or "output ready"])
            longest.append((int(b-a), int(a), int(b)))
            fragments = cuts[np.searchsorted(cuts, a):np.searchsorted(cuts, b)+1]
            for lo, hi in zip(fragments[:-1], fragments[1:]):
                observed = " + ".join(key for bit, key in enumerate(keys) if evidence[lo] & (1 << bit))
                observed = observed or "no recorded FU/transfer issue"
                phase = names[owner[lo]]
                details.writerow([gap_count, lo, hi, hi-lo, phase, observed])
                histogram[observed] += int(hi-lo)
                cycles_by_phase[phase.split(".")[0]] += int(hi-lo)
    assert sum(histogram.values()) == sum(cycles_by_phase.values()) == int(idle.sum())
    summary = dict(output_ready_cycle=ready, diagnostic_readback_excluded=trace_end-ready,
                   joint_idle=int(idle.sum()), joint_idle_intervals=gap_count,
                   any_effective_compute=int(busy.sum()), longest=sorted(longest,reverse=True)[:20],
                   mxm_only=int(np.count_nonzero((mxm!=0)&(vxm==0))),
                   vxm_only=int(np.count_nonzero((vxm!=0)&(mxm==0))),
                   both_compute=int(np.count_nonzero((mxm!=0)&(vxm!=0))),
                   idle_by_stage=dict(cycles_by_phase.most_common()),
                   simultaneous_activity=dict(histogram.most_common()))
    (output / "audit.json").write_text(json.dumps(summary, indent=2)+"\n")
    overlay = output / "pipeline.csv"
    shutil.copyfile(trace, overlay)
    with overlay.open("a", newline="") as f:
        writer = csv.writer(f)
        for width, start, end in longest:
            writer.writerow([start,end,"Audit.BothIdle",f"{width} cycles without MXM Compute or effective VXM",
                             "single",1,0,0,1,0,0,0,"none",0])
    embedded_viewer(Path(__file__).parent / "pipeline_viewer",overlay,output / "pipeline.html","H3 attention · joint idle")
    print(directory.name, ready, summary["joint_idle"], gap_count, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    audit(parser.parse_args().directory)
