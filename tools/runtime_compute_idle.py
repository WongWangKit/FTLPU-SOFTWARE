"""List every joint MXM/VXM idle interval in a runtime pipeline, through output ready."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

from lpu32_trace_utilization import vxm_bypass


def category(name, detail):
    # The native viewer also exports occupancy and propagation waves.
    # Only launch lanes count as issued instructions in this report.
    if re.fullmatch(r"MXM\.[EW]\d+\.(Busy|MAC|Result|WeightIngress)", name):
        return None
    if name.startswith("MXM."):
        return "mxm_compute" if name.endswith(".Compute") else "mxm_other"
    if re.fullmatch(r"VXM\.C\d+", name):
        return "vxm_bypass" if vxm_bypass(detail) else "vxm_useful"
    if name.startswith("SXM."):
        return "sxm"
    if name == "ICU.PageReadyWait":
        return "page_wait"
    if name == "C2C.HostInput":
        return "host_input"
    if name.startswith("C2C.") or (name.startswith("MEM.") and ".C2C" in name):
        return "c2c"
    if name.startswith("MEM."):
        return "mem"
    return None


def mark(mask, row):
    start, end = int(row["start"]), int(row["end"])
    width = end - start
    n, step = int(row["inner_count"]), int(row["inner_interval"])
    outer_step = int(row["outer_interval"])
    for j in range(int(row["outer_count"])):
        base = start + j * outer_step
        first = int(j == 0 and int(row["skip_first"]) != 0)
        if base >= len(mask):
            break
        if first >= n:
            continue
        if step <= width:
            mask[base + first*step:base + (n-1)*step + width] = True
        else:
            for i in range(first, n):
                a = base + i*step
                if a >= len(mask):
                    break
                mask[a:a+width] = True


def measure(folder, destination, runtime=None):
    if runtime is None:
        runtime = json.loads((folder / "summary.json").read_bytes())["runtime"]
    limit = runtime["output_ready_cycle"]
    masks = {k: np.zeros(limit, dtype=bool) for k in (
        "mxm_compute", "mxm_other", "vxm_useful", "vxm_bypass", "sxm", "page_wait", "host_input", "c2c", "mem")}
    anchors = []
    with (folder / "runtime.pipeline.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["resource"] == "Paging.Consumer":
                match = re.search(r"\blogical_cycle=(\d+)", row["detail"])
                if match and row["pattern"] == "single":
                    anchors.append((int(row["start"]), int(match[1])))
            k = category(row["resource"], row["detail"])
            if k:
                mark(masks[k], row)
    useful = masks["mxm_compute"] | masks["vxm_useful"]
    issued = useful | masks["mxm_other"] | masks["vxm_bypass"]
    concurrent = {k: masks[k] for k in ("sxm", "mem", "c2c", "host_input", "page_wait")}
    concurrent["no_listed_activity"] = ~(issued | np.logical_or.reduce(list(concurrent.values())))
    result = {"start_cycle": 0, "end_cycle_exclusive": limit}
    # Link command regions only when real page rendezvous independently
    # confirm the mapping from wall time to the advancing compute clock.
    advances = ~masks["page_wait"]
    advances[:runtime["input_cycles"]] = False
    logical = np.r_[0, np.cumsum(advances)]
    path = folder / "command.mlir"
    regions = []
    if path.exists() and anchors and not runtime.get("imem_reload_cycles") and all(
            0 <= wall < limit and int(logical[wall]) == clock for wall, clock in anchors):
        pattern = re.compile(r'command\.timeline \{end = (\d+) : i64, name = "([^"]+)", start = (\d+) : i64')
        with path.open(encoding="utf-8") as commands:
            for line in commands:
                match = pattern.search(line)
                if match and not match[2].startswith(("c2c.", "imem.", "common_barrier.")):
                    regions.append((int(match[3]), int(match[1]), match[2]))
        result["verified_consumer_anchors"] = len(anchors)
    destination.mkdir(exist_ok=True, parents=True)
    columns = ["definition", "start", "end_exclusive", "cycles", *concurrent, "command_regions"]
    with (destination / "idle_intervals.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for name, active in (("no_compute", useful), ("no_mxm_vxm_issue", issued),
                             ("no_observed_fu_transfer_or_wait", ~concurrent["no_listed_activity"])):
            edges = np.flatnonzero(np.diff(np.r_[False, ~active, False]))
            intervals = list(zip(edges[::2].tolist(), edges[1::2].tolist()))
            for a, b in intervals:
                lo, hi = logical[a], logical[b]
                names = dict.fromkeys(label for start, end, label in regions
                                      if lo < hi and lo < end and start < hi)
                writer.writerow(dict(definition=name, start=a, end_exclusive=b, cycles=b-a,
                                     command_regions=" | ".join(names),
                                     **{k: int(m[a:b].sum()) for k, m in concurrent.items()}))
            result[name] = dict(cycles=int((~active).sum()), intervals=len(intervals),
                                longest=sorted(intervals, key=lambda p: p[0]-p[1])[:8],
                                concurrent_cycles={k: int((~active & m).sum()) for k, m in concurrent.items()})
    (destination / "idle_summary.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.folder, args.out or args.folder), indent=2))
