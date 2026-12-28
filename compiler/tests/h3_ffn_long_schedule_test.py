"""Audit the two long MAX H3 templates against their pre-overlap schedules.

This checks the raw Schedule, separately from the runtime/ICU trace audit.
No cycle is added to or removed from an executable program here.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from row_program_review import require, review


def audit(path, rows):
    waves = defaultdict(list)
    mxm = defaultdict(list)
    mem = defaultdict(list)
    pages = []
    frames = []
    for line in path.open(encoding="utf8"):
        if not any(op in line for op in ("mem_transfer", "native_w8_tile",
                                         "native_vxm_frames", "c2c.window.binding:")):
            continue
        f = {k: int(v) for k, v in re.findall(r"(\w+) = (-?\d+) : i64", line)}
        if "c2c.window.binding:" in line:
            pages.append(f["end"])
        elif "native_w8_tile" in line:
            start = f["cycle"] + f["compute_offset"]
            require(f["tokens"] == rows, "MXM row mismatch")
            unit = f["unit_id"]
            waves[start].append(unit)
            mxm[unit].append((start, f["cycle"]+f["load_offset"], "buffer = true" in line))
        elif "native_vxm_frames" in line:
            frames.append((f["cycle"], f["resident_count"], f["resident_interval"]))
        elif "mem_transfer" in line:
            at = f["cycle"]
            last = (at + (f["repeat_count"]-1)*f["repeat_interval"]
                    + (f["group_count"]-1)*f["group_interval"])
            key = (f["hemisphere"], f["bank"], f["slice"])
            mem[key].append((at, last, 3 if "delay3 = true" in line else 1))
    require(len(pages) == len(set(pages)) == 105, "page count")
    require(sorted(mxm) == list(range(4)) and sum(map(len, mxm.values())) == 2295, "MXM count")
    require(len(frames) >= 45 and all((n, ii) == (rows, 1) for _, n, ii in sorted(frames)[:45]),
            "gate count or interval")
    # Queue separation varies linearly with superlane. Test both endpoints.
    for key, ops in mem.items():
        ops.sort()
        for (_, last, d), (at, _, e) in zip(ops, ops[1:]):
            require(last < at and last + 19*d < at + 19*e, f"interleaved MEM queue {key} at {at}")
    starts = sorted(waves)
    gaps = Counter(b-a-rows for a, b in zip(starts, starts[1:]))
    require(min(gaps) >= 0, "partly overlapping Compute waves")
    require(all(len(x) == len(set(x)) for x in waves.values()), "repeated MXM in a wave")
    return dict(waves=len(waves), concurrency=dict(Counter(map(len, waves.values()))),
                gaps=dict(gaps), gap_cycles=sum(n*d for d, n in gaps.items()),
                mem_operations=sum(map(len, mem.values())), queues=len(mem),
                frames=len(frames), pages=len(pages),
                repeated_buffer=sum(x[2] == y[2] for ops in mxm.values()
                                    for x, y in zip(sorted(ops), sorted(ops)[1:])))


def compare(manifest, control):
    current, previous = [json.loads(m.read_bytes()) for m in (manifest, control)]
    require(current["rows"] == previous["rows"] == 14896, "different logical requests")
    require(current["requests"] == previous["requests"], "row selection changed")
    data = review(manifest)
    require(current["selection_policy"] == "preserve_baseline_net_mxm"
            and data["selected"]["static_net_mxm_pct"] >= 98, "missing MXM floor")
    checked = {}
    for height in (current["main_rows"], current["tail_rows"]):
        def read(m, doc):
            v = next(t for t in doc["variants"] if t["rows"] == height)
            return audit(m.parent/doc["root"]/v["directory"]/"decoder_layer.schedule.mlir", height)
        a, b = read(control, previous), read(manifest, current)
        require(b["repeated_buffer"] == 0, "weight buffer alternation")
        require(a["frames"] == b["frames"] and b["waves"] < a["waves"]
                and b["gap_cycles"] < a["gap_cycles"], "lost long-row overlap")
        checked[height] = dict(control=a, optimized=b)
    return checked


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--control", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(compare(args.manifest, args.control), indent=2))
