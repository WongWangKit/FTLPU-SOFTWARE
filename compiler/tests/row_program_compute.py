"""Count MXM Compute slots and their union in the selected unlinked schedules."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json
import re


def compute(schedule, rows):
    raw = schedule.read_bytes()
    edges = []
    for line in raw.splitlines():
        if b"ftlpu.schedule.native_w8_tile " not in line:
            continue
        record = {k: int(v) for k, v in re.findall(rb"([a-z_]+) = ([0-9]+) : i64", line)}
        tick = record[b"cycle"] + record[b"compute_offset"]
        unit = record[b"unit_id"]
        if record[b"tokens"] != rows or unit not in range(4):
            raise ValueError("unexpected H3 Compute geometry")
        # The last event at an edge follows any releases on that edge.
        edges.extend([(tick, 1, unit), (tick + rows, -1, unit)])
    if len(edges) != 2 * 2295:
        raise ValueError("missing or extra W8 work")
    active = set()
    hist = Counter()
    prev = 0
    for tick, sign, unit in sorted(edges):
        hist[len(active)] += tick - prev
        prev = tick
        if sign == 1:
            if unit in active:
                raise ValueError("overlapping computations on one MXM")
            active.add(unit)
        else:
            active.remove(unit)
    if active:
        raise ValueError("unclosed MXM")
    return hist, prev, sha256(raw).hexdigest()


def audit(file):
    p = json.loads(file.read_bytes())
    if p["width"] != 5376 or p["matrix_word"] != 320:
        raise ValueError("requires the MAX H3 FFN")
    counts = Counter(r["physical_rows"] for r in p["requests"])
    programs = {}
    total = Counter()
    for rows, count in sorted(counts.items()):
        v, = [v for v in p["variants"] if v["rows"] == rows]
        hist, last, digest = compute(file.parent / p["root"] / v["directory"] /
                                     "decoder_layer.schedule.mlir", rows)
        if last > v["static_cycles"]:
            raise ValueError("Compute beyond image end")
        hist[0] += v["static_cycles"] - last
        programs[rows] = dict(schedule_sha256=digest, uses=count, concurrency=hist)
        total.update({k: ticks * count for k, ticks in hist.items()})
    slots = sum(k * ticks for k, ticks in total.items())
    cycles = sum(total.values())
    if cycles != p["static_cycles"] or slots != (p["rows"] + p["padding"]) * 2295:
        raise ValueError("coverage mismatch")
    baseline, = [v["static_cycles"] for v in p["variants"] if v["rows"] == 320]
    budget = (p["rows"] + p["padding"]) * baseline // 320
    union = cycles - total[0]
    return dict(scope="selected_static_schedules", programs=programs, concurrency=total,
                mxm_slots=slots, static_cycles=cycles, compute_union=union,
                budget_at_single_word_mxm=budget, excess_cycles=cycles - budget,
                mxm_pct=100 * slots / (4 * cycles),
                mxm_pct_if_only_idle_removed=100 * slots / (4 * union),
                excess_after_idle_removal=union - budget)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    print(json.dumps(audit(parser.parse_args().manifest), indent=2))
