"""Summarize the native runtime pipeline CSV using physical half-open intervals."""

import argparse
import csv
import heapq
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

SCOPES = ("Session.Invocation", "MoE.Router", "MoE.Page", "MoE.Task")
GEOMETRY = ("mxms_per_side", "rows", "columns", "terms", "outputs", "vxm_tiles")
SIGNALS = {"Trace.Sampled", "C2C.HostInput", "ICU.ImemLoadWait", "ICU.ComputeHold", "ICU.PageReadyWait",
           "MoE.WeightPending", "MoE.Dispatch", "MoE.CombineActive", "RCU.Execute",
           "VXM.TopKActive", "VXM.TileBusy", "VXM.InputWait", "VXM.Input", "VXM.Result",
           "VXM.Command", "VXM.Execute", "VXM.Configure", *SCOPES}
MXM = {"Busy", "Compute", "MAC", "WeightIngress", "Result", "Backend", "Load", "Dequant", "Parameter"}


def edges(start, end, inner, stride, outer, pitch, key, count, detail):
    # Stream only pattern boundaries. Two streams keep overlapping waves sorted.
    def side(sign):
        for j in range(outer):
            for i in range(inner):
                offset = j * pitch + i * stride
                scope = (key, start + offset, end + offset, detail) if key in SCOPES else ()
                yield (start if sign > 0 else end) + offset, key, sign * count, scope

    yield from heapq.merge(side(1), side(-1))


def read_patterns(path):
    patterns, geometry = [], None
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = row["resource"]
            if key not in SIGNALS and not (key.startswith("MXM.") and key.split(".")[-1] in MXM):
                continue
            detail, runtime, _ = row["detail"].partition(" source=runtime")
            if not runtime or int(row["skip_first"]):
                raise ValueError("expected a native runtime trace with unskipped repeats")
            fields = dict(v.split("=", 1) for v in detail.split() if "=" in v)
            if key == "Trace.Sampled":
                config = {k: int(fields[k]) for k in GEOMETRY}
                if min(config.values()) <= 0 or (geometry and config != geometry):
                    raise ValueError("invalid or changing hardware configuration")
                geometry = config
            if key == "ICU.PageReadyWait" and "queue" in fields:
                key = "ICU.QueueWait"
            if key == "RCU.Execute" and detail.startswith("ROUTE_ADDR "):
                key = "RCU.Gather"
            count = int(fields.get("active_rows", fields.get("tiles", "1")))
            a, b, n, s, m, t = (int(row[k]) for k in (
                "start", "end", "inner_count", "inner_interval", "outer_count", "outer_interval"))
            if b <= a or min(n, m, count) < 1 or (n > 1 and s <= 0) or (m > 1 and t < (n - 1) * s):
                raise ValueError(f"invalid runtime pattern at {key} cycle {a}")
            patterns.append(edges(a, b, n, s, m, t, key, count, detail))
    if not geometry:
        raise ValueError("missing Trace.Sampled; regenerate pipeline.csv with native activity sampling")
    return geometry, heapq.merge(*patterns)


def spans(events):
    active, scopes = Counter(), set()
    last = None
    for cycle, changes in itertools.groupby(events, key=lambda e: e[0]):
        if last is not None and active["Trace.Sampled"]:
            yield last, cycle, active, scopes
        for _, key, delta, scope in changes:
            active[key] += delta
            if scope:
                (scopes.add if delta > 0 else scopes.remove)(scope)
        last = cycle


def context(active):
    # Coincidence, never a claim of causality. A queue-local event wait can
    # overlap useful work on every other engine.
    for key, label in (("C2C.HostInput", "host_input"), ("ICU.ImemLoadWait", "program_load"),
                       ("ICU.ComputeHold", "dispatch_hold"),
                       ("MoE.WeightPending", "expert_weight_pending"), ("RCU.Gather", "input_gather"),
                       ("VXM.TopKActive", "topk"), ("MoE.CombineActive", "combine"),
                       ("RCU.Execute", "routing"), ("MoE.Task", "inside_task"),
                       ("MoE.Dispatch", "task_transition"), ("MoE.Page", "page"),
                       ("MoE.Router", "router")):
        if active[key]:
            return label
    return "unclassified"


def measure(active, units, g):
    """Return additive rates and disjoint gap categories for this constant state."""
    rates, gaps = {}, {}

    def rate(key, value):
        rates[key] = int(value)

    for key, signal in (("sampled", "Trace.Sampled"), ("program_load", "ICU.ImemLoadWait"),
                        ("dispatch_hold", "ICU.ComputeHold"), ("queue_event_wait", "ICU.QueueWait"),
                        ("expert_weight_pending", "MoE.WeightPending"), ("gather", "RCU.Gather"),
                        ("combine", "MoE.CombineActive"), ("topk", "VXM.TopKActive")):
        rate(key, bool(active[signal]))
    any_mac = any(active[u + ".MAC"] for u in units)
    waiting, busy = active["VXM.InputWait"], active["VXM.TileBusy"]
    if not 0 <= waiting <= g["vxm_tiles"] or not 0 <= busy <= g["vxm_tiles"]:
        raise ValueError("invalid VXM tile occupancy")
    rate("vxm_busy", bool(busy))
    rate("vxm_busy_tiles", busy)
    rate("vxm_wait_tiles", waiting)
    rate("vxm_input_wait", bool(waiting))
    rate("vxm_all_tiles_wait", waiting == g["vxm_tiles"])
    rate("vxm_no_input_progress", waiting and not active["VXM.Input"])
    for name in ("Command", "Execute", "Input", "Result"):
        rate("vxm_" + name.lower(), bool(active["VXM." + name]))
    rate("any_mac", any_mac)
    rate("mac_and_weight_pending", any_mac and bool(active["MoE.WeightPending"]))
    rate("mac_and_vxm_busy", any_mac and busy > 0)
    rate("mac_and_vxm_execute", any_mac and active["VXM.Execute"])
    rate("no_mac_or_vxm_tiles", not any_mac and not busy)
    reason = context(active)
    if waiting:
        gaps["VXM"] = ("input_wait", "all_tiles" if waiting == g["vxm_tiles"] else "partial_tiles")
    elif not busy:
        gaps["VXM"] = ("no_busy_tile", "configure" if active["VXM.Configure"] else reason)
    for unit in units:
        prefix = unit + "."
        cells, ingress = active[prefix + "MAC"], bool(active[prefix + "WeightIngress"])
        if not 0 <= cells <= g["rows"] * g["columns"]:
            raise ValueError(f"invalid {unit} supercell occupancy")
        for name in MXM - {"MAC"}:
            rate(prefix + name, bool(active[prefix + name]))
        rate(prefix + "mac_active", bool(cells))
        rate(prefix + "macs", cells * g["terms"] * g["outputs"])
        rate(prefix + "mac_weight_overlap", cells and ingress)
        if not cells:
            if active[prefix + "Busy"]:
                gaps[unit] = ("busy_no_mac", "weight_ingress" if ingress else "pipeline")
            else:
                gaps[unit] = ("idle", reason)
    return rates, gaps


def summarize(counters, units, g):
    result = dict(counters)
    cycles = counters["sampled"]
    def pct(key, numerator, denominator):
        result[key] = round(100 * numerator / denominator, 6) if denominator else None

    peak = cycles * g["rows"] * g["columns"] * g["terms"] * g["outputs"]
    for unit in units:
        p = unit + "."
        result[p + "idle"] = cycles - counters[p + "Busy"]
        pct(p + "mac_util_pct", counters[p + "macs"], peak)
        pct(p + "busy_pct", counters[p + "Busy"], cycles)
        pct(p + "ingress_overlap_pct", counters[p + "mac_weight_overlap"], counters[p + "WeightIngress"])
    pct("mxm_mac_util_pct", sum(counters[u + ".macs"] for u in units), peak * len(units))
    pct("vxm_tile_busy_pct", counters["vxm_busy_tiles"], cycles * g["vxm_tiles"])
    pct("vxm_execute_pct", counters["vxm_execute"], cycles)
    pct("vxm_wait_tile_pct", counters["vxm_wait_tiles"], cycles * g["vxm_tiles"])
    return result


def handoffs(active, units, task, a, b, previous, writer):
    # Pair adjacent signals only within a task. No tensor ID is available
    # to establish a RAW dependency or infer avoidable stall cycles.
    if not task:
        previous.clear()
        return
    for source, target in (("MXM.Result", "VXM.Input"), ("VXM.Result", "MXM.Compute")):
        producer = (any(active[u + ".Result"] for u in units) if source == "MXM.Result"
                    else active[source])
        consumer = (any(active[u + ".Compute"] for u in units) if target == "MXM.Compute"
                    else active[target])
        if producer:
            previous[source] = (task, b)
        if consumer and source in previous:
            owner, end = previous.pop(source)
            if owner == task and a >= end:
                writer.writerow((source, end, target, a, a - end, task[1], task[3]))


def analyze(path, output):
    g, events = read_patterns(path)
    units = [f"MXM.{side}{i}" for side in "EW" for i in range(g["mxms_per_side"])]
    output.mkdir(exist_ok=True, parents=True)
    totals, scopes = Counter(), defaultdict(Counter)
    pending, breakdown = {}, defaultdict(Counter)
    start = end = None
    previous = {}
    with (output / "stalls.csv").open("w", newline="", encoding="utf-8") as f, \
            (output / "handoffs.csv").open("w", newline="", encoding="utf-8") as h:
        transitions = csv.writer(h)
        transitions.writerow(("source", "result_end", "target", "target_start", "gap_cycles",
                              "task_start", "detail"))
        writer = csv.writer(f)
        writer.writerow(("start", "end", "cycles", "unit", "state", "context", "scope", "detail"))

        def flush(unit):
            a, b, (state, label), scope = pending.pop(unit)
            writer.writerow((a, b, b - a, unit, state, label, *scope))
            breakdown[unit][state + "." + label] += b - a

        for a, b, active, current in spans(events):
            if start is None:
                start = a
            end = b
            rates, gaps = measure(active, units, g)
            delta = {k: v * (b - a) for k, v in rates.items()}
            totals.update(delta)
            for scope in current:
                scopes[scope].update(delta)
            scope = max(current, key=lambda r: SCOPES.index(r[0]), default=("trace", a, b, ""))
            handoffs(active, units, scope if scope[0] == "MoE.Task" else None, a, b, previous, transitions)
            label = (scope[0], scope[3])
            for unit in list(pending):
                _, last, gap, old_label = pending[unit]
                if last != a or gap != gaps.get(unit) or old_label != label:
                    flush(unit)
            for unit, gap in gaps.items():
                if unit in pending:
                    pending[unit][1] = b
                else:
                    pending[unit] = [a, b, gap, label]
        for unit in sorted(pending):
            flush(unit)

    if not totals["sampled"]:
        raise ValueError("no sampled cycles")
    summary = summarize(totals, units, g)
    with (output / "stats.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, ["scope", "start", "end", "detail", *sorted(summary)], restval=0)
        writer.writeheader()
        writer.writerow(dict(scope="trace", start=start, end=end, detail="", **summary))
        for (scope, a, b, detail), counts in sorted(scopes.items(), key=lambda x: x[0][1:3]):
            writer.writerow(dict(scope=scope, start=a, end=b, detail=detail, **summarize(counts, units, g)))
    report = dict(start=start, end=end, geometry=g, totals=summary, gap_cycles=breakdown)
    (output / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipeline", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = analyze(args.pipeline, args.output or args.pipeline.parent / "analysis")
    print(json.dumps(report["totals"], sort_keys=True))
