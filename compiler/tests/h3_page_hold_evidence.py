"""Audit executed H3 S320 page holds against the drained NVX2 control."""
import argparse
import collections
import json
from pathlib import Path
import re
import numpy as np
import h3_vxm_column_evidence as ev


def intervals(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def check_buffer_turnaround(rows, dequant):
    """Compare physical Supercell edges, including the registered activation."""
    banks = collections.defaultdict(lambda: {"load": [], "compute": []})
    for r in rows:
        stream = r["stream"]
        if stream not in ("load", "compute"):
            continue
        ev.check(int(r["count"]) == (320 if stream == "compute" else 1),
                 "expected a complete column-load panel")
        bank = (int(r["unit"]), int(r["effective_weight_buffer"]))
        banks[bank][stream].append(int(r["start"]))
    margins = []
    for bank, events in banks.items():
        loads, computes = sorted(events["load"]), sorted(events["compute"])
        ev.check(len(loads) == len(computes), f"{bank}: unpaired load")
        for load, start in zip(loads, computes):
            ev.check(start >= load + dequant + 320, f"{bank}: premature compute")
        for compute, load in zip(computes, loads[1:]):
            # The last activation is accepted at compute+319+1. The first
            # shift of the replacement must occur strictly after this edge.
            margin = load + dequant - (compute + 320)
            ev.check(margin > 0, f"{bank}: overwrite at {load + dequant}")
            margins.append(margin)
    ev.check(len(banks) == 8 and len(margins) == 2287, "missing physical reuse")
    return min(margins)


def audit(root, ref, held):
    metadata, result = ev.metrics(root, ref, 5376, 14336, True)
    check = ev.check
    files = [root / Path(p).name for p in (root / "inputs.txt").read_text().splitlines()]
    check(len(files) == len(set(files)) == 219 and
          [ev.sha(p.read_bytes()) for p in files] == metadata["inputs"], "physical inputs")
    for name, field in (("task0.ftlpu", "image"), ("model.ftlpum", "package")):
        check(ev.sha((root / name).read_bytes()) == metadata[field], name)
    check(result["column_count"] == 45 and result["column_interval"] == 1,
          "expected 45 single-pass II=1 column commands")
    begin, end = result["invocation"]
    capture = ev.Capture(root)
    resources = ev.MXM + ev.VXM + ["ICU.PageReadyWait", "ICU.ComputeFrozen"]
    live = {name: np.zeros(end, dtype=bool) for name in resources}
    for row in ev.csv_rows(capture.read("runtime.pipeline.csv")):
        name = row["resource"]
        if name in live:
            for a, b in ev.ranges(row):
                check(begin <= a < b <= end, f"{name} outside invocation")
                live[name][a:b] = True
        elif name.startswith("SXM."):
            check(not list(ev.ranges(row)), "unexpected SXM activity")
    m, v = (np.any([live[key] for key in keys], axis=0) for keys in (ev.MXM, ev.VXM))
    wait, freeze = live["ICU.PageReadyWait"], live["ICU.ComputeFrozen"]
    check(not np.any((m | v) & wait), "observed operation while waiting")
    if held:
        check(freeze.any() and np.array_equal(wait, freeze), "incomplete HOLD trace")
    else:
        check(not freeze.any(), "baseline must use draining page barriers")
    ticks = np.flatnonzero((np.arange(end) >= begin) & ~wait)
    check(len(ticks) == result["compute_window"]["cycles"], "net window mismatch")
    logical_m, logical_v = m[ticks], v[ticks]
    both_idle = ~(logical_m | logical_v)
    runs = list(ev.csv_rows(capture.read(ev.ICU + "native_mxm_runs.csv")))
    hw = json.loads(capture.read("target_config.json"))
    margin = check_buffer_turnaround(runs, hw["mxm"]["dequant_stages"])
    waves = set()
    for run in runs:
        if run["stream"] != "compute":
            continue
        start, count, stride = (int(run[k]) for k in ("start", "count", "interval"))
        check(stride == 1 and count % 320 == 0, "unrecognized Compute macro")
        waves.update(range(start, start + count, 320))
    waves = sorted(waves)
    check(len(waves) == 620 and logical_m.sum() == 620 * 320, "incorrect MXM wave coverage")
    gaps = np.diff(waves) - 320
    check(np.all(gaps >= 0), "overlapping MXM waves")
    schedule = (root / "decoder_layer.schedule.mlir").read_text()
    windows = []
    for line in schedule.splitlines():
        if "c2c.window.binding:" not in line or "timeline " not in line:
            continue
        fields = dict(re.findall(r"(start|end) = (\d+)", line))
        windows.append((int(fields["start"]), int(fields["end"])))
    windows.sort()
    check(len(windows) == 107 and all((b-a == 1 if held else b-a >= 99)
          for a, b in windows), "invalid page boundaries")
    # Replay the wall-time stop and release from transport completion
    # independently of the pipeline's page-wait rectangles.
    log = capture.read("execution.log").decode(errors="replace")
    pages = [dict((k, int(v)) for k, v in re.findall(r"(\w+)=(\d+)", line))
             for line in log.splitlines() if "executable page complete:" in line]
    check(len(pages) == len(windows), "incomplete page log")
    page_wait = np.zeros(end, dtype=bool)
    origin, previous = begin, 0
    for (_, stop), p in zip(windows, pages):
        # transport_ready is the release edge. The completion observer
        # records actual_ready on the following edge.
        ready = p["transport_ready"]
        check(previous < p["actual_start"] < ready and ready + 1 == p["actual_ready"] <= end,
              "invalid transfer order")
        arrival = origin + stop
        if ready > arrival:
            page_wait[arrival:ready] = True
            origin += ready - arrival
        check(ticks[stop] == origin + stop, "resume at wrong logical edge")
        previous = ready
    check(np.array_equal(wait, page_wait), "wait differs from weight completion log")
    indices = np.searchsorted(waves, [b for a, b in windows[1:]]) - 1
    check(len(set(indices)) == 106 and min(indices) >= 0 and max(indices) < len(gaps),
          "unmatched page boundary")
    first, last = waves[0], waves[-1] + 320
    by_page = int(sum(both_idle[waves[i]+320:waves[i+1]].sum() for i in indices))
    buckets = dict(startup=int(both_idle[:first].sum()), page=by_page,
                   internal=int(both_idle[first:last].sum())-by_page,
                   tail=int(both_idle[last:].sum()))
    check(sum(buckets.values()) == int(both_idle.sum()), "idle cycle accounting")
    if held:
        check(max(gaps[indices]) <= 8, "unhidden page drain bubble")
    report = {key: result[key] for key in (
        "invocation", "ingress", "pure_wait", "diagnostic", "output", "output_ready",
        "mismatches", "overlap", "runner", "exporter", "target", "pipeline",
        "compute_window", "input_to_output_ready", "compute_runs", "column_count",
        "reduction_commands", "matched_mem_macros", "matched_mem_issues")}
    report.update(minimum_shift_separation=margin, dual_idle=int(both_idle.sum()), idle_breakdown=buckets,
                  held_cycles=int(freeze.sum()), wait_intervals=len(intervals(wait)),
                  page_gaps=dict(collections.Counter(map(int, gaps[indices]))),
                  other_gaps=dict(collections.Counter(map(int, np.delete(gaps, indices)))),
                  mxm_busy=int(logical_m.sum()), vxm_busy=int(logical_v.sum()),
                  page_count=len(windows), final_compute_end=last,
                  tail_cycles=len(ticks)-last)
    if capture.z:
        capture.z.close()
    return metadata, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--require-net-90", action="store_true")
    args = parser.parse_args()
    ref = args.reference.read_bytes()
    old, before = audit(args.baseline, ref, False)
    new, after = audit(args.candidate, ref, True)
    for field in ("logical_inputs", "logical_macs_by_op", "target", "inputs", "outputs"):
        ev.check(old[field] == new[field], "different " + field)
    ev.check((args.baseline / "plan.mlir").read_bytes() ==
             (args.candidate / "plan.mlir").read_bytes(), "different Plan")
    print(json.dumps(dict(reference=ev.sha(ref), baseline=before, candidate=after), indent=2))
    if args.require_net_90:
        stats = after["compute_window"]
        ev.check(stats["mxm_slot_cycles"] * 10 >= 9 * 4 * stats["cycles"],
                 "net MXM is below 90%")


if __name__ == "__main__":
    main()
