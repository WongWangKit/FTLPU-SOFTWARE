"""Audit transitions using actually accepted hardware commands, not graph nominal times."""

from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(root / "compiler" / name) for name in ("tests", "tools")]
from h3_block_evidence import MXM, VXM, records, window
from h3_block_link import require, sha


def regions(actual, program, stage):
    graph = json.loads((program / stage / "device" / "graph_plan.json").read_text())
    page_names = {entry["binding"]: graph["nodes"][entry["consumer_node"]]["name"]
                  for entry in graph["weight_page_placements"]}
    pages = [item for item in records(actual / "pages.csv") if item["package"] == stage]
    require(len(pages) == len(page_names), "page count")
    names = [page_names[int(page["binding"])].split(".")[0] for page in pages]
    # Identify the last projection family by its actual reader. The final pages
    # may be staggered for different output stripes of the same projection.
    unique = list(dict.fromkeys(names))
    require(len(unique) == (4 if stage == "attention" else 2), "projection groups")
    closing = [name == unique[-1] for name in names]
    require(not closing[0] and closing[-1], "page order")
    if stage == "attention":
        require(sorted(closing) == closing, "attention ordering")
    return pages, closing


def program_masks(folder, signals, stops, closing, pages):
    runs = folder / "task0/icu/native_mxm_runs.csv"
    groups = {}
    shape = (4, len(signals[MXM[0]]))
    for kind in ("opening", "QK", "PV", "closing"):
        groups[kind] = np.zeros(shape, dtype=np.bool_)
    counts = Counter()
    tiles = Counter()
    latencies = Counter()
    issued = list(records(runs))
    for unit in range(4):
        rows = [r for r in issued if int(r["unit"]) == unit]
        def series(stream):
            return sorted((r for r in rows if r["stream"] == stream), key=lambda r: int(r["start"]))
        loads, compute, backend = series("load"), series("compute"), series("backend")
        require(len(loads) == len(compute) == len(backend) > 0, "missing backend")
        for l, c, b in zip(loads, compute, backend):
            start, repeat, ii = [int(c[key]) for key in ("start", "count", "interval")]
            require((repeat, ii) == (int(b["count"]), int(b["interval"])) and ii > 0,
                    "compute/backend mismatch")
            delta = int(b["start"]) - start
            require(delta > 0, "backend latency")
            latencies[delta] += 1
            # Loads can straddle the next stop with their compute still in flight.
            # The binding belongs to the load, never the backend completion.
            page = bisect_right(stops, int(l["start"])) - 1
            if b["backend_op"] == "DirectOut":
                require(folder.name == "attention" and repeat in (128, 320), "direct operand")
                kind = "QK" if repeat == 320 else "PV"
            else:
                require(repeat == 320 and page >= 0, "projection train")
                tiles[page] += 1
                kind = "closing" if closing[page] else "opening"
            times = start + np.arange(repeat) * ii
            require(0 <= start <= times[-1] < shape[-1] and not groups[kind][unit, times].any(),
                    "unit occupied")
            groups[kind][unit, times] = True
            counts[kind] += 1
    for i, rec in enumerate(pages):
        # Full pages have four units. Narrow stripes can leave entire units unused.
        budget = int(rec["physical_bytes"])
        require(0 < tiles[i]*320*320 <= budget, "loaded trains exceed page")
    require(len(latencies) == 1, "inconsistent backend latency")
    require(np.array_equal(np.sum(list(groups.values()), axis=0),
                           np.stack([signals[k] for k in MXM])), "ICU/compute timeline mismatch")
    if folder.name == "attention":
        require(counts["QK"] == counts["PV"] == 56, "missing head")
    return groups, dict(counts), next(iter(latencies)), sha(runs)


def inspect(actual, program, stage):
    folder = actual / "run1" / stage
    timing, signals = window(folder)
    pages, tail = regions(actual, program, stage)
    split = tail.index(True)
    stops = [int(item["logical_stop"]) for item in pages]
    require(stops == sorted(set(stops)), "stop chronology")
    groups, runs, delta, digest = program_masks(folder, signals, stops, tail, pages)
    opening, closing = (groups[k].any(axis=0) for k in ("opening", "closing"))
    heads = (groups["QK"] | groups["PV"]).any(axis=0)
    count = np.sum([signals[k] for k in MXM], axis=0)
    vector = np.sum([signals[k] for k in VXM], axis=0)
    busy = signals["VXM.CommandBusy"]
    sxm = signals["SXM.E.Transpose"] | signals["SXM.W.Transpose"]
    last_in = int(np.flatnonzero(opening)[-1]) + 1
    first_out = int(np.flatnonzero(closing)[0])
    lo, hi = min(last_in, first_out), max(last_in, first_out)

    def interval(lo, hi):
        require(0 <= lo <= hi <= len(count), "range")
        seg = slice(lo, hi)
        m, v = count[seg], vector[seg]
        idle = (m == 0) & (v == 0)
        slots = int(m.sum())
        return dict(begin=lo, end=hi, cycles=hi-lo, mxm_slots=slots,
                    mxm_util=slots/(4*(hi-lo)) if hi > lo else None,
                    lost_slots=4*(hi-lo)-slots, active_units=np.bincount(m.astype(int), minlength=5).tolist(),
                    vxm_slots=int(v.sum()), vxm_busy=int(busy[seg].sum()), vxm_only=int(((m == 0) & (v > 0)).sum()),
                    both=int(((m > 0) & (v > 0)).sum()), neither=int(idle.sum()),
                    neither_but_sxm=int((idle & sxm[seg]).sum()),
                    by_kind={k: int(mask[:, seg].sum()) for k, mask in groups.items()})

    return dict(icu_sha256=digest, pipeline_sha256=sha(folder / "runtime.pipeline.csv"),
                timing=timing, trains=runs, pages=[tail.count(False), tail.count(True)], backend_delay=delta,
                heads_with_opening=int((heads & opening).sum()), heads_with_closing=int((heads & closing).sum()),
                pure_by_projection=[sum(int(e["additional_wait"]) for i, e in enumerate(pages)
                                        if tail[i] == role) for role in (False, True)],
                role_changes=sum(a != b for a, b in zip(tail, tail[1:])),
                boundary_kind="interleaved" if first_out < last_in else "between",
                simultaneous_opening_closing=int((opening & closing).sum()),
                whole=interval(0, len(count)), stop_gap=interval(stops[split-1], stops[split]),
                before=interval(0, lo), transition=interval(lo, hi), after=interval(hi, len(count)))


def main(actual, program, output):
    data = {k: inspect(actual, program, k) for k in ("attention", "ffn")}
    phases = list(records(actual / "phases.csv"))
    net = sum(int(e["net"]) for e in phases)
    slots = sum(int(e["mxm_slots"]) for e in phases)
    loss = {}
    for e in phases:
        k = e["package"]
        loss[k] = int(e["net"]) * 4 - int(e["mxm_slots"])
        if k in data:
            require(loss[k] == data[k]["whole"]["lost_slots"], "timeline loss")
            require(sum(data[k]["pure_by_projection"]) == int(e["pure_wait"]), "page attribution")
    require(4 * net - slots == sum(loss.values()), "accounting")
    data.update(net=net, mxm_slots=slots, lost_slots=loss, net_budget_at_90=slots*10//36)
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("net", net, "loss", loss)
    for k in ("attention", "ffn"):
        print(k, "with heads", data[k]["heads_with_opening"], data[k]["heads_with_closing"],
              data[k]["boundary_kind"], data[k]["transition"])


if __name__ == "__main__":
    main(*(Path(p) for p in sys.argv[1:]))
