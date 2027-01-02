"""Match delayed WS reads to linked ICU commands and the observed HOLD timeline."""

from bisect import bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "compiler/tests"))
from h3_block_evidence import command_rows, emit_intervals, fields, records
from h3_block_link import require, sha


def clock_and_reads(folder):
    """Map a logical compute tick to its one active tick in the invocation."""
    trace = folder / "runtime.pipeline.csv"
    invocation = []
    holds = []
    reads = defaultdict(list)
    for rec in records(trace):
        kind = rec["resource"]
        if kind == "Session.Invocation":
            invocation.extend(emit_intervals(rec))
        elif kind == "ICU.ComputeHold":
            holds.extend(emit_intervals(rec))
        elif kind in ("MEM.E.Read", "MEM.W.Read"):
            f = fields(rec["detail"])
            key = kind[4], int(f["slice"]), int(f["bank"]), int(f["pc"]), f["stream"]
            reads[key].extend(emit_intervals(rec))
    [(lo, hi)] = invocation
    mask = np.zeros(hi, dtype=bool)
    mask[lo:hi] = True
    for a, b in holds:
        require(lo <= a < b <= hi and mask[a:b].all(), "invalid HOLD")
        mask[a:b] = False
    return np.flatnonzero(mask), reads


def index_reads(icu):
    commands = {}
    for file in icu.glob("mem_?_slice*_bank*.icu.csv"):
        stem = file.name.split(".")[0]
        h, s, b = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)", stem).groups()
        for inst in command_rows(icu, stem, "execution"):
            if inst["opcode"] != "MEM_READ_MACRO":
                continue
            args = fields(inst["details"])
            key = h, int(s), int(b), int(inst["start_cycle"])
            require(key not in commands, "interleaved MEM macro")
            commands[key] = inst, args
    return commands


# MAX FIFO32. Delay-3 and ordinary MEM advance by three and one clocks
# per superlane. Compare in active ticks. Frozen wall ticks carry no gap.
REFILL, SKEW_DIFFERENCE, FLIGHT, REVERSE = 12, 2 * (20 - 1), 40, 32


def verify_reuse(entry, following, minima):
    """Every later macro is at least as late as its first issue."""
    h, s, b, left, _, sr = entry
    count = 0

    def check(label, gap, floor):
        require(gap >= floor, f"{label} gap {gap} < {floor}, after {entry}")
        minima[label] = min(gap, minima.get(label, gap))

    for side, sl, bank, offset, stream, skewed, read in following:
        same = side == h
        delay = left + offset
        if same and (sl, bank) == (s, b):
            check("queue_equal_skew" if skewed else "queue_change_skew",
                  delay, REFILL + (0 if skewed else SKEW_DIFFERENCE))
            count += 1
        if stream != sr + (0 if same else REVERSE):
            continue
        if same and skewed and read:
            # The common fabric distance cancels. A larger slice
            # group number brings the following word to the port earlier.
            check("mxm_arrival", delay + s // 4 - sl // 4, REFILL)
        else:
            check("return_or_change_skew", delay, FLIGHT + SKEW_DIFFERENCE)
        count += 1
    return count


def audit(directory, compiled):
    folder = directory / "run1/attention"
    schedule = compiled / "attention/device/decoder_layer.schedule.mlir"
    require(sha(compiled / "launch.json") == sha(directory / "launch.json"), "wrong compiled program")
    hardware = folder / "task0/icu"
    uses = [r for r in records(directory / "pages.csv") if r["package"] == "attention"]
    arrival = list(records(directory / "attention-nvx2.csv"))
    stops = [int(r["logical_stop"]) for r in uses]
    require(len(stops) == len(arrival) == 64 and stops == sorted(set(stops)), "wrong stop order")
    for d, r in zip(uses, arrival):
        require(all(d[k] == r[k] for k in ("binding", "bank")) and d["logical_stop"] == r["stop"],
                "wrong linked receiver")
    clock, events = clock_and_reads(folder)
    commands = index_reads(hardware)
    counters = Counter()
    tail = defaultdict(list)
    active = defaultdict(set)
    following = defaultdict(list)
    minima = {}
    # Rows with no math still receive padding. Check both complete RX
    # images rather than extrapolating from the subset read by the MXMs.
    receivers = defaultdict(set)
    graph = json.loads((compiled / "attention/device/graph_plan.json").read_bytes())
    homes = {p["binding"]: p for p in graph["weight_page_placements"]}
    require(len(homes) == len(uses), "unexpected page reuse")
    for h in "EW":
        received = [int(r["raw_words"], 16) for r in command_rows(hardware, "c2c_rx_" + h, "execution")
                    if r["opcode"] == "RECEIVE"]
        require(len(received) == len(stops) * 8, "incomplete receiver")
        for i, page in enumerate(uses):
            p = homes[int(page["binding"])]
            target = {(h, s, p["bank"]) for s in p["slices"]}
            actual = {(h, (v >> 46) & 63, v >> 52) for v in received[8*i:8*i+8]}
            require(target == actual and len(actual) == 8, "wrong RX queues")
            receivers[i].update(actual)
    for line in schedule.open(encoding="utf-8"):
        if "ftlpu.schedule.mem_transfer" not in line:
            continue
        v = {k: int(n) for k, n in re.findall(r"(\w+) = (-?\d+) : i\d+", line)}
        sr = v["packed_stream"]
        delayed = "delay3 = true" in line
        t = v["cycle"]
        i = bisect_right(stops, t)
        if i:
            following[i - 1].append(("EW"[v["hemisphere"]], v["slice"], v["bank"],
                                     t - stops[i - 1], sr, delayed, '"read"' in line))
        if not delayed:
            continue
        if sr not in (30, 31) and not ("weight_page" in v and sr in (24, 26)):
            continue
        if '"read"' not in line or v["wave_count"] != 1 or v["group_count"] != 1:
            continue
        h, s, b = "EW"[v["hemisphere"]], v["slice"], v["bank"]
        count, ii = v["repeat_count"], v["repeat_interval"]
        weight = "weight_page" in v
        if weight:
            require(i > 0 and int(uses[i - 1]["binding"]) == v["address_binding"] and
                    int(uses[i - 1]["bank"]) == b, "unbound weight read")
            require((h, s, b) in receivers[i - 1], "weight read outside RX queues")
            active[i - 1].add((h, s, b))
        inst, args = commands[h, s, b, t]
        require((int(inst["count0"]), int(inst["cycle_stride0"]), int(inst["count1"]),
                 int(inst["count2"])) == (count, ii, 1, 1), "different macro")
        require((int(args["address_base"]), args["stream"]) == (v["address"], f"E{sr}"),
                "different source word or register")
        pc = int(args["command_ordinal"])
        ticks = events.pop((h, s, b, pc, args["stream"]), [])
        observed = [x for a, z in ticks for x in range(a, z)]
        logical = t + np.arange(count) * ii
        require(np.array_equal(clock[logical], observed), f"wrong read timing {h} {s} {b} {t} pc={pc}")
        kind = "weights" if weight else "activation"
        counters[kind + "_commands"] += 1
        counters[kind + "_issues"] += count
        if i == len(stops):
            continue
        remaining = stops[i] - (t + (count - 1) * ii + 1)
        if remaining < 3 * (20 - 1) + 1:
            tail[i].append((h, s, b, remaining, kind, sr))
    require(len(receivers) == len(stops) and all(len(r) == 16 for r in receivers.values()),
            "expected two sides of eight receiver queues per lease")
    details = []
    for i, recs in sorted(tail.items()):
        require(all((h, s, b) not in receivers[i] for h, s, b, _, _, _ in recs), "receiver collides with tail")
        require(following[i], "empty epoch")
        comparisons = sum(verify_reuse(r, following[i], minima) for r in recs)
        counters["reuse_comparisons"] += comparisons
        least = min(r[3] for r in recs)
        require(least >= 0, "macro straddles cut")
        details.append(dict(binding=int(uses[i]["binding"]), stop=stops[i],
                            read_tail_commands=len(recs), min_after_last_issue=least, comparisons=comparisons,
                            waited=int(uses[i]["additional_wait"])))
    return dict(program=sha(compiled / "attention/device/task0.ftlpu"),
                source=sha(schedule), actual=sha(folder / "runtime.pipeline.csv"),
                pages=len(stops), net_ticks=len(clock), math_queues=dict(Counter(len(x) for x in active.values())),
                **counters, minimum_separations=minima, tails=details)


if __name__ == "__main__":
    a, b, out = map(Path, sys.argv[1:])
    record = audit(a, b)
    print({k: v for k, v in record.items() if k not in ("tails", "source", "actual")}, len(record["tails"]))
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
