"""Check two executed H3 S320 FFN packages with one-pass NVX2 SwiGLU.

The queried cycles always come from the Session trace. The static export and
the pager log are independent checks on the executed instruction streams.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re

import numpy as np

import h3_vxm_column_evidence as ev
from h3_page_hold_evidence import check_buffer_turnaround


check = ev.check


def records(path):
    return list(ev.csv_rows(path.read_bytes()))


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        table = csv.DictWriter(out, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def read_columns(icu):
    commands = records(icu / "vxm_program.csv")
    by_pc = defaultdict(list)
    for col in records(icu / "vxm_columns.csv"):
        by_pc[int(col["pc"])].append(col)
    check(len(commands) == len(by_pc) == 73, "expected 45 gate and 28 reduction frames")
    frames = {}
    for pc, cmd in enumerate(commands):
        cols = by_pc[pc]
        n, start, mask = (int(cmd[k]) for k in ("repeat", "accept_cycle", "active_mask"))
        check(int(cmd["pc"]) == pc and cmd["isa"] == "NVX2" and cmd["interval"] == "1",
              f"invalid command {pc}")
        check([int(c["column"]) for c in cols] == [i for i in range(16) if mask & (1 << i)],
              f"incorrect column mask at {pc}")
        for c in cols:
            check(all(c[k] == cmd[k] for k in ("repeat", "accept_cycle", "interval"))
                  and int(c["result_offset"]) == int(c["issue_offset"]) + int(c["latency"]) - 1,
                  f"column timing at {pc}")
        if pc < 45:
            check(n == 320 and mask == 0x807f and all(c["first_column"] == "15" for c in cols),
                  f"incomplete gate block {pc}")
            check([int(c["op_code"]) for c in cols] == [3, 9, 1, 10, 3, 1, 3, 0]
                  and cols[1]["latency"] == cols[3]["latency"] == "8"
                  and [i for i, c in enumerate(cols) if c["output_format"] == "BF16"] == [5, 6]
                  and cols[6]["lhs_format"] == cols[6]["rhs_format"] == "BF16"
                  and cols[6]["lhs_index"] == "5"
                  and [i for i, c in enumerate(cols) if int(c["emit"])] == [6],
                  f"SwiGLU or BF16 boundary mismatch at {pc}")
        else:
            check(mask == (255 if pc < 69 else 15) and n in (80, 160)
                  and [c["operation"] for c in cols] == ["Add", "Add", "Add", "Bypass"] * (len(cols)//4)
                  and all((c["output_format"] == "BF16") == (i % 4 == 3) for i, c in enumerate(cols)),
                  f"unexpected reduction at {pc}")
        frames[pc] = dict(start=start, rows=n, interval=1,
                          result=max(int(c["result_offset"]) for c in cols),
                          issues={int(c["column"]): int(c["issue_offset"]) for c in cols
                                  if c["operation"] != "Bypass"}, mem_macros=[])
    check(sum(f["rows"] * (len(f["issues"])//3) for i, f in frames.items() if i >= 45)
          == 17*320, "W2 row coverage")
    return commands, frames


def page_owners(graph, leases, native):
    # W1 and W2 overlap. A lease names the physical binding of the weight,
    # whose source argument and actual graph consumer must agree.
    inputs = {i["binding_index"]: i for i in graph["input_sources"] if i["dtype"] == "i8"}
    owners = {}
    for placement in graph["weight_page_placements"]:
        binding = placement["binding"]
        check(binding in inputs and binding not in owners, f"weight binding {binding}")
        src = inputs[binding]
        op = {1: "W1", 2: "W2"}.get(src["logical_argument"])
        idx = placement["consumer_node"]
        node = graph["nodes"][idx]
        check(op and node["name"].startswith(f"ffn.{op.lower()}.") and node["node"] == idx
              and placement["last_consumer_node"] == idx, f"weight consumer {binding}")
        projection, = node["native_projections"]
        check(projection["weight_dtype"] == "i8" and projection["m"] == 320 and
              src["shape"] == [projection["k"], projection["n"]], f"weight shape {binding}")
        owners[binding] = (op, idx, placement["bank"], placement["rows"])
    check(len(owners) == len(leases) and set(inputs) == set(owners) ==
          {int(w["binding"]) for w in leases}, "weight binding coverage")
    # The Load belongs to the page even if Compute continues across the
    # next page boundary. Check that each Load has exactly one owner.
    times = np.array([int(r["start"]) for r in native if r["stream"] == "load"])
    claims = np.zeros(len(times), dtype=int)
    counts = Counter()
    for lease in leases:
        binding = int(lease["binding"])
        op, idx, bank, rows = owners[binding]
        check(bank == int(lease["bank"]) and rows == int(lease["rows"]), f"page layout {binding}")
        covered = (int(lease["ready"]) <= times) & (times < int(lease["release"]))
        check(covered.any(), f"unused weight binding {binding}")
        claims += covered
        counts[op] += int(covered.sum())
    check(np.all(claims == 1) and counts == {"W1": 1530, "W2": 765}, "MXM Load coverage")
    return owners


def measured_pages(raw, log, leases, owners, begin, end, ticks, matrix, vector):
    # Reconstruct the complete freeze trace without using wait durations from
    # the pipeline. Readiness is observed one edge after the release edge.
    summary = [dict((k, int(v)) for k, v in re.findall(r"(\w+)=(\d+)", line))
               for line in log.splitlines() if "executable page complete:" in line]
    check(len(summary) == len(leases), "missing page completion")
    freeze = np.zeros(end, bool)
    wait = np.zeros(end, bool)
    receivers = {"E": [], "W": []}
    for row in ev.csv_rows(raw):
        name = row["resource"]
        if name in ("ICU.PageReadyWait", "ICU.ComputeFrozen"):
            target = wait if name == "ICU.PageReadyWait" else freeze
            for a, b in ev.ranges(row):
                check(begin <= a < b <= end, "external wait outside invocation")
                target[a:b] = True
        elif name.startswith("SXM."):
            check(not list(ev.ranges(row)), "unexpected SXM activity")
        elif name in ("C2C.E.RX", "C2C.W.RX"):
            receivers[name.split(".")[1]].extend(a for a, b in ev.ranges(row) if a >= begin)
    check(np.array_equal(wait, freeze) and not np.any((matrix + vector)[wait]),
          "HOLD disagrees with pure page wait")
    origin, previous = begin, 0
    rebuilt = np.zeros_like(wait)
    for i, (page, lease) in enumerate(zip(summary, leases)):
        for actual, static in (("binding", "binding"), ("page", "page"), ("bank", "bank"),
                               ("consumer", "ready"), ("planned_start", "launch")):
            check(page[actual] == int(lease[static]), f"page {i} {actual}")
        stop = int(lease["stop"])
        arrival = origin + stop
        ready = page["transport_ready"]
        check(previous < page["actual_start"] < ready and ready + 1 == page["actual_ready"] <= end,
              f"transfers out of order at {i}")
        held = max(0, ready - arrival)
        rebuilt[arrival:arrival+held] = True
        origin += held
        check(ticks[stop] == origin+stop, f"incorrect resume at {i}")
        op, idx, _, _ = owners[page["binding"]]
        page.update(index=i, projection=op, consumer_node=idx, stop=stop,
                    physical_stop=arrival, wait=held, slack=max(0, arrival-ready),
                    duration=ready-page["actual_start"])
        for side, launches in receivers.items():
            # The first receive can issue on the edge before the page-start
            # observer updates. Use successive releases to assign its page.
            rx = [t for t in launches if previous < t < ready]
            check(len(rx) == 8 and min(rx) >= page["actual_start"]-1,
                  f"expected eight RX commands for page {i} {side}")
            page["first_rx_lag_"+side] = min(rx) - page["actual_start"]
        previous = ready
    check(all(len(v) == 8*len(leases) for v in receivers.values()), "extra RX command")
    check(np.array_equal(rebuilt, wait), "page completion times disagree with runtime wait")
    return summary


def utilization(matrix, vector, n):
    return dict(cycles=n, mxm_pct=100*int(matrix.sum())/(4*n), vxm_pct=100*int(vector.sum())/(16*n),
                logical_mac_pct=100*3*320*5376*14336/(4*320**2*n))


def audit(root, label, source, ref):
    device = root / ("device-"+label)
    evidence = json.loads((device / "evidence.json").read_bytes())
    stat = json.loads((root / (label+".static.json")).read_bytes())
    static_icu = source / "static-icu"
    icu = device / ev.ICU
    for field in ("target", "package", "image", "inputs"):
        check(evidence[field] == stat[field], "input identity: " + field)
    check(evidence["status"] == "bit_exact" and evidence["program"] == label and
          evidence["execution_returncode"] == evidence["export_returncode"] == 0, "incomplete run")
    for filename, field in (("runtime.pipeline.csv", "pipeline"), ("output0.bin", "actual"),
                            ("target_config.json", "target"), ("task0/actual.runtime.ftlpu", "linked_image")):
        check(ev.sha((device / filename).read_bytes()) == evidence[field], "digest: " + filename)
    out = np.fromfile(device / "output0.bin", dtype="<u2")
    gold = np.frombuffer(ref, dtype="<u4")
    check(ev.sha(ref) == evidence["reference"] and out.size == gold.size == 320*5376 and
          np.array_equal(out.astype("<u4") << 16, gold), "output differs from native W8 reference")
    for name in ("native_mxm_runs.csv", "vxm_program.csv", "vxm_columns.csv", "nvx2_0.imem.bin"):
        check((static_icu/name).read_bytes() == (icu/name).read_bytes(), "linked ICU differs: " + name)
    log = (device / "execution.log").read_text(errors="replace")
    completed, = [line for line in log.splitlines() if line.startswith("completed task ")]
    counts = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", completed)}
    check(counts["host_operations"] == counts["device_copies"] == 0 and
          counts["host_downloads"] == 1, "unexpected copies, downloads or host work")
    raw = (device / "runtime.pipeline.csv").read_bytes()
    (begin, end), = [edge for row in ev.csv_rows(raw) if row["resource"] == "Session.Invocation"
                     for edge in ev.ranges(row)]
    commands, frames = read_columns(icu)
    native = records(icu / "native_mxm_runs.csv")
    runs = [r for r in native if r["stream"] == "compute"]
    check(len(runs) == 2295 and all(int(r["interval"]) == 1 for r in runs), "MXM run count or II")
    hw = json.loads((device / "target_config.json").read_bytes())
    margin = check_buffer_turnaround(native, hw["mxm"]["dequant_stages"])
    ingress, diagnostic, net, matrix, vector = ev.pipeline(raw, frames, commands, runs, {}, begin, end)
    ticks = np.flatnonzero(net)
    leases = records(root / (label+".lease.csv"))
    graph = json.loads((source / "graph_plan.json").read_bytes())
    owners = page_owners(graph, leases, native)
    pages = measured_pages(raw, log, leases, owners, begin, end, ticks, matrix, vector)
    w1 = [p for p in pages if p["projection"] == "W1"]
    w2 = [p for p in pages if p["projection"] == "W2"]
    check(counts["host_uploads"] + len(pages) == len(evidence["inputs"]), "binding coverage")
    check((int(matrix.sum()), int(vector.sum())) == (734400, 117120), "unexpected work")
    from h3_ffn_return_mem import audit_mem
    mem = audit_mem(device, static_icu, ticks)
    mx, vx = matrix[net] > 0, vector[net] > 0
    last = int(np.flatnonzero(mx)[-1]+1)
    idle = ~mx & ~vx
    waves = sorted({int(r["start"]) for r in runs})
    gaps = np.diff(waves) - 320
    check(len(waves)*320 == int(mx.sum()) and min(gaps) >= 0, "invalid Compute coverage")
    boundaries = np.searchsorted(waves, [p["stop"] for p in pages[1:]]) - 1
    check(len(set(boundaries)) == len(pages)-1 and min(boundaries) >= 0 and max(boundaries) < len(gaps),
          "invalid page boundaries")
    at_page = sum(int(idle[waves[i]+320:waves[i+1]].sum()) for i in boundaries)
    region = dict(startup=int(idle[:waves[0]].sum()), between_pages=at_page,
                  internal=int(idle[waves[0]:last].sum())-at_page, tail=int(idle[last:].sum()))
    check(sum(region.values()) == int(idle.sum()), "idle decomposition")
    rows = []
    for pc, frame in frames.items():
        done = frame["start"] + frame["result"] + frame["rows"]-1
        rows.append(dict(pc=pc, kind="SwiGLU" if pc < 45 else "W2", repeat=frame["rows"],
                         interval=frame["interval"], logical_start=frame["start"], logical_done=done,
                         physical_start=frame["physical_start"], sl0_done=frame["sl0_done"],
                         holds_inside_frame=frame["sl0_done"]-frame["physical_start"]-done+frame["start"],
                         arithmetic_overlap=frame["mxm_overlap"]))
    check(sum(row["arithmetic_overlap"] for row in rows) == int((mx & vx).sum()), "overlap accounting")
    write_table(device / "pages.csv", pages)
    write_table(device / "frames.csv", rows)
    return dict(invocation=[begin, end], ingress=begin-ingress, pure_wait=end-begin-len(ticks),
                pages=len(pages), waited_pages=sum(p["wait"] > 0 for p in pages),
                w1_wait=sum(p["wait"] for p in w1), w2_wait=sum(p["wait"] for p in w2),
                diagnostic=diagnostic, input_to_ready=utilization(matrix, vector, end-ingress),
                last_w1_transport=w1[-1]["transport_ready"],
                last_w2_transport=w2[-1]["transport_ready"],
                w2_transport_sum=sum(p["duration"] for p in w2),
                net=utilization(matrix, vector, len(ticks)), minimum_shift_separation=margin,
                compute_rounds=len(waves), gaps=Counter(map(int, gaps)), mxm_slots=int(matrix.sum()),
                vxm_slots=int(vector.sum()), both=int((mx & vx).sum()), dual_idle=int(idle.sum()),
                dual_idle_parts=region, parallelism=np.bincount(matrix[net], minlength=5).tolist(),
                last_compute_exclusive=last, tail=len(ticks)-last, gates=len(rows[:45]),
                reductions_before_end=sum(r["logical_done"] < last for r in rows[45:]),
                gate_overlap=sum(r["arithmetic_overlap"] for r in rows[:45]), sxm=0,
                output=evidence["actual"], compared=out.size, mismatches=0, session=counts, mem=mem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("source", type=Path, help="working directory with both static exports")
    parser.add_argument("reference", type=Path)
    parser.add_argument("--require-net-95", action="store_true")
    args = parser.parse_args()
    ref = args.reference.read_bytes()
    reports = {}
    common = None
    for label, variant in (("before", "returned-all"), ("after", "returned-95-slots")):
        rec = json.loads((args.result/("device-"+label)/"evidence.json").read_bytes())
        key = {k: rec[k] for k in ("runner", "exporter", "target", "environment", "logical_inputs", "reference")}
        check(common is None or common == key, "comparison conditions differ")
        common = key
        reports[label] = audit(args.result, label, args.source/variant, ref)
    a, b = reports.values()
    check(a["output"] == b["output"], "different BF16 outputs")
    check(a["net"]["cycles"]-b["net"]["cycles"] + a["ingress"]-b["ingress"]
          + a["pure_wait"]-b["pure_wait"] == a["input_to_ready"]["cycles"]-b["input_to_ready"]["cycles"],
          "inconsistent cycle decomposition")
    report = dict(common=common, **reports)
    print(json.dumps(report, indent=2))
    (args.result / "runtime-comparison.json").write_text(json.dumps(report, indent=2)+"\n")
    if args.require_net_95:
        check(b["net"]["mxm_pct"] >= 95, "measured net MXM below 95%")


if __name__ == "__main__":
    main()
