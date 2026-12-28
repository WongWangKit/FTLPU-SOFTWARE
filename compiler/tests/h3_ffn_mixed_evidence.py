"""Validate the executed mixed W1/W2 H3 S320 FFN against native-order W8.

Run with --root <archive> --label <run> --ref <native_order_w8.f32>.
Read the physical graph, static ICU and linked ICU in device-<run>.
Publish the report only after checking the program, trace and all BF16 values.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np

from h3_ffn_return_evidence import (check, check_buffer_turnaround, ev, measured_pages,
                                    records, utilization, write_table)
from h3_ffn_return_mem import audit_mem


def _rectangular_reductions(commands, rows):
    """Check the row domains emitted by ColumnPageReduction and its tail pass."""
    quarter = rows // 4
    pairs = [int(c["repeat"]) for c in commands if int(c["active_mask"]) == 255]
    tail = [int(c["repeat"]) for c in commands if int(c["active_mask"]) == 15]
    check(len(pairs) + len(tail) == len(commands) and
          tail in ([rows // 2] * 2, [quarter] * 4), "W2 last word coverage")
    # The eight full pairs start with four equal quarters each. Adjacent
    # quarters can join. The tail pass may splice rows from one quarter
    # into a three-quarter run while the receiving queue turns around.
    split = [n for n in pairs if n % quarter]
    check(not split or (len(split) == 2 and split[0] < quarter and sum(split) == rows),
          "unpaired W2 row splice")
    check(sum(pairs) == 8 * rows and 8 <= len(pairs) <= 32, "W2 full pair coverage")


def read_columns(icu, rows=320):
    commands = records(icu / "vxm_program.csv")
    by_pc = defaultdict(list)
    for row in records(icu / "vxm_columns.csv"):
        by_pc[int(row["pc"])].append(row)
    check(320 <= rows <= 640 and rows % 8 == 0, "invalid physical row count")
    if rows == 320:
        check(len(commands) == len(by_pc) == 71, "expected 45 SwiGLU and 26 reduction frames")
    else:
        check(len(commands) == len(by_pc) and len(commands) > 45,
              "missing SwiGLU or reduction columns")
        _rectangular_reductions(commands[45:], rows)
    frames = {}
    widths = Counter()
    for pc, cmd in enumerate(commands):
        cols = by_pc[pc]
        n, start, mask = (int(cmd[k]) for k in ("repeat", "accept_cycle", "active_mask"))
        check(int(cmd["pc"]) == pc and cmd["isa"] == "NVX2" and cmd["interval"] == "1"
              and 0 < n <= rows, f"invalid command {pc}")
        check([int(c["column"]) for c in cols] == [i for i in range(16) if mask & (1 << i)],
              f"column mask at {pc}")
        for c in cols:
            check(all(c[k] == cmd[k] for k in ("repeat", "accept_cycle", "interval"))
                  and int(c["result_offset"]) == int(c["issue_offset"]) + int(c["latency"]) - 1,
                  f"column timing at {pc}")
        emit = [i for i, c in enumerate(cols) if int(c["emit"])]
        bf16 = [i for i, c in enumerate(cols) if c["output_format"] == "BF16"]
        if pc < 45:
            check(n == rows and mask == 0x807f and all(c["first_column"] == "15" for c in cols)
                  and [int(c["op_code"]) for c in cols] == [3, 9, 1, 10, 3, 1, 3, 0]
                  and cols[1]["latency"] == cols[3]["latency"] == "8"
                  and bf16 == [5, 6] and emit == [6]
                  and cols[6]["lhs_format"] == cols[6]["rhs_format"] == "BF16"
                  and cols[6]["lhs_index"] == "5", f"SwiGLU or BF16 boundary at {pc}")
        else:
            # Each group of four columns reduces four FP32 partials and
            # produces one BF16 word. The compiler may split the row
            # domain at a page boundary, so account for actual repeats.
            width = len(cols) // 4
            check(mask in (255, 15) and (width == 2 or 2*n == rows or
                                        (rows > 320 and 4*n == rows))
                  and [c["operation"] for c in cols] == ["Add", "Add", "Add", "Bypass"] * width
                  and bf16 == emit == list(range(3, len(cols), 4)), f"W2 reduction at {pc}")
            for i, c in enumerate(cols):
                check(c["lhs_format"] == "FP32"
                      and (c["output_format"] == ("BF16" if i % 4 == 3 else "FP32"))
                      and (i % 4 == 3 or (c["rhs_source"] == "Stream" and c["rhs_format"] == "FP32"))
                      and (c["lhs_source"] == "Stream" if i % 4 == 0 else
                           c["lhs_source"] == "Column" and int(c["lhs_index"]) == i - 1),
                      f"W2 FP32 dependency at {pc} column {i}")
            widths[width] += n
        frames[pc] = dict(start=start, rows=n, interval=1, outputs=len(emit),
                          result=max(int(c["result_offset"]) for c in cols),
                          issues={int(c["column"]): int(c["issue_offset"]) for c in cols
                                  if c["operation"] != "Bypass"}, mem_macros=[])
    check(widths == {2: 8*rows, 1: rows}, "W2 row coverage")
    return commands, frames


def weight_panels(graph):
    """Decode physical page order, keeping the pre-interleave K extents."""
    sources = {x["binding_index"]: x for x in graph["input_sources"] if x["dtype"] == "i8"}
    homes, logical, expected = {}, {}, set()
    for home in graph["weight_page_placements"]:
        b, idx = home["binding"], home["consumer_node"]
        check(b in sources and b not in homes, f"weight binding {b}")
        node = graph["nodes"][idx]
        proj, = node["native_projections"]
        arg = sources[b]["logical_argument"]
        check(arg in (1, 2) and node["name"].startswith(f"ffn.w{arg}.") and node["node"] == idx
              and home["last_consumer_node"] == idx and proj["weight_dtype"] == "i8"
              and proj["m"] == 320 and proj["k"] % 320 == 0 and proj["n"] in (640, 1280),
              f"logical projection at binding {b}")
        physical_k, width = sources[b]["shape"]
        check(width == proj["n"] and physical_k*width == 2*8*320*home["rows"] and physical_k % 320 == 0
              and home["slices"] == list(range(20, 28)), f"physical page at binding {b}")
        chain, suffix = node["name"].rsplit(".kpage", 1)
        offset = int(suffix.split(".")[0])
        logical[b] = (arg, chain, offset)
        homes[b] = home
        expected.update((b, k, s) for k in range(0, proj["k"], 320)
                        for s in range(width // 640))
    check(len(homes) == len(sources) == 105, "physical W8 input coverage")
    owners, panels = {}, {}
    for b, src in sources.items():
        k, width = src["shape"]
        parts = src.get("panel_sources")
        if parts is None:
            parts = [dict(source_binding=b, source_k=i, sibling=s,
                          logical_argument=src["logical_argument"])
                     for i in range(0, k, 320) for s in range(width // 640)]
        else:
            check(width == 640 and not src["source_contiguous"], f"repacked binding {b}")
        check(len(parts) == k*width // (320*640), f"panel byte coverage at {b}")
        args = {part["logical_argument"] for part in parts}
        mixed = len(args) == 2
        siblings = 2 if mixed or width == 1280 else 1
        check(len(parts) % siblings == 0, f"incomplete sibling pair at {b}")
        sequence = []
        for i, part in enumerate(parts):
            owner, row, unit = (part[key] for key in ("source_binding", "source_k", "sibling"))
            key = (owner, row, 0 if mixed else unit)
            check(key in expected and unit == i % siblings and
                  logical[owner][0] == part["logical_argument"], f"panel provenance {b}/{i}")
            expected.remove(key)
            arg, chain, offset = logical[owner]
            sequence.append((arg, chain, offset+row))
        home = homes[b]
        owners[b] = ("mixed" if mixed else f"W{sequence[0][0]}",
                     home["consumer_node"], home["bank"], home["rows"])
        panels[b] = (home, siblings, sequence)
    check(not expected and Counter(v[0] for v in owners.values())["mixed"] == 5,
          "unclaimed or missing mixed W8 panels")
    return owners, panels


def verify_loads(icu, native, leases, owners, panels):
    """Join each real Load to its physical lease and original logical K block."""
    check(len(leases) == len(owners) and {int(r["binding"]) for r in leases} == owners.keys(),
          "weight leases")
    per_unit = defaultdict(list)
    for r in native:
        per_unit[int(r["unit"])].append(r)
    by_load = {}
    for unit, rows in per_unit.items():
        check(0 <= unit < 4 and len(rows) % 5 == 0, f"native unit {unit}")
        for pos in range(0, len(rows), 5):
            bundle = rows[pos:pos+5]
            check([x["stream"] for x in bundle] == ["parameter", "load", "dequant", "compute", "backend"]
                  and [int(x["count"]) for x in bundle] == [1, 1, 320, 320, 320]
                  and all(int(x["interval"]) == 1 for x in bundle), f"native bundle {unit}/{pos}")
            param, load, dequant, compute, backend = bundle
            t = int(load["start"])
            check(t == int(param["start"])+1 == int(dequant["start"])
                  and int(backend["start"]) == int(compute["start"])+87
                  and int(load["weight_q_stream"]) == 24+2*(unit % 2)
                  and load["effective_weight_buffer"] == compute["effective_weight_buffer"]
                  and int(compute["result_stream"]) == 44-4*(unit % 2)
                  and (t, unit) not in by_load, f"native routing {unit}/{pos}")
            by_load[t, unit] = (compute, backend)
    check(len(by_load) == 2295, "MXM Load count")

    # A physical page may hold separate panels for each MXM on the same
    # side. Join by (side, sibling) and by panel address within the lease.
    # Computations can legitimately end after their weight lease expired.
    loads = sorted(by_load)
    claimed = set()
    totals, trains = Counter(), Counter()
    per_binding = {}
    mapped = {}
    for lease in leases:
        b = int(lease["binding"])
        kind, _, bank, rows = owners[b]
        home, siblings, seq = panels[b]
        check(bank == int(lease["bank"]) and rows == int(lease["rows"]), f"page layout {b}")
        start, end = int(lease["ready"]), int(lease["release"])
        members = [(t, u) for t, u in loads if start <= t < end]
        check(members and claimed.isdisjoint(members), f"unused or overlapping lease {b}")
        claimed.update(members)
        local = Counter()
        seen = Counter()
        for t, u in members:
            side, sibling = divmod(u, 2)
            h = seen[u]
            seen[u] += 1
            check(sibling < siblings and h*siblings+sibling < len(seq), f"panel slot {b}/{u}/{h}")
            arg, chain, k = seq[h*siblings+sibling]
            compute, backend = by_load[t, u]
            check(int(compute["activation_stream"]) ==
                  (22 if kind == "mixed" and sibling else 30), f"activation route at {b}/{u}")
            mapped[t, u] = (arg, chain, k)
            local[arg] += 1
            stripes = 8 // siblings
            for lane in range(stripes):
                sl = home["slices"][sibling*stripes+lane]
                first = t + stripes-1-lane - (12-sl//4)
                address = home["base_row"] + h*(320//stripes)
                trains[side, sl, bank, first, address, 24+2*sibling, stripes, 320//stripes] += 1
        totals.update(local)
        per_binding[b] = dict(w1_loads=local[1], w2_loads=local[2])
    check(len(claimed) == len(loads) and totals == {1: 1530, 2: 765}, "MXM ownership coverage")

    # Check even the short west chain and the chain suspended across
    # unrelated projections. A context must preserve its own exact K order.
    pending, lengths = {}, Counter()
    for t, u in loads:
        arg, chain, k = mapped[t, u]
        _, back = by_load[t, u]
        slot = u, int(back["acc_base_row"])
        op = back["backend_op"]
        if op == "Store":
            check(slot not in pending and k == 0, f"ACC overwrite {slot} at {t}")
        else:
            check(op in ("AccStore", "AccOut") and pending.get(slot) == (arg, chain, k),
                  f"broken ACC chain {slot} at {t}")
        if op == "AccOut":
            del pending[slot]
            lengths[arg, k//320+1] += 1
        else:
            pending[slot] = arg, chain, k+320
    check(not pending and lengths == {(1, 17): 90, (2, 12): 51, (2, 9): 17},
          "logical FP32 accumulation coverage")

    observed = Counter()
    for side, prefix in enumerate("EW"):
        for sl in range(20, 28):
            for bank in range(2):
                path = icu / f"mem_{prefix}_slice{sl:02d}_bank{bank}.icu.csv"
                for row in records(path):
                    if row["phase"] != "execution" or row["opcode"] != "MEM_READ_MACRO":
                        continue
                    fields = ev.detail(row["details"])
                    if fields["stream"] not in ("E24", "E26"):
                        continue
                    check(fields["induction_stride0"] == "1", f"weight stride at {path}")
                    observed[side, sl, bank, int(row["start_cycle"]), int(fields["address_base"]),
                             int(fields["stream"][1:]), int(row["cycle_stride0"]),
                             int(row["expanded_fu_issues"])] += 1
    check(trains == observed, "weight MEM read train differs from native Load route")
    return per_binding


def idle_parts(runs, pages, net_mxm, net_vxm):
    waves = sorted({int(r["start"]) for r in runs})
    gaps = np.diff(waves) - 320
    last = int(np.flatnonzero(net_mxm)[-1]+1)
    check(len(waves)*320 == int(net_mxm.sum()) and min(gaps) >= 0, "Compute coverage")
    edges = np.searchsorted(waves, [p["stop"] for p in pages[1:]]) - 1
    check(len(set(edges)) == len(pages)-1 and min(edges) >= 0 and max(edges) < len(gaps),
          "invalid page boundaries")
    idle = ~net_mxm & ~net_vxm
    at_page = sum(int(idle[waves[i]+320:waves[i+1]].sum()) for i in edges)
    parts = dict(startup=int(idle[:waves[0]].sum()), between_pages=at_page,
                 internal=int(idle[waves[0]:last].sum())-at_page, tail=int(idle[last:].sum()))
    check(sum(parts.values()) == int(idle.sum()), "idle decomposition")
    return dict(compute_rounds=len(waves), gaps=Counter(map(int, gaps)),
                dual_idle=int(idle.sum()), dual_idle_parts=parts, last_compute_exclusive=last,
                tail=len(net_mxm)-last)


def audit(root, label, ref):
    device = root / ("device-"+label)
    evidence = json.loads((device / "evidence.json").read_bytes())
    stat = json.loads((root / (label+".static.json")).read_bytes())
    check(evidence["status"] == "bit_exact" and evidence["program"] == label and
          evidence["execution_returncode"] == evidence["export_returncode"] == 0, "incomplete run")
    check(stat["status"] == "verified_static_only", "missing static verification")
    for field in ("target", "package", "image", "inputs"):
        check(evidence[field] == stat[field], "input identity: " + field)
    check(len(evidence["inputs"]) == 215 and len(evidence["logical_inputs"]) == 3,
          "physical or logical input count")
    for filename, field in (("runtime.pipeline.csv", "pipeline"), ("output0.bin", "actual"),
                            ("target_config.json", "target"), ("task0.ftlpu", "image"),
                            ("task0/actual.runtime.ftlpu", "linked_image")):
        check(ev.sha((device / filename).read_bytes()) == evidence[field], "digest: " + filename)
    out = np.fromfile(device / "output0.bin", dtype="<u2")
    gold = np.frombuffer(ref, dtype="<u4")
    check(ev.sha(ref) == evidence["reference"] and out.size == gold.size == 320*5376
          and np.array_equal(out.astype("<u4") << 16, gold), "output differs from native W8 reference")
    static_icu = device / "static-icu"
    icu = device / ev.ICU
    for name in ("native_mxm_runs.csv", "vxm_program.csv", "vxm_columns.csv", "nvx2_0.imem.bin"):
        check((static_icu/name).read_bytes() == (icu/name).read_bytes(), "linked ICU differs: " + name)
    log = (device / "execution.log").read_text(errors="replace")
    completed, = [line for line in log.splitlines() if line.startswith("completed task ")]
    counts = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", completed)}
    check(counts["host_operations"] == counts["device_copies"] == 0
          and counts["host_downloads"] == 1, "unexpected host activity")
    raw = (device / "runtime.pipeline.csv").read_bytes()
    (begin, end), = [edge for row in ev.csv_rows(raw) if row["resource"] == "Session.Invocation"
                     for edge in ev.ranges(row)]
    commands, frames = read_columns(icu)
    native = records(icu / "native_mxm_runs.csv")
    hw = json.loads((device / "target_config.json").read_bytes())
    check(hw["target"]["name"] == "ftlpu-max" and hw["topology"]["tiles_per_slice"] == 20
          and hw["topology"]["lanes_per_tile"] == 16, "expected MAX target")
    margin = check_buffer_turnaround(native, hw["mxm"]["dequant_stages"])
    runs = [r for r in native if r["stream"] == "compute"]
    ingress, diagnostic, net, matrix, vector = ev.pipeline(raw, frames, commands, runs, {}, begin, end)
    ticks = np.flatnonzero(net)
    check(ingress < begin and diagnostic > 0, "incomplete input or output timing")
    leases = records(root / (label+".lease.csv"))
    graph = json.loads((device / "graph_plan.json").read_bytes())
    owners, panels = weight_panels(graph)
    loads = verify_loads(icu, native, leases, owners, panels)
    pages = measured_pages(raw, log, leases, owners, begin, end, ticks, matrix, vector)
    for page in pages:
        page.update(loads[page["binding"]])
    groups = {}
    for op in ("W1", "W2", "mixed"):
        group = [p for p in pages if p["projection"] == op]
        groups[op] = dict(pages=len(group), waited=sum(p["wait"] > 0 for p in group),
                          wait=sum(p["wait"] for p in group), duration=sum(p["duration"] for p in group),
                          last_transport=group[-1]["transport_ready"],
                          w1_loads=sum(p["w1_loads"] for p in group),
                          w2_loads=sum(p["w2_loads"] for p in group))
    pure_wait = end-begin-len(ticks)
    check(sum(g["wait"] for g in groups.values()) == pure_wait, "page wait accounting")
    check(counts["host_uploads"] + len(pages) == len(evidence["inputs"]), "binding coverage")
    check((int(matrix.sum()), int(vector.sum())) == (734400, 117120), "unexpected work")
    mem = audit_mem(device, static_icu, ticks)
    mx, vx = matrix[net] > 0, vector[net] > 0
    idle = idle_parts(runs, pages, mx, vx)
    rows = []
    for pc, frame in frames.items():
        done = frame["start"] + frame["result"] + frame["rows"]-1
        rows.append(dict(pc=pc, kind="SwiGLU" if pc < 45 else "W2", repeat=frame["rows"],
                         interval=frame["interval"], words=frame["outputs"]*frame["rows"],
                         logical_start=frame["start"], logical_done=done,
                         physical_start=frame["physical_start"], sl0_done=frame["sl0_done"],
                         holds_inside_frame=frame["sl0_done"]-frame["physical_start"]-done+frame["start"],
                         arithmetic_overlap=frame["mxm_overlap"]))
    check(sum(r["arithmetic_overlap"] for r in rows) == int((mx & vx).sum()), "overlap accounting")
    write_table(device / "pages.csv", pages)
    write_table(device / "frames.csv", rows)
    common = {k: evidence[k] for k in ("runner", "exporter", "target", "environment",
                                       "logical_inputs", "reference", "image", "package")}
    return dict(label=label, identity=common, invocation=[begin, end], ingress=begin-ingress,
                pure_wait=pure_wait, diagnostic=diagnostic, input_start=ingress, pages=len(pages),
                waited_pages=sum(p["wait"] > 0 for p in pages), page_groups=groups,
                w1_wait=groups["W1"]["wait"], w2_wait=groups["W2"]["wait"],
                mixed_wait=groups["mixed"]["wait"], mixed_pages=groups["mixed"]["pages"],
                input_to_ready=utilization(matrix, vector, end-ingress),
                net=utilization(matrix, vector, len(ticks)), minimum_shift_separation=margin,
                units=dict(mxm=4, vxm=16), mxm_slots=int(matrix.sum()), vxm_slots=int(vector.sum()),
                both=int((mx & vx).sum()), parallelism=np.bincount(matrix[net], minlength=5).tolist(),
                frames=len(rows), gates=45, w2_frames=len(rows)-45,
                w2_output_words=sum(r["words"] for r in rows[45:]),
                w2_repeats=Counter(r["repeat"] for r in rows[45:]),
                reductions_before_end=sum(r["logical_done"] < idle["last_compute_exclusive"]
                                          for r in rows[45:]),
                gate_overlap=sum(r["arithmetic_overlap"] for r in rows[:45]), sxm=0,
                output=evidence["actual"], compared=out.size, mismatches=0, session=counts,
                mem=mem, **idle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--ref", required=True, type=Path)
    parser.add_argument("--require-net-98", action="store_true")
    args = parser.parse_args()
    report = audit(args.root, args.label, args.ref.read_bytes())
    text = json.dumps(report, indent=2)
    (args.root / (args.label+".runtime.json")).write_text(text+"\n", encoding="utf-8")
    print(text)
    if args.require_net_98:
        check(report["net"]["mxm_pct"] >= 98, "measured net MXM below 98%")


if __name__ == "__main__":
    main()
