"""Audit one H3 S320 raw-macro invocation, including actual NVX2 row issue.

Arguments are baseline and candidate folders containing audit.json, graph_plan.json,
and actual/{output*.bin,runtime.pipeline.csv,task0/runtime_icu_programs/}.
"""
import csv
import re
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit_qk_columns(frames, columns, commands, events, net, vx, m, heads):
    # Count only physical ALU issues. A frame's setup and final skew
    # are excluded, including when those overlap an MXM command.
    active = np.array([events[k][net] for k in vx])
    mx = m[net] > 0
    seen = np.zeros_like(active)
    counts, overlap = {}, {}
    for pc in frames:
        ops = columns[pc]
        n = int(ops[0]["repeat"])
        topology = tuple(int(x["op_code"]) for x in ops)
        if n == 1:
            kind = "factor"
            check(topology == (3, 1, 7, 3, 3, 3, 1, 3, 0), "Newton chain")
        elif n == 128:
            if topology == (3, 3, 1, 1):
                kind = "square_sum"
                for c in ops[-2:]:
                    check(c["rhs_source"] == "Column" and c["rhs_index"] == c["column"], "feedback")
            else:
                check(topology == (3, 0), "RMS product")
                kind = "weighted" if ops[0]["lhs_format"] == "BF16" else "scaled"
        else:
            check(n == 96 and topology in ((3, 0), (1, 0)), "rotary geometry")
            kind = "rotate" if topology[0] == 1 else "trig_product"
        counts[kind] = counts.get(kind, 0) + 1
        useful = np.zeros(n + 1024, dtype=bool)
        for c in ops:
            check(int(c["repeat"]) == n and int(c["interval"]) == 1, "Q/K II")
            fmt = "BF16" if kind in ("rotate", "trig_product", "scaled") else "FP32"
            check(c["output_format"] == fmt, "Q/K precision")
            if c["operation"] == "Bypass":
                continue
            j, offset = int(c["column"]), int(c["issue_offset"])
            t = commands[pc] + offset
            check(t+n <= active.shape[1] and active[j,t:t+n].all() and not seen[j,t:t+n].any(),
                  "Q/K column timing")
            seen[j,t:t+n] = True
            useful[offset:offset+n] |= mx[t:t+n]
        overlap[kind] = overlap.get(kind, 0) + int(useful.sum())
    check(counts == {k: 2 * heads * (2 if k == "trig_product" else 1)
                     for k in ("factor", "square_sum", "weighted", "scaled", "rotate", "trig_product")},
          "incomplete Q/K program")
    check(np.array_equal(active, seen), "unaccounted VXM activity")
    check(sum(overlap.values()) == int((active.any(axis=0) & mx).sum()), "overlap reconciliation")
    return int(seen.sum()), overlap


def qk_head_timeline(graph, heads, commands, columns, m, v, net):
    """Bind each PC to the head SSA, then intersect execution with the later MXM page."""
    clock = np.flatnonzero(net)
    simultaneous = (m[net] > 0) & (v[net] > 0)
    stages = {"weighted", "partial", "factor", "scaled", "cos_product", "sin_product", "rotate"}
    nodes = [n for n in graph["nodes"] if n["name"].split(".")[-1] in stages]
    check([n["nominal_start"] for n in nodes] == commands, "Q/K PC to graph mapping")
    pages = [n for n in graph["nodes"] if re.match(r"to_[qk]\.columns\d+\.kpage\d+\.", n["name"])]
    page_overlap = {}
    for page in pages:
        count = int(simultaneous[page["nominal_start"]:page["nominal_end"]].sum())
        if count:
            page_overlap[page["name"]] = count
    check(sum(page_overlap.values()) == int(simultaneous.sum()), "overlap outside projection")
    data = {}
    for pc, n in enumerate(nodes):
        name = n["name"]
        stage = name.split(".")[-1]
        norm = re.match(r"([qk])_norm\.token(\d+)\.", name)
        rope = re.match(r"([qk])_mm_rope\.t0\.h(\d+)\.", name)
        check(norm or rope, "unrecognized Q/K stage")
        tag, pos = (norm or rope).groups()
        head, rem = divmod(int(pos), 320 if norm else 1)
        check(not rem and head < heads, "head outside complete token tile")
        record = data.setdefault(f"{tag}{head}", {})
        check(stage not in record, "repeated head stage")
        issue = commands[pc]
        # The two reductions are mirrored. Count an overlapping tick only once.
        cols = [op for op in columns[pc] if op["operation"] != "Bypass"]
        end = issue + max(int(op["issue_offset"])+int(op["repeat"]) for op in cols)
        check(pc+1 == len(commands) or end <= commands[pc+1], "interleaved column programs")
        coincident = np.flatnonzero(simultaneous[issue:end]) + issue
        for page in pages:
            lo, hi = page["nominal_start"], page["nominal_end"]
            if len(coincident) and np.any((lo <= coincident) & (coincident < hi)):
                # The concurrent projection must be a later output block.
                owner, col = re.match(r"to_([qk])\.columns(\d+)", page["name"]).groups()
                check((owner == tag and int(col) >= (head+1)*128) or (owner == "k" and tag == "q"),
                      "overlap with a dependent projection")
        record[stage] = dict(pc=pc, accept=int(clock[issue]), overlap=len(coincident))
    check(len(data) == 2*heads and all(set(record) == stages for record in data.values()),
          "incomplete head coverage")
    per_tensor = {tag: sum(x["overlap"] for name, record in data.items() if name.startswith(tag)
                           for x in record.values()) for tag in "qk"}
    check(sum(per_tensor.values()) == int(simultaneous.sum()) and min(per_tensor.values()) > 0,
          "expected simultaneous arithmetic for Q and K")
    return dict(overlap_by_projection=page_overlap, overlap_by_tensor=per_tensor, heads_by_stage=data)


def audit(folder, candidate):
    actual = folder / "actual"
    icu = actual / "task0/runtime_icu_programs"
    report = read(folder / "audit.json")
    (lo, end), = report["timing"]["invocations"]
    check(report["runtime"]["host_operations"] == "0", "unexpected host operation")
    check(report["image"] == digest(folder / "task0.ftlpu"), "task substitution")
    check(report["model"] == digest(folder / "model.ftlpum"), "package substitution")
    def physical_input(value):
        local = folder / Path(value.replace("\\", "/")).name
        return local if local.is_file() else Path(value)

    check(report["inputs"] == [digest(physical_input(x)) for x in (folder / "inputs.txt").read_text().splitlines()],
          "physical inputs changed")
    outputs = {p.name: digest(p) for p in actual.glob("output*.bin")}
    check(outputs == report["outputs"] and len(outputs) in (1, 2, 3), "output mismatch")
    heads = 56 if len(outputs) == 1 else 1
    qk = len(outputs) == 2
    if qk:
        heads = (actual / "output0.bin").stat().st_size // (320 * 128 * 2)
        check(heads > 1 and all((actual / p).stat().st_size == 320*heads*128*2 for p in outputs),
              "Q/K output shape")
        check(outputs == report["reference"], "native Q/K reference")
    elif heads == 56:
        check((actual / "output0.bin").stat().st_size == 320 * 5376 * 4, "joint output shape")
    else:
        check(all((actual / p).stat().st_size == 320 * 128 * 2 for p in outputs), "head shape")

    mx = ["MXM." + u + ".Compute" for u in ("E0", "E1", "W0", "W1")]
    vx = ["VXM.C" + str(i) for i in range(16)]
    events = {k: np.zeros(end, dtype=bool) for k in mx + vx + ["ICU.PageReadyWait", "VXM.Command",
                                                                  "VXM.CommandBusy", "SXM.E.Transpose",
                                                                  "SXM.W.Transpose"]}
    for item in rows(actual / "runtime.pipeline.csv"):
        k = item["resource"]
        if k not in events:
            continue
        a, b, n, step, count, period, skip = (int(item[x]) for x in
            "start end inner_count inner_interval outer_count outer_interval skip_first".split())
        for i in range(count):
            for j in range(skip if not i else 0, n):
                t = i * period + j * step
                events[k][a+t:b+t] = True
    m = sum(events[k].astype("i2") for k in mx)
    v = sum(events[k].astype("i2") for k in vx)
    wait = events["ICU.PageReadyWait"] & (m == 0) & (v == 0)
    net = (np.arange(end) >= lo) & ~wait
    pred = np.zeros((4, net.sum()), dtype="i2")
    for row in rows(icu / "native_mxm_runs.csv"):
        if row["stream"] == "compute":
            u, t, n, step = (int(row[x]) for x in ("unit", "start", "count", "interval"))
            check(step >= 1 and t + (n-1)*step < pred.shape[1], "MXM issue bounds")
            pred[u, t:t+n*step:step] += 1
    for u, k in enumerate(mx):
        check(np.array_equal(pred[u], events[k][net]), k)
    programs = list(rows(icu / "vxm_program.csv"))
    commands = [int(x["accept_cycle"]) for x in programs]
    check(np.array_equal(commands, np.flatnonzero(events["VXM.Command"][net])), "command issue")
    frames = [i for i, x in enumerate(programs) if x.get("isa") == "NVX2"]
    check(len(frames) == (7 * heads * (2 if qk else 1) if candidate else 0), "NVX2 frame count")
    qk_overlap = {}
    slots = 0
    if frames:
        columns = {pc: [] for pc in frames}
        for col in rows(icu / "vxm_columns.csv"):
            columns[int(col["pc"])].append(col)
        if qk:
            check(len(frames) == len(commands), "unfused Q/K commands")
            slots, qk_overlap = audit_qk_columns(frames, columns, commands, events, net, vx, m, heads)
        else:
            arithmetic = np.array([events[k][net] for k in vx])
            expected = ["Multiply Bypass", "Multiply Max Max", "Subtract Multiply Exp Multiply Bypass",
                        "Multiply Add Add", "Reciprocal Bypass", "Multiply Multiply Add Multiply Bypass",
                        "Multiply Bypass"]
            for num, pc in enumerate(frames):
                group = num % 7
                check(pc == frames[num-group] + group, "nonconsecutive row passes")
                n = 1 if group in (4, 5) else 320
                check(" ".join(x["operation"] for x in columns[pc]) == expected[group], "column topology")
                for x in columns[pc]:
                    check(int(x["interval"]) == 1 and int(x["repeat"]) == n, "wrong II or row count")
                    if x["operation"] == "Bypass":
                        continue
                    j = int(x["column"])
                    if group in (1, 3) and j:
                        check(x["rhs_source"] == "Column" and int(x["rhs_index"]) == j, "feedback")
                    check(x["output_format"] == ("BF16" if group == 6 else "FP32"), "rounding")
                    t = commands[pc] + int(x["issue_offset"])
                    check(t+n <= arithmetic.shape[1] and arithmetic[j, t:t+n].all(), "missing arithmetic issue")
                    slots += n

    graph = read(folder / "graph_plan.json")
    transfers = graph["linker_mem_transports"]
    result = dict(heads=heads, nvx2_frames=len(frames), nvx2_arithmetic_slots=slots,
                  vxm_commands=len(commands), ingress=lo, pure_wait=int(wait.sum()),
                  readback=report["timing"]["diagnostic_readback_cycles"],
                  overlap=int(((m > 0) & (v > 0)).sum()), planned_transfers=len(transfers),
                  mxm_slots=int(m.sum()), mxm_ticks=int(np.count_nonzero(m)),
                  vxm_slots=int(v.sum()), vxm_ticks=int(np.count_nonzero(v)),
                  planned_vectors=sum(x["vectors"] for x in transfers))
    logical = 2 * 320 * 320 * 128 * heads + (4 * 320 * 5376 * 7168 if heads == 56 else 0)
    if qk:
        logical = 2 * 320 * 5376 * (heads * 128)
        neither = net & (m == 0) & (v == 0)
        busy = events["VXM.CommandBusy"]
        sxm = events["SXM.E.Transpose"] | events["SXM.W.Transpose"]
        # An exclusive partition so that transpose and command setup cannot
        # be double counted when the selected schedule changes.
        result["net_ticks"] = {
            "mxm_only": int((net & (m > 0) & (v == 0)).sum()),
            "vxm_only": int((net & (m == 0) & (v > 0)).sum()),
            "both": result["overlap"],
            "neither_vxm_command": int((neither & busy).sum()),
            "neither_transpose_without_vxm_command": int((neither & ~busy & sxm).sum()),
            "other": int((neither & ~busy & ~sxm).sum()),
        }
        check(sum(result["net_ticks"].values()) == net.sum(), "net timeline")
        result["simultaneous_mxm_count"] = np.bincount(m[net], minlength=5).tolist()
        result["vxm_command_busy"] = int(busy[net].sum())
        result["sxm_transpose"] = int(sxm[net].sum())
        if candidate:
            check(result["overlap"] > 0, "no simultaneous MXM and Q/K column arithmetic")
            result["overlap_by_stage"] = qk_overlap
            result.update(qk_head_timeline(graph, heads, commands, columns, m, v, net))
    for key, mask in [("gross", np.ones(end, dtype=bool)), ("net", net)]:
        cycles = int(mask.sum())
        result[key] = dict(cycles=cycles, mxm=m[mask].sum() / (4*cycles),
                           vxm=v[mask].sum() / (16*cycles), mac=logical / (4*320*320*cycles))
    return result


def compare(a, b):
    old, new = (read(p / "audit.json") for p in (a, b))
    if len(new["outputs"]) == 2:
        # Independent page bindings may have been renumbered.
        check(sorted(old["inputs"]) == sorted(new["inputs"]), "different Q/K physical inputs")
    else:
        check(old["inputs"] == new["inputs"], "incomparable inputs")
    for key in ("runner", "target", "outputs"):
        check(old[key] == new[key], "incomparable " + key)
    return {"baseline": audit(a, False), "candidate": audit(b, True)}


if __name__ == "__main__":
    print(json.dumps(compare(*map(Path, sys.argv[1:])), indent=2))
