"""Read-only timeline audit for a complete H3 S320 W8 FFN on MAX FIFO.

python -B h3_vxm_column_overlap.py old/FFN t4/FFN [t5/FFN ...] [--require-live]
Directories hold graph_plan.json, *.schedule.mlir and optionally live/actual/
(or live/runtime-evidence.zip). stdout is JSON. Intervals are half open.
Only live results include observed resource intersections, MEM and page waits.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np

ICU = "task0/runtime_icu_programs/"
MXM = ["MXM." + x + ".Compute" for x in ("E0", "E1", "W0", "W1")]
VXM = [f"VXM.C{i}" for i in range(16)]
FIELDS = re.compile(r'(\w+) = (?:"([^"]+)"|(-?\d+))')
OPS = {"read": "Read", "write": "Write", "write_tap": "WriteTap"}
MACROS = {"MEM_" + op.upper() + "_MACRO": name for op, name in OPS.items()}


def check(valid, message):
    if not valid:
        raise ValueError(message)


def fields(text):
    return dict(re.findall(r"(\w+)=(\S+)", text))


def rows(raw):
    return csv.DictReader(s for s in io.StringIO(raw.decode("utf-8-sig"))
                          if not s.startswith("#") and s.strip())


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def spans(r):
    a, b, n, di, m, dj, skip = (int(r[x]) for x in
        "start end inner_count inner_interval outer_count outer_interval skip_first".split())
    for j in range(m):
        for i in range(skip if j == 0 else 0, n):
            t = j*dj+i*di
            yield a+t, b+t


def schedule(root, graph):
    windows, timeline, memory, starts, runs = {}, {}, defaultdict(list), [], []
    issue_count = Counter()
    path, = root.glob("*.schedule.mlir")
    with path.open(encoding="utf-8") as src:
        for line in src:
            kind = line.partition("ftlpu.schedule.")[2].partition(" ")[0]
            if kind not in {"timeline", "mem_transfer", "native_vxm_frames", "native_w8_tile"}:
                continue
            p = {k: s or int(n) for k, s, n in FIELDS.findall(line)}
            if kind == "timeline":
                name = p["name"]
                timeline[name] = p["start"], p["end"]
                m = re.fullmatch(r"c2c\.window\.binding:(\d+)\.page:(\d+)", name)
                if m:
                    key = tuple(map(int, m.groups()))
                    check(key not in windows and p["end"]-p["start"] == 99, "C2C window")
                    windows[key] = p["end"]
            elif kind == "native_w8_tile":
                runs.append((p["cycle"]+p["compute_offset"], p["unit_id"], p["tokens"]))
            elif kind == "native_vxm_frames":
                check(p["frames"] == 1, "unexpected batched VXM")
                starts.append(p["cycle"])
            else:
                op = OPS[p["opcode"]]
                count = p["repeat_count"]*p["group_count"]*p["wave_count"]
                issue_count[op] += count
                plain = p["repeat_count"] == 320 and p["address_stride"] == 1
                interleaved = (p["repeat_count"] == 2 and p["address_stride"] == 160
                               and p["group_count"] == 160 and p["group_address_stride"] == 1
                               and p["group_interval"] == 2)
                if count == 320 and (plain or interleaved) and p["repeat_interval"] == 1:
                    s = p["packed_stream"]
                    key = (op, "EW"[p["hemisphere"]], p["slice"], p["bank"], p["address"])
                    memory[key].append((p["cycle"], "EW"[s//32]+str(s % 32), p["repeat_count"]))
    starts.sort()
    runs.sort()
    consumers = {x["binding"]: x for x in graph["weight_page_placements"]}
    pages, first = [], 0
    for (binding, page), stop in sorted(windows.items(), key=lambda x: x[1]):
        rec = consumers[binding]
        n = graph["nodes"][rec["consumer_node"]]
        segment = n["name"].split(".")[1]
        check(segment in ("w1", "w2") and page == 0, "unexpected page")
        serial = bisect_right(starts, stop-1) > bisect_right(starts, first-1)
        pages.append(dict(binding=binding, page=page, bank=rec["bank"], stop=stop,
                          node=n["node"], name=n["name"], segment=segment,
                          vxm_before_stop=serial))
        first = stop
    check(len(pages) == len(consumers), "page ownership")
    stops = [x["stop"] for x in pages]
    stripes = {"w1": [], "w2": []}
    for run in runs:
        a, unit, count = run
        i = bisect_right(stops, a)-1
        check(i >= 0 and (i+1 == len(stops) or a+count <= stops[i+1]), "MXM spans stop")
        stripes[pages[i]["segment"]].append(run)
    check([sum(n for t, u, n in v) for v in stripes.values()] ==
          [90*17*320, 45*17*320], "unexpected W1/W2 compute slots")
    return pages, timeline, memory, starts, runs, stripes, issue_count


def blocks(graph, timeline, memory, commands):
    names = {n["name"]: n for n in graph["nodes"]}
    writes = {}
    selected = set()
    for node in names.values():
        match = re.fullmatch(r"ffn\.w1\.columns(\d+)\.kpage\d+\.page0", node["name"])
        if not match:
            continue
        out, = node["direct_output_layouts"]
        if out["kind"] != "fp16_hemisphere_pair_planar":
            continue
        width = node["native_projections"][0]["n"]
        for offset in range(0, width, 320):
            word = (int(match[1])+offset)//320
            check(word not in writes, "ambiguous W1 word")
            writes[word] = (node, "EW"[(offset//320)%2], out["slices"], out["bank"],
                            out["base_row"] + (offset//640)*320)
    check(set(writes) == set(range(90)), "W1 source ownership")
    expanded = any(name.endswith(".product") for name in names)
    up = {}
    for mov in graph["linker_mem_transports"]:
        m = re.fullmatch(r"ffn\.product\.r0\.c(\d+)\.(up|fp32)", mov["phase"])
        if m and mov["vectors"] == 320:
            up[int(m[1])] = mov

    def source(start, length, read_range, reader):
        word = start//320
        node, side, planes, bank, row = writes[word]
        def find(op, interval):
            stamps = []
            for sl in planes:
                key = (op, side, sl, bank, row)
                found = [(t, sr, n) for t, sr, n in memory[key] if interval[0] <= t < interval[1]]
                check(len(found) == 1, f"word {word} {key} within {interval} found {found}")
                t, sr, n = found[0]
                selected.add((*key, t, sr, n))
                stamps.append(t)
            return min(stamps), max(stamps)+320
        w = find("Write", (node["nominal_start"], node["nominal_end"]))
        r = find("Read", read_range)
        check(r[0] >= w[1], f"early source read {reader}")
        return dict(first_column=start, width=length, producer=node["node"],
                    producer_name=node["name"], side=side, slices=planes,
                    bank=bank, row=row, write=w, ready=w[1]+19,
                    reader=reader, read=r)

    def command(name):
        n = names[name]
        times = [t for t in commands if n["nominal_start"] <= t < n["nominal_end"]]
        check(len(times) == 1, f"ambiguous command {name}: {times}")
        return times[0]

    records = []
    for c in range(0, 14336, 320):
        width = min(320, 14336-c)
        endpoint = f"ffn.product.r0.c{c}"
        prefix = endpoint + ".gate" if expanded else f"ffn.silu.r0.c{c}.x"
        origin = 14336+c
        gate = []
        for pos in range(origin//320, (origin+width+319)//320):
            a, b = max(pos*320, origin), min((pos+1)*320, origin+width)
            base = max(0, (pos-45)*320)
            stem = f"ffn.product.r0.c{base}.gate" if expanded else f"ffn.silu.r0.c{base}.x"
            reader = stem + (".r0.open0" if pos == 44 else ".r0.open64")
            gate.append(source(a, b-a, timeline[reader], reader))
        move = up[c]
        u = source(c, width, (move["start"], move["end"]), move["phase"])
        check((u["side"], u["slices"][0], u["row"], u["bank"]) ==
              (move["source_side"][0].upper(), move["source_slice"],
               move["source_row"], move["source_bank"]), "Up provenance")
        product = command(endpoint + (".product" if expanded else ".fp32"))
        gate_command = product if expanded else command(f"ffn.silu.r0.c{c}.exp.prefix")
        records.append(dict(column=c, width=width, up=u, gate=gate,
                            sources_ready=max(x["ready"] for x in gate+[u]),
                            aligned=timeline[prefix+".r0.aligned"],
                            gate_command=gate_command, product_command=product))
    return records, selected


class Live:
    def __init__(self, directory):
        self.root = directory/"actual"
        archive = directory/"runtime-evidence.zip"
        self.z = zipfile.ZipFile(archive) if archive.is_file() else None

    def read(self, path):
        return self.z.read(path) if self.z else (self.root/path).read_bytes()

    def available(self):
        return self.z is not None or (self.root/(ICU+"native_mxm_runs.csv")).exists()


def mem_icu(live, selected):
    # command_ordinal excludes the pre-execution loads included in "instruction".
    actual, issues = {}, Counter()
    for side in "EW":
        for sl in range(44):
            for bank in range(2):
                path = ICU + f"mem_{side}_slice{sl:02d}_bank{bank}.icu.csv"
                for r in rows(live.read(path)):
                    op = MACROS.get(r["opcode"])
                    if r["phase"] != "execution" or op is None:
                        continue
                    n = int(r["expanded_fu_issues"])
                    issues[op] += n
                    if n != 320:
                        continue
                    f = fields(r["details"])
                    t = int(r["start_cycle"])
                    k = int(r["count0"])
                    target = (op, side, sl, bank, int(f["address_base"]), t, f["stream"], k)
                    if target not in selected:
                        continue
                    check(int(r["end_cycle"]) == t+319 and int(r["cycle_stride0"]) == 1 and
                          int(f["induction_stride0"]) == 320//k and
                          (k == 320 or (int(r["count1"]) == 160 and
                           int(r["cycle_stride1"]) == 2 and int(f["induction_stride1"]) == 1)),
                          f"bad source MEM macro {target}")
                    key = op, side, sl, bank, f["stream"], int(f["command_ordinal"])
                    check(key not in actual, "duplicate physical PC")
                    actual[key] = t
    check(len(actual) == len(selected), f"source ICU {len(actual)} != {len(selected)}")
    return actual, issues


def capture(live, pages, starts, runs, selected, schedule_counts):
    cmd = [int(r["accept_cycle"]) for r in rows(live.read(ICU+"vxm_program.csv"))]
    check(starts == cmd, "linked VXM command timing changed")
    exports = []
    for r in rows(live.read(ICU+"native_mxm_runs.csv")):
        if r["stream"] == "compute":
            check(r["interval"] == "1", "MXM spacing")
            exports.append(tuple(int(r[x]) for x in ("start", "unit", "count")))
    check(runs == sorted(exports), "linked MXM Compute differs")
    actual, icu_counts = mem_icu(live, selected)
    check(schedule_counts == icu_counts, f"MEM mismatch {schedule_counts} {icu_counts}")
    raw = live.read("runtime.pipeline.csv")
    invocation, = (r for r in rows(raw) if r["resource"] == "Session.Invocation")
    (begin, end), = spans(invocation)
    active = {k: np.zeros(end, bool) for k in MXM+VXM+
              ["ICU.PageReadyWait", "VXM.Command", "VXM.CommandBusy"]}
    matched, observed = defaultdict(list), Counter()
    ingress, diagnostic = begin, 0
    for r in rows(raw):
        name = r["resource"]
        if name in active:
            for a, b in spans(r):
                check(begin <= a < b <= end, "activity outside invocation")
                active[name][a:b] = True
        elif name == "C2C.HostInput":
            ingress = min(ingress, int(r["start"]))
        elif name == "C2C.HostOutput":
            for a, b in spans(r):
                check(a >= end, "early report readback")
                diagnostic += b-a
        elif name.startswith("MEM."):
            _, side, op = name.split(".")
            if op not in OPS.values():
                continue
            observed[op] += ((int(r["end"])-int(r["start"])) *
                             (int(r["inner_count"])*int(r["outer_count"])-int(r["skip_first"])))
            f = fields(r["detail"])
            key = op, side, int(f["slice"]), int(f["bank"]), f["stream"], int(f["pc"])
            if key in actual:
                for a, b in spans(r):
                    matched[key].extend(range(a, b))
    check(observed == icu_counts, f"MEM trace {observed} != ICU {icu_counts}")
    mat, vec = (sum(active[k].astype("i2") for k in keys) for keys in (MXM, VXM))
    wait = active["ICU.PageReadyWait"]
    idle = wait & (mat == 0) & (vec == 0)
    ticks = np.flatnonzero((np.arange(end) >= begin) & ~wait)
    issued = np.zeros((4, len(ticks)), dtype="i2")
    for t, unit, n in runs:
        issued[unit, t:t+n] += 1
    for i, name in enumerate(MXM):
        check(np.array_equal(issued[i], active[name][ticks]), name)
    check(np.array_equal(ticks[starts], np.flatnonzero(active["VXM.Command"])), "VXM trace")
    for key, t in actual.items():
        check(np.array_equal(ticks[t:t+320], sorted(matched[key])), f"MEM trace {key}")
    log = live.read("execution.log").decode(errors="replace")
    completed, = re.findall(r"^completed task 0 (.*)$", log, re.M)
    stats = fields(completed)
    check(stats["host_operations"] == stats["device_copies"] == "0" and
          stats["host_downloads"] == "1", "unexpected host activity")
    records = [fields(x) for x in log.splitlines() if "executable page complete:" in x]
    check(len(records) == len(pages), "incomplete page history")
    sum_wait = 0
    for page, r in zip(pages, records):
        r = {k: int(v) for k, v in r.items()}
        check(all(page[k] == r[k] for k in ("binding", "page", "bank")), "page identity")
        c = page["stop"]
        pause = int(ticks[c-1])+1
        stall = int(ticks[c])-pause
        check(0 <= r["planned_start"] <= c and
              stall == max(0, r["transport_ready"]-pause) and
              int(ticks[r["consumer"]]) >= r["actual_ready"], "page transport/consumer")
        sum_wait += stall
        page.update(r, pause_at=pause, page_wait=stall, pure_wait=int(idle[pause:pause+stall].sum()),
                    serialized=r["planned_start"] == c,
                    start_before_pause=pause-r["actual_start"],
                    transport_cycles=r["transport_ready"]-r["actual_start"])
    check(sum_wait == int(wait.sum()), "unattributed page wait")
    gross, net = end-ingress, end-begin-int(idle.sum())
    def rates(n):
        return dict(cycles=n, mxm=int(mat.sum())/(n*4), vxm=int(vec.sum())/(n*16),
                    effective_mac=3*320*5376*14336/(n*4*320**2))
    measured = dict(invocation=[begin, end], ingress=begin-ingress, pure_wait=int(idle.sum()),
                    diagnostic=diagnostic, matrix_slots=int(mat.sum()), vector_slots=int(vec.sum()),
                    overlap=int(((mat > 0) & (vec > 0)).sum()), gross=rates(gross), net=rates(net),
                    command_busy=int(active["VXM.CommandBusy"].sum()),
                    output_sha256=digest(live.read("output0.bin")), pipeline_sha256=digest(raw),
                    program_sha256=digest(live.read("task0/actual.runtime.ftlpu")),
                    mem_issues=observed, verified_source_macros=len(actual))
    launches = {}
    boundaries = [*starts, len(ticks)]
    for t, stop in zip(starts, boundaries[1:]):
        span = ticks[t:stop]
        busy = span[vec[span] > 0]
        # Legacy narrowing-only frames occupy time without arithmetic slots.
        if not len(busy):
            continue
        launches[t] = dict(first=int(busy[0]), end=int(busy[-1])+1,
                           slots=int(vec[busy].sum()),
                           mxm_intersection=int((mat[busy] > 0).sum()))
    return ticks, measured, (mat, vec, idle), launches



def project(stripes, ticks=None, active=None):
    """Project actual start and last inclusive issue +1. Never sum overlapping spans."""
    result, masks = {}, {}
    length = (len(active[0]) if active is not None else
              max(t+n for entries in stripes.values() for t, _, n in entries))
    for segment, entries in stripes.items():
        lo = min(t for t, _, n in entries)
        hi = max(t+n for t, _, n in entries)
        slots = sum(n for t, _, n in entries)
        mask = masks[segment] = np.zeros(length, bool)
        for t, _, n in entries:
            if ticks is None:
                mask[t:t+n] = True
            else:
                mask[ticks[t:t+n]] = True
        detail = dict(compute_union=int(mask.sum()))
        if ticks is not None:
            lo, hi = int(ticks[lo]), int(ticks[hi-1])+1
            detail.update(overlap=int((mask & (active[1] > 0)).sum()),
                          pure_wait_inside_span=int(active[2][lo:hi].sum()))
        result[segment] = dict(first=lo, end=hi, span=hi-lo, slots=slots, **detail)
    first, last = result["w1"]["end"], result["w2"]["first"]
    result["w1_end_to_w2_first"] = last-first
    if active is not None:
        check(np.array_equal(masks["w1"] | masks["w2"], active[0] > 0),
              "unattributed MXM activity")
    if last < first:
        # Negative order distance includes gaps. Count actual per-cycle membership
        # within the intersection, including when W2 is entirely inside W1.
        lo = max(result[k]["first"] for k in ("w1", "w2"))
        hi = min(result[k]["end"] for k in ("w1", "w2"))
        check(lo <= hi, "W2 wholly precedes W1")
        a, b = masks["w1"][lo:hi], masks["w2"][lo:hi]
        both = int((a & b).sum())
        region = dict(first=lo, end=hi, cycles=hi-lo,
                      only_w1=int(a.sum())-both, only_w2=int(b.sum())-both,
                      simultaneous=both, neither=int((~(a | b)).sum()))
        if active is not None:
            region["shared_wait"] = int(active[2][lo:hi].sum())
        result["interleaved"] = region
    elif active is not None:
        mat, vec, wait = (v[first:last] for v in active)
        result["between"] = dict(vxm_slots=int(vec.sum()), vxm_busy=int((vec > 0).sum()),
                                 pure_wait=int(wait.sum()),
                                 other=int(((mat == 0) & (vec == 0) & ~wait).sum()))
    return result


def validate_sources(parts, pages, observed=False):
    """Check each W1 word before its own reader, including the shared 64-lane tail."""
    check([p["column"] for p in parts] == list(range(0, 14336, 320)),
          "incomplete Gate/Up coverage")
    stops = [p["stop"] for p in pages]
    minimum = None
    for p in parts:
        part = p["observed"] if observed else p
        c = p["column"]
        check(sum(s["width"] for s in p["gate"]) == p["up"]["width"] ==
              p["width"] == min(320, 14336-c), f"block {c} width")
        for raw in [p["up"], *p["gate"]]:
            s = raw["observed"] if observed else raw
            w0, w1 = s["write"]
            r0, r1 = s["read"]
            check(w1-w0 == r1-r0 == 320 and s["ready"] == w1+19 <= r0,
                  f"block {c} premature or interrupted W1 read")
            if not observed:
                check(not any(w0 < stop < w1+19 or r0 < stop < r1+19 for stop in stops),
                      f"block {c} W1 access spans page stop")
            # In legacy schedules Gate arithmetic may precede production of Up.
            consumer = "product_command" if raw is p["up"] else "gate_command"
            check(r1+19 <= part[consumer], f"block {c} {consumer} before source drain")
            margin = r0-s["ready"]
            minimum = margin if minimum is None else min(minimum, margin)
    return minimum


def measured_blocks(parts, ticks, launches):
    def interval(bounds):
        lo, hi = bounds
        return int(ticks[lo]), int(ticks[hi-1])+1
    for part in parts:
        check(part["gate_command"] in launches and part["product_command"] in launches,
              "missing arithmetic on Gate/Product command")
        sources = [part["up"], *part["gate"]]
        for s in sources:
            write = interval(s["write"])
            s["observed"] = dict(write=write, ready=write[1]+19, read=interval(s["read"]))
        part["observed"] = dict(
            sources_ready=max(s["observed"]["ready"] for s in sources),
            gate_command=int(ticks[part["gate_command"]]),
            product_command=int(ticks[part["product_command"]]),
            gate_frame=launches[part["gate_command"]],
            product_frame=launches[part["product_command"]])


def review(root, require_live, live_dir=None):
    graph = json.loads((root/"graph_plan.json").read_bytes())
    pages, timeline, memory, cmd, runs, stripes, counts = schedule(root, graph)
    parts, source = blocks(graph, timeline, memory, cmd)
    transfers = graph["linker_mem_transports"]
    estimate = dict(projections=project(stripes), frames=len(cmd), mem_issues=counts,
                    min_source_read_margin=validate_sources(parts, pages),
                    linker_transfers=len(transfers), linker_vectors=sum(t["vectors"] for t in transfers),
                    vxm_before_stop=sum(p["vxm_before_stop"] for p in pages))
    result = dict(root=str(root), static=estimate, pages=pages, parts=parts, state="static_only")
    live_dir = live_dir or (root if (root/"device-audit.json").is_file() else root/"live")
    live = Live(live_dir)
    if not live.available():
        check(not require_live, f"missing completed ICU export {root}")
        return result
    audit = json.loads((live_dir/"device-audit.json").read_bytes())
    check(digest((root/"task0.ftlpu").read_bytes()) == audit["image"], "different static image")
    ticks, measured, active, launches = capture(live, pages, cmd, runs, source, counts)
    if "outputs" in audit:
        check(audit["outputs"] == [measured["output_sha256"]], "output metadata")
    if "pipeline" in audit:
        check(audit["pipeline"] == measured["pipeline_sha256"], "pipeline metadata")
    if live.z:
        live.z.close()
    measured["projections"] = project(stripes, ticks, active)
    measured_blocks(parts, ticks, launches)
    measured["min_source_read_margin"] = validate_sources(parts, pages, observed=True)
    measured["segments"] = {}
    for segment in ("w1", "w2"):
        owned = [p for p in pages if p["segment"] == segment]
        measured["segments"][segment] = dict(
            pages=len(owned), serialized=sum(p["serialized"] for p in owned),
            started_by_pause=sum(p["start_before_pause"] >= 0 for p in owned),
            pure_wait=sum(p["pure_wait"] for p in owned),
            waited_pages=sum(p["pure_wait"] > 0 for p in owned))
    check(sum(s["pure_wait"] for s in measured["segments"].values()) == measured["pure_wait"],
          "W1/W2 page wait attribution")
    result.update(observed=measured, state="runtime_verified")
    return result


def compare(a, b):
    def serial(data, field):
        return {p["name"] for p in data["pages"] if p[field]}
    result = dict(reference=a["root"], candidate=b["root"])
    for k in ("static", "observed"):
        if k not in a or k not in b:
            continue
        old, new = a[k], b[k]
        mode = "serialized" if k == "observed" else "vxm_before_stop"
        left, right = serial(a, mode), serial(b, mode)
        delta = dict(
            added=sorted(right-left), removed=sorted(left-right),
            w1_end_to_w2_first_delta=(new["projections"]["w1_end_to_w2_first"] -
                                      old["projections"]["w1_end_to_w2_first"]),
            mem_issues_delta={op: new["mem_issues"][op]-old["mem_issues"][op]
                              for op in OPS.values()})
        if k == "observed":
            delta.update(same_output=old["output_sha256"] == new["output_sha256"],
                         pure_wait_delta=new["pure_wait"]-old["pure_wait"],
                         overlap_delta=new["overlap"]-old["overlap"],
                         gross_delta=new["gross"]["cycles"]-old["gross"]["cycles"],
                         net_delta=new["net"]["cycles"]-old["net"]["cycles"])
        result[k] = delta
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--require-live", action="store_true")
    args = parser.parse_args()
    cases = [review(root, args.require_live) for root in args.directories]
    print(json.dumps(dict(
        conventions=dict(intervals="[start,end)", clocks="static logical or observed physical",
                         interleaved="intersection of compute spans, not simultaneous arithmetic",
                         shared_wait="wait in both spans, included once in segment totals by page owner",
                         ready="last MEM issue + 1 plus derived 19-cycle SL skew",
                         frame="arithmetic of the command (Gate/Product identical when fused)",
                         mem_issues="one byte-plane vector per issue, excludes C2C and sync",
                         source_read="first read of W1 source into Gate FIFO or Up staging",
                         serialized="runtime planned_start == C2C window end",
                         delta="candidate minus first case, matched by projection name"),
        cases=cases, comparisons=[compare(cases[0], c) for c in cases[1:]]), indent=2))


if __name__ == "__main__":
    main()
