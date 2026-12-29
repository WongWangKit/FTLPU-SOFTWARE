"""Raw ICU regression for H3 S320 split BF16 heads on MAX FIFO32 NVX2.

Run alongside h3_shared_page_test.py on the single-task bandwidth export.
This only checks unpack -> split multicast -> partial/scaled. It requires
all 22 split heads to be multicast and never runs a compiler or simulator.
"""
import argparse
import json
import re
from unittest.mock import patch
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import h3_qk_static_trace as static
import h3_strict_columns as strict
from h3_strict_columns import require

READ, TAP, WRITE = ("MEM_" + k + "_MACRO" for k in ("READ", "WRITE_TAP", "WRITE"))


def check_bridges(routes, phases, windows):
    """Link complete pairs of BF16 halves back to their physical HOLD epoch."""
    ends = sorted({end for _, end, _ in windows})
    matched = set()
    for route in routes:
        start, end, old, new = (route[k] for k in ("start", "end", "from", "to"))
        index = bisect_right(ends, start)
        require(0 < index < len(ends) and ends[index-1] < start < end <= ends[index]
                and [tag for _, stop, tag in windows if stop == ends[index]]
                == [f"binding {route['binding']}"], "wrong bridge epoch")
        require(old != new and all(0 <= x <= 30 and x%2 == 0 for x in (old, new))
                and 0 <= route["new_rx"] < route["old_rx"] < ends[index]-ends[index-1]
                and 0 < route["ready_gain"] <= route["old_rx"]-route["new_rx"],
                "invalid bridge port or receive estimate")
        group = []
        for key, halves in phases.items():
            hits = [(a, b) for a, b, port in halves if start <= a and b <= end and port == new]
            if hits:
                require(key not in matched and len(hits) == len(halves) == 2,
                        "bridge lost or duplicated a half")
                matched.add(key)
                group.extend(hits)
        require(group and len(group) == route["domains"]
                and min(a for a, _ in group) == start and max(b for _, b in group) == end,
                "bridge not backed by actual MEM instructions")
    return len(matched)


def check_fifo_occupancy(icu, regions, issued):
    """Prove that the two return bytes borrow an inactive MXM result pair."""
    sources = {}
    for side in "EW":
        for row in static.rows(icu / f"sxm_transpose_{side}.icu.csv"):
            if row["opcode"] == "SXM_FIFO_TRANSPOSE":
                sources[side, int(row["start_cycle"])] = int(
                    re.search(r"source_stream_base=(\d+)", row["details"])[1])
    occupied = defaultdict(list)
    for row in static.rows(icu / "native_mxm_runs.csv"):
        if row["stream"] != "backend" or row["backend_op"] in {"Store", "AccStore"}:
            continue
        require(row["backend_op"] in {"DirectOut", "AccOut"} and row["interval"] == "1",
                "unknown MXM backend interval")
        # MAX only. Protect the full span from Compute through the last
        # delayed output, including all 20 superlanes, on both fabrics.
        edge = int(row["start"])
        for byte in range(4):
            occupied[int(row["result_stream"])-32+byte].append(
                (edge-87, edge+6+int(row["count"])-1+19))
    for rec in regions:
        if rec.get("role") != "page_fifo_route":
            continue
        t, end = rec["start"], rec["end"]
        side = "EW"[rec["side"]]
        for byte in range(2):
            src = "E" + str(sources[side, t] + byte)
            runs = []
            for (port, op, sr, at, _, count, _), mult in issued.items():
                if op != READ or sr != src or port[0] != side:
                    continue
                first = at + 12 - port[1]//4
                if first < t+320 and first+count > t:
                    runs.append((first, count, mult))
            cursor = t
            for first, count, mult in sorted(runs):
                require(first == cursor and mult == 1, "overlapping or missing FIFO source")
                cursor += count
            require(cursor == t+320, "incomplete FIFO source")
            intervals = occupied[rec["to"]+byte]
            require(intervals and all(b+99 < t or a >= end+99 for a, b in intervals),
                    "unproved MXM result clearance")


def check_receipts(regions, fifos, wires, windows):
    """Match prefix decisions and full single-sink returns to actual MAX ICU phases."""
    stops = sorted({end for _, end, _ in windows})
    seen = set()
    for rec in regions:
        if rec.get("role") == "page_prefix_choice":
            require(rec["end"] in stops and 0 < rec["epochs"] <= len(stops)
                    and rec["candidates"] > 0 and rec["admitted"] >= 0
                    and 0 <= rec["selected_penalty"] <= rec["maximum_penalty"],
                    "invalid prefix pricing")
        if rec.get("role") != "page_fifo_route":
            continue
        t, end, src, dst = (rec[k] for k in ("start", "end", "from", "to"))
        i = bisect_right(stops, t)
        require(0 < i < len(stops) and stops[i-1] < t and end <= stops[i]
                and [name for _, stop, name in windows if stop == stops[i]]
                == [f"binding {rec['binding']}"], "wrong FIFO epoch")
        require(rec["side"] in (0, 1) and 0 <= dst <= 30 and 0 <= src <= 30
                and not (src % 2 or dst % 2) and src != dst
                and 0 < rec["ready_gain"] <= rec["old_rx"]-rec["new_rx"]
                and 0 <= rec["new_rx"] < rec["old_rx"] < stops[i]-stops[i-1],
                "invalid FIFO decision")
        side = "EW"[rec["side"]]
        require((side, t) not in seen and fifos[side].count((t, 32+dst, 321)) == 1
                and end == t+321+320+19, "missing or duplicated FIFO")
        seen.add((side, t))
        # Return phases normalized to the passive crossing on this target.
        cross = t+321+13
        owner = []
        for port in (dst, dst+1):
            sinks = [r for r in wires[side, port] if r[2] != READ
                     and r[0] < cross+320 and cross < r[1]]
            require(len(sinks) == 1 and sinks[0][:3] == (cross, cross+320, WRITE)
                    and sinks[0][-2:] == (1, 1), "incomplete FIFO return")
            owner.append((sinks[0][3][0], sinks[0][3][1]//4))
        require(owner[0] == owner[1], "split FIFO destination")
    return len(seen)


def audit(root):
    icu = root / "icu"
    graph = static.graph_plan(root)
    nodes = {n["name"]: n for n in graph["nodes"]}
    homes = {n["name"]: n for n in graph["memory_resource_allocations"]}
    labels = static._labels(root)
    trace = static.text_file(root / "decoder_layer.schedule.mlir")
    spans = {name: (int(a), int(b)) for b, name, a in re.findall(
        r'end = (\d+) : i64, name = "([^"]+)", start = (\d+) : i64', trace)}
    stops = sorted({b for _, b, _ in static.page_windows(trace)})
    require(stops and static.page_guard() == 1, "requires PAGE_HOLD")
    plan = static.text_file(root / "plan.mlir")
    producers = dict(re.findall(r'%(\d+) = "ftlpu.plan.buffer"[^\n]+?producer = "([^"]+)"', plan))
    refs = defaultdict(list)
    for line in plan.splitlines():
        if '"ftlpu.plan.handoff"' not in line or 'input = 0 :' not in line:
            continue
        m = re.search(r'handoff"\(%(\d+)\).*?consumer = "([qk]_norm\.token\d+\.rows0\.c0\.(?:partial|scaled))"', line)
        if m and '"gather_serial_vector_operand"' in line:
            runs = re.search(r'runs = array<i64: ([^>]+)>', line)
            refs[m[2]].append((producers[m[1]], tuple(map(int, runs[1].split(",")))))
    transports = defaultdict(dict)
    for rec in graph["linker_mem_transports"]:
        group, _, suffix = rec["phase"].partition(".")
        if not re.fullmatch(r"token\d+\.rows0\.c0\.partial", suffix):
            continue
        key = labels.get(group, group) + "." + suffix
        row = rec["destination_row"]
        require(row not in transports[key], "duplicate half at " + key)
        transports[key][row] = rec

    # Independent of the issue check in h3_page_hold. Project inward reads,
    # local taps and peer writes onto the same central crossing clock.
    _, _, _, issued = static.head_operands(icu)
    wires = defaultdict(list)
    for (port, op, sr, at, addr, count, stride), n in issued.items():
        side, sl, _ = port
        if sr[0] == "W":
            origin, cross = side, at + sl // 4 + 1
        elif op != READ:
            origin, cross = ("E" if side == "W" else "W"), at - sl // 4 - 1
        else:
            continue
        wires[origin, int(sr[1:])].append((cross, cross+count, op, port, addr, stride, n))
    # Raw FIFO issue + matching return. No inferred producer from node order.
    fifos = defaultdict(list)
    for u in "EW":
        for op in static.rows(icu / f"sxm_transpose_{u}.icu.csv"):
            if op["opcode"] == "SXM_FIFO_TRANSPOSE":
                f = dict(re.findall(r"(\w+)=(\d+)", op["details"]))
                fifos[u].append((int(op["start_cycle"]), int(f["destination_stream_base"]),
                                 int(f["output_offset"])))
    columns = {}
    for c in static.rows(icu / "vxm_columns.csv"):
        if c["column"] == "0":
            columns[int(c["accept_cycle"])] = c
    trains, writes = strict.memory_trains(icu, static.rows)
    paths = Counter()
    seen = set()
    phases = defaultdict(list)
    for prefix in "qk":
        for h in range(56):
            word, offset = divmod(128*h, 320)
            if offset+128 <= 320:
                continue
            stem = f"{prefix}_norm.token{320*h}.rows0.c0."
            phase = stem + "partial"
            parts = transports.pop(phase)
            require(set(parts) == {0, 64} and offset == 256, "wrong split at " + phase)
            # Read physical, not pre-remap logical, receive streams.
            consumers = []
            for stage in ("partial", "scaled"):
                expected_runs = [(f"{prefix}_norm.unpack0.features{320*(word+i)}",
                                  (i*20480, (1-i)*offset*320, 20480, 1)) for i in range(2)]
                require(sorted(refs[stem+stage]) == sorted(expected_runs), "bad Plan gather " + phase)
                at = nodes[stem + stage]["nominal_start"]
                c = columns[at]
                pair = int(c["lhs_index"])
                require((c["operation"], c["lhs_source"], c["lhs_format"], c["repeat"],
                         c["interval"]) == ("Multiply", "Stream", "BF16", "128", "1"),
                        "unexpected head consumer " + phase)
                edge = at + int(c["lhs_source_offset"])
                consumers.append(("EW"[pair // 8], edge,
                                  strict.check_train(trains, True, pair, "BF16", edge, 128)))
            (receiver, first, partial), (other, last, scaled) = consumers
            require(receiver == other and first+128 <= last and partial == scaled,
                    "scale lost the staged head at " + phase)
            for pos in (0, 64):
                mv = parts[pos]
                name = f"{prefix}_norm.unpack0.features{320*(word+pos//64)}"
                node = nodes[name]
                home = homes[f"graph.{node['node']}:0"]
                origin = mv["source_side"][0].upper()
                peer = mv["destination_side"][0].upper()
                require(mv["route"] == "passive_sr_multicast" and mv["local_tap"]
                        and origin in "EW" and peer == receiver and peer != origin
                        and mv["vectors"] == 64 and mv["byte_planes"] == 2,
                        "wrong multicast type at " + name)
                require(home["side"] == "both" and home["rows"] == 320
                        and home["banks"] == [mv["source_bank"]]
                        and home["slices"] == [mv["source_slice"]+b for b in range(2)]
                        and mv["source_row"] == home["base_row"]+(0 if pos else offset),
                        "wrong unpack source at " + name)
                lo, hi = spans[name]
                side = node["capture_hemisphere"][0].upper()
                (t, dst, delay), = [(t, d, dt) for t, d, dt in fifos[side]
                                    if lo <= t and t+dt+320 <= hi]
                static.verify_head_return(node, home, {origin}, issued, side, t, dst, delay)
                start = mv["start"]
                byte_sr = []
                for b, (sl, bank, rows) in enumerate(partial):
                    source = origin, home["slices"][b], home["banks"][0]
                    address = mv["source_row"]
                    require(sl == mv["destination_slice"]+b and bank == mv["destination_bank"]
                            and rows == list(range(128)) and source[1]//4 > sl//4,
                            "wrong destination or non-inward transfer at " + phase)
                    # Last unpack write must still own the complete half.
                    writer = t+delay+(12-source[1]//4 if origin == side else 14+source[1]//4)
                    require(writer+320 <= start and not any(
                        writer < a < start+64 and r < address+64 and end >= address
                        for a, _, r, end in writes[source]), "unpack overwritten at " + phase)
                    (sr,) = [i for i in range(32)
                             if issued[source, READ, f"W{i}", start, address, 64, 1] == 1]
                    byte_sr.append(sr)
                    cross = start + source[1]//4 + 1
                    tap, terminal = cross-sl//4-1, cross+sl//4+1
                    expected = {(READ, source, address), (TAP, (origin, sl, bank), pos),
                                (WRITE, (peer, sl, bank), pos)}
                    matched = [(a, z, kind, key, r, step, n)
                               for a, z, kind, key, r, step, n in wires[origin, sr]
                               if a < cross+64 and cross < z]
                    require(len(matched) == 3 and all(
                        (a, z, step, n) == (cross, cross+64, 1, 1) for a,z,_,_,_,step,n in matched)
                        and {(kind, key, r) for _,_,kind,key,r,_,_ in matched} == expected,
                        f"ambiguous crossing at {origin} SR{sr} {cross}")
                    require(mv["end"] == terminal+64+19 and tap > start
                            and terminal+64 <= first-sl//4-1
                            and bisect_right(stops, start) == bisect_right(stops, last-sl//4-1+127),
                            "invalid transfer drain or page crossing at " + phase)
                    require(not any(terminal < a < last-sl//4-1+128 and r < pos+64 and end >= pos
                                    for a, _, r, end in writes[peer, sl, bank]),
                            "head overwritten before final use at " + phase)
                    seen.add((origin, sr, cross))
                require(byte_sr[1] == byte_sr[0]+1, "split byte route")
                phases[phase].append((start, terminal+64, byte_sr[0]))
                paths[f"{origin}->W{byte_sr[0]}/{byte_sr[1]}->{peer}"] += 1
    require(not transports and len(seen) == 88, "unmatched split transfer")
    routes = [r for r in graph["physical_schedule"]["regions"] if r.get("role") == "page_bridge_route"]
    moved = check_bridges(routes, phases, static.page_windows(trace))
    returns = check_receipts(graph["physical_schedule"]["regions"], fifos, wires, static.page_windows(trace))
    if returns:
        check_fifo_occupancy(icu, graph["physical_schedule"]["regions"], issued)
    return dict(rerouted_heads=moved, fifo_returns=returns, scope="H3 S320 MAX split BF16 multicast only", heads=22,
                halves=sum(paths.values()), byte_paths=len(seen), routes=paths)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--page-hold", action="store_true", required=True)
    p.add_argument("--device", type=Path, required=True)
    p.add_argument("--require-page-bridges", action="store_true")
    p.add_argument("--require-prefix-pricing", action="store_true")
    p.add_argument("--require-fifo-returns", action="store_true")
    args = p.parse_args()
    root = args.device.resolve(strict=True)
    result = audit(root)
    # Keep the ICU bytes fixed. Each inconsistent transport must be rejected.
    graph = static.graph_plan(root)
    row = next(t for t in graph["linker_mem_transports"] if t["local_tap"])
    for field in ("source_row", "destination_slice", "local_tap", "start"):
        value = False if field == "local_tap" else row[field] + 1
        with patch.dict(row, {field: value}), patch.object(static, "graph_plan", return_value=graph):
            try:
                audit(root)
            except ValueError:
                continue
            raise AssertionError(f"accepted inconsistent split transport {field}")
    if args.require_page_bridges:
        require(result["rerouted_heads"] > 0, "no page-aware bridge")
        first = next(r for r in graph["physical_schedule"]["regions"]
                     if r.get("role") == "page_bridge_route")
        for field, value in (("binding", -1), ("domains", first["domains"]+1),
                             ("start", first["start"]+1), ("to", first["from"]),
                             ("ready_gain", 0)):
            with patch.dict(first, {field: value}), patch.object(static, "graph_plan", return_value=graph):
                try:
                    audit(root)
                except ValueError:
                    continue
                raise AssertionError(f"accepted inconsistent page bridge {field}")
    if args.require_prefix_pricing:
        require(any(r.get("role") == "page_prefix_choice" and r["admitted"]
                    and r["selected_penalty"] < r["maximum_penalty"]
                    for r in graph["physical_schedule"]["regions"]), "no prefix pressure decision")
    if args.require_fifo_returns:
        require(result["fifo_returns"] > 0, "no page-aware FIFO return")
        first = next(r for r in graph["physical_schedule"]["regions"]
                     if r.get("role") == "page_fifo_route")
        for field, value in (("binding", -1), ("start", first["start"]+1),
                             ("to", first["from"]), ("ready_gain", 0)):
            with patch.dict(first, {field: value}), patch.object(static, "graph_plan", return_value=graph):
                try:
                    audit(root)
                except ValueError:
                    continue
                raise AssertionError(f"accepted inconsistent FIFO return {field}")
    print(json.dumps(result, indent=2))
