"""Read-only timeline audit for a complete H3 S320 W8 FFN on MAX FIFO.

python -B h3_vxm_column_overlap.py old/FFN t4/FFN [t5/FFN ...] [--require-live]
Add --validate-w1 to check W8 weights, scales and shared activation streams.
Use --require-paired to require same-side W1 pairing in the last directory.
Pairing enables these checks automatically. Split results require full return
ports per MXM, a simultaneous W1 return to two banks and serial W2 FP32 outputs.
Use --require-split-results to reject a legacy last image even if both flags are missing.
--require-aligned-weights requires aligned Gate weights and no SXM transpose.
The original packed quantization switches scales on the last 64 reversed-N
beats. --require-independent-scales requires separately quantized halves,
exactly one scale per logical word/K block, and no parameter switch.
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
import struct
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
    column_ii = 1 if policy_marker(root, "ii1") else 8
    column_starts = set()
    reduction_rows = 0
    windows, timeline, memory, starts, runs = {}, {}, defaultdict(list), [], []
    issued_at = {}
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
                run = (p["cycle"]+p["compute_offset"], p["unit_id"], p["tokens"])
                check(run not in issued_at, "duplicate MXM run")
                issued_at[run] = p["cycle"]
                runs.append(run)
            elif kind == "native_vxm_frames":
                check(p["frames"] == 1, "unexpected batched VXM")
                if "ftlpu.column_program" in line:
                    head = re.search(r"ftlpu\.column_program = array<i32: ([^>]+)>", line)
                    packet = list(map(int, head[1].split(",")[:9]))
                    if packet[7] == 0:
                        check(packet[:7] == [0x3258564e,1,1,0,2,p["resident_count"],1] and
                              packet[8] in (15,255) and p["resident_interval"] == 1, "page sum header")
                        reduction_rows += p["resident_count"] * (2 if packet[8] == 255 else 1)
                        starts.append(p["cycle"])
                        continue
                    check(head and list(map(int, head[1].split(",")[:7])) ==
                          [0x3258564e, 1, 1, 0, 2, 320, column_ii] and
                          p["resident_count"] == 320 and p["resident_interval"] == column_ii and
                          p["cycle"] not in column_starts,
                          f"NVX2 schedule at {p['cycle']} expected interval {column_ii} in header and frame")
                    column_starts.add(p["cycle"])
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
        owner = bisect_right(stops, issued_at[run])-1
        check(0 <= owner <= i <= owner+1, "invalid load epoch")
        stripes[pages[owner]["segment"]].append(run)
    check([sum(n for t, u, n in v) for v in stripes.values()] ==
          [90*17*320, 45*17*320], "unexpected W1/W2 compute slots")
    check(reduction_rows in (0, 17*320), "incomplete page sum")
    check(column_ii != 1 or len(column_starts) == 45, "II1 needs 45 NVX2 frames")
    return pages, timeline, memory, starts, runs, stripes, issue_count, column_starts, column_ii


def page_words(raw, blocks):
    """Identify a page by its content, including K padding and the partly live last word."""
    count = raw.shape[1]//320
    words = []
    for part in np.split(raw, count, axis=1):
        word = blocks.get(digest(part.tobytes()))
        check(word is not None, "W1 weight word differs from original KN data")
        words.append(word)
    return tuple(words)


def verify_pairing(groups, require_paired, aligned=False):
    standard = {tuple(range(i, min(i+4, 90))) for i in range(0, 90, 4)}
    paired = {(44, 89)} | {(i, i+1, 45+i, 46+i) for i in range(0, 44, 2)}
    check(len(groups) == 23 and (set(groups) == paired or
          (not require_paired and set(groups) == standard)), "invalid W1 physical pairing")
    if set(groups) == paired:
        check(groups[-1 if aligned else 0] == (44, 89), "boundary pair in wrong position")
        return "same_hemisphere"
    return "contiguous"


def policy_marker(root, option):
    """Do not infer the experimental policy from directory or projection names."""
    def has(name, attr):
        path = root/name
        if not path.is_file():
            return False
        with path.open(encoding="utf-8") as f:
            head = f.readline() if name == "plan.mlir" else f.read(8192)
        hits = re.findall(r"\b"+re.escape(attr)+r"\b\s*(.)", head)
        check(not hits or hits in ([","], ["}"]), f"invalid {attr} unit attribute")
        return bool(hits)
    enabled = has("kernel.mlir", "ftlpu.experimental_vxm_"+option)
    check(has("plan.mlir", "ftlpu.plan.vxm_"+option) == enabled,
          "Kernel and Plan disagree on "+option)
    return enabled


def paired_marker(root):
    paired = policy_marker(root,"pair_w1")
    split = policy_marker(root,"split_results")
    check(paired or not split, "split result ports without paired W1")
    aligned = policy_marker(root,"aligned_weights")
    check(split or not aligned, "aligned weights without split results")
    check(not policy_marker(root,"independent_scales") or aligned,
          "independent W1 scales require aligned weights")
    if policy_marker(root, "local_inputs"):
        check(aligned and policy_marker(root, "ii1"), "local inputs require aligned split W1 and II1")
    return paired


def result_bank(home, group):
    return home["bank"] ^ (group if home["bank_tile_rows"] else 0)


def packed_pages(root, weights):
    """Check the actual v6 package tensors by binding, independent of their file order."""
    def num(size=4):
        b = fp.read(size)
        check(len(b) == size, "truncated package")
        return int.from_bytes(b, "little")

    def name():
        n = num()
        check(n < 4096, "invalid package name")
        return fp.read(n).decode()

    seen = set()
    with (root/"model.ftlpum").open("rb") as fp:
        check(fp.read(8) == b"FTLPUM01" and num() == 6, "expected v6 model package")
        name()
        name()
        for _ in range(num()):
            label = name()
            fp.seek(12, 1)
            check(num() == 2, "unexpected weight rank")
            shape = num(8), num(8)
            check(num() == 0, "unexpected in-package quantization scales")
            size = num(8)
            if label in weights:
                expected_shape, expected_digest = weights[label]
                check(label not in seen and shape == expected_shape and size == shape[0]*shape[1]
                      and digest(fp.read(size)) == expected_digest, "bad packed weight " + label)
                seen.add(label)
            else:
                fp.seek(size, 1)
    check(seen == set(weights), "missing weight in package")


def verify_w2_tail(kernel, source, inputs, pages, package):
    """The physical last K page contains 640+256 live rows and 64 zeros."""
    raw = Path(source).read_bytes()
    w = np.frombuffer(raw, "i1").reshape(14336, 5376)
    literals = re.search(r'logical_name = "ffn\.w2"[^\n]*rhs_block_scales = array<f32: ([^>]+)>',
                         kernel)[1]
    scales = np.fromstring(literals, dtype="<f4", sep=",").reshape(17, 45)
    check(np.isfinite(scales).all() and (scales > 0).all(), "invalid W2 scales")
    tail = {}
    for p in pages:
        m = re.fullmatch(r"ffn\.w2\.kpage11520\.columns(\d+)\.kpage1920\.page0", p["name"])
        if not m:
            continue
        col = int(m[1])
        live = min(1280,5376-col)
        check(col in range(0,5376,1280) and col not in tail, "unexpected W2 tail page")
        expected = np.zeros((960,1280 if live == 1280 else 640),"i1")
        expected[:896,:live] = w[13440:,col:col+live]
        label = f"input{p['binding']}"
        check(label not in package and inputs[p["binding"]].read_bytes() == expected.tobytes(),
              f"W2 last K word or padding at {col}")
        package[label] = expected.shape,digest(expected.tobytes())
        tail[col] = p["binding"]
    check(set(tail) == set(range(0,5376,1280)), "incomplete W2 last K page")
    return dict(raw_weight_sha256=digest(raw), scales_f32_sha256=digest(scales.tobytes()),
                last_k_bindings=tail, last_word_valid_rows=256)


def route_meta(line):
    p = {k: s or int(n) for k, s, n in FIELDS.findall(line)}
    p["paired_w8_stripes"] = "true" if "paired_w8_stripes = true" in line else "false"
    p["slices"] = tuple(map(int, re.search(r"\bslices = \[([0-9, ]+)\]", line)[1].split(",")))
    return p


def result_routes(root, graph, pages, tiles, compute, writes, split):
    """Check the per-physical-unit result ports, BF16 bank split and W2 FP32 row bands."""
    with (root/"plan.mlir").open(encoding="utf-8") as fp:
        header = fp.readline()
    flags = {name:cfg for cfg,name in re.findall(
        r'projections = \[([^\]]+)\], [^\]]*?tile = "([^"]+)"', header)}
    check(set(flags) == {p["name"] for p in pages}, "projection flags do not cover page owners")
    allocations = {r["name"]:r for r in graph["memory_resource_allocations"]}
    stream_base = {}
    w2_writes, counts, duals = {}, Counter(), []
    for page in pages:
        node = page["node"]
        entry = graph["nodes"][node]
        home, = entry["direct_output_layouts"]
        w1 = page["segment"] == "w1"
        cfg = flags[entry["name"]]
        def flag(key):
            hits = re.findall(r"\b"+key+r" = (\w+)", cfg)
            check(not hits or hits == ["true"], "invalid projection flag "+key)
            return bool(hits)

        check(flag("split_mxm_results") == split, "missing or unexpected split result route")
        dual = flag("paired_planar_drain")
        wide = flag("paired_w8_stripes")
        check(not split or (flag("resident_activation_overlap") and flag("resident_product_overlap")
                            and not flag("paired_activation_ports")), "unsupported split result ports")
        check(dual == (split and w1 and wide and home["kind"]=="fp16_hemisphere_pair_planar")
              and home["bank_tile_rows"] == (320 if dual else 0), "inconsistent dual-bank drain")
        if dual:
            lease = allocations[f"graph.{node}:0"]
            check(lease["side"] == "both" and sorted(lease["banks"]) == [0,1] and
                  lease["slices"] == home["slices"] and lease["base_row"] == home["base_row"]
                  and lease["rows"] == home["rows"] == 640 and home["base_row"]+640 <= 2048,
                  "missing simultaneous W1 output leases")
            duals.append(node)
        issued = {}
        for tile in tiles[node]:
            unit = tile["unit_id"]
            side, group = divmod(unit, 2)
            at = tile["cycle"]+tile["compute_offset"]
            sr = tile["result_stream"]
            port = 44-4*group if split else (44 if flag("resident_product_overlap") else 48)
            check(sr == port == stream_base.setdefault(unit,sr), "inconsistent MXM result port")
            backend = tile["backend"]
            if not w1:
                check((unit,at) not in compute and not tile["bf16_output"] and
                      tile["tokens"] == 320, "unexpected W2 Compute format")
                compute[unit,at] = (tile["activation_stream"],tile["weight_stream"],sr,backend)
            if backend != "acc_out":
                continue
            check(unit not in issued, "duplicate projection return")
            issued[unit] = at
            counts[page["segment"]] += 1
            if w1:
                continue
            # A dual W2 accumulator still drains in two serial column groups.
            # Its output is either contiguous or four independently placed 80-row bands.
            n = 80 if f"graph.{node}:-760" in allocations else 320
            check(n == (80 if wide else 320) and len(home["slices"]) == 4, "W2 FP32 layout")
            for q in range(320//n):
                loc = allocations[f"graph.{node}:{-759-q}"] if q else home
                bank = loc["banks"][0] if q else home["bank"]
                row = loc["base_row"]+group*(n if q else 320)
                check(len(loc["slices"]) == 4 and row+n <= 2048, "W2 FP32 planes")
                for byte, sl in enumerate(loc["slices"]):
                    tick = at+106+q*n-sl//4
                    matching = [m for m in writes["EW"[side],sl,bank] if m["cycle"] == tick]
                    check(len(matching)==1 and matching[0]["opcode"] == "write" and
                          matching[0]["address"] == row and matching[0]["packed_stream"] == sr+byte
                          and matching[0]["repeat_count"] == n and matching[0]["repeat_interval"] == 1
                          and matching[0]["address_stride"] == matching[0]["group_count"] ==
                          matching[0]["wave_count"] == 1, f"W2 FP32 drain {node} {unit} {byte}")
                    key = ("Write","EW"[side],sl,bank,row,tick,f"W{sr+byte-32}",n)
                    check(key not in w2_writes, "duplicate W2 result")
                    w2_writes[key] = 1,1
        if wide and issued:
            check(set(issued)==set(range(4)), "missing MXM result")
            for unit in (0,2):
                moved = unit+1 in page.get("carried_units", []) and unit not in page["carried_units"]
                gap = issued[unit+1]-issued[unit]
                check((not dual and gap > 320) if moved else gap == (0 if dual else 320),
                      "incorrect sibling MXM result spacing")
            page["return_compute"] = [issued[u] for u in range(4)]
    if split:
        for side in (0,2):
            check(abs(stream_base[side]-stream_base[side+1]) >= 4, "overlapping result SRs")
    check(len(duals)==(22 if split else 0) and counts=={"w1":90,"w2":68} and
          len(compute)==2295, "incomplete projection result coverage")
    return dict(split_results=split, result_stream_bases=[stream_base[u] for u in range(4)],
                w1_dual_bank_nodes=duals, result_bursts=counts,
                w2_fp32_write_macros=len(w2_writes)), w2_writes


def verify_w1(root, graph, pages, require_paired):
    split = policy_marker(root,"split_results")
    aligned = policy_marker(root,"aligned_weights")
    independent = policy_marker(root,"independent_scales")
    switch_gate = aligned and not independent
    kernel = (root/"kernel.mlir").read_text(encoding="utf-8")
    marker = r"\bftlpu\.rhs_independent_halves\b"
    marked = [line for line in kernel.splitlines() if re.search(marker,line)]
    check(len(marked) == int(independent) and (not marked or (
          'logical_name = "ffn.w1"' in marked[0] and '"ftlpu.kernel.matmul"' in marked[0]
          and re.findall(marker+r"\s*(.)",marked[0]) in ([","],["}"]))),
          "W1 Matmul independent-halves UnitAttr disagrees with Kernel policy")
    logical = json.loads(re.search(r"ftlpu\.logical_inputs = (\[.*?\])", kernel)[1])
    x_bytes, w_bytes = (Path(path).read_bytes() for path in logical[:2])
    x = np.frombuffer(x_bytes, "<u2").reshape(320, 5376)
    w = np.frombuffer(w_bytes, "i1").reshape(5376, 28672)
    literals = re.search(r'logical_name = "ffn\.w1"[^\n]*rhs_block_scales = array<f32: ([^>]+)>',
                         kernel)[1]
    scale_values = np.fromstring(literals, dtype="<f4", sep=",").reshape(90, 17)
    check(np.isfinite(scale_values).all() and (scale_values > 0).all(), "invalid W1 scales")
    bits = scale_values.view("<u4")
    rne = ((bits+0x7fff+((bits >> 16) & 1)) >> 16).astype("<u2")
    # Reference rows and columns are padded only at their original global boundary.
    blocks = {}
    for k, size in ((0, 1920), (1920, 1920), (3840, 1600)):
        blocks[k] = {}
        for word in range(90):
            ref = np.zeros((size, 320), "i1")
            start = 320*word-(64 if aligned and word >= 45 else 0)
            width = 256 if aligned and word in (44,89) else 320
            part = w[k:k+size, start:start+width]
            ref[:len(part), :part.shape[1]] = part
            blocks[k][digest(ref.tobytes())] = word
        check(len(blocks[k]) == 90, "ambiguous H3 W1 words")
    inputs = [Path(path) for path in (root/"inputs.txt").read_text(encoding="utf-8").splitlines()]
    path, = root.glob("*.schedule.mlir")
    stops = [p["stop"] for p in pages]
    bindings, tiles, reads = {}, defaultdict(list), Counter()
    striped_reads, weight_routes = Counter(), {}
    writes, legs, fifos = defaultdict(list), defaultdict(list), {}
    with path.open(encoding="utf-8") as src:
        for line in src:
            if "ftlpu.schedule.binding " in line and 'access = "input"' in line and 'ffn.w1.' in line:
                p = route_meta(line)
                check(p["name"] not in bindings, "duplicate W1 binding")
                bindings[p["name"]] = p
            elif "ftlpu.schedule.native_w8_tile " in line:
                p = {k: s or int(n) for k, s, n in FIELDS.findall(line)}
                # Parameter, load and dequant identify the weight page.
                # Compute can consume its resident buffer after a drained stop.
                load_page = bisect_right(stops, p["cycle"])-1
                compute_at = p["cycle"]+p["compute_offset"]
                compute_page = bisect_right(stops, compute_at)-1
                check(0 <= load_page <= compute_page <= load_page+1, "invalid panel epoch")
                page = pages[load_page]
                if compute_page != load_page:
                    stop = stops[compute_page]
                    check(p["backend"] in ("acc_store", "acc_out") and
                          p["cycle"]+p["load_offset"]+320 <= stop-99 and
                          compute_at >= stop+2 and (p["backend"] == "acc_out" or
                          pages[compute_page]["segment"] == page["segment"]),
                          "unsafe retained panel")
                    page.setdefault("carried_units", []).append(p["unit_id"])
                    page.setdefault("carried_compute", []).append((p["unit_id"],compute_at))
                if page["segment"] == "w1":
                    p["scale_stream"] = int(re.search(r"parameter_streams = array<i32: (\d+)", line)[1])
                p["bf16_output"] = "bf16_output = true" in line
                p["buffer"] = int("buffer = true" in line)
                tiles[page["node"]].append(p)
            elif "ftlpu.schedule.sxm " in line and 'opcode = "transpose"' in line:
                p = {k: s or int(n) for k, s, n in FIELDS.findall(line)}
                def base(kind):
                    a, b = map(int, re.search(kind+r"_streams = \[([0-9, ]+)\]", line)[1].split(","))
                    check(b == a+1, "noncontiguous FIFO ports")
                    return a
                fifos[p["cycle"]] = p["hemisphere"], base("source"), base("destination")
            elif "ftlpu.schedule.mem_transfer " in line:
                p = {k: s or int(n) for k, s, n in FIELDS.findall(line)}
                if p["group_count"] == p["wave_count"] == 1 and "address_binding" not in p:
                    legs[p["hemisphere"], p["opcode"], p["packed_stream"]].append(p)
                if "address_binding" in p and p["opcode"] == "read" and "delay3 = true" in line:
                    key = (p["address_binding"],p["hemisphere"],p["slice"],p["bank"],p["address"],
                           p["cycle"],p["packed_stream"],p["repeat_count"],p["repeat_interval"])
                    striped_reads[key] += 1
                if p["opcode"] != "read":
                    # Keep short writes and taps too. A whole-word check alone
                    # can miss a later scratch allocation clobbering part of Up.
                    writes["EW"[p["hemisphere"]], p["slice"], p["bank"]].append(p)
                    continue
                if p["group_count"] == p["wave_count"] == p["repeat_interval"] == 1:
                    reads[p["cycle"], p["hemisphere"], p["slice"], p["bank"], p["packed_stream"],
                          p["address"], p["repeat_count"], p["address_stride"]] += 1
    activation = {}
    for k, size in ((0, 1920), (1920, 1920), (3840, 1600)):
        expected = np.zeros((320, size), "<u2")
        part = x[:, k:k+size]
        expected[:, :part.shape[1]] = part
        owners = [p for name,p in bindings.items() if name.endswith(".input0") and
                  inputs[p["index"]].read_bytes() == expected.tobytes()]
        check(len(owners) == 1, f"W1 activation at K={k}")
        activation[k] = owners[0]
    mapping, package, groups, trains, compute, shared = {}, {}, [], {}, {}, 0
    pending = []
    for page in pages:
        if page["segment"] != "w1":
            continue
        name, node = page["name"], page["node"]
        desc, = graph["nodes"][node]["native_projections"]
        size, width = desc["k"], desc["n"]
        index = len(pending)
        k = 1920*index
        check(index < 3 and size == (1600 if index == 2 else 1920) and width in (640, 1280),
              "unexpected W1 projection chain")
        weight, scale = (bindings[name+s] for s in (".input1", ".w8_scales"))
        check(weight["index"] == page["binding"] and weight["bank"] == page["bank"]
              and weight["page_consumer_node"] == node and
              (weight.get("paired_w8_stripes") == "true") == (width == 1280),
              "inconsistent W1 page binding")
        blob = inputs[weight["index"]].read_bytes()
        package[f'input{weight["index"]}'] = ((size,width), digest(blob))
        words = page_words(np.frombuffer(blob, "i1").reshape(size,width), blocks[k])
        check(not pending or pending[-1] == words, f"W1 column order changed at K={k}")
        page["w1_words"] = words
        page["activation_binding"] = activation[k]["index"]
        page["scale_binding"] = scale["index"]
        pending.append(words)
        if len(pending) == 3:
            mapping[node] = words
            groups.append(words)
            pending.clear()
        nk = size//320
        # Only the old unbroken KN grid crosses a scale boundary within
        # Gate. With separate 45-word grids the raw byte slices are the
        # same shape, but Gate j always takes scale row 45+j.
        secondary = [word-1 for word in words if word>=45] if switch_gate else []
        owners = list(words)+secondary
        scales = np.fromfile(inputs[scale["index"]], dtype="<u2").reshape(len(owners)*nk,320)
        check(np.all(scales == rne[owners, k//320:k//320+nk].reshape(-1,1)),
              f"scale word order or rounding mismatch at {name}")
        per_unit = defaultdict(list)
        for tile in tiles[node]:
            per_unit[tile["unit_id"]].append(tile)
        check(set(per_unit) == ({0,2} if len(words)==2 else {0,1,2,3}), "W1 active units")
        per_activation = defaultdict(list)
        for unit, work in per_unit.items():
            side = unit//2
            slot = 2*(unit%2)+side
            check(len(work) == nk, "incomplete W1 K group")
            for block,tile in enumerate(sorted(work,key=lambda x:x["cycle"]+x["compute_offset"])):
                at = tile["cycle"] + tile["compute_offset"]
                sr = tile["activation_stream"]
                check((unit,at) not in compute and tile["tokens"] == 320, "duplicate W1 issue")
                final = index == 2 and block == nk-1
                backend = "acc_out" if final else ("store" if k == block == 0 else "acc_store")
                check(tile["backend"] == backend and tile["bf16_output"] == final,
                      "W1 accumulation or BF16 output boundary")
                compute[unit,at] = (sr,tile["weight_stream"],tile["result_stream"],backend)
                switched = switch_gate and words[slot] >= 45
                check(tile.get("second_scale_at") == (256 if switched else None) and
                      tile["load_offset"] == 1, f"wrong W1 scale boundary {name}/{unit}")
                if split:
                    stripe_count = 4 if width == 1280 else 8
                    rows = 320//stripe_count
                    check(len(weight["slices"]) == 8 and weight["hemisphere"] == "both",
                          "unexpected W1 stripe geometry")
                    for stripe in range(stripe_count):
                        sl = weight["slices"][stripe+(unit%2)*stripe_count]
                        base = weight["base_row"]+block*rows
                        beat = stripe_count-1-stripe
                        tick = tile["cycle"]+1+beat-(12-sl//4)
                        stream = tile["weight_stream"]
                        key = (weight["index"],side,sl,weight["bank"],base,tick,stream,rows,stripe_count)
                        check(striped_reads[key]==1, f"W1 Load reversed-N stripe mismatch {key}")
                        route = ("Read","EW"[side],sl,weight["bank"],base,tick,f"E{stream}",rows)
                        check(route not in weight_routes, "duplicate W1 stripe")
                        weight_routes[route] = stripe_count, 1
                if final:
                    home, = graph["nodes"][node]["direct_output_layouts"]
                    for byte, sl in enumerate(home["slices"]):
                        # MAX native weight-stationary Compute -> MEM for this plane.
                        tick = at+106-sl//4
                        matches = [w for w in writes["EW"[side],sl,result_bank(home,slot//2)]
                                   if w["cycle"] == tick]
                        check(len(matches)==1 and matches[0]["opcode"]=="write" and
                              matches[0]["packed_stream"] == tile["result_stream"]+byte and
                              matches[0]["address"] == home["base_row"]+(slot//2)*320 and
                              matches[0]["repeat_count"] == 320 and matches[0]["address_stride"] == 1,
                              f"W1 word {words[slot]} MXM result routing")
                per_activation[side,block].append((unit, at, sr))
                reads_for_tile = [
                    ("scale",scale,tile["cycle"],tile["scale_stream"],slot*nk+block,1),
                    ("activation",activation[k],at,sr,320*block,320)]
                if switched:
                    row = (len(words)+slot-len(words)//2)*nk+block
                    reads_for_tile.append(("secondary_scale",scale,tile["cycle"]+160,
                                           tile["scale_stream"],row,1))
                for role,home,edge,stream,row,count in reads_for_tile:
                    check(home["hemisphere"] == "both" and len(home["slices"]) == 2, role)
                    for byte,sl in enumerate(home["slices"]):
                        # MAX delay3 path to parameter/activation input.
                        start = edge - (12-sl//4)
                        item = (start,side,sl,home["bank"],stream+byte,home["base_row"]+row,
                                count,int(count>1))
                        check(reads[item] == 1, f"{name} {role} expected one MEM read {item}")
                        if item in trains:
                            check(role == "activation" and trains[item] == role, "duplicate scale")
                        trains[item] = role
        if len(words) == 4:
            for (side, block), users in per_activation.items():
                (_, a, sr0), (_, b, sr1) = sorted(users)
                # In the last K block each column group drains separately on
                # the common result stream. Other blocks share one MEM read.
                final = not split and index == 2 and block == nk-1
                check(sr0 == sr1 and b-a == (320 if final else 0),
                      f"{name} side {side} block {block} unexpected activation reuse")
                shared += not final
    check(not pending and len(package)==69 and len(compute)==1530, "W1 coverage")
    expected = Counter(activation=2*(1530-shared),scale=3060)
    if switch_gate:
        expected["secondary_scale"] = 1530
    if aligned:
        check(not fifos, "aligned W1 must be SXM-free")
    if split:
        check(len(weight_routes) == 6256, "expected 6256 W1 stripe reads")
    check(shared == (748 if split else 704) and Counter(trains.values()) == expected, "unexpected W1 read coverage")
    layout = verify_pairing(groups, require_paired, aligned)
    w1_pages = len(package)
    w2 = None
    if independent or policy_marker(root, "local_inputs"):
        w2 = verify_w2_tail(kernel,logical[2],inputs,pages,package)
    packed_pages(root, package)
    result = dict(layout=layout, groups=groups, weight_pages=w1_pages,
                  raw_weight_sha256=digest(w_bytes), raw_activation_sha256=digest(x_bytes),
                  scales_f32_sha256=digest(bits.tobytes()), scale_words=2295 if switch_gate else 1530,
                  independent_scales=independent, scale_switches=765 if switch_gate else 0,
                  aligned_weights=aligned, reversed_weight_macros=len(weight_routes),
                  shared_activation_pairs=shared, compute_runs=len(compute),
                  read_macros=Counter(trains.values()))
    if w2:
        result["w2"] = w2
        # Both quantizers see identical tiles up to the last (partial)
        # Up word. Bound the temporary copy to a small slab of the KN data.
        prefix = hashlib.sha256()
        for i in range(0, w.shape[0], 64):
            prefix.update(w[i:i+64, :44*320].tobytes())
        result["up_full_codes_sha256"] = prefix.hexdigest()
        result["up_full_scales_sha256"] = digest(bits[:44].tobytes())
    result_policy, w2_writes = result_routes(root, graph, pages, tiles, compute, writes, split)
    if split:
        w2_writes.update(weight_routes)
    return mapping, result, trains, compute, writes, legs, fifos, result_policy, w2_writes, tiles


def check_retention(parts, writes):
    """Protect the original word through each gate FIFO or Up read, including the tail."""
    for part in parts:
        for s in (part["up"], *part["gate"]):
            for sl in s["slices"]:
                for w in writes[s["side"], sl, s["bank"]]:
                    if not s["write"][0] < w["cycle"] < s["read"][1]:
                        continue
                    base = w["address"]
                    steps = [(w[axis+"_count"]-1)*w[stride] for axis, stride in
                             (("repeat", "address_stride"), ("group", "group_address_stride"),
                              ("wave", "wave_address_stride"))]
                    lo = base+sum(min(0, x) for x in steps)
                    hi = base+sum(max(0, x) for x in steps)
                    check(hi < s["row"] or lo >= s["row"]+320,
                          f"clobbered source for {s['reader']} at {w['cycle']}")


def blocks(graph, timeline, memory, commands, mapping=None, aligned=False, local=False):
    names = {n["name"]: n for n in graph["nodes"]}
    writes = {}
    selected = set()
    for node in names.values():
        match = re.fullmatch(r"ffn\.w1\.columns(\d+)\.kpage\d+\.page0", node["name"])
        if mapping is not None:
            if node["node"] not in mapping:
                continue
        elif not match:
            continue
        out, = node["direct_output_layouts"]
        if out["kind"] != "fp16_hemisphere_pair_planar":
            continue
        width = node["native_projections"][0]["n"]
        for offset in range(0, width, 320):
            word = (mapping[node["node"]][offset//320] if mapping is not None
                    else (int(match[1])+offset)//320)
            check(word not in writes, "ambiguous W1 word")
            writes[word] = (node, "EW"[(offset//320)%2], out["slices"], result_bank(out, offset//640),
                            out["base_row"] + (offset//640)*320)
    check(set(writes) == set(range(90)), "W1 source ownership")
    expanded = any(name.endswith(".product") for name in names)
    up, gate_moves = {}, {}
    for mov in graph["linker_mem_transports"]:
        if local and re.fullmatch(r"ffn\.product\.r0\.c\d+\.(gate|up|fp32)", mov["phase"]):
            check(mov["phase"] in {"ffn.product.r0.c14080.gate", "ffn.product.r0.c14080.up"}
                  and mov["vectors"] == 320 and mov["local_tap"] and
                  mov["route"] == "passive_sr_multicast", "unexpected Gate/Up staging")
        m = re.fullmatch(r"ffn\.product\.r0\.c(\d+)\.(up|fp32)", mov["phase"])
        if m and mov["vectors"] == 320:
            check(int(m[1]) not in up, "duplicate Up source")
            up[int(m[1])] = mov
        m = re.fullmatch(r"ffn\.product\.r0\.c(\d+)\.gate", mov["phase"])
        if m and mov["vectors"] == 320:
            check(int(m[1]) not in gate_moves, "duplicate Gate source")
            gate_moves[int(m[1])] = mov
    if local:
        check(aligned and expanded and set(up) == set(gate_moves) == {44*320},
              "local inputs expected only the padded tail multicast pair")

    def source(start, length, read_range, reader, word=None):
        word = start//320 if word is None else word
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
        # A local column starts at its command. Its mirror drain can run
        # concurrently with the following independent column.
        if local and name.endswith(".product") and n["nominal_start"] in commands:
            return n["nominal_start"]
        times = [t for t in commands if n["nominal_start"] <= t < n["nominal_end"]]
        check(len(times) == 1, f"ambiguous command {name}: {times}")
        return times[0]

    records = []
    for c in range(0, 14336, 320):
        width = min(320, 14336-c)
        endpoint = f"ffn.product.r0.c{c}"
        prefix = endpoint + ".gate" if expanded else f"ffn.silu.r0.c{c}.x"
        product = command(endpoint + (".product" if expanded else ".fp32"))
        origin = 14336+c
        if local and width == 320:
            # Both operand streams sample at +36. The MEM command is earlier by
            # one hop plus slice//4. The pair of W1 banks must still be live.
            interval = product, product+36
            g = source(origin,width,interval,endpoint+".product",45+c//320)
            u = source(c,width,interval,endpoint+".product")
            records.append(dict(column=c,width=width,up=u,gate=[g],local=True,
                                sources_ready=max(g["ready"],u["ready"]),aligned=None,
                                gate_command=product,product_command=product))
            continue
        gate = []
        if aligned:
            move = gate_moves[c]
            gate.append(source(origin, width, (move["start"],move["end"]), move["phase"], 45+c//320))
            check((gate[0]["side"],gate[0]["slices"][0],gate[0]["row"],gate[0]["bank"]) ==
                  (move["source_side"][0].upper(),move["source_slice"],move["source_row"],
                   move["source_bank"]), "Gate provenance")
        for pos in (() if aligned else range(origin//320, (origin+width+319)//320)):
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
        gate_command = product if expanded else command(f"ffn.silu.r0.c{c}.exp.prefix")
        records.append(dict(column=c, width=width, up=u, gate=gate,
                            sources_ready=max(x["ready"] for x in gate+[u]),
                            aligned=None if aligned else timeline[prefix+".r0.aligned"],
                            gate_command=gate_command, product_command=product))
    if local:
        check(len({r["product_command"] for r in records}) == len(records),
              "multiple products attributed to one column command")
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


def mem_icu(live, selected, trains, routes):
    # command_ordinal excludes the pre-execution loads included in "instruction".
    actual, issues = {}, Counter()
    remaining_sources, remaining_inputs, remaining_routes = set(selected), set(trains), set(routes)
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
                    if n != 320 and not (trains and n == 1 and op == "Read") and not (
                            routes and n in (40, 64, 80, 192, 256)):
                        continue
                    f = fields(r["details"])
                    t = int(r["start_cycle"])
                    k = int(r["count0"])
                    if trains and op == "Read" and k == n:
                        stream = int(f["stream"][1:]) + (32 if f["stream"][0] == "W" else 0)
                        issue = (t, "EW".index(side), sl, bank, stream, int(f["address_base"]),
                                 n, int(f["induction_stride0"]))
                        if issue in trains:
                            check(issue in remaining_inputs, "duplicate W1 input train")
                            remaining_inputs.remove(issue)
                            key = op, side, sl, bank, f["stream"], int(f["command_ordinal"])
                            check(key not in actual and int(r["end_cycle"]) == t+n-1 and
                                  int(r["cycle_stride0"]) == 1, "W1 ICU read spacing")
                            actual[key] = t, n, 1
                            continue
                    target = (op, side, sl, bank, int(f["address_base"]), t, f["stream"], k)
                    if target in routes:
                        ii, stride = routes[target]
                        check(target in remaining_routes and n == k and
                              int(r["end_cycle"]) == t+(n-1)*ii and int(r["cycle_stride0"]) == ii and
                              int(f["induction_stride0"]) == stride, "Gate/Up ICU mismatch")
                        remaining_routes.remove(target)
                        key = op, side, sl, bank, f["stream"], int(f["command_ordinal"])
                        check(key not in actual, "duplicate route PC")
                        actual[key] = t, n, ii
                        continue
                    if target not in selected:
                        continue
                    check(target in remaining_sources, "duplicate W1 source macro")
                    remaining_sources.remove(target)
                    check(int(r["end_cycle"]) == t+319 and int(r["cycle_stride0"]) == 1 and
                          int(f["induction_stride0"]) == 320//k and
                          (k == 320 or (int(r["count1"]) == 160 and
                           int(r["cycle_stride1"]) == 2 and int(f["induction_stride1"]) == 1)),
                          f"bad source MEM macro {target}")
                    key = op, side, sl, bank, f["stream"], int(f["command_ordinal"])
                    check(key not in actual, "duplicate physical PC")
                    actual[key] = t, 320, 1
    expected = len(selected)+len(trains)+len(routes)
    check(not remaining_sources and not remaining_inputs and not remaining_routes and len(actual) == expected,
          f"source ICU {len(actual)} != {expected}")
    return actual, issues


def scale_launches(tiles, switch_gate):
    """One native Load per block. Only the parameter and dequant streams may split."""
    launches = {}
    splits = 0
    for page in tiles.values():
        for tile in page:
            unit, t, buf = tile["unit_id"], tile["cycle"], tile["buffer"]
            split = tile.get("second_scale_at", 0)
            check(tile["load_offset"] == 1 and (not split or (switch_gate and split == 256)),
                  "unexpected scale transition")
            def put(op, start, count, word, bank):
                key = (unit,op,start)
                check(key not in launches, "repeated MXM scale command")
                launches[key] = count, word, bank

            put("parameter",t,1,buf,buf)
            put("load",t+1,1,2*buf,buf)
            put("dequant",t+1,split or 320,buf,buf)
            if split:
                splits += 1
                put("parameter",t+160,1,1-buf,1-buf)
                put("dequant",t+257,64,1-buf,1-buf)
    check(splits == (765 if switch_gate else 0), "scale-switch count")
    return launches


def verify_nmx2(task, tiles, scale_runs, ports):
    """Independently decode the four actual v2 compact programs, not the schedule durations."""
    opcodes = ("compute","load","parameter","dequant","backend")
    expected = {key: (n,word,0) for key,(n,word,_) in scale_runs.items()}
    for page in tiles.values():
        for tile in page:
            unit = tile["unit_id"]
            edge = tile["cycle"]+tile["compute_offset"]
            expected[unit,"compute",edge] = (320,tile["activation_stream"]*2+tile["buffer"],0)
            mode = {"store":1,"acc_store":2,"acc_out":3}[tile["backend"]]
            word = tile["accumulator_row"]*4 + mode + (8192 if tile["bf16_output"] else 0)
            expected[unit,"backend",edge+87] = 320,word,1
    sizes = {}
    for match in re.finditer(b"NMX2",task):
        hdr = struct.unpack_from("<11I",task,match.start()+4)
        rows, external, unit, sr, weight = hdr[:5]
        count = hdr[-1]
        check(unit<4 and unit not in sizes and rows==1 and external==0 and count<=4096,
              "NMX2 header or capacity")
        check(sr==ports["result_stream_bases"][unit] and weight==24+2*(unit%2) and
              hdr[5:10]==(28,29,16,17,18), "NMX2 physical ports")
        sizes[unit] = count
        pc = match.start()+48
        def read():
            nonlocal pc
            n, = struct.unpack_from("<I",task,pc)
            pc += 4
            return n
        for _ in range(count):
            tag, start = read(),read()
            n = read() if tag&32 else 1
            ii = read() if tag&64 else 1
            step = read() if tag&128 else 0
            check(not tag&24 and tag&7 < 5 and ii==1, "invalid NMX2 stream or interval")
            key = unit,opcodes[tag&7],start
            check(expected.pop(key,None)==(n,tag>>8,step), f"NMX2 command differs at {key}")
    check(len(sizes)==4 and not expected, "missing NMX2 commands")
    return [sizes[u] for u in range(4)]


def capture(live, pages, starts, runs, selected, schedule_counts, trains, compute, routes, transposes,
            ports=None, launches_expected=None, aligned=False, column_starts=None, column_ii=8):
    vxm = list(rows(live.read(ICU+"vxm_program.csv")))
    cmd = [int(r["accept_cycle"]) for r in vxm]
    check(starts == cmd, "linked VXM command timing changed")
    if column_starts:
        gates = [r for r in vxm if r.get("isa")=="NVX2" and int(r["active_mask"]) not in (15,255)]
        check({int(r["accept_cycle"]) for r in gates} == column_starts,
              "linked NVX2 frame set changed")
        check(all(int(r["interval"]) == column_ii and int(r["repeat"]) == 320
                  for r in gates), "linked NVX2 interval or count")
    exports, matched_tiles, backends = [], {}, {}
    carry_owner = {(u,t): p for p in pages for u,t in p.get("carried_compute", [])}
    scale_runs = {}
    result_runs, issued_w1 = Counter(), 0
    stops = [p["stop"] for p in pages]
    for r in rows(live.read(ICU+"native_mxm_runs.csv")):
        if ports:
            unit = int(r["unit"])
            check(int(r["result_stream"]) == ports["result_stream_bases"][unit],
                  f"wrong linked MXM result stream on unit {unit}")
            result_runs[unit,r["stream"]] += 1
            if r["stream"] in ("load", "dequant", "parameter"):
                key = unit,r["stream"],int(r["start"])
                bank = "effective_weight_buffer" if r["stream"] == "load" else "parameter_buffer"
                check(key not in scale_runs and r["interval"] == "1", "MXM scale command spacing")
                scale_runs[key] = int(r["count"]),int(r["command_word"]),int(r[bank])
        if r["stream"] == "compute":
            check(r["interval"] == "1", "MXM spacing")
            exports.append(tuple(int(r[x]) for x in ("start", "unit", "count")))
            k = int(r["unit"]), int(r["start"])
            if k in compute:
                issued_w1 += carry_owner.get(k,pages[bisect_right(stops,k[1])-1])["segment"] == "w1"
                matched_tiles[k] = int(r["activation_stream"]), int(r["weight_q_stream"]), int(r["result_stream"])
        elif r["stream"] == "backend" and compute:
            k = int(r["unit"]), int(r["start"])-87
            if k in compute:
                check(k not in backends and r["count"] == "320" and r["interval"] == "1",
                      "unexpected MXM backend train")
                page = carry_owner.get(k,pages[bisect_right(stops,k[1])-1])
                expect_bf16 = page["segment"] == "w1" and compute[k][3] == "acc_out"
                check(bool(int(r["command_word"]) & 8192) == expect_bf16, "MXM BF16 conversion")
                backends[k] = r["backend_op"].lower(), int(r["result_stream"])
    if ports:
        check(scale_runs == launches_expected, "linked Parameter/Dequant/Load differs")
        expected = Counter((unit,stream) for unit,t in compute for stream in ("compute","backend"))
        expected.update((unit,stream) for unit,stream,t in scale_runs)
        check(result_runs == expected, "incomplete result route coverage")
    check(matched_tiles == {k: v[:3] for k,v in compute.items()}, "MXM physical stream mismatch")
    check(backends == {k: (v[3].replace("_",""), v[2]) for k,v in compute.items()},
          "MXM physical backend mismatch")
    check(runs == sorted(exports), "linked MXM Compute differs")
    actual, icu_counts = mem_icu(live, selected, trains, routes)
    sxm = {}
    if aligned:
        for side in "EW":
            check(not any(r["phase"]=="execution" for r in
                          rows(live.read(ICU+f"sxm_transpose_{side}.icu.csv"))), "unexpected SXM ICU")
    if transposes:
        for side in "EW":
            for r in rows(live.read(ICU+f"sxm_transpose_{side}.icu.csv")):
                t = int(r["start_cycle"])
                if r["phase"] != "execution" or t not in transposes:
                    continue
                f = fields(r["details"])
                key = f"SXM.{side}.Transpose", int(f["command_ordinal"])
                check(r["opcode"] == "SXM_FIFO_TRANSPOSE" and f["output_offset"] == "321" and
                      transposes[t] == ("EW".index(side), int(f["source_stream_base"]),
                                       int(f["destination_stream_base"])), "FIFO ICU ports")
                sxm[key] = t
        check(sorted(sxm.values()) == sorted(transposes), "Gate FIFO coverage")
    check(schedule_counts == icu_counts, f"MEM mismatch {schedule_counts} {icu_counts}")
    raw = live.read("runtime.pipeline.csv")
    invocation, = (r for r in rows(raw) if r["resource"] == "Session.Invocation")
    (begin, end), = spans(invocation)
    active = {k: np.zeros(end, bool) for k in MXM+VXM+
              ["ICU.PageReadyWait", "VXM.Command", "VXM.CommandBusy"]}
    scale_activity = {mxm.replace("Compute",op):np.zeros(end, np.uint8)
                      for mxm in MXM for op in ("Load","Dequant","Parameter")} if ports else {}
    matched, observed = defaultdict(list), Counter()
    ingress, diagnostic = begin, 0
    for r in rows(raw):
        name = r["resource"]
        if name in active:
            for a, b in spans(r):
                check(begin <= a < b <= end, "activity outside invocation")
                active[name][a:b] = True
        elif name in scale_activity:
            info = fields(r["detail"])
            word = int(info["word"])
            param = not name.endswith(".Load")
            bank = int(info["parameter_buffer" if param else "buffer"])
            check(bank in (0,1) and word == (bank if param else 2*bank), "MXM launch detail")
            for a,b in spans(r):
                check(begin <= a < b <= end and not scale_activity[name][a:b].any(),
                      f"overlapping {name} commands")
                scale_activity[name][a:b] = 1+word
        elif aligned and name.startswith("SXM."):
            raise ValueError("unexpected SXM operation on aligned path")
        elif name == "C2C.HostInput":
            ingress = min(ingress, int(r["start"]))
        elif name == "C2C.HostOutput":
            for a, b in spans(r):
                check(a >= end, "early report readback")
                diagnostic += b-a
        elif name.startswith("SXM.") and name.endswith(".Transpose") and sxm:
            key = name, int(fields(r["detail"])["pc"])
            if key in sxm:
                for a, b in spans(r):
                    matched[key].extend(range(a, b))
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
    for (unit,op,t), (n,word,bank) in scale_runs.items():
        key = MXM[unit].replace("Compute",op.title())
        span = ticks[t:t+n]
        check(len(span)==n and span[-1]-span[0]+1==n and
              np.all(scale_activity[key][span] == 1+word), f"{key} trace at {t}")
        scale_activity[key][span] = 0
    check(not any(mask.any() for mask in scale_activity.values()), "unaccounted MXM scale activity")
    issued = np.zeros((4, len(ticks)), dtype="i2")
    for t, unit, n in runs:
        issued[unit, t:t+n] += 1
    for i, name in enumerate(MXM):
        check(np.array_equal(issued[i], active[name][ticks]), name)
    check(np.array_equal(ticks[starts], np.flatnonzero(active["VXM.Command"])), "VXM trace")
    for key, (t, n, ii) in actual.items():
        check(np.array_equal(ticks[t:t+n*ii:ii], sorted(matched[key])), f"MEM trace {key}")
    for key, t in sxm.items():
        check(np.array_equal(ticks[t:t+660], sorted(matched[key])), f"Gate transpose trace {key}")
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
                    mem_issues=observed, verified_source_macros=len(selected))
    if trains:
        measured["verified_w1_input_macros"] = Counter(trains.values())
        measured["verified_w1_streams"] = issued_w1
    if ports:
        measured["verified_w2_streams"] = len(matched_tiles)-issued_w1
        measured["verified_result_runs"] = sum(result_runs.values())
        measured["verified_scale_runs"] = Counter(op for unit,op,t in scale_runs)
        measured["verified_w2_write_macros"] = ports["w2_fp32_write_macros"]
        measured["result_stream_bases"] = ports["result_stream_bases"]
        returns = Counter()
        for page in pages:
            if "return_compute" not in page:
                continue
            t = page["observed_return_compute"] = [int(ticks[c]) for c in page["return_compute"]]
            dual = page["node"] in ports["w1_dual_bank_nodes"]
            moved = set(page.get("carried_units", [])) == {1,3}
            spacing = t[1]-t[0]
            check(t[0] == t[2] and t[1] == t[3] and
                  ((not dual and spacing > 320) if moved else spacing == (0 if dual else 320)),
                  "physical sibling return misalignment")
            returns[page["segment"]+("_dual" if dual else "_serial")] += 1
        measured["wide_return_pages"] = returns
    if transposes or aligned:
        measured["verified_gate_transposes"] = len(sxm)
        measured["verified_route_macros"] = len(routes)-ports["w2_fp32_write_macros"]-(
            6256 if ports["split_results"] else 0)
        if ports["split_results"]:
            measured["verified_weight_reads"] = 6256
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
            if p.get("local"):
                check(r0 + raw["slices"][0]//4 == part[consumer]+35,
                      f"block {c} late or early direct VXM operand")
            else:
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


def route_plan(parts, pages, timeline, legs, fifos, writes, graph, aligned_weights=False,
               column_ii=8):
    """Trace Gate carry, aligned copies and Up multicast to actual VXM read ports."""
    transposes, routes, opened = {}, {}, {}
    stops = [p["stop"] for p in pages]
    regions = {graph["nodes"][p["first_node"]]["name"]:p
               for p in graph["physical_schedule"]["regions"]
               if p.get("role") == "column_inputs_inside_accumulation"}

    def select(side, op, sr, condition, n=320, stride=1, ii=1, source=False):
        found = [v for v in legs[side,op,sr] if v["repeat_count"] == n and
                 v["repeat_interval"] == ii and v["address_stride"] == stride and condition(v)]
        check(len(found)==1, f"{label} {op} side={side} sr={sr} count={n}: found {len(found)}")
        v, = found
        end = v["cycle"]+(n-1)*ii+20
        check(not any(v["cycle"] < t < end for t in stops), f"{label} MEM route spans page")
        if not source:
            key = (OPS[op], "EW"[side], v["slice"], v["bank"], v["address"], v["cycle"],
                   "EW"[sr//32]+str(sr%32), n)
            routes[key] = ii, stride
        return v

    def sxm(name):
        lo, hi = timeline[name]
        start, = (t for t in fifos if lo <= t < hi)
        check(not any(start < c < start+660 for c in stops), "Gate FIFO interrupted")
        transposes[start] = fifos[start]
        return (start, *fifos[start])

    def local_write(t, side, dst, sr, op):
        # FIFO SL0 sends first transposed row after 321 ticks at MAX column 12.
        return select(dst,op,sr if side==dst else sr^32,lambda v:
                      v["cycle"] == t+321+(12-v["slice"]//4 if side==dst else 14+v["slice"]//4))

    def no_clobber(w, read):
        for p in writes["EW"[w["hemisphere"]],w["slice"],w["bank"]]:
            if not w["cycle"] < p["cycle"] < read:
                continue
            lo, hi = w["address"], w["address"]+320
            check(p["address"] >= hi or (p["group_count"] == p["wave_count"] == 1 and
                  p["address"]+(p["repeat_count"]-1)*p["address_stride"] < lo),
                  f"{label} data overwritten at {p['cycle']}")

    def multicast(src, byte):
        origin = "EW".index(src["side"])
        sl = src["slices"][byte]
        sr, = (s for (h,op,s),entries in legs.items() if h==origin and op=="read" and
               any(v["cycle"]==src["read"][0] and v["slice"]==sl and v["bank"]==src["bank"]
                   and v["address"]==src["row"] for v in entries))
        a = src["read"][0]+sl//4
        tap = select(origin,"write_tap",sr,lambda v: v["cycle"] == a-v["slice"]//4)
        far = select(1-origin,"write",sr^32,lambda v: v["cycle"] == a+2+v["slice"]//4)
        return sr, far if origin else tap, max(tap["cycle"],far["cycle"])+339

    for part in parts:
        label = f"ffn.product.r0.c{part['column']}"
        if part.get("local"):
            gate, up = part["gate"][0], part["up"]
            side = "EW".index(gate["side"])
            base = 32 + 16*side
            check(aligned_weights and column_ii == 1 and up["side"] == gate["side"]
                  and gate["slices"] == up["slices"] and gate["row"] == up["row"]+320
                  and {gate["bank"],up["bank"]} == {0,1}, f"{label} W1 operand pair")
            sources = dict(gate=gate,up=up)
            for k, src in enumerate(sources.values()):
                for b, sl in enumerate(src["slices"]):
                    # blocks() put these PCs into the W1 sources set. Do not
                    # add them twice when validating the linked MEM program.
                    select(side,"read",base+2*k+b,lambda v:
                           v["cycle"] == src["read"][0] == part["product_command"]+35-sl//4
                           and (v["slice"],v["bank"],v["address"]) == (sl,src["bank"],src["row"])
                           and v["group_count"] == v["wave_count"] == 1, source=True)
            part["transport"] = dict(open=None,aligned=None,direct=True,side=gate["side"],
                gate_sr=base,up_sr=base+2,ready={k:s["ready"] for k,s in sources.items()},
                first_read={k:s["read"][0] for k,s in sources.items()})
            continue
        if not aligned_weights:
            align, side, input_sr, output_sr = sxm(label+".gate.r0.aligned")
            check(side == 0, f"{label} expected East alignment")
        ready = {"gate": 0, "up": 0}
        first = {}
        up_streams, gate_streams = [], []
        for byte in range(2):
            for idx, src in enumerate([] if aligned_weights else part["gate"]):
                name = src["reader"]
                if (name,byte) not in opened:
                    t, origin, a, b = sxm(name)
                    check(origin == "EW".index(src["side"]), "Gate source side")
                    select(origin, "read", a+byte, lambda v:
                           v["cycle"] == src["read"][0] and v["cycle"]+12-v["slice"]//4 == t
                           and (v["slice"],v["bank"],v["address"]) ==
                           (src["slices"][byte],src["bank"],src["row"]), source=True)
                    opened[name,byte] = t, local_write(t,origin,0,b+byte,"write")
                t, written = opened[name,byte]
                spans = [(0,256,64,1)] if idx == 0 else [(64,0,src["width"],1)]
                if idx == 1 and src["width"] < 256:
                    spans.append((64+src["width"],src["width"]-1,256-src["width"],0))
                for beat,offset,n,stride in spans:
                    v = select(0,"read",input_sr+byte,lambda p:
                               p["cycle"]+12-p["slice"]//4 == align+beat and
                               (p["slice"],p["bank"],p["address"]) ==
                               (written["slice"],written["bank"],written["address"]+offset),n,stride)
                    check(written["cycle"]+320+19 <= v["cycle"], f"{label} open-to-aligned")
                    no_clobber(written, v["cycle"]+n)
            if aligned_weights:
                sr, gate, end = multicast(part["gate"][0],byte)
                gate_streams.append(sr)
                ready["gate"] = max(ready["gate"],end)
            else:
                gate = local_write(align,side,0,output_sr+byte,"write_tap")
                remote = local_write(align,side,1,output_sr+byte,"write")
                ready["gate"] = max(ready["gate"],gate["cycle"]+339,remote["cycle"]+339)
            sr, up, end = multicast(part["up"],byte)
            up_streams.append(sr)
            ready["up"] = max(ready["up"],end)
            for kind, write, port in (("gate",gate,32), ("up",up,34)):
                v = select(0,"read",port+byte,lambda p:
                           p["cycle"]+p["slice"]//4 == part["product_command"]+35 and
                           (p["slice"],p["bank"],p["address"]) ==
                           (write["slice"],write["bank"],write["address"]),ii=column_ii)
                first[kind] = min(first.get(kind,v["cycle"]),v["cycle"])
                no_clobber(write, v["cycle"]+319*column_ii+1)
        for kind in ready:
            check(first[kind] >= ready[kind], f"{label} {kind} used before drain")
        name = part["gate"][-1]["reader"]
        check(up_streams[1] == up_streams[0]+1, "Up multicast streams")
        if aligned_weights:
            check(gate_streams[1] == gate_streams[0]+1, "Gate multicast streams")
            part["transport"] = dict(open=None,aligned=None,ready=ready,first_read=first,
                                     up_sr=up_streams[0],gate_sr=gate_streams[0])
            continue
        t = opened[name,0][0]
        route = part["transport"] = dict(open=t, aligned=align, ready=ready, first_read=first,
                                         up_sr=up_streams[0], input_sr=[fifos[t][1],input_sr])
        if name in regions:
            region = regions.pop(name)
            index = bisect_right(stops,t)-1
            page = pages[index]
            check(index >= 0 and page["node"] == region["node"] and
                  page["name"].endswith(".kpage0.page0") and region["advanced_by"] > 0 and
                  route["input_sr"] == [8,8] and up_streams == [42,43] and
                  stops[index]+40 <= region["start"] == timeline[name][0] <= t < align and
                  max(ready.values()) <= region["end"] <= stops[index+1]-99-40,
                  f"{label} invalid first-K placement")
            route["first_k"] = dict(binding=page["binding"], segment=page["segment"],
                                    start=region["start"], end=region["end"],
                                    advanced_by=region["advanced_by"])
    check(not regions, "orphan Gate/Up placement")
    check(len(transposes) == (0 if aligned_weights else 91), "Gate transpose count")
    return routes, transposes


def transport_report(parts, pages, ticks=None):
    margin = []
    stops = [p["stop"] for p in pages]
    def at(t):
        return int(ticks[t]) if ticks is not None else t

    for part in parts:
        route = part["transport"]
        ready = {k: at(t-1)+1 for k,t in route["ready"].items()}
        reads = {k: at(t) for k,t in route["first_read"].items()}
        crossings = {}
        for k in reads:
            check(reads[k] >= ready[k], f"{k} unfinished at first VXM MEM read")
            margin.append(reads[k]-ready[k])
            crossings[k] = [p["binding"] for c,p in zip(stops,pages)
                            if route["ready"][k] <= c <= route["first_read"][k]]
        if ticks is not None:
            part["observed"]["transport"] = dict(open=None if route["open"] is None else at(route["open"]),
                                                 aligned=None if route["aligned"] is None else at(route["aligned"]),
                                                 ready=ready, first_read=reads,
                                                 intervening_pages=crossings,
                                                 waits={k: reads[k]-ready[k] -
                                                        (route["first_read"][k]-route["ready"][k])
                                                        for k in reads})
    return min(margin)


def first_k_report(parts, stripes, ticks=None, arithmetic=None):
    """Use Compute slots inside moved work, excluding physical page waits."""
    selected = [part for part in parts if "first_k" in part["transport"]]
    def at(t):
        return int(ticks[t]) if ticks is not None else t

    def overlap(lo, hi):
        if arithmetic is not None:
            return int((arithmetic[at(lo):at(hi-1)+1] > 0).sum())
        return len({c for seq in stripes.values() for t, _, n in seq
                    for c in range(max(t,lo), min(t+n,hi))})

    total = Counter()
    for part in selected:
        route = part["transport"]
        r = route["first_k"]
        lo, hi = r["start"],r["end"]
        check(at(hi-1)+1-at(lo) == hi-lo, "interrupted first-K preparation")
        up0, up1 = part["up"]["read"]
        counts = dict(compute=overlap(lo,hi), open=overlap(route["open"], route["open"]+660),
                      aligned=overlap(route["aligned"],route["aligned"]+660), up=overlap(up0,up1))
        total.update(counts)
        if ticks is None:
            r["compute_intersections"] = counts
        else:
            part["observed"]["transport"]["first_k"] = dict(
                binding=r["binding"], start=at(lo), end=at(hi-1)+1, compute_intersections=counts)
    return dict(blocks=len(selected), compute_intersections=total)


def review(root, require_live, live_dir=None, validate_w1=False, require_paired=False):
    require_paired = paired_marker(root) or require_paired
    graph = json.loads((root/"graph_plan.json").read_bytes())
    pages, timeline, memory, cmd, runs, stripes, counts, columns, ii = schedule(root, graph)
    mapping, trains, compute = None, {}, {}
    ports = None
    routes, transposes = {}, {}
    if validate_w1 or require_paired:
        mapping, w1, trains, compute, writes, legs, fifos, ports, w2_writes, tiles = verify_w1(
            root, graph, pages, require_paired)
    aligned = mapping is not None and w1["aligned_weights"]
    local = policy_marker(root, "local_inputs")
    parts, source = blocks(graph, timeline, memory, cmd, mapping, aligned, local)
    if columns:
        check({p["product_command"] for p in parts} == columns, "NVX2 product coverage")
    if mapping is not None:
        for prev,nxt in zip(pages,pages[1:]):
            for unit in prev.get("carried_units", []):
                pending = max((t for t in tiles[prev["node"]] if t["unit_id"]==unit),
                              key=lambda t:t["cycle"])
                upcoming = [t for t in tiles[nxt["node"]] if t["unit_id"]==unit]
                if not upcoming:
                    check(pending["backend"]=="acc_out", "unmatched accumulator")
                    continue
                head = min(upcoming,key=lambda t:t["cycle"])
                a = pending["cycle"]+pending["compute_offset"]
                b = head["cycle"]+head["compute_offset"]
                check(pending["buffer"] != head["buffer"] and
                      a >= nxt["stop"] and b-a in (327,328) and
                      ((pending["backend"]=="acc_out" and head["backend"]=="store") or
                       (pending["backend"]=="acc_store" and head["backend"] in ("acc_store","acc_out")
                        and pending["accumulator_row"] == head["accumulator_row"])),
                      "resident panel was overwritten or misaligned")
    transfers = graph["linker_mem_transports"]
    estimate = dict(projections=project(stripes), frames=len(cmd), mem_issues=counts,
                    column_interval=ii if columns else None, column_frames=len(columns),
                    local_input_frames=sum(bool(p.get("local")) for p in parts),
                    min_source_read_margin=validate_sources(parts, pages),
                    linker_transfers=len(transfers), linker_vectors=sum(t["vectors"] for t in transfers),
                    vxm_before_stop=sum(p["vxm_before_stop"] for p in pages))
    result = dict(root=str(root), static=estimate, pages=pages, parts=parts, state="static_only")
    if mapping is not None:
        check_retention(parts, writes)
        launches_expected = scale_launches(tiles, aligned and not w1["independent_scales"])
        estimate["scale_runs"] = Counter(op for unit,op,t in launches_expected)
        if ports["split_results"]:
            estimate["nmx2_runs"] = verify_nmx2((root/"task0.ftlpu").read_bytes(),tiles,
                                                  launches_expected,ports)
        if all(p["gate_command"] == p["product_command"] for p in parts):
            routes, transposes = route_plan(parts, pages, timeline, legs, fifos, writes, graph, aligned, ii)
            estimate["min_transport_margin"] = transport_report(parts, pages)
            estimate["first_k"] = first_k_report(parts,stripes)
        estimate["w1"] = w1
        if "w2" in w1:
            estimate["w2"] = w1.pop("w2")
        estimate["result_routes"] = ports
        routes.update(w2_writes)
        if w1["layout"] == "same_hemisphere":
            for p in parts:
                up, gate = p["up"], p["gate"][-1]
                last = p["column"] == 44*320
                check(up["producer"] == gate["producer"] and
                      (up["side"] == gate["side"]) == (not last) and
                      gate["row"]-up["row"] == (0 if last else 320),
                      f"incorrect W1 output pairing at {p['column']}")
                dual = ports["split_results"] and not last
                check(up["slices"] == gate["slices"] and
                      (up["bank"] != gate["bank"]) == dual and
                      gate["write"][0]-up["write"][0] == (0 if dual or last else 320),
                      f"incorrect W1 bank or return timing at {p['column']}")
    live_dir = live_dir or (root if (root/"device-audit.json").is_file() else root/"live")
    live = Live(live_dir)
    if not live.available():
        check(not require_live, f"missing completed ICU export {root}")
        return result
    audit = json.loads((live_dir/"device-audit.json").read_bytes())
    check(digest((root/"task0.ftlpu").read_bytes()) == audit["image"], "different static image")
    if mapping is not None:
        if "logical_inputs" in audit:
            for field in ("raw_activation_sha256", "raw_weight_sha256"):
                check(w1[field] in audit["logical_inputs"].values(),
                      "logical input differs from run: "+field)
            if "w2" in estimate:
                check(estimate["w2"]["raw_weight_sha256"] in audit["logical_inputs"].values(),
                      "W2 logical input differs from run")
        with (root/"model.ftlpum").open("rb") as model:
            check(hashlib.file_digest(model, "sha256").hexdigest() == audit["package"],
                  "different model package")
        check([digest(Path(path).read_bytes()) for path in
               (root/"inputs.txt").read_text(encoding="utf-8").splitlines()] == audit["inputs"],
              "physical input hashes differ from run")
    ticks, measured, active, launches = capture(live, pages, cmd, runs, source, counts, trains, compute,
                                               routes, transposes, ports,
                                               launches_expected if ports else None, aligned, columns, ii)
    measured["runner"] = audit.get("runner")
    measured["exporter"] = audit.get("exporter")
    measured["target"] = audit.get("target")
    if "w2" in estimate:
        output = live.read("output0.bin")
        check(len(output) == 2*320*5376, "unexpected FFN output length")
        expanded = (np.frombuffer(output,"<u2").astype("<u4") << 16).tobytes()
        reference = audit["reference"]
        if isinstance(reference, dict):
            check(audit["status"] == "passed" and audit["native_mismatches"] == 0,
                  "device comparison with native W8 reference failed")
            expected = reference["reference"]["native_order_w8"]["sha256"]
            check(digest(expanded) == expected, "output differs from native W8 reference")
            check(reference["input"] == w1["raw_activation_sha256"] and
                  reference["reductions"] == {"ffn.w1":None, "ffn.w2":3840},
                  "native W8 input or reduction order differs")
            measured["checkpoint_subset"] = reference["subset"]
            measured["checkpoint_revision"] = reference["revision"]
            if w1["independent_scales"]:
                check(reference["independent"] == w1["raw_weight_sha256"] and
                      reference["w2"] == estimate["w2"]["raw_weight_sha256"],
                      "independent W8 weight provenance")
                measured["original_w1_sha256"] = reference["original"]
                measured["original_native_f32_sha256"] = reference["reference"]["original_w8"]["sha256"]
        else:
            check(audit["status"] == "bit_exact" and reference in (digest(output),digest(expanded)),
                  "output differs from run reference")
        measured["native_f32_sha256"] = digest(expanded)
    if "outputs" in audit:
        check(audit["outputs"] == [measured["output_sha256"]], "output metadata")
    if "pipeline" in audit:
        check(audit["pipeline"] == measured["pipeline_sha256"], "pipeline metadata")
    if live.z:
        live.z.close()
    measured["projections"] = project(stripes, ticks, active)
    measured_blocks(parts, ticks, launches)
    if transposes or aligned:
        measured["min_transport_margin"] = transport_report(parts, pages, ticks)
        measured["first_k"] = first_k_report(parts, stripes, ticks, active[0])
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
    changed = False
    if "w1" in a["static"] and "w1" in b["static"]:
        left, right = a["static"]["w1"], b["static"]["w1"]
        changed = left["independent_scales"] != right["independent_scales"]
        check(left["raw_activation_sha256"] == right["raw_activation_sha256"], "W1 activation changed")
        if changed:
            check("w2" in a["static"] and "w2" in b["static"],
                  "cross-quantization comparison requires both W2 tail checks")
            for field in ("up_full_codes_sha256", "up_full_scales_sha256"):
                check(left[field] == right[field], "unaffected W1 Up prefix changed: "+field)
        for field in ("raw_weight_sha256", "scales_f32_sha256"):
            if changed:
                check(left[field] != right[field], "expected requantized W1 "+field)
                check(a["static"]["w2"][field] == b["static"]["w2"][field], "W2 changed: "+field)
            else:
                check(left[field] == right[field], "W1 source changed: "+field)
    def serial(data, field):
        return {p["name"] for p in data["pages"] if p[field]}
    result = dict(reference=a["root"], candidate=b["root"], w1_quantization_changed=changed)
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
            if changed:
                check(old["target"] and old["target"] == new["target"] and
                      old["native_f32_sha256"] and new["native_f32_sha256"],
                      "cross-quantization comparison requires matching targets and separate references")
                for field in ("checkpoint_subset", "checkpoint_revision"):
                    check(old.get(field) and old[field] == new.get(field),
                          "different or missing BF16 source: "+field)
                legacy, split = (a,b) if b["static"]["w1"]["independent_scales"] else (b,a)
                check(split["observed"]["original_w1_sha256"] == legacy["static"]["w1"]["raw_weight_sha256"]
                      and split["observed"]["original_native_f32_sha256"] ==
                      legacy["observed"]["native_f32_sha256"], "legacy W8 comparison changed")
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
    parser.add_argument("--validate-w1", action="store_true")
    parser.add_argument("--require-paired", action="store_true")
    parser.add_argument("--require-split-results", action="store_true")
    parser.add_argument("--require-aligned-weights", action="store_true")
    parser.add_argument("--require-independent-scales", action="store_true")
    parser.add_argument("--require-ii1", action="store_true")
    parser.add_argument("--require-local-inputs", action="store_true")
    parser.add_argument("--require-same-runner", action="store_true")
    args = parser.parse_args()
    # An explicit run directory selects the matching export even if another
    # runner has already produced a sibling live/ for this static image.
    live_dirs = [root if (root/"device-audit.json").is_file() and
                 not (root/"graph_plan.json").is_file() else None for root in args.directories]
    args.directories = [path.parent if live else path
                        for path, live in zip(args.directories, live_dirs)]
    if args.require_ii1:
        check(policy_marker(args.directories[-1], "ii1"), "missing II1 policy")
    if args.require_local_inputs:
        check(policy_marker(args.directories[-1], "local_inputs"), "missing local-input policy")
    if args.require_aligned_weights:
        check(policy_marker(args.directories[-1],"aligned_weights"), "missing aligned weight policy")
    if args.require_independent_scales:
        check(policy_marker(args.directories[-1],"independent_scales"),
              "missing independent W1 scale policy")
    if args.require_split_results:
        check(policy_marker(args.directories[-1],"split_results"), "missing split result policy")
    check_weights = args.validate_w1 or args.require_paired or any(
        paired_marker(root) for root in args.directories)
    cases = [review(root, args.require_live or args.require_same_runner or live_dirs[i] is not None,
                    live_dirs[i],
                    validate_w1=check_weights,
                    require_paired=args.require_paired and i+1 == len(args.directories))
             for i, root in enumerate(args.directories)]
    if args.require_same_runner:
        check(len(cases) >= 2, "need a runner baseline")
        for field in ("runner", "exporter"):
            values = {case["observed"][field] for case in cases}
            check(len(values) == 1 and all(values), f"different or missing {field}")
    if args.require_aligned_weights or args.require_independent_scales:
        # Compare outputs bitwise within one quantization policy. A change in
        # W1 codebook requires each run to match its own native reference.
        outputs = {}
        for case in cases:
            if "observed" in case:
                key = case["static"]["w1"]["independent_scales"]
                out = case["observed"]["output_sha256"]
                check(outputs.setdefault(key,out) == out, "aligned-weight run differs from baseline")
    print(json.dumps(dict(
        conventions=dict(intervals="[start,end)", clocks="static logical or observed physical",
                         interleaved="intersection of compute spans, not simultaneous arithmetic",
                         shared_wait="wait in both spans, included once in segment totals by page owner",
                         ready="last MEM issue + 1 plus derived 19-cycle SL skew",
                         frame="arithmetic of the command (Gate/Product identical when fused)",
                         mem_issues="one byte-plane vector per issue, excludes C2C and sync",
                         source_read="first W1 read for staging, FIFO or a direct VXM operand",
                         serialized="runtime planned_start == C2C window end",
                         delta="candidate minus first case, matched by projection name"),
        cases=cases, comparisons=[compare(cases[0], c) for c in cases[1:]]), indent=2))


if __name__ == "__main__":
    main()
