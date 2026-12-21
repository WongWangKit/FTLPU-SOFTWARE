"""Read-only timeline audit for a complete H3 S320 W8 FFN on MAX FIFO.

python -B h3_vxm_column_overlap.py old/FFN t4/FFN [t5/FFN ...] [--require-live]
Add --validate-w1 to check W8 weights, scales and shared activation streams.
Use --require-paired to require same-side W1 pairing in the last directory.
The W1 pairing marker enables these checks automatically for comparisons.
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


def page_words(raw, blocks):
    """Identify a page by its content, including K padding and the partly live last word."""
    count = raw.shape[1]//320
    words = []
    for part in np.split(raw, count, axis=1):
        word = blocks.get(digest(part.tobytes()))
        check(word is not None, "W1 weight word differs from original KN data")
        words.append(word)
    return tuple(words)


def verify_pairing(groups, require_paired):
    standard = {tuple(range(i, min(i+4, 90))) for i in range(0, 90, 4)}
    paired = {(44, 89)} | {(i, i+1, 45+i, 46+i) for i in range(0, 44, 2)}
    check(len(groups) == 23 and (set(groups) == paired or
          (not require_paired and set(groups) == standard)), "invalid W1 physical pairing")
    if set(groups) == paired:
        check(groups[0] == (44, 89), "boundary word pair must precede full pages")
        return "same_hemisphere"
    return "contiguous"


def paired_marker(root):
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
    enabled = has("kernel.mlir", "ftlpu.experimental_vxm_pair_w1")
    check(has("plan.mlir", "ftlpu.plan.vxm_pair_w1") == enabled,
          "Kernel and Plan disagree on same-side W1 pairing")
    return enabled


def packed_pages(root, w1):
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
            if label in w1:
                expected_shape, expected_digest = w1[label]
                check(label not in seen and shape == expected_shape and size == shape[0]*shape[1]
                      and digest(fp.read(size)) == expected_digest, "bad packed W1 " + label)
                seen.add(label)
            else:
                fp.seek(size, 1)
    check(seen == set(w1), "missing W1 weight in package")


def route_meta(line):
    p = {k: s or int(n) for k, s, n in FIELDS.findall(line)}
    p["paired_w8_stripes"] = "true" if "paired_w8_stripes = true" in line else "false"
    p["slices"] = tuple(map(int, re.search(r"\bslices = \[([0-9, ]+)\]", line)[1].split(",")))
    return p


def verify_w1(root, graph, pages, require_paired):
    kernel = (root/"kernel.mlir").read_text(encoding="utf-8")
    logical = json.loads(re.search(r"ftlpu\.logical_inputs = (\[.*?\])", kernel)[1])
    x_bytes, w_bytes = (Path(path).read_bytes() for path in logical[:2])
    x = np.frombuffer(x_bytes, "<u2").reshape(320, 5376)
    w = np.frombuffer(w_bytes, "i1").reshape(5376, 28672)
    literals = re.search(r'logical_name = "ffn\.w1"[^\n]*rhs_block_scales = array<f32: ([^>]+)>',
                         kernel)[1]
    bits = np.fromstring(literals, dtype="<f4", sep=",").reshape(90, 17).view("<u4")
    rne = ((bits+0x7fff+((bits >> 16) & 1)) >> 16).astype("<u2")
    # Reference rows and columns are padded only at their original global boundary.
    blocks = {}
    for k, size in ((0, 1920), (1920, 1920), (3840, 1600)):
        blocks[k] = {}
        for word in range(90):
            ref = np.zeros((size, 320), "i1")
            part = w[k:k+size, 320*word:320*(word+1)]
            ref[:len(part), :part.shape[1]] = part
            blocks[k][digest(ref.tobytes())] = word
        check(len(blocks[k]) == 90, "ambiguous H3 W1 words")
    inputs = [Path(path) for path in (root/"inputs.txt").read_text(encoding="utf-8").splitlines()]
    path, = root.glob("*.schedule.mlir")
    stops = [p["stop"] for p in pages]
    bindings, tiles, reads = {}, defaultdict(list), Counter()
    writes, legs, fifos = defaultdict(list), defaultdict(list), {}
    with path.open(encoding="utf-8") as src:
        for line in src:
            if "ftlpu.schedule.binding " in line and 'access = "input"' in line and 'ffn.w1.' in line:
                p = route_meta(line)
                check(p["name"] not in bindings, "duplicate W1 binding")
                bindings[p["name"]] = p
            elif "ftlpu.schedule.native_w8_tile " in line:
                p = {k: s or int(n) for k, s, n in FIELDS.findall(line)}
                page = pages[bisect_right(stops, p["cycle"]+p["compute_offset"])-1]
                if page["segment"] == "w1":
                    p["scale_stream"] = int(re.search(r"parameter_streams = array<i32: (\d+)", line)[1])
                    p["bf16_output"] = "bf16_output = true" in line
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
        scales = np.fromfile(inputs[scale["index"]], dtype="<u2").reshape(len(words)*nk,320)
        check(np.all(scales == rne[list(words), k//320:k//320+nk].reshape(-1,1)),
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
                if final:
                    home, = graph["nodes"][node]["direct_output_layouts"]
                    for byte, sl in enumerate(home["slices"]):
                        # MAX native weight-stationary Compute -> MEM for this plane.
                        tick = at+106-sl//4
                        matches = [w for w in writes["EW"[side],sl,home["bank"]]
                                   if w["cycle"] == tick]
                        check(len(matches)==1 and matches[0]["opcode"]=="write" and
                              matches[0]["packed_stream"] == tile["result_stream"]+byte and
                              matches[0]["address"] == home["base_row"]+(slot//2)*320 and
                              matches[0]["repeat_count"] == 320 and matches[0]["address_stride"] == 1,
                              f"W1 word {words[slot]} MXM result routing")
                per_activation[side,block].append((unit, at, sr))
                for role,home,edge,stream,row,count in (
                    ("scale",scale,tile["cycle"],tile["scale_stream"],slot*nk+block,1),
                    ("activation",activation[k],at,sr,320*block,320)):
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
                final = index == 2 and block == nk-1
                check(sr0 == sr1 and b-a == (320 if final else 0),
                      f"{name} side {side} block {block} unexpected activation reuse")
                shared += not final
    check(not pending and len(package)==69 and len(compute)==1530, "W1 coverage")
    check(shared == 704 and Counter(trains.values()) == {"activation": 1652, "scale": 3060},
          "unexpected W1 read coverage")
    layout = verify_pairing(groups, require_paired)
    packed_pages(root, package)
    result = dict(layout=layout, groups=groups, weight_pages=len(package),
                  raw_weight_sha256=digest(w_bytes), raw_activation_sha256=digest(x_bytes),
                  scales_f32_sha256=digest(bits.tobytes()), scale_words=1530,
                  shared_activation_pairs=shared, compute_runs=len(compute),
                  read_macros=Counter(trains.values()))
    return mapping, result, trains, compute, writes, legs, fifos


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


def blocks(graph, timeline, memory, commands, mapping=None):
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
                            routes and n in (64, 192, 256)):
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


def capture(live, pages, starts, runs, selected, schedule_counts, trains, compute, routes, transposes):
    cmd = [int(r["accept_cycle"]) for r in rows(live.read(ICU+"vxm_program.csv"))]
    check(starts == cmd, "linked VXM command timing changed")
    exports, matched_tiles, backends = [], {}, {}
    for r in rows(live.read(ICU+"native_mxm_runs.csv")):
        if r["stream"] == "compute":
            check(r["interval"] == "1", "MXM spacing")
            exports.append(tuple(int(r[x]) for x in ("start", "unit", "count")))
            k = int(r["unit"]), int(r["start"])
            if k in compute:
                matched_tiles[k] = int(r["activation_stream"]), int(r["weight_q_stream"]), int(r["result_stream"])
        elif r["stream"] == "backend" and compute:
            k = int(r["unit"]), int(r["start"])-87
            if k in compute:
                check(k not in backends and r["count"] == "320" and r["interval"] == "1",
                      "unexpected W1 backend train")
                backends[k] = r["backend_op"].lower(), int(r["result_stream"])
    check(matched_tiles == {k: v[:3] for k,v in compute.items()}, "W1 physical stream mismatch")
    check(backends == {k: (v[3].replace("_",""), v[2]) for k,v in compute.items()},
          "W1 physical backend mismatch")
    check(runs == sorted(exports), "linked MXM Compute differs")
    actual, icu_counts = mem_icu(live, selected, trains, routes)
    sxm = {}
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
        measured["verified_w1_streams"] = len(matched_tiles)
    if transposes:
        measured["verified_gate_transposes"] = len(sxm)
        measured["verified_route_macros"] = len(routes)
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


def route_plan(parts, pages, timeline, legs, fifos, writes, graph):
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

    for part in parts:
        label = f"ffn.product.r0.c{part['column']}"
        align, side, input_sr, output_sr = sxm(label+".gate.r0.aligned")
        check(side == 0, f"{label} expected East alignment")
        ready = {"gate": 0, "up": 0}
        first = {}
        up_streams = []
        for byte in range(2):
            for idx, src in enumerate(part["gate"]):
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
            gate = local_write(align,side,0,output_sr+byte,"write_tap")
            remote = local_write(align,side,1,output_sr+byte,"write")
            ready["gate"] = max(ready["gate"],gate["cycle"]+339,remote["cycle"]+339)
            src = part["up"]
            origin = "EW".index(src["side"])
            sl = src["slices"][byte]
            sr, = (s for (h,op,s),entries in legs.items() if h==origin and op=="read" and
                   any(v["cycle"]==src["read"][0] and v["slice"]==sl and v["bank"]==src["bank"]
                       and v["address"]==src["row"] for v in entries))
            up_streams.append(sr)
            a = src["read"][0]+sl//4
            tap = select(origin,"write_tap",sr,lambda v: v["cycle"] == a-v["slice"]//4)
            far = select(1-origin,"write",sr^32,lambda v: v["cycle"] == a+2+v["slice"]//4)
            ready["up"] = max(ready["up"],tap["cycle"]+339,far["cycle"]+339)
            for kind, write, port in (("gate",gate,32), ("up",far if origin else tap,34)):
                v = select(0,"read",port+byte,lambda p:
                           p["cycle"]+p["slice"]//4 == part["product_command"]+35 and
                           (p["slice"],p["bank"],p["address"]) ==
                           (write["slice"],write["bank"],write["address"]),ii=8)
                first[kind] = min(first.get(kind,v["cycle"]),v["cycle"])
                no_clobber(write, v["cycle"]+319*8+1)
        for kind in ready:
            check(first[kind] >= ready[kind], f"{label} {kind} used before drain")
        name = part["gate"][-1]["reader"]
        t = opened[name,0][0]
        check(up_streams[1] == up_streams[0]+1, "Up multicast streams")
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
    check(len(transposes) == 91, "missing Gate transpose")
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
            part["observed"]["transport"] = dict(open=at(route["open"]), aligned=at(route["aligned"]),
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
    pages, timeline, memory, cmd, runs, stripes, counts = schedule(root, graph)
    mapping, trains, compute = None, {}, {}
    routes, transposes = {}, {}
    if validate_w1 or require_paired:
        mapping, w1, trains, compute, writes, legs, fifos = verify_w1(root, graph, pages, require_paired)
    parts, source = blocks(graph, timeline, memory, cmd, mapping)
    transfers = graph["linker_mem_transports"]
    estimate = dict(projections=project(stripes), frames=len(cmd), mem_issues=counts,
                    min_source_read_margin=validate_sources(parts, pages),
                    linker_transfers=len(transfers), linker_vectors=sum(t["vectors"] for t in transfers),
                    vxm_before_stop=sum(p["vxm_before_stop"] for p in pages))
    result = dict(root=str(root), static=estimate, pages=pages, parts=parts, state="static_only")
    if mapping is not None:
        check_retention(parts, writes)
        if all(p["gate_command"] == p["product_command"] for p in parts):
            routes, transposes = route_plan(parts, pages, timeline, legs, fifos, writes, graph)
            estimate["min_transport_margin"] = transport_report(parts, pages)
            estimate["first_k"] = first_k_report(parts,stripes)
        estimate["w1"] = w1
        if w1["layout"] == "same_hemisphere":
            for p in parts:
                up, gate = p["up"], p["gate"][-1]
                last = p["column"] == 44*320
                check(up["producer"] == gate["producer"] and
                      (up["side"] == gate["side"]) == (not last) and
                      gate["row"]-up["row"] == (0 if last else 320),
                      f"incorrect W1 output pairing at {p['column']}")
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
        with (root/"model.ftlpum").open("rb") as model:
            check(hashlib.file_digest(model, "sha256").hexdigest() == audit["package"],
                  "different model package")
        check([digest(Path(path).read_bytes()) for path in
               (root/"inputs.txt").read_text(encoding="utf-8").splitlines()] == audit["inputs"],
              "physical input hashes differ from run")
    ticks, measured, active, launches = capture(live, pages, cmd, runs, source, counts, trains, compute,
                                               routes, transposes)
    if "outputs" in audit:
        check(audit["outputs"] == [measured["output_sha256"]], "output metadata")
    if "pipeline" in audit:
        check(audit["pipeline"] == measured["pipeline_sha256"], "pipeline metadata")
    if live.z:
        live.z.close()
    measured["projections"] = project(stripes, ticks, active)
    measured_blocks(parts, ticks, launches)
    if transposes:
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
    if "w1" in a["static"] and "w1" in b["static"]:
        for field in ("raw_activation_sha256", "raw_weight_sha256", "scales_f32_sha256"):
            check(a["static"]["w1"][field] == b["static"]["w1"][field],
                  "W1 source changed: " + field)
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
    parser.add_argument("--validate-w1", action="store_true")
    parser.add_argument("--require-paired", action="store_true")
    args = parser.parse_args()
    check_weights = args.validate_w1 or args.require_paired or any(
        paired_marker(root) for root in args.directories)
    cases = [review(root, args.require_live,
                    validate_w1=check_weights,
                    require_paired=args.require_paired and i+1 == len(args.directories))
             for i, root in enumerate(args.directories)]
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
