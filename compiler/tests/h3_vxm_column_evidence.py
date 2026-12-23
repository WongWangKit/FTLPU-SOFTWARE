"""Read-only acceptance of one-invocation H3 S320 FFN column experiments.

Pass --candidate LIVE --reference REF [--baseline LIVE] [--hidden 3520
--intermediate 1536]. LIVE holds device-audit.json and either actual/
or runtime-evidence.zip. REF is native-order F32 or raw BF16. Evidence is
emitted as JSON on stdout. No compiler, host operator or simulator is run.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import zipfile

import numpy as np


def check(ok, diagnostic):
    if not ok:
        raise ValueError(diagnostic)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def csv_rows(data):
    return csv.DictReader(line for line in io.StringIO(data.decode("utf-8-sig"))
                          if line.strip() and not line.startswith("#"))


ICU = "task0/runtime_icu_programs/"
MXM = [f"MXM.{s}.Compute" for s in ("E0", "E1", "W0", "W1")]
VXM = [f"VXM.C{i}" for i in range(16)]
# The MAX 16-column gate/product path. Operand identities are ordered.
# sN = external BF16 pair, iN = exact FP32 literal, integer = producer.
CHAIN = {
    2: ("Negate", "s0", None), 3: ("Max", 2, "s0"),
    4: ("Multiply", 3, "i-0.5"), 5: ("Exp", 4, None),
    6: ("Multiply", 5, 5), 7: ("Add", 6, "i1"),
    8: ("Multiply", "s0", 6), 9: ("Max", 8, "s0"),
    11: ("Reciprocal", 7, None), 12: ("Multiply", 11, 7),
    13: ("Subtract", "i2", 12), 14: ("Multiply", 13, 11),
    15: ("Multiply", 9, 14), 0: ("Add", 15, "i0"),
    1: ("Multiply", 0, "s1"),
}
OP = dict(Add=1, Subtract=2, Multiply=3, Negate=4, Max=5, Exp=6, Reciprocal=6)


class Capture:
    def __init__(self, live):
        self.schedule = live / "decoder_layer.schedule.mlir"
        self.audit = json.loads((live / "device-audit.json").read_bytes())
        self.actual = live / "actual"
        archive = live / "runtime-evidence.zip"
        self.z = None if self.actual.is_dir() else zipfile.ZipFile(archive)
        self.files = self.z.namelist() if self.z else [
            f.relative_to(self.actual).as_posix() for f in self.actual.rglob("*.csv")]

    def read(self, name):
        return self.z.read(name) if self.z else (self.actual / name).read_bytes()


def policy_marker(path, option):
    root = path if (path/"kernel.mlir").is_file() else path.parent
    def marked(name, attr):
        if not (root/name).is_file():
            return False
        with (root/name).open(encoding="utf-8") as f:
            head = f.readline() if name == "plan.mlir" else f.read(8192)
        hits = re.findall(r"\b" + re.escape(attr) + r"\b\s*(.)", head)
        check(not hits or hits in ([","], ["}"]), f"invalid {attr} unit attribute")
        return bool(hits)
    enabled = marked("kernel.mlir", "ftlpu.experimental_vxm_"+option)
    check(enabled == marked("plan.mlir", "ftlpu.plan.vxm_"+option),
          f"Kernel/Plan {option} disagreement")
    return enabled


def column_interval(path):
    """Legacy exports default to II=8. II=1 must be explicit in both source and Plan."""
    return 1 if policy_marker(path, "ii1") else 8


def local_words(path, commands):
    """Map NVX2 PCs to full W1 words. The padded last pair still uses multicast."""
    if not policy_marker(path, "local_inputs"):
        return {}
    check(all(policy_marker(path, option) for option in
              ("pair_w1", "split_results", "aligned_weights", "ii1")),
          "local inputs require aligned split W1 and II1")
    root = path if (path/"graph_plan.json").is_file() else path.parent
    graph = json.loads((root/"graph_plan.json").read_bytes())
    words = {}
    for node in graph["nodes"]:
        m = re.fullmatch(r"ffn\.product\.r0\.c(\d+)\.product", node["name"])
        if not m:
            continue
        c = int(m[1])
        pc, = (int(r["pc"]) for r in commands if r.get("isa") == "NVX2"
               and node["nominal_start"] == int(r["accept_cycle"]))
        check(not c%320 and pc not in words, "unaligned or duplicate column word")
        words[pc] = c//320
    check(len(words) == 45 and set(words.values()) == set(range(45)), "W1 local word coverage")
    return {pc:w for pc,w in words.items() if w < 44}


def reduction_packet(cols, cmd, pos):
    start, rows, mask = (int(cmd[k]) for k in ("accept_cycle","repeat","active_mask"))
    check(mask in (15,255) and set(cols)==set(range(mask.bit_count()))
          and cmd["interval"]=="1" and cmd["flags"]=="6", "page sum shape")
    packet = [start,2,rows,1,0,mask]
    issues, samples, results = {}, {}, {}
    for j, row in sorted(cols.items()):
        stage = j%4
        bypass = stage==3
        op = 0 if bypass else 1
        issue, pair = int(row["issue_offset"]), int(row["output_pair"])
        check(row["operation"]==("Bypass" if bypass else "Add") and int(row["op_code"])==op
              and int(row["first_column"])==0 and int(row["accept_cycle"])==start
              and int(row["result_offset"])==issue and int(row["interval"])==1
              and int(row["repeat"])==rows and int(row["latency"])==1
              and int(row["word_offset"])==pos+len(packet) and int(row["emit"])==bypass
              and row["output_format"]==("BF16" if bypass else "FP32")
              and (pair in (0,4) if bypass else pair==0), "page sum control")
        packet.append(op | int(bypass)*48 | pair<<6 | issue<<9)
        if bypass:
            check(pair not in results, "duplicate sum output")
            results[pair] = issue
        else:
            issues[j] = issue
        fields = 0
        for side in ("lhs","rhs"):
            index = int(row[side+"_index"])
            time = row[side+"_source_offset"]
            delay = int(row[side+"_delay"])
            if side=="lhs" and stage:
                kind, hops = "Column", 1
                check(index==j-1 and int(time)==issues[j-1], "page sum dependency")
            elif bypass:
                kind, hops = "None", 0
                check(not time and not index and not delay, "unexpected conversion operand")
            else:
                kind, hops = "Stream", 1
                arg = 0 if side=="lhs" else stage+1
                source = ((j//4) ^ (arg==2)) if mask==255 else int(arg==1)
                check(index==source*8+arg*2 and int(time)>=2, "page sum input")
                samples[index] = int(time)
            check(row[side+"_source"]==kind and row[side+"_format"]=="FP32"
                  and not int(row[side+"_bits"]) and int(row[side+"_hops"])==hops
                  and 0<=delay<=127 and (not time or int(time)+hops+delay==issue), "page sum edge")
            wire = ["None","Stream","Column"].index(kind) | index<<2
            if kind=="Stream":
                wire |= delay<<7
            fields |= wire << (14 if side=="rhs" else 0)
        packet.append(fields)
    return packet, dict(start=start, rows=rows, interval=1, samples=samples, issues=issues,
                        results=results, result=max(results.values()), mem_macros=[])


def columns(read, commands, intermediate, actual, expected_ii=8, direct=None, reductions=None):
    raw = read(ICU + "nvx2_0.imem.bin")
    check(len(raw) % 4 == 0 and len(raw) <= 4 * (3 + 25 * 4096), "VXM capacity")
    check(actual.count(raw) == 1, "VXM image not unique in linked program")
    table = defaultdict(dict)
    for row in csv_rows(read(ICU + "vxm_columns.csv")):
        pc, j = int(row["pc"]), int(row["column"])
        check(j not in table[pc], "duplicate physical column")
        table[pc][j] = row
    words = list(struct.unpack("<%dI" % (len(raw) // 4), raw))
    check(words[:3] == [0x3258564E, 1, len(commands)], "NVX2 header")
    pos, frames = 3, {}
    for pc, cmd in enumerate(commands):
        check(int(cmd["pc"]) == pc and int(cmd["word_offset"]) == pos and
              int(cmd["task_rows"]) == 1 and cmd["per_token"] == "0", "run header")
        size = int(cmd["word_count"])
        if cmd["isa"] == "NVX1":
            names = ["accept_cycle", "per_token", "global", "active_mask", "repeat",
                     "interval", "flags", "immediate_mask"]
            names += [f"Q{i}" for i in range(8)] + [f"immediate{i}" for i in range(8)]
            check(size == 25 and words[pos:pos+25] ==
                  [int(cmd[k]) for k in names + ["phase"]], f"legacy run {pc}")
            pos += 25
            continue
        start, count, ii, mask = [int(cmd[k]) for k in
                                  ("accept_cycle", "repeat", "interval", "active_mask")]
        cols = table[pc]
        if mask in (15,255) and cmd["isa"]=="NVX2" and reductions is not None:
            packet, reductions[pc] = reduction_packet(cols, cmd, pos)
            check(words[pos:pos+size]==packet, f"page sum binary PC {pc}")
            pos += size
            continue
        check(cmd["isa"] == "NVX2" and set(cols) == set(CHAIN) and
              count == 320 and ii == expected_ii and cmd["flags"] == "6" and
              mask == sum(1 << k for k in CHAIN), f"column run {pc}")
        packet = [start, 2, count, ii, 2, mask]
        local = direct is not None and pc in direct
        # W1 same-hemisphere packing puts the lower member of each pair
        # on East, and the higher one on West. The result port stays fixed.
        input_pair = 8*(direct[pc] % 2) if local else 0
        samples, issues = {}, {}
        for j, row in sorted(cols.items()):
            op, lhs, rhs = CHAIN[j]
            issue, result, latency = (int(row[x]) for x in
                                      ("issue_offset", "result_offset", "latency"))
            narrow = j in (0, 1)
            check(row["operation"] == op and int(row["op_code"]) == OP[op]
                  and int(row["emit"]) == (j == 1) and int(row["output_pair"]) == 0
                  and row["output_format"] == ("BF16" if narrow else "FP32")
                  and int(row["accept_cycle"]) == start and int(row["repeat"]) == count
                  and int(row["interval"]) == ii and int(row["first_column"]) == 2
                  and int(row["word_offset"]) == pos + len(packet), f"PC {pc} column {j}")
            check(latency == (8 if OP[op] == 6 else 2 if OP[op] == 3 else 1)
                  and issue >= 3 and result == issue + latency - 1, f"latency {pc}/{j}")
            issues[j] = issue
            packet.append(OP[op] | (int(narrow) << 4) | (int(j == 1) << 5) | (issue << 9))
            packed, literals = 0, []
            for k, (side, arg) in enumerate((("lhs", lhs), ("rhs", rhs))):
                kind, index, fmt, bits, hops, delay = "None", 0, "FP32", 0, 0, 0
                time = ""
                if isinstance(arg, int):
                    kind, index = "Column", arg
                    fmt = cols[arg]["output_format"]
                    time = cols[arg]["result_offset"]
                    hops = j - arg + (30 if j < arg else 0)
                    delay = issue - int(time) - hops
                elif arg and arg.startswith("s"):
                    kind, index, fmt, hops = "Stream", input_pair+int(arg[1:]), "BF16", 1
                    time = row[side + "_source_offset"]
                    check(int(time) >= 2 and samples.setdefault(index, int(time)) == int(time),
                          f"stream sample {pc}/{j}")
                    delay = issue - 1 - int(time)
                elif arg:
                    kind = "Immediate"
                    bits = struct.unpack("<I", struct.pack("<f", float(arg[1:])))[0]
                    literals.append(bits)
                expect = [kind, index, fmt, bits, time, hops, delay]
                fields = "source index format bits source_offset hops delay".split()
                check(0 <= delay <= 127 and [row[side+"_"+x] for x in fields] ==
                      list(map(str, expect)), f"operand {pc}/{j}/{side}")
                v = ["None", "Stream", "Column", "Immediate"].index(kind)
                v |= index << 2 | int(fmt == "BF16") << 6
                if kind == "Stream":
                    v |= delay << 7
                packed |= v << (14 * k)
            packet.extend([packed, *literals])
        check(size == len(packet) and words[pos:pos+size] == packet, f"NVX2 binary PC {pc}")
        check(samples == {input_pair:36,input_pair+1:36}, f"PC {pc} MAX operand sample")
        pos += size
        frames[pc] = dict(start=start, rows=count, interval=ii, samples=samples,
                          input_pair=input_pair, local=local,
                          issues=issues, result=int(cols[1]["result_offset"]))
    check(pos == len(words) and set(frames) | set(reductions or {}) == set(table) and
          len(frames) == (intermediate+319)//320, "column coverage")
    return frames, sha(raw)



def detail(text):
    return dict(re.findall(r"(\w+)=(\S+)", text))


def memory(capture, frames):
    """Trace both input operands, result and west-to-east mirror by queue PC."""
    if not frames:
        return {}
    files = re.compile(ICU + r"mem_([EW])_slice(\d+)_bank(\d+)\.icu\.csv")
    # (source side, direction, stream) determines the signed hop correction.
    routes = {}
    for byte in (0, 1):
        routes["E", "Read", f"W{byte}"] = ("gate", byte)
        routes["E", "Read", f"W{2+byte}"] = ("up", byte)
        if any(f["input_pair"] for f in frames.values()):
            routes["W", "Read", f"W{16+byte}"] = ("gate", byte)
            routes["W", "Read", f"W{18+byte}"] = ("up", byte)
        routes["W", "Write", f"E{byte}"] = ("result", byte)
        routes["W", "Read", f"W{20+byte}"] = ("mirror_read", byte)
        routes["E", "Write", f"E{20+byte}"] = ("mirror_write", byte)
    available = defaultdict(list)
    for name in capture.files:
        match = files.fullmatch(name)
        if not match:
            continue
        side, sl, bank = match.groups()
        sl, bank = int(sl), int(bank)
        for row in csv_rows(capture.read(name)):
            if row["phase"] != "execution":
                continue
            op = {"MEM_READ_MACRO": "Read", "MEM_WRITE_MACRO": "Write"}.get(row["opcode"])
            if not op:
                continue
            fields = detail(row["details"])
            stream = fields["stream"]
            path = routes.get((side, op, stream))
            if not path:
                continue
            offset = sl//4 + 1
            hop = {"gate": -offset, "up": -offset, "result": offset,
                   "mirror_read": 0, "mirror_write": 2*offset}[path[0]]
            key = (side, op, sl, bank, stream, int(fields["command_ordinal"]))
            available[path, side, int(row["start_cycle"]) - hop].append((key, row, fields))
    expected = {}
    for pc, frame in frames.items():
        start, n, ii = (frame[k] for k in ("start", "rows", "interval"))
        result = start + frame["result"]
        ready = result + (n-1)*ii + 21
        layout, macros = {}, []
        for tag in ("gate", "up", "result", "mirror_read", "mirror_write"):
            step = 1 if tag.startswith("mirror") else ii
            pair = frame["input_pair"]
            expected_side = ("W" if pair else "E") if tag in ("gate", "up") else (
                "E" if tag == "mirror_write" else "W")
            at = (start + frame["samples"][pair+int(tag == "up")] if tag in ("gate", "up")
                  else result if tag == "result" else ready)
            for b in (0, 1):
                items = available[(tag, b), expected_side, at]
                check(len(items) == 1, f"PC {pc} missing/ambiguous {tag} byte {b} at {at}")
                key, row, fields = items[0]
                side, op, sl, bank, stream, ordinal = key
                first, last, m, g, q, di, dj, issues = (int(row[k]) for k in
                    "start_cycle end_cycle count0 count1 count2 cycle_stride0 cycle_stride1 expanded_fu_issues".split())
                base, si, sj = (int(fields[k]) for k in
                                ("address_base", "induction_stride0", "induction_stride1"))
                check(m*g == n == issues and q == 1 and (m == 1 or di == step) and
                      (g == 1 or dj == m*step) and last == first+(n-1)*step
                      and fields["induction_target"] == "1", f"PC {pc} bad MEM train {key}")
                rows = [base+i*si+j*sj for j in range(g) for i in range(m)]
                check(0 <= sl-b < 43 and bank in (0, 1) and 0 <= min(rows)
                      and max(rows) < 2048 and len(set(rows)) == n, f"bad MEM rows {key}")
                if frame["local"] or tag not in ("gate", "up"):
                    check(rows == list(range(base, base+n)), f"bad MEM row progression {key}")
                address = (sl-b, bank, rows)
                check(layout.setdefault(tag, address) == address, f"byte-plane split {key}")
                if tag.startswith("mirror"):
                    check(address == layout["result"], f"mirror address mismatch {key}")
                if tag == "result":
                    ready = max(ready, last + 20 + 12)
                check(key not in expected, f"reused MEM PC {key}")
                expected[key] = np.arange(first, last+1, step)
                macros.append(dict(role=tag, byte=b, side=side, op=op, slice=sl, bank=bank,
                                   stream=stream, pc=ordinal, first=first, last=last,
                                   interval=step, count=n))
        if frame["local"]:
            gs, gb, gr = layout["gate"]
            us, ub, ur = layout["up"]
            check(gs == us and gb != ub and gr[0] == ur[0]+n and ii == 1,
                  f"PC {pc} unpaired direct W1 read")
        frame["mem_macros"] = macros
        frame["memory"] = {tag: dict(slice=sl, bank=bank, first=rows[0], last=rows[-1],
                                      rows_sha256=sha(np.asarray(rows, dtype="<u2").tobytes()))
                           for tag, (sl, bank, rows) in layout.items()}
    return expected



def concurrent_projection(capture, first):
    """Enumerate opposite-direction traffic at a sum/MXM overlap.

    Only linked compiler macros with the expected physical direction
    qualify. Each must also be present in the raw ICU and executed trace.
    """
    schedule = getattr(capture, "schedule", None)
    if not schedule or not schedule.is_file():
        return set()
    bound = max(int(r["start"]) + int(r["count"]) for r in
                csv_rows(capture.read(ICU + "native_mxm_runs.csv"))
                if r["stream"] == "compute")
    expected = set()
    if bound <= first:
        return expected
    with schedule.open() as src:
        for line in src:
            if "ftlpu.schedule.mem_transfer" not in line:
                continue
            x = {k: int(v) for k, v in re.findall(r"(\w+) = (\d+)", line)}
            t = x["cycle"]
            if t < first:
                continue
            sr = x["packed_stream"]
            op = "Read" if 'opcode = "read"' in line else "Write"
            if (op == "Read") != (sr < 32):
                continue
            check(x["group_count"] == x["wave_count"] == 1 and
                  ((op == "Read" and 24 <= sr < 32 and t < bound) or
                   ('opcode = "write"' in line and 40 <= sr < 48 and t < bound)),
                  "unrecognized concurrent projection")
            n = x["repeat_count"]
            key = ("EW"[x["hemisphere"]], op, x["slice"], x["bank"],
                   "EW"[sr // 32] + str(sr % 32), t, x["address"],
                   n, x["repeat_interval"], x["address_stride"] if n > 1 else 0)
            check(key not in expected, "duplicate projection macro")
            expected.add(key)
    return expected


def reduction_memory(capture, frames):
    """Check the complete tail at the linked MEM queues, including the short column."""
    if not frames:
        return {}
    first = min(f["start"] for f in frames.values())
    projection = concurrent_projection(capture, first)
    demand, expected, outputs = {}, {}, set()
    for pc, f in frames.items():
        def add(side, op, sr, offset):
            key = (side, op, sr, f["start"] + offset)
            check(key not in demand, "duplicate page sum stream")
            demand[key] = f["rows"]
        for index, when in f["samples"].items():
            for byte in range(4):
                add("W" if index>=8 else "E", "Read", f"W{2*index+byte}", when)
        for index, when in f["results"].items():
            for byte in range(2):
                add("W" if index<4 else "E", "Write", f"E{2*index+byte}", when)
    queues = re.compile(ICU + r"mem_([EW])_slice(\d+)_bank(\d+)\.icu\.csv")
    by_port = defaultdict(list)
    for file in capture.files:
        m = queues.fullmatch(file)
        if not m:
            continue
        side, sl, bank = m.groups()
        sl, bank = int(sl), int(bank)
        for row in csv_rows(capture.read(file)):
            if row["phase"]!="execution" or int(row["start_cycle"])<first:
                continue
            op = {"MEM_READ_MACRO":"Read","MEM_WRITE_MACRO":"Write"}[row["opcode"]]
            fields = detail(row["details"])
            start, end, n = (int(row[k]) for k in ("start_cycle","end_cycle","expanded_fu_issues"))
            step = int(row["cycle_stride0"])
            sr = fields["stream"]
            if (op == "Read") == sr.startswith("E"):
                macro = (side, op, sl, bank, sr, start, int(fields["address_base"]),
                         n, step, int(fields["induction_stride0"]) if n > 1 else 0)
                key = side, op, sl, bank, sr, int(fields["command_ordinal"])
                check(macro in projection and key not in expected and
                      n == int(row["count0"]) and step > 0 and
                      end == start + (n-1)*step and fields["induction_target"] == "1",
                      f"unmatched projection macro {macro}")
                projection.remove(macro)
                expected[key] = np.arange(start, end+1, step)
                continue
            check(end-start+1==n and int(row["count0"])==n and int(row["cycle_stride0"])==1
                  and fields["induction_target"]=="1" and fields["induction_stride0"]=="1",
                  "non-contiguous sum train")
            addr = int(fields["address_base"])
            check(0<=addr<=2048-n, "sum address overflow")
            sr = fields["stream"]
            port = side, op, sr
            ordinal = int(fields["command_ordinal"])
            key = side,op,sl,bank,sr,ordinal
            check(key not in expected, "duplicate sum queue PC")
            expected[key] = np.arange(start,end+1)
            normalized = start + (sl//4+1)*(1 if op=="Read" else -1)
            by_port[port].append((normalized,n))
            if op=="Write":
                for r in range(addr,addr+n):
                    a = (side,sl,bank,r)
                    check(a not in outputs, "output alias")
                    outputs.add(a)
    check(not projection, "missing concurrent MXM traffic in ICU")
    for spans in by_port.values():
        spans.sort()
    for (*port, tick), n in sorted(demand.items()):
        spans = by_port[tuple(port)]
        while n:
            check(spans and spans[0][0]==tick and spans[0][1]<=n, "missing sum SR or bad time")
            _, size = spans.pop(0)
            tick += size
            n -= size
    check(not any(by_port.values()) and len(outputs)==2*320*17, "page sum output coverage")
    return expected


def ranges(row):
    first, last, n, di, m, dj, skip = (int(row[k]) for k in
        "start end inner_count inner_interval outer_count outer_interval skip_first".split())
    check(0 <= first < last and n > 0 and m > 0 and 0 <= skip <= n, "bad interval")
    for j in range(m):
        for i in range(skip if j == 0 else 0, n):
            at = i*di + j*dj
            yield first+at, last+at


def pipeline(raw, frames, commands, runs, mem, begin, end):
    edges = ["VXM.Command", "VXM.Configure", "VXM.Execute", "VXM.Done"]
    active = {k: np.zeros(end, dtype=bool)
              for k in MXM + VXM + ["ICU.PageReadyWait", "VXM.Command"]}
    observed = {k: np.zeros(end, dtype=bool) for k in edges}
    ingress, diagnostic = begin, 0
    matched = defaultdict(list)
    for row in csv_rows(raw):
        name = row["resource"]
        if name in active or name in edges:
            for a, b in ranges(row):
                check(begin <= a < b <= end, f"{name} outside invocation")
                if name in active:
                    active[name][a:b] = True
                if name in edges and row["detail"].startswith("NVX2_"):
                    observed[name][a:b] = True
        elif name == "C2C.HostInput":
            ingress = min(ingress, int(row["start"]))
        elif name == "C2C.HostOutput":
            for a, b in ranges(row):
                check(a >= end, "early output download")
                diagnostic += b-a
        elif mem and name in ("MEM.E.Read", "MEM.W.Read", "MEM.E.Write", "MEM.W.Write"):
            fields = detail(row["detail"])
            if not all(k in fields for k in ("slice", "bank", "stream", "pc")):
                continue
            _, side, op = name.split(".")
            key = (side, op, int(fields["slice"]), int(fields["bank"]),
                   fields["stream"], int(fields["pc"]))
            if key in mem:
                for a, b in ranges(row):
                    matched[key].extend(range(a, b))
    matrix, vector = (sum(active[k].astype("i2") for k in names) for names in (MXM, VXM))
    wait = active["ICU.PageReadyWait"] & (matrix == 0) & (vector == 0)
    net = (np.arange(end) >= begin) & ~wait
    ticks = np.flatnonzero(net)
    for key, times in mem.items():
        check(np.array_equal(ticks[times], sorted(matched[key])), f"MEM trace mismatch {key}")
    issued = np.zeros((4, ticks.size), dtype="i2")
    for r in runs:
        t, unit, count, stride = (int(r[k]) for k in ("start", "unit", "count", "interval"))
        check(count > 0 and 0 <= unit < 4 and stride > 0 and
              0 <= t <= t+(count-1)*stride < ticks.size, "invalid MXM run")
        issued[unit, t:t+count*stride:stride] += 1
    for unit, k in enumerate(MXM):
        check(np.array_equal(issued[unit], active[k][net]), f"MXM trace mismatch {k}")
    starts = [int(r["accept_cycle"]) for r in commands]
    check(np.array_equal(starts, np.flatnonzero(active["VXM.Command"][net])),
          "VXM Command trace mismatch")
    expected = {k: np.zeros(end, dtype=bool) for k in edges}
    arithmetic = np.array([active[name][net] for name in VXM])
    for pc, f in frames.items():
        t, ii = f["start"], f["interval"]
        for macro in f["mem_macros"]:
            macro["physical_first"] = int(ticks[macro["first"]])
            macro["physical_last"] = int(ticks[macro["last"]])
        shifts = np.arange(f["rows"])*ii
        done = int(t+f["result"]+shifts[-1])
        check((starts[pc+1] if pc+1 < len(starts) else ticks.size) >= done+21,
              f"PC {pc} superlane drain")
        for key, times in zip(edges, (t, t+1, t+2+shifts, done)):
            expected[key][ticks[times]] = True
        mask = np.zeros((16, done+1-t), dtype=bool)
        for j, offset in f["issues"].items():
            mask[j, offset+shifts] = True
        check(np.array_equal(mask, arithmetic[:, t:done+1]), f"PC {pc} column activity")
        f["sl0_done"] = int(ticks[done])
        f["physical_start"] = int(ticks[t])
        f["mxm_overlap"] = int(np.count_nonzero((matrix[ticks[t:done+1]] > 0) & mask.any(axis=0)))
    for key in edges:
        check(np.array_equal(observed[key], expected[key]), f"column edge mismatch {key}")
    return ingress, diagnostic, net, matrix, vector



def metrics(path, reference, hidden, intermediate, require_columns):
    capture = Capture(path)
    audit, read = capture.audit, capture.read
    timing, hw = audit.get("timing"), audit.get("utilization")
    check(audit["status"] in ("passed", "bit_exact") and not audit["persistent_state"]
          and len(audit["tasks"]) == 1,
          "expected completed stateless FFN")
    raw = read("runtime.pipeline.csv")
    check(sha(raw) == audit["pipeline"], "trace metadata")
    invocations = [row for row in csv_rows(raw) if row["resource"] == "Session.Invocation"]
    check(len(invocations) == 1 and detail(invocations[0]["detail"])["index"] == "0",
          "expected one device invocation")
    (begin, end), = ranges(invocations[0])
    completed, = re.findall(r"^completed task 0 (.*)$",
                            read("execution.log").decode("utf-8", errors="replace"), re.M)
    runtime = detail(completed)
    check(runtime["host_operations"] == runtime["device_copies"] == "0" and
          runtime["host_downloads"] == "1", "unexpected host activity")
    target = read("target_config.json")
    check(sha(target) == audit["target"], "target metadata")
    config = json.loads(target)
    topology = config["topology"]
    check(config["target"]["name"] == "ftlpu-max" and
          config["sxm"]["transpose_architecture"] == "fifo" and
          topology["tiles_per_slice"] == 20 and topology["lanes_per_tile"] == 16,
          "expected MAX hardware")
    output = read("output0.bin")
    if hidden is None:
        hidden = len(output)//640
    check(hidden > 0, "invalid hidden width")
    if intermediate is None:
        intermediate = audit["logical_macs_by_op"]["ffn.w2"]//(320*hidden)
    check(intermediate > 0, "invalid intermediate width")
    macs = 320 * hidden * intermediate
    check(audit["logical_macs_by_op"] == {"ffn.w1": 2*macs, "ffn.w2": macs},
          "unexpected FFN geometry")
    check(len(output) == 2*320*hidden and audit["outputs"] == [sha(output)], "output metadata")
    if len(reference) == len(output):
        check(output == reference, "BF16 mismatch")
    else:
        check(len(reference) == 2*len(output), "reference must be raw BF16 or FP32")
        values = np.frombuffer(output, "<u2").astype("<u4") << 16
        check(np.array_equal(values, np.frombuffer(reference, "<u4")), "native FP32 mismatch")
    if isinstance(audit.get("reference"), str):
        check(audit["reference"] == sha(reference), "reference hash")
    actual = read("task0/actual.runtime.ftlpu")
    mxm = read(ICU + "native_mxm_runs.csv")
    vxm = read(ICU + "vxm_program.csv")
    runs = [r for r in csv_rows(mxm) if r["stream"] == "compute"]
    commands = list(csv_rows(vxm))
    check(runs and commands, "missing execution programs")
    reductions = {}
    if require_columns or "isa" in commands[0]:
        frames, image = columns(read, commands, intermediate, actual, column_interval(path),
                                local_words(path, commands), reductions)
    else:
        frames, image = {}, None
    mem = memory(capture, frames)
    mem.update(reduction_memory(capture, reductions))
    ingress, diagnostic, net, matrix, vector = pipeline(raw, frames | reductions, commands, runs,
                                                       mem, begin, end)
    cold, pure_wait = begin-ingress, int(end-begin-net.sum())
    if timing:
        check(timing["invocations"] == [[begin, end]] and
              (cold, pure_wait, diagnostic) ==
              (timing["initial_ingress_cycles"], timing["idle_page_wait_cycles"],
               timing["diagnostic_readback_cycles"]), "runtime timing mismatch")
    result = dict(hidden=hidden, intermediate=intermediate, runtime=runtime,
                  invocation=[begin, end], ingress=cold, pure_wait=pure_wait,
                  runner=audit["runner"], exporter=audit["exporter"], target=sha(target),
                  kernel=audit.get("kernel"), package=audit["package"],
                  output_ready=end, diagnostic=diagnostic, output=sha(output),
                  compared_bf16=320*hidden, mismatches=0, commands=len(commands),
                  reductions=reductions, reduction_commands=len(reductions),
                  compute_runs=len(runs), frames=frames, column_count=len(frames),
                  local_input_frames=sum(f["local"] for f in frames.values()),
                  column_interval=column_interval(path) if frames else None,
                  column_slots=len(CHAIN)*320*len(frames), matched_mem_macros=len(mem),
                  matched_mem_issues=sum(map(len, mem.values())),
                  overlap=int(np.count_nonzero((matrix > 0) & (vector > 0) & net)),
                  column_overlap=sum(f["mxm_overlap"] for f in frames.values()),
                  pipeline=sha(raw), linked_image=sha(actual), mxm_sha256=sha(mxm),
                  vxm_sha256=sha(vxm), nvx2_sha256=image)
    for key, mask in (("input_to_output_ready", np.arange(end) >= ingress),
                      ("compute_window", net)):
        cycles = int(mask.sum())
        stats = dict(cycles=cycles, mxm_slot_cycles=int(matrix[mask].sum()),
                     vxm_slot_cycles=int(vector[mask].sum()))
        stats.update(mxm=stats["mxm_slot_cycles"]/(4*cycles),
                     vxm=stats["vxm_slot_cycles"]/(16*cycles),
                     effective_mac=3*macs/(4*320**2*cycles))
        if hw is not None:
            for field, value in stats.items():
                if field.endswith("_slot_cycles") and field not in hw[key]:
                    continue
                check(abs(value-hw[key][field]) < 1e-10, f"{key}.{field} mismatch")
        result[key] = stats
    if capture.z:
        capture.z.close()
    return audit, result


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--candidate", type=Path, required=True)
    args.add_argument("--baseline", type=Path)
    args.add_argument("--reference", type=Path, required=True)
    args.add_argument("--hidden", type=int, default=None)
    args.add_argument("--intermediate", type=int, default=None)
    args.add_argument("--require-ii1", action="store_true")
    args.add_argument("--require-local-inputs", action="store_true")
    args.add_argument("--require-same-runner", action="store_true")
    opts = args.parse_args()
    check(not opts.require_ii1 or column_interval(opts.candidate) == 1, "missing II1 policy")
    check(not opts.require_local_inputs or policy_marker(opts.candidate, "local_inputs"),
          "missing local-input policy")
    check(not opts.require_same_runner or opts.baseline, "need a runner baseline")
    ref = opts.reference.read_bytes()
    candidate, after = metrics(opts.candidate, ref, opts.hidden, opts.intermediate, True)
    report = dict(candidate=after, reference=sha(ref), sequence=320, mxm_units=4, vxm_columns=16)
    if opts.baseline:
        baseline, before = metrics(opts.baseline, ref, after["hidden"], after["intermediate"], False)
        if opts.require_same_runner:
            for k in ("runner", "exporter"):
                check(candidate.get(k) and candidate[k] == baseline.get(k), f"different or missing {k}")
        for k in ("target", "outputs", "persistent_state"):
            check(candidate[k] == baseline[k], f"baseline differs at {k}")
        if "logical_inputs" in candidate and "logical_inputs" in baseline:
            check(candidate["logical_inputs"] == baseline["logical_inputs"], "logical inputs differ")
        else:
            check((candidate.get("kernel") and candidate["kernel"] == baseline.get("kernel")) or candidate["inputs"] == baseline["inputs"],
                  "cannot establish common input provenance")
        report.update(baseline=before,
                      identical={k: candidate[k] == baseline[k]
                                 for k in ("inputs", "runner", "exporter")},
                      saved_cycles={k: before[k]["cycles"]-after[k]["cycles"]
                                    for k in ("input_to_output_ready", "compute_window")},
                      wait_delta=after["pure_wait"]-before["pure_wait"],
                      diagnostic_delta=after["diagnostic"]-before["diagnostic"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
