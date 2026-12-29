"""Audit the experimental one-edge PAGE_HOLD path on an unlinked MAX S320 task."""
from bisect import bisect_right
from collections import Counter, defaultdict
import json
import re
import struct


# MAX delay3 MEM macros need the ordinary 40 cycles of flight plus the
# differential skew of the last superlane.
DELAY3_DRAIN = 58


def require(ok, message):
    if not ok:
        raise ValueError("PAGE_HOLD " + message)


def fields(line):
    return {k: int(v) for k, v in re.findall(r"(\w+) = (-?\d+) : i64", line)}


def native_images(icu, rows, trace, frames):
    """Rebuild NMX2 queues from the runs, NVX2 packets from the source schedule."""
    streams = ("compute", "load", "parameter", "dequant", "backend")
    trains = defaultdict(list)
    for op in rows(icu/"native_mxm_runs.csv"):
        if not int(op.get("outer_index", 0)):
            trains[int(op["unit"])].append(op)
    require(set(trains) == set(range(4)), "missing NMX2 unit")
    images = []
    for u in range(4):
        ops = trains[u]
        output, weight = int(ops[0]["result_stream"]), 24+2*(u % 2)
        words = [0x32584d4e, 1, 0, u, output, weight, 28, 29, 16, 17, 18, len(ops)]
        for j, op in enumerate(ops):
            stream = streams.index(op["stream"])
            n, step, cmd = (int(op[k]) for k in ("count", "address_step", "command_word"))
            require(int(op["run"]) == j and int(op["interval"]) == 1 and n > 0
                    and int(op["result_stream"]) == output and int(op["weight_q_stream"]) == weight
                    and int(op["rows"]) == 1 and not int(op["task_weight_buffer"]) and not int(op["per_token"]),
                    "invalid NMX2 rows or streams")
            if op["stream"] == "backend":
                require(op["backend_op"] == ("DirectOut", "Store", "AccStore", "AccOut")[cmd & 3],
                        "incorrect Backend type")
            outer = int(op.get("outer_count", 1))
            words.extend((stream | (32 if n > 1 else 0) | (128 if step else 0) |
                          cmd << 8 | (outer > 1) << 31, int(op["start"])))
            if n > 1:
                words.append(n)
            if step:
                words.append(step & 0xffffffff)
            if outer > 1:
                stride = int(op["outer_address_step"])
                words.extend((outer | (stride != 0) << 30 | int(op["outer_buffer_toggle"]) << 31,
                              int(op["outer_interval"])))
                if stride:
                    words.append(stride & 0xffffffff)
        raw = struct.pack(f"<{len(words)}I", *words)
        require(raw == (icu/f"NMX2_{u}.bin").read_bytes(), "NMX2 export differs from raw runs")
        images.append(struct.pack("<III", 1, u, len(words))+raw)

    programs = list(rows(icu/"vxm_program.csv"))
    words = [0x3258564e, 1, len(programs)]
    require(programs and len(frames) == len(programs), "incomplete NVX2 frames")
    packets = {}
    for line in trace.splitlines():
        if "ftlpu.schedule.native_vxm_frames " not in line:
            continue
        m = fields(line)
        packet = re.search(r"ftlpu\.column_program = array<i32: ([-\d, ]+)>", line)
        require(m["frames"] == 1 and packet and m["cycle"] not in packets, "invalid NVX2 packet")
        body = [int(x) & 0xffffffff for x in packet[1].split(",")]
        require(body[:4] == [0x3258564e, 1, 1, 0], "missing native NVX2 header")
        packets[m["cycle"]] = body[4:]
    for j, op in enumerate(programs):
        at = int(op["accept_cycle"])
        require(int(op["pc"]) == j and op["isa"] == "NVX2" and at in packets
                and int(op["word_offset"]) == len(words) and len(packets[at])+1 == int(op["word_count"]),
                "unmatched NVX2 command")
        words.extend([at, *packets.pop(at)])
    raw = struct.pack(f"<{len(words)}I", *words)
    require(not packets and raw == (icu/"nvx2_0.imem.bin").read_bytes() == (icu/"NVX1_0.bin").read_bytes(),
            "NVX2 export differs from schedule")
    images.append(struct.pack("<III", 2, 0, len(words))+raw)
    return struct.pack("<I", len(images))+b"".join(images)


def queue_contract(blob, pos, icu, rows, limit, relocations):
    """Match all raw-macro queue owners and extents, including idle queues."""
    for n in range(178):
        kind, index = (0, n) if n < 176 else (5, n-176)
        require(pos+9 <= len(blob), "incomplete queue table")
        t, unit, mode, count = struct.unpack_from("<HHBI", blob, pos)
        pos += 9
        require((kind, index) == (t, unit), "missing or reordered queue")
        if kind == 0:
            side, sl, bank = "EW"[unit//88], (unit % 88)//2, unit % 2
            f = icu/f"mem_{side}_slice{sl:02}_bank{bank}.icu.csv"
        else:
            f = icu/f"sxm_transpose_{'EW'[unit]}.icu.csv"
        require(f.is_file(), "missing execution queue export")
        with f.open(encoding="utf8") as stream:
            header = dict(re.findall(r"^# (\w+)=(.*)$", stream.read(256), re.M))
        require(int(header["queue_index"]) == index and int(header["max_cycle"]) == limit
                and int(header["coarse_instructions"]) == count == sum(1 for _ in rows(f)),
                "mismatched execution queue counts")
        if not count:
            require(mode == 0, "unexpected empty queue encoding")
            continue
        require(mode == 3 and pos+10 <= len(blob), "expected complete packed macro queue")
        version, deltas, bits = struct.unpack_from("<BBQ", blob, pos)
        require(version == 1 and bits > 0, "invalid packed macro payload")
        pos += 10+8*deltas+(bits+7)//8
    require(pos+18*relocations == len(blob), "truncated task or unexpected queue suffix")


def source_contract(blob, program, trace, pages, native, transfers, release, limit, icu, rows):
    """Check v43's complete timeline, page uses and image table, before runtime linking."""
    require(blob[:12] == b"FTLPUB01"+struct.pack("<I", 43) and blob[20:31] == b"\x09\x00ftlpu-max"
            and len(blob) >= 411, "expected MAX FTLPUB01 v43")
    # BinaryProgram::hardware.visit emits 82 words for this experimental ABI.
    header = struct.unpack_from("<Q11I", blob, 31+82*4)
    last, queues, _, scales, addresses, events, floors, uses, streams, barriers, flags, transports = header
    require(last == limit and queues == 178 and uses == len(pages) == 64 and streams == 64
            and flags == 3 and not barriers and not transports and program["common_barrier_protocol"] is True
            and program["transport_overlap_protocol"] is True and not program["overlap_analysis_fallback"]
            and not program["compute_imem_segment_export"] and program["native_image_count"] == 5
            and program["weight_page_uses"] == uses, "incomplete source or unsupported barrier protocol")
    marks = re.findall(r'end = (\d+) : i64, name = "([^"]+)", start = (\d+) : i64', trace)
    raw = b"".join(struct.pack("<HHQQ", len(n.encode()), 0, int(lo), int(hi))+n.encode() for hi, n, lo in marks)
    pos = blob.find(raw)
    windows = [(int(lo), int(hi), n) for hi, n, lo in marks if n.startswith("c2c.window.")]
    require(len(marks) == events and windows == [(a, b, f"c2c.window.binding:{tag.split()[1]}.page:0")
                                               for a, b, tag in pages]
            and pos >= 411 and blob.count(raw) == 1, "timeline differs from task")
    pos += len(raw)+10*floors
    require(blob.count(native) == 1 and blob.find(native) >= pos+uses*36+streams*8,
            "incomplete native compute images")
    queue_contract(blob, blob.find(native)+len(native), icu, rows, limit, scales+addresses)
    leased = {}
    for j in range(uses):
        binding, page, bank, prefetch, ready, end, event, launch = struct.unpack_from("<IIHHQQII", blob, pos+36*j)
        require(binding not in leased and binding in transfers and prefetch == 1 and page == event == launch == 0
                and end == release[binding] and ready < end <= last
                and {x["bank"] for x in transfers[binding]} == {bank}
                and min(x.get("weight_ready_cycle", x["cycle"]) for x in transfers[binding]) == ready,
                "invalid runtime weight page use")
        leased[binding] = ready
    horizon = {}
    for lo, stop, label in pages:
        ident = int(label.split()[1])
        require(lo+1 == stop and ident in leased and stop <= leased[ident] < last, "missing or mixed frozen stop")
        horizon[stop] = max(horizon.get(stop, 0), leased.pop(ident))
    require(not leased, "unmatched weight lease")
    return horizon


def verify_weight_epoch(stop, next_stop, reads, release, shared):
    """Bind actual delay3 W8 reads to this stop before decoding the binary."""
    first = min(m["cycle"] for m in reads)
    require(stop <= first < release, "weight read outside frozen epoch")
    require(next_stop is None or release+DELAY3_DRAIN <= next_stop,
            "weight read crosses a frozen stop")
    if not shared:
        # A+B|C cannot silently carry A's common ready cycle onto C.
        require(all(m.get("weight_ready_cycle", first) == first for m in reads),
                "invalid independent weight ready cycle")


def verify_drain(at, end, stops, horizon, name):
    idx = bisect_right(stops, at)
    require(idx and (name == "SXM" or at > horizon[stops[idx-1]]), name+" admitted before common readiness")
    require(idx == len(stops) or end <= stops[idx], name+" crosses a frozen stop")


def verify_ports(trace, icu, stops, horizon, rows):
    """Match issued MEM macros and SXM to the source before checking flight."""
    scheduled, fifo = {}, Counter()
    tails = {(int(start), int(end)) for end, start in re.findall(
        r'end = (\d+) : i64, name = "(?:[qk]_norm\.unpack0\.features7040|joint\.b0\.value\.t0\.c7040)", start = (\d+) : i64',
        trace)}
    require(len(tails) == 3, "missing final Q/K/V FIFO words")
    for line in trace.splitlines():
        if "ftlpu.schedule.mem_transfer " in line:
            m = fields(line)
            op = re.search(r'opcode = "(\w+)"', line)[1].upper()
            key = (m["hemisphere"], m["slice"], m["bank"], m["cycle"])
            require(key not in scheduled and m["group_count"] == 1, "multiple MEM commands at one edge")
            scheduled[key] = ("MEM_"+op+"_MACRO", m["packed_stream"], m["address"],
                              m["repeat_count"], m["repeat_interval"], m["address_stride"],
                              m["wave_count"], m["wave_interval"], m["wave_address_stride"],
                              "delay3 = true" in line)
        elif "ftlpu.schedule.sxm " in line:
            m = fields(line)
            ports = {k: (int(x), int(y)) for k, x, y in
                     re.findall(r'(\w+)_streams = \[(\d+), (\d+)\]', line)}
            require('opcode = "transpose"' in line and set(ports) == {"source", "destination"}
                    and all(x+1 == y for x, y in ports.values()), "invalid source SXM")
            fifo[m["hemisphere"], m["cycle"], ports["source"][0], ports["destination"][0]] += 1
    paths = defaultdict(list)
    for f in icu.glob("mem_*.icu.csv"):
        side, sl, bank = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)\.icu\.csv", f.name).groups()
        u, sl, bank = "EW".index(side), int(sl), int(bank)
        prev = -1
        for r in rows(f):
            detail = dict(re.findall(r"(\w+)=([^\s]+)", r["details"]))
            at, end = int(r["start_cycle"]), int(r["end_cycle"])
            spec = scheduled.pop((u, sl, bank, at), None)
            require(r["phase"] == "execution" and spec and at > prev, "unmatched or overlapping MEM command")
            prev = end
            op, sr, addr, n, ii, dx, m, period, dy, delay = spec
            require((r["opcode"], detail["stream"], int(detail["address_base"])) ==
                    (op, "EW"[sr//32]+str(sr%32), addr) and int(r["count2"]) == 1 and
                    [int(r[k]) for k in ("count0", "count1", "expanded_fu_issues")] == [n, m, n*m] and
                    (n == 1 or (int(r["cycle_stride0"]), int(detail["induction_stride0"])) == (ii, dx)) and
                    (m == 1 or (int(r["cycle_stride1"]), int(detail["induction_stride1"])) == (period, dy)) and
                    end == at+(n-1)*ii+(m-1)*period, "MEM source or extent mismatch")
            j = bisect_right(stops, at)
            require(j > 0 and (j == len(stops) or end+1+(DELAY3_DRAIN if delay else 40) <= stops[j]),
                    "MEM did not drain before stop")
            if op == "MEM_READ_MACRO":
                if sr >= 32:
                    continue
                origin, shifted = u, at+12-sl//4
            elif sr >= 32:
                origin, shifted = u, at-12+sl//4
            else:
                origin, shifted = u ^ 1, at-14-sl//4
            for repeat in range(m):
                source = shifted+repeat*period
                paths[origin, sr % 32, op == "MEM_READ_MACRO"].append(
                    (source, source+(n-1)*ii+1, at+repeat*period, op, u, delay, ii))
    require(not scheduled, "missing MEM macros")
    for u, side in enumerate("EW"):
        available = 0
        for op in rows(icu/f"sxm_transpose_{side}.icu.csv"):
            at = int(op["start_cycle"])
            args = dict(re.findall(r"(\w+)=(\d+)", op["details"]))
            src, dst = int(args["source_stream_base"]), int(args["destination_stream_base"])
            require(op["phase"] == "execution" and op["opcode"] == "SXM_FIFO_TRANSPOSE"
                    and int(op["expanded_fu_issues"]) == 1 and int(args["output_offset"]) == 321
                    and available <= at and 0 <= src < 31 and 32 <= dst < 63 and fifo.pop((u, at, src, dst), 0) == 1,
                    "unmatched raw FIFO")
            available = at+320
            verify_drain(at, at+660+40, stops, horizon, "SXM")
            next_stop = bisect_right(stops, at)
            signatures = []
            for byte in range(2):
                for read, port, start in ((True, src, at), (False, dst-32, at+321)):
                    lanes = defaultdict(list)
                    for lo, hi, issue, kind, where, delay, stride in paths[u, port+byte, read]:
                        if hi <= start or lo >= start+320:
                            continue
                        require(not delay and (stride == 1 or hi == lo+1)
                                and start <= lo < hi <= start+320 and issue >= stops[next_stop-1]
                                and (next_stop == len(stops) or issue+hi-lo+19 <= stops[next_stop]),
                                "SXM MEM route spans a frozen stop")
                        lanes[where, kind].append((lo-start, hi-start))
                    widths = {}
                    for leg, runs in lanes.items():
                        edge = 0
                        for lo, hi in sorted(runs):
                            require(lo == edge, "non-contiguous SXM byte plane")
                            edge = hi
                        widths[leg] = edge
                    if read:
                        require(widths == {(u, "MEM_READ_MACRO"): 320}, "incomplete SXM input")
                    else:
                        require(len(set(widths.values())) == 1 and set(widths.values()) <= {128, 320}
                                and set(widths) in ({(u, "MEM_WRITE_MACRO")}, {(u ^ 1, "MEM_WRITE_MACRO")},
                                                    {(u, "MEM_WRITE_TAP_MACRO"), (u ^ 1, "MEM_WRITE_MACRO")}),
                                "incomplete SXM return")
                        signatures.append(widths)
            require(signatures[0] == signatures[1], "unequal SXM byte planes")
            if 128 in signatures[0].values():
                matches = [pair for pair in tails if pair[0] <= at and at+641 <= pair[1]]
                require(len(matches) == 1, "unexpected short SXM return")
                tails.remove(matches[0])
    require(not fifo and not tails, "missing SXM operation")


def audit_hold(root, icu, pages, trace, transfers, release, rows):
    tasks, = json.loads((root/"tasks.json").read_bytes())
    frames = {f["cycle"]: f["frame_interval"] for f in
              (fields(l) for l in trace.splitlines() if "ftlpu.schedule.native_vxm_frames " in l)}
    require(tasks["image"] == "task0.ftlpu" and tasks["added_launch_cycles"] == tasks["schedule_start"] == 0
            and tasks["vxm_commands"] == len(frames), "missing single native task")
    limit = int(re.search(r"# max_cycle=(\d+)", (icu/"sxm_transpose_E.icu.csv").read_text())[1])
    native = native_images(icu, rows, trace, frames)
    # The graph view maps role labels for FIFO checks. Compare binary
    # timeline names to the exact text that produced the task instead.
    raw_trace = (root / "decoder_layer.schedule.mlir").read_text(encoding="utf8")
    horizon = source_contract((root/tasks["image"]).read_bytes(), json.loads((icu/"program.json").read_bytes()),
                              raw_trace, pages, native, transfers, release, limit, icu, rows)
    stops = sorted(horizon)
    last = {}
    for op in rows(icu/"vxm_columns.csv"):
        at = int(op["accept_cycle"])
        tail = int(op["result_offset"])+(int(op["repeat"])-1)*int(op["interval"])
        last[at] = max(last.get(at, 0), tail)
    require(set(last) == set(frames), "missing NVX2 column results")
    for at, duration in frames.items():
        require(last[at]+20 <= duration, "NVX2 result outlives declared frame")
        verify_drain(at, at+duration+40, stops, horizon, "NVX2")
    verify_ports(trace, icu, stops, horizon, rows)
