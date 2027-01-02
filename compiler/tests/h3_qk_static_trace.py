"""Read the MAX S320 raw-macro exporter output. No placement or simulation."""
import csv
import json
import re
import sys
from functools import cache
from pathlib import Path

import numpy as np

from h3_receive_routes import operand_rows


# A CLI audit consumes one immutable export. Imported test helpers must
# still be able to change an input or inject a corrupt table between calls.
snapshot = cache if __name__ == "__main__" else lambda fn: fn


def attention_roles(plan):
    """Identify the physical attention families from Plan SSA edges, in audit space only.

    QK is emitted as K @ Q.T on this path. The score operands, not the
    textual order of the projections, distinguish the two rotary chains.
    Nested tile Plans restart their own SSA numbering.
    """
    from collections import defaultdict

    header = plan.partition("\n")[0]
    if not all(f"ftlpu.plan.{key}" in header for key in ("column_qk", "column_flash")):
        return {}
    producers = {}
    upstream = defaultdict(set)
    projections = set()
    pairs = {}
    for line in plan.splitlines()[1:]:
        if line.startswith('  %') and '"ftlpu.plan.buffer"' in line:
            m = re.match(r'  %(\d+) = .*?producer = "([^"]+)"', line)
            if not m or m[1] in producers:
                raise ValueError("invalid top-level attention buffer")
            producers[m[1]] = m[2]
            if re.search(r'\.columns\d+\.kpage\d+\.page\d+$', m[2]):
                projections.add(m[2].split(".", 1)[0])
        elif line.startswith('  "ftlpu.plan.handoff"'):
            m = re.match(r'  "ftlpu.plan.handoff"\(%(\d+)\) <\{consumer = "([^"]+)", input = (\d+)', line)
            if not m or m[1] not in producers:
                raise ValueError("unresolved top-level attention handoff")
            source = producers[m[1]]
            src, dst = (s.split(".", 1)[0] for s in (source, m[2]))
            arg = int(m[3])
            if src != dst and src != "input":
                upstream[dst, arg].add(src)
            score = re.fullmatch(r'([^.]+)\.b0\.h(\d+)\.q0\.qk0', m[2])
            if score:
                head = int(score[2])
                if ((head, arg) in pairs or
                        source != f"{src}.t0.h{head}.token_major"):
                    raise ValueError("ambiguous or cross-head rotary source")
                pairs[head, arg] = dst, src

    def unique(values):
        if len(values) != 1:
            raise ValueError("ambiguous attention region ownership")
        return next(iter(values))

    if set(pairs) != {(head, arg) for head in range(56) for arg in (0, 1)}:
        raise ValueError("incomplete S320 QK operand coverage")
    joint = unique({dst for dst, _ in pairs.values()})
    roles = {joint: "joint"}
    for arg, side in enumerate(("k", "q")):
        rotary = unique({pairs[h, arg][1] for h in range(56)})
        norm = unique(upstream[rotary, 0])
        weight = unique(upstream[norm, 0] & projections)
        roles.update({rotary: side + "_mm_rope", norm: side + "_norm", weight: "to_" + side})
    roles[unique(upstream[joint, 0] & projections)] = "to_v"
    roles[unique({p for p in projections if joint in upstream[p, 0]})] = "to_out"
    if len(roles) != 9 or len(projections) != 4 or any(
            name in roles.values() and name != role for name, role in roles.items()):
        raise ValueError("duplicate or conflicting attention roles")
    return {name: role for name, role in roles.items() if name != role}


@snapshot
def _labels(root):
    plan = root / "plan.mlir"
    if not plan.exists():
        return {}
    return attention_roles(plan.read_text(encoding="utf8"))


@snapshot
def graph_plan(root):
    graph = json.loads((root/"graph_plan.json").read_bytes())
    roles = _labels(root)
    if roles:
        for node in graph["nodes"]:
            prefix, dot, suffix = node["name"].partition(".")
            node["name"] = roles.get(prefix, prefix) + dot + suffix
    return graph


@snapshot
def text_file(path):
    # Match display labels against graph_plan(). Only the role prefix in
    # these label fields can change. Never pass this view to the compiler.
    text = path.read_text(encoding="utf8")
    roles = _labels(path.parent)
    if not roles:
        return text
    return re.sub(r'\b((?:name|consumer|producer) = ")([^".]+)\.',
                  lambda m: m[1] + roles.get(m[2], m[2]) + ".", text)


@snapshot
def _table(path):
    with path.open(encoding="utf-8-sig") as stream:
        return tuple(csv.DictReader(line for line in stream if not line.startswith("#")))


def rows(path):
    return iter(_table(path))


def runs(mask):
    changes = np.flatnonzero(np.diff(mask.astype(np.int8), prepend=0, append=0))
    return changes.reshape(-1, 2).tolist()


def verify_products(icu, columns, by_name, *, read=None):
    # Raw-macro addresses, buffer identity and preceding mirrored writes,
    # independent of the Plan's description of the same half-swap.
    from collections import defaultdict

    issued = defaultdict(list)
    stages, reads, writes = defaultdict(list), {}, {}
    for col in columns:
        stages[by_name[int(col["accept_cycle"])]].append(col)
    for path in icu.glob("mem_*.icu.csv"):
        side, sl, bank = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)\.icu\.csv", path.name).groups()
        sl = int(sl)
        for row in (read or rows)(path):
            detail = row["details"]
            port = re.search(r"stream=([EW]\d+)", detail)
            if not port or row["phase"] != "execution":
                continue
            a = int(row["start_cycle"])
            if side == "E" and "WRITE" in row["opcode"]:
                issued[sl, bank].append((a, int(row["end_cycle"])))
            key = (side, port[1], a + sl//4 + 1)
            if row["opcode"] == "MEM_READ_MACRO" and port[1].startswith("W"):
                target = reads
            elif row["opcode"] == "MEM_WRITE_MACRO" and port[1] in ("E8", "E9", "E0", "E1"):
                target = writes
                key = (side, port[1], a - sl//4 - 1)
            else:
                continue
            if int(row["expanded_fu_issues"]) not in (96, 128):
                continue
            if key in target:
                raise ValueError(f"non-unique SR macro {key}")
            target[key] = (sl, bank, int(re.search(r"address_base=(\d+)", detail)[1]), row)

    rotations = 0
    for name, ops in stages.items():
        if not name.endswith(".rotate"):
            continue
        rotations += 1
        match = re.fullmatch(r"([qk])_mm_rope\.t0\.h(\d+)\.rotate", name)
        norm = f"{match[1]}_norm.token{320*int(match[2])}.rows0.c0.scaled"
        scaled = stages[norm]
        expected = [("Multiply", "BF16"), ("Multiply", "BF16"),
                    ("Add", "BF16"), ("Bypass", "BF16")]
        if [(x["operation"], x["output_format"]) for x in ops] != expected or \
                [(x["operation"], x["output_format"]) for x in scaled] != [
                    ("Multiply", "FP32"), ("Multiply", "BF16"), ("Bypass", "BF16")]:
            raise ValueError("invalid rounding points")
        if any(x["repeat"] != "96" or x["interval"] != "1" for x in ops) or \
                any(x["repeat"] != "128" or x["interval"] != "1" for x in scaled):
            raise ValueError("invalid rotation or normalization geometry")
        if (ops[2]["lhs_index"], ops[2]["rhs_index"]) != ("0", "1") or \
                any(ops[2][arm+"_source"] != "Column" or ops[2][arm+"_format"] != "BF16"
                    for arm in ("lhs", "rhs")):
            raise ValueError("rotation bypasses a BF16 product")
        for i, side in enumerate("EW"):
            mul = ops[i]
            for j, arm in enumerate(("lhs", "rhs")):
                if (mul[arm+"_source"], mul[arm+"_index"], mul[arm+"_format"]) != (
                        "Stream", str(8*i+2*j), "BF16"):
                    raise ValueError("invalid multiplication input")
                arrival = int(mul["accept_cycle"])+int(mul[arm+"_source_offset"])
                for byte in range(2):
                    key = (side, "W"+str(16*i+4*j+byte), arrival)
                    sl, bank, addr, row = reads[key]
                    swap = i == 1 and j == 0
                    if (int(row["count0"]), int(row["count1"]), int(row["count2"]),
                            int(row["cycle_stride0"])) != (48 if swap else 96, 2 if swap else 1, 1, 1):
                        raise ValueError("invalid input macro")
                    if "induction_stride0=1 " not in row["details"] or swap and (
                            "induction_stride1=-48 " not in row["details"] or row["cycle_stride1"] != "48"):
                        raise ValueError("incorrect half-swap")
                    if j == 0:
                        out = scaled[2-i]
                        emitted = int(out["accept_cycle"])+int(out["result_offset"])
                        ws, wb, wa, wr = writes[side, "E"+str((8 if i == 0 else 0)+byte), emitted]
                        if (sl, bank, addr) != (ws, wb, wa+(48 if swap else 0)) or \
                                int(wr["end_cycle"]) >= int(row["start_cycle"]):
                            raise ValueError("rotation does not directly consume the normalized head")
    if rotations != 112 or len(stages) != 4*rotations:
        raise ValueError("expected four programs per Q/K head")
    # A split word may remain in the same staging pair from the square
    # reduction through scaling. Verify against the emitted writes, even
    # when neither consumer has a separate copy recorded by the linker.
    reuses = 0
    for prefix in ("q", "k"):
        for h in range(56):
            if (128*h) % 320 + 128 <= 320:
                continue
            name = f"{prefix}_norm.token{320*h}.rows0.c0"
            pair = [stages[name+"."+part][0] for part in ("partial", "scaled")]
            same = True
            for byte in range(2):
                timings = [int(op["accept_cycle"])+int(op["lhs_source_offset"]) for op in pair]
                old, new = [reads["E", "W"+str(byte), t] for t in timings]
                if old[:3] != new[:3]:
                    same = False
                    continue
                sl, bank, _ = old[:3]
                begin, end = [int(m[3]["start_cycle"]) for m in (old, new)]
                if any(start < end and last >= begin
                       for start, last in issued.get((sl, bank), ())):
                    same = False
            reuses += int(same)
    return reuses


def verify_projection_returns(icu, *, with_output_projection=False):
    """Reconstruct the MAX BF16 return on every unit and both byte planes."""
    from collections import Counter
    expected, actual = Counter(), Counter()
    for op in rows(icu / "native_mxm_runs.csv"):
        if op["backend_op"] != "AccOut":
            continue
        if with_output_projection and not (int(op["command_word"]) & 8192):
            # The FP32 O drain is checked against every public output address.
            continue
        side = "EW"[int(op["unit"]) // 2]
        # Backend follows Compute by 87 cycles. A write in group g
        # issues at Compute+106-g on this target.
        stamp = int(op["start"]) + 19
        if (op["count"], op["interval"]) != ("320", "1"):
            raise ValueError("unexpected projection return geometry")
        for byte in range(2):
            expected[side, int(op["result_stream"])-32+byte, stamp] += 1
    if not expected or any(n != 1 for n in expected.values()):
        raise ValueError("missing or aliased projection result stream")
    for file in icu.glob("mem_*.icu.csv"):
        side, sl, _ = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)\.icu\.csv", file.name).groups()
        for op in rows(file):
            if op["phase"] != "execution" or op["opcode"] != "MEM_WRITE_MACRO":
                continue
            sr = re.search(r"stream=W(\d+)", op["details"])
            if not sr:
                continue
            key = side, int(sr[1]), int(op["start_cycle"]) + int(sl)//4
            if key not in expected:
                continue
            if (op["count0"], op["count1"], op["count2"], op["cycle_stride0"]) != ("320", "1", "1", "1"):
                raise ValueError("partial result macro on a full projection")
            actual[key] += 1
    if actual != expected:
        raise ValueError("unmatched MXM result edge")


def verify_fifo_routes(icu, *, projection_pairs=False):
    """Check both byte planes through the MAX FIFO and its mirrored return."""
    from collections import Counter
    fifos = []
    for side in "EW":
        for op in rows(icu / f"sxm_transpose_{side}.icu.csv"):
            if op["opcode"] == "SXM_FIFO_TRANSPOSE":
                info = dict(re.findall(r"(\w+)=(\d+)", op["details"]))
                fifos.append((side, int(op["start_cycle"]), int(info["output_offset"]),
                              int(info["source_stream_base"]), int(info["destination_stream_base"])))
    selected = {}
    if projection_pairs:
        # A FIFO scheduled on this projection route may return one copy
        # if the bound DirectOut readers reside on only one hemisphere.
        spans = {name: (int(lo), int(hi)) for hi, name, lo in re.findall(
            r'end = (\d+) : i64, name = "([^"]+)", start = (\d+) : i64',
            text_file(icu.parent/"decoder_layer.schedule.mlir"))}
        for node in graph_plan(icu.parent)["nodes"]:
            if "fifo_consumer_hemisphere" not in node:
                continue
            side = {"east": "E", "west": "W"}[node["capture_hemisphere"]]
            lo, hi = spans[node["name"]]
            links = [(s, t) for s, t, d, _, _ in fifos if s == side and lo <= t and t+d+320 <= hi]
            if len(links) != 1 or links[0] in selected:
                raise ValueError("ambiguous single-side projection FIFO")
            selected[links[0]] = {"east": "E", "west": "W"}[node["fifo_consumer_hemisphere"]]
        projections = sum(x[3:] == (14, 46) for x in fifos)
        if not projections:
            raise ValueError("missing projection transposes")
        # Also inspect the entire physical path of every pruned FIFO,
        # including West captures and probability returns on other pairs.
        fifos = [x for x in fifos if x[3:] == (14, 46) or x[:2] in selected]
    elif len(fifos) != 2 * 2 * ((7168 + 319) // 320):
        raise ValueError("incomplete projected-head FIFO coverage")
    forward, reverse, terminals = Counter(), Counter(), Counter()
    src = {port + b for _, _, _, port, _ in fifos for b in range(2)}
    dst = {port % 32 + b for _, _, _, _, port in fifos for b in range(2)}
    for file in icu.glob("mem_*.icu.csv"):
        side, sl, _ = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)\.icu\.csv", file.name).groups()
        group = int(sl)//4
        for op in rows(file):
            port = re.search(r"stream=([EW])(\d+)", op["details"])
            if not port or op["phase"] != "execution":
                continue
            sr = int(port[2])
            if op["opcode"] == "MEM_READ_MACRO" and port[1] == "E" and sr in src:
                target, origin, shift = forward, side, 12-group
            elif "WRITE" in op["opcode"] and sr in dst:
                target = reverse
                origin = side if port[1] == "W" else ("E" if side == "W" else "W")
                shift = group-12 if origin == side else -14-group
            else:
                continue
            if op["count1"] != "1" or op["count2"] != "1":
                continue
            for i in range(int(op["count0"])):
                t = int(op["start_cycle"])+i*int(op["cycle_stride0"])+shift
                target[origin, sr, t] += 1
                if target is reverse and selected and op["opcode"] == "MEM_WRITE_MACRO":
                    terminals[origin, sr, t, side] += 1
    short = 0
    for side, at, delay, rd, wr in fifos:
        width = 320 if reverse[side, wr%32, at+delay+319] else 7168%320
        sink = selected.get((side, at))
        short += width != 320
        for byte in range(2):
            for beat in range(320):
                key = side, wr%32+byte, at+delay+beat
                if (forward[side, rd+byte, at+beat] != 1 or
                        reverse[key] != ((1 if sink else 2) if beat < width else 0) or
                        (sink and beat < width and terminals[(*key, sink)] != 1)):
                    raise ValueError(f"FIFO route mismatch at {side}/{at}/{byte}/{beat}")
    if projection_pairs:
        return projections
    if short != 2:
        raise ValueError("expected two cropped feature tiles")


def verify_exports(path, icu, graph):
    text = text_file(path/"decoder_layer.schedule.mlir")
    outputs = [x for x in text.splitlines() if 'access = "output"' in x and "output_pieces" in x]
    last = {}
    for f in icu.glob("mem_*.icu.csv"):
        side, sl, bank = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)\.icu\.csv", f.name).groups()
        for m in rows(f):
            if m["phase"] != "execution" or "WRITE" not in m["opcode"]:
                continue
            fields = dict(re.findall(r"(\w+)=(-?\d+)", m["details"]))
            if m["count2"] != "1":
                raise ValueError("unsupported store")
            for j in range(int(m["count1"])):
                for i in range(int(m["count0"])):
                    t = int(m["start_cycle"])+i*int(m["cycle_stride0"])+j*int(m["cycle_stride1"])
                    a = int(fields["address_base"])+i*int(fields["induction_stride0"])+j*int(fields["induction_stride1"])
                    key = (side, int(sl), int(bank), a)
                    last[key] = max(t, last.get(key, -1))
    used, ready = set(), []
    for index, output in enumerate(outputs):
        fields = re.findall(r"\{address_stride = (\d+) : i64, bank = (\d+) : i64, base_row = (\d+) : i64, "
                            r'hemisphere = "(\w+)", instruction_count = (\d+) : i64, kind = "(\w+)", '
                            r"slices = \[(\d+), (\d+)\], storage_shape = \[1, (\d+)\]\}", output)
        count, end = 0, -1
        for stride, bank, base, side, words, kind, lo, hi, length in fields:
            if index == 2:
                # V is the original [tokens, projected width] in row order.
                # Each N band holds two native E/W pairs in opposite banks.
                token, column = divmod(count, 7168)
                seg = graph["final_output_sources"][2]["segments"][token*6+column//1280]
                home = seg["layout"]
                group = (column%1280)//640
                expected = (home["base_row"]+token+320*group, home["bank"]^group, home["slices"],
                            "both" if column+320 < 7168 else "east", min(640, 7168-column))
                if (int(base), int(bank), [int(lo), int(hi)], side, int(length)) != expected or \
                        int(words) != 1 or seg["source_offset"] != 1280*token or \
                        seg["logical_offset"] != token*7168+(column//1280)*1280:
                    raise ValueError(f"incorrect V bank or tail at {token}/{column}")
            count += int(length)
            halves = "EW" if side == "both" else side[0].upper()
            if (kind == "fp16_hemisphere_pair_planar") != (len(halves) == 2):
                raise ValueError("invalid output piece")
            for j in range(int(words)):
                for h in halves:
                    for sl in (lo, hi):
                        key = (h, int(sl), int(bank), int(base)+j*int(stride))
                        if key in used:
                            raise ValueError(f"duplicate output address {key}")
                        used.add(key)
                        end = max(end, last[key])
        if count != 320*7168:
            raise ValueError(f"incomplete output {count}")
        ready.append(end+1)
    if len(ready) != len(graph['final_output_sources']):
        raise ValueError('missing physical output')
    return ready



def page_windows(text):
    return [[int(a), int(b), "binding " + tag] for b, tag, a in
            re.findall(r'end = (\d+) : i64, name = "c2c\.window\.binding:(\d+)\.page:\d+", start = (\d+) : i64', text)]


def page_guard():
    # Opt-in only. Never infer a shorter guard from the schedule being tested.
    return 1 if "--page-hold" in sys.argv[1:] else 99


def guard_cut(window):
    # A frozen page stops before the issue at C. The encoded edge [C-1,C)
    # is a marker; only a legacy guard reserves a quiet logical interval.
    return window[1] if page_guard() == 1 else window[0]


def page_epochs(pages, *, legacy_reference=False):
    """Keep binding identities distinct. Count each physical guard only once."""
    epochs, seen = [], set()
    width = 99 if legacy_reference else page_guard()
    for a, b, label in pages:
        if label in seen or a >= b:
            raise ValueError("duplicate page binding or empty guard")
        seen.add(label)
        if epochs and b == epochs[-1][1]:
            if a != epochs[-1][0] or b-a != width or epochs[-1][2].count(" + ") >= 2:
                raise ValueError("ambiguous shared page guard")
            epochs[-1][2] += " + " + label
        else:
            if epochs and a < epochs[-1][1]:
                raise ValueError("non-monotone weight page stops")
            epochs.append([a, b, label])
    if not epochs or any(b-a != width for a, b, _ in epochs):
        raise ValueError("unexpected or mixed MAX page guards")
    return epochs


def shared_groups(pages, geometry, *, legacy_reference=False):
    """Check co-residence before assigning a single NMX2 Load to a binding."""
    i = 0
    for a, b, label in page_epochs(pages, legacy_reference=legacy_reference):
        length = label.count(" + ")+1
        start, i = i, i+length
        if length == 1:
            continue
        if not geometry or len(geometry) != len(pages):
            raise ValueError("ambiguous shared weight load")
        if length == 3:
            group = geometry[start:i]
            family, col, _, _, units, first = group[0]
            tiles = [x[-1] for x in group]
            # Only the 6+6+5 W8 Q/K/V chain has room for two independent
            # row intervals on the same bank. O and partial chains cannot
            # acquire a third binding by duplicating a rendezvous time.
            if (family not in ("q", "k", "v") or units not in (3, 4)
                    or [x[:5] for x in group] != [(family, col, k, n, units)
                                                 for k, n in ((0, 6), (6, 6), (12, 5))]
                    or [x["bank"] for x in tiles] != [first["bank"], first["bank"] ^ 1, first["bank"]]
                    or [(x["base_row"], x["rows"]) for x in tiles] !=
                       [(1024, 480), (1024, 480), (1504, 400)]
                    or any(x["slices"] != list(range(20, 28)) or
                           x["release_before_node"] > first["consumer_node"] for x in tiles)
                    or b != a+(99 if legacy_reference else page_guard())):
                raise ValueError("invalid three-page projection rendezvous")
        yield i-1, range(start, i)


def narrow_opening(geometry):
    """Recognize the complete K-major order before accepting its single-unit page."""
    opening = (0, 1280, 2560, 5120)
    expected = [("out", col, k, n, 1 if col == 5120 else 4)
                for k, n in ((0, 12), (12, 11)) for col in opening]
    expected += [("out", 3840, 0, 12, 4), ("out", 3840, 12, 11, 4)]
    return [page[:5] for page in geometry if page[0] == "out"] == expected


def opening_reservation_end(graph, trace, icu, spans):
    """Reconstruct the first epoch, including a trailing context FIFO if present."""
    (start, end), (next_start, _) = spans
    tails = [(int(a), int(b), name) for b, name, a in re.findall(
        r'end = (\d+) : i64, name = "(joint\.b0\.output\.t0\.c\d+)", start = (\d+) : i64', trace)
        if start <= int(a) < next_start and int(b)+40 > end]
    if not tails:
        return end
    homes = {r["name"]: r for r in graph["memory_resource_allocations"]}
    nodes = {n["name"]: n for n in graph["nodes"]}
    issued = head_operands(icu)[3]
    for lo, hi, name in tails:
        captures = [(side, int(row["start_cycle"]), row["details"]) for side in "EW"
                    for row in rows(icu/f"sxm_transpose_{side}.icu.csv")
                    if row["opcode"] == "SXM_FIFO_TRANSPOSE" and lo <= int(row["start_cycle"]) < hi]
        node = nodes[name]
        home = homes[f"graph.{node['node']}:0"]
        if len(captures) != 1 or home["rows"] != 320 or node.get("fifo_consumer_hemisphere"):
            raise ValueError("invalid opening FIFO tail")
        side, at, details = captures[0]
        dst = int(re.search(r"destination_stream_base=(\d+)", details)[1])
        delay = int(re.search(r"output_offset=(\d+)", details)[1])
        verify_head_return(node, home, {"E", "W"}, issued, side, at, dst, delay)
        # End of the far-side write, including all twenty superlanes.
        drain = at+delay+14+max(home["slices"])//4+320+20
        if drain != hi or drain > next_start:
            raise ValueError("incorrect shared opening FIFO drain")
        end = max(end, drain+40)
    return end


def verify_opening_pair(graph, trace, icu, pages, geometry, right, ready):
    """Prove the two full K0 bands separately inside their physical all-of."""
    left = right-1
    if (left != next(j for j, t in enumerate(geometry) if t[0] == "out")
            or not narrow_opening(geometry) or right+1 >= len(pages)
            or pages[left][:2] != pages[right][:2]):
        raise ValueError("incorrect shared opening geometry")
    begin, stop = pages[left][:2]
    guard = guard_cut(pages[right+1])
    wave = [r for r in graph["physical_schedule"]["regions"]
            if r.get("role") == "output_accumulation_epoch"]
    spans = []
    for j in (left, right):
        tile = geometry[j][-1]
        if (tile["base_row"] != 1024 or tile["rows"] != 960 or
                tile["last_consumer_node"] != tile["consumer_node"] or
                tile["release_before_node"] > geometry[left][-1]["consumer_node"]):
            raise ValueError("invalid full opening lease")
        node = graph["nodes"][tile["consumer_node"]]
        name = re.escape(node["name"]+".linear_projection")
        marks = re.findall(r'end = (\d+) : i64, name = "'+name+r'", start = (\d+) : i64', trace)
        if len(marks) != 1:
            raise ValueError("missing shared opening projection")
        hi, lo = map(int, marks[0])
        if not stop <= lo < hi <= guard:
            raise ValueError("incorrect shared opening reservation")
        spans.append([lo, hi])
    reserved = [[spans[0][0], opening_reservation_end(graph, trace, icu, spans)],
                [spans[1][0], guard]]
    for j, interval in zip((left, right), reserved):
        owner = geometry[j][-1]["consumer_node"]
        if [[r["start"], r["end"]] for r in wave if r["node"] == owner] != [interval]:
            raise ValueError("incorrect shared opening reservation")
    if spans[0][0] != stop or not stop < spans[1][0] < spans[0][1] < spans[1][1]:
        raise ValueError("invalid shared opening timelines")
    for side in "EW":
        for op in rows(icu/f"sxm_transpose_{side}.icu.csv"):
            if op["opcode"] == "SXM_FIFO_TRANSPOSE":
                at = int(op["start_cycle"])
                delay = int(re.search(r"output_offset=(\d+)", op["details"])[1])
                if at <= ready and at+delay+320 > begin:
                    raise ValueError("SXM crosses shared opening guard")
    for col in rows(icu/"vxm_columns.csv"):
        at = int(col["accept_cycle"])
        last = at+int(col["issue_offset"])+(int(col["repeat"])-1)*int(col["interval"])
        if at <= ready and last >= begin:
            raise ValueError("NVX2 crosses shared opening guard")
    trains = [[] for _ in range(4)]
    for unit, page, ld, cp, be in physical_trains(icu, pages):
        t, c, end = int(ld["start"]), int(cp["start"]), int(be["start"])+int(be["count"])
        if page < left and end > begin:
            raise ValueError("panel carried into shared opening")
        if page not in (left, right):
            continue
        train = trains[unit]
        if be["backend_op"] == "DirectOut":
            if (page != right or len(train) != 24 or int(cp["count"]) != 128
                    or c < train[-1][1]+320 or end+40 > guard):
                raise ValueError("invalid PV in shared opening")
            continue
        idx = page-left
        lo, hi = spans[idx]
        acc = 320*idx
        k = len(train)-12*idx
        buf = ld["effective_weight_buffer"]
        if (not 0 <= k < 12 or not lo < t < c < end <= hi
                or (train and train[-1][2] == buf)
                or int(be["acc_base_row"]) != acc or be["backend_op"] != ("AccStore" if k else "Store")
                or int(be["command_word"]) != 4*acc+(2 if k else 1)):
            raise ValueError("incorrect shared opening W8 phase, buffer or ACC")
        train.append((t, c, buf))
    # OpeningPageIngress protects both buffers through Compute and
    # retains the stream flight and the two 19-edge superlane skews.
    margin = 40+2*19
    for train in trains:
        if len(train) != 24:
            raise ValueError("incomplete shared opening")
        prev, tail, first, second = train[10:14]
        if (first[0] < max(prev[1]+320, tail[0]+325)+margin
                or second[0] < tail[1]+320+margin or first[1] < tail[1]+320+87+40):
            raise ValueError("insufficient shared opening WS separation")
    return reserved


def qkv_page_patterns(pages, geometry):
    """Count physical stops per K chain, including unshared and mixed policies."""
    from collections import Counter, defaultdict
    from itertools import groupby

    groups = defaultdict(list)
    for (_, stop, _), (family, col, first, words, _, _) in zip(pages, geometry, strict=True):
        if family != "out":
            groups[family, col].append((first, words, stop))
    counts = Counter()
    for chain in groups.values():
        if [(k, n) for k, n, _ in chain] == [(0, 6), (6, 6), (12, 5)]:
            counts["+".join(str(len(list(part))) for _, part in
                            groupby(stop for _, _, stop in chain))] += 1
    return dict(counts)


def audit_shared_pages(root, icu, pages):
    """A shared C is an all-of rendezvous, never a collapsed weight load."""
    from collections import Counter, defaultdict
    epochs = page_epochs(pages)
    if len(epochs) == len(pages) and page_guard() == 99:
        return []
    hold = page_guard() == 1
    if hold:
        from h3_page_hold import audit_hold, verify_weight_epoch
    graph = graph_plan(root)
    geometry = projection_pages(graph, pages)
    tasks, = json.loads((root/"tasks.json").read_bytes())
    if (tasks["weight_page_uses"] != len(pages) or
            [x[-1]["consumer_node"] for x in geometry] !=
            sorted(p["consumer_node"] for p in graph["weight_page_placements"])):
        raise ValueError("reordered or missing shared page binding")
    trace = text_file(root/"decoder_layer.schedule.mlir")
    if [tuple(x) for x in pages] != [tuple(x) for x in page_windows(trace)]:
        raise ValueError("shared stops do not match the schedule")
    transfers = defaultdict(list)
    for line in trace.splitlines():
        if "ftlpu.schedule.mem_transfer {" in line and "weight_page =" in line:
            m = {k: int(v) for k, v in re.findall(r"(\w+) = (-?\d+) : i64", line)}
            if ('opcode = "read"' not in line or "runtime_prefetch = true" not in line or
                    (hold and "delay3 = true" not in line) or
                    m["weight_page"] or m["group_count"] != 1 or m["wave_count"] != 1 or
                    m["address_stride"] != 1):
                raise ValueError("invalid dynamic W8 read")
            transfers[m["address_binding"]].append(m)

    # Check each actual schedule stripe, including the binding field
    # absent from the MEM ICU. output_trains checks the independent ICU.
    actual, expected = Counter(), Counter()
    release = {}
    for binding, records in transfers.items():
        for m in records:
            actual[binding, m["hemisphere"], m["packed_stream"], m["slice"], m["bank"],
                   m["cycle"], m["address"], m["repeat_count"], m["repeat_interval"]] += 1
        release[binding] = max(m["cycle"]+(m["repeat_count"]-1)*m["repeat_interval"]+1
                               for m in records)
    local = Counter()
    for unit, page, ld, cp, be in physical_trains(icu, pages):
        if be["backend_op"] == "DirectOut":
            continue
        *_, units, tile = geometry[page]
        stride = 8 if units == 1 else 4
        for lane in range(stride):
            sl = tile["slices"][stride*(unit % 2)+lane]
            t = int(ld["start"])-(12-sl//4)+stride-1-lane
            expected[tile["binding"], unit//2, 24+2*(unit % 2), sl, tile["bank"],
                     t, tile["base_row"]+local[unit, page]*(320//stride), 320//stride, stride] += 1
        local[unit, page] += 1
    if actual != expected:
        raise ValueError("incorrect W8 binding, bank, address or time in shared schedule")
    raw = Counter()
    for (_, side, sr, *rest), count in expected.items():
        raw[("EW"[side], "E"+str(sr), *rest)] += count
    if raw != w8_stripes(icu):
        raise ValueError("wrong shared W8 bank, address or timing in ICU")

    accepts = [int(x["accept_cycle"]) for x in rows(icu/"vxm_program.csv")]
    proof = []
    previous = {}
    shared = dict(shared_groups(pages, geometry))
    joined = {j for members in shared.values() for j in members}
    next_stop = {a[1]: b[1] for a, b in zip(epochs, epochs[1:])}
    previous_stop = {}
    for i, (a, b, label) in enumerate(pages):
        family, _, _, _, _, tile = geometry[i]
        binding, bank = tile["binding"], tile["bank"]
        # A same-epoch revisit of one bank is allowed only after the
        # disjoint K0/K2 intervals were proved by shared_groups.
        if (bank not in (0, 1) or release[binding] <= b or
                (previous.get(bank, 0) > b and previous_stop.get(bank) != b) or a+page_guard() != b):
            raise ValueError("bad page guard or bank reused before release")
        previous[bank] = max(release[binding], previous.get(bank, 0))
        previous_stop[bank] = b
        if hold:
            verify_weight_epoch(b, next_stop.get(b), transfers[binding], release[binding], i in joined)
        if i not in shared:
            continue
        members = shared[i]
        prior = geometry[i-1][-1]
        opening = False
        same_band = family != "out" and geometry[i-1][:2] == geometry[i][:2]
        if family == "out" and "ftlpu.plan.grouped_output_pipeline" in text_file(root/"plan.mlir").splitlines()[0]:
            left, right = geometry[i-1][:5], geometry[i][:5]
            same_band = ((left[0] == "out" and left[2:] == (12, 11, 4)
                          and right == ("out", left[1]+1280, 12, 11, 4)) or
                         (i+1 == len(pages) and left == ("out", 5120, 0, 12, 1)
                          and right == ("out", 5120, 12, 11, 1)))
            if narrow_opening(geometry):
                # Closing full/full or full/tail, then the standalone
                # full-width band. Never merge the narrow opening here.
                opening = i == len(geometry)-9 and len(members) == 2
                same_band = opening or i in (len(geometry)-5, len(geometry)-3, len(geometry)-1)
        if (not same_band or prior["bank"] == bank or
                tile["release_before_node"] > prior["consumer_node"]):
            raise ValueError("unsupported shared projection pages or aliased bank")
        tiles = [geometry[j][-1] for j in members]
        ids = [x["binding"] for x in tiles]
        first = [min(x["cycle"] for x in transfers[q]) for q in ids]
        ready = min(first)
        if (ready < b or any(x >= y for x, y in zip(first, first[1:])) or
                any(x.get("weight_ready_cycle", x["cycle"]) != ready
                    for q in ids for x in transfers[q]) or
                any(b <= t <= ready for t in accepts)):
            raise ValueError("invalid shared weight ready cycle or NVX2 admission")
        proof.append(dict(guard=[a, b], bindings=ids, banks=[x["bank"] for x in tiles], ready=ready,
                          first_read=first, release=[release[q] for q in ids]))
        if opening:
            if any("weight_ready_cycle" not in r for q in ids for r in transfers[q]):
                raise ValueError("missing shared opening readiness")
            proof[-1]["opening_regions"] = verify_opening_pair(graph, trace, icu, pages, geometry, i, ready)
    if hold:
        audit_hold(root, icu, pages, trace, transfers, release, rows)
    return proof


def read_plan(path, icu, full=False, *, strict_columns=False):
    if page_guard() == 1 and not (full and strict_columns):
        raise ValueError("PAGE_HOLD requires --full-attention --strict-columns")
    graph = graph_plan(path)
    text = text_file(path/"decoder_layer.schedule.mlir")
    length = 1 + int(re.search(r"# max_cycle=(\d+)", (icu / "sxm_transpose_E.icu.csv").read_text())[1])
    mx = np.zeros((4, length), dtype=bool)
    vx = np.zeros((16, length), dtype=bool)
    sx = np.zeros((2, length), dtype=bool)
    mem = np.zeros((2, length), dtype=bool)
    pages = page_windows(text)
    tasks, = json.loads((path / "tasks.json").read_bytes())
    if len(pages) != tasks["weight_page_uses"]:
        raise ValueError("missing page windows")
    by_name, paired, dual, shared = {}, {}, [], {}
    if not full:
        by_name = {n["nominal_start"]: n["name"] for n in graph["nodes"] if "nominal_start" in n}
    else:
        import h3_strict_columns
        dual, shared = h3_strict_columns.dual_heads(graph["nodes"])
        replay = h3_strict_columns.replayed_exponents(shared)
        for node in graph["nodes"]:
            if "nominal_start" in node:
                key = node["nominal_start"]
                name = node["name"]
                if key in shared:
                    k, heads = shared[key]
                    if name not in {f"joint.b0.h{head}.q0.softmax.q0.{op}" for head in heads
                                    for op in ("scale+max", "exp+sum", "inverse", "prob")[k].split("+")}:
                        raise ValueError("unrelated issue in shared double-head frame")
                    by_name[key] = h3_strict_columns.dual_label(k, heads[0])
                    continue
                if name.endswith((".max", ".sum")) and ".softmax." in name and key in by_name:
                    by_name[key] += "+" + name.rsplit(".", 1)[1]
                else:
                    if key in by_name and name.endswith(".softmax.q0.scale"):
                        prior = by_name[key]
                        if (not prior.endswith(".softmax.q0.prob") or key in paired or
                                int(prior.split(".")[2][1:])+1 != int(name.split(".")[2][1:])):
                            raise ValueError("invalid interleaved head order")
                        paired[key] = prior
                    by_name[key] = name
    # A persistent WS panel may be loaded on one side of a stop and
    # consumed on the other. Match per-unit issue order, not time proximity.
    loads, computes = [[] for _ in mx], [[] for _ in mx]
    for x in rows(icu / "native_mxm_runs.csv"):
        if x["stream"] in ("load", "compute"):
            queue = loads if x["stream"] == "load" else computes
            queue[int(x["unit"])].append((int(x["start"]), x["effective_weight_buffer"]))
        if x["stream"] == "compute":
            u, a, count, ii = (int(x[k]) for k in ("unit", "start", "count", "interval"))
            ticks = a + np.arange(count)*ii
            if ii <= 0 or mx[u, ticks].any():
                raise ValueError("MXM issue collision")
            mx[u, ticks] = True
    programs = list(rows(icu / "vxm_program.csv"))
    if len(programs) != tasks["vxm_commands"] or not all(p["isa"] == "NVX2" for p in programs):
        raise ValueError("expected one all-NVX2 task")
    logical = operand_rows(icu, graph, rows)
    columns = list(logical(icu / "vxm_columns.csv"))
    fused_qk = not full and "ftlpu.plan.vxm_qk_products" in text_file(path/"plan.mlir")
    strict = None
    if strict_columns or any(int(c["op_code"]) >= 9 for c in columns):
        import h3_strict_columns
        if (path / tasks["image"]).read_bytes().count((icu / "nvx2_0.imem.bin").read_bytes()) != 1:
            raise ValueError("strict NVX2 image does not uniquely match the task")
        strict = h3_strict_columns.audit(icu, logical, programs, columns, by_name, shared)
    if dual and not strict:
        raise ValueError("double-head frames require strict NVX2")
    if fused_qk:
        reuses = verify_products(icu, columns, by_name, read=logical)
        verify_fifo_routes(icu)
        verify_projection_returns(icu)
    frame = [[] for _ in programs]
    shared_work = {at: [[] for _ in heads] for at, (_, heads) in shared.items()}
    probabilities = {}
    for x in columns:
        if x["operation"] == "Bypass":
            continue
        pc, col, a, delta, count, ii = (int(x[k]) for k in
            ("pc", "column", "accept_cycle", "issue_offset", "repeat", "interval"))
        if ii != 1 or int(programs[pc]["accept_cycle"]) != a or a not in by_name:
            raise ValueError("missing II=1 node")
        lo, hi = a+delta, a+delta+count
        if hi > length or vx[col, lo:hi].any():
            raise ValueError("column issue collision")
        vx[col, lo:hi] = True
        if a in shared:
            k, heads = shared[a]
            lane = h3_strict_columns.dual_lane(k, col, int(x["first_column"]), len(heads),
                                               replay=a in replay)
            shared_work[a][lane].append((lo, hi))
        elif a in paired and x["output_format"] == "BF16":
            if a in probabilities:
                raise ValueError("duplicate probability column")
            probabilities[a] = [lo, hi, paired[a]]
        else:
            frame[pc].append((lo, hi))
    transpose_count = 0
    for side, letter in enumerate("EW"):
        for x in rows(icu / f"sxm_transpose_{letter}.icu.csv"):
            if x["opcode"] == "SXM_FIFO_TRANSPOSE":
                t = int(x["start_cycle"])
                transpose_count += 1
                offset = int(re.search(r"output_offset=(\d+)", x["details"])[1])
                # Envelope through the last SL0 output, not device busy counters.
                sx[side, t:t+offset+320] = True
    for file in icu.glob("mem_*.icu.csv"):
        for x in rows(file):
            if x["phase"] != "execution" or not x["opcode"].startswith("MEM_"):
                continue
            a = int(x["start_cycle"])
            lane = int("WRITE" in x["opcode"])
            cnt = [int(x[f"count{i}"]) for i in range(3)]
            step = [int(x[f"cycle_stride{i}"]) for i in range(3)]
            if a + sum((n-1)*i for n, i in zip(cnt, step)) != int(x["end_cycle"]):
                raise ValueError("MEM macro end mismatch")
            for j in range(cnt[1]):
                for k in range(cnt[2]):
                    t = a + j*step[1] + k*step[2]
                    stride = max(1, step[0])
                    mem[lane, t:t+cnt[0]*stride:stride] = True
    m, v = mx.any(axis=0), vx.any(axis=0)
    intersection = m & v
    post = []
    for prog, times in zip(programs, frame):
        at = int(prog["accept_cycle"])
        kind = by_name[at]
        if at in shared:
            k, heads = shared[at]
            for head, work in zip(heads, shared_work[at]):
                if not work:
                    raise ValueError("missing physical double-head arithmetic")
                post.append([min(a for a, _ in work), max(b for _, b in work),
                             h3_strict_columns.dual_label(k, head)])
            continue
        if at in paired:
            if at not in probabilities or not times or not kind.endswith(".scale+max"):
                raise ValueError("incomplete interleaved softmax frame")
            post.append(probabilities[at])
        post.append([min(a for a, _ in times), max(b for _, b in times), kind])
    projections = [[n["nominal_start"], n["nominal_end"], n["name"]] for n in graph["nodes"]
                   if n["name"].startswith(("to_q.", "to_k.", "to_v.")) and "nominal_start" in n]
    count = len(graph["final_output_sources"])
    if full:
        output, = graph["final_output_sources"]
        if (output["shape"] != [320, 5376] or output["dtype"] != "f32" or
                sum(x["elements"] for x in output["segments"]) != 320*5376):
            raise ValueError("missing H3 S320 output projection")
        if len(projections) != 54 or len(pages) != 64:
            raise ValueError("unexpected QKV/O page count")
        projections.extend([n["nominal_start"], n["nominal_end"], n["name"]]
                           for n in graph["nodes"] if n["name"].startswith("to_out.")
                           and "nominal_start" in n)
        from collections import Counter
        softmax = [x for x in post if ".softmax." in x[2]]
        expected = ["scale", "max", "exp", "sum", "inverse", "prob"]
        folds = Counter()
        for head in range(56):
            label = f"joint.b0.h{head}.q0.softmax.q0."
            group = [x[2][len(label):] for x in softmax if x[2].startswith(label)]
            steps = [op for pair in group for op in pair.split("+")]
            if steps not in (expected, expected[:4]+["reciprocal"]+expected[4:]):
                raise ValueError(f"missing softmax stage at head {head}")
            folds.update(op for op in group if "+" in op)
        if len(post)-len(softmax) != 448:
            raise ValueError("incomplete NVX2 attention")
        products = [[int(a), int(b), name] for b, name, a in re.findall(
            r'end = (\d+) : i64, name = "(joint\.b0\.h\d+\.q0\.(?:qk0|pv))", start = (\d+) : i64', text)]
        if len({name for _, _, name in products}) != 112 or mx.sum() != 525568:
            raise ValueError("incomplete QK/PV or incorrect MXM work")
    elif count not in (2, 3) or any(sum(x["elements"] for x in o["segments"]) != 320*56*128
                                 for o in graph["final_output_sources"]):
        raise ValueError("expected full H3 S320 Q/K or Q/K/V")
    if not full and (len(projections) != count*18 or len(pages) != len(projections)):
        raise ValueError("unexpected projection coverage")
    epochs = page_epochs(pages)
    shared_pages = audit_shared_pages(path, icu, pages)
    stops = np.array([b for _, b, _ in epochs])
    carried = set()
    for ld, cp in zip(loads, computes):
        if len(ld) != len(cp):
            raise ValueError("unmatched WS panels")
        for (load, src), (compute, dst) in zip(sorted(ld), sorted(cp)):
            if src != dst or load >= compute:
                raise ValueError("WS panel buffer or phase mismatch")
            for stop in stops[(load < stops) & (stops <= compute)]:
                carried.add(int(stop))
    logical = count*320*5376*7168
    if full:
        logical = 4*320*5376*7168 + 2*56*320*320*128
    stats = dict(cycles=length, mxm=float(mx.mean()), vxm=float(vx.mean()),
                 effective_mac=logical/(4*320*320*length), mxm_slots=int(mx.sum()),
                 mxm_busy=int(m.sum()), vxm_busy=int(v.sum()), vxm_slots=int(vx.sum()),
                 uncovered_vxm=int((v & ~m).sum()), sxm_transposes=transpose_count,
                 sxm_envelope_with_mxm=int((sx.any(axis=0) & m).sum()),
                 carried_page_boundaries=len(carried),
                 overlap=int(intersection.sum()), frames=len(programs), pages=len(pages),
                 page_stops=len(epochs), shared_page_guards=shared_pages,
                 mxm_histogram=np.bincount(mx.sum(axis=0).astype(int), minlength=5).tolist(),
                 transports=len(graph["linker_mem_transports"]),
                 vectors=sum(x["vectors"] for x in graph["linker_mem_transports"]))
    if page_guard() == 1:
        stats["page_hold"] = True
        stats["held_accumulator_tails"] = sum(
            any(int(op["start"]) < stop < int(op["start"])+int(op["count"]) for stop in stops)
            for op in rows(icu/"native_mxm_runs.csv")
            if op["stream"] == "backend" and op["backend_op"] in ("Store", "AccStore"))
    if strict is not None:
        if strict["alu_slots"] != stats["vxm_slots"]:
            raise ValueError("incomplete strict ALU accounting")
        stats["strict_columns"] = strict
    if fused_qk:
        stats["split_head_reuses"] = reuses
        stats["last_output_store_exclusive"] = verify_exports(path, icu, graph)
        stats["last_compute_exclusive"] = int(np.flatnonzero(m)[-1]+1)
        stats["qk_store_tail"] = max(0, max(stats["last_output_store_exclusive"][:2])
                                     - stats["last_compute_exclusive"])
        if count == 3:
            start_v = next(a for a,b,name in projections if name.startswith("to_v."))
            stats["v_compute_with_post"] = int(intersection[start_v:].sum())
    tracks = {"投影页": projections, "分页保护": pages}
    tracks.update({"MXM "+u: runs(mx[i]) for i, u in enumerate(("E0", "E1", "W0", "W1"))})
    tracks.update({"VXM 算术": runs(v), "未覆盖算术": runs(v & ~m), "归一化": [x for x in post if "_norm." in x[-1]],
                   "RoPE": [x for x in post if "_rope." in x[-1]], "有效同拍": runs(intersection),
                   "SXM 东": runs(sx[0]), "SXM 西": runs(sx[1]), "MEM 读": runs(mem[0]), "MEM 写": runs(mem[1])})
    if full:
        tracks["Softmax"] = softmax
        stats["softmax_folds"] = dict(folds)
        stats["softmax_frames"] = len(softmax)-len(paired)-sum(len(h)-1 for _, h in shared.values())
        stats["paired_score_accepts"] = sorted(paired)
        if dual:
            stats["dual_softmax_heads"] = [list(p) for p in dual]
            stats["quad_probability_heads"] = [list(h) for k, h in shared.values() if k == 3 and len(h) == 4]
            stats["quad_max_heads"] = [list(h) for k, h in shared.values() if k == 0 and len(h) == 4]
        stats["unit_cycles"] = mx.sum(axis=1).tolist()
        stats["budget_70"] = int(mx.sum())*5//14
        stats["budget_80"] = int(mx.sum())*5//16
        stats["budget_85"] = int(mx.sum())*5//17
        stats["mxm_excess"] = length-stats["budget_80"]
        for suffix in ("qk0", "pv"):
            tracks[suffix.upper()] = [p for p in products if p[-1].endswith("."+suffix)]
        stats["stages"] = {}
        # These disjoint windows partition time. Work from several
        # stages can occupy the same window. Attribute it below by ICU.
        geometry = projection_pages(graph, pages)
        stats["qkv_page_patterns"] = qkv_page_patterns(pages, geometry)
        first_output = next(i for i, t in enumerate(geometry) if t[0] == "out")
        points = [0, min(x[0] for x in products), guard_cut(pages[first_output]), length]
        for name, a, b in zip(("prefix", "attention", "output"), points, points[1:]):
            stats["stages"][name] = dict(start=a, end=b, mxm_slots=int(mx[:, a:b].sum()),
                                         vxm_busy=int(v[a:b].sum()), overlap=int(intersection[a:b].sum()))
    tracks.update({"VXM C"+str(i): runs(t) for i,t in enumerate(vx) if t.any()})
    data = dict(stats=stats, tracks=tracks)
    if shared_pages or page_guard() == 1:
        output_trains(data, path, icu, graph)
    return data


def fixed_train_capacity(data, icu):
    """Conditional bound for this mapping. Keep W8 offsets relative to
    page release, E0 assignment and unbroken direct trains. Permit any
    direct train to change epoch. This is NOT a hardware throughput bound.
    """
    from bisect import bisect_right
    stats, pages = data["stats"], page_epochs(data["tracks"]["分页保护"])
    stops = [end for _, end, _ in pages]
    streams = [x for x in rows(icu/"native_mxm_runs.csv") if int(x["unit"]) == 0]
    tiles = sorted((int(x["start"]), int(x["count"]), x["activation_stream"])
                   for x in streams if x["stream"] == "compute")
    backend = sorted((int(x["start"]), int(x["count"]), x["backend_op"])
                     for x in streams if x["stream"] == "backend")
    loads = {int(x["start"]) for x in streams if x["stream"] == "dequant"
             and int(x["count"]) == 320 and int(x["interval"]) == 1}
    if not tiles or len(tiles) != len(backend) or any(
            int(x["interval"]) != 1 for x in streams if x["stream"] in ("compute", "backend")):
        return None
    latency = backend[0][0]-tiles[0][0]
    trains = [[] for _ in stops]
    tails = [latency] * len(stops)
    direct = []
    for (t, n, sr), (ret, count, op) in zip(tiles, backend):
        if count != n or ret-t != latency:
            return None
        i = bisect_right(stops, t)-1
        if op == "DirectOut":
            # The current BF16 train starts a fresh local load in this
            # epoch. Do not claim this floor if a retained panel is used.
            if sr != "24" or t-322 not in loads or t-322 < stops[i]:
                return None
            direct.append(n)
        elif sr == "30":
            trains[i].append((t-stops[i], t-stops[i]+n))
            # An internal accumulator update need not finish before a HOLD.
            # Never charge that backend interval twice in a capacity bound.
            if page_guard() == 1:
                tails[i] = 0 if op in ("Store", "AccStore") else latency
        else:
            return None
    if not direct or not all(trains):
        return None
    first = max(e[0][0] for e in trains)
    gap = max((v[0]-u[1] for e in trains for u, v in zip(e, e[1:])), default=0)
    if gap >= min(direct) or first >= 322 + min(direct):
        return None
    # Direct Compute cannot fit before the first W8 or in any inner
    # hole. After the last W8 each incurs at least its Compute length,
    # since the same backend offset applies to the final tile either way.
    ws = sum(e[-1][1] for e in trains)
    guards = sum(p[1]-guard_cut(p) for p in pages)
    floor = guard_cut(pages[0]) + guards + ws + sum(tails) + sum(direct)
    return dict(unit="E0", launch=guard_cut(pages[0]), guards=guards, w8_span=ws,
                latest_first_compute=first, max_inner_gap=gap, shortest_direct=min(direct),
                direct_slots=sum(direct), direct_load_lead=322, backend_offset=latency,
                floor=floor, ceiling=stats["mxm_slots"]/(4*floor))


def fixed_direct_capacity(data, icu):
    """Relax the current schedule while retaining per-unit and per-epoch
    work and W8 start offsets. Each direct BF16 panel uses a fresh 320-beat
    shared port in its hemisphere. Ignore all other MEM, VXM and SXM uses.
    This bound does not apply to a change in mapping or buffering.
    """
    from bisect import bisect_right
    stats, pages = data["stats"], data["tracks"]["分页保护"]
    epochs = page_epochs(pages)
    stops = [b for _, b, _ in epochs]
    fixed = [[[] for _ in range(4)] for _ in stops]
    releases = [0] * len(stops)
    direct = [[[] for _ in range(4)] for _ in stops]
    for unit, _, ld, cp, be in physical_trains(icu, pages):
        start, load = int(cp["start"]), int(ld["start"])
        i = bisect_right(stops, start) - 1
        n, t = int(cp["count"]), start - stops[i]
        if i < 0 or int(be["start"]) != start + 87:
            return None
        if be["backend_op"] == "DirectOut":
            if load < stops[i]:
                return None
            direct[i][unit].append((load - stops[i], n, start - load))
        else:
            fixed[i][unit].append((t, t + n))
            internal = page_guard() == 1 and be["backend_op"] in ("Store", "AccStore")
            releases[i] = max(releases[i], t+n+(0 if internal else 87))
    floor = guard_cut(epochs[0])
    report = []
    for i, (begin, stop, name) in enumerate(epochs):
        bound = releases[i]
        by_side = {}
        for side, label in ((0, "E"), (2, "W")):
            first, work = [], []
            for unit in (side, side+1):
                trains = direct[i][unit]
                if not trains:
                    continue
                # Allow the shortest job to occupy the first hole of
                # sufficient length, regardless of operand readiness.
                earliest = []
                for _, n, latency in trains:
                    pos = latency
                    for a, b in sorted(fixed[i][unit]):
                        if pos + n <= a:
                            break
                        pos = max(pos, b)
                    earliest.append(pos - latency)
                work.extend(trains)
                first.append(min(earliest))
            if not work:
                continue
            work.sort()
            if any(b[0] - a[0] < 320 for a, b in zip(work, work[1:])):
                return None
            # Some split panels need extra beats before Compute. Keep each
            # actual latency and bound spacing on the shared Load port.
            end = min(first) + 320*(len(work)-1) + min(n+d for _, n, d in work) + 87
            bound = max(bound, end)
            by_side[label] = dict(trains=len(work), earliest_load=min(first), floor=end)
        span = (guard_cut(epochs[i+1]) if i+1 < len(epochs) else stats["cycles"]) - stop
        if bound > span:
            raise ValueError("direct panel bound exceeds the physical schedule")
        report.append(dict(binding=name, begin=stop, cycles=span, floor=bound,
                           w8=releases[i], direct=by_side))
        floor += stop - guard_cut(epochs[i]) + bound
    return dict(floor=floor, ceiling=stats["mxm_slots"]/(4*floor),
                excess_85=max(0, floor-stats["budget_85"]), epochs=report)


def check_epoch_capacity(data, icu):
    """No simulated timing. A page stop partitions each physical issue queue.

    Even ideal scheduling inside a fixed epoch needs at least the largest
    of its four Compute counts and its busiest physical vector column.
    Ignore all launch, refill, backend, FIFO, memory and dependency costs.
    """
    from bisect import bisect_right
    stats = data["stats"]
    pages = page_epochs(data["tracks"]["分页保护"])
    stops = [end for _, end, _ in pages]
    loads = [[0] * 4 for _ in stops]
    columns = [dict() for _ in stops]

    def epoch(start, count, interval):
        idx = bisect_right(stops, start) - 1
        end = guard_cut(pages[idx+1]) if idx+1 < len(pages) else stats["cycles"]
        if idx < 0 or count < 1 or interval < 1 or start+(count-1)*interval >= end:
            raise ValueError("issue crossing page guard")
        return idx

    for op in rows(icu/"native_mxm_runs.csv"):
        if op["stream"] == "compute":
            n = int(op["count"])
            loads[epoch(int(op["start"]), n, int(op["interval"]))][int(op["unit"])] += n
    for op in rows(icu/"vxm_columns.csv"):
        if op["operation"] == "Bypass":
            continue
        n = int(op["repeat"])
        i = epoch(int(op["accept_cycle"])+int(op["issue_offset"]), n, int(op["interval"]))
        col = int(op["column"])
        columns[i][col] = columns[i].get(col, 0) + n
    if sum(map(sum, loads)) != stats["mxm_slots"] or sum(sum(c.values()) for c in columns) != stats["vxm_slots"]:
        raise ValueError("raw issue totals disagree with timeline")
    guards = sum(p[1]-guard_cut(p) for p in pages)
    peaks = [max(c.values(), default=0) for c in columns]
    minima = [max(max(m), v) for m, v in zip(loads, peaks)]
    floor = guards + sum(minima)
    stats["fixed_w8_train_capacity"] = fixed_train_capacity(data, icu)
    stats["fixed_epoch_capacity"] = dict(
        guards=guards, compute_critical=sum(map(max, loads)),
        extra_column_cycles=sum(minima)-sum(map(max, loads)),
        floor=floor, ceiling=stats["mxm_slots"]/(4*floor),
        cycles_to_reassign=max(0, floor-stats["budget_80"]),
        epochs=[dict(binding=name, compute=m, column_peak=v, minimum=t)
                for (_, _, name), m, v, t in zip(pages, loads, peaks, minima)])

    # Count the occupancy of each serial resource independently. A MAX
    # FIFO accepts a whole 320-row transpose even for a short logical head.
    # The NVX2 command owner is held until the last SL retires. Subtract
    # neither setup nor flush from an unchanged command. This is a bound
    # for this physical assignment only, not for different page packing.
    fifo = [[0, 0] for _ in pages]
    for side, letter in enumerate("EW"):
        ready = 0
        for op in rows(icu / f"sxm_transpose_{letter}.icu.csv"):
            if op["opcode"] != "SXM_FIFO_TRANSPOSE":
                continue
            start = int(op["start_cycle"])
            if start < ready or int(op["expanded_fu_issues"]) != 1:
                raise ValueError("invalid raw MAX FIFO spacing or multiplicity")
            ready = start + 320
            fifo[epoch(start, 320, 1)][side] += 320
    if sum(map(sum, fifo)) != stats["sxm_transposes"] * 320:
        raise ValueError("incomplete FIFO launch accounting")
    bodies = [0] * len(pages)
    occupied = [0] * len(pages)
    results = {}
    for op in rows(icu / "vxm_columns.csv"):
        key = (int(op["pc"]), int(op["accept_cycle"]))
        results[key] = max(results.get(key, 0), int(op["result_offset"]))
    ready = 0
    for op in rows(icu / "vxm_program.csv"):
        start = int(op["accept_cycle"])
        n = int(op["repeat"])
        interval = int(op["interval"])
        result = results.pop((int(op["pc"]), start), None)
        if result is None or n < 1 or interval < 1 or start < ready:
            raise ValueError("invalid MAX NVX2 command owner interval")
        duration = result + (n - 1) * interval + 20
        i = epoch(start, duration, 1)
        bodies[i] += n
        occupied[i] += duration
        ready = start + duration
    if results:
        raise ValueError("unaccounted MAX NVX2 columns")

    def stream_bound(ticks):
        floor = guards + sum(max(max(m), max(f), v) for m, f, v in zip(loads, fifo, ticks))
        if floor > stats["cycles"]:
            raise ValueError("stream bound exceeds exported duration")
        return dict(cycles=floor, ceiling=stats["mxm_slots"]/(4*floor),
                    excess=max(0, floor-stats["budget_80"]))

    stats["fixed_stream_capacity"] = dict(
        mxm_fifo=stream_bound([0] * len(pages)),
        mxm_fifo_vector_rows=stream_bound(bodies),
        mxm_fifo_vector_commands=stream_bound(occupied),
        epochs=[dict(binding=name, mxm_peak=max(m), fifo_east=f[0], fifo_west=f[1],
                     vector_rows=n, vector_cycles=duration)
                for (_, _, name), m, f, n, duration in zip(pages, loads, fifo, bodies, occupied)])


def check_softmax_wiring(ops, k, direct_feedback, single, mixed, from_west):
    """Validate physical NVX2 columns, including every internal data source."""
    import numpy as np

    def stream(index):
        return "Stream", index

    def immediate(value):
        return "Immediate", int(np.float32(value).view(np.uint32))

    # Integer operands below are column references. A feedback operand
    # must reference its own column, including when the other side was
    # removed or the entire score pipeline moved beside a probability.
    if k == 0:
        src = 2 if mixed else 0
        wiring = [(src, stream(4 if mixed else 0), immediate(1/np.sqrt(128.))),
                  (src+1, src, None)]
    elif k == 1:
        src = 6
        side = 8 if from_west else 0
        wiring = [(0, stream(side), stream(side+2)), (1, 0, immediate(.5)),
                  (5, 1, None), (6, 5, 5), (7, 6, None)]
    elif k == 2:
        wiring = [(3, stream(0), None), (4, 3, stream(0)), (5, 4, immediate(-1)),
                  (6, 5, immediate(2)), (7, 6, 3), (8, 7, None)]
    else:
        wiring = [(0, stream(0), stream(2)), (1, 0, None)]
    if k < 2:
        if not direct_feedback:
            wiring.append((src+2, src, immediate(1)))
            src += 2
        first = src+(2 if direct_feedback else 1)
        if not single:
            wiring.append((first, src, first))
        wiring.append((first+1, src, first+1))
    if (any(int(x["first_column"]) != 0 for x in ops) or
            [int(x["column"]) for x in ops] != [col for col, _, _ in wiring]):
        raise ValueError("invalid physical softmax columns")
    columns = {int(x["column"]): x for x in ops}
    for x, (col, lhs, rhs) in zip(ops, wiring):
        issue = int(x["issue_offset"])
        if int(x["result_offset"]) != issue+int(x["latency"])-1:
            raise ValueError("incorrect softmax result offset")
        for arg, source in (("lhs", lhs), ("rhs", rhs)):
            kind, index = (("Column", source) if isinstance(source, int)
                           else source or ("None", 0))
            if x[arg+"_source"] != kind:
                raise ValueError("incorrect softmax operand source")
            if kind == "None":
                continue
            if x[arg+"_format"] != (columns[index]["output_format"] if kind == "Column" else "FP32"):
                raise ValueError("incorrect softmax operand precision")
            if kind == "Immediate":
                if int(x[arg+"_bits"]) != index:
                    raise ValueError("incorrect softmax immediate")
                continue
            if int(x[arg+"_index"]) != index:
                raise ValueError("incorrect softmax operand index")
            if kind == "Column":
                origin = int(columns[index]["result_offset"])
                hops = col-index
            else:
                origin = int(ops[0]["issue_offset"])-1
                hops = 1
            delay = int(x[arg+"_delay"])
            if (int(x[arg+"_source_offset"]) != origin or int(x[arg+"_hops"]) != hops or
                    not 0 <= delay <= 127 or issue != origin+hops+delay):
                raise ValueError("incorrect softmax operand arrival")


def probability_fifo_sides(path):
    """Bind a probability FIFO to its exact producer and complete BF16 word."""
    plan = text_file(path/"plan.mlir")
    buffers = dict(re.findall(r'%(\d+) = "ftlpu.plan.buffer"[^\n]+?producer = "([^"]+)"', plan))
    sides = {}
    for line in plan.splitlines():
        if '"ftlpu.plan.handoff"' not in line or '.softmax.q0.token_major"' not in line:
            continue
        src = re.search(r'"ftlpu.plan.handoff"\(%(\d+)\).*?consumer = "(joint\.b0\.h(\d+)\.q0\.softmax\.q0)\.token_major", '
                        r'input = 0 : i64, kind = "direct_read", ports = \{contract = "read_fifo_(east|west)_words"\}', line)
        if (not src or buffers.get(src[1]) != src[2]+".prob" or int(src[3]) in sides or
                "elements = 102400 : i64" not in line or "runs = array<i64: 0, 0, 102400, 1>" not in line):
            raise ValueError("invalid probability FIFO handoff")
        sides[int(src[3])] = src[4][0].upper()
    if set(sides) != set(range(56)):
        raise ValueError("incomplete probability FIFO assignments")
    return sides


def check_full_attention(data, path, icu):
    """Check all emitted S320 score and probability trains on MAX."""
    from collections import defaultdict
    stats, tracks = data["stats"], data["tracks"]
    # A frame with only the East result and its reduction has no
    # redundant West feedback column. Reconcile raw issues with ports
    # below, so missing arithmetic cannot be counted as a dead mirror.
    strict = "strict_columns" in stats
    direct_feedback = strict or stats["vxm_slots"] <= 334488-112*320
    stats["identity_multiplies_elided"] = 112*320 if direct_feedback else 0
    paired = set(stats.get("paired_score_accepts", ()))
    graph = graph_plan(path)
    import h3_strict_columns
    dual, shared = h3_strict_columns.dual_heads(graph["nodes"])
    lanes = {head: lane for pair in dual for lane, head in enumerate(pair)}
    if ([list(p) for p in dual] != stats.get("dual_softmax_heads", []) or
            paired.intersection(shared) or (dual and not strict)):
        raise ValueError("double-head assignments differ from the physical graph")
    quads = {at: h for at, (k, h) in shared.items() if k == 3 and len(h) == 4}
    maxima = {at: h for at, (k, h) in shared.items() if k == 0 and len(h) == 4}
    replay = h3_strict_columns.replayed_exponents(shared)
    replayed = {h for group in maxima.values() for h in group}
    if [list(h) for h in maxima.values()] != stats.get("quad_max_heads", []):
        raise ValueError("four-head maxima differ from the physical graph")
    if [list(h) for h in quads.values()] != stats.get("quad_probability_heads", []):
        raise ValueError("four-head probabilities differ from the physical graph")
    saved = len(paired)+len(shared)+2*(len(quads)+len(maxima))
    if (stats["softmax_folds"] != {"scale+max": 56, "exp+sum": 56}
            or stats["frames"] != 672-saved or stats["softmax_frames"] != 224-saved):
        raise ValueError("expected two coupled reductions and four logical softmax phases per head")
    rotary = {n["nominal_start"]: n["name"] for n in graph["nodes"]
              if "nominal_start" in n and n["name"].startswith(("q_", "k_"))}
    logical = operand_rows(icu, graph, rows)
    columns = list(logical(icu/"vxm_columns.csv"))
    stats["split_head_reuses"] = verify_products(
        icu, (c for c in columns if int(c["accept_cycle"]) in rotary), rotary, read=logical)
    if stats["split_head_reuses"] != 22:
        raise ValueError("missing normalization input reuse")

    panels = tracks["分页保护"]
    if any(end-start != page_guard() for start, end, _ in panels):
        raise ValueError("unexpected MAX page guard")
    for window in panels:
        a, b = guard_cut(window), window[1]
        for unit in ("E0", "W0", "E1", "W1"):
            if any(x < b and y > a for x, y in tracks["MXM "+unit]):
                raise ValueError("MXM Compute crosses a page guard")
    assigned = {n["name"]: n["mxm_unit"] for n in graph["nodes"] if "mxm_unit" in n}
    # A raw Load can share the reservation with the last W8 Compute.
    # Attribute whole DirectOut trains, never clip generic MXM busy bits.
    direct = direct_programs(graph, physical_trains(icu, panels))
    actual = {}
    for key, count in (("QK0", 320), ("PV", 128)):
        histogram = {u: 0 for u in ("E0", "E1", "W0", "W1")}
        spans = []
        for begin, end, label in tracks[key]:
            unit = assigned[label]
            u, _, ld, cp, be = direct.pop(label)
            a = int(cp["start"])
            if (u != unit or int(cp["count"]) != count or
                    not begin <= int(ld["start"]) < a < a+count <= int(be["start"])+count <= end):
                raise ValueError(f"wrong BF16 product geometry at {label}")
            histogram[("E0", "E1", "W0", "W1")[unit]] += 1
            spans.append((a, a+count))
        if sum(histogram.values()) != 56:
            raise ValueError("incomplete head coverage")
        stats[key+"_units"] = histogram
        actual[key] = spans
    if direct:
        raise ValueError("unassigned direct Compute train")
    import numpy as np
    def mask(spans):
        result = np.zeros(stats["cycles"], dtype=bool)
        for a, b in spans:
            result[a:b] = True
        return result

    # A simultaneous Load, a command or a draining FIFO is not a Compute.
    qk, pv = (mask(actual[key]) for key in ("QK0", "PV"))
    soft = mask(tracks["VXM 算术"]) & mask((a, b) for a, b, _ in tracks["Softmax"])
    triple = qk & soft & pv
    stats["core_overlap"] = dict(qk_softmax=int((qk & soft).sum()),
                                 pv_softmax=int((pv & soft).sum()),
                                 qk_pv=int((qk & pv).sum()), all_three=int(triple.sum()))
    sxm = mask(tracks["SXM 东"]) | mask(tracks["SXM 西"])
    stats["sxm_sl0_union"] = int(sxm.sum())
    by_stage = {"qkv": [], "out": []}
    geometry = projection_pages(graph, panels)
    raw = []
    for _, page, _, op, be in physical_trains(icu, panels):
        begin, count = int(op["start"]), int(op["count"])
        span = (begin, begin+count)
        if be["backend_op"] == "DirectOut":
            raw.append(span)
        else:
            by_stage["out" if geometry[page][0] == "out" else "qkv"].append(span)
    if sorted(raw) != sorted(actual["QK0"]+actual["PV"]):
        raise ValueError("raw product attribution differs from ICU")
    qkv, output = mask(by_stage["qkv"]), mask(by_stage["out"])
    # Account for every cycle between projection Computes, including
    # the launch of the first output page. Attribute simultaneous work,
    # without inferring that it caused the vacant matrix slots.
    begin, finish = max(b for _, b in by_stage["qkv"]), min(a for a, _ in by_stage["out"])
    if finish >= begin:
        gap = slice(begin, finish)
        idle = ~(qk | pv)[gap]
        post = soft[gap]
        fifo = sxm[gap]
        stats["projection_gap"] = dict(
            start=begin, end=finish, cycles=finish-begin,
            direct_compute=int((~idle).sum()), idle=int(idle.sum()),
            idle_softmax_only=int((idle & post & ~fifo).sum()),
            idle_sxm_only=int((idle & fifo & ~post).sum()),
            idle_both=int((idle & post & fifo).sum()),
            idle_neither=int((idle & ~post & ~fifo).sum()))
    stats["o_compute_with_sxm"] = int((sxm & output).sum())
    stats["cross_stage"] = dict(
        qkv_qk=int((qkv & qk).sum()), qkv_pv=int((qkv & pv).sum()), qkv_softmax=int((qkv & soft).sum()),
        output_softmax=int((output & soft).sum()), output_pv=int((output & pv).sum()),
        first_qk=int(np.flatnonzero(qk)[0]), last_qkv_end=int(np.flatnonzero(qkv)[-1]+1),
        first_softmax=int(np.flatnonzero(soft)[0]), last_softmax_end=int(np.flatnonzero(soft)[-1]+1),
        first_output=int(np.flatnonzero(output)[0]), last_pv_end=int(np.flatnonzero(pv)[-1]+1))
    stats["guard_cycles"] = sum(p[1]-guard_cut(p) for p in page_epochs(panels))
    stats["fixed_assignment_bound"] = stats["mxm_slots"] / (
        4 * (max(stats["unit_cycles"]) + stats["guard_cycles"]))
    commands = defaultdict(list)
    for c in columns:
        if int(c["accept_cycle"]) not in rotary:
            commands[int(c["pc"])].append(c)
    # Both sides use eastbound SRs in the exported MEM commands.
    # Matrix on east 8 / west 0, last-row feedback on east 12 / west 4.
    stores = defaultdict(list)
    homes = {x["name"]: x for x in graph["memory_resource_allocations"]}
    producers = {n["name"]: n for n in graph["nodes"]}
    destinations = {}
    for f in icu.glob("mem_*.icu.csv"):
        side, sl, bank = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)\.icu\.csv", f.name).groups()
        for x in rows(f):
            if x["phase"] != "execution" or x["opcode"] != "MEM_WRITE_MACRO":
                continue
            m = re.search(r"stream=E(\d+)", x["details"])
            if m:
                key = (side, int(m[1]), int(x["start_cycle"])-int(sl)//4-1)
                stores[key].append(int(x["expanded_fu_issues"]))
                if dual:
                    destinations[key] = (int(sl), int(bank), int(re.search(
                        r"address_base=(\d+)", x["details"])[1]))
    patterns = [
        ["Multiply", "Bypass", "Multiply", "Max", "Max"],
        ["Subtract", "Multiply", "Exp", "Multiply", "Bypass", "Multiply", "Add", "Add"],
        ["Reciprocal", "Multiply", "Multiply", "Add", "Multiply", "Bypass"],
        ["Multiply", "Bypass"]]
    checked = singles = 0
    if direct_feedback:
        for k in (0, 1):
            del patterns[k][-3]
    # A compound PC carries the previous probability in C0/C1 and
    # the next normalized score and final-row Max in C2/C3/C5.
    # Audit its two independent physical paths as separate logical
    # phases without duplicating its issue interval or command count.
    # Physical command order is not a head order. Reconstruct each
    # independent chain from the linked accept times before checking its
    # arithmetic and the byte-level inputs/outputs. Consume each PC once.
    accepts = {}
    for ops in commands.values():
        at = int(ops[0]["accept_cycle"])
        if at in accepts or any(int(x["accept_cycle"]) != at for x in ops):
            raise ValueError("ambiguous softmax acceptance")
        accepts[at] = ops
    linked = {n["name"]: n["nominal_start"] for n in graph["nodes"] if "nominal_start" in n}
    phases = []
    consumed = set()
    for head in range(56):
        label = f"joint.b0.h{head}.q0.softmax.q0."
        starts = [linked[label+x] for x in ("scale", "exp", "inverse", "prob")]
        if (starts[0] != linked[label+"max"] or starts[1] != linked[label+"sum"] or
                not starts[0] < starts[1] < starts[2] < starts[3]):
            raise ValueError(f"incorrect per-head command dependencies at head {head}")
        for k, at in enumerate(starts):
            if at not in accepts:
                raise ValueError("missing linked softmax command")
            ops = accepts[at]
            if at in shared:
                phase, group = shared[at]
                if (head not in lanes or phase != k or head not in group or
                        group.index(head) % 2 != lanes[head]):
                    raise ValueError("wrong double-head acceptance")
                first = int(ops[0]["first_column"])
                ops = [x for x in ops if h3_strict_columns.dual_lane(
                    k, int(x["column"]), first, len(group), replay=at in replay) == group.index(head)]
                if not ops:
                    raise ValueError("missing double-head columns")
            elif at in paired and strict:
                if k not in (0, 3) or len(ops) != 5:
                    raise ValueError("invalid paired strict phase")
                ops = [x for x in ops if x["output_format"] == ("BF16" if k == 3 else "FP32")]
                if len(ops) != (2 if k == 3 else 3):
                    raise ValueError("invalid paired strict probability or score")
            elif at in paired:
                if (k not in (0, 3) or not direct_feedback or
                        [int(x["column"]) for x in ops] != [0, 1, 2, 3, 5] or
                        [int(x["emit"]) for x in ops] != [0, 1, 0, 1, 1]):
                    raise ValueError("invalid paired probability or score columns")
                ops = ops[:2] if k == 3 else ops[2:]
            for x in ops:
                key = (at, int(x["column"]))
                if key in consumed:
                    raise ValueError("aliased logical softmax column")
                consumed.add(key)
            phases.append(h3_strict_columns.ordered_phase(ops, k) if strict else ops)
    if len(consumed) != sum(map(len, commands.values())):
        raise ValueError("incomplete physical softmax sequence")
    # The two layouts select a complete set of input SRs. Bind it from
    # the actual score command and require all subsequent phases to agree.
    dual_ports = {}
    prob_sides = probability_fifo_sides(path) if dual else {}
    for i, ops in enumerate(phases):
        k = i % 4
        lane = lanes.get(i//4)
        at = int(ops[0]["accept_cycle"])
        mixed = at in paired
        from_west = k == 1 and int(phases[i-1][0]["accept_cycle"]) in paired
        if mixed and k not in (0, 3):
            raise ValueError("invalid paired phase")
        ports = [int(x["output_pair"]) for x in ops if int(x["emit"])]
        west = mixed if lane is None else lane == 1
        single = at in maxima or (direct_feedback and k < 2 and ports == ([0, 2] if west else [4, 6]))
        singles += single
        expected = patterns[k][:-1] if single else patterns[k]
        if not strict and [x["operation"] for x in ops] != expected:
            raise ValueError("incorrect NVX2 softmax chain")
        if any(int(x["repeat"]) != (1 if k == 2 else 320) or
               int(x["interval"]) != 1 or
               x["output_format"] != ("BF16" if k == 3 else "FP32") for x in ops):
            raise ValueError("incorrect count or rounding boundary")
        if lane is not None:
            if k == 0:
                score = int(ops[0]["lhs_index"])
                # EXP rereads the score. The inverse keeps the original
                # two-head lane mapping independently of the MAX lane.
                src = (12 if at in maxima or score == 2 else 8) if lane else 0
                dual_ports[i//4] = (score, src)
            prob_side = prob_sides[i//4] if k == 3 else "E"
            if prob_side == "W" and (lane != 1 or at not in shared):
                raise ValueError("unshared double-head probability on West")
            if at in maxima:
                h3_strict_columns.quad_max_wiring(ops, maxima[at].index(i//4))
            elif at in replay:
                h3_strict_columns.replay_exp_wiring(ops, lane)
            elif at in quads:
                h3_strict_columns.quad_probability_wiring(ops, quads[at].index(i//4), prob_side)
            else:
                h3_strict_columns.dual_wiring(ops, k, lane, at in shared, dual_ports[i//4],
                                              prob_side=prob_side, replay=i//4 in replayed)
        elif strict:
            h3_strict_columns.softmax_wiring(ops, k, single, mixed, from_west)
        else:
            check_softmax_wiring(ops, k, direct_feedback, single, mixed, from_west)
        out = [x for x in ops if int(x["emit"])]
        expected_ports = ([0, 2] if mixed and k == 0 else [4] if mixed else [4, 6] if single
                          else [0, 4, 2, 6] if k < 2 else [0, 4])
        if lane is not None:
            port = 0 if west else 4
            prob_pair = 0 if prob_side == "W" else 4+lane if at in shared else 4
            if at in quads:
                prob_pair = h3_strict_columns.quad_probability_ports(quads[at].index(i//4))[1]
            expected_ports = [port, port+2] if k < 2 else [port if k == 2 else prob_pair]
            if at in maxima:
                expected_ports = [h3_strict_columns.quad_max_ports(maxima[at].index(i//4))[1]]
        if ports != expected_ports:
            raise ValueError("invalid result ports")
        for x in out:
            pair = int(x["output_pair"])
            reduced = x["rhs_source"] == "Column" and x["rhs_index"] == x["column"]
            if reduced != (at in maxima or pair in (2, 6)):
                raise ValueError("missing last-row feedback")
            t = int(x["accept_cycle"]) + int(x["result_offset"]) + (319 if reduced else 0)
            if lane is not None:
                stage = ("max", "sum")[k] if reduced else ("scale", "exp", "inverse", "prob")[k]
                name = f"joint.b0.h{i//4}.q0.softmax.q0.{stage}"
                home = homes[f"graph.{producers[name]['node']}:0"]
                if (len(home["banks"]) != 1 or len(home["slices"]) != (2 if k == 3 else 4) or
                        home["rows"] != (1 if reduced or k == 2 else 320)):
                    raise ValueError(f"wrong double-head output shape {name}")
                # The commit records the exclusive last SL0 write for
                # each result, not the wider merged frame's drain.
                if producers[name]["nominal_end"] != t+1+max(home["slices"])//4+home["rows"]:
                    raise ValueError(f"incorrect double-head write horizon {name}")
                if at in maxima and producers[name.removesuffix(".max")+".scale"]["nominal_end"] != producers[name]["nominal_end"]:
                    raise ValueError("virtual scale must end at the last MAX write")
            for byte in range(2 if k == 3 else 4):
                key = ("E" if pair >= 4 else "W", pair*2+byte, t)
                if stores[key] != [1 if reduced else int(x["repeat"])]:
                    raise ValueError(f"missing or ambiguous softmax output {key}")
                if lane is not None and destinations[key] != (home["slices"][byte],
                                                               home["banks"][0], home["base_row"]):
                    raise ValueError(f"incorrect double-head destination {name} {key}")
                checked += 1
    if dual_ports:
        stats["dual_softmax_input_pairs"] = {str(head): list(ports) for head, ports in dual_ports.items()}
    stats["west_only_reductions"] = len(paired)+2*len(dual)
    stats["east_only_reductions"] = singles-stats["west_only_reductions"]
    stats["interleaved_probability_scores"] = len(paired)
    # Strict correction rereads both variance operands (+5 operations)
    # and uses two real multiplier stages to align each reciprocal.
    align = (112*5+56*2) if strict else 0
    stats["replayed_scale_slots"] = 320*len(replayed)
    stats["vxm_slots_without_scale_replay"] = stats["vxm_slots"]-stats["replayed_scale_slots"]
    if stats["vxm_slots_without_scale_replay"] != 334488+align-stats["identity_multiplies_elided"]-320*singles:
        raise ValueError("unaccounted NVX2 slots")
    # Both single-sided inverses save four bytes and both single-sided
    # probabilities save two. The folded reductions are counted above.
    if checked != 56*44-8*singles-2*len(paired)-6*len(lanes)-4*len(replayed):
        raise ValueError("missing softmax result")
    stats["softmax_verified_store_macros"] = checked


def check_hidden_qkv(data, icu):
    """Release check for the static MAX S320 overlap policy only."""
    import bisect
    stats = data["stats"]
    if (stats["pages"], stats["mxm_slots"], stats["frames"], stats["vxm_slots"]) != (
            54, 375360, 448, 119168+(112*5 if "strict_columns" in stats else 0)):
        raise ValueError("unexpected QKV work or missing projection")
    if stats["mxm"] < 0.80 or stats["uncovered_vxm"] or stats["qk_store_tail"]:
        raise ValueError("incomplete static overlap")
    if stats["split_head_reuses"] != 22 or stats["sxm_transposes"] != 92:
        raise ValueError("incomplete head coverage")
    cuts = data["tracks"]["分页保护"]
    if any(b-a != 99 for a, b, _ in cuts):
        raise ValueError("changed MAX drain guard")
    stops = [b for _, b, _ in cuts]

    def epoch(start, last):
        i = bisect.bisect_right(stops, start)-1
        if i < 0 or (i+1 < len(cuts) and last >= cuts[i+1][0]):
            raise ValueError("macro crosses protected cut")
        return i

    routes, loads, carry = {}, {}, set()
    for op in rows(icu / "native_mxm_runs.csv"):
        u, start, count, step = (int(op[k]) for k in ("unit", "start", "count", "interval"))
        i = epoch(start, start+(count-1)*step)
        sr = int(op["result_stream"])
        if routes.setdefault(u, sr) != sr:
            raise ValueError("nonstationary MXM output route")
        if op["stream"] == "load":
            loads[u] = i
        if op["backend_op"] == "AccOut" and loads[u] < i:
            carry.add(i)
    if not carry or any(abs(routes[u] - routes[u+1]) < 2 for u in (0, 2)):
        raise ValueError("missing independent MXM drains")

    # Before any of the same reverse streams serve a later VXM read,
    # leave the complete flight following the last carried write.
    from collections import defaultdict
    used, written, read = defaultdict(set), {}, {}
    for file in icu.glob("mem_*.icu.csv"):
        for op in rows(file):
            if op["phase"] != "execution":
                continue
            start, last = int(op["start_cycle"]), int(op["end_cycle"])
            i = epoch(start, last)
            port = re.search(r"stream=W(\d+)", op["details"])
            if not port:
                continue
            sr = int(port[1])
            used[i].add(sr)
            if i not in carry or sr+32 not in {r+b for r in routes.values() for b in (0, 1)}:
                continue
            key = (i, sr)
            if "WRITE" in op["opcode"]:
                written[key] = max(written.get(key, -1), last)
            elif "READ" in op["opcode"]:
                read[key] = min(read.get(key, start), start)
    if max(map(len, used.values())) > 16 or {i for i, _ in written} != carry:
        raise ValueError("missing C2C stream budget or return")
    if any(key in read and read[key]-last-1 < 40 for key, last in written.items()):
        raise ValueError("overlapping reverse stream lease")


def verify_private_east_results(icu, routes):
    """The new East return ports must terminate before the passive bridge."""
    from collections import Counter
    expected, stores = Counter(), Counter()
    private = {r-32+b for r in (routes[0], routes[1]) for b in range(4)}
    for run in rows(icu/"native_mxm_runs.csv"):
        unit = int(run["unit"])
        if (unit >= 2 or run["stream"] != "backend"
                or run["backend_op"] not in ("AccOut", "DirectOut")):
            continue
        width = 2 if int(run["command_word"]) & 8192 else 4
        for byte in range(width):
            expected[routes[unit]-32+byte, int(run["start"])+19, int(run["count"])] += 1
    for f in icu.glob("mem_*.icu.csv"):
        side, sl, _ = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)\.icu\.csv", f.name).groups()
        for op in rows(f):
            if op["phase"] != "execution":
                continue
            port = re.search(r"stream=([EW])(\d+)", op["details"])
            if not port or int(port[2]) not in private:
                continue
            if side == "W" and port[1] == "E" and "WRITE" in op["opcode"]:
                raise ValueError("unexpected West sink on a private East result")
            if side != "E" or port[1] != "W":
                continue
            if (op["opcode"] != "MEM_WRITE_MACRO" or op["cycle_stride0"] != "1"
                    or op["count1"] != "1" or op["count2"] != "1"
                    or op["expanded_fu_issues"] != op["count0"]
                    or "induction_stride0=1 " not in op["details"]+" "):
                raise ValueError("private East MXM result needs a single ordinary write")
            stores[int(port[2]), int(op["start_cycle"])+int(sl)//4, int(op["count0"])] += 1
    if not expected or any(n != 1 for n in expected.values()) or stores != expected:
        raise ValueError("wrong private East MXM result time, stream or count")


def matrix_result_routes(path, icu):
    """Match each tile to its NMX2 return bus, including the W1 bridge."""
    import struct
    from collections import Counter

    routes = {}
    capacities, cursors = {}, {}
    task, = json.loads((path/"tasks.json").read_bytes())
    image = (path/task["image"]).read_bytes()
    for header in re.finditer(b"NMX2", image):
        fields = struct.unpack_from("<11I", image, header.start()+4)
        task_rows, external, unit, sr, weight = fields[:5]
        if (task_rows != 1 or external or unit >= 4 or unit in routes or
                not 0 < fields[10] <= 4096 or weight != 24+2*(unit%2) or
                fields[5:10] != (28, 29, 16, 17, 18)):
            raise ValueError("invalid MAX NMX2 header or ports")
        routes[unit] = sr
        capacities[unit] = fields[10]
        cursors[unit] = header.end()+44
    assignment = tuple(routes.get(u) for u in range(4))
    if assignment == (48, 60, 44, 32):
        verify_private_east_results(icu, routes)
    elif assignment not in ((44, 40, 44, 40), (44, 40, 44, 32)):
        raise ValueError("invalid MAX result routes")

    counts, backends, issued = Counter(), Counter(), Counter()
    for run in rows(icu/"native_mxm_runs.csv"):
        u = int(run["unit"])
        if (routes.get(u) != int(run["result_stream"]) or int(run["weight_q_stream"]) != 24+2*(u%2)
                or (int(run["rows"]), int(run["weight_buffer"])) != (1, 0)):
            raise ValueError("MXM result route differs from NMX2")
        # Read the native macro itself. The task-level buffer flag is not
        # the per-run bank selector carried in Load and Compute.
        cursor = cursors[u]
        word, launch = struct.unpack_from("<II", image, cursor)
        cursor += 8
        stream = ("compute", "load", "parameter", "dequant", "backend").index(run["stream"])
        if (counts[u] != int(run["run"]) or (word & 31) != stream or word >> 8 != int(run["command_word"])
                or launch != int(run["start"]) or int(run["task_weight_buffer"]) or int(run["per_token"])):
            raise ValueError("MXM command differs from native image")
        for flag, key, default in ((32, "count", 1), (64, "interval", 1), (128, "address_step", 0)):
            value = default
            if word & flag:
                value, = struct.unpack_from("<i" if flag == 128 else "<I", image, cursor)
                cursor += 4
            if value != int(run[key]):
                raise ValueError("MXM macro repetition differs from native image")
        cursors[u] = cursor
        counts[u] += 1
        if run["stream"] in ("load", "compute"):
            issued[u, run["stream"], launch, int(run["effective_weight_buffer"])] += 1
        if run["stream"] == "backend":
            backends[u, int(run["start"]), int(run["count"]), run["backend_op"],
                     bool(int(run["command_word"]) & 8192)] += 1
    if counts != capacities:
        raise ValueError("incomplete NMX2 ICU export")
    for line in text_file(path/"decoder_layer.schedule.mlir").splitlines():
        if "ftlpu.schedule.native_w8_tile {" not in line:
            continue
        attrs = {key: int(value) for key, value in re.findall(r"(\w+) = (\d+) : i64", line)}
        unit = attrs["unit_id"]
        backend = re.search(r'backend = "(\w+)"', line)[1]
        buf = int(re.search(r'\bbuffer = (true|false)', line)[1] == "true")
        for kind in ("load", "compute"):
            at = attrs["cycle"]+attrs[kind+"_offset"]
            if issued.pop((unit, kind, at, buf), 0) != 1:
                raise ValueError("MXM Schedule disagrees with NMX2 issue or buffer")
        edge = attrs["cycle"]+attrs["compute_offset"]+87
        key = (unit, edge, attrs["tokens"], backend.title().replace("_", ""), "bf16_output = true" in line)
        if routes.get(unit) != attrs["result_stream"] or backends.pop(key, 0) != 1:
            raise ValueError("MXM Schedule disagrees with NMX2 result route or backend")
    if backends or issued:
        raise ValueError("missing scheduled MXM returns")
    return [routes[u] for u in range(4)]


def direct_mem_issue(backend, side, sl):
    """MAX NMX2 DirectOut. The per-SL result retires six cycles after Backend."""
    group = sl // 4
    if side == "E":
        # MXM at column 13, inward MEM samples column group+1.
        return backend + 6 + (13 - group)
    if side == "W":
        # Column 13 -> 0, registered passive bridge, then 0 -> group.
        return backend + 6 + (13 + 1) + (1 + group)
    raise ValueError("invalid DirectOut side")


def check_head_pipeline(data, path, icu):
    """Audit MAX BF16 direct loads, activations, returns and three-way issue."""
    from collections import Counter

    graph = graph_plan(path)
    stats = data["stats"]
    routes = matrix_result_routes(path, icu)
    verify_projection_returns(icu, with_output_projection=True)
    stats["matrix_result_streams"] = routes
    for op in ("QK0", "PV"):
        if not all(stats[op+"_units"].values()) or sum(stats[op+"_units"].values()) != 56:
            raise ValueError(f"{op} must dispatch all heads across four matrix units")
    homes = {x["name"]: x for x in graph["memory_resource_allocations"]}
    raw = Counter()
    results = Counter()
    lo = stats["stages"]["attention"]["start"]
    hi = max(n["end"] for n in graph["nodes"] if "mxm_unit" in n)
    for f in icu.glob("mem_*.icu.csv"):
        side, sl, bank = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)\.icu\.csv", f.name).groups()
        sl, bank = int(sl), int(bank)
        for op in rows(f):
            if op["phase"] != "execution" or not lo <= int(op["start_cycle"]) < hi:
                continue
            detail = dict(re.findall(r"(\w+)=([^\s]+)", op["details"]))
            if "stream" not in detail:
                continue
            sr = detail["stream"]
            a = int(op["start_cycle"])
            if op["opcode"] == "MEM_READ_MACRO" and sr in ("E6", "E7", "E24", "E25", "E26", "E27"):
                # Four- and eight-slice W8 stripes have their own address proof.
                if int(op["cycle_stride0"]) in (4, 8) and 20 <= sl <= 27 and sr in ("E24", "E26"):
                    continue
                if int(op["cycle_stride0"]) != 1:
                    raise ValueError("noncontiguous direct operand")
                for t in range(a, int(op["end_cycle"])+1):
                    raw[side, sr, t+12-(sl//4)] += 1
            if op["opcode"] == "MEM_WRITE_MACRO" and side == "E":
                results[sl, bank, int(detail["address_base"]), sr, a, int(op["expanded_fu_issues"])] += 1
    direct = direct_programs(graph, physical_trains(icu, data["tracks"]["分页保护"]))
    actual = {}
    for node in graph["nodes"]:
        if "mxm_unit" not in node:
            continue
        unit = node["mxm_unit"]
        side = "EW"[unit//2]
        _, _, ld, cp, backend = direct.pop(node["name"])
        compute, load, count = int(cp["start"]), int(ld["start"]), int(cp["count"])
        if load < node["start"] or compute+count+87 > node["end"]:
            raise ValueError("direct train outside reservation")
        actual[node["name"]] = (compute, compute+count)
        for base, start, n in ((6, load, 320), (24+2*(unit%2), compute, count)):
            for byte in range(2):
                for t in range(start, start+n):
                    if raw.pop((side, "E"+str(base+byte), t), 0) != 1:
                        raise ValueError(f"invalid BF16 operand train at {node['name']} {side} {base+byte} {t}")
        h = homes["graph."+str(node["node"])+":0"]
        if h["side"] != "east" or len(h["slices"]) != (4 if count == 320 else 2):
            raise ValueError("wrong direct return geometry")
        for byte, sl in enumerate(h["slices"]):
            sr = ("W" if side == "E" else "E")+str(routes[unit]-32+byte)
            issue = direct_mem_issue(int(backend["start"]), side, sl)
            key = (sl, h["banks"][0], h["base_row"], sr, issue, count)
            if results.pop(key, 0) != 1:
                raise ValueError(f"wrong direct result at {node['name']} {key}")
    if direct or raw or len(actual) != 112:
        raise ValueError("unmatched direct operand")
    stats["verified_bf16_products"] = len(actual)
    clocks = data["tracks"]
    windows = []
    for lo, hi, label in clocks["Softmax"]:
        head = int(re.search(r"\.h(\d+)\.", label)[1])
        stem = f"joint.b0.h{head}.q0."
        if actual[stem+"qk0"][1] > lo or hi > actual[stem+"pv"][0]:
            raise ValueError("invalid per-head dependency")
        for i in range(head+1, 56):
            qa, qb = actual[f"joint.b0.h{i}.q0.qk0"]
            if qa >= hi or qb <= lo:
                continue
            for k in range(head):
                pa, pb = actual[f"joint.b0.h{k}.q0.pv"]
                begin, end = max(lo, qa, pa), min(hi, qb, pb)
                if begin < end:
                    for a, b in clocks["VXM 算术"]:
                        if a < end and b > begin:
                            windows.append([max(a, begin), min(b, end), i, head, k])
    if not windows:
        raise ValueError("no ordered three-head arithmetic overlap")
    stats["three_head_examples"] = sorted(windows)[:8]
    if not stats["o_compute_with_sxm"] or not any(
            r.get("role") in ("capture_during_first_k", "first_k_during_attention", "output_accumulation_epoch")
            for r in graph["physical_schedule"]["regions"]):
        raise ValueError("missing first K page overlap")




def physical_trains(icu, pages):
    return _physical_trains(icu, tuple(map(tuple, pages)))


@snapshot
def _physical_trains(icu, pages):
    geometry = (projection_pages(graph_plan(icu.parent), pages)
                if len(page_epochs(pages)) < len(pages) else None)
    return tuple(matrix_trains(rows(icu/"native_mxm_runs.csv"), pages, geometry))


def direct_programs(graph, programs):
    """Bind each overlapping head to a whole physical train on its assigned unit."""
    nodes = [n for n in graph["nodes"] if "mxm_unit" in n]
    result = {}
    for train in programs:
        unit, _, load, cp, be = train
        if be["backend_op"] != "DirectOut":
            continue
        t, count, buf = int(cp["start"]), int(cp["count"]), int(load["effective_weight_buffer"])
        start, end = int(load["start"]), int(be["start"])+count
        matches = [n["name"] for n in nodes if n["mxm_unit"] == unit and
                   n["start"] <= start < t < t+count <= end <= n["end"] and
                   n["name"].endswith(".qk0" if count == 320 else ".pv")]
        if (len(matches) != 1 or matches[0] in result or
                int(cp["command_word"]) != 48+4*(unit%2)+buf):
            raise ValueError(f"ambiguous or invalid DirectOut train at unit {unit} cycle {t}")
        result[matches[0]] = train
    if len(result) != len(nodes):
        raise ValueError("incomplete direct head coverage")
    return result


def matrix_trains(program, pages, geometry=None, *, legacy_reference=False):
    """Match the actual ordered Load/Dequant/Compute/Backend queues per MXM."""
    from bisect import bisect_right
    program = tuple(program)
    stops = [end for _, end, _ in pages]
    shared = dict(shared_groups(pages, geometry, legacy_reference=legacy_reference))
    hold = not legacy_reference and page_guard() == 1
    for unit in range(4):
        queues = {}
        for op in program:
            if int(op["unit"]) == unit:
                queues.setdefault(op["stream"], []).append(op)
        for queue in queues.values():
            queue.sort(key=lambda x: int(x["start"]))
            end = -1
            for op in queue:
                start = int(op["start"])
                count, step = int(op["count"]), int(op["interval"])
                page = bisect_right(stops, start)-1
                if start < end or count < 1 or (count > 1 and step != 1) or page < 0:
                    raise ValueError(f"invalid matrix queue at unit {unit}")
                end = start+count
                if page+1 < len(pages) and end > pages[page+1][1 if hold else 0]:
                    # A frozen edge can bisect an internal accumulator update.
                    # Its Compute is already complete and no result is emitted.
                    # The exact Backend command and its +87 phase are checked
                    # against the raw image and the originating Compute below.
                    if not (hold and op["stream"] == "backend"
                            and op["backend_op"] in ("Store", "AccStore")
                            and int(op["command_word"]) & 3 == {"Store": 1, "AccStore": 2}[op["backend_op"]]
                            and end-87 <= guard_cut(pages[page+1])):
                        raise ValueError("matrix issue crosses MAX page guard")
        loads, dequant, computes, backends = (queues[k] for k in ("load", "dequant", "compute", "backend"))
        params = iter(queues.get("parameter", []))
        if not len(loads) == len(dequant) == len(computes) == len(backends):
            raise ValueError("unmatched MXM issue train")
        busy = {}
        # Load and Compute may straddle C. Count Load per unit and
        # per co-resident group, keeping the original K order.
        outstanding = {}
        for end, members in shared.items():
            outstanding[end] = [p for p in members if unit < geometry[p][4]
                                for _ in range(geometry[p][3])][::-1]
        triple_last = {}
        last = None
        for ld, dq, cp, be in zip(loads, dequant, computes, backends):
            launch, at = int(ld["start"]), int(cp["start"])
            buf = ld["effective_weight_buffer"]
            count = int(cp["count"])
            direct = be["backend_op"] == "DirectOut"
            # Both waves have identical per-cell skew. Raw BF16 reaches
            # each weight buffer after two edges, W8 after five.
            delay = 2 if direct else 5
            if (int(ld["count"]) != 1 or int(dq["start"]) != launch or int(dq["count"]) != 320
                    or cp["effective_weight_buffer"] != buf or buf not in ("0", "1")
                    or int(ld["command_word"]) != 2*int(buf)
                    or (int(cp["command_word"]) & 1) != int(buf)
                    or at < launch+320+delay or int(be["start"]) != at+87 or int(be["count"]) != count):
                raise ValueError("incorrect WS buffer, load, compute or backend timing")
            page = bisect_right(stops, launch)-1
            # A retained panel still owns its bank up to the exclusive
            # last Compute. Do not credit pipeline delay on same-bank reissue.
            if launch+(0 if buf == last else delay) < busy.get(buf, 0):
                raise ValueError("next load overwrites active weight buffer")
            busy[buf] = at+count
            last = buf
            if direct:
                # The fourth unit of a three-MXM N tail can host heads
                # throughout. A unit actually executing the K chain must
                # retire its final BF16 result before its first raw Load.
                if page in shared and len(shared[page]) == 3 and unit < geometry[page][4]:
                    if outstanding[page] or launch < triple_last[page][1]+40:
                        raise ValueError("DirectOut interrupts shared W8 chain")
                if (int(cp["command_word"]) != 48+4*(unit%2)+int(buf) or int(dq["command_word"]) != 6
                        or any(int(op["address_step"]) or int(op["task_weight_buffer"]) or
                               int(op["per_token"]) for op in (ld, dq, cp, be))
                        or int(ld["weight_q_stream"]) != 24+2*(unit%2)
                        or int(cp["activation_stream"]) != 24+2*(unit%2)
                        or count not in (128, 320) or int(be["command_word"]) != (8192 if count == 128 else 0)):
                    raise ValueError("incorrect direct product precision or route")
            else:
                if page in outstanding:
                    if not outstanding[page]:
                        raise ValueError("too many W8 loads in shared epoch")
                    if len(shared[page]) == 3:
                        prior = triple_last.get(page)
                        if prior and prior[0] == buf:
                            raise ValueError("missing buffer alternation in shared W8 chain")
                        triple_last[page] = buf, int(be["start"])+count
                    page = outstanding[page].pop()
                param = next(params, None)
                if (not param or int(param["start"])+1 != launch or count != 320
                        or int(param["count"]) != 1 or dq["parameter_buffer"] != param["parameter_buffer"]
                        or dq["command_word"] != param["command_word"] or dq["command_word"] != dq["parameter_buffer"]
                        or int(cp["command_word"]) not in (60, 61) or cp["activation_stream"] != "30"
                        or int(ld["weight_q_stream"]) != 24+2*(unit%2)):
                    raise ValueError("incorrect W8 parameter, compute or route")
            yield unit, page, ld, cp, be
        if any(outstanding.values()):
            raise ValueError("missing W8 load in shared epoch")
        if next(params, None) is not None:
            raise ValueError("orphan MXM parameter")


@snapshot
def w8_stripes(icu):
    from collections import Counter
    # Four slices per local MXM, or all eight for the single-engine tail.
    actual = Counter()
    for f in icu.glob("mem_*.icu.csv"):
        side, sl, bank = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)\.icu\.csv", f.name).groups()
        sl, bank = int(sl), int(bank)
        if not 20 <= sl <= 27:
            continue
        for op in rows(f):
            if op["phase"] != "execution" or op["opcode"] != "MEM_READ_MACRO":
                continue
            t = int(op["start_cycle"])
            detail = dict(re.findall(r"(\w+)=([^\s]+)", op["details"]))
            if detail["stream"] not in ("E24", "E26") or int(op["cycle_stride0"]) not in (4, 8):
                continue
            n = int(op["expanded_fu_issues"])
            if (int(op["count0"]) != n or int(detail["induction_stride0"]) != 1 or
                    int(op["end_cycle"]) != t+(n-1)*int(op["cycle_stride0"])):
                raise ValueError("invalid W8 stripe")
            actual[side, detail["stream"], sl, bank, t, int(detail["address_base"]), n, int(op["cycle_stride0"])] += 1
    return actual


def output_trains(data, path, icu, graph):
    """Resolve all W8 operands by Load page and track each live accumulator."""
    from bisect import bisect_right
    from collections import Counter
    pages = data["tracks"]["分页保护"]
    stops = [hi for _, hi, _ in pages]
    geometry = projection_pages(graph, pages)
    narrow = narrow_opening(geometry)
    for *_, tile in geometry:
        if (path/f"input{tile['binding']}.bin").stat().st_size != tile["rows"]*16*320:
            raise ValueError("invalid W8 page size")
    actual = w8_stripes(icu)
    trains = [[] for _ in range(4)]
    expected, received = Counter(), Counter()
    active = [{} for _ in range(4)]
    chains = output_stripes = 0
    grouped = False
    for unit, page, ld, cp, be in physical_trains(icu, pages):
        if be["backend_op"] == "DirectOut":
            continue
        family, col, first, words, units, tile = geometry[page]
        local = received[unit, page]
        received[unit, page] += 1
        k = first+local
        at, launch = int(cp["start"]), int(ld["start"])
        issued = bisect_right(stops, at)-1
        load_stop = bisect_right(stops, launch)-1
        output = family == "out"
        final = 22 if output else 16
        op = "Store" if k == 0 else "AccOut" if k == final else "AccStore"
        acc = int(be["acc_base_row"])
        expected_word = 4*acc+{"Store": 1, "AccStore": 2, "AccOut": 3}[op]
        if not output and op == "AccOut":
            expected_word |= 8192
        if output and narrow and acc != {0: 0, 1280: 320, 2560: 640, 5120: 960, 3840: 0}[col]:
            raise ValueError("incorrect narrow-wave output accumulator")
        if (unit >= units or local >= words or stops[load_stop] != stops[page]
                or (issued != load_stop and (local != words-1 or issued < load_stop or
                    stops[issued] != stops[load_stop+1])) or be["backend_op"] != op
                or int(be["command_word"]) != expected_word or not 0 <= acc <= 2048-320):
            raise ValueError(f"invalid {family} accumulation at unit {unit} band {col} K word {k}")
        pending = active[unit]
        if op == "Store":
            if any(abs(other-acc) < 320 for other in pending):
                raise ValueError("projection accumulator reused before drain")
            grouped |= output and any(owner[0] == "out" for owner in pending.values())
        elif pending.pop(acc, None) != (family, col, k):
            raise ValueError("wrong projection accumulator or K order")
        if op != "AccOut":
            pending[acc] = family, col, k+1
        stride = 8 if units == 1 else 4
        for lane in range(stride):
            sl = tile["slices"][stride*(unit % 2)+lane]
            t = launch-(12-sl//4)+stride-1-lane
            expected["EW"[unit//2], "E"+ld["weight_q_stream"], sl, tile["bank"], t,
                     tile["base_row"]+local*(320//stride), 320//stride, stride] += 1
        if output:
            output_stripes += stride
            chains += k == final
            trains[unit].append((ld, cp, be, col//1280, k))
    if any(active) or received != Counter({(u, p): words for p, (_, _, _, words, units, _) in
                                           enumerate(geometry) for u in range(units)}):
        raise ValueError("incomplete projection train")
    if grouped and not any(attr in text_file(path/"plan.mlir").splitlines()[0]
                           for attr in ("ftlpu.plan.grouped_head_pipeline", "ftlpu.plan.grouped_output_pipeline")):
        raise ValueError("missing grouped output policy")
    if actual != expected:
        raise ValueError(f"incorrect W8 weight load {(expected-actual or actual-expected).most_common(1)}")
    data["stats"].update(verified_output_chains=chains, grouped_output_chains=grouped,
                         output_weight_stripes=output_stripes, w8_weight_stripes=sum(expected.values()))
    return trains


def head_operands(icu, *, read=None):
    from collections import Counter, defaultdict
    issued = Counter()
    writes = defaultdict(list)
    operands = defaultdict(list)
    inputs = defaultdict(list)
    for f in icu.glob("mem_*.icu.csv"):
        side, sl, bank = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)\.icu\.csv", f.name).groups()
        for r in (read or rows)(f):
            if r["phase"] != "execution":
                continue
            detail = dict(re.findall(r"(\w+)=([^\s]+)", r["details"]))
            if "address_base" not in detail:
                continue
            a, b = int(r["start_cycle"]), int(r["end_cycle"])+1
            key = (side, int(sl), int(bank))
            if int(r["count0"]) == b-a and int(r["expanded_fu_issues"]) == b-a:
                issued[key, r["opcode"], detail["stream"], a, int(detail["address_base"]),
                       b-a, int(detail["induction_stride0"])] += 1
            if r["opcode"] == "MEM_READ_MACRO":
                if b-a == int(r["expanded_fu_issues"]):
                    inputs[key, detail["stream"]].append(
                        (a, b-a, int(detail["address_base"]), int(detail["induction_stride0"])))
                if b-a == 320 and int(r["expanded_fu_issues"]) == 320:
                    operands[key, detail["stream"]].append(
                        (a, int(detail["address_base"]), int(detail["induction_stride0"])))
            else:
                writes[key].append((a, b, int(detail["address_base"]), int(r["expanded_fu_issues"]),
                                    int(detail["induction_stride0"])))
    return writes, operands, inputs, issued


def verify_head_return(node, home, owners, issued, side, t, dst, delay, offset=0):
    """Check both reservations, the actual consuming side, and the passive bridge."""
    choice = node.get("fifo_consumer_hemisphere")
    if (home["side"] != "both" or len(home["slices"]) != 2 or len(home["banks"]) != 1
            or side not in ("E", "W") or not 32 <= dst < 63 or delay != 321):
        raise ValueError("invalid FIFO return layout")
    if choice is not None and (choice not in ("east", "west") or owners != {choice[0].upper()}):
        raise ValueError(f"FIFO return does not serve all readers at {node['name']}")
    count = 0
    for byte, sl in enumerate(home["slices"]):
        for dest in "EW":
            local = dest == side
            live = choice is None or dest in owners
            # Local ordinary writes consume the inward bus before the bridge.
            # A passive tap leaves the remote word live only in mirrored mode.
            tap = local and choice is None
            at = t+delay+offset+(12-sl//4 if local else 14+sl//4)
            key = dest, sl, home["banks"][0]
            sr = ("W" if local else "E")+str(dst%32+byte)
            for is_tap, opcode in enumerate(("MEM_WRITE_MACRO", "MEM_WRITE_TAP_MACRO")):
                expect = live and bool(is_tap) == tap
                if issued[key, opcode, sr, at, home["base_row"], home["rows"], 1] != int(expect):
                    raise ValueError(f"incorrect FIFO return at {node['name']} {key}")
            count += int(live)
    return count


def verify_rotary_captures(path, icu, graph, spans, homes, stores, issued):
    """Connect both RoPE producers and the shared zero to each real FIFO."""
    from collections import Counter, defaultdict
    nodes = {n["name"]: n for n in graph["nodes"]}
    plan = text_file(path/"plan.mlir")
    buffers = dict(re.findall(r'%(\d+) = "ftlpu.plan.buffer"[^\n]+?producer = "([^"]+)"', plan))
    edges = defaultdict(list)
    for line in plan.splitlines():
        if not ("ftlpu.plan.handoff" in line and "_mm_rope." in line and ".token_major" in line):
            continue
        src = re.search(r'"ftlpu.plan.handoff"\(%(\d+)\).*?consumer = "([qk]_mm_rope\.t0\.h\d+\.token_major)"', line)
        if src:
            spec = re.search(r'input = (\d+) : i64, kind = "direct_read", ports = \{contract = "([^"]+)"\}'
                             r'.*?runs = array<i64: ([^>]+)>', line)
            if not spec or src[1] not in buffers:
                raise ValueError("missing direct RoPE run")
            edges[src[2]].append((buffers[src[1]], int(spec[1]), spec[2], tuple(map(int, spec[3].split(",")))))
    zeros, = [x for x in graph["input_sources"] if x["dtype"] == "bf16" and x["shape"] == [1, 320]]
    idx = zeros["binding_index"]
    padding = homes[f"graph.-2:{idx}"]
    if (path/f"input{idx}.bin").read_bytes() != bytes(640):
        raise ValueError("nonzero RoPE padding")
    zero_name, = [key for key in nodes if key.endswith(".token_major.zeros") and "_mm_rope." in key]
    fifo = defaultdict(list)
    for side in "EW":
        for op in rows(icu/f"sxm_transpose_{side}.icu.csv"):
            if op["opcode"] == "SXM_FIFO_TRANSPOSE":
                info = dict(re.findall(r"(\w+)=(\d+)", op["details"]))
                fifo[side].append(tuple(map(int, (op["start_cycle"], info["source_stream_base"],
                                                  info["destination_stream_base"], info["output_offset"]))))
    used, west = set(), Counter()
    byte_writes = 0
    for family in "qk":
        for head in range(56):
            prefix = f"{family}_mm_rope.t0.h{head}"
            name = prefix+".token_major"
            node = nodes[name]
            side = node["capture_hemisphere"]
            if side not in ("east", "west") or not node["direct_fifo_capture"] or node["fifo_zero_rows"] != 192:
                raise ValueError("invalid RoPE FIFO owner")
            contract = f"read_fifo_{side}_words"
            norm = f"{family}_norm.token{320*head}.rows0.c0.scaled"
            parts = [(prefix+".rotate", 0, contract, (0, 0, 96*320, 1)),
                     (norm, 0, contract, (96*320, 96*320, 32*320, 1)),
                     (zero_name, 1, "read_fifo_padding_row", (0, 0, 320, 1))]
            if Counter(edges[name]) != Counter(parts):
                raise ValueError(f"wrong RoPE input side or view at {name}")
            side = side[0].upper()
            west[family] += side == "W"
            lo, hi = spans[name]
            # Adjacent SXM captures may overlap in the drain phase.
            candidates = [(t, src, dst, delay) for t, src, dst, delay in fifo[side]
                          if lo <= t and t+delay+320 <= hi]
            if len(candidates) != 1 or (side, candidates[0][0]) in used:
                raise ValueError(f"missing or ambiguous RoPE FIFO at {name}")
            t, src, dst, delay = candidates[0]
            used.add((side, t))
            for (source, _, _, _), offset, count in zip(parts, (0, 96, 128), (96, 32, 192)):
                zero = source == zero_name
                owner = nodes[source]
                home = padding if zero else homes[f"graph.{owner['node']}:0"]
                if (home["side"] != "both" or len(home["slices"]) != 2 or len(home["banks"]) != 1
                        or home["rows"] != (1 if zero else offset+count)):
                    raise ValueError(f"unmirrored RoPE source at {name}")
                addr = home["base_row"]+(0 if zero else offset)
                for byte, sl in enumerate(home["slices"]):
                    key = side, sl, home["banks"][0]
                    at = t+offset-12+sl//4
                    if issued[key, "MEM_READ_MACRO", f"E{src+byte}", at, addr, count, int(not zero)] != 1:
                        raise ValueError(f"wrong RoPE FIFO input at {name}")
                    prior = [s for s in stores[key] if s[0] < at+count and
                             s[2] < addr+(1 if zero else count) and s[2]+s[3] > addr]
                    if zero:
                        if prior:
                            raise ValueError("overwritten RoPE zero")
                    else:
                        if not prior:
                            raise ValueError("missing RoPE input producer")
                        a, b, first, n, stride = max(prior)
                        if not (owner["nominal_start"] <= a < b <= min(owner["nominal_end"], at)
                                and first == home["base_row"] and first+n == addr+count and stride == 1):
                            raise ValueError(f"overwritten RoPE input at {name}")
            target = homes[f"graph.{node['node']}:0"]
            if (target["side"] != "both" or len(target["slices"]) != 2 or len(target["banks"]) != 1
                    or target["rows"] != 320 or not 0 <= src < 31 or not 32 <= dst < 63 or delay != 321):
                raise ValueError("invalid mirrored token geometry")
            owner = "EW"[nodes[f"joint.b0.h{head}.q0.qk0"]["mxm_unit"]//2]
            byte_writes += verify_head_return(node, target, {owner}, issued, side, t, dst, delay)
    return dict(q_west=west["q"], k_west=west["k"], byte_reads=len(used)*6, byte_writes=byte_writes)


def verify_preloaded_score(graph, issued, owner, load, compute, backend):
    """Prove both BF16 operands and the four physical QK result bytes."""
    unit = owner["mxm_unit"]
    side = "EW"[unit//2]
    head = owner["name"].split(".")[2]
    allocations = {x["name"]: x for x in graph["memory_resource_allocations"]}
    nodes = {n["name"]: n for n in graph["nodes"]}
    if (not issued or owner["staged_operands"] or owner["operand_read_runs"] != 2
            or int(compute["count"]) != 320 or int(backend["command_word"]) != 0
            or int(backend["count"]) != 320 or int(backend["start"]) != int(compute["start"])+87):
        raise ValueError("invalid preloaded score format or staging")
    for operand, launch, port, step in (("q", load, 6, -1), ("k", compute, 24+2*(unit%2), 1)):
        producer = nodes[f"{operand}_mm_rope.t0.{head}.token_major"]
        home = allocations[f"graph.{producer['node']}:0"]
        target = producer.get("fifo_consumer_hemisphere")
        if (len(home["slices"]) != 2 or len(home["banks"]) != 1 or home["rows"] != 320
                or (target and target[0].upper() != side)):
            raise ValueError("wrong QK input side or physical width")
        addr = home["base_row"]+(319 if step < 0 else 0)
        for byte, sl in enumerate(home["slices"]):
            at = int(launch["start"])-12+sl//4
            key = (side, sl, home["banks"][0])
            if (at < owner["start"] or at+320 > owner["end"] or
                    issued.get((key, "MEM_READ_MACRO", f"E{port+byte}", at, addr, 320, step)) != 1):
                raise ValueError("incorrect physical BF16 operand for preloaded score")
    home = allocations[f"graph.{owner['node']}:0"]
    if (len(set(home["slices"])) != 4 or len(home["slices"]) != 4 or
            len(home["banks"]) != 1 or home["rows"] != 320 or home["side"] != "east"):
        raise ValueError("incomplete FP32 score allocation")
    # The western result crosses the passive bridge exactly once. Compute
    # the arrival for each byte, including slice pairs spanning two columns.
    for byte, sl in enumerate(home["slices"]):
        at = direct_mem_issue(int(backend["start"]), side, sl)
        port = ("W" if side == "E" else "E")+str(int(backend["result_stream"])%32+byte)
        key = ("E", sl, home["banks"][0])
        if (at+320+20 > owner["end"] or
                issued.get((key, "MEM_WRITE_MACRO", port, at, home["base_row"], 320, 1)) != 1):
            raise ValueError("wrong preloaded FP32 score write or premature readiness")


def verify_output_preload(unit, page, train, programs, windows, end, graph, issued=None):
    """Overlap a local raw BF16 QK or PV load with a retiring W8 AccStore.

    physical_trains already matches Load/Dequant by actual ordered queues,
    checks the two weight buffers and enforces Compute/Backend exclusion.
    The raw load consumes SR6/7. Its Compute uses the W8 weight SR again,
    so the final W8 Load must have drained, not just been issued.
    """
    load, cp, be = train
    at, compute = int(load["start"]), int(cp["start"])
    finish = int(be["start"])+int(be["count"])
    # Do not look past an intervening train, including one carried across C.
    local = [(owner, ld, c, b) for u, owner, ld, c, b in programs if u == unit]
    i, = [j for j, (_, ld, _, _) in enumerate(local) if int(ld["start"]) == at]
    if not i or i+1 == len(local):
        raise ValueError("missing W8 predecessor or reload for raw BF16 preload")
    p, old, last, store = local[i-1]
    old_at, last_at = int(old["start"]), int(last["start"])
    old_end = int(store["start"])+int(store["count"])
    raw = load["effective_weight_buffer"]
    activation = 24+2*(unit%2)
    prefix = [(ld, c) for owner, ld, c, _ in local[:i] if owner == page]
    if (len(prefix) != 12 or any(a["effective_weight_buffer"] == b["effective_weight_buffer"]
                                  for (a, _), (b, _) in zip(prefix, prefix[1:])) or
            any(int(c["start"]) < int(ld["start"])+325 for ld, c in prefix)):
        raise ValueError("incomplete W8 buffer rotation or undrained dequant before DirectOut")
    if (p != page or store["backend_op"] != "AccStore" or
            old["effective_weight_buffer"] == raw or
            last["activation_stream"] != "30" or int(old["weight_q_stream"]) != activation or
            int(last["count"]) != 320 or int(store["count"]) != 320 or
            not windows[page][1] <= old_at < old_at+325 <= last_at <= at or
            compute < last_at+320 or int(be["start"]) < old_end):
        raise ValueError("unsafe raw BF16 preload during W8 accumulation")
    owner, = [n for n in graph["nodes"] if n.get("mxm_unit") == unit and
              n["start"] <= at < compute < finish <= n["end"]]
    score = owner["name"].endswith(".qk0")
    count = 320 if score else 128
    if (be["backend_op"] != "DirectOut" or int(be["command_word"]) != (0 if score else 8192) or
            raw not in ("0", "1") or int(load["command_word"]) != 2*int(raw) or
            cp["effective_weight_buffer"] != raw or
            int(cp["command_word"]) != 2*activation+int(raw) or int(cp["activation_stream"]) != activation or
            int(cp["count"]) != count or int(be["count"]) != count or
            compute != at+322 or int(be["start"]) != compute+87 or finish+40 > end):
        raise ValueError("unexpected overlapping raw route or issue timing")
    if (not owner["name"].endswith((".qk0", ".pv")) or
            not windows[page][1] <= owner["start"] <= at < finish <= owner["end"] <= end-40):
        raise ValueError("raw load crosses a reservation or output page guard")
    if score:
        verify_preloaded_score(graph, issued, owner, load, cp, be)
    for u, _, ld, _, backend in programs:
        if u//2 != unit//2 or backend["backend_op"] != "DirectOut" or ld is load:
            continue
        if abs(int(ld["start"])-at) < 320:
            raise ValueError("conflicting raw BF16 SR6/7 load on same hemisphere")
    # In the mixed-width order, E1 and the two western units do not
    # participate in the narrow K0 stripe. Each intervening raw train
    # must reload and retire in its own epoch before the first K1 load.
    spare = unit != 0 and page == len(windows)-8 and narrow_opening(projection_pages(graph, windows))
    refresh_page = page+1+int(spare)
    j = i+1
    last_load, last_finish = at, finish
    while j < len(local) and local[j][3]["backend_op"] == "DirectOut":
        owner_page, ld, c, b = local[j]
        start, retire = int(ld["start"]), int(b["start"])+int(b["count"])
        bank = int(ld["effective_weight_buffer"])
        extra = spare and owner_page == page+1
        until = guard_cut(windows[refresh_page]) if extra else end
        count = int(c["count"])
        if ((owner_page != page and not extra) or start < windows[owner_page][1]
                or start < last_load+320 or bank not in (0, 1) or
                int(ld["command_word"]) != 2*bank or int(c["effective_weight_buffer"]) != bank or
                int(c["command_word"]) != 2*activation+bank or int(c["activation_stream"]) != activation or
                count not in (128, 320) or int(c["start"]) < start+322 or
                int(b["command_word"]) != (8192 if count == 128 else 0) or
                int(b["start"]) != int(c["start"])+87 or int(b["count"]) != count or
                int(b["start"]) < last_finish or retire+40 > until):
            raise ValueError("invalid intervening raw panel before W8 reload")
        matches = [n for n in graph["nodes"] if n.get("mxm_unit") == unit and
                   windows[owner_page][1] <= n["start"] <= start < retire <= n["end"] <= until and
                   n["name"].endswith(".pv" if count == 128 else ".qk0")]
        if len(matches) != 1 or any(u//2 == unit//2 and peer is not ld and
                direct["backend_op"] == "DirectOut" and abs(int(peer["start"])-start) < 320
                for u, _, peer, _, direct in programs):
            raise ValueError("invalid intervening direct refill")
        if count == 320:
            verify_preloaded_score(graph, issued, matches[0], ld, c, b)
        last_load, last_finish = start, retire
        j += 1
    if j == len(local):
        raise ValueError("missing fresh W8 load after raw BF16 preload")
    nxt, new, following, first = local[j]
    refresh = int(new["start"])
    # The first closing binding can share its physical stop with a second
    # binding. Keep the exact reload owner and check retirement against
    # the next distinct guard, just as for a standalone reload.
    reload_epochs = page_epochs(windows[refresh_page:])
    if (len(reload_epochs) < 2 or nxt != refresh_page or first["backend_op"] not in ("Store", "AccStore") or
            (spare and (first["backend_op"] != "AccStore" or int(first["acc_base_row"]) != 0)) or
            not windows[refresh_page][1] <= refresh-1 < refresh <= int(following["start"])-325 or
            int(first["start"])+int(first["count"]) > guard_cut(reload_epochs[1]) or
            new["effective_weight_buffer"] != raw or int(new["weight_q_stream"]) != activation or
            int(following["command_word"]) != 60+int(raw) or following["activation_stream"] != "30"):
        raise ValueError("missing fresh W8 load after raw BF16 preload")
    return dict(unit=unit, head=owner["name"], buffer=int(raw), load=at, compute=compute,
                w8_compute=last_at, w8_retired=old_end, reload=refresh,
                overlap=max(0, last_at+320-at))


def narrow_direct_overlap(programs, graph, windows, page, direct):
    """E0 alone owns the narrow W8 ACC. Verify the other three raw issue trains."""
    begin, end = windows[page][1], guard_cut(windows[page+1])
    e0 = [(int(c["start"]), int(c["start"])+int(c["count"]))
          for unit, p, _, c, b in programs if unit == 0 and p == page and b["backend_op"] != "DirectOut"]
    if len(e0) != 12 or any(u != 0 and p == page and b["backend_op"] != "DirectOut"
                            for u, p, _, _, b in programs):
        raise ValueError("narrow opening needs twelve E0 W8 blocks")
    users = direct_programs(graph, programs)
    owners = {(unit, int(ld["start"])): name for name, (unit, _, ld, _, _) in users.items()}
    nodes = {node["name"]: node for node in graph["nodes"]}
    result = []
    for unit, ld, cp, be in direct:
        load, compute = int(ld["start"]), int(cp["start"])
        count = int(cp["count"])
        finish = int(be["start"])+int(be["count"])
        if unit not in (1, 2, 3) or (unit, load) not in owners:
            raise ValueError("illegal direct engine in narrow opening")
        name = owners[unit, load]
        n = nodes[name]
        if (not begin <= n["start"] <= load < compute < finish <= n["end"] <= end
                or finish+40 > end or count not in (128, 320)
                or compute < load+322 or int(be["start"]) != compute+87
                or int(be["count"]) != count or int(cp["activation_stream"]) != 24+2*(unit%2)
                or int(be["command_word"]) != (8192 if count == 128 else 0)):
            raise ValueError("raw train crosses narrow opening or changes precision")
        # W0 and W1 share the raw 6/7 injection pair. E1 uses 26/27
        # for its activation while E0 consumes W8 24 and activation 30/31.
        for u, _, other, _, other_be in programs:
            if (u//2 == unit//2 and other is not ld and other_be["backend_op"] == "DirectOut"
                    and abs(int(other["start"])-load) < 320):
                raise ValueError("shared SR6/7 collision during narrow opening")
        overlap = sum(max(0, min(compute+count, hi)-max(compute, lo)) for lo, hi in e0)
        result.append(dict(unit=unit, name=name, load=load, compute=compute,
                           count=count, simultaneous_e0_compute=overlap))
    for unit in {x["unit"] for x in result}:
        local = [(p, ld, c, b) for u, p, ld, c, b in programs if u == unit]
        idx = [i for i, (p, _, _, _) in enumerate(local) if p == page]
        if not idx or idx[0] == 0 or idx[-1]+1 == len(local):
            raise ValueError("missing projection neighbor of a raw train")
        _, _, _, before = local[idx[0]-1]
        nxt, fresh, first, after = local[idx[-1]+1]
        if (int(before["start"])+int(before["count"]) > guard_cut(windows[page])
                or nxt != page+1 or int(fresh["start"]) <= windows[nxt][1]
                or int(first["start"]) < int(fresh["start"])+325
                or after["backend_op"] != "AccStore" or int(after["acc_base_row"]) != 0):
            raise ValueError("raw train bypassed a carried load or missing W8 refresh")
    return result


def check_output_wave(data, path, icu, graph, geometry, regions, issued):
    """Prove the K-major prefix against actual pages, not reported overlap."""
    windows = data["tracks"]["分页保护"]
    first = next(i for i, row in enumerate(geometry) if row[0] == "out")
    depth = 4
    narrow = narrow_opening(geometry)
    if ("ftlpu.plan.grouped_output_pipeline" not in text_file(path/"plan.mlir").splitlines()[0] or
            len(regions) != depth or first+2*depth > len(geometry) or
            len({r["first_node"] for r in regions}) != 1):
        raise ValueError("invalid grouped output policy or prefix")
    programs = physical_trains(icu, windows)
    stats = data["stats"]
    openings = {}
    if windows[first][1] == windows[first+1][1]:
        pair = [geometry[j][-1]["binding"] for j in (first, first+1)]
        matches = [p["opening_regions"] for p in stats["shared_page_guards"]
                   if p["bindings"] == pair and "opening_regions" in p]
        if len(matches) != 1 or len(matches[0]) != 2:
            raise ValueError("unverified shared opening")
        openings = dict(enumerate(matches[0]))
    open_columns = set()
    proof = []
    for index, region in enumerate(sorted(regions, key=lambda r: r["start"])):
        page = first+index
        family, col, k, words, units, tile = geometry[page]
        partial = narrow and index == depth-1
        if ((family, k, words, units) != ("out", 0, 12, 1 if partial else 4) or col in open_columns or
                geometry[page+depth][:5] != ("out", col, 12, 11, units) or
                region["node"] != tile["consumer_node"] or
                [region["start"], region["end"]] !=
                openings.get(index, [windows[page][1], guard_cut(windows[page+1])])):
            raise ValueError("incorrect grouped output page or activation boundary")
        open_columns.add(col)
        start, end = region["start"], region["end"]
        trains = [[] for _ in range(units)]
        direct = []
        held = {}
        for unit, owner, load, cp, be in programs:
            if owner != page:
                continue
            at = int(load["start"])
            finish = int(be["start"])+int(be["count"])
            if not start <= at < finish or at >= end:
                raise ValueError("unretired matrix train inside a grouped output prefix")
            frozen_tail = (page_guard() == 1 and end == windows[page+1][1]
                           and unit < units and be["backend_op"] == "AccStore" and len(trains[unit]) == words-1
                           and int(cp["start"])+320 <= end and finish == int(cp["start"])+320+87)
            if finish > end and not frozen_tail:
                # A retained panel is only legal at the transition from
                # the final opening stripe to the first closing stripe.
                # Its entire load train must still precede the guard.
                if (index+1 != depth or unit >= units or unit in held or len(trains[unit]) != words-1
                        or be["backend_op"] != "AccStore" or at+325 > end
                        or not windows[page+1][1] < int(cp["start"])
                        or int(cp["start"])+87+320 != finish):
                    raise ValueError("invalid retained opening panel")
                held[unit] = (load, cp)
            if be["backend_op"] == "DirectOut":
                direct.append((unit, load, cp, be))
            else:
                if unit >= units or int(be["acc_base_row"]) != index*320:
                    raise ValueError("incorrect grouped output accumulator")
                trains[unit].append((be["backend_op"], finish))
        if any([op for op, _ in train] != ["Store"]+["AccStore"]*(words-1) for train in trains):
            raise ValueError("incomplete grouped output accumulation")
        if held:
            if direct or len(held) != units or len({int(c["start"]) for _, c in held.values()}) != 1:
                raise ValueError("partial opening broadcast or live direct product")
            for u, (old, cp) in held.items():
                fresh = [(ld, c, b) for unit, owner, ld, c, b in programs
                         if unit == u and owner == page+1]
                if len(fresh) < 2:
                    raise ValueError("missing closing reload")
                ld, c, b = fresh[0]
                compute = int(cp["start"])
                if (b["backend_op"] != "AccStore" or int(b["acc_base_row"]) != 0
                        or int(ld["start"]) <= windows[page+1][1]
                        or ld["effective_weight_buffer"] == old["effective_weight_buffer"]
                        or fresh[1][0]["effective_weight_buffer"] != old["effective_weight_buffer"]
                        or int(fresh[1][0]["start"])+5 < compute+320
                        or int(c["start"])-compute < 320
                        or int(c["activation_stream"]) != int(cp["activation_stream"])):
                    raise ValueError("closing page overwrites retained opening panel")
        retired = max(train[-1][1] for train in trains)
        preloads = []
        if partial:
            stats["narrow_direct_products"] = narrow_direct_overlap(
                programs, graph, windows, page, [x for x in direct if x[0] >= units])
        for unit, load, cp, be in direct:
            if partial and unit >= units:
                continue
            if int(be["start"])+int(be["count"])+40 > end:
                raise ValueError("direct product crosses output page guard")
            if int(load["start"]) < retired+40:
                preloads.append(verify_output_preload(
                    unit, page, (load, cp, be), programs, windows, end, graph, issued))
        proof.append(dict(binding=windows[page][2], column=col, start=start,
                          retired=retired, end=end, direct_products=len(direct), preloads=preloads,
                          retained_opening_units=sorted(held)))
    stats["output_accumulation_epochs"] = proof


def check_mixed_raw_port(side, stream, start, width, source, dest, at, count):
    """A delay3 stream and a regular write must not meet on any MAX slice."""
    if dest <= source:
        return None
    # A forward read injects after its source group. The first
    # possible sink is the following group, one cycle later.
    first = start + dest - source
    minimum = None
    for sl in range(20):
        begin = first + 3*sl
        tap = at + sl
        if begin < tap+count and tap < begin+width:
            raise ValueError(f"raw read crosses {side} {stream} write at {at} on SL{sl}")
        gap = max(begin-tap-count, tap-begin-width)
        minimum = gap if minimum is None else min(minimum, gap)
    return minimum


def check_mixed_raw_streams(issued, programs):
    """Verify the actual raw and ordinary MEM trains on SR6/7, on both hemispheres."""
    from collections import Counter, defaultdict
    loads = Counter(("EW"[unit//2], int(load["start"]), f"E{byte}")
                    for unit, _, load, _, be in programs if be["backend_op"] == "DirectOut"
                    for byte in (6, 7))
    reads, writes = defaultdict(list), defaultdict(list)
    for ((side, sl, _), opcode, port, at, _, count, _), n in issued.items():
        if port not in ("E6", "E7"):
            continue
        group = sl//4
        if n != 1:
            raise ValueError("duplicate raw stream command")
        if opcode == "MEM_READ_MACRO":
            key = (side, at+12-group, port)
            if count != 320 or loads.pop(key, 0) != 1:
                raise ValueError("unmatched BF16 panel on SR6/7")
            reads[side, port].append((at, count, group))
        elif opcode == "MEM_WRITE_MACRO":
            writes[side, port].append((group, at, count))
        else:
            raise ValueError("unknown command on shared BF16 streams")
    if loads:
        raise ValueError("missing BF16 panel on SR6/7")
    gaps = [check_mixed_raw_port(*key, *r, *w) for key in reads
            for r in reads[key] for w in writes[key]]
    return dict(raw_reads=sum(map(len, reads.values())), writes=sum(map(len, writes.values())),
                min_gap=min((g for g in gaps if g is not None), default=None))


def verify_raw_loads(programs):
    """All DirectOut units on one side consume the same two SRs for a full panel."""
    last = {}
    for unit, _, load, _, backend in sorted(programs, key=lambda x: int(x[2]["start"])):
        if backend["backend_op"] != "DirectOut":
            continue
        side, begin = unit//2, int(load["start"])
        if begin < last.get(side, 0):
            raise ValueError("overlapping direct loads on shared raw streams")
        last[side] = begin+320


def verify_score_arrivals(train, qk, captures, homes, issued):
    """Match the two distinct DirectOut input phases on MAX to the emitted MEM reads."""
    if len(captures) != 2:
        raise ValueError("incomplete score operands")
    unit, _, load, compute, _ = train
    q_at, k_at = int(load["start"]), int(compute["start"])
    if (unit != qk["mxm_unit"] or k_at < q_at+322 or int(compute["count"]) != 320
            or qk["start"] > q_at or k_at+320+87 > qk["end"]):
        raise ValueError("wrong score phase")
    side = "EW"[unit//2]
    first = []
    for (node, ready), phase, sr, step in zip(captures, (q_at, k_at), (6, 24+2*(unit%2)), (-1, 1)):
        home = homes[f"graph.{node['node']}:0"]
        slices, banks = home["slices"], home["banks"]
        if len(slices) != 2 or len(set(slices)) != 2 or len(banks) != 1 or home["rows"] != 320:
            raise ValueError("incomplete score capture")
        address = home["base_row"]+(319 if step < 0 else 0)
        reads = []
        for byte, sl in enumerate(slices):
            at = phase-(12-sl//4)
            port = side, sl, banks[0]
            if issued.get((port, "MEM_READ_MACRO", f"E{sr+byte}", at, address, 320, step)) != 1:
                raise ValueError(f"missing score input phase at {node['name']} {port}")
            reads.append(at)
        if min(reads) < max(ready, qk["start"]):
            raise ValueError("score read crossed its producer")
        if ready > qk["start"] and (step < 0 or min(reads) < ready+40):
            raise ValueError("score input lacks capture drain")
        first.append(min(reads))
    return first


def check_cross_stage(data, path, icu):
    """Check the two physical overlaps and the early O K-page operands."""
    from bisect import bisect_right

    stats = data["stats"]
    overlap = stats["cross_stage"]
    graph = graph_plan(path)
    windows = data["tracks"]["分页保护"]
    starts = [end for _, end, _ in windows]
    geometry = projection_pages(graph, windows)
    epoch_labels = {end: label for _, end, label in page_epochs(windows)}
    homes = {x["name"]: x for x in graph["memory_resource_allocations"]}
    trace = text_file(path/"decoder_layer.schedule.mlir")
    spans = {name: (int(a), int(b)) for b, name, a in re.findall(
        r'end = (\d+) : i64, name = "([^"]+)", start = (\d+) : i64', trace)}
    writes, operands, inputs, issued = head_operands(icu, read=operand_rows(icu, graph, rows))
    stats["rotary_captures"] = verify_rotary_captures(path, icu, graph, spans, homes, writes, issued)
    if not overlap["qkv_qk"] or not overlap["output_softmax"]:
        raise ValueError("missing cross-stage Compute overlap")
    regions = [r for r in graph["physical_schedule"]["regions"]
               if r.get("role") == "first_k_during_attention"]
    wave = [r for r in graph["physical_schedule"]["regions"]
            if r.get("role") == "output_accumulation_epoch"]
    if wave:
        if regions:
            raise ValueError("overlapping single and grouped output policies")
        check_output_wave(data, path, icu, graph, geometry, wave, issued)
    elif not regions:
        raise ValueError("missing overlapped first K page")
    for region in regions:
        epoch = bisect_right(starts, region["start"])-1
        if (epoch < 0 or epoch+1 >= len(windows) or geometry[epoch][0] != "out"
                or geometry[epoch][2] != 0 or region["start"] != starts[epoch]
                or not region["start"] < region["end"] < region["tail_end"]
                or region["tail_end"] != guard_cut(windows[epoch+1])):
            raise ValueError("wrong output overlap epoch")
    # Allow direct jobs in released slots on any page. Check each physical
    # queue, buffer and ACC lifetime instead of reserving a whole page.
    verify_output_retirement(data, path, icu, require_carry="--require-output-retirement" in sys.argv[4:])

    # Count physical head pairs already live before the final V page.
    # This is input readiness only. SR/queue availability can reduce it.
    pairs = {}
    for n in graph["nodes"]:
        if not n["name"].endswith(".qk0") or "mxm_unit" not in n:
            continue
        h = int(re.search(r"\.h(\d+)\.", n["name"])[1])
        pairs[h] = (max(spans[f"{p}_mm_rope.t0.h{h}.token_major"][1] for p in "qk"),
                    n["mxm_unit"])
    # Locate the actual guard for each early score. Check both input
    # captures, the full direct train and every WS issue on that engine.
    last_v = max(i for i, t in enumerate(geometry) if t[0] == "v")
    v_start = starts[last_v]
    ready = {h: unit for h, (t, unit) in pairs.items() if t <= v_start}
    stats["paired_inputs_before_final_v"] = sorted(ready)
    stats["qk_units_before_final_v"] = [list(ready.values()).count(u) for u in range(4)]
    # In an all-of group the first V stripe begins at C, while the
    # producer of the final V result is the last K stripe of this band.
    members = next((group for last, group in shared_groups(windows, geometry)
                    if last == last_v), (last_v,))
    span_v = [spans[graph["nodes"][geometry[i][-1]["consumer_node"]]["name"]+".linear_projection"]
              for i in members]
    v_end = span_v[-1][1]
    if (span_v[0][0] != v_start or v_end > guard_cut(windows[last_v+1])
            or any(a >= b for a, b in span_v)
            or any(a >= c or b >= d for (a, b), (c, d) in zip(span_v, span_v[1:]))):
        raise ValueError("invalid final V projection rendezvous")
    early = [n for n in graph["nodes"] if "mxm_unit" in n and n["start"] < v_end]
    if not early:
        raise ValueError("no early QK")
    direct = direct_programs(graph, physical_trains(icu, windows))
    # The reversed Q word enters the WS buffer at Load. K first enters
    # the activation port at Compute. Check both byte planes of every
    # head, including the intervening FIFO drain when those phases overlap.
    verify_raw_loads(direct.values())
    stats["mixed_raw_ports"] = check_mixed_raw_streams(issued, direct.values())
    score_reads = {}
    by_name = {n["name"]: n for n in graph["nodes"]}
    for head in range(56):
        key = f"joint.b0.h{head}.q0.qk0"
        captures = [f"{p}_mm_rope.t0.h{head}.token_major" for p in "qk"]
        score_reads[head] = verify_score_arrivals(
            direct[key], by_name[key], [(by_name[k], spans[k][1]) for k in captures], homes, issued)
    stats["score_phase_overlap"] = []
    before, contexts = [], []
    for n in early:
        head = int(re.search(r"\.h(\d+)\.", n["name"])[1])
        epoch = bisect_right(starts, n["start"])-1
        if epoch < 0 or epoch > last_v:
            raise ValueError("QK outside projection page")
        begin = starts[epoch]
        end = v_end if epoch == last_v else guard_cut(windows[epoch+1])
        is_pv = n["name"].endswith(".pv")
        if is_pv:
            # Actual value word and two probability bytes are checked
            # against the last writer below, including heads split across V panels.
            ready_at = spans[f"joint.b0.h{head}.q0.softmax.q0.token_major"][1]
            contexts.append(dict(head=head, binding=epoch_labels[starts[epoch]], unit=n["mxm_unit"],
                                 begin=n["start"], end=n["end"]))
        elif n["name"].endswith(".qk0"):
            ready_at = spans[f"q_mm_rope.t0.h{head}.token_major"][1]
            k_end = spans[f"k_mm_rope.t0.h{head}.token_major"][1]
            if k_end > n["start"]:
                q_issue, k_issue = score_reads[head]
                stats["score_phase_overlap"].append(dict(
                    head=head, begin=n["start"], q_read=q_issue, k_ready=k_end, k_read=k_issue))
        else:
            raise ValueError("unexpected direct consumer")
        if n["end"] > end or ready_at > n["start"]:
            raise ValueError("direct train crossed a producer or page guard")
        if n["name"] not in direct:
            raise ValueError("missing early direct product")
        if not is_pv and epoch < last_v:
            before.append(dict(head=head, binding=epoch_labels[starts[epoch]], unit=n["mxm_unit"],
                               begin=n["start"], end=n["end"]))
    stats["pv_during_projection"] = contexts
    stats["qk_before_final_v"] = before
    stats["qk_on_value_page"] = [n["name"] for n in early if n["start"] >= v_start and n["name"].endswith(".qk0")]
    regions = [r for r in graph["physical_schedule"]["regions"]
               if r.get("role") == "head_in_projection_epoch"]
    for r in regions:
        idx = bisect_right(starts, r["start"])-1
        if idx == last_v and (r["resource"] not in range(6) or r["end"]+40 > v_end):
            raise ValueError("invalid final V reservation")
        if idx < 0 or idx > last_v or r["start"] < starts[idx]+40 or r["end"]+40 > guard_cut(windows[idx+1]):
            raise ValueError("head train straddles physical page boundary")
    stats["early_projection_jobs"] = len(regions)
    stats["early_jobs_by_kind"] = {
        "direct": sum(r["resource"] in range(4) for r in regions),
        "sxm": sum(r["resource"] == 4 for r in regions),
        "nvx2": sum(r["resource"] == 5 for r in regions)}
    if "--require-head-epochs" in sys.argv[4:]:
        if not before or not all(stats["early_jobs_by_kind"].values()) or not overlap["qkv_softmax"]:
            raise ValueError("missing early QK, capture or softmax overlap")
    # Verify the additional lifetimes created when the ready list issues
    # a later QK before an earlier head. Check the last physical writer
    # independently on each input byte and on all four score bytes.
    dual_lanes = {head: lane for pair in stats.get("dual_softmax_heads", ())
                  for lane, head in enumerate(pair)}
    max_lanes = {head: pos for group in stats.get("quad_max_heads", ())
                 for pos, head in enumerate(group)}
    def direct_source(node, side, sr, begin, end, span, stride):
        home = homes[f"graph.{node['node']}:0"]
        for plane, sl in enumerate(home["slices"]):
            key = (side, sl, home["banks"][0])
            base = home["base_row"]
            address = base + (319 if stride == -1 else 0)
            matches = [at for at, addr, step in operands[key, ("E" if sr < 32 else "W")+str(sr%32+plane)]
                       if begin <= at < end and addr == address and step == stride]
            if len(matches) != 1:
                raise ValueError(f"wrong operand address at {node['name']} {key}")
            prior = [(a, b, addr, count, step) for a, b, addr, count, step in writes[key]
                     if a < matches[0]+320 and min(addr, addr+(count-1)*step) < base+320
                     and max(addr, addr+(count-1)*step) >= base]
            if not prior:
                raise ValueError("missing physical word")
            a, b, addr, count, step = max(prior)
            if not (span[0] <= a and b <= span[1] and b <= matches[0] and
                    (addr, count, step) == (base, 320, 1)):
                raise ValueError(f"wrong last writer at {node['name']} {key}")
    for head in range(56):
        stem = f"joint.b0.h{head}.q0."
        node = by_name[stem+"qk0"]
        unit = node["mxm_unit"]
        for operand, port in (("q", 6), ("k", 24+2*(unit%2))):
            name = f"{operand}_mm_rope.t0.h{head}.token_major"
            direct_source(by_name[name], "EW"[unit//2], port,
                          node["start"], node["end"], spans[name], -1 if operand == "q" else 1)
        scale = by_name[stem+"softmax.q0.scale"]
        score_port = 40 if scale["nominal_start"] in stats.get("paired_score_accepts", ()) else 32
        if head in dual_lanes:
            score_port = 32+2*stats["dual_softmax_input_pairs"][str(head)][0]
        direct_source(node, "E", score_port, scale["nominal_start"], scale["nominal_end"],
                      (node["start"], node["end"]), 1)
        if head in max_lanes:
            exp = by_name[stem+"softmax.q0.exp"]
            direct_source(node, "E", 32+4*dual_lanes[head], exp["nominal_start"],
                          exp["nominal_end"], (node["start"], node["end"]), 1)
    # A score can be correct even if the probability FIFO recycles a
    # different head's rows. Verify both byte planes before the SXM and
    # again on the real hemisphere of the subsequent reversed PV load.
    probabilities = {}
    prob_sides = probability_fifo_sides(path)
    stats["probability_fifo_west"] = sum(x == "W" for x in prob_sides.values())
    fifo = []
    for side in "EW":
        for x in rows(icu/f"sxm_transpose_{side}.icu.csv"):
            if x["opcode"] == "SXM_FIFO_TRANSPOSE":
                ports = dict(re.findall(r"(\w+)=(\d+)", x["details"]))
                fifo.append((side, int(x["start_cycle"]), int(ports["source_stream_base"]),
                             int(ports["destination_stream_base"]), int(ports["output_offset"])))
    used_fifo = set()
    probability_returns = 0
    for head in range(56):
        stem = f"joint.b0.h{head}.q0."
        prob = by_name[stem+"softmax.q0.prob"]
        token = stem+"softmax.q0.token_major"
        lo, hi = spans[token]
        pv = by_name[stem+"pv"]
        home = homes[f"graph.{prob['node']}:0"]
        captured = homes[f"graph.{by_name[token]['node']}:0"]
        if any(len(h["slices"]) != 2 or len(h["banks"]) != 1 or h["rows"] != 320
               for h in (home, captured)):
            raise ValueError("incomplete BF16 probability plane")
        # A mirrored probability can be drained from either side. Use
        # the chosen Plan contract, then verify both bytes on that side.
        side = prob_sides[head]
        capture = by_name[token]
        if (capture["capture_hemisphere"] != {"E": "east", "W": "west"}[side] or
                not capture["direct_fifo_capture"] or capture["fifo_zero_rows"] or
                capture["source_runs"] != 1 or captured["side"] != "both"):
            raise ValueError("probability FIFO declaration and physical capture differ")
        selected = [(t, src, dst, delay) for h, t, src, dst, delay in fifo
                    if h == side and lo <= t and t+delay+320 <= hi]
        if len(selected) != 1 or (side, selected[0][0]) in used_fifo:
            raise ValueError(f"missing or ambiguous probability FIFO at {token}")
        t, port, dst, delay = selected[0]
        used_fifo.add((side, t))
        if ((port not in (14, 16, 22) and (side, port, dst) != ("W", 18, 36))
                or not 32 <= dst < 63 or delay != 321):
            raise ValueError("invalid probability FIFO ports or delay")
        for byte, sl in enumerate(home["slices"]):
            key = side, sl, home["banks"][0]
            at = t-12+sl//4
            if issued[key, "MEM_READ_MACRO", f"E{port+byte}", at, home["base_row"], 320, 1] != 1:
                raise ValueError(f"incorrect probability FIFO source at {token}")
        owner = "EW"[pv["mxm_unit"]//2]
        probability_returns += verify_head_return(capture, captured, {owner}, issued, side, t, dst, delay)
        direct_source(prob, side, port, lo, hi, (prob["nominal_start"], prob["nominal_end"]), 1)
        direct_source(by_name[token], "EW"[pv["mxm_unit"]//2], 6,
                      pv["start"], pv["end"], (lo, hi), -1)
        probabilities[head] = (lo, hi, pv["start"])
    stats["probability_verified_planes"] = len(probabilities)*4
    stats["probability_fifo_returns"] = probability_returns
    # The V FIFO can produce different views for adjacent PV heads. A
    # return may lose a leg only if every one of those heads agrees.
    eligible = {f"{family}_mm_rope.t0.h{h}.token_major" for family in "qk" for h in range(56)}
    eligible.update(f"joint.b0.h{h}.q0.softmax.q0.token_major" for h in range(56))
    for base in range(0, 56*128, 320):
        name = f"joint.b0.value.t0.c{base}"
        eligible.add(name)
        node = by_name[name]
        if "fifo_consumer_hemisphere" not in node:
            continue
        side = {"east": "E", "west": "W"}[node["capture_hemisphere"]]
        lo, hi = spans[name]
        selected = [(t, dst, delay) for h, t, src, dst, delay in fifo
                    if h == side and lo <= t and t+delay+320 <= hi]
        if len(selected) != 1 or (side, selected[0][0]) in used_fifo:
            raise ValueError(f"missing or ambiguous V FIFO at {name}")
        t, dst, delay = selected[0]
        used_fifo.add((side, t))
        width = min(320, 56*128-base)
        owners = {"EW"[by_name[f"joint.b0.h{h}.q0.pv"]["mxm_unit"]//2]
                  for h in range(base//128, (base+width-1)//128+1)}
        off = part = 0
        while off < width:
            dest = homes[f"graph.{node['node']}:{part}"]
            if not 0 < dest["rows"] <= width-off:
                raise ValueError("invalid V return segment")
            verify_head_return(node, dest, owners, issued, side, t, dst, delay, off)
            off += dest["rows"]
            part += 1
    selected = [n for n in graph["nodes"] if "fifo_consumer_hemisphere" in n]
    if any(n["name"] not in eligible or n["fifo_consumer_hemisphere"] not in ("east", "west")
           or not n.get("direct_fifo_capture") for n in selected):
        raise ValueError("unverified single-sided FIFO return")
    stats["single_side_head_returns"] = dict(
        local=sum(n["capture_hemisphere"] == n["fifo_consumer_hemisphere"] for n in selected),
        remote=sum(n["capture_hemisphere"] != n["fifo_consumer_hemisphere"] for n in selected))

    def softmax_sources(head):
        # Check the last writer of every FP32 input plane. A scalar
        # feedback result is read once or broadcast with zero stride.
        label = f"joint.b0.h{head}.q0.softmax.q0."
        count = 0
        edges = [
                ("scale", "exp", 0, 320, 320), ("max", "exp", 4, 1, 320),
                ("sum", "inverse", 0, 1, 1), ("exp", "prob", 0, 320, 320),
                ("inverse", "prob", 4, 1, 320)]
        if head in dual_lanes:
            if by_name[label+"inverse"]["nominal_start"] in shared_inverses:
                edges.append(("sum", "inverse", 4, 1, 1))
            base = 2*stats["dual_softmax_input_pairs"][str(head)][1]
            prob_base = quad_probability_inputs.get(head, base)
            edges = [(src, dst, port+(prob_base if dst == "prob" else base), width, beats)
                     for src, dst, port, width, beats in edges]
            if head in max_lanes:
                # QK is read directly for both frames (verified above).
                # There is no intermediate score store or score-plane read.
                edges = [edge for edge in edges if edge[1] != "exp"]
                edges.append(("max", "exp", 28 if dual_lanes[head] else 8, 1, 320))
                count += 4
        elif "strict_columns" in stats:
            edges.append(("sum", "inverse", 16, 1, 1))
        for src, dst, port, width, beats in edges:
            p, c = by_name[label+src], by_name[label+dst]
            home = homes[f"graph.{p['node']}:0"]
            base = home["base_row"]
            if len(home["slices"]) != 4 or len(home["banks"]) != 1:
                raise ValueError("invalid FP32 softmax layout")
            if dst == "exp" and p["nominal_start"] in stats.get("paired_score_accepts", ()):
                port += 16
            west = port >= 16
            for byte, sl in enumerate(home["slices"]):
                key = ("W" if west else "E", sl, home["banks"][0])
                matches = [t for t, n, addr, step in inputs[key, f"W{port+byte}"]
                           if c["nominal_start"] <= t < c["nominal_end"] and n == beats
                           and addr == base and (beats == 1 or step == int(width > 1))]
                if len(matches) != 1:
                    raise ValueError(f"invalid softmax source {label}{src} {key}")
                at = matches[0]
                prior = [x for x in writes[key] if x[0] < at+beats and
                         min(x[2], x[2]+(x[3]-1)*x[4]) < base+width and
                         max(x[2], x[2]+(x[3]-1)*x[4]) >= base]
                if not prior:
                    raise ValueError(f"missing softmax producer {label}{src}")
                a, b, addr, n, step = max(prior)
                if not (p["nominal_start"] <= a and b <= p["nominal_end"] and
                        b <= at and addr == base and n == width and
                        (width == 1 or step == 1)):
                    raise ValueError(f"softmax operand overwritten {label}{src} {key}")
                count += 1
        return count

    import h3_strict_columns
    quad_probability_inputs = {
        head: 2*h3_strict_columns.quad_probability_ports(index)[0]
        for group in stats.get("quad_probability_heads", ()) for index, head in enumerate(group)}
    shared_inverses = {by_name[f"joint.b0.h{a}.q0.softmax.q0.inverse"]["nominal_start"]
                       for a, b in stats.get("dual_softmax_heads", ())
                       if by_name[f"joint.b0.h{a}.q0.softmax.q0.inverse"]["nominal_start"] ==
                          by_name[f"joint.b0.h{b}.q0.softmax.q0.inverse"]["nominal_start"]}
    stats["softmax_verified_input_planes"] = sum(softmax_sources(h) for h in range(56))
    # Expose when both input words were complete as well as the
    # actual start of Compute. No timeline envelope is a Compute slot.
    # Decode the real V panel boundaries. A 128-row head may straddle
    # two 320-row words. The FIFO splits those words again at output
    # ownership boundaries, so derive the subranges from physical homes.
    def value_ready(head, pv, compute):
        side, local = divmod(pv["mxm_unit"], 2)
        ready, covered = 0, 0
        lo, hi = head*128, (head+1)*128
        for word in range(lo//320, (hi-1)//320+1):
            base = word*320
            panel = f"joint.b0.value.t0.c{base}"
            node = by_name[panel]["node"]
            start, end = spans[panel]
            part = 0
            while base < min(hi, word*320+320):
                home = homes[f"graph.{node}:{part}"]
                part += 1
                limit = base+home["rows"]
                if limit <= base or limit > word*320+320 or len(home["slices"]) != 2:
                    raise ValueError("invalid value panel geometry")
                first, last = max(lo, base), min(hi, limit)
                if first < last:
                    ready = max(ready, end)
                    covered += last-first
                    for plane, sl in enumerate(home["slices"]):
                        key = ("EW"[side], sl, home["banks"][0])
                        sr = f"E{24+2*local+plane}"
                        address = home["base_row"]+first-base
                        issue = compute+first-lo-12+sl//4
                        if inputs[key, sr].count((issue, last-first, address, 1)) != 1:
                            raise ValueError(f"wrong V operand at head {head} {key}")
                        earlier = [r for r in writes[key] if r[0] < issue+last-first
                                   and min(r[2], r[2]+(r[3]-1)*r[4]) < address+last-first
                                   and max(r[2], r[2]+(r[3]-1)*r[4]) >= address]
                        if not earlier:
                            raise ValueError("missing V producer")
                        a, b, addr, count, stride = max(earlier)
                        if not (start <= a < b <= end and b <= issue and addr == home["base_row"]
                                and count == home["rows"] and stride == 1):
                            raise ValueError(f"V overwritten before PV at head {head} {key}")
                base = limit
        if covered != 128 or ready > pv["start"]:
            raise ValueError(f"PV operand not ready at head {head}")
        return ready

    table = []
    for head in range(56):
        stem = f"joint.b0.h{head}.q0."
        item = dict(head=head, q_ready=spans[f"q_mm_rope.t0.h{head}.token_major"][1],
                    k_ready=spans[f"k_mm_rope.t0.h{head}.token_major"][1])
        for part in ("qk0", "pv"):
            n = by_name[stem+part]
            unit = n["mxm_unit"]
            cp = direct[n["name"]][3]
            t = int(cp["start"])
            item.update({part+"_unit": ("E0", "E1", "W0", "W1")[unit],
                         part+"_compute": t, part+"_compute_end": t + int(cp["count"]),
                         part+"_page": epoch_labels[starts[bisect_right(starts, t)-1]]})
        ops = [(a, b) for a, b, name in data["tracks"]["Softmax"]
               if name.startswith(stem+"softmax.")]
        if len(ops) != 4:
            raise ValueError("missing per-head softmax")
        item.update(softmax_begin=min(a for a, _ in ops), softmax_end=max(b for _, b in ops))
        if not (max(item["q_ready"], item["k_ready"]) <= item["qk0_compute"] <
                item["qk0_compute_end"] <= item["softmax_begin"] <
                item["softmax_end"] <= item["pv_compute"]):
            raise ValueError("incorrect ready/consume order")
        item["v_ready"] = value_ready(head, by_name[stem+"pv"], item["pv_compute"])
        begin, end, consume = probabilities[head]
        if not item["softmax_end"] <= begin < end <= consume <= item["pv_compute"]:
            raise ValueError("incorrect probability FIFO or PV order")
        item.update(probability_fifo_start=begin, probability_ready=end, pv_start=consume,
                    probability_wait=begin-item["softmax_end"], pv_wait=consume-max(end, item["v_ready"]))
        table.append(item)
    stats["value_verified_byte_rows"] = len(table)*128*2
    stats["head_schedule"] = table
    # A context train alone can lie in the V envelope without any
    # active matrix overlap. Count the real per-head Compute intervals.
    concurrent = []
    qkv = [(int(op["start"]), int(op["start"])+int(op["count"]))
           for _, page, _, op, be in physical_trains(icu, windows)
           if be["backend_op"] != "DirectOut" and geometry[page][0] != "out"]
    # Charge a head only on actual concurrent Compute/column issues.
    # In particular, don't include idle time between split softmax frames.
    projection = np.zeros(stats["cycles"], dtype=bool)
    vector = np.zeros_like(projection)
    for a, b in qkv:
        projection[a:b] = True
    for a, b in data["tracks"]["VXM 算术"]:
        vector[a:b] = True
    for item in table:
        def shared(part):
            lo, hi = item[part+"_compute"], item[part+"_compute_end"]
            return int(projection[lo:hi].sum())
        score, context = shared("qk0"), shared("pv")
        stem = f'joint.b0.h{item["head"]}.q0.softmax.'
        phases = [(a, b) for a, b, name in data["tracks"]["Softmax"] if name.startswith(stem)]
        arithmetic = sum(int((projection[a:b] & vector[a:b]).sum()) for a, b in phases)
        item.update(qkv_overlap_qk=score, qkv_overlap_pv=context, qkv_overlap_softmax=arithmetic)
        if item["pv_compute_end"] <= v_end and score and context and item["softmax_end"] <= item["pv_start"]:
            concurrent.append(dict(head=item["head"], qk_compute=score, pv_compute=context))
    if "--require-early-score-wave" in sys.argv[4:]:
        # Preserve the leading-wave gate even if the ready list changes
        # the head order. Never substitute a later head for a missed one.
        first = sorted(table, key=lambda x: (x["qk0_compute"], x["head"]))
        if (not all(item["qkv_overlap_qk"] for item in first[:4]) or
                not all(item["qkv_overlap_softmax"] and item["qkv_overlap_pv"] for item in first[:2])):
            raise ValueError("missing leading score wave or concurrent context consumption")
    stats["heads_during_qkv"] = concurrent
    if "--require-cross-page-pv" in sys.argv[4:]:
        if (not contexts or not concurrent or not overlap["qkv_pv"] or
                stats.get("identity_multiplies_elided") != 112*320):
            raise ValueError("missing early PV Compute or direct feedback")
    stats["qk_verified_planes"] = 56*8


def projection_pages(graph, windows):
    """Use linked binding identities, never the ordinal of a family in the old plan."""
    placements = {x["binding"]: x for x in graph["weight_page_placements"]}
    nodes = {n["node"]: n for n in graph["nodes"] if n.get("native_projections")}
    result = []
    covered = {}
    for _, _, label in windows:
        binding = int(label.removeprefix("binding "))
        if binding not in placements:
            raise ValueError("duplicate or unknown weight page")
        tile = placements.pop(binding)
        node = nodes.pop(tile["consumer_node"], None)
        match = node and re.fullmatch(r"to_(q|k|v|out)\.columns(\d+)\.kpage(\d+)\.page0", node["name"])
        if not match:
            raise ValueError("invalid weight page consumer")
        family, col, start = match[1], int(match[2]), int(match[3])
        width, inner = (5376, 7168) if family == "out" else (7168, 5376)
        live = min(1280, width-col)
        k = (inner+319)//320
        first = start//320
        if col%1280 or live <= 0 or start%320 or first != covered.get((family, col), 0):
            raise ValueError("missing or reordered K contribution")
        cfg, = node["native_projections"]
        physical = ((live+639)//640)*640
        words = cfg["k"]//320
        if (cfg["kind"] != "linear" or cfg["weight_dtype"] != "i8" or cfg["m"] != 320
                or cfg["n"] != physical or cfg["k"]%320 or not 0 < words <= k-first
                or cfg["rhs_scale_block_count"] != words*(physical//320)
                or tile["slices"] != list(range(20, 28)) or tile["rows"] != words*physical//16):
            raise ValueError("invalid MAX W8 projection geometry")
        covered[family, col] = first+words
        result.append((family, col, first, words, (live+319)//320, tile))
    expected = {(family, col): 23 if family == "out" else 17
                for family in ("q", "k", "v", "out")
                for col in range(0, 5376 if family == "out" else 7168, 1280)}
    if nodes or placements or covered != expected:
        raise ValueError("incomplete W8 projection coverage")
    return result


def verify_grouped_qkv(root, windows=None):
    """Report the order of whole bands. Verify every physical K subset in order."""
    graph = graph_plan(root)
    if windows is None:
        windows = [(0, 0, f"binding {t['binding']}") for t in
                   sorted(graph["weight_page_placements"], key=lambda x: x["consumer_node"])]
    return [(family, col) for family, col, first, *_ in projection_pages(graph, windows)
            if family != "out" and first == 0]


def verify_late_context_words(graph, pages, guards, captures, fetches, queues, icu):
    """Prove a PV -> SXM -> O word deferred into its first shared K epoch."""
    from collections import Counter

    placements = Counter((r["node"], r["start"], r["end"])
                         for r in graph["physical_schedule"]["regions"]
                         if r.get("role") == "closing_word_capture")
    nodes = {n["name"]: n for n in graph["nodes"]}
    homes = {h["name"]: h for h in graph["memory_resource_allocations"]}
    geometry = projection_pages(graph, pages)
    fifos = None
    used, proof = set(), []
    for k, (lo, hi) in sorted(captures.items()):
        # A K1 capture in a K0 epoch is not late. Bind each word to
        # the first page that actually consumes its reduction range.
        page = next(i for i, (family, _, offset, width, _, _) in enumerate(geometry)
                    if family == "out" and offset <= k < offset+width)
        begin, stop, _ = pages[page]
        if hi <= begin or page+1 >= len(pages) or pages[page+1][:2] != pages[page][:2]:
            continue
        ids = [geometry[i][-1]["binding"] for i in (page, page+1)]
        shared = [g for g in guards if g["guard"] == [begin, stop] and g["bindings"] == ids]
        if len(shared) != 1:
            raise ValueError("missing shared context rendezvous")
        ready = shared[0]["ready"]
        closing = geometry[page][2] != 0
        name = f"joint.b0.output.t0.c{320*k}"
        node = nodes[name]
        home = homes[f"graph.{node['node']}:0"]
        if closing:
            placements[node["node"], lo, hi] -= 1
        floor = ready if closing else stop
        if (not node.get("direct_fifo_capture") or node.get("fifo_zero_rows") != 0
                or node.get("fifo_consumer_hemisphere") or home["rows"] != 320
                or not floor+40 <= lo < hi):
            raise ValueError("invalid deferred context start or layout")
        if (set(fetches[k]) != {(s, b) for s in "EW" for b in (0, 1)}
                or hi+40 > min(fetches[k].values())):
            raise ValueError("incomplete deferred context drain before first activation")
        if fifos is None:
            issued = head_operands(icu)[3]
            fifos = [(side, int(op["start_cycle"]), op["details"]) for side in "EW"
                     for op in rows(icu/f"sxm_transpose_{side}.icu.csv")
                     if op["phase"] == "execution" and op["opcode"] == "SXM_FIFO_TRANSPOSE"]
        side = {"east": "E", "west": "W"}[node["capture_hemisphere"]]
        events = [(t, d) for h, t, d in fifos if h == side and lo <= t and t+321+320 <= hi]
        if len(events) != 1 or (side, events[0][0]) in used:
            raise ValueError("ambiguous deferred context FIFO")
        t, details = events[0]
        used.add((side, t))
        fields = dict(re.findall(r"(\w+)=(\d+)", details))
        src, dst, delay = (int(fields[key]) for key in
                           ("source_stream_base", "destination_stream_base", "output_offset"))
        if (t <= ready or not 0 <= src < 31 or
                t+delay+14+max(home["slices"])//4+320+20 != hi):
            raise ValueError("incorrect deferred context FIFO timing")
        verify_head_return(node, home, {"E", "W"}, issued, side, t, dst, delay)

        def packet(key, at, count):
            # Same-queue macros cannot interleave, even at disjoint
            # addresses. Closing WS reads incur two extra cycles per SL.
            if at < lo or at+count > hi:
                raise ValueError("context MEM packet outside capture")
            matching = 0
            for start, end, op, stream, _, _, _ in queues[key]:
                if start == at and end == at+count:
                    matching += 1
                    continue
                ws = (closing and start >= stop and op == "MEM_READ_MACRO"
                      and stream in ("E30", "E31"))
                pad = 40+2*19 if ws else 0
                if at < end+pad and start < at+count+pad:
                    raise ValueError("deferred context MEM queue collision")
            if matching != 1:
                raise ValueError("ambiguous deferred context MEM packet")

        # Split 320 columns across 128-wide PV heads. The padded
        # suffix repeats the final real row with zero address stride.
        pos = runs = 0
        first_read = hi
        while pos < 320:
            col = min(k*320+pos, 56*128-1)
            head, offset = divmod(col, 128)
            step = int(k*320+pos < 56*128)
            count = min(320-pos, 128-offset) if step else 320-pos
            pv = nodes[f"joint.b0.h{head}.q0.pv"]
            source = homes[f"graph.{pv['node']}:0"]
            if (source["side"] != node["capture_hemisphere"] or source["rows"] != 128
                    or len(source["slices"]) != 2 or len(source["banks"]) != 1):
                raise ValueError("incorrect deferred context source")
            for byte, sl in enumerate(source["slices"]):
                key = side, sl, source["banks"][0]
                at = t+pos-12+sl//4
                first_read = min(first_read, at)
                addr = source["base_row"]+offset
                if issued[key, "MEM_READ_MACRO", f"E{src+byte}", at, addr, count, step] != 1:
                    raise ValueError("incorrect deferred PV read")
                packet(key, at, count)
                prior = [(a, b, base, size, stride) for a, b, op, _, base, size, stride in queues[key]
                         if op.startswith("MEM_WRITE") and a < at+count
                         and base < addr+1+(count-1)*step and base+(size-1)*stride >= addr]
                if not prior:
                    raise ValueError("missing deferred PV result")
                first, last, base, size, stride = max(prior)
                if (not pv["start"] <= first < last <= pv["end"] <= at
                        or (base, size, stride) != (source["base_row"], 128, 1)):
                    raise ValueError("deferred PV result overwritten")
            pos += count
            runs += 1
        if runs != node["source_runs"] or first_read != lo+1:
            raise ValueError("incorrect deferred context runs or timeline")
        for byte, sl in enumerate(home["slices"]):
            for dest in "EW":
                key = dest, sl, home["banks"][0]
                at = t+delay+(12-sl//4 if dest == side else 14+sl//4)
                packet(key, at, 320)
                # Reject stray partial reads as well as a missing full
                # activation. Both sides use their own physical queue.
                start = fetches[k][dest, byte]
                base = home["base_row"]
                for a, end, op, _, addr, count, stride in queues[key]:
                    if op != "MEM_READ_MACRO" or a >= start or end <= at:
                        continue
                    other = addr+(count-1)*stride
                    if min(addr, other) < base+320 and max(addr, other) >= base:
                        raise ValueError("unexpected early deferred activation")
        proof.append(dict(word=k, bindings=ids, start=lo, sxm=t, end=hi,
                          fetches={side+str(byte): tick for (side, byte), tick in fetches[k].items()},
                          first_fetch=min(fetches[k].values()), source_runs=runs))
    if any(placements.values()):
        raise ValueError("incorrect deferred context placement")
    return proof


def verify_output_retirement(data, path, icu, *, require_carry=True):
    """Match the final W8 weight loads, activation reads and four-plane drains."""
    from bisect import bisect_right
    from collections import Counter, defaultdict
    pages = data["tracks"]["分页保护"]
    stops = [hi for _, hi, _ in pages]
    writes, reads = Counter(), Counter()
    history, queues = defaultdict(list), defaultdict(list)
    schedule = text_file(path/"decoder_layer.schedule.mlir")
    timelines = re.findall(
        r'end = (\d+) : i64, name = "joint\.b0\.output\.t0\.c(\d+)", start = (\d+) : i64',
        schedule)
    captures = {int(c)//320: (int(lo), int(hi)) for hi, c, lo in timelines}
    if (len(timelines) != 23 or any(int(c) % 320 for _, c, _ in timelines)
            or set(captures) != set(range(23))):
        raise ValueError("incomplete K capture timelines")
    for f in icu.glob("mem_*.icu.csv"):
        side, sl, bank = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)\.icu\.csv", f.name).groups()
        for op in rows(f):
            if op["phase"] != "execution" or not op["opcode"].startswith("MEM_"):
                continue
            detail = dict(re.findall(r"(\w+)=([^\s]+)", op["details"]))
            t = int(op["start_cycle"])
            if "address_base" in detail:
                queues[side, int(sl), int(bank)].append(
                    (t, int(op["end_cycle"])+1, op["opcode"], detail["stream"],
                     int(detail["address_base"]), int(op["expanded_fu_issues"]),
                     int(detail["induction_stride0"])))
            if op["opcode"].startswith("MEM_WRITE"):
                length = int(op["expanded_fu_issues"])
                base, step = int(detail["address_base"]), int(detail["induction_stride0"])
                last = base + (length-1)*step
                if int(op["count1"]) != 1 or int(op["count2"]) != 1:
                    raise ValueError("unrecognized multi-run write in output proof")
                history[side, int(sl), int(bank)].append(
                    (t, int(op["end_cycle"])+1, min(base, last), max(base, last)+1, step))
            if (int(op["expanded_fu_issues"]) != 320 or
                    int(op["end_cycle"])-int(op["start_cycle"]) != 319 or
                    detail.get("induction_stride0") != "1"):
                continue
            address = (int(sl), int(bank), int(detail["address_base"]))
            if op["opcode"] == "MEM_WRITE_MACRO":
                writes[side, detail["stream"], t+int(sl)//4, address] += 1
            if op["opcode"] == "MEM_READ_MACRO":
                reads[side, detail["stream"], t+12-int(sl)//4, address] += 1
    graph = graph_plan(path)
    homes = {h["name"]: h for h in graph["memory_resource_allocations"]}
    inputs = {int(n["name"].split(".t0.c")[-1])//320: homes[f"graph.{n['node']}:0"]
              for n in graph["nodes"] if n["name"].startswith("joint.b0.output.t0.c")}
    target, = graph["final_output_sources"]
    if len(target["segments"]) != 320*5 or target["shape"] != [320, 5376]:
        raise ValueError("invalid attention output coverage")
    layouts = []
    for band in range(5):
        pieces = target["segments"][band::5]
        result = pieces[0]["layout"]
        stripe = result["bank_tile_rows"]
        if (result["kind"] != "fp32_hemisphere_pair_planar" or
                stripe not in (0, 320) or (stripe and band == 4)):
            raise ValueError("invalid output stripe")
        if stripe:
            home = homes[f"graph.{pieces[0]['producer_node']}:0"]
            if (home["slices"] != result["slices"] or home["base_row"] != result["base_row"]
                    or home["banks"] != [result["bank"], result["bank"] ^ 1]
                    or home["side"] != "both" or home["rows"] != 640
                    or home["live_end_exclusive"] != len(graph["nodes"])+1):
                raise ValueError("missing grouped output bank reservation")
        for row, part in enumerate(pieces):
            width = 1280 if band < 4 else 256
            if (part["layout"] != result or part["source_stride"] != 1 or
                    part["logical_offset"] != row*5376 + band*1280 or
                    part["elements"] != width or part["source_offset"] != row*(1280 if band < 4 else 640)):
                raise ValueError("incorrect output stripe mapping")
        layouts.append(result)

    # The graph records logical N bands. Match every single-bank public
    # piece, including an unpaired last word, against the actual producer.
    if any(h["bank_tile_rows"] for h in layouts):
        output, = [x for x in schedule.splitlines() if 'access = "output"' in x and "output_pieces" in x]
        fields = re.findall(
            r"\{address_stride = (\d+) : i64, bank = (\d+) : i64, base_row = (\d+) : i64, "
            r'hemisphere = "(\w+)", instruction_count = (\d+) : i64, kind = "(\w+)", '
            r"slices = \[([\d, ]+)\], storage_shape = \[1, (\d+)\]\}", output)
        if len(fields) != output.count("storage_shape = "):
            raise ValueError("unrecognized grouped FP32 output piece")
        expected = []
        for row in range(320):
            for band, h in enumerate(layouts):
                for half in range(1 if band == 4 else 2):
                    bank = h["bank"] ^ (half if h["bank_tile_rows"] else 0)
                    expected.append((bank, h["base_row"]+320*half+row, h["slices"],
                                     "east" if band == 4 else "both", 256 if band == 4 else 640))
        actual = []
        for stride, bank, base, side, words, kind, planes, width in fields:
            unit = 640 if side == "both" else 256
            if (int(words)*unit != int(width) or int(words) < 1 or
                    kind != ("fp32_hemisphere_pair_planar" if side == "both" else "fp32_quad_planar")):
                raise ValueError("incorrect grouped output piece shape")
            for w in range(int(words)):
                actual.append((int(bank), int(base)+w*int(stride), list(map(int, planes.split(","))), side, unit))
        if actual != expected:
            raise ValueError("incorrect grouped output piece order, bank or address")
    def last_writer(side, address, lo, hi, until):
        sl, bank, base = address
        prior = [op for op in history[side, sl, bank]
                 if op[0] < until and op[2] < base+320 and op[3] > base]
        if not prior:
            raise ValueError(f"missing output path writer at {side} {address}")
        first, end, *layout = max(prior)
        if not (lo <= first and end <= hi and layout == [base, base+320, 1]):
            raise ValueError(f"overwritten output path at {side} {address} near {lo}")

    carried, operands, planes = [], 0, 0
    checked = set()
    first_k = set()
    fetches = defaultdict(dict)
    for unit, train in enumerate(output_trains(data, path, icu, graph)):
        side = "EW"[unit//2]
        for load, compute, backend, band, k in train:
            at = int(compute["start"])
            operand = inputs[k]
            for byte in range(2):
                address = operand["slices"][byte], operand["banks"][0], operand["base_row"]
                if reads[side, "E"+str(30+byte), at, address] != 1:
                    raise ValueError(f"wrong activation at unit {unit} K word {k} cycle {at}")
                lo, hi = captures[k]
                fetch = at-12+address[0]//4
                fetches[k][side, byte] = min(fetch, fetches[k].get((side, byte), fetch))
                if hi > fetch:
                    raise ValueError("activation read before full capture")
                last_writer(side, address, lo, hi, fetch+320)
                if band == 0 and k < 12:
                    first_k.add((side, byte, k))
                operands += 1
            if backend["backend_op"] != "AccOut":
                continue
            launch, at = int(load["start"]), int(compute["start"])
            old, new = (bisect_right(stops, t)-1 for t in (launch, at))
            result = layouts[band]
            for byte in range(4):
                sr = "W"+str(int(compute["result_stream"])-32+byte)
                bank = result["bank"] ^ (unit%2 if result["bank_tile_rows"] else 0)
                address = result["slices"][byte], bank, result["base_row"]+320*(unit%2)
                if writes[side, sr, at+106, address] != 1 or (side, address) in checked:
                    raise ValueError(f"incorrect FP32 result at unit {unit} band {band}")
                first = at+106-address[0]//4
                last_writer(side, address, first, first+320, data["stats"]["cycles"])
                checked.add((side, address))
                planes += 1
            if old == new:
                continue
            if (new <= old or stops[new] != stops[old+1] or int(backend["start"]) != at+87 or
                    int(compute["count"]) != 320 or int(backend["count"]) != 320 or
                    load["effective_weight_buffer"] != compute["effective_weight_buffer"]):
                raise ValueError("invalid retained output panel")
            carried.append(dict(unit=unit, binding=pages[new][2], load=launch, compute=at))
    if operands != 17*23*2 or planes != 17*4:
        raise ValueError("incomplete output projection")
    data["stats"]["output_activation_operands"] = operands
    data["stats"]["output_write_planes"] = planes
    if len(first_k) != 48:
        raise ValueError("incomplete first K page activation")
    data["stats"]["first_k_verified_planes"] = len(first_k)
    if require_carry and not carried:
        raise ValueError("no cross-page FP32 retirement")
    data["stats"]["retired_output_panels"] = carried
    data["stats"]["deferred_context_words"] = verify_late_context_words(
        graph, pages, data["stats"].get("shared_page_guards", ()), captures, fetches, queues, icu)


def verify_projection_reorder(source, target):
    """Follow W8 and both scale bytes through renumbered raw-macro bindings."""
    from collections import Counter, defaultdict
    from hashlib import sha256
    from bisect import bisect_right

    def evidence(root, *, reference=False):
        graph = graph_plan(root)
        files = {int(p.stem[5:]): sha256(p.read_bytes()).digest()
                 for p in root.glob("input*.bin")}
        nodes = {n["node"]: n["name"] for n in graph["nodes"] if n.get("native_projections")}
        weighted = sorted(graph["weight_page_placements"], key=lambda p: p["consumer_node"])
        names = [nodes[p["consumer_node"]] for p in weighted]
        weights = {nodes[p["consumer_node"]]: files[p["binding"]] for p in weighted}
        spans = sorted((int(b), int(index)) for b, index in re.findall(
            r'end = (\d+) : i64, name = "c2c\.window\.binding:(\d+)\.',
            text_file(root/"decoder_layer.schedule.mlir")))
        if len(weights) != 64 or [binding for _, binding in spans] != [p["binding"] for p in weighted]:
            raise ValueError("inconsistent W8 timeline")
        stops = [t for t, _ in spans]
        inputs = {p["binding_index"]: p for p in graph["input_sources"]}
        addr = {}
        for home in graph["memory_resource_allocations"]:
            if not home["name"].startswith("graph.-2:"):
                continue
            binding = int(home["name"].split(":")[-1])
            if inputs[binding]["dtype"] != "bf16":
                continue
            for byte, sl in enumerate(home["slices"]):
                for i in range(home["rows"]):
                    addr[sl, home["banks"][0], home["base_row"]+i] = files[binding], byte, i
        scales = defaultdict(list)
        windows = page_windows(text_file(root/"decoder_layer.schedule.mlir"))
        ownership = {}
        # A pre-HOLD archive is a valid comparison input, never an excuse
        # for a 99-cycle guard in a one-edge *candidate*.
        legacy = reference and page_guard() == 1 and all(b-a == 99 for a, b, _ in windows)
        if len(page_epochs(windows, legacy_reference=legacy)) < len(windows):
            trains = (matrix_trains(rows(root/"icu"/"native_mxm_runs.csv"), windows,
                                    projection_pages(graph, windows), legacy_reference=True)
                      if legacy else physical_trains(root/"icu", windows))
            for unit, p, ld, _, be in trains:
                if be["backend_op"] != "DirectOut":
                    ownership[unit, int(ld["start"])-1] = p
        for f in (root/"icu").glob("mem_*.icu.csv"):
            side, sl, bank = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)\.icu\.csv", f.name).groups()
            for op in rows(f):
                if op["phase"] != "execution" or op["opcode"] != "MEM_READ_MACRO":
                    continue
                detail = dict(re.findall(r"(\w+)=([^\s]+)", op["details"]))
                sr = detail.get("stream")
                if sr not in ("E28", "E29"):
                    continue
                at = int(op["start_cycle"])
                page = bisect_right(stops, at)-1
                if page < 0 or int(op["expanded_fu_issues"]) != 1:
                    raise ValueError("invalid scale stream")
                word = addr[int(sl), int(bank), int(detail["address_base"])]
                scales[stops[page], side, sr].append((at, word))
        # A narrow output tail can be east-only. Derive the exact
        # two-byte demand from each physical W8 parameter load, including tails.
        demand = Counter()
        order = defaultdict(list)
        for op in rows(root/"icu"/"native_mxm_runs.csv"):
            if op["stream"] != "parameter":
                continue
            unit, at = int(op["unit"]), int(op["start"])
            page = ownership[unit, at] if ownership else bisect_right(stops, at)-1
            for sr in ("E28", "E29"):
                key = stops[page], "EW"[unit//2], sr
                demand[key] += 1
                order[key].append((at, names[page]))
        if {k: len(v) for k, v in scales.items()} != demand:
            raise ValueError("incomplete W8 scale streams")
        by_binding = defaultdict(list)
        for key, values in scales.items():
            for (_, name), (_, value) in zip(sorted(order[key]), sorted(values)):
                by_binding[name, key[1], key[2]].append(value)
        return Counter(files.values()), weights, dict(by_binding)

    ref, new = evidence(source, reference=True), evidence(target)
    if ref != new:
        raise ValueError("input, weight or scale stream differs from reference")
    return dict(inputs=sum(new[0].values()), pages=len(new[1]),
                scale_reads=sum(map(len, new[2].values())))


if __name__ == "__main__":
    data = read_plan(Path(sys.argv[1]), Path(sys.argv[2]), "--full-attention" in sys.argv[4:],
                     strict_columns="--strict-columns" in sys.argv[4:])
    if "--full-attention" in sys.argv[4:]:
        check_epoch_capacity(data, Path(sys.argv[2]))
        if "--require-cross-page-pv" in sys.argv[4:]:
            data["stats"]["fixed_direct_capacity"] = fixed_direct_capacity(data, Path(sys.argv[2]))
    if {"--require-fused", "--require-head-pipeline", "--require-cross-stage"}.intersection(sys.argv[4:]):
        check_full_attention(data, Path(sys.argv[1]), Path(sys.argv[2]))
    if "--require-head-pipeline" in sys.argv[4:] or "--require-cross-stage" in sys.argv[4:]:
        check_head_pipeline(data, Path(sys.argv[1]), Path(sys.argv[2]))
    if ({"--require-head-epochs", "--require-cross-page-pv", "--require-early-score-wave"}.intersection(sys.argv[4:])
            and "--require-cross-stage" not in sys.argv[4:]):
        raise ValueError("head epochs require --require-cross-stage")
    if "--require-cross-stage" in sys.argv[4:]:
        check_cross_stage(data, Path(sys.argv[1]), Path(sys.argv[2]))
    if "--require-output-retirement" in sys.argv[4:] and "--require-cross-stage" not in sys.argv[4:]:
        verify_output_retirement(data, Path(sys.argv[1]), Path(sys.argv[2]))
    if "--require-grouped-qkv" in sys.argv[4:]:
        data["stats"]["projection_groups"] = verify_grouped_qkv(Path(sys.argv[1]), data["tracks"]["分页保护"])
        data["stats"]["verified_projection_transposes"] = verify_fifo_routes(
            Path(sys.argv[2]), projection_pairs=True)
    if "--projection-baseline" in sys.argv[4:]:
        data["stats"]["projection_check"] = verify_projection_reorder(
            Path(sys.argv[sys.argv.index("--projection-baseline")+1]), Path(sys.argv[1]))
    if "--require-hidden" in sys.argv[4:]:
        check_hidden_qkv(data, Path(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
    print(json.dumps(data["stats"]))
    if "--require-mxm-85" in sys.argv[4:]:
        stats = data["stats"]
        if 5 * stats["mxm_slots"] < 17 * stats["cycles"]:
            raise SystemExit(f"MXM target missed: {stats['mxm']:.4%}, need <= "
                             f"{5*stats['mxm_slots']//17} cycles for 85%")
    if "--require-mxm-80" in sys.argv[4:]:
        stats = data["stats"]
        if 5 * stats["mxm_slots"] < 16 * stats["cycles"]:
            raise SystemExit(f"MXM target missed: {stats['mxm']:.4%}, need <= "
                             f"{5*stats['mxm_slots']//16} cycles for 80%")
    if "--require-mxm-70" in sys.argv[4:]:
        stats = data["stats"]
        if 5 * stats["mxm_slots"] < 14 * stats["cycles"]:
            raise SystemExit(f"MXM target missed: {stats['mxm']:.4%}, need <= "
                             f"{5*stats['mxm_slots']//14} cycles for 70%")
