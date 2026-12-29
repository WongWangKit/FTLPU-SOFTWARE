"""Audit the fixed MAX NVX2, II=1, per-hop S320 export without a simulator."""
from collections import defaultdict
from itertools import product
import re
import struct


OPS = ("Bypass", "Add", "Subtract", "Multiply", "Negate", "Max",
       "Special0", "Rsqrt", "Log", "Exp", "Reciprocal", "Rsqrt", "Log")
SOURCES = ("None", "Stream", "Column", "Immediate")


def require(cond, message):
    if not cond:
        raise ValueError(message)


def reduced(c):
    return c["rhs_source"] == "Column" and c["rhs_index"] == c["column"]


def dual_heads(nodes):
    """Find shared commands by physical time and order lanes by producer."""
    starts = defaultdict(list)
    labels = {}
    for n in nodes:
        m = re.fullmatch(r"joint\.b0\.h(\d+)\.q0\.softmax\.q0\.(scale|max|exp|sum|prob|inverse)",
                         n["name"])
        if m and "nominal_start" in n:
            head, op = int(m[1]), m[2]
            require((head, op) not in labels, "duplicate softmax producer")
            labels[head, op] = n["nominal_start"]
            starts[n["nominal_start"], op].append((n["node"], head))
    together = {}
    groups = defaultdict(set)
    for (at, op), entries in starts.items():
        if len(entries) == 1:
            continue
        ordered = sorted(entries)
        heads = tuple(h for _, h in ordered)
        if len(heads) == 4 and op in ("scale", "max", "prob"):
            # Four last-row maxima or probabilities may coalesce only
            # across two consecutive double-head groups.
            require(all(n == ordered[0][0]+7*i for i, (n, _) in enumerate(ordered)),
                    "nonadjacent four-head producers")
            groups[heads[:2]].add(op)
            groups[heads[2:]].add(op)
        else:
            require(len(heads) == 2, "invalid shared softmax command")
            groups[heads].add(op)
        if op in ("scale", "exp", "inverse", "prob"):
            k = ("scale", "exp", "inverse", "prob").index(op)
            require(at not in together, "multiple shared softmax phases in one command")
            together[at] = (k, heads)
    used = set()
    for pair, phases in groups.items():
        require(phases-{"inverse", "prob"} == {"scale", "max", "exp", "sum"} and
                not used.intersection(pair),
                "incomplete double-head softmax")
        used.update(pair)
        a, b = pair
        for phase in ("inverse", "prob"):
            require((labels[a, phase] == labels[b, phase]) == (phase in phases),
                    "mismatched double-head sharing")
        for head in pair:
            require(labels[head, "scale"] == labels[head, "max"] and
                    labels[head, "exp"] == labels[head, "sum"] and
                    labels[head, "exp"] < labels[head, "inverse"] < labels[head, "prob"],
                    "incorrect double-head softmax dependency")
    for k, heads in together.values():
        if len(heads) == 4:
            require(all("inverse" in groups[pair] for pair in (heads[:2], heads[2:])),
                    "four-head softmax requires paired inverses")
            if k == 0:
                for head in heads:
                    require(labels[head, "max"] < labels[head, "exp"],
                            "late four-head maximum")
    return sorted(groups), together


def replayed_exponents(shared):
    """Two paired EXP commands must reread precisely the four original QK results."""
    quads = [heads for k, heads in shared.values() if k == 0 and len(heads) == 4]
    pairs = {pair for heads in quads for pair in (heads[:2], heads[2:])}
    replay = {at for at, (k, heads) in shared.items() if k == 1 and heads in pairs}
    require(len(replay) == 2*len(quads), "missing four-head score replay")
    return replay


def dual_label(k, head):
    phase = ("scale+max", "exp+sum", "inverse", "prob")[k]
    return f"joint.b0.h{head}.q0.softmax.q0.{phase}"


def dual_lane(k, col, first, width=2, *, replay=False):
    """Physical branch of a shared softmax PC, ordered by producer."""
    if replay:
        require(k == 1 and width == 2 and first == 0 and 0 <= col < 14,
                "invalid repeated-scale EXP column")
        return col//7
    if width == 4:
        require(k in (0, 3) and first == 0 and 0 <= col < 8, "invalid four-head column")
        return col//2
    require(width == 2, "invalid shared softmax width")
    groups = {0: ((12, 13, 2), (3, 4, 11)) if first == 12 else ((0, 1, 11), (2, 3, 13)),
              1: ((10, 11, 12, 13, 14, 6), (0, 1, 2, 3, 4, 9)) if first == 10 else
                 ((0, 1, 2, 3, 4, 10), (5, 6, 7, 8, 9, 15)),
              2: ((14, 0, 1, 2, 3, 4, 5, 6), (15, 7, 8, 9, 10, 11, 12, 13)),
              3: ((0, 1), (2, 3))}
    for lane, columns in enumerate(groups[k]):
        if col in columns:
            return lane
    raise ValueError("unexpected column in a shared softmax phase")


def memory_trains(icu, rows):
    trains = defaultdict(list)
    writes = defaultdict(list)
    # The packed MEM CSV lacks the delay3 flag. Match short scalar reads
    # to the actual scheduled macro before using its ordinary refill rule.
    ordinary = set()
    schedule = icu.parent/"decoder_layer.schedule.mlir"
    if schedule.exists():
        with schedule.open(encoding="utf8") as f:
            for line in f:
                if ('ftlpu.schedule.mem_transfer {' not in line or 'opcode = "read"' not in line or
                        'repeat_count = 1 :' not in line or any(tag in line for tag in
                        ("delay3", "runtime_prefetch", "address_binding"))):
                    continue
                a = dict(re.findall(r"(\w+) = (\d+) : i64", line))
                if a.get("group_count") == a.get("wave_count") == "1":
                    ordinary.add(tuple(int(a[key]) for key in
                                       ("hemisphere", "slice", "bank", "cycle", "address", "packed_stream")))
    for path in icu.glob("mem_*.icu.csv"):
        side, sl, bank = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)\.icu\.csv", path.name).groups()
        sl, bank = int(sl), int(bank)
        for x in rows(path):
            if x["phase"] != "execution" or x["opcode"] not in (
                    "MEM_READ_MACRO", "MEM_WRITE_MACRO", "MEM_WRITE_TAP_MACRO"):
                continue
            read = x["opcode"] == "MEM_READ_MACRO"
            detail = dict(re.findall(r"(\w+)=([^\s]+)", x["details"]))
            if not read:
                lo = hi = int(detail["address_base"])
                for i in range(3):
                    delta = (int(x[f"count{i}"])-1)*int(detail.get(f"induction_stride{i}", "0"))
                    lo, hi = lo+min(0, delta), hi+max(0, delta)
                writes[side, sl, bank].append((int(x["start_cycle"]), int(x["end_cycle"]), lo, hi))
            if x["opcode"] == "MEM_WRITE_TAP_MACRO":
                continue
            sr = detail.get("stream", "")
            if not sr.startswith("W" if read else "E"):
                continue
            edge = int(x["start_cycle"]) + (sl//4+1)*(1 if read else -1)
            if read and x["expanded_fu_issues"] == "1":
                key = ("EW".index(side), sl, bank, int(x["start_cycle"]),
                       int(detail["address_base"]), 32+x.get(("mem","wire"), int(sr[1:])))
                detail["ordinary_scalar"] = key in ordinary
            trains[read, side, int(sr[1:]), edge].append((sl, bank, x, detail))
    return trains, writes


def check_train(trains, read, pair, fmt, edge, count):
    side = "EW"[pair//8] if read else "WE"[pair//4]
    width = 2 if fmt == "BF16" else 4
    addresses = []
    for byte in range(width):
        key = read, side, 2*pair+byte, edge
        matches = trains.get(key, ())
        require(len(matches) == 1, f"missing or ambiguous NVX2 MEM train {key}")
        sl, bank, x, detail = matches[0]
        shape = [int(x[f"count{i}"]) for i in range(3)]
        step = [int(x[f"cycle_stride{i}"]) for i in range(3)]
        stride = [int(detail.get(f"induction_stride{i}", "0")) for i in range(3)]
        base = int(detail["address_base"])
        require(int(x["expanded_fu_issues"]) == count and
                int(x["end_cycle"])-int(x["start_cycle"]) == count-1, "wrong NVX2 MEM count")
        positions = []
        for k, j, i in product(*(range(n) for n in reversed(shape))):
            require(i*step[0]+j*step[1]+k*step[2] == len(positions), "invalid NVX2 MEM II")
            addr = base+i*stride[0]+j*stride[1]+k*stride[2]
            require(0 <= addr < 2048, "NVX2 MEM address range")
            positions.append(addr)
        require(len(positions) == count, "incomplete NVX2 MEM macro")
        if not read:
            require(positions == list(range(base, base+count)), "NVX2 skipped or repeated output row")
        require(not addresses or positions == addresses[0][2], "NVX2 byte plane addresses disagree")
        addresses.append((sl, bank, positions))
    require(len({(sl, bank) for sl, bank, _ in addresses}) == width, "aliased NVX2 bytes")
    return addresses


def exp_reuse(trains, ops, side, *, score=False):
    """Match both inputs to the last-row SUM by physical ICU queue."""
    out = 0 if side == "W" else 4
    origin = "Multiply" if score else "Subtract"
    sub = next((c for c in ops if c["operation"] == origin and
                c["lhs_source"] == "Stream" and
                int(c["lhs_index"]) in ((8, 12) if side == "W" else (0,))), None)
    if sub is None:
        return
    base = int(sub["lhs_index"])
    t = int(sub["accept_cycle"])
    require(int(sub["repeat"]) == 320 and (score or int(sub["rhs_index"]) == base+2),
            "invalid softmax input")
    if score:
        other, = [c for c in ops if c["operation"] == "Multiply" and c["lhs_source"] == "Stream"
                  and c["lhs_index"] in ("2", "4")]
        second = 2*int(other["lhs_index"]), int(other["lhs_source_offset"])
    else:
        second = base*2+4, int(sub["rhs_source_offset"])
    inputs, outputs = {}, {}
    for read, sr, edge, target in (
            (True, base*2, t+int(sub["lhs_source_offset"]), inputs),
            (True, second[0], t+second[1], inputs),
            *((False, 2*int(c["output_pair"]), t+int(c["result_offset"])+(319 if reduced(c) else 0),
               outputs) for c in ops if c["emit"] == "1" and out <= int(c["output_pair"]) < out+4)):
        for byte in range(4):
            matches = trains.get((read, side, sr+byte, edge), ())
            require(len(matches) == 1, "missing softmax MEM train")
            sl, bank, macro, _ = matches[0]
            key = sl, bank
            require(key not in target, "duplicate softmax queue")
            target[key] = sr, macro
    require(len(inputs) == len(outputs) == 8, "incomplete softmax queues")
    for key in inputs.keys() & outputs.keys():
        _, load = inputs[key]
        sr, store = outputs[key]
        require(sr == out*2+4 and int(store["expanded_fu_issues"]) == 1 and
                int(load["expanded_fu_issues"]) == 320, "softmax matrix queue conflict")
        yield key, load, store


def west_exp_reuse(trains, ops):
    yield from exp_reuse(trains, ops, "W")


def replay_refills(trains, ops, score, side):
    """A four-head MAX or paired EXP can reuse a read queue for its scalar write only."""
    inputs, outputs = {}, {}
    at = int(ops[0]["accept_cycle"])
    for c in ops:
        for arm in ("lhs", "rhs"):
            if c[arm+"_source"] != "Stream":
                continue
            pair = int(c[arm+"_index"])
            if "EW"[pair//8] != side:
                continue
            for i in range(4):
                train = trains.get((True, side, 2*pair+i, at+int(c[arm+"_source_offset"])), ())
                require(len(train) == 1, "invalid score replay input train")
                sl, bank, macro, _ = train[0]
                require((sl, bank) not in inputs, "duplicate score replay input queue")
                inputs[sl, bank] = macro
        pair = int(c["output_pair"])
        if c["emit"] != "1" or "WE"[pair//4] != side:
            continue
        edge = at + int(c["result_offset"]) + (319 if reduced(c) else 0)
        for i in range(4):
            train = trains.get((False, side, 2*pair+i, edge), ())
            require(len(train) == 1, "invalid score replay output train")
            sl, bank, macro, _ = train[0]
            require((sl, bank) not in outputs, "duplicate score replay output queue")
            outputs[sl, bank] = macro
    expected = (16, 0) if score else (12, 4)
    require(len(inputs) == expected[side == "W"] and len(outputs) == 8,
            "incomplete score replay MEM queues")
    for key in inputs.keys() & outputs.keys():
        require(int(outputs[key]["expanded_fu_issues"]) == 1 and
                int(inputs[key]["expanded_fu_issues"]) == 320, "score replay matrix queue conflict")
        yield key, inputs[key], outputs[key]


def check_west_refill(key, load, store, side="West"):
    # MAX has 20 SLs. The exported end_cycle includes the last SL0 issue.
    gap = int(store["start_cycle"])-int(load["end_cycle"])-1
    require(gap >= 19+12, f"{side} softmax queue {key} refill gap {gap} < 31")
    return gap


def inverse_reread(trains, side, base, at, samples):
    # Two single-row macros read the very same definition. PhysicalResourceCalendar
    # reserves until+refill for ordinary reads. The extra SL skew of delayed
    # transfers is not available to this two-read sequence.
    offsets = (23, 29)
    first = samples[base]
    distance = offsets[base//8]
    require(samples[base+2] == first+distance, "incorrect SUM return distance")
    for byte in range(4):
        reads = []
        for idx in (base, base+2):
            key = (True, side, 2*idx+byte, at+samples[idx])
            (sl, bank, macro, meta), = trains[key]
            require(meta["ordinary_scalar"] and int(macro["expanded_fu_issues"]) == 1,
                    "delayed or repeated SUM read")
            reads.append((sl, bank, int(meta["address_base"]), int(macro["start_cycle"])))
        gap = reads[1][-1]-reads[0][-1]
        require(reads[0][:3] == reads[1][:3] and gap == distance and gap >= 1+12,
                "invalid duplicate SUM read or missing refill")


def audit(icu, rows, programs, columns, names, shared=None):
    """Rebuild the whole issue image, then bind every external SR to MEM."""
    shared = shared or {}
    replay = replayed_exponents(shared)
    blob = (icu/"nvx2_0.imem.bin").read_bytes()
    words = struct.unpack(f"<{len(blob)//4}I", blob)
    require(words[:3] == (0x3258564E, 1, len(programs)), "wrong NVX2 header")
    frames = defaultdict(list)
    for c in columns:
        frames[int(c["pc"])].append(c)
    require(set(frames) == set(range(len(programs))), "missing or extra NVX2 frame")
    trains, writes = memory_trains(icu, rows)
    scalars = {}
    raw_scores, maxima = {}, {}
    cursor, previous = 3, -1
    counts = defaultdict(int)
    ports = defaultdict(list)
    for pc, cmd in enumerate(programs):
        at, repeat, step = (int(cmd[k]) for k in ("accept_cycle", "repeat", "interval"))
        ops = frames[pc]
        first = int(ops[0]["first_column"])
        lookup = {int(x["column"]): x for x in ops}
        require(int(cmd["pc"]) == pc and cmd["isa"] == "NVX2" and
                (int(cmd["task_rows"]), int(cmd["per_token"]), int(cmd["flags"])) == (1, 0, 6) and
                step == 1 and 1 <= repeat <= 1023 and 0 <= first < 16 and at > previous and
                list(lookup) == sorted(lookup) and len(lookup) == len(ops) and
                all(0 <= j < 16 for j in lookup), f"invalid NVX2 frame {pc}")
        active = sum(1 << j for j in lookup)
        require(active == int(cmd["active_mask"]) and cursor == int(cmd["word_offset"]),
                "wrong NVX2 active columns or offset")
        packet = [at, 2, repeat, step, first, active]
        previous = at
        stage = names[at]
        quad_max = at in shared and shared[at][0] == 0 and len(shared[at][1]) == 4
        if stage.endswith((".partial", ".factor", ".scaled", ".rotate")):
            check_rotary(ops, stage)
        consumed, emitted = set(), set()
        sampled = {}
        for j, c in lookup.items():
            op, issue, result, latency, emit, pair = (int(c[k]) for k in
                ("op_code", "issue_offset", "result_offset", "latency", "emit", "output_pair"))
            fmt = c["output_format"]
            require((int(c["first_column"]), int(c["word_offset"]), int(c["accept_cycle"]),
                     int(c["repeat"]), int(c["interval"])) ==
                    (first, cursor+len(packet), at, repeat, step), "wrong NVX2 column metadata")
            require(0 <= op < len(OPS) and (op != 6 or j%2 == 1) and
                    (op not in (7, 8) or j%4 == 3), "invalid NVX2 special column")
            name = ("Exp" if j%4 == 1 else "Reciprocal") if op == 6 else OPS[op]
            require(name == c["operation"] and latency == (8 if op >= 6 else 2 if op == 3 else 1)
                    and 3 <= issue <= 1023 and result == issue + latency-1, "incorrect NVX2 opcode or timing")
            require(fmt in ("FP32", "BF16") and emit in (0, 1) and
                    (0 <= pair < 8 and (fmt == "BF16" or pair%2 == 0) if emit else pair == 0),
                    "invalid NVX2 output")
            packet.append(op | (int(fmt == "BF16") << 4) | (emit << 5) | (pair << 6) | (issue << 9))
            packed, literals = 0, []
            for arm, shift in (("lhs", 0), ("rhs", 14)):
                source, typ = c[arm+"_source"], c[arm+"_format"]
                idx, bits, hops, delay = (int(c[arm+"_"+k]) for k in ("index", "bits", "hops", "delay"))
                require(typ in ("FP32", "BF16") and source in SOURCES and
                        (source == "None") == (arm == "rhs" and op not in (1, 2, 3, 5)) and
                        0 <= idx < 16 and 0 <= bits < 2**32 and (source == "Immediate" or bits == 0),
                        "invalid NVX2 operand")
                require(delay == 0, "nonzero strict NVX2 delay")
                role, wire = c.get((arm, "wire"), (idx, idx))
                require(role == idx, "wrong routed NVX2 input")
                packed |= (SOURCES.index(source) | (wire << 2) | (int(typ == "BF16") << 6)) << shift
                origin = c[arm+"_source_offset"]
                if source in ("Immediate", "None"):
                    require(not origin and not idx and not hops and typ == "FP32", "invalid NVX2 literal")
                    if source == "Immediate":
                        literals.append(bits)
                elif source == "Stream":
                    require(hops == 1 and int(origin) == issue-1 and (typ == "BF16" or idx%2 == 0),
                            "incorrect NVX2 stream arrival")
                    for offset in range(1 if typ == "BF16" else 2):
                        sample = idx, typ, int(origin)
                        require(sampled.setdefault(idx+offset, sample) == sample, "NVX2 input SR contention")
                else:
                    require(idx in lookup and lookup[idx]["output_format"] == typ and
                            int(origin) == int(lookup[idx]["result_offset"]), "wrong NVX2 column source")
                    if idx == j:
                        require(arm == "rhs" and op in (1, 5) and emit and typ == "FP32" and
                                hops == 0 and int(origin) == issue, "invalid NVX2 reduction feedback")
                        counts["feedback"] += 1
                    else:
                        distance = j-idx+(30 if j < idx else 0)
                        require((idx-first)%16 < (j-first)%16 and not reduced(lookup[idx]) and
                                hops == distance and issue == int(origin)+distance, "wrong NVX2 hop arrival")
                        consumed.add(idx)
                        counts["column_edges"] += 1
                        counts["wrap_edges"] += int(j < idx)
            packet.extend([packed, *literals])
            if emit:
                emitted.add(j)
                for sr in range(pair, pair+(1 if fmt == "BF16" else 2)):
                    ports[sr].append((at+result, at+result+repeat))
                last = reduced(c)
                edge = at+result+(repeat-1 if last else 0)
                stores = check_train(trains, False, pair, fmt, edge, 1 if last else repeat)
                if quad_max:
                    lane = dual_lane(0, j, first, 4)
                    head = shared[at][1][lane]
                    require(last and repeat == 320 and pair == quad_max_ports(lane)[1]
                            and head not in maxima, "incorrect four-head MAX write")
                    maxima[head] = stores
                if last and stage.endswith((".partial", ".exp+sum")):
                    target = (stage.removesuffix(".c0.partial")+".factor" if stage.endswith(".partial")
                              else stage.removesuffix(".exp+sum")+".inverse")
                    side = "WE"[pair//4]
                    if at in shared:
                        k, heads = shared[at]
                        lane = dual_lane(k, j, first, replay=at in replay)
                        require(k == 1 and lane == int(side == "W"),
                                "swapped double-head sum")
                        target = dual_label(2, heads[lane])
                    require((target, side) not in scalars, "duplicate NVX2 scalar producer")
                    scalars[target, side] = (edge, stores)
                counts["store_planes"] += 2 if fmt == "BF16" else 4
            counts["columns"] += 1
            counts["explicit_special"] += int(op >= 9)
            counts["alu_slots"] += repeat if op != 0 else 0
        joint_inverse = at in shared and shared[at][0] == 2
        if joint_inverse:
            offsets = {idx: t for idx, typ, t in sampled.values() if typ == "FP32"}
            require(set(offsets) in ({0, 2, 8, 10}, {0, 2, 12, 14}), "incomplete double-head SUM reads")
            west_base = 12 if 12 in offsets else 8
        for idx, typ, t in sorted(set(sampled.values())):
            loads = check_train(trains, True, idx, typ, at+t, repeat)
            if quad_max:
                require(idx in (0, 2, 4, 6) and typ == "FP32" and repeat == 320,
                        "incorrect four-head score format")
                head = shared[at][1][idx//2]
                require(head not in raw_scores and all(
                    rows == list(range(rows[0], rows[0]+320)) for _, _, rows in loads),
                    "incorrect four-head score addresses")
                raw_scores[head] = loads
            elif at in replay:
                require(idx in (0, 2, 4, 14) and typ == "FP32" and repeat == 320,
                        "incorrect replay operand")
                head = shared[at][1][int(idx in (2, 14))]
                if idx in (0, 2):
                    require(loads == raw_scores.pop(head, None), "replay changed original QK source")
                    counts["replayed_score_planes"] += 4
                else:
                    target = maxima.pop(head, ())
                    require(loads == [(sl, bank, row*320) for sl, bank, row in target],
                            "replay changed MAX broadcast")
                    counts["replayed_max_planes"] += 4
            if stage.endswith((".factor", ".inverse")):
                side = "EW"[idx//8]
                target = dual_label(2, shared[at][1][idx//8]) if joint_inverse else stage
                require((target, side) in scalars, "missing NVX2 scalar producer")
                edge, stores = scalars[target, side]
                if not joint_inverse or idx in (2, west_base+2):
                    del scalars[target, side]
                require(stores == loads, "wrong NVX2 scalar mirror address")
                for sl, bank, (base,) in loads:
                    start = edge+sl//4+1
                    end = at+t-sl//4-1
                    require(start < end and not any(b > start and a <= end and lo <= base <= hi
                           for a, b, lo, hi in writes[side, sl, bank]), "overwritten NVX2 scalar")
                    counts["scalar_planes"] += 1
            counts["read_planes"] += 2 if typ == "BF16" else 4
        if joint_inverse:
            for side, base in (("E", 0), ("W", west_base)):
                inverse_reread(trains, side, base, at, offsets)
                counts["shared_inverse_reread_planes"] += 4
        score = stage.endswith(".scale+max") and at in shared
        if stage.endswith(".exp+sum") or score:
            rescored = at in replay or (score and len(shared[at][1]) == 4)
            sides = (("West", "East") if rescored else ("East",) if score else
                     ("West", "East") if at in shared else ("West",))
            for side in sides:
                conflicts = (replay_refills(trains, ops, score, side[0]) if rescored else
                             exp_reuse(trains, ops, side[0], score=score))
                for key, load, store in conflicts:
                    gap = check_west_refill(key, load, store, side)
                    counts[side.lower()+"_reused_queues"] += 1
                    key_min = side.lower()+"_refill_min"
                    counts[key_min] = min(gap, counts.get(key_min, gap))
        require(emitted and consumed | emitted == set(lookup), "dead NVX2 column")
        require(len(packet) == int(cmd["word_count"]) and tuple(packet) == words[cursor:cursor+len(packet)],
                f"NVX2 binary mismatch at PC {pc}")
        cursor += len(packet)
    for intervals in ports.values():
        intervals.sort()
        require(all(b <= c for (_, b), (c, _) in zip(intervals, intervals[1:])), "NVX2 output SR collision")
    require(not scalars, "unconsumed NVX2 scalar")
    require(not raw_scores and not maxima, "unconsumed MAX or QK data in EXP replay")
    require(len(words) == cursor, "trailing NVX2 words")
    return dict(counts, frames=len(frames), words=cursor)


def stream(i, fmt="FP32"):
    return "Stream", i, fmt


def literal(value):
    return "Immediate", struct.unpack("<I", struct.pack("<f", value))[0], "FP32"


def check_chain(ops, steps):
    """Specify the arithmetic DAG independently of the raw bit packing."""
    key = {int(c["column"]): c for c in ops}
    formats = {i: fmt for i, *_, fmt in steps}
    require(len(key) == len(steps) == len(ops), "incorrect strict NVX2 chain size")
    for i, operation, lhs, rhs, port, dtype in steps:
        require(i in key, "missing strict NVX2 column")
        c = key.pop(i)
        require((c["operation"], c["output_format"], int(c["emit"]), int(c["output_pair"])) ==
                (operation, dtype, int(port is not None), port or 0), "incorrect strict op or output")
        for arm, operand in (("lhs", lhs), ("rhs", rhs)):
            if isinstance(operand, int):
                operand = ("Column", operand, formats[operand])
            kind, index, fmt = operand or ("None", 0, "FP32")
            field = "bits" if kind == "Immediate" else "index"
            require((c[arm+"_source"], int(c[arm+"_"+field]), c[arm+"_format"]) ==
                    (kind, index, fmt), "incorrect strict operand")


def check_rotary(ops, stage):
    require(all(c["first_column"] == "0" for c in ops), "invalid strict Q/K first column")
    x = stream(0, "BF16")
    if stage.endswith(".partial"):
        steps = [("Multiply", x, x, None), ("Multiply", 0, literal(1), None),
                 ("Add", 1, 2, 0), ("Add", 1, 3, 4)]
        n = 128
    elif stage.endswith(".factor"):
        steps = [("Multiply", stream(0), literal(1/128), None),
                 ("Add", 0, literal(1e-5), None), ("Rsqrt", 1, None, None),
                 ("Multiply", stream(8), literal(1/128), None),
                 ("Add", 3, literal(1e-5), None), ("Multiply", 2, 4, None),
                 ("Multiply", 2, literal(1), None), ("Multiply", 5, 6, None),
                 ("Multiply", 7, literal(-.5), None), ("Add", 8, literal(1.5), None),
                 ("Multiply", 6, literal(1), None), ("Multiply", 10, literal(1), None),
                 ("Multiply", 9, 11, 0), ("Bypass", 12, None, 4)]
        n = 1
        require(len(ops) == 14 and ops[2]["op_code"] == "11", "missing explicit RSQRT")
    elif stage.endswith(".scaled"):
        steps = [("Multiply", x, stream(2), None), ("Multiply", 0, stream(8), 0),
                 ("Bypass", 1, None, 4)]
        n = 128
    else:
        steps = [("Multiply", x, stream(2, "BF16"), None),
                 ("Multiply", stream(8, "BF16"), stream(10, "BF16"), None),
                 ("Add", 0, 1, 0), ("Bypass", 2, None, 4)]
        n = 96
    require(all(int(c["repeat"]) == n for c in ops), "invalid strict Q/K repeat")
    check_chain(ops, [(i, *step, "BF16" if n == 96 or (stage.endswith(".scaled") and i) else "FP32")
                      for i, step in enumerate(steps)])


def ordered_phase(ops, k):
    # Program records are sorted by physical column, while the arithmetic
    # starts at first_column and may return from C15 to C0 once.
    start = int(ops[0]["first_column"]) if k in (0, 1, 2) else 0
    return sorted(ops, key=lambda c: (int(c["column"])-start) % 16)


def quad_probability_ports(lane):
    """Physical FP32 input and BF16 output pairs, from A through D."""
    require(0 <= lane < 4, "invalid probability lane")
    return ((0, 4), (12, 0), (4, 5), (8, 1))[lane]


def quad_max_ports(lane):
    require(0 <= lane < 4, "invalid MAX lane")
    return 2*lane, (6, 2, 4, 0)[lane]


def quad_max_wiring(ops, lane):
    score, port = quad_max_ports(lane)
    require(all(c["first_column"] == "0" for c in ops), "wrong four-head MAX first column")
    b = 2*lane
    check_chain(ops, [(b, "Multiply", stream(score), literal(1/128**.5), None, "FP32"),
                      (b+1, "Max", b, b+1, port, "FP32")])


def replay_exp_wiring(ops, lane):
    require(lane in (0, 1) and len(ops) == 7 and ops[3]["op_code"] == "9"
            and all(c["first_column"] == "0" for c in ops), "wrong repeated-scale EXP selector")
    b, pair = 7*lane, 0 if lane else 4
    check_chain(ops, [(b, "Multiply", stream(2*lane), literal(1/128**.5), None, "FP32"),
                      (b+1, "Subtract", b, stream(14 if lane else 4), None, "FP32"),
                      (b+2, "Multiply", b+1, literal(.5), None, "FP32"),
                      (b+3, "Exp", b+2, None, None, "FP32"),
                      (b+4, "Multiply", b+3, b+3, None, "FP32"),
                      (b+5, "Bypass", b+4, None, pair, "FP32"),
                      (b+6, "Add", b+4, b+6, pair+2, "FP32")])


def quad_probability_wiring(ops, lane, prob_side):
    src, dst = quad_probability_ports(lane)
    require(prob_side == ("E" if lane % 2 == 0 else "W"),
            "incorrect four-head probability FIFO side")
    require(all(x["first_column"] == "0" for x in ops), "wrong four-head first column")
    col = lane*2
    check_chain(ops, [(col, "Multiply", stream(src), stream(src+2), None, "BF16"),
                      (col+1, "Bypass", col, None, dst, "BF16")])


def dual_wiring(ops, k, lane, shared, ports, *, prob_side="E", replay=False):
    """One complete branch, including its single-sided scalar correction."""
    first = int(ops[0]["first_column"])
    require(first == 0 or (k == 0 and first == 12) or (k == 1 and first == 10)
            or (k == 2 and shared and first == 14),
            "wrong shared first column")
    score, src = ports
    if replay:
        require(k in (2, 3) and score in ((2, 6) if lane else (0, 4)) and
                src == (12 if lane else 0), "incorrect repeated-scale inverse mapping")
    else:
        require((score, src) in (((4, 8), (2, 12)) if lane else ((0, 0),)),
                "incorrect double-head SR mapping")
    pair = 0 if lane else 4
    if k == 0:
        b, red = ((12, 2), (3, 11))[lane] if first == 12 else (lane*2, 11+lane*2)
        steps = [(b, "Multiply", stream(score), literal(1/128**.5), None),
                 (b+1, "Bypass", b, None, pair), (red, "Max", b, red, pair+2)]
    elif k == 1:
        b, red = ((10, 6), (0, 9))[lane] if first == 10 else (lane*5, 10+lane*5)
        require(len(ops) == 6 and ops[2]["op_code"] == "9", "missing shared explicit EXP")
        steps = [(b, "Subtract", stream(src), stream(src+2), None),
                 (b+1, "Multiply", b, literal(.5), None), (b+2, "Exp", b+1, None, None),
                 (b+3, "Multiply", b+2, b+2, None), (b+4, "Bypass", b+3, None, pair),
                 (red, "Add", b+3, red, pair+2)]
    elif k == 2 and shared:
        b, r = 7*lane, 14+lane
        require(first == 14 and len(ops) == 8 and ops[0]["op_code"] == "10",
                "invalid shared reciprocal selector")
        steps = [(r, "Reciprocal", stream(src), None, None),
                 (b, "Multiply", r, stream(src+2), None),
                 (b+1, "Multiply", b, literal(-1), None), (b+2, "Add", b+1, literal(2), None),
                 (b+3, "Multiply", r, literal(1), None), (b+4, "Multiply", b+3, literal(1), None),
                 (b+5, "Multiply", b+2, b+4, None), (b+6, "Bypass", b+5, None, pair)]
    elif k == 2:
        require(len(ops) == 9 and ops[1]["op_code"] == "10" and
                ops[0]["issue_offset"] == ops[1]["issue_offset"], "invalid shared scalar fork")
        steps = [(0, "Bypass", stream(src), None, None),
                 (7, "Reciprocal", stream(src), None, None),
                 (8, "Multiply", 7, 0, None), (9, "Multiply", 8, literal(-1), None),
                 (10, "Add", 9, literal(2), None), (11, "Multiply", 7, literal(1), None),
                 (12, "Multiply", 11, literal(1), None), (13, "Multiply", 10, 12, None),
                 (14, "Bypass", 13, None, pair)]
    elif k == 3:
        # Bind the output to the Plan's consumer. A BF16 result uses
        # one stream pair, so the second East capture and the West
        # capture have different, non-interchangeable port numbers.
        require(prob_side == "E" or (prob_side == "W" and shared and lane == 1),
                "invalid double-head probability side")
        b = lane*2 if shared else 0
        destination = 0 if prob_side == "W" else 4 + (lane if shared else 0)
        steps = [(b, "Multiply", stream(src), stream(src+2), None),
                 (b+1, "Bypass", b, None, destination)]
    else:
        raise ValueError("unknown double-head phase")
    check_chain(ops, [(*step, "BF16" if k == 3 else "FP32") for step in steps])


def softmax_wiring(ops, k, single, mixed, from_west):
    if k in (0, 1):
        b = int(ops[0]["first_column"])
        if k == 0:
            chain = [("Multiply", stream(4 if mixed else 0), literal(1/128**.5))]
            feedback = "Max"
        else:
            require(not single, "missing mirrored sum for reciprocal")
            require(len(ops) >= 3 and ops[2]["op_code"] == "9", "missing explicit EXP")
            sr = 8 if from_west else 0
            chain = [("Subtract", stream(sr), stream(sr+2)), ("Multiply", b, literal(.5)),
                     ("Exp", b+1, None), ("Multiply", b+2, b+2)]
            feedback = "Add"
        last = b+len(chain)-1
        spec = [(b+i, *step, 0 if i == len(chain)-1 and not single else None, "FP32")
                for i, step in enumerate(chain)]
        spec.append((last+1, "Bypass", last, None, 0 if mixed else 4, "FP32"))
        outputs = [2 if mixed else 6] if single else [2, 6]
        reductions = ops[len(spec):]
        require(len(reductions) == len(outputs), "wrong strict feedback count")
        for c, port in zip(reductions, outputs):
            col = int(c["column"])
            spec.append((col, feedback, last, col, port, "FP32"))
        if len(reductions) == 2:
            require(int(reductions[1]["column"])-int(reductions[0]["column"]) == 1,
                    "non-adjacent mirrored feedback")
    elif k == 2:
        require(ops[0]["first_column"] == "0" and ops[0]["op_code"] == "10",
                "missing explicit reciprocal")
        steps = [("Reciprocal", stream(0), None, None), ("Multiply", 0, stream(8), None),
                 ("Multiply", 1, literal(-1), None), ("Add", 2, literal(2), None),
                 ("Multiply", 0, literal(1), None), ("Multiply", 4, literal(1), None),
                 ("Multiply", 3, 5, 0), ("Bypass", 6, None, 4)]
        spec = [(i, *step, "FP32") for i, step in enumerate(steps)]
    else:
        start = int(ops[0]["column"])
        require(mixed or start == int(ops[0]["first_column"]) == 0, "wrong strict probability columns")
        spec = [(start, "Multiply", stream(0), stream(2), None if mixed else 0, "BF16"),
                (start+1, "Bypass", start, None, 4, "BF16")]
    check_chain(ops, spec)
