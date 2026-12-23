"""Read the MAX S320 raw-macro exporter output. No placement or simulation."""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        yield from csv.DictReader(line for line in stream if not line.startswith("#"))


def runs(mask):
    changes = np.flatnonzero(np.diff(mask.astype(np.int8), prepend=0, append=0))
    return changes.reshape(-1, 2).tolist()


def verify_products(icu, columns, by_name):
    # Raw-macro addresses, buffer identity and preceding mirrored writes,
    # independent of the Plan's description of the same half-swap.
    from collections import defaultdict

    stages, reads, writes = defaultdict(list), {}, {}
    for col in columns:
        stages[by_name[int(col["accept_cycle"])]].append(col)
    for path in icu.glob("mem_*.icu.csv"):
        side, sl, bank = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)\.icu\.csv", path.name).groups()
        sl = int(sl)
        for row in rows(path):
            detail = row["details"]
            port = re.search(r"stream=([EW]\d+)", detail)
            if not port or row["phase"] != "execution":
                continue
            a = int(row["start_cycle"])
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


def verify_exports(path, icu, graph):
    text = (path / "decoder_layer.schedule.mlir").read_text()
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


def read_plan(path, icu):
    graph = json.loads((path / "graph_plan.json").read_bytes())
    text = (path / "decoder_layer.schedule.mlir").read_text()
    length = 1 + int(re.search(r"# max_cycle=(\d+)", (icu / "sxm_transpose_E.icu.csv").read_text())[1])
    mx = np.zeros((4, length), dtype=bool)
    vx = np.zeros((16, length), dtype=bool)
    sx = np.zeros((2, length), dtype=bool)
    mem = np.zeros((2, length), dtype=bool)
    pages = [[int(a), int(b), "binding " + tag] for b, tag, a in
             re.findall(r'end = (\d+) : i64, name = "c2c.window.binding:(\d+).page:\d+", start = (\d+) : i64', text)]
    tasks, = json.loads((path / "tasks.json").read_bytes())
    if len(pages) != tasks["weight_page_uses"]:
        raise ValueError("missing page windows")
    by_name = {n["nominal_start"]: n["name"] for n in graph["nodes"] if "nominal_start" in n}
    for x in rows(icu / "native_mxm_runs.csv"):
        if x["stream"] == "compute":
            u, a, count, ii = (int(x[k]) for k in ("unit", "start", "count", "interval"))
            ticks = a + np.arange(count)*ii
            if ii <= 0 or mx[u, ticks].any():
                raise ValueError("MXM issue collision")
            mx[u, ticks] = True
    programs = list(rows(icu / "vxm_program.csv"))
    if len(programs) != tasks["vxm_commands"] or not all(p["isa"] == "NVX2" for p in programs):
        raise ValueError("expected one all-NVX2 task")
    if "ftlpu.plan.vxm_qk_products" in (path / "plan.mlir").read_text():
        verify_products(icu, rows(icu / "vxm_columns.csv"), by_name)
    frame = [[] for _ in programs]
    for x in rows(icu / "vxm_columns.csv"):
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
        frame[pc].append((lo, hi))
    for side, letter in enumerate("EW"):
        for x in rows(icu / f"sxm_transpose_{letter}.icu.csv"):
            if x["opcode"] == "SXM_FIFO_TRANSPOSE":
                t = int(x["start_cycle"])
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
        kind = by_name[int(prog["accept_cycle"])]
        post.append([min(a for a, _ in times), max(b for _, b in times), kind])
    projections = [[n["nominal_start"], n["nominal_end"], n["name"]] for n in graph["nodes"]
                   if n["name"].startswith(("to_q.", "to_k.", "to_v.")) and "nominal_start" in n]
    count = len(graph["final_output_sources"])
    if count not in (2, 3) or any(sum(x["elements"] for x in o["segments"]) != 320*56*128
                                 for o in graph["final_output_sources"]):
        raise ValueError("expected full H3 S320 Q/K or Q/K/V")
    if len(projections) != count*18 or len(pages) != len(projections):
        raise ValueError("unexpected projection coverage")
    logical = count*320*5376*7168
    stats = dict(cycles=length, mxm=float(mx.mean()), vxm=float(vx.mean()),
                 effective_mac=logical/(4*320*320*length), mxm_slots=int(mx.sum()),
                 mxm_busy=int(m.sum()), vxm_busy=int(v.sum()), vxm_slots=int(vx.sum()),
                 overlap=int(intersection.sum()), frames=len(programs), pages=len(pages),
                 mxm_histogram=np.bincount(mx.sum(axis=0).astype(int), minlength=5).tolist(),
                 transports=len(graph["linker_mem_transports"]),
                 vectors=sum(x["vectors"] for x in graph["linker_mem_transports"]))
    if "ftlpu.plan.vxm_qk_products" in (path / "plan.mlir").read_text():
        stats["last_output_store_exclusive"] = verify_exports(path, icu, graph)
        stats["last_compute_exclusive"] = int(np.flatnonzero(m)[-1]+1)
        stats["qk_store_tail"] = max(0, max(stats["last_output_store_exclusive"][:2])
                                     - stats["last_compute_exclusive"])
        if count == 3:
            start_v = next(a for a,b,name in projections if name.startswith("to_v."))
            stats["v_compute_with_post"] = int(intersection[start_v:].sum())
    tracks = {"投影页": projections, "分页保护": pages}
    tracks.update({"MXM "+u: runs(mx[i]) for i, u in enumerate(("E0", "E1", "W0", "W1"))})
    tracks.update({"VXM 算术": runs(v), "归一化": [x for x in post if "_norm." in x[-1]],
                   "RoPE": [x for x in post if "_rope." in x[-1]], "有效同拍": runs(intersection),
                   "SXM 东": runs(sx[0]), "SXM 西": runs(sx[1]), "MEM 读": runs(mem[0]), "MEM 写": runs(mem[1])})
    tracks.update({"VXM C"+str(i): runs(t) for i,t in enumerate(vx) if t.any()})
    return dict(stats=stats, tracks=tracks)


if __name__ == "__main__":
    data = read_plan(Path(sys.argv[1]), Path(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
    print(json.dumps(data["stats"]))
