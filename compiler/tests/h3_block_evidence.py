"""Measure one *executed* six-package H3 S320 block with DDR or resident edges.

All coordinates come from a single ordered call to resident_stage_pair_runner.
A per-package trace restarts at zero, immediately after the previous package.
The final output store alone is diagnostic. No compiler duration is substituted.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from lpu32_trace_utilization import measure_trace, vxm_bypass
from h3_block_link import require, load, sha, STAGES, EXPECTED, ddr_column_extent
from h3_block_bindings import check_views, check_resident_views
from h3_ffn_mixed_evidence import read_columns

MXM = ["MXM." + u + ".Compute" for u in ("E0", "E1", "W0", "W1")]
VXM = ["VXM.C" + str(i) for i in range(16)]
N, H, INNER, D = 320, 5376, 14336, 56 * 128
MAC = {"attention": N * 4 * H * D + 2 * N * N * D, "ffn": N * 3 * H * INNER}
HOST = {"C2C.HostInput", "C2C.StatePageIn"}


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f, delimiter="\t" if path.suffix == ".tsv" else ",")


def emit_intervals(row):
    a, b, reps, ii, count, period, skip = (
        int(row[k])
        for k in "start end inner_count inner_interval outer_count outer_interval skip_first".split()
    )
    require(0 <= a < b and reps > 0 and count > 0 and skip in (0, 1), "bad trace interval")
    for i in range(count):
        offset = period * i
        first = skip if not i else 0
        if first == reps:
            continue
        if ii <= b - a:
            yield a + offset + first * ii, b + offset + (reps - 1) * ii
        else:
            for j in range(first, reps):
                yield a + offset + j * ii, b + offset + j * ii


def utilization(t, m, v, mac):
    require(
        0 < t and 0 <= m <= 4 * t and 0 <= v <= 16 * t and mac <= m * 320 * 320,
        "invalid cycle or slot totals",
    )
    return dict(cycles=t, mxm=m / (4 * t), vxm=v / (16 * t), mac=mac / (4 * 320 * 320 * t))


def window(folder):
    trace = folder / "runtime.pipeline.csv"
    marks = defaultdict(list)
    for e in records(trace):
        key = e["resource"]
        if key in HOST | {"Session.Invocation", "C2C.HostOutput"}:
            marks[key].extend(emit_intervals(e))
    ((lo, hi),) = marks["Session.Invocation"]
    if (folder / "resident.output").exists():
        require(not marks["C2C.HostOutput"], "unexpected host output on a resident edge")
        store = end = hi
    else:
        ((store, end),) = marks["C2C.HostOutput"]
    require(store == hi, "unexpected post-compute gap or overlap")
    cursor = 0
    for a, b in sorted(marks["C2C.HostInput"] + marks["C2C.StatePageIn"]):
        require(a == cursor, "unmeasured work before the invocation")
        cursor = b
    require(cursor == lo, "input or session timing mismatch")
    slots = (
        MXM
        + VXM
        + [
            "ICU.PageReadyWait",
            "ICU.ComputeHold",
            "VXM.Command",
            "VXM.CommandBusy",
            "SXM.E.Transpose",
            "SXM.W.Transpose",
        ]
    )
    signals = {key: np.zeros(hi, dtype=bool) for key in slots}
    for e in records(trace):
        key = e["resource"]
        if key not in signals or (key in VXM and vxm_bypass(e["detail"])):
            continue
        for a, b in emit_intervals(e):
            require(lo <= a < b <= hi, f"{folder.name} {key} outside invocation")
            signals[key][a:b] = True
    m = np.stack([signals[k] for k in MXM]).sum(axis=0)
    v = np.stack([signals[k] for k in VXM]).sum(axis=0)
    idle = (m == 0) & (v == 0)
    pure = signals["ICU.PageReadyWait"] & idle
    net = (np.arange(hi) >= lo) & ~pure
    # Cross-check against the same counter as the coverage dashboard.
    common = measure_trace(folder, hi, mxms_per_hemisphere=2, vxm_slots=16)["compute_window"]
    require(
        (int(net.sum()), int(m.sum()), int(v.sum()), int(pure.sum()))
        == tuple(
            common[k] for k in ["cycles", "mxm_slot_cycles", "vxm_slot_cycles", "idle_page_wait_cycles"]
        ),
        "pipeline counter disagreement",
    )
    timing = dict(
        input=lo,
        host_input=sum(b - a for a, b in marks["C2C.HostInput"]),
        ddr_load=sum(b - a for a, b in marks["C2C.StatePageIn"]),
        invocation=hi - lo,
        ready=hi,
        store=end - hi,
        end=end,
        pure_wait=int(pure.sum()),
        page_wait_with_arithmetic=int((signals["ICU.PageReadyWait"] & ~idle).sum()),
        holds=int(signals["ICU.ComputeHold"].sum()),
        net=int(net.sum()),
        mxm_slots=int(m.sum()),
        vxm_slots=int(v.sum()),
        mxm_ticks=int((m > 0).sum()),
        vxm_ticks=int((v > 0).sum()),
        vxm_busy=int(signals["VXM.CommandBusy"].sum()),
        simultaneous=int(((m > 0) & (v > 0)).sum()),
        net_idle=int((idle & net).sum()),
        sxm_ticks=int((signals["SXM.E.Transpose"] | signals["SXM.W.Transpose"]).sum()),
    )
    return timing, {k: a[net] for k, a in signals.items()}


def check_rms_routes(icu, samples, transposes, inverse_cycle):
    """Trace an RMS input backwards from each actual NVX2 port to both SRAM planes.

    Measurements here are for MAX. The FIFO sees the MEM at column floor(slice/4)
    from column 12. Its reverse output travels another 13 hops into VXM. A
    narrow word still occupies the FIFO for the entire physical word.
    """
    # Older programs reload both byte planes on the east side. Keep checking
    # those reads so that replacing every selector cannot masquerade as a
    # fallback on a program whose mirrored writes have been removed.
    require(samples, "empty RMS reduction")
    if all(port == group for _, group, _, port, _ in samples):
        reloads = Counter()
        for path in icu.glob("mem_E_*.icu.csv"):
            sl = int(path.name.split("_slice")[1].split("_")[0])
            for op in command_rows(icu, path.name.split(".")[0], "execution"):
                if op["opcode"] != "MEM_READ_MACRO" or op["expanded_fu_issues"] == "1":
                    continue
                t = int(op["start_cycle"]) + sl // 4 + 1
                if t < inverse_cycle:
                    reloads[t, fields(op["details"])["stream"], int(op["count0"])] += 1
        for pc, _, t, port, length in samples:
            for byte in range(2):
                require(reloads[t, f"W{2*port + byte}", length] == 1, f"missing RMS reload {pc}")
        return 0
    count = len(samples)
    # Paired columns may start one cycle apart. Match in physical order
    # within each independent queue, not by a global timestamp tie break.
    sources = {side: [op for op in sorted(transposes) if op[1] == side and op[0] < inverse_cycle]
               for side in ("E", "W")}
    require(sum(map(len, sources.values())) == count, "missing forwarded FIFO")
    incoming = defaultdict(list)
    for path in sorted(icu.glob("mem_*.icu.csv")):
        match = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)\.icu\.csv", path.name)
        require(match is not None, "unknown RMS queue")
        side, sl, bank = match.groups()
        for op in command_rows(icu, path.name.split(".")[0], "execution"):
            t = int(op["start_cycle"])
            if t >= inverse_cycle:
                continue
            detail = fields(op["details"])
            if op["opcode"] != "MEM_READ_MACRO":
                require(op["opcode"] == "MEM_WRITE_MACRO" and int(op["expanded_fu_issues"]) == 1,
                        "forwarded RMS captured an intermediate word")
                continue
            if int(op["expanded_fu_issues"]) == 1:
                continue
            require(op["count0"] == str(N) and op["count1"] == op["count2"] == "1"
                    and op["cycle_stride0"] == detail["induction_stride0"] == "1"
                    and int(op["end_cycle"]) == t + N - 1, "unexpected RMS reload or partial feed")
            incoming[t + 12 - int(sl) // 4, side, detail["stream"]].append(
                (int(sl), int(bank), int(detail["address_base"])))
    releases = {}
    for pc, group, sample, port, length in samples:
        queue = sources["E" if group == 0 else "W"]
        require(queue, f"missing RMS source for {pc}/{group}")
        t, side, src, dst = queue.pop(0)
        require(32 + 2 * port == dst and (0 <= port < 8 if side == "E" else 8 <= port < 16)
                and t + (N + 1) + 13 == sample, f"unmatched FIFO-to-square route at {pc}/{group}")
        for stream in (("feed", src), ("return", dst)):
            key = (side, stream)
            require(t >= releases.get(key, 0), "overlapping FIFO stream trains")
            releases[key] = t + N
        if length < N:
            require(side == "E" and not any(sources.values()) and sample + N <= inverse_cycle,
                    "RMS narrow word must finish before correction")
        planes = [incoming.pop((t, side, f"E{src + b}"), []) for b in range(2)]
        require(all(len(x) == 1 for x in planes), "missing or repeated RMS byte plane")
        lo, hi = (part[0] for part in planes)
        require(hi == (lo[0] + 1, *lo[1:]), "mismatched RMS planar source")
    require(not incoming, "extra RMS memory feed")
    return count


def check_rms_program(icu, cmds, by_pc, first_affine, real, width=H):
    """Check each channel reduction and the last FP32 inverse RMS operation."""
    partials, adds, independent = [], 0, 0
    samples, sources = [], []
    inverse = first_affine - 1
    require(inverse > 0, "missing norm reduction")
    for pc in range(inverse):
        row = cmds[pc]
        count = int(row["repeat"])
        parts = by_pc[pc]
        require(int(row["interval"]) == 1 and all(c["output_format"] == "FP32" for c in parts),
                f"bad RMS FP32 command {pc}")
        if count == 1:
            degree = len(parts) - 1
            require(1 <= degree <= 4 and len(partials) - adds > degree
                    and [c["operation"] for c in parts] == ["Add"] * degree + ["Bypass"]
                    and [c["emit"] for c in parts] == ["0"] * (degree - 1) + ["1", "1"]
                    and [c["output_pair"] for c in parts[-2:]] == ["0", "4"],
                    f"missing ordered FP32 addition {pc}")
            for i, c in enumerate(parts):
                require(c["lhs_format"] == "FP32"
                        and c["lhs_source"] == ("Column" if i else "Stream")
                        and int(c["lhs_index"]) == (i - 1 if i else 0), "RMS accumulator source")
                if i < degree:
                    require(c["rhs_format"] == "FP32" and c["rhs_source"] == "Stream"
                            and int(c["rhs_index"]) == (2, 6, 10, 12)[i], f"FP32 addend {i}")
            adds += degree
            continue
        require(len(parts) in (4, 8), "RMS reduction size")
        independent += int(len(parts) == 8)
        for i in range(0, len(parts), 4):
            x, one, a, b = parts[i:i + 4]
            require([c["operation"] for c in (x, one, a, b)] == ["Multiply"] * 2 + ["Add"] * 2
                    and [c["emit"] for c in (x, one, a, b)] == ["0", "0", "1", "1"]
                    and x["lhs_source"] == x["rhs_source"] == "Stream"
                    and x["lhs_format"] == x["rhs_format"] == "BF16"
                    and x["lhs_index"] == x["rhs_index"]
                    and int(x["lhs_source_offset"]) == int(x["rhs_source_offset"]) == int(x["issue_offset"]) - 1
                    and x["lhs_hops"] == x["rhs_hops"] == "1"
                    and x["lhs_delay"] == x["rhs_delay"] == "0"
                    and one["lhs_source"] == "Column" and one["lhs_index"] == str(i)
                    and one["rhs_source"] == "Immediate" and int(one["rhs_bits"]) == 0x3f800000,
                    f"squared input {pc} {i}")
            for c, pair in ((a, 0), (b, 4)):
                require(c["lhs_source"] == c["rhs_source"] == "Column"
                        and c["lhs_index"] == str(i + 1) and c["rhs_index"] == c["column"]
                        and int(c["output_pair"]) == pair + i // 2, "RMS feedback or mirror")
            samples.append((pc, i // 4, int(row["accept_cycle"]) + int(x["lhs_source_offset"]),
                            int(x["lhs_index"]), count))
            partials.append(count)
    require(partials == [N] * (width // N) + ([width % N] if width % N else []) and adds == len(partials) - 1,
            "RMS channel coverage")
    inv = by_pc[inverse]
    require(int(cmds[inverse]["repeat"]) == int(cmds[inverse]["interval"]) == 1
            and [c["operation"] for c in inv] == (
                ["Multiply", "Add", "Rsqrt", "Multiply", "Add"] + ["Multiply"] * 4
                + ["Add"] + ["Multiply"] * 3 + ["Bypass"])
            and all(c["output_format"] == "FP32" for c in inv)
            and [c["emit"] for c in inv] == ["0"] * 12 + ["1", "1"], "RMS correction chain")
    expected = [(None, 1/width), (0, 1.e-5), (1, None), (None, 1/width), (3, 1.e-5),
                (2, 4), (2, 1.), (5, 6), (7, -.5), (8, 1.5), (6, 1.), (10, 1.), (9, 11), (12, None)]
    for pc, (c, operands) in enumerate(zip(inv, expected)):
        for side, source in zip(("lhs", "rhs"), operands):
            if source is None:
                require(c[side + "_source"] == ("Stream" if side == "lhs" else "None"), "RMS input")
            elif isinstance(source, int):
                require(c[side + "_source"] == "Column" and int(c[side + "_index"]) == source,
                        f"RMS dependency {pc}")
            else:
                require(c[side + "_source"] == "Immediate"
                        and int(c[side + "_bits"]) == int(np.float32(source).view(np.uint32)),
                        f"RMS constant {pc}")
    transposes = 0
    for side in ("E", "W"):
        signal = real[f"SXM.{side}.Transpose"]
        occupancy = np.zeros_like(signal)
        prior = -N
        for op in command_rows(icu, "sxm_transpose_" + side, "execution"):
            issue = int(op["start_cycle"])
            f = fields(op["details"])
            offset = int(f["output_offset"])
            sources.append((issue, side, int(f["source_stream_base"]), int(f["destination_stream_base"])))
            end = issue + offset + N + 19  # MAX has 20 superlanes
            require(op["opcode"] == "SXM_FIFO_TRANSPOSE" and offset == N + 1
                    and int(op["expanded_fu_issues"]) == 1 and issue >= prior + N
                    and end <= len(signal), "norm FIFO bounds")
            occupancy[issue:end] = True
            prior = issue
            transposes += 1
        require(np.array_equal(signal, occupancy), f"{side} FIFO trace mismatch")
    require(transposes in (len(partials) + 2, len(partials) + 4), "factor broadcast")
    direct = check_rms_routes(icu, samples, sources, int(cmds[inverse]["accept_cycle"]))
    return dict(fifo_commands=transposes, reduction_words=len(partials), paired_reductions=independent,
                ordered_adds=adds, forwarded_words=direct,
                last_word=partials[-1], inverse_columns=len(inv))


def check_terminal_columns(name, cmds, by_pc):
    """Read the arithmetic and rounding chain of every output word.
    Several independent train results may share an NVX2 command."""
    norm = name in ("msa", "mlp")
    ops = ["Multiply", "Add", "Bypass"]
    if norm:
        ops = ["Multiply", "Multiply"] + ops
    if name == "res1":
        ops = ["Bypass"] + ops
    formats = ["FP32"] * int(norm) + ["BF16"] * (len(ops) - int(norm))
    left = 17 * N
    seen = Counter()
    for pc in reversed(range(len(cmds))):
        if not left:
            break
        command, parts = cmds[pc], by_pc[pc]
        active = int(command["repeat"])
        require(active in (N, N // 4) and int(command["interval"]) == 1
                and 0 < len(parts) <= 16 and len(parts) % len(ops) == 0, "affine command size")
        for pos in range(0, len(parts), len(ops)):
            chain = parts[pos:pos+len(ops)]
            require([c["operation"] for c in chain] == ops and [c["output_format"] for c in chain] == formats
                    and [int(c["emit"]) for c in chain] == [0] * (len(ops) - 2) + [1, 1],
                    f"affine RNE boundary {name} {pc}")
            if name == "res1":
                require(chain[0]["lhs_format"] == "FP32", "O input type")
            for i in range(1, len(chain)):
                dependencies = [side for side in ("lhs", "rhs") if chain[i][side + "_source"] == "Column"]
                require(len(dependencies) == 1, "independent affine chains")
                p = dependencies[0]
                require(chain[i][p + "_index"] == chain[i-1]["column"]
                        and chain[i][p + "_format"] == formats[i-1], "affine operand round")
            require(chain[-2][("lhs" if norm else "rhs") + "_source"] == "Column",
                    "reordered affine add")
            left -= active
        seen[len(parts) // len(ops)] += 1
    require(left == 0 and (norm or sum(seen.values()) == len(cmds)), "affine coverage")
    return dict(groups=dict(seen), terminal_frames=sum(seen.values()), word_rows=17*N)


def inspect_program(name, icu, real, stage, fused, resident=False):
    length = len(real["VXM.Command"])
    expected = np.zeros((4, length), dtype=np.uint8)
    path = icu / "native_mxm_runs.csv"
    compute = 0
    for run in records(path) if path.exists() else ():
        if run["stream"] != "compute":
            continue
        u, t, n, step = (int(run[x]) for x in ("unit", "start", "count", "interval"))
        require(
            0 <= u < 4 and n >= 1 and step >= 1 and 0 <= t <= t + (n - 1) * step < length, "MXM run bounds"
        )
        expected[u, t : t + n * step : step] += 1
        compute += 1
    for unit, k in enumerate(MXM):
        require(np.array_equal(expected[unit], real[k]), f"MXM issue mismatch {name} {k}")
    require((compute > 0) == (name in MAC), f"missing or unexpected projection {name}")
    cmds = list(records(icu / "vxm_program.csv"))
    require(len(cmds) == stage["vxm_commands"] and stage["added_launch_cycles"] == 0, "program size")
    require(
        [int(q["accept_cycle"]) for q in cmds] == np.flatnonzero(real["VXM.Command"]).tolist(),
        f"VXM acceptance mismatch {name}",
    )
    if name == "ffn":
        read_columns(icu)
    columns = defaultdict(list)
    file = icu / "vxm_columns.csv"
    if file.exists():
        for col in records(file):
            columns[int(col["pc"])].append(col)
    arithmetic = np.zeros((16, length), dtype=np.uint8)
    isa = Counter()
    for pc, cmd in enumerate(cmds):
        require(pc == int(cmd["pc"]), "program order")
        variant = cmd.get("isa") or "NVX1"
        isa[variant] += 1
        if variant != "NVX2":
            require(variant == "NVX1" and pc not in columns, "missing frame ISA")
            continue
        chain = columns[pc]
        require(
            [int(c["column"]) for c in chain] == [i for i in range(16) if int(cmd["active_mask"]) & (1 << i)],
            "NVX2 mask",
        )
        for c in chain:
            require(
                all(c[k] == cmd[k] for k in ("repeat", "interval", "accept_cycle"))
                and int(c["result_offset"]) == int(c["issue_offset"]) + int(c["latency"]) - 1,
                "NVX2 timing",
            )
            if c["operation"] == "Bypass":
                continue
            t = int(c["accept_cycle"]) + int(c["issue_offset"])
            n, step = int(c["repeat"]), int(c["interval"])
            require(n > 0 and step > 0 and 0 <= t <= t + (n - 1) * step < length, "VXM bounds")
            arithmetic[int(c["column"]), t : t + n * step : step] += 1
        if not resident and name not in MAC and fused and pc >= len(cmds) - 17:
            expected_ops = (["Bypass"] if name == "res1" else []) + ["Multiply", "Add", "Bypass"]
            require(
                [c["operation"] for c in chain] == expected_ops
                and all(c["output_format"] == "BF16" for c in chain)
                and [int(c["emit"]) for c in chain] == [0] * (len(chain) - 2) + [1, 1]
                and cmd["interval"] == "1"
                and int(cmd["repeat"]) == N,
                f"broken affine RNE boundary {name} {pc}",
            )
            add = chain[-2]
            product = "lhs" if name in ("msa", "mlp") else "rhs"
            require(
                add[product + "_source"] == "Column"
                and add[product + "_format"] == "BF16"
                and add[product + "_index"] == chain[-3]["column"],
                "affine product round",
            )
            if name == "res1":
                require(
                    chain[0]["lhs_format"] == "FP32"
                    and chain[1]["rhs_source"] == "Column"
                    and chain[1]["rhs_format"] == "BF16",
                    "O rounding before gate",
                )
    require(isa["NVX2"] == len(columns), "unknown column pc")
    for i, key in enumerate(VXM):
        require((arithmetic[i] <= real[key]).all(), f"{name} missing NVX2 {key}")
        if not isa["NVX1"]:
            require(np.array_equal(arithmetic[i], real[key]), f"{name} extra {key} issue")
    extra = {}
    if resident and name not in MAC:
        require(fused and len(cmds) == isa["NVX2"], "unfused resident command")
        extra["column_packing"] = check_terminal_columns(name, cmds, columns)
        if name in ("msa", "mlp"):
            extra["rms"] = check_rms_program(
                icu, cmds, columns, len(cmds) - extra["column_packing"]["terminal_frames"], real)
    elif fused and name not in MAC:
        require(len(cmds) == (68 if name in ("msa", "mlp") else 17) == isa["NVX2"], "unfused affine")
    return dict(
        **extra,
        mxm_runs=compute,
        mxm_slots=expected.sum(axis=1).tolist(),
        vxm_frames=len(cmds),
        isa=dict(isa),
        nvx2_arithmetic=int(arithmetic.sum()),
        swiglu_blocks=45 if name == "ffn" else 0,
    )


def decode_dma(words, side, write):
    """C2cDmaIcuPacket is two 96-bit words, plus queue control opcodes."""
    packets = []
    for pc, tail in enumerate(words):
        if not (tail >> 95):
            continue
        require(pc and tail >> 64 == 1 << 31, "invalid DMA continuation")
        head = words[pc - 1]
        require(
            (head & 3) == 0
            and not (head >> 55)
            and (head >> 2 & 1) == int(write)
            and (head >> 3 & 1) == side,
            "DMA opcode or side",
        )
        count, stride = (head >> 7 & 65535) + 1, head >> 23 & 65535
        require(stride == 320, "non-unit DMA word stride")
        packets.append((tail & ((1 << 64) - 1), count, head >> 4 & 7))
    return packets


def check_diagnostic_image(task, diagnostic, pages, exported):
    """A diagnostic download allocates DDR space for previously resident words.

    The only admissible relocation is the exact number of bytes already
    downloaded. Locate the actual raw-macro queues via their decoded PCs and
    require byte identity for all other fields, including opcodes and flags.
    """
    name = "actual.runtime.ftlpu"
    timed = (task / name).read_bytes()
    original = diagnostic / name
    other = bytearray(original.read_bytes())
    require(len(timed) == len(other), "different diagnostic image sizes")
    offset = exported * 320 if pages else 0
    checked = 0
    if pages:
        for side, label in enumerate("EW"):
            def dma(folder):
                rows = list(command_rows(folder / "icu", "c2c_dma_" + label, "execution"))
                require([int(x["pc_word"]) for x in rows] == list(range(len(rows))), "DMA PC order")
                return [int(x["raw_words"], 16) for x in rows]

            left, right = dma(task), dma(diagnostic)
            a, b = decode_dma(left, side, False), decode_dma(right, side, False)
            require(len(left) == len(right) and len(a) == len(b) == pages * 8 and
                    [(addr + offset, n, lane) for addr, n, lane in a] == b,
                    "unexpected diagnostic page relocation")
            # In FTLPUB01 v43 each raw ICU word has a 5-byte wrapper.
            first = next(i for i, x in enumerate(left) if x >> 95)
            signature = left[first].to_bytes(12, "little")
            require(timed.count(signature) == 1, "ambiguous DMA queue")
            start = timed.index(signature) - 17 * first
            require(0 <= start < len(timed), "DMA queue origin")
            for i, (x, y) in enumerate(zip(left, right, strict=True)):
                pos = start + 17 * i
                require(timed[pos:pos + 12] == x.to_bytes(12, "little") and
                        other[pos:pos + 12] == y.to_bytes(12, "little"), "DMA PC not present in image")
                if x >> 95:
                    require(y == x + offset, "changed DMA continuation")
                    other[pos:pos + 8] = timed[pos:pos + 8]
                    checked += 1
                else:
                    require(x == y, "modified DMA command")
    require(timed == other, "diagnostic image changed outside weight DMA address")
    return dict(image=sha(original), ddr_relocation_bytes=offset, addresses=checked)


def fields(detail):
    return dict(re.findall(r"(\w+)=(\S+)", detail))


def command_rows(icu, name, phase):
    with (icu / (name + ".icu.csv")).open(encoding="utf-8-sig") as src:
        for command in csv.DictReader(line for line in src if not line.startswith("#")):
            if command["phase"] == phase:
                yield command


def weight_issues(icu, side, label, issue, pages):
    """Match actual transport PCs to DMA, RX and the synchronised MEM port.

    The DMA iMEM is a list of 96-bit words. Each DMA request consumes two
    consecutive words. Pre-execution loads use a different PC numbering.
    """
    raw = list(command_rows(icu, "c2c_dma_" + label, "execution"))
    require([int(c["pc_word"]) for c in raw] == list(range(len(raw))), "non-contiguous DMA image")
    words = [int(c["raw_words"], 16) for c in raw]
    packets = decode_dma(words, side, False)
    pcs = [i - 1 for i, x in enumerate(words) if x >> 95]
    require(len(packets) == 8 * len(pages), "missing weight loads")
    tags = {}
    for i, (pc, (address, n, lane)) in enumerate(zip(pcs, packets, strict=True)):
        t, args = issue.pop(("DMA", pc))
        page = pages[i // 8]
        tag = words[pc] >> 39 & 65535
        require(
            page["first_dma"] <= t < page["transport_ready"]
            and (lane, n, address) == tuple(int(args[k]) for k in ("stream", "vectors", "ddr4"))
            and (tag, lane) not in tags,
            "weight DMA mismatch",
        )
        tags[tag, lane] = i // 8, n
    dest = {}
    totals = Counter()
    for c in command_rows(icu, "c2c_rx_" + label, "execution"):
        if c["opcode"] != "RECEIVE":
            require(c["opcode"] == "SYNC_LAUNCH", "unrecognized RX control")
            continue
        word = int(c["raw_words"], 16)
        lane, port = (word >> 4) & 7, (word >> 7) & 31
        tag, count = (word >> 28) & 65535, ((word >> 12) & 65535) + 1
        s, bank = (word >> 46) & 63, word >> 52
        page_index, n = tags.pop((tag, lane))
        page = pages[page_index]
        t, args = issue.pop(("RX", int(c["pc_word"])))
        require(
            word & 15 == 4 | side << 3
            and (word >> 44) & 3 == 1 | side << 1
            and page["first_rx"] <= t < page["transport_ready"]
            and n == count
            and tuple(int(args[k]) for k in ("stream", "target_slice", "bank")) == (lane, s, bank)
            and bank == page["bank"]
            and 20 <= s < 28
            and port in page["ports"],
            "weight receive mismatch",
        )
        key = s, bank, port, tag
        require(key not in dest, "reused live page synchronization")
        dest[key] = n
        totals[page_index] += 320 * n
    require(
        not tags and not issue and all(totals[i] == p["bytes"] for i, p in enumerate(pages)),
        "weight transfer coverage",
    )
    for s in range(20, 28):
        for bank in range(2):
            for c in command_rows(icu, f"mem_{label}_slice{s:02}_bank{bank}", "execution_transport"):
                hdr, raw = [int(x, 16) for x in c["raw_words"].split(";")]
                tag, count = (hdr >> 18) & 65535, ((hdr >> 2) & 65535) + 1
                sr, base = (raw >> 5) & 63, raw >> 17
                require(
                    hdr & 3 == 3
                    and hdr >> 88 == 6
                    and ((hdr >> 64) & 0xFFFFFF) == 0
                    and (hdr >> 34) & 65535 == 10 - s // 4
                    and (hdr >> 50) & 16383 == 1
                    and raw & 0x1FFFF == (sr << 5) | 4
                    and sr >= 32
                    and 0 <= base <= 2048 - count
                    and dest.pop((s, bank, sr - 32, tag)) == count,
                    "invalid weight WriteSync",
                )
    require(not dest, "missing MEM weight destinations")
    return sum(totals.values())


def weight_timing(folder, icu, segment, timing, origin, count):
    """Reconstruct union of page holds from observed transport completions.

    One stop can guard more than one weight. It releases at the last
    transport_ready, one edge before the runtime reports actual_ready.
    """

    def events(kind):
        return [
            dict((k, int(v)) for k, v in fields(l).items())
            for l in segment.splitlines()
            if "executable page " + kind + ":" in l
        ]

    plan = {p["binding"]: p for p in events("plan")}
    done = events("complete")
    require(
        len(plan) == len(done) == count and {p["binding"] for p in done} == set(plan),
        "page count or identity",
    )
    if not count:
        require(timing["pure_wait"] == timing["holds"] == 0, "unexpected page waits")
        return {}
    lo, hi = timing["input"], timing["ready"]
    waves = {s: {} for s in "EW"}
    issues = {s: {} for s in "EW"}
    observed = {
        k: np.zeros(hi, dtype=bool) for k in ["ICU.PageReadyWait", "ICU.ComputeHold", "ICU.ComputeFrozen"]
    }
    consumed = Counter()
    for row in records(folder / "runtime.pipeline.csv"):
        name = row["resource"]
        if name in observed:
            for a, b in emit_intervals(row):
                observed[name][a:b] = True
        elif name == "Paging.Consumer":
            f = fields(row["detail"])
            consumed[int(f["logical_cycle"]), int(row["start"]) + origin] += int(f["issues"])
        elif name.startswith(("C2C.E.", "C2C.W.")):
            _, s, op = name.split(".", 2)
            start, end = int(row["start"]), int(row["end"])
            if not lo <= start < hi or op not in {"DMA", "RX", "Prefetch"}:
                continue
            f = fields(row["detail"])
            require(f["issues"] == "1" and row["pattern"] == "single", "ambiguous page event")
            if op == "Prefetch":
                binding = int(f["bindings"])
                require(binding not in waves[s], "duplicate page event")
                waves[s][binding] = dict(
                    start=start + origin,
                    transport_ready=end + origin,
                    first_rx=int(f["first_rx_cycle"]),
                    first_dma=int(f["first_dma_cycle"]),
                    bank=int(f["bank"]),
                    stop=int(f["stop_cycle"]),
                    lease=int(f["lease_cycle"]),
                    bytes=int(f["bytes"]),
                    ports=set(map(int, f["fabric_streams"].split("/"))),
                )
            else:
                key = op, int(f["pc"])
                require(key not in issues[s], "repeated C2C command")
                issues[s][key] = start + origin, f
    for s in "EW":
        require(set(waves[s]) == set(plan), "missing page envelope")
    total = sum(
        weight_issues(icu, i, s, issues[s], [waves[s][p["binding"]] for p in done])
        for i, s in enumerate("EW")
    )
    predicted = np.zeros(hi, dtype=bool)
    releases = Counter()
    holds = 0
    previous = 0
    for p in done:
        key = p["binding"]
        ready = p["transport_ready"]
        stop = waves["E"][key]["stop"]
        first = origin + lo + holds + stop
        require(
            previous <= p["actual_start"] < ready
            and ready + 1 == p["actual_ready"] <= origin + hi
            and all(p[k] == plan[key][k] for k in ("page", "bank"))
            and p["consumer"] == plan[key]["ready"],
            "weight lease mismatch",
        )
        for s in "EW":
            wave = waves[s][key]
            require(
                (wave["start"], wave["transport_ready"], wave["stop"], wave["lease"], wave["bank"])
                == (p["actual_start"], ready, stop, p["planned_start"], p["bank"]),
                "page timeline mismatch",
            )
        delay = max(0, ready - first)
        predicted[first - origin : first - origin + delay] = True
        holds += delay
        releases[stop] += 1
        previous = ready
    require(total == sum(p["physical_bytes"] for p in plan.values()), "weight payload bytes")
    require(
        holds == timing["pure_wait"] and all(np.array_equal(predicted, m) for m in observed.values()),
        "observed waits disagree with weight arrivals",
    )
    ticks = np.flatnonzero(~predicted[lo:]) + lo + origin
    require(
        consumed == Counter({(k, int(ticks[k])): v for k, v in releases.items()}), "consumer release time"
    )
    return dict(
        physical_bytes=total,
        stops=len(releases),
        weight_dma=16 * count,
        weight_rx=16 * count,
        weight_write_sync=16 * count,
        observed_hold=holds,
    )


def preprogram(icu, stem):
    for row in command_rows(icu, stem, "pre_execution"):
        yield int(row["load_id"]), [int(x, 16) for x in row["raw_words"].split(";")]


def load_addresses(icu, completed):
    """Follow each input DMA across the actual RX fabric to MEM.WriteSync.

    Queue-local PC and stream numbers can be reused in different waves.
    Retain the pre_execution load_id in all three lookups.
    """
    seen = Counter()
    all_loads = 0
    for side, label in enumerate("EW"):
        requests = {}
        for wave, (word,) in preprogram(icu, f"c2c_rx_{label}"):
            lane, port = (word >> 4) & 7, (word >> 7) & 31
            tag, n = (word >> 28) & 65535, ((word >> 12) & 65535) + 1
            s, bank = (word >> 46) & 63, word >> 52
            require(
                word & 15 == 4 | side << 3 and (word >> 44) & 3 == 1 | side << 1 and s < 44 and bank < 2,
                "RX route or notify",
            )
            k = wave, lane, tag
            require(k not in requests, "duplicate pre-load tag on RX lane")
            requests[k] = port, n, s, bank
        destinations = {}
        for file in icu.glob(f"mem_{label}_slice*_bank*.icu.csv"):
            suffix = file.name.removesuffix(".icu.csv")
            m = re.fullmatch(r"mem_[EW]_slice(\d+)_bank(\d+)", suffix)
            s, bank = map(int, m.groups())
            for wave, (hdr, raw) in preprogram(icu, suffix):
                n, tag = ((hdr >> 2) & 65535) + 1, (hdr >> 18) & 65535
                delay = (hdr >> 34) & 65535
                stream, base = (raw >> 5) & 63, raw >> 17
                stride = (hdr >> 50) & 16383
                require(
                    hdr & 3 == 3
                    and hdr >> 88 == 6
                    and ((hdr >> 64) & 0xFFFFFF) == n - 1
                    and delay == 10 - s // 4
                    and stride == 1
                    and raw & 0x1FFFF == (stream << 5) | 4
                    and stream >= 32
                    and base + n <= 2048,
                    "unexpected MEM.WriteSync geometry",
                )
                k = wave, tag, stream - 32, n, s, bank
                require(k not in destinations, "duplicate pre-load MEM destination")
                destinations[k] = base
        groups = defaultdict(list)
        for wave, words in preprogram(icu, f"c2c_dma_{label}"):
            groups[wave].extend(words)
        for wave, words in groups.items():
            heads = [words[i - 1] for i, x in enumerate(words) if x >> 95]
            for head, (addr, n, lane) in zip(heads, decode_dma(words, side, False), strict=True):
                tag = (head >> 39) & 65535
                port, count, s, bank = requests.pop((wave, lane, tag))
                require(count == n, "input length mismatch")
                base = destinations.pop((wave, tag, port, n, s, bank))
                all_loads += 1
                for i in range(n):
                    a = addr + i * 320
                    if a in completed:
                        seen[side, a, bank, s, base + i] += 1
        require(not requests and not destinations, "unmatched RX or MEM inputs")
    return seen, all_loads


def stores(folder, start, stop, addrs):
    # Capture the unmodified iMEM *after* each full drain and before reload.
    groups = defaultdict(list)
    saved = defaultdict(set)
    issues = {}
    for row in records(folder / "actual.ddr_store_icu.tsv"):
        a, b = int(row["batch_start"]), int(row["batch_end"])
        kind, iq = row["queue"], int(row["queue_index"])
        group = groups[a, b, kind, iq]
        parts = [int(x, 16) for x in row["word_u32_low_first"].split()]
        require(
            int(row["binding"]) == 0
            and len(parts) == 3
            and int(row["pc"]) == len(group)
            and int(row["queue_issued"]) > 0,
            "unexecuted or incomplete store program",
        )
        group.append(sum(x << (32 * i) for i, x in enumerate(parts)))
        stat = int(row["queue_issued"]), int(row["sync_completed"])
        require(issues.setdefault((a, b, kind, iq), stat) == stat, "changing queue issue count")
        saved[a, b].add(kind)
    cursor = start
    for (a, b), kinds in sorted(saved.items()):
        require(a == cursor < b and kinds == {"MEM", "C2C.TX", "C2C.DMA"}, "store issue coverage")
        cursor = b
    require(cursor == stop, "store span does not match device clock")
    # Match each raw DMA.Store to its unique TX request and MEM.ReadSync.
    # A mere address-set match would miss an exchange of two source rows.
    locations = Counter()
    bursts = 0
    used = set()
    for (a, b, kind, side), words in groups.items():
        if kind != "C2C.DMA":
            continue
        packets = decode_dma(words, side, True)
        wave = (a, b, "C2C.TX", side)
        tx = groups.get(wave, [])
        require(
            len(packets) == len(tx) == len(set(q[2] for q in packets)) and len(words) == 3 * len(tx),
            "unpaired transport endpoints",
        )
        used.add(wave)
        used.add((a, b, kind, side))
        for addr, n, lane in packets:
            require(0 < n <= 32 and lane < len(tx), "MAX FIFO burst or lane")
            bank, here, slice_id, row = addrs[addr]
            require(here == side, "DMA store side")
            tag = 0x8000 + lane
            route = (
                (side << 3)
                | (lane << 4)
                | (lane << 7)
                | ((n - 1) << 12)
                | (tag << 28)
                | (1 << 44)
                | (side << 45)
                | (slice_id << 46)
                | (bank << 52)
            )
            require(tx[lane] == route, "TX side, tag, length, MEM endpoint or SR mismatch")
            mem = (a, b, "MEM", (44 * side + slice_id) * 2 + bank)
            sync = (6 << 88) | ((n - 1) << 64) | (1 << 50) | (tag << 18) | ((n - 1) << 2) | 3
            read = ((row << 15) | (lane << 3)) << 2
            require(
                mem not in used and groups.get(mem) == [sync, read] and issues[mem] == (n, 1),
                "MEM read not synchronized to its TX request",
            )
            used.add(mem)
            for j in range(n):
                pos = addr + j * 320
                require(addrs.get(pos) == (bank, side, slice_id, row + j), "store address order")
                locations[pos] += 1
            bursts += 1
        require(issues[wave] == issues[a, b, kind, side] == (len(tx), 0), "incomplete DMA burst")
    require(len(used) == len(groups) and locations == Counter(addrs.keys()), "incomplete DMA store")
    return dict(
        store_waves=len(saved), store_bursts=bursts, store_imem_words=sum(len(ws) for ws in groups.values())
    )


def check_edges(folder, icu, part, history, timing, origin):
    name = part["name"]
    edges = part["bindings"]
    producer = {e["view"]["binding_index"]: e["source"]["package"] for e in edges}
    extent = {
        e["view"]["binding_index"]: ddr_column_extent(e["view"]["source_offset"], e["view"]["shape"][1])
        * (4 if e["view"]["dtype"] == "f32" else 2)
        for e in edges
    }
    require(
        len(edges) == len(producer)
        and {int(k): v["package"] for k, v in part["edges"].items()} == EXPECTED[STAGES.index(name)],
        "logical graph connectivity",
    )
    done = set().union(*history.values())
    written, targets = {}, set()
    reads, imported = Counter(), defaultdict(set)
    counts = Counter()
    for x in records(folder / "actual.ddr_handoff.tsv"):
        i, bank, side, s, row, n, address = (
            int(x[k]) for k in "binding bank hemisphere slice row words ddr_address".split()
        )
        op = x["direction"]
        require(
            bank in (0, 1)
            and side in (0, 1)
            and 0 <= s < 44
            and 0 < n <= 2048 - row <= 2048
            and address >= 0,
            "invalid SRAM or DDR span",
        )
        for k in range(n):
            key, a = (op, bank, side, s, row + k), address + k * 320
            require(key not in targets, "reused physical destination")
            targets.add(key)
            if op == "store":
                require(i == 0 and a not in written and a not in done, "overwritten DDR word")
                written[a] = (bank, side, s, row + k)
            else:
                require(
                    op == "load" and i in producer and a in history[producer[i]],
                    f"{name} uncommitted input {i}",
                )
                reads[side, a, bank, s, row + k] += 1
                imported[i].add(a)
                counts[producer[i]] += 1
    require(
        set(imported) == set(producer) and all(len(imported[i]) == extent[i] for i in extent),
        "column view byte-plane coverage",
    )
    actual, bursts = load_addresses(icu, done)
    require(actual == reads, "actual DMA.Load to MEM differs from the handoff")
    data = dict(
        bindings=len(edges),
        all_input_bursts=bursts,
        load_words=sum(reads.values()),
        store_words=len(written),
        reads_from={STAGES[k]: v for k, v in counts.items()},
    )
    if name != STAGES[-1]:
        require(len(written) == 17 * N * (4 if name == "attention" else 2), "incomplete intermediate store")
        data.update(stores(folder, origin + timing["ready"], origin + timing["end"], written))
    else:
        require(not written, "unexpected persistent output")
    history[STAGES.index(name)] = set(written)
    return data


def compare_output(folder, reference, report):
    name = folder.name
    file, ref = folder / "output0.bin", reference / ("native-" + name + ".bin")
    require(sha(ref) == report["outputs"]["native"][name], "reference manifest mismatch")
    dtype = "<u4" if name == "attention" else "<u2"
    x = np.fromfile(file, dtype)
    y = np.fromfile(ref, dtype)
    require(len(x) == len(y) == N * H and file.stat().st_size == x.nbytes, f"result length {name}")
    neq = x != y
    if neq.any():
        i = int(np.flatnonzero(neq)[0])
        raise ValueError(f"{name}: {neq.sum()} differences, first {divmod(i,H)}: {x[i]:x} vs {y[i]:x}")
    return dict(
        sha256=sha(file),
        dtype="f32" if name == "attention" else "bf16",
        elements=len(x),
        native_bit_differences=0,
        reference=report["comparisons"][name],
    )


def merge_trace(root, offset, file):
    # Preserve every pattern and recurrence. Only relocate the time origin.
    # The runner starts the next command on the same DDR/chip at this clock.
    with file.open("w", encoding="utf8", newline="") as out:
        writer = None
        for name, t0 in offset.items():
            for event in records(root / name / "runtime.pipeline.csv"):
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=list(event), lineterminator="\n")
                    writer.writeheader()
                for k in ("start", "end"):
                    event[k] = int(event[k]) + t0
                event["detail"] += " package=" + name
                writer.writerow(event)


def provenance(folder):
    identity = [line.split()[0] for line in (folder / "identity.sha256").read_text().splitlines()]
    require(len(identity) == 3 and identity[-1] == sha(folder.parent / "launch.json"), "program identity")
    command = (folder / "launch.cmd").read_text().split()
    require(
        len(command) == 2 + 3 * len(STAGES)
        and command[1] == "--package"
        and command[2::3] == [n + "/model.ftlpum" for n in STAGES]
        and command[3::3] == [n + "/launch.txt" for n in STAGES],
        "missing package chain",
    )
    return dict(
        runner=identity[0],
        exporter=identity[1],
        manifest=identity[-1],
        launch=(folder / "launch.cmd").read_text().strip(),
    )


def check_mxm(raw, unit, runs):
    # Native MXM macros omit the count, repeat interval, and address step
    # at their respective defaults. Check all five streams, not only MACs.
    words = np.frombuffer(raw, "<u4").tolist()
    require(
        0 <= unit < 4
        and 12 <= len(words) <= 12 + 5 * 4096
        and words[3] == unit
        and 0 < words[11] == len(runs) <= 4096,
        "MXM image shape",
    )
    streams = "compute load parameter dequant backend".split()
    encoded = []
    for run, r in enumerate(runs):
        require(
            run == int(r["run"])
            and [int(r[f]) for f in ("rows", "weight_buffer", "unit", "result_stream", "weight_q_stream")]
            == words[1:6],
            "MXM source stream",
        )
        start, n, ii, cmd, step, token, buffer = [
            int(r[k])
            for k in "start count interval command_word address_step per_token task_weight_buffer".split()
        ]
        header = (
            streams.index(r["stream"])
            | token << 3
            | buffer << 4
            | (n != 1) << 5
            | (ii != 1) << 6
            | (step != 0) << 7
            | cmd << 8
        )
        encoded.extend((header, start))
        if n != 1:
            encoded.append(n)
        if ii != 1:
            encoded.append(ii)
        if step:
            encoded.append(step & 0xFFFFFFFF)
    require(words[12:] == encoded, "MXM issue export differs from raw image")


def image_inventory(icu, name, stage, index):
    # Native programs live in dedicated stores. The exporter retains the
    # historical NVX1 filename for an NVX2 image. Always check the magic.
    metadata = load(icu / "program.json")
    program = (icu.parent / "actual.runtime.ftlpu").read_bytes()
    flags = int.from_bytes(program[403:407], "little")
    barriers = int.from_bytes(program[399:403], "little")
    uses = int.from_bytes(program[391:395], "little")
    require(
        len(program) >= 411
        and barriers <= 1024
        and bool(flags & 1) == metadata["common_barrier_protocol"]
        and bool(flags & 2) == metadata["transport_overlap_protocol"]
        and uses == metadata["weight_page_uses"] == stage["weight_page_uses"]
        and (not uses or (flags & 3 == 3 and barriers > 0))
        and not metadata["overlap_analysis_fallback"],
        "unexpected execution protocol",
    )
    queues = list(records(icu / "index.csv"))
    families = dict(
        mem=176,
        vxm=8,
        mxm_load=4,
        mxm_compute=4,
        mxm_dequant=4,
        sxm_transpose=2,
        sxm_permute=2,
        c2c_dma=2,
        c2c_tx=2,
        c2c_rx=2,
    )
    require(
        Counter(row["resource"] for row in queues) == families
        and set(row["file"] for row in queues) == set(p.name for p in icu.glob("*.icu.csv")),
        "MAX queue index",
    )
    for q in queues:
        index.append(dict(package=name, **q, sha256=sha(icu / q["file"])))
    peak = Counter()
    for path in icu.glob("*.icu.csv*.imem.bin"):
        family = path.name.split("_", 1)[0]
        cap = {"mem": 131072, "c2c": 32768, "sxm": 2048}[family]
        words, rem = divmod(path.stat().st_size, 12)
        require(not rem and words <= cap, "raw macro iMEM capacity")
        peak[family] = max(peak[family], words)
    native = {}
    runs = defaultdict(list)
    if name in MAC:
        for r in records(icu / "native_mxm_runs.csv"):
            runs[int(r["unit"])].append(r)
        require(set(runs) == set(range(4)), "incomplete MXM units")
    for row in records(icu / "native_images.csv"):
        file = icu / row["file"]
        raw = file.read_bytes()
        magic = raw[:4].decode()
        n, unit = int(row["words"]), int(row["unit"])
        require(len(raw) == int(row["bytes"]) == n * 4 and program.count(raw) == 1, "invalid native image")
        if magic == "NMX2":
            check_mxm(raw, unit, runs[unit])
        else:
            require(
                magic in ("NVX1", "NVX2")
                and unit == 0
                and 3 <= n <= 3 + 25 * 4096
                and 0 < stage["vxm_commands"] == int.from_bytes(raw[8:12], "little") <= 4096,
                "VXM image shape",
            )
        key = magic + "." + str(unit)
        require(key not in native, "duplicate native image")
        native[key] = dict(words=n, sha256=sha(file))
    require(
        len(native) == metadata["native_image_count"] == (5 if name in MAC else 1)
        and sum(d["words"] for d in native.values()) == metadata["native_image_words_32"],
        "incomplete native programs",
    )
    return dict(
        queues=len(queues),
        active_queues=sum(int(x["active"]) for x in queues),
        peak_raw_macro_words=dict(peak),
        native_images=native,
    )


def write_index(path, items):
    with path.open("w", newline="", encoding="utf8") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def ranges(evidence):
    labels = (
        "Norm 1 + AdaLN",
        "56-head Joint Attention + O",
        "Gated residual 1",
        "Norm 2 + AdaLN",
        "W1 + SwiGLU + W2",
        "Gated residual 2",
    )
    views = {}
    for name, label in zip(STAGES, labels, strict=True):
        row = evidence["packages"][name]
        start = row["begin"]
        stop = start + row["total"]["cycles"]
        views[label] = [start, stop]
    for name, label in zip(STAGES, labels, strict=True):
        row = evidence["packages"][name]
        views[label + " · execution"] = [row["begin"] + row["timing"]["input"], row["output_ready"]]
    end = evidence["total"]["cycles"]
    views["Final readback"] = [end, end + evidence["diagnostic_readback"]]
    return views


def report(root, ref, trace, fused, icu_index=None, diagnostic=None):
    hardware_index = []
    prog = provenance(root)
    launch = load(root.parent / "launch.json")
    resident = launch.get("transport") == "sram"
    if resident:
        require(diagnostic and diagnostic != root and (diagnostic / "finish.utc").is_file(), "need an independent diagnostic run")
        other = provenance(diagnostic)
        require(all(other[k] == prog[k] for k in ("runner", "exporter", "manifest")), "diagnostic provenance")
        dlog = (diagnostic / "run.log").read_text()
        require(len(re.findall(r"completed task 0 .*host_downloads=1 host_operations=0", dlog)) == len(STAGES),
                "missing isolated diagnostics")
    reference = load(ref / "reference.json")
    log = (root / "run.log").read_text()
    require(
        [p["name"] for p in launch["parts"]] == STAGES and (root / "finish.utc").exists(),
        "ordering or incomplete invocation",
    )
    sessions = log.split("sxm_architecture=fifo")[1:]
    require(len(sessions) == len(STAGES), "expected six device programs")
    stages = {}
    history = {}
    labels = {}
    origin = 0
    marks = {}
    require(len({p["target"] for p in launch["parts"]}) == 1, "inconsistent hardware")
    for ix, info in enumerate(launch["parts"]):
        name = info["name"]
        require(info["package"] == launch["sources"][name + "/model.ftlpum"], "model image mismatch")
        folder = root / name
        execution = folder / "task0"
        u = execution / "icu"
        marks[name] = origin
        keep = resident and ix + 1 < len(STAGES)
        if resident:
            require((folder / "resident.output").is_file() == keep, "unexpected retention marker")
            if keep:
                require((folder / "resident.output").read_text().strip() == str(ix)
                        and not (folder / "output0.bin").exists(), "timed intermediate download")
            comparison = check_diagnostic_image(
                execution, diagnostic / name / "task0", info["pages"], sum(map(len, labels.values()))
            )
            diagnostic_result = compare_output(diagnostic / name, ref, reference)
        result = diagnostic_result if keep else compare_output(folder, ref, reference)
        if resident:
            require(result["sha256"] == diagnostic_result["sha256"], "divergent diagnostic output")
            result["readback"] = "separate" if keep else "final"
        timings, signals = window(folder)
        (stage,) = info["stages"]
        require(stage["weight_page_uses"] == info["pages"], "executable weight mapping")
        program = inspect_program(name, u, signals, stage, fused, resident)
        program.update(image_inventory(u, name, stage, hardware_index))
        segment = sessions[ix]
        ((aliases, runtime, downloads),) = re.findall(
            r"completed task 0 device_aliases=(\d+) device_copies=0 host_uploads=(\d+)"
            r" host_downloads=(\d+) host_operations=0",
            segment,
        )
        require(int(aliases) == (len(info["bindings"]) + len(info.get("input_reuse", ())) if resident else 0), f"{name} alias count")
        require(int(runtime) == info["external_files"] and int(downloads) == int(not keep), f"{name} unplanned host transfers")
        traffic = weight_timing(folder, u, segment, timings, origin, info["pages"])
        # Cross-check the logical row, channel word and byte plane using the
        # linked binary descriptors, independently of the C++ layout packer.
        if resident:
            require(not timings["ddr_load"] and (not keep or not timings["store"]), "unexpected staging")
            links = check_resident_views(folder, segment, info, labels, ix)
        else:
            links = check_edges(folder, u, info, history, timings, origin)
            views = check_views(folder, segment, info, labels)
            require(links["load_words"] == views["matched_loads"], "delivery count mismatch")
            links.update(views)
        # The last transfer is for diagnosis only. Earlier stores are all
        # required by later DMA.Load instructions, including the residual fanout.
        wall = timings["end"] if ix + 1 < len(STAGES) else timings["ready"]
        counts = timings["mxm_slots"], timings["vxm_slots"], MAC.get(name, 0)
        stages[name] = dict(
            begin=origin,
            output_ready=origin + timings["ready"],
            timing=timings,
            icu=program,
            transfers=links,
            result=result,
            pages=info["pages"],
            weight_traffic=traffic,
            host_uploads=int(runtime),
            nominal_task=launch["sources"][name + "/task0.ftlpu"],
            runtime_image=sha(execution / "actual.runtime.ftlpu"),
            **({"diagnostic_comparison": comparison} if resident else {}),
            trace=sha(folder / "runtime.pipeline.csv"),
            linked_batch="batched planar inputs and DDR columns" in segment,
            **({"host_batch": "batched planar host inputs" in segment, "aliases": int(aliases)} if resident else {}),
            total=utilization(wall, *counts),
            net=utilization(timings["net"], *counts),
        )
        origin += timings["end"]

    def number(key):
        return sum(item["timing"][key] for item in stages.values())

    total = stages["res2"]["output_ready"]
    net = number("net")
    counted = number("mxm_slots"), number("vxm_slots"), sum(MAC.values())
    final_readback = stages["res2"]["timing"]["store"]
    interim = number("store") - final_readback
    require(total == net + number("pure_wait") + number("input") + interim, "unexplained device cycles")
    require(sum(q["transfers"]["bindings"] for q in stages.values()) == (176 if resident else 74), "view count")
    require(sum(q["pages"] for q in stages.values()) == 169, "weight pages")
    if resident:
        require(not interim and number("ddr_load") == 0, "unplanned intermediate DMA")
    else:
        require(sum(q["icu"]["vxm_frames"] for q in stages.values()) == (775 if fused else 1078),
                "full block frame count")
    require(reference["thresholds"] == dict(atol=2.0e-5, rtol=0.008, relative_l2=0.001), "error gate changed")
    board_gate = {
        key: metrics["outside"] == 0 and metrics["relative_l2"] <= 0.001
        for key, metrics in reference["comparisons"]["res2"].items()
    }
    evidence = dict(
        checkpoint=reference["revision"],
        synthetic_hidden=reference["input"],
        execution=prog,
        target=launch["parts"][0]["target"],
        packages=stages,
        host_operations=0,
        mxm_slots=counted[0],
        vxm_slots=counted[1],
        logical_mac=counted[2],
        frames=sum(q["icu"]["vxm_frames"] for q in stages.values()),
        total=utilization(total, *counted),
        net=utilization(net, *counted),
        first_input=stages["msa"]["timing"]["input"],
        all_host_input=number("host_input"),
        all_ddr_load=number("ddr_load"),
        handoff_store=interim,
        pure_wait=number("pure_wait"),
        net_idle=number("net_idle"),
        simultaneous=number("simultaneous"),
        diagnostic_readback=final_readback,
        source_thresholds=reference["thresholds"],
        end_to_end_threshold_pass=board_gate,
        native_bit_differences=0,
    )
    if resident:
        evidence.update(transport="sram", diagnostic_execution=other)
    if icu_index:
        write_index(icu_index, hardware_index)
        evidence["icu_index_sha256"] = sha(icu_index)
    if trace:
        merge_trace(root, marks, trace)
        cross = measure_trace(
            trace.parent, total, mxms_per_hemisphere=2, vxm_slots=16, trace_name=trace.name
        )["compute_window"]
        require(
            (cross["cycles"], cross["mxm_slot_cycles"], cross["vxm_slot_cycles"]) == (net, *counted[:2]),
            "aggregate differs from hardware timeline",
        )
        evidence["pipeline_sha256"] = sha(trace)
    return evidence


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path, help="ordered runner output, one folder per package")
    cli.add_argument("--ref", type=Path, required=True)
    cli.add_argument("--unfused", action="store_true", help="NVX1 vector control only")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--trace", type=Path, help="full Pipeline Viewer trace for this call")
    cli.add_argument("--icu-index", type=Path, help="combined queue index with per-file checksums")
    cli.add_argument("--ranges", type=Path, help="stage intervals for the offline viewer")
    cli.add_argument("--diagnostic", type=Path, help="same six-image run with readback for every resident output")
    a = cli.parse_args()
    info = report(a.run, a.ref, a.trace, not a.unfused, a.icu_index, a.diagnostic)
    if a.ranges:
        a.ranges.write_text(json.dumps(ranges(info), indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    a.out.write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    print(
        json.dumps(
            {
                k: info[k]
                for k in (
                    "total",
                    "net",
                    "pure_wait",
                    "diagnostic_readback",
                    "native_bit_differences",
                    "end_to_end_threshold_pass",
                )
            }
        )
    )
