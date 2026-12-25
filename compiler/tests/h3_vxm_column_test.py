"""Audit a saved PyTorch FFN case or an archived NVX2 run.

Use frontend_h3_ffn_test.py to compile and run. Optional negative tests
replay deliberately invalid copies of the saved Plan in a private directory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import subprocess


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def check_gate_return(packet):
    """Verify the actual NVX2 sources, both rounding points and SR arrival edges."""
    words = iter(int(x) & 0xffffffff for x in packet[1].split(",")[9:])
    columns = {}
    for c in (0, 1, 2, 3, 4, 5, 6, 15):
        op, inputs = next(words), next(words)
        sources = (inputs & 0x3fff, inputs >> 14)
        literals = tuple(next(words) for src in sources if src & 3 == 3)
        columns[c] = (op & 31, op >> 9, *sources, literals)
        if (op >> 5) & 1 != (c == 6):
            raise AssertionError("only C6 can emit the SwiGLU result")
    if next(words, None) is not None:
        raise AssertionError("unexpected Gate return payload")
    _, start, gate, _, _ = columns[0]
    if gate & 0x43 != 0x41 or gate >> 2 & 15 == 15 or gate >> 7:
        raise AssertionError("expected a BF16 Gate stream followed by Up")
    def col(index, bf16=False):
        return 2 | (index << 2) | (bf16 << 6)
    # Old NVX2 resolves Special0 by column. The all-column build names
    # EXP and RCP explicitly, without changing the retirement edges.
    explicit = columns[1][0] == 9
    expected = {
        15: (0, start, gate, 0, ()),
        0: (3, start, gate, 3, (0xbf800000,)),
        1: (9 if explicit else 6, start+2, col(0), 0, ()),
        2: (1, start+10, col(1), 3, (0x3f800000,)),
        3: (10 if explicit else 6, start+11, col(2), 0, ()),
        4: (3, start+19, col(15), col(3), ()),
        5: (1 | 16, start+21, col(4), 3, (0,)),
        6: (3 | 16, start+22, col(5, True), gate+4, ()),
    }
    if columns != expected:
        raise AssertionError("incorrect Gate return wiring, rounding or issue time")
    return explicit


def check_loaded_panels(path, *, hold_dequant=None, unequal_tails=False):
    """Prove buffer lifetimes for both S320 MAX projection page layouts."""
    from bisect import bisect_right
    with path.open(encoding="utf8") as source:
        stops, tiles, widths = [], [], []
        for line in source:
            if "c2c.window.binding:" in line and "schedule.timeline " in line:
                stops.append(int(re.search(r"end = (\d+)", line)[1]))
                widths.append(stops[-1] - int(re.search(r"start = (\d+)", line)[1]))
            if "schedule.native_w8_tile " in line:
                fields = dict(re.findall(r'(\w+) = "?(\w+)', line))
                start = int(fields["cycle"])
                tiles.append((start, start + int(fields["compute_offset"]), fields))
    if len(stops) != (105 if unequal_tails else 107) or len(tiles) != 2295 or stops != sorted(set(stops)):
        raise AssertionError("incomplete WS program")
    if unequal_tails:
        # A shorter final K group ends at the third block of the
        # second page. No dummy computes may be issued on its behalf.
        from collections import Counter
        suffix = [(bisect_right(stops, t), int(f["unit_id"]), f["backend"])
                  for t, _, f in tiles if t >= stops[-2]]
        if Counter((epoch, unit) for epoch, unit, _ in suffix) != {
                (104, 0): 6, (104, 2): 6, (105, 0): 6, (105, 2): 3}:
            raise AssertionError("incorrect per-hemisphere K extent")
        for unit, blocks in ((0, 12), (2, 9)):
            chain = [f["backend"] for t, _, f in sorted(tiles, key=lambda v: v[0])
                     if t >= stops[-2] and int(f["unit_id"]) == unit]
            if chain != ["store"] + ["acc_store"] * (blocks-2) + ["acc_out"]:
                raise AssertionError("broken independent partial-sum chain")
    if hold_dequant is not None:
        # A hold freezes the local clock. Parameter issue and compute
        # can straddle it, but a buffer cannot be loaded twice before use.
        if set(widths) != {1}:
            raise AssertionError("expected single-edge page holds")
        carried = set()
        by_unit, by_buffer = {}, {}
        for load, compute, fields in sorted(tiles, key=lambda t: t[0]):
            i = bisect_right(stops, load)-1
            j = bisect_right(stops, compute)-1
            if not 0 <= i <= j <= i+1 or int(fields["tokens"]) != 320:
                raise AssertionError("invalid held weight epoch")
            shift = load + int(fields["load_offset"]) + hold_dequant
            if compute < shift + 320:
                raise AssertionError("compute precedes loaded weights")
            if j > i:
                carried.add(j)
            unit = fields["unit_id"]
            key = unit, fields["buffer"]
            if compute < by_unit.get(unit, 0) or shift <= by_buffer.get(key, -1):
                raise AssertionError("overlapping compute or WS buffer reuse")
            by_unit[unit] = by_buffer[key] = compute + 320
        if not carried or len(by_unit) != 4 or len(by_buffer) != 8:
            raise AssertionError("missing cross-page resident weights or MXM")
        return
    epochs = [[] for _ in stops]
    for load, compute, fields in tiles:
        i = bisect_right(stops, load)-1
        j = bisect_right(stops, compute)-1
        if not 0 <= i <= j <= i+1 or int(fields["tokens"]) != 320:
            raise AssertionError("invalid resident weight epoch")
        if j > i and load+int(fields["load_offset"])+320 > stops[j]-99:
            raise AssertionError("weight ingress crosses the drain guard")
        epochs[i].append((load, compute, fields))
    for stop, prev, nxt in zip(stops[1:], epochs, epochs[1:]):
        last_parameter = max(a for a,_,_ in prev)
        kept = [(c,t) for a,c,t in prev if a >= last_parameter-1]
        first = min(a for a,_,_ in nxt)
        if not kept or any(c != first for c,_ in kept):
            raise AssertionError(f"uncovered first load at stop {stop}")
        for c, t in kept:
            unit = t["unit_id"]
            following = sorted((a,b,n) for a,b,n in nxt if n["unit_id"] == unit)
            if not following and t["backend"] == "acc_out":
                continue
            if not following or following[0][2]["buffer"] == t["buffer"]:
                raise AssertionError(f"overwritten resident buffer at stop {stop}")


def rejection_cases(plan, dual):
    """Only corrupt replay records. Never change the source program."""
    unequal = "ftlpu.plan.unequal_projection_tails"
    if unequal in plan:
        yield "unequal-tails", plan.replace(unequal, unequal + " = false"), (
            b"invalid unequal projection tail selection")
    extensions = {
        "columns": b"incompatible saved VXM column target",
        "pair_w1": b"incompatible saved W1 pairing policy",
        "pair_overlap": b"incompatible saved column input overlap policy",
        "pipeline": b"incompatible saved VXM pipeline policy",
        "split_results": b"incompatible saved MXM result policy",
        "aligned_weights": b"incompatible saved W8 scale boundary",
        "ii1": b"incompatible VXM column throughput",
        "local_inputs": b"incompatible column input ownership",
        "independent_scales": b"incompatible independent W8 scales",
        "simple_swiglu": b"incompatible SwiGLU arithmetic",
        "gate_return": b"incompatible Gate return routing",
    }
    for key, reason in extensions.items():
        name = "ftlpu.plan.vxm_" + key
        if name in plan:
            yield key, plan.replace(name, "ftlpu.removed_" + key), reason
    if "ftlpu.plan.vxm_pipeline" in plan and "opens_window = true" in plan:
        yield "window", plan.replace("opens_window = true", "opens_window = false", 1), (
            b"invalid VXM column projection window")
    if dual:
        members = list(re.finditer(
            r'groups = array<i64: (?:-?\d+, ){6}(\d+)>[^{}]*tile = "[^"]+\.r0\.c\d+\.product"', plan))
        pair = next((b for a, b in zip(members, members[1:])
                     if a[1] == b[1] and int(b[1]) > 0), None)
        if not pair:
            raise AssertionError("expected a shared projection window")
        yield "cross-page", plan[:pair.start(1)] + str(int(pair[1])-1) + plan[pair.end(1):], (
            b"invalid VXM column projection window")


def check_rejections(compiler, kernel_path, target, plan, dual):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    cmd = [str(compiler.resolve()), "--input-stage", "kernel", "--input", str(kernel_path),
           "--target-config", str(target), "--icu-compression", "raw-macro", "--sxm-architecture",
           "fifo", "--mxm-execution", "ws", "--require-resolved-handoffs", "--input-plan", "bad.mlir",
           "--emit-device-tasks", "--verify-icu-issues", "--device-task-inputs", "inputs.txt",
           "--output", "tasks.json"]
    rejected = []
    for name, bad, diagnostic in rejection_cases(plan, dual):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "bad.mlir").write_text(bad, encoding="utf8")
            result = subprocess.run(cmd, cwd=folder, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT)
            if result.returncode != 1 or diagnostic not in result.stdout:
                raise AssertionError(f"{name}: expected {diagnostic!r}, got {result.stdout[-512:]!r}")
            if any(folder.glob("*.ftlpu*")) or (folder / "tasks.json").exists():
                raise AssertionError(f"{name}: mismatch produced an executable")
            rejected.append(name)
    if not rejected:
        raise ValueError("no column policy in Plan to test")
    return rejected


def audit_case(case, target, *, compiler=None):
    case, target = case.resolve(), target.resolve()
    if (case / "bundle").is_dir():
        out = case / "device"
        kernel_path = case / "bundle" / "bound.kernel.mlir"
    else:
        out = case
        kernel_path = case / "kernel.mlir"
    kernel = kernel_path.read_text(encoding="utf8")
    dims = [dict(re.findall(r"\b([mkn])\s*=\s*(\d+)\s*:\s*i64", line))
            for line in kernel.splitlines() if '"ftlpu.kernel.matmul"' in line]
    (k, m, width), (hidden, rows, output) = [tuple(int(d[key]) for key in "kmn") for d in dims]
    if (width, rows, output) != (2*hidden, m, k):
        raise ValueError("expected the two packed projections")
    plan = (out / "plan.mlir").read_text(encoding="utf8")
    flags = set(re.findall(r"\bftlpu\.plan\.vxm_(\w+)", plan))
    enabled = "columns" in flags
    independent_scales = "independent_scales" in flags
    ii1 = "ii1" in flags
    simple_swiglu = "simple_swiglu" in flags
    gate_return = "gate_return" in flags
    unequal = "ftlpu.plan.unequal_projection_tails" in plan
    if unequal and (not independent_scales or plan.count("ftlpu.plan.unequal_projection_tails") != 1):
        raise AssertionError("unequal tails require independent packed projection scales")
    if ("ftlpu.rhs_independent_halves" in kernel) != independent_scales and enabled:
        raise AssertionError("Plan does not preserve the W1 scale boundary")
    if "ftlpu.silu_algorithm" in kernel and enabled:
        direct = bool(re.search(r'ftlpu\.silu_algorithm\s*=\s*"direct_sigmoid"', kernel))
        if direct != simple_swiglu:
            raise AssertionError("Plan does not preserve the specified SiLU algorithm")
    dual = {"local_inputs", "pair_overlap"} <= flags and (m, k, hidden) == (320, 5376, 14336)
    audit = dict(kernel=digest(kernel_path), target=digest(target), plan=digest(out / "plan.mlir"),
                 flags=sorted(flags), persistent_state=[],
                 logical_macs_by_op={"ffn.w1": m*k*width, "ffn.w2": m*hidden*k})
    if compiler:
        audit["rejected"] = check_rejections(compiler, kernel_path, target, plan, dual)
    if dual:
        if independent_scales and ii1:
            with (out / "decoder_layer.schedule.mlir").open(encoding="utf8") as stream:
                holds = [int(re.search(r"end = (\d+)", line)[1]) - int(re.search(r"start = (\d+)", line)[1])
                         for line in stream if "c2c.window.binding:" in line and "schedule.timeline " in line]
            hold = 1 in holds
            dequant = json.loads(target.read_bytes())["mxm"]["dequant_stages"] if hold else None
            check_loaded_panels(out / "decoder_layer.schedule.mlir", hold_dequant=dequant,
                                unequal_tails=unequal)
        graph = json.loads((out / "graph_plan.json").read_bytes())
        regions = graph["physical_schedule"]["regions"]
        budgets = {r["node"]: r for r in regions if r.get("role") == "reverse_sr_budget"}
        pages = [r for r in regions if r.get("role") == "anchored_weight_page"]
        columns = [n for n in graph["nodes"] if n["name"].endswith(".product")]
        if len(columns) != 45 or len(budgets) != 44:
            raise AssertionError("expected 44 local columns and one tail")
        used = {}
        for n in columns[:-1]:
            budget = budgets[n["node"]]
            if budget["free"] < budget["required"]:
                raise AssertionError("insufficient prefetch streams")
            page, = (r for r in pages if r["start"] <= n["nominal_start"] and
                     n["nominal_end"] <= r["end"])
            used[page["node"]] = used.get(page["node"], 0) + 1
        if max(used.values()) != 2:
            raise AssertionError("physical calendar did not place two columns")
    tasks = json.loads((out / "tasks.json").read_bytes())
    image = out / "task0.ftlpu"
    package = out / "model.ftlpum"
    schedule, = out.glob("*.schedule.mlir")
    words = json.loads(target.read_bytes())["topology"]
    word = words["tiles_per_slice"] * words["lanes_per_tile"]
    expected = 0 if not enabled else (hidden+word-1)//word
    packets = [re.search(r"ftlpu\.column_program = array<i32: ([^>]+)>", line)
               for line in schedule.read_text().splitlines() if "ftlpu.column_program" in line]
    headers = [list(map(int, p[1].split(",")[:9])) for p in packets]
    # A W2 reduction can coalesce to a full word. The returned Gate
    # uses a distinct start column and active mask, independent of length.
    def is_gate(p):
        return p[7:9] == [15, 0x807f] if gate_return else p[5] == word

    gate = [p for p in headers if is_gate(p)]
    sums = [p for p in headers if not is_gate(p)]
    if gate_return:
        if len(gate) != expected or any(p[5:9] != [word, 1, 15, 0x807f] for p in gate):
            raise AssertionError("unexpected single-pass Gate return frame")
        profiles = {check_gate_return(packet) for packet, header in zip(packets, headers)
                    if is_gate(header)}
        if len(profiles) != 1:
            raise AssertionError("mixed or missing SwiGLU special function encodings")
        audit["explicit_gate_functions"] = profiles.pop()
    elif simple_swiglu or any(p[7] == 0 for p in gate):
        masks = [15, 7] if simple_swiglu else [0x8ef, 0x7fff]
        if not simple_swiglu and gate and gate[0][8] == 0xff:
            # The dense first sweep must use explicit EXP at C4 and RCP
            # at C7. C4 is not a legal implicit EXP slot.
            masks = [0xff, 0x7fff]
            for packet, header in zip(packets, headers):
                if header[5] != word or header[8] != 0xff:
                    continue
                words_iter = iter(int(x) & 0xffffffff for x in packet[1].split(",")[9:])
                ops = []
                for _ in range(8):
                    control, inputs = next(words_iter), next(words_iter)
                    ops.append(control & 15)
                    for a in (inputs & 0x3fff, inputs >> 14):
                        if a & 3 == 3:
                            next(words_iter)
                if ops[4:] != [9, 3, 1, 10] or next(words_iter, None) is not None:
                    raise AssertionError("incorrect dense sigmoid special functions")
        if [p[8] for p in gate] != masks * expected or any(p[6:8] != [1, 0] for p in gate):
            raise AssertionError("unexpected single-hop SwiGLU sweeps")
    elif len(gate) != expected or any(p[7] != 2 for p in gate):
        raise AssertionError("unexpected number of gate programs")
    audit.update(simple_swiglu=simple_swiglu, gate_return=gate_return, gate_commands=len(gate))
    if sums and (any(p[7] or p[6] != 1 or p[8] not in (15,255) for p in sums)
                 or sum(p[5]*(1 if p[8] == 15 else 2) for p in sums) != 17*word):
        raise AssertionError("incomplete terminal reduction")
    audit["reduction_commands"] = len(sums)
    audit.update(tasks=tasks, image=digest(image), package=digest(package),
                 inputs=[digest(p) for p in (out / "inputs.txt").read_text().splitlines()],
                 status="verified_static_only")
    return audit, kernel, out, m * k


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", type=Path, required=True)
    cli.add_argument("--target", type=Path, required=True)
    cli.add_argument("--check-rejections", metavar="COMPILER", type=Path)
    cli.add_argument("--reference", type=Path, help="Exact BF16 bytes or BF16 expanded to .f32")
    cli.add_argument("--actual", type=Path, help="Saved output directory (default: case's actual directory)")
    cli.add_argument("--quantization-audit", type=Path, help="Independent CPU audit.json")
    args = cli.parse_args()
    if (args.actual or args.quantization_audit) and not args.reference:
        cli.error("output checks require --reference")
    audit, kernel, out, count = audit_case(args.case, args.target, compiler=args.check_rejections)
    if args.reference:
        actual = args.actual or out / "actual"
        output = actual / "output0.bin"
        reference = args.reference.read_bytes()
        if args.reference.suffix == ".f32":
            if reference[0::4] != bytes(count) or reference[1::4] != bytes(count):
                raise AssertionError("reference is not expanded BF16")
            raw = bytearray(2 * count)
            raw[0::2], raw[1::2] = reference[2::4], reference[3::4]
            reference = raw
        if len(reference) != count * 2 or output.read_bytes() != reference:
            raise AssertionError("raw device output mismatch")
        audit.update(status="bit_exact", reference=digest(args.reference), outputs=[digest(output)],
                     pipeline=digest(actual / "runtime.pipeline.csv"))
        if args.quantization_audit:
            provenance = json.loads(args.quantization_audit.read_bytes())
            independent = "independent_scales" in audit["flags"]
            label = "native_order_w8" if independent else "original_w8"
            if audit["reference"] != provenance["reference"][label]["sha256"]:
                raise ValueError("native reference mismatch")
            paths = json.loads(re.search(r"ftlpu\.logical_inputs\s*=\s*(\[.*?\])", kernel)[1])
            hashes = [digest(p) for p in paths]
            if hashes != [provenance[k] for k in ("input", "independent" if independent else "original", "w2")]:
                raise ValueError("native reference inputs differ")
            audit.update(quantization=provenance, native_mismatches=0, logical_inputs=dict(zip(paths, hashes)))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
