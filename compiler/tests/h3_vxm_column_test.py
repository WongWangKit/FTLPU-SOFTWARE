"""Compile and execute a supplied W8/BF16 H3 FFN Kernel with the NVX2 opt-in.

Use a fresh output directory and a matching compiler, runner and exporter.
This script changes only the artifact directory and the target selection.
All tiling, physical scheduling and instruction encoding stay in C++.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def check_loaded_panels(path):
    """Check the 107-page S320 MAX case, independent of physical unit count per page."""
    from bisect import bisect_right
    with path.open(encoding="utf8") as source:
        stops, tiles = [], []
        for line in source:
            if "c2c.window.binding:" in line and "schedule.timeline " in line:
                stops.append(int(re.search(r"end = (\d+)", line)[1]))
            if "schedule.native_w8_tile " in line:
                fields = dict(re.findall(r'(\w+) = "?(\w+)', line))
                start = int(fields["cycle"])
                tiles.append((start, start + int(fields["compute_offset"]), fields))
    if len(stops) != 107 or len(tiles) != 2295 or stops != sorted(set(stops)):
        raise AssertionError("incomplete WS program")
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


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("kernel", "target", "compiler", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--pipeline", action="store_true", help="Enable dependency-driven projection overlap")
    cli.add_argument("--pair-w1", action="store_true",
                     help="Pair packed Up and Gate W8 words on sibling MXMs")
    cli.add_argument("--pair-overlap", action="store_true",
                     help="Schedule the paired inputs inside independent first K pages")
    for key in ("split-results", "aligned-weights", "ii1", "local-inputs", "independent-scales"):
        cli.add_argument("--" + key, action="store_true")
    cli.add_argument("--legacy", action="store_true", help="Leave the extension disabled")
    cli.add_argument("--quantization-audit", type=Path,
                     help="Independent-half CPU report for a matched pair of native references")
    cli.add_argument("--runner", type=Path)
    cli.add_argument("--exporter", type=Path)
    cli.add_argument("--reference", type=Path, help="Exact BF16 bytes or BF16 expanded to .f32")
    args = cli.parse_args()
    if args.independent_scales and not args.aligned_weights:
        cli.error("--independent-scales requires --aligned-weights")
    if args.local_inputs and not (args.ii1 and args.aligned_weights):
        cli.error("--local-inputs requires --ii1 and --aligned-weights")
    if args.aligned_weights and not args.split_results:
        cli.error("--aligned-weights requires --split-results")
    if args.split_results and not args.pair_w1:
        cli.error("--split-results requires --pair-w1")
    if args.ii1 and args.legacy:
        cli.error("--ii1 requires NVX2")
    if args.pair_overlap and not args.pair_w1:
        cli.error("--pair-overlap requires --pair-w1")
    if args.pair_w1 and not args.pipeline:
        cli.error("--pair-w1 requires --pipeline")
    if args.pipeline and args.legacy:
        cli.error("--pipeline requires NVX2")
    if args.runner and not (args.exporter and args.reference):
        cli.error("Execution requires --exporter and --reference")
    provenance = None
    if args.quantization_audit:
        if not args.reference or args.reference.suffix != ".f32":
            cli.error("quantization audit requires an expanded native .f32 reference")
        provenance = json.loads(args.quantization_audit.read_bytes())
        expected = "native_order_w8" if args.independent_scales else "original_w8"
        reference = provenance["reference"][expected]
        if digest(args.reference) != reference["sha256"]:
            raise ValueError("independent-scale reference mismatch")
        provenance["reference"]["native_order_w8"] = reference
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    target = args.target.resolve()
    kernel = args.kernel.read_text(encoding="utf-8")
    marker = "ftlpu.experimental_vxm_columns"
    extensions = {
        "split_results": b"incompatible saved MXM result policy",
        "aligned_weights": b"incompatible saved W8 scale boundary",
        "ii1": b"incompatible VXM column throughput",
        "local_inputs": b"incompatible column input ownership",
        "independent_scales": b"incompatible independent W8 scales",
    }
    if (any("ftlpu.experimental_vxm_" + k in kernel for k in extensions) or
            marker in kernel or "ftlpu.experimental_vxm_pipeline" in kernel or
            "ftlpu.experimental_vxm_pair_w1" in kernel or
            "ftlpu.experimental_vxm_pair_overlap" in kernel or '"' in out.as_posix()):
        raise ValueError("expected an unmarked Kernel and a plain directory name")
    prefix = "" if args.legacy else marker + ", "
    if args.pipeline:
        prefix = "ftlpu.experimental_vxm_pipeline, " + prefix
    if args.pair_w1:
        prefix = "ftlpu.experimental_vxm_pair_w1, " + prefix
    if args.pair_overlap:
        prefix = "ftlpu.experimental_vxm_pair_overlap, " + prefix
    for key in extensions:
        if getattr(args,key):
            prefix = "ftlpu.experimental_vxm_" + key + ", " + prefix
    kernel, changed = re.subn(r'ftlpu\.artifact_directory = "[^"]+"',
                              prefix + 'ftlpu.artifact_directory = "' + out.as_posix() + '"', kernel)
    if changed != 1:
        raise ValueError("expected a single entry function")
    dims = re.findall(r'ftlpu\.kernel\.matmul".*?\bk = (\d+) : i64, m = (\d+) : i64, n = (\d+) : i64', kernel)
    (k, m, width), (hidden, rows, output) = [tuple(map(int, triple)) for triple in dims]
    if (width, rows, output) != (2*hidden, m, k):
        raise ValueError("expected the two H3 projections")
    (out / "kernel.mlir").write_text(kernel, encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if not key.startswith("FTLPU_")}
    env.update(FTLPU_SESSION_PROGRESS="1", FTLPU_FILE_RUNNER_SXM_ARCHITECTURE="fifo")
    common = [str(args.compiler.resolve()), "--input-stage", "kernel", "--input", "kernel.mlir",
              "--target-config", str(target), "--icu-compression", "raw-macro", "--sxm-architecture",
              "fifo", "--mxm-execution", "ws", "--require-resolved-handoffs"]
    audit = dict(commands=[], compiler=digest(args.compiler), kernel=digest(args.kernel),
                 target=digest(target), experimental=not args.legacy, pipeline=args.pipeline, pair_w1=args.pair_w1,
                 pair_overlap=args.pair_overlap, persistent_state=[],
                 logical_macs_by_op={"ffn.w1": m*k*width, "ffn.w2": m*hidden*k})

    def save():
        (out / "device-audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    def run(cmd, label, reject=None):
        audit["commands"].append(cmd)
        audit["status"] = label
        save()
        log = out / (label + ".log")
        with log.open("wb") as f:
            result = subprocess.run(cmd, cwd=out, env=env, stdout=f, stderr=subprocess.STDOUT)
        if reject:
            if result.returncode != 1 or reject not in log.read_bytes():
                raise AssertionError(f"expected explicit extension mismatch in {log}")
        else:
            result.check_returncode()

    run(common + ["--emit-plan", "--output", "plan.mlir"], "plan")
    replay = ["--emit-device-tasks", "--verify-icu-issues", "--device-task-inputs",
              "inputs.txt", "--output", "tasks.json"]
    plan = (out / "plan.mlir").read_text(encoding="utf-8")
    flag = "ftlpu.plan.vxm_columns"
    if not args.legacy:
        if plan.count(flag) != 1:
            raise ValueError("missing target contract in Plan")
        bad = out / "unmarked.mlir"
        bad.write_text(plan.replace(flag, "ftlpu.removed_contract"), encoding="utf-8")
        run(common + ["--input-plan", bad.name] + replay, "reject", b"incompatible saved VXM column target")
        if any((out / name).exists() for name in ("tasks.json", "model.ftlpum", "task0.ftlpu")):
            raise AssertionError("target mismatch produced an executable")
    for key, reason in extensions.items():
        name = "ftlpu.plan.vxm_" + key
        if getattr(args,key) != (name in plan):
            raise AssertionError("wrong policy for " + name)
        if name in plan:
            bad = out / ("invalid-" + key + ".mlir")
            bad.write_text(plan.replace(name, "ftlpu.removed_" + key), encoding="utf-8")
            run(common + ["--input-plan", bad.name] + replay, "reject-" + key, reason)
            if (out / "tasks.json").exists() or (out / "model.ftlpum").exists():
                raise AssertionError("mismatched policy produced a package")
    pairing = "ftlpu.plan.vxm_pair_w1"
    if args.pair_w1 != (pairing in plan):
        raise ValueError("W1 pairing policy mismatch in Plan")
    if args.pair_w1:
        bad = out / "unpaired.mlir"
        bad.write_text(plan.replace(pairing, "ftlpu.removed_pairing"), encoding="utf-8")
        run(common + ["--input-plan", bad.name] + replay, "reject-pair",
            b"incompatible saved W1 pairing policy")
        if any((out / name).exists() for name in ("tasks.json", "model.ftlpum", "task0.ftlpu")):
            raise AssertionError("pairing mismatch produced an executable")
    overlap = "ftlpu.plan.vxm_pair_overlap"
    if args.pair_overlap != (overlap in plan):
        raise ValueError("column input overlap mismatch in Plan")
    if args.pair_overlap:
        bad = out / "no-input-overlap.mlir"
        bad.write_text(plan.replace(overlap, "ftlpu.removed_overlap"), encoding="utf-8")
        run(common + ["--input-plan", bad.name] + replay, "reject-overlap",
            b"incompatible saved column input overlap policy")
        if any((out / name).exists() for name in ("tasks.json", "model.ftlpum", "task0.ftlpu")):
            raise AssertionError("overlap mismatch produced an executable")
    policy = "ftlpu.plan.vxm_pipeline"
    if args.pipeline != (policy in plan):
        raise ValueError("pipeline policy mismatch in Plan")
    if args.pipeline:
        altered = out / "altered-policy.mlir"
        altered.write_text(plan.replace(policy, "ftlpu.removed_policy"), encoding="utf-8")
        run(common + ["--input-plan", altered.name] + replay, "reject-policy",
            b"incompatible saved VXM pipeline policy")
        if any((out / name).exists() for name in ("tasks.json", "model.ftlpum", "task0.ftlpu")):
            raise AssertionError("policy mismatch produced an executable")
        if "opens_window = true" in plan:
            orphan = out / "orphan-window.mlir"
            orphan.write_text(plan.replace("opens_window = true", "opens_window = false", 1),
                              encoding="utf-8")
            run(common + ["--input-plan", orphan.name] + replay, "reject-window",
                b"invalid VXM column projection window")
            if any((out / name).exists() for name in ("tasks.json", "model.ftlpum", "task0.ftlpu")):
                raise AssertionError("invalid window produced an executable")
    dual = args.local_inputs and args.pair_overlap and (m, k, hidden) == (320, 5376, 14336)
    if dual:
        # Two adjacent column invocations may share an ACC tail. Moving
        # the second back across even one page must fail on Plan replay.
        members = list(re.finditer(
            r'groups = array<i64: (?:-?\d+, ){6}(\d+)>[^{}]*tile = "ffn\.product\.r0\.c\d+\.product"', plan))
        pair = next((b for a, b in zip(members, members[1:])
                     if a[1] == b[1] and int(b[1]) > 0), None)
        if not pair:
            raise AssertionError("expected a shared projection window")
        bad = out / "cross-page-column.mlir"
        bad.write_text(plan[:pair.start(1)] + str(int(pair[1])-1) + plan[pair.end(1):],
                       encoding="utf-8")
        run(common + ["--input-plan", bad.name] + replay, "reject-cross-page",
            b"invalid VXM column projection window")
        if any((out / name).exists() for name in ("tasks.json", "model.ftlpum", "task0.ftlpu")):
            raise AssertionError("cross-page column produced an executable")
    run(common + ["--input-plan", "plan.mlir"] + replay, "replay")
    if dual:
        if args.independent_scales and args.ii1:
            check_loaded_panels(out / "decoder_layer.schedule.mlir")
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
    expected = 0 if args.legacy else (hidden+word-1)//word
    packets = [re.search(r"ftlpu\.column_program = array<i32: ([^>]+)>", line)
               for line in schedule.read_text().splitlines() if "ftlpu.column_program" in line]
    headers = [list(map(int, p[1].split(",")[:9])) for p in packets]
    gate = [p for p in headers if p[7] == 2]
    if len(gate) != expected or any(p[5] != word for p in gate):
        raise AssertionError("unexpected number of gate programs")
    sums = [p for p in headers if p[7] != 2]
    if sums and (any(p[7] or p[6] != 1 or p[8] not in (15,255) for p in sums)
                 or sum(p[5]*(1 if p[8] == 15 else 2) for p in sums) != 17*word):
        raise AssertionError("incomplete terminal reduction")
    audit["reduction_commands"] = len(sums)
    audit.update(tasks=tasks, image=digest(image), package=digest(package),
                 inputs=[digest(p) for p in (out / "inputs.txt").read_text().splitlines()],
                 status="verified_static_only")
    save()
    if not args.runner:
        return
    runner = args.runner.resolve()
    exporter = args.exporter.resolve()
    actual = out / "actual"
    audit.update(runner=digest(runner), exporter=digest(exporter), reference=digest(args.reference))
    run([str(runner), "--package", str(package), str(out / "inputs.txt"), str(actual)], "execution")
    shutil.copyfile(out / "execution.log", actual / "execution.log")
    shutil.copyfile(target, actual / "target_config.json")
    for index in range(len(tasks)):
        task = actual / f"task{index}"
        run([str(exporter), str(task / "actual.runtime.ftlpu"), str(task / "runtime_icu_programs"),
             "--pre-execution-dir", str(task / "actual.pre_execution"), "--compute-imem-segments"],
            f"export-{index}")
    output = actual / "output0.bin"
    reference = args.reference.read_bytes()
    data = output.read_bytes()
    if args.reference.suffix == ".f32":
        reference_ok = (reference[0::4] == reference[1::4] == bytes(m*k)
                        and data[0::2] == reference[2::4] and data[1::2] == reference[3::4])
    else:
        reference_ok = data == reference
    if len(data) != m*k*2 or not reference_ok:
        raise AssertionError("raw device output mismatch")
    if provenance:
        paths = json.loads(re.search(r"ftlpu\.logical_inputs = (\[.*?\])", kernel)[1])
        weight_key = "independent" if args.independent_scales else "original"
        hashes = [digest(p) for p in paths]
        if hashes != [provenance[k] for k in ("input", weight_key, "w2")]:
            raise ValueError("native reference inputs differ")
        audit.update(reference=provenance, native_mismatches=0, logical_inputs=dict(zip(paths, hashes)))
    audit.update(status="passed" if provenance else "bit_exact", outputs=[digest(output)], pipeline=digest(actual / "runtime.pipeline.csv"))
    save()


if __name__ == "__main__":
    main()
