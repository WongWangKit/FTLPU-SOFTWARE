"""Compile-only cuts of an imported H3 encoder graph. No device execution.

Use the same logical nodes, scales and types as the unsplit official fixture.
Use explicit shape fixtures for unavailable intermediate BF16 inputs. This tests program generation,
not execution or paging. Each Plan is read back by a separate compiler process.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


def split_graph(graph, ends, root):
    """Cut only at existing single BF16 outputs. Retain all skip edges."""
    nodes = graph["nodes"]
    names = [node["name"] for node in nodes]
    if any(not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name) for name in names):
        raise ValueError("invalid stage names")
    if len(set(names)) != len(names):
        raise ValueError("ambiguous node names")
    cuts = [names.index(end) + 1 for end in ends]
    if cuts != sorted(set(cuts)) or cuts[-1] != len(nodes):
        raise ValueError("cuts must partition the graph in order")
    available = {}
    start = 0
    for stop in cuts:
        constants, bindings, local, inputs = [], [], {}, []

        def rewrite(src):
            if "node" in src:
                idx = src["node"]
                if idx >= start:
                    return dict(src, node=idx-start)
                if src["output"] != 0 or idx not in available:
                    raise ValueError("cut omitted a live-out value: " + names[idx])
                descriptor = nodes[idx]["outputs"][0]
                if any(src[k] != descriptor[k] for k in ("shape", "dtype")):
                    raise ValueError("boundary type mismatch")
                key = ("node", idx)
                value = dict(descriptor, file=str(available[idx]))
            else:
                key = ("constant", src["constant"])
                value = graph["constants"][src["constant"]]
            if key not in local:
                local[key] = len(constants)
                constants.append(value)
                if key[0] == "node":
                    bindings.append(dict(constant=local[key], producer=names[idx], **value))
            return dict(shape=src["shape"], dtype=src["dtype"], constant=local[key])

        for node in nodes[start:stop]:
            inputs.append(dict(node, inputs=[rewrite(src) for src in node["inputs"]]))
        outputs = nodes[stop-1]["outputs"]
        if len(outputs) != 1 or outputs[0]["dtype"] != "bf16":
            raise ValueError("choose an existing BF16 boundary")
        out = dict(outputs[0], node=stop-start-1, output=0)
        if stop == len(nodes) and graph["outputs"] != [dict(out, node=stop-1)]:
            raise ValueError("expected a single final output")
        folder = root / names[stop-1]
        available[stop-1] = root / (names[stop-1] + ".shape-only.bf16")
        yield folder, dict(graph, nodes=inputs, constants=constants, outputs=[out]), bindings
        start = stop


def explicit_add_boundary(piece):
    """Express the reference's FP32 residual sum and separate BF16 rounding."""
    last = piece["nodes"][-1]
    if not ('kind="add"' in last["kernel"] and 'ftlpu.vector_require_fp32' in last["kernel"]):
        raise ValueError("expected a final FP32 residual add")
    out = last["outputs"][0]
    if out["dtype"] != "bf16" or any(src["shape"] != out["shape"] or src["dtype"] != "bf16"
                                     for src in last["inputs"]):
        raise ValueError("expected same-shape BF16 operands")
    shape = "x".join(map(str, out["shape"]))
    narrow, wide = (f"tensor<{shape}x{dtype}>" for dtype in ("bf16", "f32"))
    text = last["kernel"]
    if text.count("-> " + narrow) != 2 or text.count("return %y : " + narrow) != 1:
        raise ValueError("unexpected add signature")
    last["kernel"] = text.replace("-> " + narrow, "-> " + wide).replace(
        "return %y : " + narrow, "return %y : " + wide)
    last["outputs"] = [dict(out, dtype="f32")]
    src = dict(last["outputs"][0], node=len(piece["nodes"])-1, output=0)
    cast = (f"module {{func.func @stage(%x0: {wide}, %x1: {wide}) -> {narrow} {{ "
            '%y = "ftlpu.kernel.vector_alu"(%x0, %x1) '
            '{kind="cast",use_immediate=true,immediate=0.0:f32,reduce=false} '
            f": ({wide}, {wide}) -> {narrow} return %y : {narrow} }} }}")
    piece["nodes"].append(dict(name=last["name"] + ".bf16", kernel=cast,
                                inputs=[src, src], outputs=[out]))
    piece["outputs"][0]["node"] += 1


def apply_policies(path, resident_rne):
    if not resident_rne:
        return
    # Same public policy pair as native_vxm_repeat_test. RNE must be explicit
    # at BF16 boundaries since a physical stream spill by itself truncates.
    text = path.read_text(encoding="utf8")
    if not text.startswith("module {"):
        raise ValueError("expected a plain imported Kernel module")
    attrs = ("ftlpu.vxm_output_each=true,ftlpu.vxm_rne_boundaries=true,"
             "ftlpu.vector_bf16_rne_spill=false")
    path.write_text(text.replace("module {", "module attributes {" + attrs + "} {", 1), encoding="utf8")


def compile_part(folder, graph, bindings, build, target, resident_rne):
    folder.mkdir(parents=True, exist_ok=True)
    # The importer binds every argument to a file, even during planning.
    # Keep these fixtures distinct from real device readbacks and never execute.
    for item in bindings:
        path = Path(item["file"])
        if path.is_symlink():
            raise ValueError("unexpected symbolic link")
        path.write_bytes(b"\x80\x3f" * math.prod(item["shape"]))
    save(folder / "graph.json", graph)
    report = dict(status="compiling", resident_rne=resident_rne, inputs=bindings, output=graph["outputs"][0],
                  phase="import", commands=[], execution="not run")
    suffix = ".exe" if os.name == "nt" else ""
    compiler = build / "compiler"
    common = [compiler / ("ftlpu-compile" + suffix), "--input-stage", "kernel",
              "--input", "kernel.mlir", "--target-config", target,
              "--sxm-architecture", "fifo", "--icu-compression", "raw-macro"]
    steps = [
        ("import", [compiler / ("ftlpu-graph-compile" + suffix), "--input", "graph.json",
                    "--emit-kernel", "--output", "kernel.mlir"], "kernel.mlir"),
        ("plan", common + ["--emit-plan", "--output", "plan.mlir"], "plan.mlir"),
        ("replay", common + ["--input-plan", "plan.mlir", "--verify-icu-issues",
                             "--output", "test.ftlpu"], "test.ftlpu")]
    for phase, command, artifact in steps:
        report["phase"] = phase
        report["commands"].append(list(map(str, command)))
        save(folder / "summary.json", report)
        log = folder / (phase + ".log")
        with log.open("wb") as f:
            proc = subprocess.run(command, cwd=folder, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode:
            report.update(status="blocked", error=log.read_bytes()[-650:].decode(errors="replace"))
            break
        if phase == "import":
            apply_policies(folder / artifact, resident_rne)
        report[phase + "_sha256"] = digest(folder / artifact)
    else:
        report.update(status="compiled", bytes=(folder / "test.ftlpu").stat().st_size)
    save(folder / "summary.json", report)
    return report


def check_icu(folder, graph, bindings, build):
    """Reject programs that compiled but cannot be exported as hardware images."""
    record = json.loads((folder / "summary.json").read_bytes())
    binary = folder / "test.ftlpu"
    if (record["status"] != "compiled" or record["inputs"] != bindings
            or json.loads((folder / "graph.json").read_bytes()) != graph
            or digest(binary) != record["replay_sha256"]):
        raise ValueError(f"missing or incompatible replay: {folder}")
    exe = "ftlpu_icu_program_export" + (".exe" if os.name == "nt" else "")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        command = [build / "runtime" / exe, binary, tmp]
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        # MXM runs are written before the remaining queues are checked. Report
        # these separately; a partial export is never a runnable program.
        path = Path(tmp) / "native_mxm_runs.csv"
        runs = Counter()
        if path.is_file():
            with path.open(encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    runs[row["unit"]] += 1
    output = dict(status="exported" if not result.returncode else "blocked",
                  image_sha256=record["replay_sha256"], execution="not run",
                  mxm_runs=dict(runs), returncode=result.returncode,
                  diagnostic=result.stdout[-650:].decode(errors="replace").strip())
    save(folder / "icu_check.json", output)
    return output


def compare_part(folder, graph, bindings, build, target):
    """Reimport in its own artifact directory and compile without a saved Plan."""
    record = json.loads((folder / "summary.json").read_bytes())
    if (record["status"] != "compiled" or record["inputs"] != bindings
            or json.loads((folder / "graph.json").read_bytes()) != graph):
        raise ValueError(f"missing or incompatible replay: {folder}")
    for phase, name in (("import", "kernel.mlir"), ("plan", "plan.mlir"), ("replay", "test.ftlpu")):
        if digest(folder / name) != record[phase + "_sha256"]:
            raise ValueError("changed replay artifact: " + name)
    direct = folder / "direct"
    direct.mkdir(exist_ok=True)
    save(direct / "graph.json", graph)
    suffix = ".exe" if os.name == "nt" else ""
    compiler = build / "compiler"
    commands = [
        [compiler / ("ftlpu-graph-compile" + suffix), "--input", "graph.json",
         "--emit-kernel", "--output", "kernel.mlir"],
        [compiler / ("ftlpu-compile" + suffix), "--input-stage", "kernel",
         "--input", "kernel.mlir", "--target-config", target, "--sxm-architecture", "fifo",
         "--icu-compression", "raw-macro", "--verify-icu-issues", "--output", "test.ftlpu"]]
    with (direct / "compile.log").open("wb") as log:
        for idx, cmd in enumerate(commands):
            subprocess.run(cmd, cwd=direct, stdout=log, stderr=subprocess.STDOUT, check=True)
            if idx == 0:
                apply_policies(direct / "kernel.mlir", record.get("resident_rne", False))
    plans = [json.loads((p / "graph_plan.json").read_bytes()) for p in (folder, direct)]
    keys = ("final_output_sources", "memory_resource_allocations", "weight_page_placements",
            "transport_buffer_allocations", "resident_output_views", "weight_slot_base_row",
            "weight_slot_slices", "physical_schedule")
    checks = {key: plans[0][key] == plans[1][key] for key in keys}
    checks["program"] = digest(direct / "test.ftlpu") == record["replay_sha256"]
    summary = dict(checks=checks, direct_sha256=digest(direct / "test.ftlpu"),
                   replay_sha256=record["replay_sha256"], execution="not run",
                   status="matched" if all(checks.values()) else "mismatch")
    save(direct / "comparison.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--build", type=Path, default=Path("build-max"))
    parser.add_argument("--explicit-add-boundary", action="store_true",
                        help="separate FP32 sum and BF16 cast for residual-only cuts")
    parser.add_argument("--resident-rne", action="store_true", help="use native VXM streams with explicit RNE boundaries")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-existing", action="store_true")
    mode.add_argument("--check-icu", action="store_true")
    parser.add_argument("--only", nargs="+", help="compile a subset of the specified cuts")
    parser.add_argument("--ends", nargs="+", default=["text.attention", "residual1",
                                                      "mlp.product", "residual2"])
    args = parser.parse_args()
    graph = json.loads((args.source / "graph.json").read_bytes())
    source = json.loads((args.source / "summary.json").read_bytes())
    if (source["stage"] != "block" or source["target_sha256"] != digest(args.target)
            or args.source.resolve() == args.out.resolve()):
        raise ValueError("expected matching block fixture and distinct output")
    if len(graph["constants"]) != len(source["inputs"]):
        raise ValueError("missing graph inputs")
    for item, ref in zip(graph["constants"], source["inputs"]):
        if item["shape"] != ref["shape"] or digest(Path(item["file"])) != ref["sha256"]:
            raise ValueError("input differs from block fixture")
    report = dict(command=sys.argv, status="compiling", boundary="shape-only BF16", execution="not run",
                  revision=source["revision"], target_sha256=source["target_sha256"],
                  graph_sha256=digest(args.source / "graph.json"), parts={})
    parts = list(split_graph(graph, args.ends, args.out.resolve()))
    if args.only:
        if not set(args.only) <= set(args.ends):
            raise ValueError("unknown stage")
        parts = [part for part in parts if part[0].name in args.only]
    if args.explicit_add_boundary:
        for _, piece, _ in parts:
            explicit_add_boundary(piece)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.check_icu or args.compare_existing:
        for folder, _, _ in parts:
            if json.loads((folder / "summary.json").read_bytes()).get("resident_rne", False) != args.resident_rne:
                raise ValueError("requested VXM policy differs from the replay")
    if args.check_icu:
        checks = []
        for folder, piece, bindings in parts:
            result = check_icu(folder, piece, bindings, args.build.resolve())
            print(folder.name, result, flush=True)
            checks.append(result["status"] == "exported")
        return 0 if all(checks) else 1
    if args.compare_existing:
        matches = []
        for folder, piece, bindings in parts:
            result = compare_part(folder, piece, bindings, args.build.resolve(), args.target.resolve())
            print(folder.name, result, flush=True)
            matches.append(result["status"] == "matched")
        return 0 if all(matches) else 1
    save(args.out / "summary.json", report)
    for folder, piece, bindings in parts:
        rec = compile_part(folder, piece, bindings, args.build.resolve(), args.target.resolve(), args.resident_rne)
        report["parts"][folder.name] = rec
        print(folder.name, rec["status"], rec.get("error", ""), flush=True)
        save(args.out / "summary.json", report)
    ok = all(rec["status"] == "compiled" for rec in report["parts"].values())
    report["status"] = "compiled" if ok else "blocked"
    save(args.out / "summary.json", report)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
