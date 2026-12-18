"""Exercise the same resident ABI with and without TTIR-selected tiles."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import native_ffn_device_test as ffn
import native_projection_device_test as projection


# Keep the offline Triton import optional on compiler-only build hosts.
def prepare(folder):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from triton_w8a16_kernel import export_ttir
    from import_triton_w8a16 import import_projection, write_manifest

    candidates = []
    for name, m, n, k, bn, bk, scale, up, bm in [
        ("linear", 64, 256, 256, 64, 32, 1/64, None, None),
        ("tiled", 64, 256, 256, 64, 64, 1/64, None, 32),
        ("gate", 32, 128, 64, 128, 32, 1/32, 1/16, None),
        ("down", 32, 128, 128, 128, 32, 1/8, None, None),
    ]:
        path = folder / (name + ".ttir")
        export_ttir(path, m, n, k, bn, bk, scale, up, block_m=bm)
        candidate = import_projection(path, n // bn, row_programs=m // bm if bm else None)
        candidates.append(candidate)
    write_manifest(folder / "triton_native_w8a16.json", candidates)


def run(work, name, cmd, expected="", failure=False):
    proc = subprocess.run(cmd, capture_output=True, text=True)
    log = proc.stdout + proc.stderr
    (work / (name + ".log")).write_text(subprocess.list2cmdline(list(map(str, cmd))) + "\n" + log)
    assert bool(proc.returncode) == failure and expected in log, (name, log)
    print(name, log.strip(), flush=True)


def build(args, root, name, source, flags, message="", tiles=0):
    work = root / name
    work.mkdir(exist_ok=True)
    kernel = work / "kernel.mlir"
    kernel.write_text(source)
    plan, binary = work / "plan.mlir", work / "device.ftlpu"
    cmd = [args.compile, "--input", kernel, "--target-config", args.target_config,
           "--mxm-execution", "ws", *flags]
    run(work, "plan", [*cmd, "--emit-plan", "--output", plan], message)
    text = plan.read_text()
    assert "ftlpu.plan.resident_matmuls" in text and text.count("triton_tile =") == tiles
    run(work, name, [*cmd, "--verify-icu-issues", "--output", binary], message)
    assert b"NMX2" in binary.read_bytes()
    replay = work / "replay.ftlpu"
    run(work, "replay", [*cmd, "--input-plan", plan, "--output", replay])
    assert binary.read_bytes() == replay.read_bytes()
    if args.exporter:
        run(work, "icu", [args.exporter, binary, work / "icu"])
    return binary


def test(args, root):
    config = json.loads(args.target_config.read_bytes())
    t = config["topology"]
    if t["tiles_per_slice"] * t["lanes_per_tile"] != 32:
        print("Requires a 32-lane W8A16 target")
        return
    src = projection.module(64, 256, 256, "matmul", "bf16", 1/64, True)
    select = ["--triton-kernels", args.manifest]
    baseline = build(args, root, "linear", src, [])
    kernel = baseline.parent / "kernel.mlir"
    verified = root / "verified.mlir"
    run(root, "target", [args.opt, "--input", kernel, "--target-config", args.target_config,
                         "--pipeline", "ftlpu-verify-kernel", "--output", verified])
    abi = re.search(r'\babi = "(0x[0-9a-f]+)"', verified.read_text())[1]
    # Synthetic ordering tests the selector, it is never published as a measurement.
    table = dict(format="ftlpu.triton-tuning.v1", schedule_revision=1, target_abi=abi,
                 target_config_sha256=hashlib.sha256(args.target_config.read_bytes().replace(b"\r", b"")).hexdigest(),
                 profiles=[dict(role="linear", backend="nmx2", shape_mnk=[64, 256, 256],
                                baseline_cycles=2, candidates=[dict(block_n=64, block_k=32,
                                cycles=1, image_bytes=1, mem_reads=1, accumulator_rows=128)])])
    hit, miss = root / "hit.json", root / "miss.json"
    hit.write_text(json.dumps(table))
    table["target_config_sha256"] = "0" * 64
    miss.write_text(json.dumps(table))
    explicit = build(args, root, "block", src, [*select, "--triton-block-n", "64"], "Triton selected", 1)
    tiled = build(args, root, "tiled", src, [*select, "--triton-loop-order", "mnk"], "BLOCK_M=32", 1)
    picked = build(args, root, "hit", src, [*select, "--triton-tuning", hit], "Triton measured", 1)
    fallback = build(args, root, "miss", src, [*select, "--triton-tuning", miss], "Triton fallback")
    barrier = build(args, root, "barrier", src, ["--common-barrier"])
    assert fallback.read_bytes() == baseline.read_bytes()
    assert picked.read_bytes() == explicit.read_bytes() != baseline.read_bytes()
    assert tiled.read_bytes() != explicit.read_bytes()
    assert barrier.read_bytes() != baseline.read_bytes()
    for binary in (baseline, explicit, tiled, picked, fallback, barrier):
        projection.run_case(args, binary.parent, 64, 256, 256, "matmul", "bf16",
                            scale=1/64, binary=binary, trace=binary.parent / "pipeline.csv")
    bad = [args.compile, "--input", kernel, "--target-config", args.target_config,
           "--output", root / "bad.ftlpu", *select]
    run(root, "bad-order", [*bad, "--triton-loop-order", "nmk"], "requires mnk", True)
    run(root, "bad-replay", [*bad, "--triton-block-n", "64", "--input-plan",
                             tiled.parent / "plan.mlir"], "Triton tile mismatch", True)

    spec = (32, 64, 128, 128, "i8", "bf16", "bf16", (1/32, 1/16, 1/8))
    source = ffn.kernel(*spec)
    joint = root / "joint.json"
    table["target_config_sha256"] = json.loads(hit.read_text())["target_config_sha256"]
    table["profiles"] = [dict(role="ffn_gate_up", backend="nmx2", shape_mnk=[32, 128, 64],
                              output_n=128, ffn_schedule="tail", baseline_cycles=2,
                              candidates=[dict(block_n=128, block_k=32, down_block_n=128, cycles=1,
                                               image_bytes=1, mem_reads=1, accumulator_rows=128)])]
    joint.write_text(json.dumps(table))
    outputs = []
    for name, flags, message, tiles in [
        ("ffn", [], "", 0),
        ("ffn-hit", [*select, "--triton-block-n", "128"], "ffn_gate_up template=", 3),
        ("ffn-miss", [*select, "--triton-tuning", miss], "Triton fallback", 0),
    ]:
        binary = build(args, root, name, source, flags, message, tiles)
        assert b"NVX1" in binary.read_bytes()
        work = binary.parent
        expected = ffn.fixture(work, *spec)
        run(work, "run", [args.runner, binary, work / "inputs.txt", work / "result", work / "pipeline.csv"])
        output = work / "result.0.bin"
        ffn.check(output, expected, "bf16")
        outputs.append(output.read_bytes())
    assert outputs[0] == outputs[1] == outputs[2]
    picked = build(args, root, "joint", source, [*select, "--triton-tuning", joint], "joint FFN", 3)
    assert picked.read_bytes() == (root / "ffn-hit/device.ftlpu").read_bytes()
    # Missing Down TTIR invalidates the entire measured bundle.
    partial = json.loads(args.manifest.read_text())
    partial["kernels"] = [p for p in partial["kernels"] if p["k"] != 128]
    missing = root / "no-down.json"
    missing.write_text(json.dumps(partial))
    skipped = build(args, root, "joint-miss", source, ["--triton-kernels", missing,
                    "--triton-tuning", joint], "Triton fallback", 0)
    assert skipped.read_bytes() == (root / "ffn/device.ftlpu").read_bytes()
    # The graph exporter can attach file names to the same closed group.
    # Input tensor order and the compiled bytes must remain identical.
    bound = build(args, root, "bound", source,
                  ["--logical-inputs", root / "ffn/inputs.txt", *select, "--triton-block-n", "128"],
                  "ffn_down template=", 3)
    assert bound.read_bytes() == (root / "ffn-hit/device.ftlpu").read_bytes()
    assert (bound.parent / "inputs.txt").read_text() == (root / "ffn/inputs.txt").read_text()
    paged = root / "paged.mlir"
    paged.write_text(projection.module(1, 1024, 1024, "matmul", "bf16"))
    run(root, "paged-barrier", [args.compile, "--input", paged, "--target-config", args.target_config,
                               "--common-barrier", "--output", root / "paged.ftlpu"],
        "common barrier cannot span paged native MatMul blocks", True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", type=Path)
    for key in ("compile", "opt", "target-config", "runner", "exporter", "output-dir"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--manifest", type=Path,
                        default=Path(__file__).parent / "Inputs/triton_native_w8a16.json")
    args = parser.parse_args()
    if args.prepare:
        args.prepare.mkdir(parents=True, exist_ok=True)
        prepare(args.prepare)
    elif args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        test(args, args.output_dir.resolve())
    else:
        with tempfile.TemporaryDirectory() as tmp:
            test(args, Path(tmp))
