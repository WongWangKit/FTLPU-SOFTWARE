"""Check a packed FP32 scalar selected from a nonzero row on a fixed VXM port."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from deepseek_v41_qkv_norm_test import trace_times
from lpu32_trace_utilization import measure_trace


def run(argv, cwd, env=None):
    p = subprocess.run(argv, cwd=cwd, capture_output=True, env=env)
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors="replace")[-3000:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("opt", "compiler", "runner", "target", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--baseline-compiler", type=Path)
    parser.add_argument("--exporter", type=Path)
    parser.add_argument("--operation", choices=("multiply", "subtract"), default="multiply")
    parser.add_argument("--joined-words", action="store_true")
    args = parser.parse_args()
    w = args.out.resolve()
    w.mkdir(parents=True, exist_ok=True)
    gate = [i / 32 for i in range(64)]
    channels = [(i - 31) / 16 for i in range(64)]
    paths = [w / "gate.bin", w / "channels.bin"]
    for path, values in zip(paths, (gate, channels)):
        path.write_bytes(struct.pack("<64f", *values))
    kernel = w / "kernel.mlir"
    if args.joined_words:
        indices = ", ".join(map(str, [*range(32, 64), *([19] * 32), *([51] * 32)]))
        sources = ", ".join(map(str, [0] * 32 + [1] * 64))
        kernel.write_text(f'''module attributes {{ftlpu.sxm_wide = true}} {{
  func.func @gate(%g: tensor<1x64xf32>, %x: tensor<1x64xf32>) -> tensor<3x32xf32> attributes {{ftlpu.artifact_directory = {json.dumps(str(w))}, ftlpu.logical_inputs = {json.dumps(list(map(str, paths)))}}} {{
    %a = ftlpu.kernel.vector_alu %g, %g {{ftlpu.logical_name = "a", ftlpu.logical_region = 0 : i64, immediate = 1.0 : f32, kind = "multiply", reduce = false, use_immediate = true}} : (tensor<1x64xf32>, tensor<1x64xf32>) -> tensor<1x64xf32>
    %b = ftlpu.kernel.vector_alu %x, %x {{ftlpu.logical_name = "b", ftlpu.logical_region = 1 : i64, immediate = 1.0 : f32, kind = "multiply", reduce = false, use_immediate = true}} : (tensor<1x64xf32>, tensor<1x64xf32>) -> tensor<1x64xf32>
    %v = "ftlpu.kernel.indexed_view"(%a,%b) <{{indices = array<i64: {indices}>, sources = array<i64: {sources}>}}> : (tensor<1x64xf32>, tensor<1x64xf32>) -> tensor<3x32xf32>
    %c = ftlpu.kernel.vector_alu %v, %v {{ftlpu.logical_name = "consume", ftlpu.logical_region = 2 : i64, immediate = 2.0 : f32, kind = "multiply", reduce = false, use_immediate = true}} : (tensor<3x32xf32>, tensor<3x32xf32>) -> tensor<3x32xf32>
    return %c : tensor<3x32xf32>
  }}
}}''', encoding="utf-8")
    else:
        indices = ", ".join(["19"] * 64)
        sources = ", ".join(["0"] * 64)
        kernel.write_text(f'''module {{
  func.func @gate(%g: tensor<64x1xf32>, %x: tensor<1x64xf32>) -> tensor<1x64xf32> attributes {{ftlpu.artifact_directory = {json.dumps(str(w))}, ftlpu.logical_inputs = {json.dumps(list(map(str, paths)))}}} {{
    %0 = ftlpu.kernel.vector_alu %g, %g {{ftlpu.logical_name = "gate_rows", ftlpu.logical_region = 0 : i64, immediate = 1.0 : f32, kind = "multiply", reduce = false, use_immediate = true}} : (tensor<64x1xf32>, tensor<64x1xf32>) -> tensor<64x1xf32>
    %1 = "ftlpu.kernel.indexed_view"(%0) <{{indices = array<i64: {indices}>, sources = array<i64: {sources}>}}> : (tensor<64x1xf32>) -> tensor<1x64xf32>
    %2 = ftlpu.kernel.vector_alu %x, %1 {{ftlpu.logical_name = "channel_update", ftlpu.logical_region = 1 : i64, immediate = 0.0 : f32, kind = "{args.operation}", reduce = false, use_immediate = false}} : (tensor<1x64xf32>, tensor<1x64xf32>) -> tensor<1x64xf32>
    return %2 : tensor<1x64xf32>
  }}
}}''', encoding="utf-8")
    flags = ["--target-config", args.target.resolve(), "--icu-compression", "raw-macro"]
    opt = args.opt.resolve()
    strict = ["--require-resolved-handoffs"]
    plan = w / "saved.plan.mlir"
    run([opt, "--pipeline", "ftlpu-kernel-to-plan", "--input", kernel, "--output", plan, *flags, *strict], w)
    ir = plan.read_text()
    if args.joined_words:
        edge = next(line for line in ir.splitlines() if 'contract = "gather_aligned_word"' in line)
        assert 'contract = "gather_broadcast_word"' in ir
        mutations = [("wrong_word_stride", edge.replace("gather_aligned_word", "gather_broadcast_word"),
                      b"word gather conflicts")]
    else:
        edge = next(line for line in ir.splitlines() if 'contract = "gather_scalar_rows"' in line)
        runs = "array<i64: 0, 19, 64, 0>"
        assert runs in edge
        mutations = [
            ("overlap", edge + "\n" + edge, b"overlap in producer views"),
            ("gap", edge.replace(runs, "array<i64: 0, 19, 63, 0>"), b"incomplete producer views"),
        ]
    for name, replacement, diagnostic in mutations:
        invalid = w / (name + ".mlir")
        invalid.write_text(ir.replace(edge, replacement, 1))
        p = subprocess.run([opt, "--pipeline", "ftlpu-verify-plan", "--input", invalid,
                            "--output", w / "invalid.mlir", *flags], cwd=w, capture_output=True)
        assert p.returncode and diagnostic in p.stderr, p.stderr[-500:]
    physical = w / "replayed.tensor.mlir"
    one = w / "one.tensor.mlir"
    run([opt, "--pipeline", "ftlpu-plan-to-tensor", "--input", plan, "--kernel-input", kernel,
         "--output", physical, *flags, *strict], w)
    run([opt, "--pipeline", "ftlpu-kernel-to-tensor", "--input", kernel, "--output", one, *flags, *strict], w)
    assert physical.read_bytes().rstrip() == one.read_bytes().rstrip()
    if args.joined_words:
        expected = struct.pack("<96f", *(2 * x for x in [*gate[32:], *([channels[19]] * 32), *([channels[51]] * 32)]))
    else:
        expected = struct.pack("<64f", *(x * gate[19] if args.operation == "multiply" else x - gate[19]
                                    for x in channels))
    cases = [("replayed", args.compiler, ["--input-plan", plan, *strict]), ("one", args.compiler, strict)]
    if args.baseline_compiler:
        cases.append(("before", args.baseline_compiler, []))
    images = {}
    timing = {}
    for name, compiler, extra in cases:
        folder = w / name
        folder.mkdir(exist_ok=True)
        image = folder / "program.ftlpu"
        run([compiler.resolve(), "--input-stage", "kernel", "--input", kernel, "--output", image, *extra, *flags], w)
        images[name] = hashlib.sha256(image.read_bytes()).hexdigest()
        inputs = (folder if "--input-plan" in extra else w) / "inputs.txt"
        run([args.runner.resolve(), image, inputs, folder / "actual", folder / "runtime.pipeline.csv"],
            folder, dict(os.environ, FTLPU_FILE_RUNNER_MODEL_SESSION="1", FTLPU_FILE_RUNNER_SXM_ARCHITECTURE="fifo"))
        assert (folder / "actual.0.bin").read_bytes() == expected, name
        trace = trace_times(folder / "runtime.pipeline.csv")
        usage = measure_trace(folder, trace["cold_cycles_through_compute"], cold_duration=True)
        timing[name] = dict(timing=trace, gross=usage["input_to_output_ready"], net=usage["compute_window"])
        if name == "replayed":
            exporter = args.exporter.resolve() if args.exporter else args.runner.resolve().with_name(
                "ftlpu_icu_program_export" + args.runner.suffix)
            run([exporter, folder / "actual.runtime.ftlpu", folder / "icu", "--pre-execution-dir",
                 folder / "actual.pre_execution", "--compute-imem-segments"], folder)
    assert images["one"] == images["replayed"]
    if "before" in timing:
        assert timing["replayed"]["gross"]["cycles"] <= timing["before"]["gross"]["cycles"]
    (w / "acceptance.json").write_text(json.dumps(dict(raw_sha256=images, runs=timing,
        operation="joined_words" if args.joined_words else args.operation, mxm_units=2, vxm_slots=8, matrix_macs=0,
        output_fp32_values=len(expected) // 4, exact_reference_match=True,
        physical_replay_equal=True, rejected_invalid_views=[item[0] for item in mutations]), indent=2))
    print(json.dumps(images, indent=2))


if __name__ == "__main__":
    main()
