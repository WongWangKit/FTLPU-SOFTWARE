"""Replay an FP32 transposed-column dot product on the fixed VXM ports."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from deepseek_v41_qkv_norm_test import trace_times
from lpu32_trace_utilization import measure_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("opt", "compiler", "runner", "target", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    w = args.out.resolve()
    w.mkdir(exist_ok=True, parents=True)
    lhs, rhs = w / "lhs.f32", w / "rhs.f32"
    grid = np.arange(1024).reshape(32, 32)
    a = ((grid * 7 % 29 - 14) / 8).astype("<f4")
    # Below BF16 resolution; every product and the 32-term sum remains an
    # exactly representable FP32 dyadic value.
    a += (grid % 3).astype("<f4") / 4096
    b = ((grid * 11 % 31 - 9) / 16).astype("<f4")
    a.tofile(lhs)
    b.tofile(rhs)
    indices = ", ".join(map(str, grid.T.flatten()))
    sources = ", ".join(["0"] * grid.size)
    matrix = "tensor<32x32xf32>"
    scalars = "tensor<32x1xf32>"
    graph = w / "kernel.mlir"
    graph.write_text(f'''module attributes {{ftlpu.sxm_wide = true}} {{
  func.func @dots(%a: {matrix}, %b: {matrix}) -> {scalars} attributes {{ftlpu.artifact_directory = {json.dumps(str(w))}, ftlpu.logical_inputs = {json.dumps([str(lhs), str(rhs)])}}} {{
    %0 = ftlpu.kernel.vector_alu %a, %a {{ftlpu.logical_region = 0 : i64, ftlpu.logical_name = "producer", kind = "multiply", use_immediate = true, immediate = 2.0 : f32, reduce = false}} : ({matrix}, {matrix}) -> {matrix}
    %1 = "ftlpu.kernel.indexed_view"(%0) <{{indices = array<i64: {indices}>, sources = array<i64: {sources}>}}> : ({matrix}) -> {matrix}
    %2 = ftlpu.kernel.vector_alu %1, %b {{ftlpu.logical_region = 1 : i64, ftlpu.logical_name = "dot", kind = "multiply", use_immediate = false, immediate = 0.0 : f32, reduce = true}} : ({matrix}, {matrix}) -> {scalars}
    return %2 : {scalars}
  }}
}}''', encoding="utf-8")

    flags = ["--target-config", args.target.resolve(), "--require-resolved-handoffs", "--icu-compression", "raw-macro"]
    opt = args.opt.resolve()
    plan = w / "saved.plan.mlir"
    def run(*cmd):
        proc = subprocess.run(cmd, cwd=w, env=dict(os.environ, FTLPU_FILE_RUNNER_MODEL_SESSION="1",
                              FTLPU_FILE_RUNNER_SXM_ARCHITECTURE="wide"), capture_output=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr.decode(errors="replace")[-2000:])

    run(opt, "--pipeline", "ftlpu-kernel-to-plan", "--input", graph, "--output", plan, *flags)
    ir = plan.read_text()
    assert 'contract = "gather_scalar_columns"' in ir
    invalid = w / "invalid.plan.mlir"
    invalid.write_text(ir.replace('contract = "gather_scalar_columns"',
                                  'contract = "gather_scalar_word_lanes"', 1))
    rejected = subprocess.run([opt, "--pipeline", "ftlpu-verify-plan", "--input", invalid,
                               "--output", w / "invalid.mlir", *flags], cwd=w, capture_output=True)
    assert rejected.returncode and b"vector row transfer conflicts" in rejected.stderr, rejected.stderr[-600:]
    run(opt, "--pipeline", "ftlpu-plan-to-tensor", "--input", plan, "--kernel-input", graph,
        "--output", w / "split.mlir", *flags)
    run(opt, "--pipeline", "ftlpu-kernel-to-tensor", "--input", graph, "--output", w / "one.mlir", *flags)
    assert (w / "split.mlir").read_bytes().rstrip() == (w / "one.mlir").read_bytes().rstrip()
    image = w / "program.ftlpu"
    run(args.compiler.resolve(), "--input-stage", "kernel", "--input", graph, "--input-plan", plan,
        "--output", image, *flags)
    run(args.runner.resolve(), image, w / "inputs.txt", w / "actual", w / "runtime.pipeline.csv")
    expected = np.sum((a * 2).T * b, axis=1)
    np.testing.assert_array_equal(np.fromfile(w / "actual.0.bin", "<f4"), expected)
    exporter = args.runner.resolve().with_name("ftlpu_icu_program_export" + args.runner.suffix)
    run(exporter, w / "actual.runtime.ftlpu", w / "icu", "--pre-execution-dir",
        w / "actual.pre_execution", "--compute-imem-segments")
    timing = trace_times(w / "runtime.pipeline.csv")
    util = measure_trace(w, timing["cold_cycles_through_compute"], cold_duration=True)
    (w / "acceptance.json").write_text(json.dumps(dict(exact_fp32_outputs=expected.size, timing=timing,
        gross=util["input_to_output_ready"], net=util["compute_window"], mxm_units=2, vxm_slots=8), indent=2))


if __name__ == "__main__":
    main()
