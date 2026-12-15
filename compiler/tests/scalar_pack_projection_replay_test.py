"""Pack two scalar BF16 VXM drains into a mirrored MXM activation port."""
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
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("opt", "compiler", "runner", "target", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--exporter", type=Path)
    cli.add_argument("--normalize", action="store_true", help="exercise the full FP32 rsqrt input range")
    args = cli.parse_args()
    w = args.out.resolve()
    w.mkdir(exist_ok=True, parents=True)
    rows, width = 64, 128
    x = np.zeros((rows, width), dtype=np.float32)
    for row in range(rows):
        x[row, row % 32] = 1 + (row % 2)
        x[row, 32 + row] = -1 if row % 3 else 1
    if args.normalize:
        # Each consecutive pair forms one MXM activation. The rows span
        # both sides of the FP16 LUT range, including a zero-variance row.
        x *= np.resize(np.array([0, 2**-12, 1, 2**12], np.float32), rows)[:, None]
    weights = (((np.arange(256)[:, None] * 13 + np.arange(64) * 5) % 11) - 5).astype(np.int8)
    data = [w / "x.bin", w / "w.bin"]
    (x.view(np.uint32) >> 16).astype("<u2").tofile(data[0])
    weights.tofile(data[1])
    indices = ", ".join(map(str, range(rows * width)))
    sources = ", ".join(["0"] * (rows * width))
    kernel = w / "source.mlir"
    factor_ops = ""
    factor = "%0"
    if args.normalize:
        for kind, value in (("multiply", "0.0078125"), ("add", "0.000001"), ("rsqrt", "0.0")):
            value_name = "%factor_" + kind
            factor_ops += (f'    {value_name} = ftlpu.kernel.vector_alu {factor}, {factor} '
                           f'{{ftlpu.logical_region = 0 : i64, ftlpu.logical_name = "row_scale", kind = "{kind}", '
                           f'immediate = {value} : f32, use_immediate = true, reduce = false}} : '
                           '(tensor<64x1xf32>, tensor<64x1xf32>) -> tensor<64x1xf32>\n')
            factor = value_name
    kernel.write_text(f'''module {{
  func.func @test(%x: tensor<64x128xbf16>, %w: tensor<256x64xi8>) -> tensor<32x64xbf16> attributes {{ftlpu.artifact_directory = {json.dumps(str(w))}, ftlpu.logical_inputs = {json.dumps(list(map(str, data)))}}} {{
    %0 = ftlpu.kernel.vector_alu %x, %x {{ftlpu.logical_region = 0 : i64, ftlpu.logical_name = "row_scale", kind = "multiply", immediate = 0.0 : f32, use_immediate = false, reduce = true}} : (tensor<64x128xbf16>, tensor<64x128xbf16>) -> tensor<64x1xf32>
{factor_ops}    %1 = ftlpu.kernel.vector_alu %x, {factor} {{ftlpu.logical_region = 0 : i64, ftlpu.logical_name = "row_scale", kind = "multiply", immediate = 0.0 : f32, use_immediate = false, reduce = false}} : (tensor<64x128xbf16>, tensor<64x1xf32>) -> tensor<64x128xbf16>
    %2 = "ftlpu.kernel.indexed_view"(%1) <{{indices = array<i64: {indices}>, sources = array<i64: {sources}>}}> : (tensor<64x128xbf16>) -> tensor<32x256xbf16>
    %3 = "ftlpu.kernel.matmul"(%2, %w) <{{k = 256 : i64, m = 32 : i64, n = 64 : i64, rhs_scale = 1.0 : f32, unit = "MXM"}}> {{ftlpu.logical_region = 1 : i64, ftlpu.logical_name = "project"}} : (tensor<32x256xbf16>, tensor<256x64xi8>) -> tensor<32x64xbf16>
    return %3 : tensor<32x64xbf16>
  }}
}}''', encoding="utf-8")
    flags = ["--target-config", args.target.resolve(), "--icu-compression", "raw-macro", "--require-resolved-handoffs"]
    opt = args.opt.resolve()
    plan = w / "saved.plan.mlir"

    def run(*argv):
        result = subprocess.run(argv, cwd=w, capture_output=True, env=dict(os.environ,
            FTLPU_FILE_RUNNER_MODEL_SESSION="1", FTLPU_FILE_RUNNER_SXM_ARCHITECTURE="wide"))
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace")[-2200:])

    run(opt, "--pipeline", "ftlpu-kernel-to-plan", "--input", kernel, "--output", plan, *flags)
    ir = plan.read_text()
    assert ir.count('wide_scalar_pack = "writer_then_mirror"') == 2
    invalid = w / "invalid.plan.mlir"
    invalid.write_text(ir.replace('wide_scalar_pack = "writer_then_mirror"',
                                  'wide_scalar_pack = "unsupported"', 1))
    rejected = subprocess.run([opt, "--pipeline", "ftlpu-verify-plan", "--input", invalid,
                               "--output", w / "invalid.mlir", *flags], cwd=w, capture_output=True)
    assert rejected.returncode and b"wide scalar pack" in rejected.stderr, rejected.stderr[-800:]
    invalid.write_text(ir.replace('wide_scalar_pack = "writer_then_mirror"',
                                  'wide_scalar_pack = "writer_local"', 1))
    rejected = subprocess.run([opt, "--pipeline", "ftlpu-plan-to-tensor", "--input", invalid,
                               "--kernel-input", kernel, "--output", w / "invalid.mlir", *flags],
                              cwd=w, capture_output=True)
    assert rejected.returncode and b"invalid scalar pack route" in rejected.stderr, rejected.stderr[-800:]
    run(opt, "--pipeline", "ftlpu-plan-to-tensor", "--input", plan, "--kernel-input", kernel,
        "--output", w / "split.mlir", *flags)
    run(opt, "--pipeline", "ftlpu-kernel-to-tensor", "--input", kernel, "--output", w / "one.mlir", *flags)
    assert (w / "split.mlir").read_bytes().rstrip() == (w / "one.mlir").read_bytes().rstrip()
    run(args.compiler.resolve(), "--input-stage", "kernel", "--input", kernel, "--input-plan", plan,
        "--output", w / "program.ftlpu", *flags)
    run(args.runner.resolve(), w / "program.ftlpu", w / "inputs.txt", w / "actual", w / "runtime.pipeline.csv")
    scale = np.sum(x*x, axis=1, keepdims=True)
    if args.normalize:
        scale = 1 / np.sqrt(scale / width + 1e-6)
    activations = x * scale
    if args.normalize:
        # Allow either neighboring BF16 representation at a tie in the LUT
        # approximation, while checking the device against full-precision RMS.
        activations = ((activations.view(np.uint32) + 0x7fff +
                        ((activations.view(np.uint32) >> 16) & 1)) & 0xffff0000).view(np.float32)
    expected = (activations.reshape(32, 256) @ weights).astype(np.float32)
    bits = (expected.view(np.uint32) >> 16).astype("<u2")
    actual = np.fromfile(w / "actual.0.bin", dtype="<u2").reshape(bits.shape)
    if args.normalize:
        values = (actual.astype(np.uint32) << 16).view(np.float32)
        assert np.all(np.isfinite(values))
        relative_error = np.linalg.norm(values-expected) / np.linalg.norm(expected)
        assert relative_error < 0.01, relative_error
    else:
        np.testing.assert_array_equal(actual, bits)
    exporter = args.exporter or args.runner.with_name("ftlpu_icu_program_export" + args.runner.suffix)
    run(exporter.resolve(), w / "actual.runtime.ftlpu", w / "icu",
        "--pre-execution-dir", w / "actual.pre_execution", "--compute-imem-segments")
    timing = trace_times(w / "runtime.pipeline.csv")
    usage = measure_trace(w, timing["cold_cycles_through_compute"], cold_duration=True)
    # Each active 32x32 MXM contributes 1,024 physical MAC slots per cycle.
    logical_macs = 32 * 256 * 64
    for window in (usage["input_to_output_ready"], usage["compute_window"]):
        window["logical_mac_utilization"] = logical_macs / (2 * 32 * 32 * window["cycles"])
    (w / "acceptance.json").write_text(json.dumps(dict(
        physical_replay_equal=True, bf16_outputs=int(bits.size), exact_reference_match=not args.normalize,
        normalized_nrmse=float(relative_error) if args.normalize else None, matrix_macs=logical_macs,
        mxm_units=2, vxm_slots=8, timing=timing, gross=usage["input_to_output_ready"],
        net=usage["compute_window"]), indent=2))


if __name__ == "__main__":
    main()
