"""Run resident and paged FFNs with independent dense, nonuniform weights."""

import argparse
import csv
import json
import os
import re
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def bf16(x):
    bits = np.asarray(x, dtype="<f4").view("<u4")
    return ((bits + 32767 + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view("<f4")


def kernel(m, k, h, n, weight, intermediate, output, scales):
    x = f"tensor<{m}x{k}xbf16>"
    w = f"tensor<{k}x{h}x{weight}>"
    d = f"tensor<{h}x{n}x{weight}>"
    z = f"tensor<{m}x{h}x{intermediate}>"
    y = f"tensor<{m}x{n}x{output}>"

    def matmul(lhs, rhs, rows, cols, inner, scale, types):
        return (f'"ftlpu.kernel.matmul"({lhs}, {rhs}) {{m = {rows} : i64, n = {cols} : i64, '
                f'k = {inner} : i64, rhs_scale = {scale} : f32, unit = "MXM"}} : {types}')

    return f"""module {{
  func.func @ffn(%x: {x}, %g: {w}, %u: {w}, %d: {d}) -> {y} {{
    %gate = {matmul('%x', '%g', m, h, k, scales[0], f'({x}, {w}) -> {z}')}
    %up = {matmul('%x', '%u', m, h, k, scales[1], f'({x}, {w}) -> {z}')}
    %s = ftlpu.kernel.swish %gate : ({z}) -> {z}
    %a = ftlpu.kernel.elementwise %up, %s {{kind = "multiply"}} : ({z}, {z}) -> {z}
    %out = {matmul('%a', '%d', m, n, h, scales[2], f'({z}, {d}) -> {y}')}
    return %out : {y}
  }}
}}
"""


def fixture(work, m, k, h, n, weight, intermediate, output, scales):
    rng = np.random.default_rng(756)
    x = bf16(rng.normal(0, 0.25, (m, k)))
    tensors = [x]
    matrices = []
    for shape, scale in zip(((k, h), (k, h), (h, n)), scales):
        w = (rng.integers(-8, 8, size=shape, dtype=np.int8) if weight == "i8"
             else bf16(rng.normal(0, 0.125, shape)))
        tensors.append(w)
        matrices.append(bf16(w.astype("<f4") * scale))
    paths = []
    for index, data in enumerate(tensors):
        path = work / f"input{index}.bin"
        if data.dtype != np.int8:
            data = (data.view("<u4") >> 16).astype("<u2")
        data.tofile(path)
        paths.append(str(path.resolve()))
    (work / "inputs.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    gate, up = x @ matrices[0], x @ matrices[1]
    if intermediate == "bf16":
        gate, up = bf16(gate), bf16(up)
    hidden = bf16((gate / (1 + np.exp(-gate))) * up)
    result = hidden @ matrices[2]
    return bf16(result) if output == "bf16" else result


def check(path, expected, output):
    if output == "bf16":
        actual = (np.fromfile(path, dtype="<u2").astype("<u4") << 16).view("<f4")
    else:
        actual = np.fromfile(path, dtype="<f4")
    error = actual.reshape(expected.shape) - expected
    relative = np.linalg.norm(error) / np.linalg.norm(expected)
    assert relative < 0.01, relative
    assert np.max(np.abs(error)) < 0.02 * np.max(np.abs(expected))
    print(f"{path.name}: {expected.size} values, relative L2 {relative:.6g}", flush=True)
    return actual


def compile_case(args, work, spec, strategy, bank, error=None):
    source = work / "ffn.mlir"
    source.write_text(kernel(*spec), encoding="utf-8")
    binary = work / f"{strategy}.ftlpu"
    cmd = [args.compile, "--input-stage", "kernel", "--input", source,
           "--output", binary, "--target-config", args.target_config,
           "--weight-bank", str(bank), "--ffn-schedule", strategy, "--verify-icu-issues"]
    if error:
        run = subprocess.run(cmd, capture_output=True, text=True)
        assert run.returncode and error in run.stderr, run.stderr
        return
    subprocess.run(cmd, check=True)
    data = binary.read_bytes()
    assert b"NMX2" in data and b"NVX1" in data
    return binary


def check_linear(args, work):
    # Gate is square, so only the contracting dimensions distinguish KN and
    # NK. Up remains KN and Down uses a non-square NK matrix.
    spec = (3, 64, 64, 35, "i8", "f32", "bf16", (0.03125, 0.0625, 0.125))
    expected = fixture(work, *spec)
    for index, shape in [(1, (64, 64)), (3, (64, 35))]:
        path = work / f"input{index}.bin"
        np.fromfile(path, dtype=np.int8).reshape(shape).T.tofile(path)
    source = work / "linear.mlir"
    source.write_text("""module {
  func.func @linear(%x: tensor<3x64xbf16>, %g: tensor<64x64xi8>, %u: tensor<64x64xi8>,
                    %d: tensor<35x64xi8>) -> tensor<3x35xbf16> {
    %xf = stablehlo.convert %x : (tensor<3x64xbf16>) -> tensor<3x64xf32>
    %gf = stablehlo.convert %g : (tensor<64x64xi8>) -> tensor<64x64xf32>
    %uf = stablehlo.convert %u : (tensor<64x64xi8>) -> tensor<64x64xf32>
    %df = stablehlo.convert %d : (tensor<35x64xi8>) -> tensor<35x64xf32>
    %gs = stablehlo.constant dense<0.03125> : tensor<64x64xf32>
    %us = stablehlo.constant dense<0.0625> : tensor<64x64xf32>
    %ds = stablehlo.constant dense<0.125> : tensor<35x64xf32>
    %gw = stablehlo.multiply %gf, %gs : tensor<64x64xf32>
    %uw = stablehlo.multiply %uf, %us : tensor<64x64xf32>
    %dw = stablehlo.multiply %df, %ds : tensor<35x64xf32>
    %gate = stablehlo.dot_general %xf, %gw, contracting_dims = [1] x [1]
      : (tensor<3x64xf32>, tensor<64x64xf32>) -> tensor<3x64xf32>
    %up = stablehlo.dot_general %xf, %uw, contracting_dims = [1] x [0]
      : (tensor<3x64xf32>, tensor<64x64xf32>) -> tensor<3x64xf32>
    %sigmoid = stablehlo.logistic %gate : tensor<3x64xf32>
    %silu = stablehlo.multiply %sigmoid, %gate : tensor<3x64xf32>
    %hidden = stablehlo.multiply %up, %silu : tensor<3x64xf32>
    %down = stablehlo.dot_general %hidden, %dw, contracting_dims = [1] x [1]
      : (tensor<3x64xf32>, tensor<35x64xf32>) -> tensor<3x35xf32>
    %result = stablehlo.convert %down : (tensor<3x35xf32>) -> tensor<3x35xbf16>
    return %result : tensor<3x35xbf16>
  }
}
""", encoding="utf-8")
    binary = work / "linear.ftlpu"
    subprocess.run([args.compile, "--input-stage", "stablehlo", "--input", source,
                    "--output", binary, "--target-config", args.target_config,
                    "--verify-icu-issues"], check=True)
    assert b"NVX1" in binary.read_bytes()
    subprocess.run([args.runner, binary, work / "inputs.txt", work / "linear"], check=True)
    check(work / "linear.0.bin", expected, "bf16")


def check_resident_runs(args, work):
    """Observe real NMX2 load/compute overlap and repeated NVX1 outputs."""
    spec = (32, 64, 128, 64, "i8", "bf16", "bf16", (0.03125, 0.0625, 0.125))
    expected = fixture(work, *spec)
    binary = compile_case(args, work, spec, "fused", 1)
    trace = work / "ffn.pipeline.csv"
    subprocess.run([args.runner, binary, work / "inputs.txt", work / "streamed", trace], check=True)
    check(work / "streamed.0.bin", expected, "bf16")
    events = {}
    with trace.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            name = row["resource"]
            if name not in ("VXM.Command", "VXM.C0", "MXM.W0.Compute", "MXM.W0.Dequant"):
                continue
            ticks = events.setdefault(name, set())
            for i in range(int(row["inner_count"])):
                for j in range(int(row["outer_count"])):
                    shift = i * int(row["inner_interval"]) + j * int(row["outer_interval"])
                    ticks.update(range(int(row["start"]) + shift, int(row["end"]) + shift))
    compute = events["MXM.W0.Compute"]
    assert len(compute) == 32 * (2 * 2 * 4 + 4 * 2)
    assert events["MXM.W0.Dequant"] & compute, "MXM weight loading is serialized"
    assert len(events["VXM.Command"]) == 2 * 4
    assert len(events["VXM.C0"]) == 32 * 4
    assert compute & events["VXM.C0"], "fused projection waited for the entire previous activation"


def check_panel_batch(args, work):
    # Seven panels leave a partial final batch for every intermediate
    # choice. Changing a valid Plan must change the image, not the result.
    spec = (3, 64, 224, 35, "i8", "bf16", "f32", (0.03125, 0.0625, 0.125))
    expected = fixture(work, *spec)
    source = work / "batch.mlir"
    source.write_text(kernel(*spec), encoding="utf-8")
    plan = work / "batch.plan.mlir"
    command = [args.compile, "--input-stage", "kernel", "--input", source,
               "--target-config", args.target_config, "--icu-compression", "raw-macro"]
    subprocess.run([*command, "--emit-plan", "--output", plan], check=True)
    text = plan.read_text(encoding="utf-8")
    batch = int(re.search(r"panel_batch = (\d+)", text).group(1))
    assert 1 < batch < 7 and "overlap_swiglu = true" in text
    other = 3 if batch == 2 else 2
    images, results = [], []
    for width in (batch, other):
        plan.write_text(text.replace(f"panel_batch = {batch} ", f"panel_batch = {width} "), encoding="utf-8")
        binary = work / f"batch{width}.ftlpu"
        subprocess.run([*command, "--input-plan", plan, "--verify-icu-issues", "--output", binary],
                       check=True)
        prefix = work / f"batch{width}"
        subprocess.run([args.runner, binary, work / "inputs.txt", prefix], check=True)
        results.append(check(work / f"batch{width}.0.bin", expected, "f32"))
        images.append(binary.read_bytes())
    assert images[0] != images[1]
    np.testing.assert_array_equal(*results)


def check_paged(args, work, spec, strategy, bank, blocks, pages):
    expected = fixture(work, *spec)
    binary = compile_case(args, work, spec, strategy, bank)
    plan = json.loads(Path(str(binary) + ".resource_plan.json").read_text())
    assert plan["strategy"] == "native_paged_ffn" and plan["native_blocks"] == blocks, plan
    data = binary.read_bytes()
    assert int.from_bytes(data[8:12], "little") == 44
    prefix = work / "paged"
    run = subprocess.run([args.runner, binary, work / "inputs.txt", prefix],
                         stdout=subprocess.PIPE, text=True, check=True)
    print(run.stdout, flush=True)
    stats = dict(token.split("=", 1) for token in run.stdout.split() if "=" in token)
    _, k, h, n, weight, _, output, _ = spec
    physical = (2 * k * h + h * ((n + 31) // 32 * 32)) * (1 if weight == "i8" else 2)
    assert int(stats["execution_epochs"]) == blocks
    assert int(stats["weight_page_prefetches"]) == pages
    assert int(stats["weight_page_prefetch_bytes"]) == physical
    assert int(stats["host_operations"]) == 0
    check(work / "paged.0.bin", expected, output)

    # Reject a nested v44 container before decoding a second block table.
    child = data.index(data[:8], 12)
    corrupt = work / "nested.ftlpu"
    corrupt.write_bytes(data[:child + 8] + bytes([44]) + data[child + 9:])
    bad = subprocess.run([args.runner, corrupt, work / "inputs.txt", prefix],
                         capture_output=True, text=True)
    assert bad.returncode and "expected v43 native block" in bad.stderr, bad.stderr


def main():
    parser = argparse.ArgumentParser()
    for name in ("compile", "runner", "target-config"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        scales = (0.03125, 0.0625, 0.125)
        for spec in [(3, 64, 64, 35, "i8", "f32", "f32", scales),
                     (2, 32, 96, 33, "bf16", "bf16", "bf16", (1.0,) * 3)]:
            expected = fixture(work, *spec)
            results = []
            for bank, strategy in enumerate(("fused", "tail")):
                binary = compile_case(args, work, spec, strategy, bank)
                for mode in ("direct", "session"):
                    env = os.environ.copy()
                    env.pop("FTLPU_FILE_RUNNER_MODEL_SESSION", None)
                    if mode == "session":
                        env["FTLPU_FILE_RUNNER_MODEL_SESSION"] = "1"
                    prefix = work / f"{spec[4]}-{strategy}-{mode}"
                    subprocess.run([args.runner, binary, work / "inputs.txt", prefix],
                                   check=True, env=env)
                    result = check(Path(str(prefix) + ".0.bin"), expected, spec[6])
                    if results:
                        np.testing.assert_array_equal(result, results[0])
                    results.append(result)
        check_linear(args, work)
        check_resident_runs(args, work)
        check_panel_batch(args, work)
        # Gate, Up and Down all have short final pages. Down also pads N.
        check_paged(args, work, (1, 288, 960, 289, "i8", "f32", "f32", scales),
                    "fused", 1, 4, 6)
        # Page boundaries within K require persistent MXM partial sums.
        check_paged(args, work, (1, 8224, 32, 35, "bf16", "f32", "f32", (1.0,) * 3),
                    "tail", 0, 6, 5)
        check_paged(args, work, (1, 32, 8224, 33, "i8", "f32", "f32", scales),
                    "tail", 1, 5, 7)
        # 2080 products once needed 4160 commands. output_each now fits
        # this shape in one program for both panel-wise and batched chains.
        spec = (32, 32, 2080, 32, "i8", "f32", "bf16", scales)
        expected = fixture(work, *spec)
        for strategy in ("fused", "tail"):
            binary = compile_case(args, work, spec, strategy, 0)
            assert int.from_bytes(binary.read_bytes()[8:12], "little") == 43
            subprocess.run([args.runner, binary, work / "inputs.txt", work / strategy], check=True)
            check(work / f"{strategy}.0.bin", expected, "bf16")
        for shape in [(1, 1024, 1024, 32),
                      (32, 576, 1536, 576), (128, 576, 1536, 576),
                      (32, 2048, 768, 2048), (32, 1536, 8960, 1536)]:
            binary = compile_case(args, work, (*shape, "i8", "f32", "bf16", scales), "fused", 0)
            assert int.from_bytes(binary.read_bytes()[8:12], "little") == 44
        for shape, error in [((1, 32, 33, 32), "NMX2 FFN requires tile-aligned input and hidden dimensions"),
                             ((32, 8224, 32, 32), "resident SRAM"),
                             ((32, 32, 32, 8193), "resident SRAM")]:
            compile_case(args, work, (*shape, "i8", "f32", "bf16", scales), "fused", 0, error)


if __name__ == "__main__":
    main()
