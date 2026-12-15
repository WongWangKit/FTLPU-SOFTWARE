"""Compile standalone BF16 and W8A16 projections, reload the binary and check device bytes."""

import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile


def module(m, k, n, form, output, scale=1.0, quantized=False):
    x = f"tensor<{m}x{k}xbf16>"
    dtype = "i8" if quantized else "bf16"
    kn = f"tensor<{k}x{n}x{dtype}>"
    nk = f"tensor<{n}x{k}x{dtype}>"
    weight = kn if form in ("matmul", "dot") else nk
    y = f"tensor<{m}x{n}x{output}>"
    if form in ("dot", "linear"):
        dim = 0 if form == "dot" else 1
        rhs, operand, body = "%w", weight, ""
        if quantized:
            operand = weight.replace("i8", "bf16")
            rhs = "%scaled"
            body = (f"%cast = stablehlo.convert %w : ({weight}) -> {operand}\n    "
                    f"%scale = stablehlo.constant dense<{scale}> : {operand}\n    "
                    f"%scaled = stablehlo.multiply %cast, %scale : {operand}\n    ")
        body += (f"%y = stablehlo.dot_general %x, {rhs}, contracting_dims = [1] x [{dim}] "
                 f": ({x}, {operand}) -> {y}")
    else:
        rhs = "%w"
        body = ""
        if form == "transpose":
            body = (f'%t = "ftlpu.kernel.transpose"(%w) {{permutation = array<i64: 1, 0>}} '
                    f': ({nk}) -> {kn}\n    ')
            rhs = "%t"
        body += (f'%y = "ftlpu.kernel.matmul"(%x, {rhs}) '
                 f'{{m = {m} : i64, k = {k} : i64, n = {n} : i64, unit = "MXM", '
                 f'rhs_scale = {scale} : f32}} : ({x}, {kn}) -> {y}')
    return f"""module {{
  func.func @main(%x: {x}, %w: {weight}) -> {y} {{
    {body}
    return %y : {y}
  }}
}}
"""


def bf16(value):
    bits, = struct.unpack("<I", struct.pack("<f", value))
    return struct.pack("<H", (bits + 0x7fff + ((bits >> 16) & 1)) >> 16)


def compile_case(args, work, m, k, n, form, output, bank=0, scale=1.0, error=None, quantized=False):
    source = work / "projection.mlir"
    source.write_text(module(m, k, n, form, output, scale, quantized), encoding="utf-8")
    binary = work / "projection.ftlpu"
    stage = "stablehlo" if form in ("dot", "linear") else "kernel"
    cmd = [args.compile, "--input", source, "--output", binary, "--input-stage", stage,
           "--weight-bank", str(bank), "--verify-icu-issues"]
    if form in ("linear", "transpose"):
        cmd += ["--target-config", args.target_config]
    if error:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if not result.returncode or error not in result.stderr:
            raise AssertionError(f"expected {error}, got {result.stderr}")
        return
    subprocess.run(cmd, check=True)
    plan = json.loads(Path(str(binary) + ".resource_plan.json").read_text())
    if plan["strategy"] != "native_compute" or b"NMX2" not in binary.read_bytes():
        raise AssertionError("compiler did not emit a native MXM image")
    if form == "linear":
        # Check that an explicit intermediate Kernel IR preserves orientation
        # and the embedded target when compiled without a second config flag.
        kernel = work / "linear.kernel.mlir"
        staged = work / "staged.ftlpu"
        subprocess.run([args.opt, "--input", source, "--output", kernel,
                        "--pipeline", "ftlpu-stablehlo-to-kernel",
                        "--target-config", args.target_config], check=True)
        subprocess.run([args.compile, "--input", kernel, "--input-stage", "kernel",
                        "--output", staged, "--weight-bank", str(bank)], check=True)
        if staged.read_bytes() != binary.read_bytes():
            raise AssertionError("staged and direct Linear images differ")
    return binary


def run_case(args, work, m, k, n, form, output, bank=0, session=False, scale=None):
    quantized = scale is not None
    binary = compile_case(args, work, m, k, n, form, output, bank,
                          1.0 if scale is None else scale, quantized=quantized)
    # Exact small integers expose row reuse, panel order and incorrect K reduction.
    x = [[(i * 7 + j * 3 + j // 9) % 11 - 5 for j in range(k)] for i in range(m)]
    w = [[(j * 5 + c * 7 + j // 5 + c // 3) % 13 - 6 for c in range(n)] for j in range(k)]
    if quantized:
        w = [[(37 * j + 11 * c) % 256 - 128 for c in range(n)] for j in range(k)]
        w[1][0] = 127
    if k == 96 and not quantized:
        # 256 + 1 must survive the intermediate AccStore without BF16
        # rounding. The final panel cancels the leading term, leaving 1.
        x[0] = [1] * k
        for j in range(k):
            w[j][0] = {0: 256, 32: 1, 64: -256}.get(j, 0)
    reference_w = w
    if quantized:
        # CModel multiplies signed bytes by the FP32 scale, then rounds to BF16.
        scale, = struct.unpack("<f", struct.pack("<f", scale))
        reference_w = [[struct.unpack("<f", bytes(2) + bf16(v * scale))[0] for v in row] for row in w]
    ref = [sum(a * b for a, b in zip(row, col)) for row in x for col in zip(*reference_w)]
    expected = b"".join(bf16(v) if output == "bf16" else struct.pack("<f", v) for v in ref)
    if form in ("linear", "transpose"):
        w = zip(*w)
    paths = [work / "x.bin", work / "w.bin"]
    paths[0].write_bytes(b"".join(bf16(v) for row in x for v in row))
    paths[1].write_bytes(b"".join(struct.pack("b", v) if quantized else bf16(v) for row in w for v in row))
    listing = work / "inputs.txt"
    listing.write_text("".join(f"{path}\n" for path in paths), encoding="utf-8")
    modes = ("direct", "session") if session else ("direct",)
    for mode in modes:
        env = os.environ.copy()
        env.pop("FTLPU_FILE_RUNNER_MODEL_SESSION", None)
        if mode == "session":
            env["FTLPU_FILE_RUNNER_MODEL_SESSION"] = "1"
        prefix = work / f"{form}-{mode}-{k}-{n}-{scale}"
        subprocess.run([args.runner, binary, listing, prefix], env=env, check=True)
        actual = Path(str(prefix) + ".0.bin").read_bytes()
        if actual != expected:
            first = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                         min(len(actual), len(expected)))
            raise AssertionError(f"{prefix}: mismatch at byte {first}, "
                                 f"got {actual[first:first+8].hex()}, expected {expected[first:first+8].hex()}")
        print(f"{form} {mode} scale={scale} M={m} K={k} N={n} {output}: {len(ref)} exact", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile", required=True)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--target-config", required=True)
    parser.add_argument("--opt", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        run_case(args, work, 1, 32, 32, "matmul", "f32")
        run_case(args, work, 4, 64, 64, "matmul", "f32", bank=1)
        run_case(args, work, 3, 96, 37, "transpose", "bf16")
        run_case(args, work, 2, 32, 33, "dot", "bf16")
        run_case(args, work, 2, 32, 32, "linear", "bf16")
        run_case(args, work, 5, 64, 8, "linear", "bf16", session=True)
        run_case(args, work, 1, 32, 32, "matmul", "f32", scale=1.0)
        run_case(args, work, 4, 96, 39, "matmul", "f32", bank=1, scale=0.1, session=True)
        run_case(args, work, 3, 64, 33, "transpose", "bf16", scale=0.125)
        run_case(args, work, 2, 64, 8, "linear", "bf16", scale=0.25, session=True)
        run_case(args, work, 3, 32, 35, "dot", "bf16", scale=0.0625)
        compile_case(args, work, 1, 32, 32, "matmul", "f32", scale=0.0, quantized=True,
                     error="finite positive rhs_scale")
        compile_case(args, work, 1, 31, 32, "matmul", "f32", error="K divisible by 32")
        compile_case(args, work, 1, 32, 32, "matmul", "f32", scale=0.5, error="unit rhs_scale")
        compile_case(args, work, 1, 1024, 1024, "matmul", "f32", error="resident SRAM")


if __name__ == "__main__":
    main()
