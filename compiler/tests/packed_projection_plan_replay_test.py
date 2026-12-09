"""Replay a routed FP32 row scale and its zero-stride BF16 input to an FP8 projection."""
import argparse
import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path


def check(opt, compiler, runner, target, folder):
    width = 128
    values = list(range(-64, 64))
    inputs = [folder / name for name in ("x.bin", "route.bin", "identity.fp8", "scales.e8m0")]
    inputs[0].write_bytes(struct.pack("<128f", *values))
    inputs[1].write_bytes(struct.pack("<f", 0.5))
    inputs[2].write_bytes(bytes(0x38 if column == row else 0
                                for row in range(width) for column in range(width)))
    inputs[3].write_bytes(bytes([127] * 16))
    kernel = folder / "kernel.mlir"
    kernel.write_text(f'''module attributes {{ftlpu.sxm_wide=true, ftlpu.vector_fp32_ingress=true, ftlpu.common_barrier_protocol=true}} {{
  func.func @routed(%x:tensor<1x128xf32>, %a:tensor<1x1xf32>, %w:tensor<128x128xf8E4M3FN>, %s:tensor<4x4xf8E8M0FNU>) -> (tensor<1x128xbf16>,tensor<1x128xbf16>) attributes {{ftlpu.logical_inputs={json.dumps([p.as_posix() for p in inputs])}}} {{
    %scaled = ftlpu.kernel.vector_alu %x, %a {{kind="multiply", use_immediate=false, immediate=0.0:f32, reduce=false}} : (tensor<1x128xf32>,tensor<1x1xf32>) -> tensor<1x128xbf16>
    %y = ftlpu.kernel.block_fp8_projection %scaled, %w, %s {{groups=1:i64, quantize_activation=false}} : (tensor<1x128xbf16>,tensor<128x128xf8E4M3FN>,tensor<4x4xf8E8M0FNU>) -> tensor<1x128xbf16>
    return %scaled, %y : tensor<1x128xbf16>,tensor<1x128xbf16>
  }}
}}''', encoding="utf-8")
    flags = ["--target-config", target, "--mxm-execution", "ws", "--icu-compression", "raw-macro",
             "--require-resolved-handoffs"]
    plan = folder / "plan.mlir"
    subprocess.run([opt, "--pipeline", "ftlpu-kernel-to-plan", "--input", kernel,
                    "--output", plan, *flags], cwd=folder, check=True)
    ir = plan.read_text(encoding="utf-8")
    assert 'kind = "existing_lowering"' not in ir
    assert 'contract = "read_repeated_projection_row"' in ir
    assert 'reader_constrained' in ir
    program = folder / "program.ftlpu"
    subprocess.run([compiler, "--input-stage", "kernel", "--input", kernel,
                    "--input-plan", plan, "--output", program, *flags], cwd=folder, check=True)
    schedule = (folder / "decoder_layer.schedule.mlir").read_text(encoding="utf-8")
    assert "logical_row_stride = 0" in schedule
    subprocess.run([runner, program, folder / "inputs.txt", folder / "actual",
                    folder / "runtime.pipeline.csv"], cwd=folder, check=True)
    # Half-integers in this range are exactly representable in BF16.
    expected = b"".join(struct.pack("<f", value * 0.5)[2:] for value in values)
    for port in range(2):
        assert (folder / f"actual.{port}.bin").read_bytes() == expected


def check_multirow_scale(opt, compiler, runner, target, folder):
    # Eight packed rows fit the bank. Expanding every channel to one SRAM
    # word would incorrectly split this same matrix into eight tiles.
    rows, width = 8, 2304
    values = [(col % 15) - 7 for col in range(rows * width)]
    coefficients = [2.0 ** -row for row in range(rows)]
    x, coefficient = folder / "matrix.bin", folder / "coefficients.bin"
    x.write_bytes(struct.pack(f"<{len(values)}f", *values))
    coefficient.write_bytes(struct.pack(f"<{rows}f", *coefficients))
    inputs = json.dumps([x.as_posix(), coefficient.as_posix()])
    fp32, bf16 = f"tensor<{rows}x{width}xf32>", f"tensor<{rows}x{width}xbf16>"
    scalar = f"tensor<{rows}x1xf32>"
    kernel = folder / "multirow.kernel.mlir"
    kernel.write_text(f'''module {{
      func.func @scale(%x: {fp32}, %c: {scalar}) -> {bf16}
        attributes {{ftlpu.logical_inputs = {inputs}, ftlpu.artifact_directory = {json.dumps(str(folder))}}} {{
        %y = ftlpu.kernel.vector_alu %x, %c {{kind="multiply",use_immediate=false,
          immediate=0.0:f32, reduce=false, ftlpu.logical_name="route_weight"}} : ({fp32}, {scalar}) -> {bf16}
        return %y : {bf16}
      }}
    }}''', encoding="utf-8")
    flags = ["--target-config", target, "--require-resolved-handoffs"]
    plan, tensor = folder / "multirow.plan.mlir", folder / "bound.mlir"
    subprocess.run([opt, "--pipeline", "ftlpu-kernel-to-plan", "--input", kernel, "--output", plan, *flags], check=True)
    ir = plan.read_text()
    assert 'ftlpu.plan.tile = "route_weight"' in ir and 'route_weight.rows' not in ir
    assert 'kind = "fp32_scalar_broadcast_planar"' in ir and 'kind = "fp32_quad_planar"' in ir
    subprocess.run([opt, "--pipeline", "ftlpu-plan-to-tensor", "--kernel-input", kernel,
                    "--input", plan, "--output", tensor, *flags], check=True)
    one_shot = folder / "one-shot.tensor.mlir"
    subprocess.run([opt, "--pipeline", "ftlpu-kernel-to-tensor", "--input", kernel,
                    "--output", one_shot, *flags], check=True)
    assert tensor.read_text().strip() == one_shot.read_text().strip()
    program = folder / "multirow.ftlpu"
    subprocess.run([compiler, "--input-stage", "kernel", "--input", kernel, "--input-plan", plan,
                    "--output", program, "--icu-compression", "raw-macro", *flags], check=True)
    subprocess.run([runner, program, folder / "inputs.txt", folder / "actual", folder / "runtime.pipeline.csv"], check=True)
    expected = b"".join(struct.pack("<f", x * coefficients[i // width])[2:] for i, x in enumerate(values))
    assert (folder / "actual.0.bin").read_bytes() == expected


def check_projection_scores(opt, compiler, runner, target, folder):
    rows, inner, cols = 32, 96, 128
    x = [((row + 5 * k) % 31 - 15) / 8 for row in range(rows) for k in range(inner)]
    weights = [int(k == col % inner) for k in range(inner) for col in range(cols)]
    bias = [(col % 7 - 3) / 8 for row in range(rows) for col in range(cols)]
    inputs = [folder / name for name in ("x.bin", "weights.bin", "bias.bin")]
    for path, values in zip(inputs[:2], (x, weights)):
        path.write_bytes(b"".join(struct.pack("<f", v)[2:] for v in values))
    inputs[2].write_bytes(struct.pack(f"<{len(bias)}f", *bias))
    kernel = folder / "scores.mlir"
    kernel.write_text(f'''module attributes {{ftlpu.sxm_wide=true, ftlpu.vector_fp32_ingress=true,
        ftlpu.common_barrier_protocol=true}} {{
      func.func @scores(%x:tensor<32x96xbf16>, %w:tensor<96x128xbf16>, %b:tensor<32x128xf32>)
          -> (tensor<32x128xf32>,tensor<32x128xf32>)
          attributes {{ftlpu.logical_inputs={json.dumps([p.as_posix() for p in inputs])},
                       ftlpu.artifact_directory={json.dumps(str(folder))}}} {{
        %p = "ftlpu.kernel.matmul"(%x,%w) {{m=32:i64,n=128:i64,k=96:i64,unit="MXM",rhs_scale=1.0:f32,
            mxm_precision="bf16"}} : (tensor<32x96xbf16>,tensor<96x128xbf16>) -> tensor<32x128xf32>
        %s = ftlpu.kernel.vector_alu %p,%p {{kind="sqrtsoftplus",use_immediate=true,immediate=0.0:f32,
            reduce=false,ftlpu.logical_name="scores"}} : (tensor<32x128xf32>,tensor<32x128xf32>) -> tensor<32x128xf32>
        %a = ftlpu.kernel.vector_alu %s,%b {{kind="add",use_immediate=false,immediate=0.0:f32,
            reduce=false,ftlpu.logical_name="biased"}} : (tensor<32x128xf32>,tensor<32x128xf32>) -> tensor<32x128xf32>
        return %s,%a : tensor<32x128xf32>,tensor<32x128xf32>
      }}
    }}''')
    flags = ["--target-config", target, "--require-resolved-handoffs"]
    plan = folder / "plan.mlir"
    tensor = folder / "tensor.mlir"
    subprocess.run([opt, "--pipeline", "ftlpu-kernel-to-plan", "--input", kernel, "--output", plan, *flags], check=True)
    edges = [s for s in plan.read_text().splitlines() if '"ftlpu.plan.handoff"' in s]
    joined = [s for s in edges if 'consumer = "scores"' in s]
    assert len(joined) == 2 and all('contract = "gather_partitioned_vector"' in s for s in joined)
    assert any('consumer = "biased"' in s and 'contract = "read_fp32_matrix"' in s for s in edges)
    subprocess.run([opt, "--pipeline", "ftlpu-plan-to-tensor", "--input", plan, "--kernel-input", kernel,
                    "--output", tensor, *flags], check=True)
    tile = next(s for s in tensor.read_text().splitlines() if 'tile_name = "biased"' in s)
    assert 'input_ports = [{input_already_resident = true' in tile
    program = folder / "scores.ftlpu"
    subprocess.run([compiler, "--input-stage", "kernel", "--input", kernel, "--input-plan", plan,
                    "--output", program, "--icu-compression", "raw-macro", *flags], check=True)
    subprocess.run([runner, program, folder / "inputs.txt", folder / "actual", folder / "runtime.pipeline.csv"], check=True)
    scores = [math.sqrt(math.log1p(math.exp(x[row * inner + col % inner])))
              for row in range(rows) for col in range(cols)]
    for i, expected in enumerate((scores, [v + b for v, b in zip(scores, bias)])):
        actual = struct.unpack(f"<{len(expected)}f", (folder / f"actual.{i}.bin").read_bytes())
        assert max(abs(a - e) for a, e in zip(actual, expected)) < 1e-4


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("opt", "compiler", "runner", "target"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        check(args.opt.resolve(), args.compiler.resolve(), args.runner.resolve(),
              args.target.resolve(), Path(temporary))
    with tempfile.TemporaryDirectory() as temporary:
        check_multirow_scale(args.opt.resolve(), args.compiler.resolve(), args.runner.resolve(),
                             args.target.resolve(), Path(temporary))
    with tempfile.TemporaryDirectory() as temporary:
        check_projection_scores(args.opt.resolve(), args.compiler.resolve(), args.runner.resolve(),
                                args.target.resolve(), Path(temporary))
