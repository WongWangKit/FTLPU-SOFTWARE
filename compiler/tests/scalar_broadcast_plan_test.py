"""Replay an FP32 coefficient broadcast from a saved Plan in a new process."""
import argparse
from array import array
import json
from pathlib import Path
import subprocess
import tempfile


def multiply(name, region, value, shape):
    return (f'ftlpu.kernel.vector_alu {value}, {value} {{ftlpu.logical_name = "{name}", '
            f'ftlpu.logical_region = {region} : i64, immediate = 1.0 : f32, kind = "multiply", '
            f'reduce = false, use_immediate = true}} : ({shape}, {shape}) -> {shape}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opt", required=True, type=Path)
    parser.add_argument("--target-config", required=True, type=Path)
    args = parser.parse_args()
    opt = args.opt.resolve()
    flags = ["--target-config", args.target_config.resolve(), "--require-resolved-handoffs",
             "--icu-compression", "raw-macro"]
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        coeff = work / "coeff.bin"
        coeff.write_bytes(array("f", range(32 * 16)).tobytes())
        src, dst = "tensor<32x16xf32>", "tensor<2048x128xf32>"
        indices = ", ".join(str(31 * 16 + row // 128) for row in range(2048) for _ in range(128))
        sources = ", ".join(["0"] * (2048 * 128))
        kernel = work / "kernel.mlir"
        kernel.write_text(
            'module attributes {ftlpu.sxm_wide = true, ftlpu.vector_fp32_ingress = true, '
            'ftlpu.vector_bf16_spill = true, ftlpu.common_barrier_protocol = true} {\n'
            f'func.func @decoder_layer(%arg0: {src}) -> {dst} attributes {{ftlpu.artifact_directory = '
            f'{json.dumps(folder)}, ftlpu.logical_inputs = [{json.dumps(str(coeff))}]}} {{\n'
            f'%0 = {multiply("coeff", 0, "%arg0", src)}\n'
            f'%1 = "ftlpu.kernel.indexed_view"(%0) <{{indices = array<i64: {indices}>, '
            f'sources = array<i64: {sources}>}}> : ({src}) -> {dst}\n'
            f'%2 = {multiply("broadcast", 1, "%1", dst)}\nreturn %2 : {dst}\n}}\n}}\n')
        plan, tensor = work / "plan.mlir", work / "tensor.mlir"
        subprocess.run([opt, "--pipeline", "ftlpu-kernel-to-plan", "--input", kernel,
                        "--output", plan, *flags], check=True)
        ir = plan.read_text()
        assert 'contract = "gather_shared_scalar_table"' in ir and 'source_row = 31 : i64' in ir
        bind = [opt, "--pipeline", "ftlpu-plan-to-tensor", "--input", plan, "--kernel-input",
                kernel, "--output", tensor, *flags]
        subprocess.run(bind, check=True)
        assert 'head_stride = 1 : i64' in ir
        plan.write_text(ir.replace('head_stride = 1 : i64', 'head_stride = 0 : i64', 1))
        invalid = subprocess.run(bind, capture_output=True)
        assert invalid.returncode and b"scalar broadcast table disagrees" in invalid.stderr


if __name__ == "__main__":
    main()
