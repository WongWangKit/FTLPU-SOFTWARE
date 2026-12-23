"""Check resident planar intermediates through the connected Kernel planner."""
import argparse
import os
from pathlib import Path
import subprocess
import numpy as np


def check(args, rows, columns, dtype):
    directory = args.output_dir.resolve() / f"{rows}x{columns}_{dtype}"
    directory.mkdir(parents=True, exist_ok=True)
    values = np.random.default_rng(91).normal(0, .4, (rows, columns)).astype("<f4")
    if dtype == "bf16":
        values = (values.view("<u4") >> 16).astype("<u2")
    values.tofile(directory / "input.bin")
    tensor = f"tensor<{rows}x{columns}x{dtype}>"
    wide = f"tensor<{rows}x{columns}xf32>"
    view = f"tensor<{rows*columns//32}x32xf32>"
    drain = f"tensor<{rows*columns//32}x32x{dtype}>"
    # The two multiplies exercise planar ingress and drain with an FP32
    # intermediate. Both factors are exact powers of two.
    # Single-word rows need no view. Keep this case to exercise NVX1
    # region selection for two consecutive immediate operations.
    reshape = columns != 32
    before = f"%v = ftlpu.kernel.reshape %a : ({wide}) -> {view}" if reshape else ""
    after = f"%out = ftlpu.kernel.reshape %b : ({drain}) -> {tensor}" if reshape else ""
    operand = "%v" if reshape else "%a"
    result = "%out" if reshape else "%b"
    source = f"""module {{
  func.func @bridge(%x: {tensor}) -> {tensor} attributes {{
    ftlpu.logical_inputs = ["{directory.as_posix()}/input.bin"],
    ftlpu.artifact_directory = "{directory.as_posix()}"}} {{
    %a = ftlpu.kernel.vector_alu %x, %x {{kind="multiply", reduce=false,
      use_immediate=true, immediate=2.0:f32}} : ({tensor}, {tensor}) -> {wide}
    {before}
    %b = ftlpu.kernel.vector_alu {operand}, {operand} {{kind="multiply", reduce=false,
      use_immediate=true, immediate=0.5:f32}} : ({view}, {view}) -> {drain}
    {after}
    return {result} : {tensor}
  }}
}}
"""
    (directory / "kernel.mlir").write_text(source, encoding="utf8")
    subprocess.run([args.compile.resolve(), "--input", "kernel.mlir", "--input-stage", "kernel",
                    "--target-config", args.target_config.resolve(), "--icu-compression", "raw-macro",
                    "--verify-icu-issues", "--output", "test.ftlpu"], cwd=directory, check=True)
    schedule = (directory / "decoder_layer.schedule.mlir").read_text()
    assert "ftlpu.schedule.native_vxm_frames " in schedule
    assert b"NVX1" in (directory / "test.ftlpu").read_bytes()
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    env["FTLPU_FILE_RUNNER_MODEL_SESSION"] = "1"
    subprocess.run([args.runner.resolve(), "test.ftlpu", "inputs.txt", "actual", "runtime.pipeline.csv"],
                   env=env, cwd=directory, check=True)
    assert (directory / "actual.0.bin").read_bytes() == values.tobytes(), directory.name
    print(directory.name, "passed bitwise")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("compile", "runner", "target-config", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    for rows, columns in ((3, 64), (2, 32)):
        for dtype in ("bf16", "f32"):
            check(args, rows, columns, dtype)
