"""Verify that a mirrored FP32 fixed chain writes only its allocated result hemisphere."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def placement(first_slice, side, rows):
    slices = ",".join(f"{i}:i64" for i in range(first_slice, first_slice + 4))
    return (f'{{address_stride=1:i64,bank=0:i64,base_row=0:i64,hemisphere="{side}",'
            f'instruction_count={rows}:i64,kind="fp32_quad_planar",slices=[{slices}]}}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build-max")
    parser.add_argument("--target", type=Path, default=ROOT.parent / "FTLPU-CMODEL/config/ftlpu-max.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    target = args.target.resolve()
    topo = json.loads(target.read_text(encoding="utf-8-sig"))["topology"]
    rows, width = 4, topo["tiles_per_slice"] * topo["lanes_per_tile"]
    tensor = f"tensor<{rows}x{width}xf32>"
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    env["FTLPU_FILE_RUNNER_SXM_ARCHITECTURE"] = "fifo"
    options = ["--icu-compression", "raw-macro", "--sxm-architecture", "fifo"]
    for side_id, side in enumerate(("east", "west")):
        directory = (args.out / side).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        def run(area, name, *arguments):
            exe = args.build.resolve() / area / (name + (".exe" if os.name == "nt" else ""))
            subprocess.run([exe, *arguments], cwd=directory, env=env, check=True)

        attrs = ['kind="add"', 'use_immediate=false', 'immediate=0.0:f32', 'reduce=false',
                 'ftlpu.vector_packed=true', 'ftlpu.vector_require_fp32']
        for slot, first, home in (("lhs", 4, "both"), ("rhs", 8, "both"), ("result", 12, side)):
            attrs.append(f"ftlpu.vector_{slot}_placement=" + placement(first, home, rows))
        (directory / "source.mlir").write_text(
            f"module {{ func.func @probe(%x:{tensor},%y:{tensor})->{tensor} "
            "attributes {ftlpu.vector_bf16_spill,ftlpu.vector_independent_ports,ftlpu.tight_serial_schedule} {\n"
            f'  %out="ftlpu.kernel.vector_alu"(%x,%y) {{{",".join(attrs)}}} : ({tensor},{tensor})->{tensor}\n'
            f"  return %out : {tensor}\n}} }}\n")
        for src, dst, pipeline in (("source", "schedule", "ftlpu-stream-to-schedule"),
                                   ("schedule", "command", "ftlpu-schedule-to-commands")):
            run("compiler", "ftlpu_opt", "--input", src + ".mlir", "--output", dst + ".mlir",
                "--pipeline", pipeline, "--target-config", target, *options)
        schedule = (directory / "schedule.mlir").read_text()
        writes = [line for line in schedule.splitlines() if 'opcode = "write"' in line]
        destinations = {(int(re.search(r"hemisphere = (\d+)", line)[1]),
                         int(re.search(r"slice = (\d+)", line)[1])) for line in writes}
        assert destinations == {(side_id, i) for i in range(12, 16)}, destinations
        run("compiler", "ftlpu-translate", "--input", "command.mlir", "--output", "test.ftlpu",
            "--icu-compression", "raw-macro", "--verify-icu-issues")
        x = np.arange(rows * width, dtype=np.float32).reshape(rows, width) / 13
        y = np.sin(x).astype(np.float32)
        x.tofile(directory / "x.bin")
        y.tofile(directory / "y.bin")
        (directory / "inputs.txt").write_text("x.bin\ny.bin\n")
        run("runtime", "compiled_stage_file_runner", "test.ftlpu", "inputs.txt", "actual", "runtime.pipeline.csv")
        np.testing.assert_array_equal(np.fromfile(directory / "actual.0.bin", "<f4").reshape(x.shape), x + y)


if __name__ == "__main__":
    main()
