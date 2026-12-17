"""Run the exact standalone images compared with embedded codegen, without LLVM."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile

from native_projection_device_test import run_case


def verify(args, root):
    topology = json.loads(args.target_config.read_bytes())["topology"]
    width = topology["tiles_per_slice"] * topology["lanes_per_tile"]
    subprocess.run([args.generate, root], check=True)
    for weight in ("bf16", "w8"):
        k = 2 * width - int(weight == "bf16")
        for output in ("f32", "bf16"):
            for buffers in (1, 2):
                name = f"{weight}_{output}_{buffers}"
                case = root / name
                case.mkdir(exist_ok=True)
                run_case(args, case, 3, k, width + 1, "matmul", output,
                         scale=0.25 if weight == "w8" else None,
                         binary=root / f"{name}.ftlpu")
                if args.exporter:
                    subprocess.run([args.exporter, root / f"{name}.ftlpu", case / "icu"], check=True)
                    with (case / "icu/native_mxm_runs.csv").open(newline="") as stream:
                        runs = list(csv.DictReader(stream))
                    for kind in ("load", "compute"):
                        ids = [int(r["effective_weight_buffer"]) for r in runs if r["stream"] == kind]
                        assert ids == [i % buffers for i in range(4)], (name, kind, ids)
                    ops = [r["backend_op"] for r in runs if r["stream"] == "backend"]
                    assert ops == ["Store", "AccOut"] * 2, (name, ops)
                print(f"PASS {name} width={width}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("generate", "target-config", "runner"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--exporter", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        verify(args, args.output_dir)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            verify(args, Path(tmp))
