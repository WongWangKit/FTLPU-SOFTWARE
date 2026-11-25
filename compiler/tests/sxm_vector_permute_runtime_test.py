"""Run the LPU32 single-stream byte-permutation fixture through the real toolchain."""
import argparse
import csv
import json
import os
import subprocess
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[2]
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build-dir", type=Path, default=root / "build-ftlpu-vs2026-direct")
    cli.add_argument("--output-dir", type=Path, default=root / "results/sxm_vector_permute_lpu32")
    args = cli.parse_args()
    build, out = args.build_dir.resolve(), args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION="1", FTLPU_FILE_RUNNER_SXM_ARCHITECTURE="wide")
    ext = ".exe" if os.name == "nt" else ""

    def run(area, name, *arguments):
        command = [build / area / (name + ext), *arguments]
        result = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (out / (name + ".log")).write_bytes(result.stdout)
        if result.returncode:
            raise RuntimeError(f"{name}: {result.stdout.decode(errors='replace')[-3500:]}")

    fixture = Path(__file__).with_name("Inputs") / "sxm_vector_permute_lpu32.schedule.mlir"
    target = root.parent / "FTLPU-CMODEL/config/ftlpu-lpu32.json"
    values = bytes(range(160))
    expected = bytes(values[row * 32 + (5 * lane + 7) % 32] for row in range(5) for lane in range(32))
    (out / "input.bin").write_bytes(values)
    (out / "inputs.txt").write_text(str(out / "input.bin") + "\n")
    result = {"status": "running", "input_shape": [5, 32], "dtype": "i8", "map": "(5*d+7)%32"}
    try:
        run("compiler", "ftlpu_opt", "--input", fixture, "--output", out / "command.mlir",
            "--pipeline", "ftlpu-schedule-to-commands", "--target-config", target,
            "--icu-compression", "raw-macro", "--sxm-architecture", "wide")
        run("compiler", "ftlpu-translate", "--input", out / "command.mlir",
            "--output", out / "permute.ftlpu", "--icu-compression", "raw-macro", "--verify-icu-issues")
        run("runtime", "compiled_stage_file_runner", out / "permute.ftlpu", out / "inputs.txt",
            out / "actual", out / "runtime.pipeline.csv")
        run("runtime", "ftlpu_icu_program_export", out / "actual.runtime.ftlpu", out / "runtime_icu_programs",
            "--pre-execution-dir", out / "actual.pre_execution", "--compute-imem-segments")
        actual = (out / "actual.0.bin").read_bytes()
        if actual != expected:
            raise RuntimeError(f"output mismatch: received {len(actual)} bytes, first row {actual[:32].hex()}")
        with (out / "runtime.pipeline.csv").open(newline="") as f:
            events = [row for row in csv.DictReader(f)
                      if any("mode=vector" in str(v) for v in row.values())]
        issue_cycles = [int(event["start"]) + i * int(event["inner_interval"])
                        for event in events for i in range(int(event["inner_count"]))]
        if len(issue_cycles) != 5 or any(b-a != 4 for a,b in zip(issue_cycles, issue_cycles[1:])):
            raise RuntimeError(f"unexpected runtime vector issues: {issue_cycles}")
        result.update(status="passed", matched_bytes=len(expected), vector_issue_cycles=issue_cycles)
    except Exception as exc:
        result.update(status="failed", error=str(exc))
        raise
    finally:
        (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
