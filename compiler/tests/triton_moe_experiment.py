"""Run and compare the BF16 dynamic MoE expert candidates with the same routes."""

import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def run(args, log):
    completed = subprocess.run([str(arg) for arg in args], capture_output=True, text=True)
    log.write_text(completed.stdout + completed.stderr, encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(f"{log}: {completed.stderr.strip()}")


def trace_metrics(trace):
    counts = dict(gate_mem_reads=0, gate_mem_writes=0, sram_weight_reads=0,
                  mxm_weight_loads=0, mirrored_vxm_reads=0,
                  activation_mem_reads=0, swiglu_mem_writes=0)
    for event in read_csv(trace):
        resource = event["resource"]
        detail = event["detail"]
        amount = int(detail.rsplit(" issues=", 1)[1])
        if resource == "MXM.E0.Load":
            counts["mxm_weight_loads"] += amount
        if resource in ("MEM.E.Read", "MEM.E.Write", "MEM.W.Read"):
            match = re.search(r"slice=(\d+) bank=(\d+)", detail)
            if not match:
                continue
            slice_id, bank = map(int, match.groups())
            if resource == "MEM.W.Read":
                if 4 <= slice_id < 8 and "stream=W" in detail:
                    counts["mirrored_vxm_reads"] += amount
                continue
            if resource == "MEM.E.Read" and slice_id < 16:
                counts["sram_weight_reads"] += amount
            if resource == "MEM.E.Read" and slice_id in (50, 51) and bank == 0 and "stream=E" in detail:
                counts["activation_mem_reads"] += amount
            if resource == "MEM.E.Write" and slice_id in (48, 49) and bank == 0 and "stream=E" in detail:
                counts["swiglu_mem_writes"] += amount
            if slice_id in (40, 41) and bank == 0 and "stream=W" in detail:
                counts["gate_mem_reads" if resource.endswith(".Read") else "gate_mem_writes"] += amount
    return counts


def measure(directory, baseline):
    for name in ("selected.csv", "assignments.csv", "groups.csv", "output.bf16", "expert_swiglu.bf16"):
        if (directory / name).read_bytes() != (baseline / name).read_bytes():
            raise AssertionError(f"{directory}: changed {name}")
    tasks = read_csv(directory / "tasks.csv")
    reference_tasks = read_csv(baseline / "tasks.csv")
    task_keys = ("expert", "assignment_base", "valid_rows")
    keys = lambda entries: [tuple(task[key] for key in task_keys) for task in entries]
    if keys(tasks) != keys(reference_tasks):
        raise AssertionError(f"{directory}: changed dynamic task dispatch")
    timing = json.loads((directory / "cycles.json").read_text())
    verification = json.loads((directory / "verification.json").read_text())
    swiglu_rows = sum(int(task["valid_rows"]) for task in tasks)
    assert (directory / "expert_swiglu.bf16").stat().st_size == swiglu_rows * 32 * 2
    expert_cycles = sum(int(task["end"]) - int(task["begin"]) for task in tasks)
    return dict(bf16_equal=True, route_bits_equal=True, tasks=len(tasks),
                swiglu_bit_exact_rows=swiglu_rows,
                single_row_tasks=sum(task["valid_rows"] == "1" for task in tasks),
                invocation_cycles=timing["physical_cycles"] - timing["program_start"],
                expert_task_cycles=expert_cycles,
                inter_task_cycles=int(tasks[-1]["end"]) - int(tasks[0]["begin"]) - expert_cycles,
                image_bytes=(directory / "moe.ftlpu").stat().st_size,
                output_relative_l2=verification["output_relative_l2"],
                **timing, **trace_metrics(directory / "pipeline.csv"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("compiler", "runner", "fixtures", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--tuning-table", type=Path, help="check automatic selection against the fastest measured image")
    opts = parser.parse_args()
    tests = Path(__file__).resolve().parent
    out = opts.output_dir
    out.mkdir(exist_ok=True, parents=True)
    modes = dict(baseline=[], gate=["--gate-direct"], reuse=["--reuse-gate-weight"],
                 joint=["--gate-direct", "--reuse-gate-weight"])
    manifests = {}
    for case, flags in {**modes, "auto": []}.items():
        if case == "baseline" or (case == "auto" and not opts.tuning_table):
            continue
        folder = out / "manifests" / case
        run([sys.executable, tests.parent / "tools/triton_moe_expert.py",
             "--output-dir", folder, *flags], out / f"{case}-ttir.log")
        manifests[case] = folder / "triton-kernels.json"
    summary = {}
    for fixture in ("token32", "top3"):
        data = opts.fixtures / fixture
        for case in modes:
            folder = out / fixture / case
            folder.mkdir(exist_ok=True, parents=True)
            binary = folder / "moe.ftlpu"
            flags = ["--triton-kernels", manifests[case]] if case in manifests else []
            run([opts.compiler, "--input", data / "moe.kernel.mlir", "--input-stage", "kernel",
                 "--icu-compression", "macro", "--output", binary, *flags], folder / "compile.log")
            run([opts.runner, binary, data / "operands.bf16", folder], folder / "run.log")
            run([sys.executable, tests / "qwen3_next_moe_lowering_test.py", "compare",
                 data / "reference.npz", folder], folder / "compare.log")
            baseline = out / fixture / "baseline"
            row = measure(folder, baseline)
            if case in ("gate", "joint"):
                assert row["gate_mem_reads"] == row["gate_mem_writes"] == 0, row
            if case in ("reuse", "joint"):
                ref = summary[fixture]["baseline"]
                hits = row["mxm_gate_weight_hits"]
                assert hits and row["sram_weight_reads"] == ref["sram_weight_reads"] - 64 * hits, row
                assert row["mxm_weight_loads"] == ref["mxm_weight_loads"] - 4 * hits, row
                assert row["weight_c2c_bytes"] == ref["weight_c2c_bytes"], row
            summary.setdefault(fixture, {})[case] = row
            print(f"{fixture}/{case}: {json.dumps(row)}", flush=True)
            (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        if opts.tuning_table:
            winner = min(modes, key=lambda case: summary[fixture][case]["invocation_cycles"])
            auto = out / fixture / "auto"
            auto.mkdir(exist_ok=True)
            binary = auto / "moe.ftlpu"
            run([opts.compiler, "--input", data / "moe.kernel.mlir", "--input-stage", "kernel",
                 "--icu-compression", "macro", "--output", binary, "--triton-kernels",
                 manifests["auto"], "--triton-tuning", opts.tuning_table], auto / "compile.log")
            assert binary.read_bytes() == (out / fixture / winner / "moe.ftlpu").read_bytes(), winner
            print(f"{fixture}/auto: selected {winner}", flush=True)


if __name__ == "__main__":
    main()
