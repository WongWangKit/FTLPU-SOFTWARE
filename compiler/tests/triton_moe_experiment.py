"""Run and compare the BF16 dynamic MoE expert candidates with the same routes."""

import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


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
        if resource in ("MEM.E.Read", "MEM.E.Write", "MEM.W.Read", "MEM.W.Write"):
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
            if resource == "MEM.W.Write" and slice_id in (48, 49) and bank == 0 and "stream=E" in detail:
                counts["swiglu_mem_writes"] += amount
            if slice_id in (40, 41) and bank == 0 and "stream=W" in detail:
                counts["gate_mem_reads" if resource.endswith(".Read") else "gate_mem_writes"] += amount
    return counts


def measure(directory, baseline, intermediate):
    for name in ("selected.csv", "assignments.csv", "groups.csv", "output.bf16", "expert_swiglu.bf16"):
        if (directory / name).read_bytes() != (baseline / name).read_bytes():
            raise AssertionError(f"{directory}: changed {name}")
    tasks = read_csv(directory / "tasks.csv")
    timing = json.loads((directory / "cycles.json").read_text())
    verification = json.loads((directory / "verification.json").read_text())
    swiglu_rows = sum(int(task["valid_rows"]) for task in tasks)
    assert (directory / "expert_swiglu.bf16").stat().st_size == swiglu_rows * intermediate * 2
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
    for name in ("compiler", "runner", "target-config"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--fixtures", type=Path, help="token32/top3, otherwise use small synthetic routes")
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--intermediate", type=int, default=32)
    parser.add_argument("--manifest", type=Path, help="offline verified Rows=1..4 TTIR manifest")
    parser.add_argument("--tuning-table", type=Path)
    opts = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        opts.output_dir = opts.output_dir or Path(tmp)
        experiment(opts)


def experiment(opts):
    tests = Path(__file__).resolve().parent
    sys.path.insert(0, str(tests.parents[1] / "tools"))
    from lpu32_trace_utilization import measure_trace
    from native_moe_tile_test import fixture, kernel, compare

    out = opts.output_dir
    out.mkdir(exist_ok=True, parents=True)
    if not opts.manifest:
        run([sys.executable, tests.parent / "tools/triton_moe_expert.py", "--reuse-gate-weight",
             "--hidden", opts.hidden, "--intermediate", opts.intermediate,
             "--output-dir", out / "reuse-ttir"], out / "ttir.log")
        opts.manifest = out / "reuse-ttir/triton-kernels.json"
    summary = {}
    for name in (("token32", "top3") if opts.fixtures else ("synthetic",)):
        data = (opts.fixtures or out) / name
        if not opts.fixtures:
            data.mkdir(exist_ok=True)
            hidden = fixture(data, opts.intermediate, opts.hidden)
            (data / "moe.kernel.mlir").write_text(kernel(opts.intermediate, h=opts.hidden))
        command = [opts.compiler, "--input", data / "moe.kernel.mlir", "--input-stage", "kernel",
                   "--target-config", opts.target_config]
        for case, width in (("baseline", 2), ("reuse", 4)):
            folder = out / name / case
            folder.mkdir(exist_ok=True, parents=True)
            binary, plan = folder / "moe.ftlpu", folder / "plan.mlir"
            cmd = command + (["--triton-kernels", opts.manifest] if width == 4 else [])
            run([*cmd, "--emit-plan", "--output", plan], folder / "plan.log")
            ir = plan.read_text()
            assert f"task_rows = {width} " in ir
            tokens = int(re.search(r"tokens = (\d+) ", ir)[1])
            h = int(re.search(r"hidden = (\d+) ", ir)[1])
            f = int(re.search(r"intermediate = (\d+) ", ir)[1])
            run([*cmd, "--output", binary], folder / "compile.log")
            replay = folder / "replay.ftlpu"
            run([*cmd, "--input-plan", plan, "--output", replay], folder / "replay.log")
            image = binary.read_bytes()
            assert replay.read_bytes() == image and b"NVX1" in image
            if width == 4:
                assert "NMX2 task_rows=4 reuse_gate_weight=1" in (folder / "compile.log").read_text()
            operands = data / "operands.bf16"
            activation = folder / "hidden.bf16"
            activation.write_bytes(operands.read_bytes()[:tokens*h*2])
            run([opts.runner, binary, operands, folder, "--session", activation, "--trace-mode", "full"],
                folder / "run.log")
            compare(data / "reference.npz", folder, task_rows=width)
            row = measure(folder, out / name / "baseline", f)
            assert image.count(b"NMX2") == 3 * row["weight_pages"]
            assert row["mxm_weight_loads"] == 2 * row["tasks"] * (h//32) * (f//32)
            if not opts.fixtures:
                import numpy as np
                assignments = read_csv(folder / "assignments.csv")
                refs = []
                for task in read_csv(folder / "tasks.csv"):
                    start = int(task["assignment_base"])
                    for r in assignments[start:start+int(task["valid_rows"])]:
                        refs.append(hidden[int(r["expert"]), int(r["token"])])
                bits = np.fromfile(folder / "expert_swiglu.bf16", dtype="<u2")
                actual = (bits.astype("<u4") << 16).view("<f4").reshape(-1, f)
                np.testing.assert_allclose(actual, refs, rtol=0.01, atol=1e-6)
            if width == 4:
                ref = summary[name]["baseline"]
                assert row["weight_c2c_bytes"] == ref["weight_c2c_bytes"]
                assert row["tasks"] <= ref["tasks"]
                if not opts.fixtures:
                    assert row["mxm_weight_loads"] < ref["mxm_weight_loads"]
                    assert {int(t["valid_rows"]) for t in read_csv(folder / "tasks.csv")} == {1, 2, 3, 4}
            u = measure_trace(folder, None, vxm_slots=16, trace_name="pipeline.csv")
            # Router (including shared gate), then Gate, Up and Down per assignment.
            experts = int(re.search(r"experts = (\d+) ", ir)[1])
            macs = tokens*h*(experts+1) + row["swiglu_bit_exact_rows"]*3*h*f
            for window in ("input_to_output_ready", "compute_window"):
                u[window]["logical_mac"] = macs/(2*32*32*u[window]["cycles"])
            readback = sum(int(r["end"])-int(r["start"]) for r in read_csv(folder / "pipeline.csv")
                           if r["resource"] == "C2C.Output")
            row.update(u, macs=macs, mxm_units=2, vxm_slots=16, readback=readback)
            (folder / "summary.json").write_text(json.dumps(row, indent=2))
            summary.setdefault(name, {})[case] = row
            print(name, case, row["tasks"], row["mxm_weight_loads"], row["period_cycles"])
        if opts.tuning_table:
            winner = min(summary[name], key=lambda key: summary[name][key]["period_cycles"])
            binary = out / name / "auto.ftlpu"
            run([*command, "--output", binary, "--triton-kernels", opts.manifest,
                 "--triton-tuning", opts.tuning_table], out / name / "auto.log")
            assert binary.read_bytes() == (out / name / winner / "moe.ftlpu").read_bytes(), winner
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
