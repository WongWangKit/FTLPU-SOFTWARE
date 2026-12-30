"""Differential test for Full and Fast LPU32 ModelSession runs (detailed DMA)."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import time

from compare_lpu32_dma import timeline
from lpu32_trace_utilization import measure_trace

try:
    import psutil
except ImportError:
    psutil = None


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def outputs(prefix, *, fast=False):
    paths = list(prefix.parent.glob(prefix.name + ".*.bin"))
    if fast and paths:
        raise ValueError(f"Fast exported numerical outputs for {prefix}")
    if not fast and not paths:
        raise ValueError(f"No numerical outputs for {prefix}")
    paths.append(Path(str(prefix) + ".runtime.ftlpu"))
    paths.extend(Path(str(prefix) + ".pre_execution").glob("*.ftlpu"))
    return {p.relative_to(prefix.parent).as_posix()[len(prefix.name):]: digest(p)
            for p in paths}


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: got {actual}, expected {expected}")


def validate(report, trace):
    # Independent expansion of the runtime CSV, including repeats, bypass
    # masks, invocation unions and page stalls concurrent with arithmetic.
    # Executables can enable fewer MXMs than the physical array. The
    # invocation's sampled geometry is independent of the online report.
    with trace.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["resource"] in ("Trace.Sampled", "Session.Invocation")]
    starts = {int(r["start"]) for r in rows if r["resource"] == "Session.Invocation"}
    geometry = {int(r["detail"].split("mxms_per_side=")[1].split()[0])
                for r in rows if r["resource"] == "Trace.Sampled" and int(r["start"]) in starts}
    per_side, = geometry
    times, wall, net = timeline(trace, mxms_per_hemisphere=per_side)
    if "units" in report:
        ref = measure_trace(trace.parent, report["cycles"]["ready"], trace_name=trace.name,
                            mxms_per_hemisphere=per_side)
        for name, count in ref["active"].items():
            check(report["units"][name]["busy"], count, name)
        for name, runs in ref["vxm_issue_runs"].items():
            check(report["units"][name]["intervals"], runs["count"], name + " intervals")
    check(report["detailed_dma"], True, "detailed DMA")
    check((report["mxm_units"], report["vxm_units"]), (2 * per_side, 16), "LPU32 topology")
    for key in ("start", "ready", "invocations", "ingress", "weights_outside", "startup", "program_load", "program_start",
                "state_out", "diagnostic_readback", "internal_readback", "page_wait", "idle_page_wait"):
        check(report["cycles"][key], times[key], key)
    check(report["cycles"]["invocation_cycles"], net["invocation_cycles"], "invocation union")
    for key in ("mxm_slot_cycles", "vxm_slot_cycles"):
        check(report[key], net[key], key)
    for name, ref in (("wall", wall), ("net", net)):
        for key in ("cycles", "mxm", "vxm"):
            check(report[name][key], ref[key], f"{name}.{key}")
        macs = report["logical_macs"]
        useful = macs / (2048 * per_side * ref["cycles"]) if macs is not None and ref["cycles"] else None
        check(report[name]["useful_mac"], useful, f"{name}.useful_mac")


def timed_run(cmd, env, log):
    peak = None
    begin = time.perf_counter()
    with subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT) as proc:
        if psutil:
            try:
                child = psutil.Process(proc.pid)
                while proc.poll() is None:
                    memory = child.memory_info()
                    peak = max(peak or 0, getattr(memory, "peak_wset", memory.rss))
                    try:
                        proc.wait(timeout=.1)
                    except subprocess.TimeoutExpired:
                        pass
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    return time.perf_counter() - begin, peak


def run(args):
    if args.repeats < 1:
        raise ValueError("positive repeat count required")
    args.out.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    env["FTLPU_FILE_RUNNER_MODEL_SESSION"] = "1"
    if args.kv_prefix:
        env["FTLPU_FILE_RUNNER_KV_PREFIX"] = str(args.kv_prefix)
    reference = None
    hashes = outputs(args.baseline) if args.baseline else None
    records = []
    modes = ("online", "fast") if args.compare_fast else ("trace", "online")
    for i in range(args.repeats + 1):
        # The independent CSV oracle is always built first. For Fast
        # comparison both timed modes omit CSV, isolating simulation cost.
        order = ("trace", modes[1]) if i == 0 else (modes if i % 2 == 0 else modes[::-1])
        for label in order:
            trace_on = label == "trace"
            fast = label == "fast"
            folder = args.out / f"{i}-{label}"
            folder.mkdir()
            report = folder / "stats.json"
            prefix = folder / "actual"
            trace = folder / "runtime.pipeline.csv"
            cmd = [args.runner, "--stats-json", report]
            if fast:
                cmd += ["--sim-mode", "fast"]
            if i == 0 and not trace_on:
                cmd.append("--profile-host")
            if args.logical_macs is not None:
                cmd += ["--logical-macs", str(args.logical_macs)]
            cmd += [args.program, args.inputs, prefix]
            if trace_on:
                cmd.append(trace)
            with (folder / "run.log").open("w") as file:
                elapsed, peak = timed_run(cmd, env, file)
            current = json.loads(report.read_bytes())
            host = current.pop("host")
            check(current.pop("trace"), trace_on, "trace mode")
            check(trace.exists(), trace_on, "CSV output")
            if args.compare_fast:
                check(current.pop("mode"), "fast" if fast else "full", "simulation mode")
                if fast:
                    check(current.pop("numerical_validation"), False, "numerical validation")
                    if i == 0:
                        cycles = current["cycles"]
                        ticks = cycles["ready"] + cycles["diagnostic_readback"]
                        check(host["ticks"], ticks, "physical edges including jumps")
                        if not (0 <= 2 * host["jumps"] <= host["skipped_cycles"]
                                <= host["ddr_quiet_cycles"] <= ticks):
                            raise ValueError("Invalid Fast clock or DDR event count")
                        if not (0 <= host["execution_skipped_cycles"] <= min(host["skipped_cycles"], cycles["logical"])):
                            raise ValueError("Invalid Fast execution gap count")
                        if "scheduled_wakes" in host and not (
                                0 <= host["scheduled_wakes"] <= host["deferred_mem_edges"]):
                            raise ValueError("MEM deadline count exceeds deferred queue edges")
                        if not (2 * host["skipped_cycles"] <= host["dma_quiet_cycles"] <= 2 * ticks):
                            raise ValueError("Invalid sum of the two DMA wait counters")
                for name, unit in current["units"].items():
                    check(unit["busy"] + unit["idle"], current["wall"]["cycles"], name)
                    if not 0 <= unit["intervals"] <= unit["busy"] <= current["wall"]["cycles"]:
                        raise ValueError(f"Invalid unit activity {name}: {unit}")
            analysis = None
            if trace_on:
                begin = time.perf_counter()
                validate(current, trace)
                analysis = time.perf_counter() - begin
            if reference is None:
                reference = current
                if args.baseline:
                    baseline_csv = Path(str(args.baseline) + ".csv")
                    validate(current, baseline_csv)
                    if args.compare_fast:
                        check(digest(trace), digest(baseline_csv), "Full pipeline CSV")
            check(current, reference, "device counters")
            actual = outputs(prefix, fast=fast)
            if hashes is None:
                hashes = actual
            expected = {k: v for k, v in hashes.items() if not fast or k.endswith(".ftlpu")}
            check(actual, expected, "outputs, persistent state, pre-execution and linked programs")
            records.append(dict(mode=label, warmup=i == 0, seconds=elapsed, host=host,
                                csv_validation_seconds=analysis,
                                observed_peak_bytes=peak))
            print(folder, f"{elapsed:.3f}s", flush=True)
    medians = {}
    for mode in modes:
        rows = [r for r in records if not r["warmup"] and r["mode"] == mode]
        peaks = [r["observed_peak_bytes"] for r in rows if r["observed_peak_bytes"]]
        ns = median(r["host"]["execution_ns"] for r in rows)
        cycles = reference["cycles"]
        medians[mode] = dict(seconds=median(r["seconds"] for r in rows), execution_ns=ns,
                             prepare_ns=median(r["host"]["prepare_ns"] for r in rows),
                             output_ns=median(r["host"]["output_ns"] for r in rows),
                             csv_validation_seconds=(median(r["csv_validation_seconds"] for r in rows)
                                                     if mode == "trace" else None),
                             csv_ns=median(r["host"]["csv_ns"] for r in rows),
                             observed_peak_bytes=median(peaks) if peaks else None,
                             cycles_per_second=(cycles["ready"] + cycles["diagnostic_readback"]) * 1e9 / ns)
    summary = dict(device=reference, files=hashes, runner_sha256=digest(args.runner),
                   program_sha256=digest(args.program), arguments=vars(args),
                   medians=medians, samples=records)
    if args.compare_fast:
        # Physical occupancy includes external waits. The separate wall/net
        # arithmetic rates above use active compute slots, not this ratio.
        summary["unit_busy_fraction"] = {
            name: unit["busy"] / reference["wall"]["cycles"]
            for name, unit in reference["units"].items()
        }
        summary["speedup"] = medians["online"]["seconds"] / medians["fast"]["seconds"]
        summary["execution_speedup"] = medians["online"]["execution_ns"] / medians["fast"]["execution_ns"]
    (args.out / "summary.json").write_text(json.dumps(summary, default=str, indent=2) + "\n")
    print(medians)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("runner", "program", "inputs", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--kv-prefix", type=Path)
    parser.add_argument("--logical-macs", type=int)
    parser.add_argument("--baseline", type=Path, help="original output prefix with matching .csv")
    parser.add_argument("--compare-fast", action="store_true", help="compare Full vs Fast, both without CSV")
    parser.add_argument("--repeats", type=int, default=3)
    run(parser.parse_args())
