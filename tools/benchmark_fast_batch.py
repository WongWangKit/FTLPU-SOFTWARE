"""Measure independent ModelSession calls per process against a verified single-run case."""
import argparse
import json
import os
from pathlib import Path
from statistics import median

from benchmark_online_stats import check, digest, outputs, timed_run


def run(references, out, size, repeats):
    if size < 1 or repeats < 1:
        raise ValueError("positive batch size and repeat count required")
    cases = []
    prefixes = set()
    for path in references:
        single = json.loads(path.read_bytes())
        args = single["arguments"]
        if not args["compare_fast"] or not args["baseline"]:
            raise ValueError(f"{path} needs a differential run with a baseline")
        if cases:
            check(single["runner_sha256"], cases[0][0]["runner_sha256"], "shared runner")
        check(digest(Path(args["runner"])), single["runner_sha256"], "runner")
        check(digest(Path(args["program"])), single["program_sha256"], "program")
        if args["kv_prefix"]:
            prefixes.add(args["kv_prefix"])
        cases.append((single, outputs(Path(args["baseline"]))))
    if len(prefixes) > 1:
        raise ValueError("a process can use only one KV prefix")
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
    env["FTLPU_FILE_RUNNER_MODEL_SESSION"] = "1"
    if prefixes:
        env["FTLPU_FILE_RUNNER_KV_PREFIX"] = prefixes.pop()
    out.mkdir(parents=True, exist_ok=False)
    samples = []
    modes = ("full", "fast")
    for i in range(repeats + 1):
        for mode in (modes[::-1] if i % 2 else modes):
            fast = mode == "fast"
            folder = out / f"{i}-{mode}"
            cmd = [cases[0][0]["arguments"]["runner"], "--batch"]
            jobs = []
            for j, (single, hashes) in enumerate(cases * size):
                args = single["arguments"]
                job = folder / str(j)
                job.mkdir(parents=True)
                jobs.append((job, single, hashes))
                if j:
                    cmd.append("--next")
                cmd.extend(["--stats-json", job / "stats.json", "--sim-mode", mode])
                if args["logical_macs"] is not None:
                    cmd.extend(["--logical-macs", str(args["logical_macs"])])
                cmd.extend([args["program"], args["inputs"], job / "actual"])
            with (folder / "run.log").open("w") as log:
                elapsed, _ = timed_run(cmd, env, log)
            execution = []
            for job, single, hashes in jobs:
                stats = json.loads((job / "stats.json").read_bytes())
                execution.append(stats.pop("host")["execution_ns"])
                check(stats.pop("trace"), False, "trace")
                check(stats.pop("mode"), mode, "simulation mode")
                if fast:
                    check(stats.pop("numerical_validation"), False, "validation")
                check(stats, single["device"], f"{job} all device fields")
                check(outputs(job / "actual", fast=fast),
                      {k: v for k, v in hashes.items() if not fast or k.endswith(".ftlpu")},
                      f"{job} exported artifacts")
            samples.append(dict(warmup=i == 0, mode=mode, seconds=elapsed,
                                execution_ns=execution, seconds_per_job=elapsed / len(jobs)))
    medians = {mode: median(s["seconds_per_job"] for s in samples
                            if s["mode"] == mode and not s["warmup"]) for mode in modes}
    speedup = medians["full"] / medians["fast"]
    summary = dict(references=[str(p) for p in references], runner_sha256=cases[0][0]["runner_sha256"],
                   batch_size=len(cases) * size, repeats=repeats, checked_jobs=len(samples) * len(cases) * size,
                   seconds_per_job=medians,
                   seconds_per_suite={k: v * len(cases) for k, v in medians.items()},
                   speedup=speedup, samples=samples)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(medians, speedup)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, action="append",
                        help="summary.json from benchmark_online_stats.py --compare-fast --baseline ...")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8, help="copies of the reference list per process")
    parser.add_argument("--repeats", type=int, default=3)
    options = parser.parse_args()
    run(options.reference, options.out, options.batch_size, options.repeats)
