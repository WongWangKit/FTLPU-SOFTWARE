"""Single-request latency for compiled_stage_file_runner --serve.

Use the same artifacts, runner and Full oracle as benchmark_online_stats.py.
The service is private to this process. It accepts argv over stdin, not shell text.
"""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import time

from benchmark_online_stats import check, digest, outputs


class Resident:
    def __init__(self, runner, log):
        env = {k: v for k, v in os.environ.items() if not k.startswith("FTLPU_")}
        env["FTLPU_FILE_RUNNER_MODEL_SESSION"] = "1"
        start = time.perf_counter()
        self.proc = subprocess.Popen([runner, "--serve"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=log, env=env,
                                     text=True, encoding="utf-8")
        try:
            check(self.proc.stdout.readline().strip(), "READY 1", "resident handshake")
        except BaseException:
            self.close()
            raise
        self.startup_seconds = time.perf_counter() - start

    def close(self):
        self.proc.stdin.close()
        code = self.proc.wait()
        self.proc.stdout.close()
        if code:
            raise subprocess.CalledProcessError(code, self.proc.args)

    def request(self, argv):
        fields = [str(arg) for arg in argv]
        if any(not s or any(c in s for c in "\r\n\t\0") for s in fields):
            raise ValueError("invalid resident argv field")
        line = "\t".join(fields) + "\n"
        start = time.perf_counter()
        self.proc.stdin.write(line)
        self.proc.stdin.flush()
        reply = self.proc.stdout.readline().strip()
        elapsed = time.perf_counter() - start
        if not reply:
            raise RuntimeError("resident runner exited without a response")
        return reply, elapsed


def command(args, folder, mode):
    cmd = ["--stats-json", folder / "stats.json", "--sim-mode", mode]
    if args["logical_macs"] is not None:
        cmd += ["--logical-macs", args["logical_macs"]]
    if args["kv_prefix"]:
        cmd += ["--kv-prefix", args["kv_prefix"]]
    return cmd + [args["program"], args["inputs"], folder / "actual"]


def verify(folder, mode, reference, hashes):
    report = json.loads((folder / "stats.json").read_bytes())
    host = report.pop("host")
    check(report.pop("mode"), mode, "mode")
    check(report.pop("trace"), False, "trace")
    if mode == "fast":
        check(report.pop("numerical_validation"), False, "numerical validation")
    check(report, reference["device"], f"{folder} all device statistics")
    check(outputs(folder / "actual", fast=mode == "fast"),
          {k: v for k, v in hashes.items() if mode != "fast" or k.endswith(".ftlpu")},
          f"{folder} artifacts")
    return host


def run(root, out, repeats):
    if repeats < 1:
        raise ValueError("positive repeats required")
    cases = {}
    for name in ("pair", "ragged", "ffn", "decode", "gdn"):
        ref = json.loads((root / name / "summary.json").read_bytes())
        args = ref["arguments"]
        check(args["compare_fast"], True, "single-run differential baseline")
        check(digest(Path(args["program"])), ref["program_sha256"], "program")
        if not cases:
            runner = args["runner"]
            runner_hash = digest(Path(runner))
        check(ref["runner_sha256"], runner_hash, "same executable")
        cases[name] = (ref, outputs(Path(args["baseline"])))

    out.mkdir(parents=True, exist_ok=False)
    records = []
    seen = set()
    with (out / "runner.log").open("w") as log:
        service = Resident(runner, log)
        try:
            for i in range(repeats + 1):
                order = ("fast", "full") if i % 2 else ("full", "fast")
                for name, (ref, hashes) in cases.items():
                    for mode in order:
                        folder = out / name / f"{i}-{mode}"
                        folder.mkdir(parents=True)
                        reply, elapsed = service.request(command(ref["arguments"], folder, mode))
                        check(reply, f"OK {mode} {int(mode in seen)}", f"{folder} reuse")
                        seen.add(mode)
                        host = verify(folder, mode, ref, hashes)
                        records.append(dict(case=name, mode=mode, round=i, seconds=elapsed,
                                            reply=reply, host=host))
                        print(i, name, mode, round(elapsed, 5), reply, flush=True)
        finally:
            service.close()
    results = {}
    for name in cases:
        entry = {}
        for mode in ("full", "fast"):
            values = [s for s in records if s["case"] == name and s["mode"] == mode and s["round"]]
            entry[mode] = median(s["seconds"] for s in values)
            entry[mode + "_execution_ns"] = median(s["host"]["execution_ns"] for s in values)
        entry["speedup"] = entry["full"] / entry["fast"]
        results[name] = entry
    full = sum(x["full"] for x in results.values())
    fast = sum(x["fast"] for x in results.values())
    summary = dict(cases=results, runner_sha256=runner_hash, repeats=repeats, samples=records,
                   handshake_seconds=service.startup_seconds, sum_full=full, sum_fast=fast,
                   ratio_of_sums=full / fast)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("resident", full, fast, full / fast)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="five standalone case directories")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    run(args.reference, args.out, args.repeats)
