"""Compare static device timings and linked programs. Run from the fixture workspace."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_case(case, runtime, root, *, fast_only=False, profile_host=False):
    if not case["name"] or Path(case["name"]).name != case["name"] or case["name"] == "..":
        raise ValueError("expected a case name without directory components")
    folder = root / case["name"]
    folder.mkdir(parents=True, exist_ok=False)
    program = Path(case["program"])
    package = program.suffix == ".ftlpum"
    runner = runtime / ("resident_stage_pair_runner" if package else "compiled_stage_file_runner")
    if os.name == "nt":
        runner = runner.with_suffix(".exe")
    env = os.environ.copy()
    env["FTLPU_FILE_RUNNER_MODEL_SESSION"] = "1"
    env.pop("FTLPU_FILE_RUNNER_KV_PREFIX", None)
    if case.get("kv_prefix"):
        env["FTLPU_FILE_RUNNER_KV_PREFIX"] = case["kv_prefix"]
    source = (["--package"] if package else []) + [str(program)]
    subprocess.run([runner, "--check-fast", *source], check=True, env=env, stdout=subprocess.PIPE)
    result = dict(case, program_sha256=digest(program), runner_sha256=digest(runner))
    if case.get("program_sha256", result["program_sha256"]) != result["program_sha256"]:
        raise ValueError("compiled program differs from regression manifest")
    for mode in (("fast",) if fast_only else ("fast", "full")):
        out = folder / mode
        out.mkdir()
        stats = out / "stats.json"
        command = [str(runner), "--sim-mode", mode, "--stats-json", str(stats)]
        if profile_host:
            command.append("--profile-host")
        if case.get("logical_macs") is not None:
            command += ["--logical-macs", str(case["logical_macs"])]
        command += [*source, case["inputs"], str(out if package else out / "actual")]
        with (out / "run.log").open("wb") as log:
            start = time.perf_counter_ns()
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            result[mode + "_ns"] = time.perf_counter_ns() - start
        report = json.loads(stats.read_bytes())
        result[mode + "_host"] = report.pop("host")
        if report.pop("mode") != mode or report.pop("trace"):
            raise ValueError("unexpected simulation mode or trace")
        if mode == "fast" and report.pop("numerical_validation") is not False:
            raise ValueError("invalid Fast numerical validation flag")
        if bool(list(out.rglob("*.bin"))) != (mode == "full"):
            raise ValueError("unexpected output bindings")
        images = {p.relative_to(out).as_posix(): digest(p) for p in out.rglob("*.ftlpu")}
        if not images or not report.get("units"):
            raise ValueError("missing runtime image or unit counters")
        for name, unit in report["units"].items():
            if unit["busy"] + unit["idle"] != report["wall"]["cycles"]:
                raise ValueError(f"{name} window mismatch")
        if mode == "fast":
            result.update(device=report, images=images)
        else:
            for key in ("device", "images"):
                current = report if key == "device" else images
                if result[key] != current:
                    raise ValueError(f"{key} differs, compare {folder}/full and fast")
    if not fast_only:
        result["speedup"] = result["full_ns"] / result["fast_ns"]
    (folder / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    passed, errors = [], {}
    for case in json.loads(args.manifest.read_bytes()):
        try:
            row = run_case(case, args.runtime, args.out)
            passed.append(row)
            print(case["name"], row["device"]["wall"]["cycles"],
                  round(row["full_ns"]/1e9, 3), round(row["speedup"], 2), flush=True)
        except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
            errors[case["name"]] = str(exc)
            print(case["name"], exc, flush=True)
    if not passed:
        raise SystemExit("no passing cases")
    totals = {k: sum(row[k] for row in passed) for k in ("full_ns", "fast_ns")}
    totals.update(speedup=totals["full_ns"] / totals["fast_ns"], passed=len(passed), errors=errors)
    print(totals)
    (args.out / "comparison.json").write_text(json.dumps(totals, indent=2), encoding="utf8")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
