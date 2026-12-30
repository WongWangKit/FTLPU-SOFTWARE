"""Alternate two Fast builds against previously verified Full/Fast summaries."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import median

from benchmark_fast_regression import run_case


def compare(case, index, args):
    name = case["name"]
    references = [root / name / "summary.json" for root in args.reference]
    matches = [path for path in references if path.is_file()]
    if len(matches) != 1:
        raise ValueError(f"{name} needs one Full reference, found {len(matches)}")
    reference = matches[0]
    ref = json.loads(reference.read_bytes())
    if not ref.get("full_ns") or ref["program_sha256"] != case["program_sha256"]:
        raise ValueError(f"{name} needs a matching Full reference")
    for key in ("program", "inputs", "kv_prefix"):
        if Path(case.get(key) or "") != Path(ref.get(key) or ""):
            raise ValueError(f"{name} differs from reference in {key}")
    # Use the same optional MAC numerator as the archived device counters.
    case = dict(case, logical_macs=ref.get("logical_macs"))
    builds = {"baseline": args.baseline, "candidate": args.runtime}
    samples = {label: [] for label in builds}
    repeats = args.repeat if not args.repeat_case or name in args.repeat_case else 1
    full = []
    for trial in range(repeats):
        order = list(builds)
        # Keep Fast measurements adjacent when Full is also requested.
        if not args.rerun_full and (trial + index) % 2:
            order.reverse()
        for label in order:
            row = run_case(case, builds[label], args.out / str(trial) / label,
                           fast_only=not (args.rerun_full and label == "candidate"),
                           profile_host=args.profile_host)
            if "full_ns" in row:
                full.append(row["full_ns"])
            if args.profile_host and "ticks" not in row["fast_host"]:
                raise ValueError(f"{label} {name} did not collect profiling counters")
            for key in ("device", "images"):
                if row[key] != ref[key]:
                    raise ValueError(f"{label} {name} {trial} differs from Full in {key}")
            samples[label].append(row["fast_ns"])
    base, candidate = (median(samples[k]) for k in builds)
    print(name, repeats, round(base / 1e6, 2), round(candidate / 1e6, 2),
          round(base / candidate, 3), flush=True)
    result = dict(name=name, reference=str(reference), samples_ns=samples,
                  baseline_ns=base, candidate_ns=candidate, speedup=base / candidate,
                  cycles=ref["device"]["wall"]["cycles"], images=len(ref["images"]))
    if full:
        samples["full"] = full
        result.update(full_ns=median(full), full_speedup=median(full) / candidate)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "runtime", "manifest", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--repeat-case", nargs="+")
    parser.add_argument("--profile-host", action="store_true")
    parser.add_argument("--rerun-full", action="store_true",
                        help="also run candidate Full, comparing counters and images before reporting time")
    parser.add_argument("--jobs", type=int, default=1, help="concurrent independent cases")
    args = parser.parse_args()
    cases = json.loads(args.manifest.read_bytes())
    names = {c["name"] for c in cases}
    if len(names) != len(cases) or args.jobs < 1:
        parser.error("case names must be unique and jobs must be positive")
    if not cases or args.repeat < 1 or set(args.repeat_case or []) - names:
        parser.error("provide cases and a positive repeat count with valid names")
    with ThreadPoolExecutor(max_workers=args.jobs) as workers:
        jobs = [workers.submit(compare, case, index, args) for index, case in enumerate(cases)]
        rows = [job.result() for job in jobs]
    totals = {key: sum(row[key] for row in rows)
              for key in ("baseline_ns", "candidate_ns", "cycles", "images")}
    totals.update(speedup=totals["baseline_ns"] / totals["candidate_ns"], passed=len(rows))
    totals["jobs"] = args.jobs
    if args.rerun_full:
        totals["full_ns"] = sum(row["full_ns"] for row in rows)
        totals["full_speedup"] = totals["full_ns"] / totals["candidate_ns"]
    print(totals)
    (args.out / "comparison.json").write_text(
        json.dumps(dict(totals=totals, cases=rows), indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
