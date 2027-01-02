"""Verify the frozen simulator against the matching S320 software and device programs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

PARTS = ("msa", "attention", "res1", "mlp", "ffn", "res2")
TARGET = "6831c87ee9bcfc01f9bd148cc99a6553baef719c997f9da9c50f41b4e246add3"


def check(ok, what):
    if not ok:
        raise ValueError(what)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lines(folder):
    return [s.split(" wall_ns=")[0] for s in (folder / "run.log").read_text().splitlines()
            if s.startswith(("FTLPU package=", "FTLPU executable page complete:"))]


def time_windows(root):
    payload = {}
    for name in ("off", "run1", "diag1"):
        policy = dict(x.split("=", 1) for x in (root / name / "settings.txt").read_text().split())
        check(policy == dict(trace="off" if name == "off" else "full", threads="4", sxm="fifo", ddr="AUTO"),
              f"{root.name} {name} settings")
        trace = [root / name / s / "runtime.pipeline.csv" for s in PARTS]
        check(all(t.exists() == (name != "off") for t in trace), f"{root.name} {name} trace")
        payload[name] = float((root / (name + ".wall")).read_text().split()[0])
    check(lines(root / "off") == lines(root / "run1") and len(lines(root / "off")) == 175,
          f"{root.name} page and package events")
    check(len({sha(root / name / "res2/output0.bin") for name in payload}) == 1, "trace-dependent result")
    return payload


def loaded(folder):
    with (folder / "runtime.pipeline.csv").open(newline="") as stream:
        phases = [int(r["end"]) - int(r["start"]) for r in csv.DictReader(stream)
                  if r["resource"] == "C2C.HostInput"]
    pre = folder / "task0/actual.pre_execution"
    expect = {f"pre_execution_{n}.ftlpu" for n in range(len(phases))}
    check(expect and expect == {p.name for p in pre.glob("*.ftlpu")}, f"{pre} input images")
    return phases


def verify(root, legacy=None):
    record = json.loads((root / "summary.json").read_bytes())
    check(record["target"] == TARGET and not record["native_bit_differences"] and
          record["execution"]["manifest"] == sha(root / "launch.json"), "target or device data")
    wall = time_windows(root)
    prior = {}
    if legacy:
        prev = json.loads((legacy / "summary.json").read_bytes())
        for k in ("checkpoint", "synthetic_hidden", "pipeline_sha256", "total", "net", "target",
                  "pure_wait", "diagnostic_readback", "net_idle", "native_bit_differences"):
            check(record[k] == prev[k], f"{root.name} {k}")
        for k in ("pages.csv", "phases.csv", "launch.json", "runtime.pipeline.csv"):
            check(sha(root / k) == sha(legacy / k), f"{root.name} {k}")
        prior.update(baseline=legacy.name, previous_runner=prev["execution"]["runner"])
    audit = {}
    for role in ("run1", "diag1"):
        for s in PARTS:
            folder = root / role / s
            phases = loaded(folder)
            entry = {"image": sha(folder / "task0/actual.runtime.ftlpu"),
                     "pipeline": sha(folder / "runtime.pipeline.csv"), "uploads": phases}
            path = folder / "output0.bin"
            check(path.is_file() == (role == "diag1" or s == "res2"), f"unexpected export for {folder}")
            if path.is_file():
                entry["output"] = sha(path)
                check(record["packages"][s]["result"]["sha256"] == entry["output"], "output digest")
            if legacy:
                other = legacy / role / s
                check(entry["image"] == sha(other / "task0/actual.runtime.ftlpu") and
                      entry["pipeline"] == sha(other / "runtime.pipeline.csv"), f"{role} {s} issue history")
                if path.is_file():
                    check(entry["output"] == sha(other / path.name), f"{role} {s} reference")
                # Some older NFS archives have incomplete directory listings.
                # Verify every available pre-execution image and report any
                # missing images separately from the actual runtime program.
                missing = []
                for n in range(len(phases)):
                    file = Path("task0/actual.pre_execution") / f"pre_execution_{n}.ftlpu"
                    if (other / file).is_file():
                        check(sha(other / file) == sha(folder / file), f"{role} {s} {file}")
                    else:
                        missing.append(n)
                if missing:
                    entry["legacy_pre_images_absent"] = missing
            audit[f"{role}/{s}"] = entry
    return dict(runner=record["execution"]["runner"], manifest=sha(root / "launch.json"),
                simulator_source_list=sha(root / "cm.lock"), runtime_sources=sha(root / "merged.lock"),
                seconds_with_export=wall, stages=audit, **prior)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workspace", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("pairs", nargs="+", help="accelerated_id or accelerated_id=matching_legacy_id")
    args = p.parse_args()
    result = {}
    for token in args.pairs:
        key, _, legacy = token.partition("=")
        check(key.isdigit() and key not in result and (not legacy or legacy.isdigit()), "bad archive id")
        old = args.workspace / ("obs" + legacy) if legacy else None
        info = verify(args.workspace / ("obs" + key), old)
        result[key] = info
        print(key, legacy or "-", info["seconds_with_export"], info["stages"]["run1/msa"]["uploads"])
    check(len({t["simulator_source_list"] for t in result.values()}) == 1, "mixed CModel sources")
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
