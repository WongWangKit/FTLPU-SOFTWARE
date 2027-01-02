"""Compare paired LPU32 or MAX device runs. Require matching physical inputs and linked ICU evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from lpu32_trace_utilization import measure_trace
from native_icu_export_check import check_native_exports


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(folder, migrated, mxms_per_hemisphere):
    summary = json.loads((folder / "summary.json").read_bytes())
    if summary.get("status", "passed") != "passed":
        raise ValueError(f"failed model validation in {folder}")
    inputs = [digest(folder / p) for p in (folder / "inputs.txt").read_text().splitlines()]
    outputs = sorted(folder.glob("actual.*.bin"))
    outputs = [f for f in outputs if f.name.split(".")[1].isdigit()]
    if "selection" in summary and not (summary["selection"]["passed"] and
                                        summary["selection"]["exact_integer_indices"]):
        raise ValueError(f"failed TopK selection in {folder}")
    if "states" in summary:
        expected_outputs = 1 + len(summary["states"])
        if any(summary.get(k, 0) for k in ("output_mismatches", "state_mismatches", "history_mismatches")):
            raise ValueError(f"non-exact recurrent reference in {folder}")
    else:
        expected_outputs = 1 if "operation" in summary or "selection" in summary else 2
    if not inputs or len(outputs) != expected_outputs:
        raise ValueError(f"missing physical I/O in {folder}")
    actual = folder / "actual.runtime.ftlpu"
    icu = folder / "runtime_icu_programs"
    if migrated:
        check_native_exports(actual, icu, {"NVX3"})
    with (icu / "native_images.csv").open() as f:
        stores = [r for r in csv.DictReader(f) if r["format"].startswith("NVX")]
    magic = "NVX3" if migrated else "NVX1"
    if len(stores) != 1:
        raise ValueError(f"expected one VXM image in {folder}")
    raw = (icu / stores[0]["file"]).read_bytes()
    if raw[:4] != magic.encode() or raw not in actual.read_bytes():
        raise ValueError(f"wrong or unlinked VXM image in {folder}")
    trace = folder / "runtime.pipeline.csv"
    with trace.open(encoding="utf-8-sig", newline="") as f:
        reads = [r for r in csv.DictReader(f) if r["resource"] == "C2C.HostOutput"]
    usage = measure_trace(folder, None, mxms_per_hemisphere=mxms_per_hemisphere,
                          vxm_slots=24 if migrated else 16,
                          sfu_slots=8 if migrated else 0)
    wall = usage["input_to_output_ready"]
    if not usage["compute_window"]["cycles"] or (not wall["vxm"] and "operation" not in summary):
        raise ValueError(f"missing runtime arithmetic in {folder}")
    diagnostic = sum((int(r["end"])-int(r["start"])) *
                     (int(r["inner_count"])*int(r["outer_count"])-int(r["skip_first"]))
                     for r in reads)
    return dict(isa=magic, inputs=inputs, outputs=list(map(digest, outputs)), summary=summary,
                image_sha256=digest(actual), pipeline=str(trace), icu=str(icu),
                diagnostic_readback=diagnostic, usage=usage), outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--mxms-per-hemisphere", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    paths = []
    for name in args.paths:
        if name == "arithmetic":
            before = {f.name for f in (args.root / "before" / name).iterdir() if f.is_dir()}
            after = {f.name for f in (args.root / "after" / name).iterdir() if f.is_dir()}
            if not before or before != after:
                raise ValueError("inconsistent operator coverage")
            paths.extend(f"arithmetic/{op}" for op in sorted(before))
        else:
            paths.append(name)
    rows = []
    changed = []
    for path in paths:
        before, a = audit(args.root / "before" / path, False, args.mxms_per_hemisphere)
        after, b = audit(args.root / "after" / path, True, args.mxms_per_hemisphere)
        if before["inputs"] != after["inputs"]:
            raise ValueError(f"{path} changed physical input")
        if len(a) != len(b):
            raise ValueError(f"{path} output count changed")
        differences = []
        for x, y in zip(a, b):
            l, r = x.read_bytes(), y.read_bytes()
            if len(l) != len(r) or not l:
                raise ValueError(f"{path} output geometry changed")
            differences.append(sum(i != j for i, j in zip(l, r)))
        if any(differences):
            changed.append(path)
        result = dict(before=before, after=after, byte_differences=differences,
                      cycle_delta=after["usage"]["period_cycles"]-before["usage"]["period_cycles"])
        (args.root / "after" / path / "comparison.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf8")
        print(path, differences, *(case["usage"]["period_cycles"] for case in (before, after)))
        for record in (before, after):
            usage = record["usage"]
            for key in ("input_to_output_ready", "compute_window"):
                window = usage[key]
                rows.append(dict(case=path, isa=record["isa"], window=key,
                                 cycles=window["cycles"], mxm=window["mxm"], vxm=window["vxm"],
                                 alu=window.get("alu"), sfu=window.get("sfu"),
                                 vxm_slot_cycles=window.get("vxm_slot_cycles",
                                     sum(v for k,v in usage["active"].items() if k.startswith("VXM."))),
                                 readback=record["diagnostic_readback"], changed_bytes=sum(differences),
                                 pipeline=record["pipeline"], icu=record["icu"]))
        if any(differences):
            raise ValueError(f"{path} changed output or persistent state")

    if args.csv:
        with args.csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if changed:
        raise ValueError(f"output bytes changed: {changed}")


if __name__ == "__main__":
    main()
