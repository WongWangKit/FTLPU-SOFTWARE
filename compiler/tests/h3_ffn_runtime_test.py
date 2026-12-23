"""Check paired H3 S320 FFN MAX FIFO runs using actual linked ICU exports.

Both directories contain device-audit.json and either actual/ or
runtime-evidence.zip. Never infer a device result from a static schedule.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def compute_runs(program):
    runs = []
    for row in program:
        if row["stream"] != "compute":
            continue
        check(int(row["interval"]) == 1,
              "non-unit MXM compute interval requires new phase analysis")
        runs.append((int(row["start"]), int(row["unit"]), int(row["count"])))
    return sorted(runs)


def metrics(path, golden):
    record = json.loads((path / "device-audit.json").read_bytes())
    invocation, = record["timing"]["invocations"]
    begin, end = invocation
    hw = record["utilization"]
    check(hw["mxm_count"] == 4 and hw["vxm_control_slots"] == 16
          and hw["macs_per_mxm_cycle"] == 320**2, "expected LPU MAX")
    check(record["runtime"]["host_operations"] == "0", "host operations")
    check(record["logical_macs_by_op"] == {
        "ffn.w1": 320 * 5376 * 28672, "ffn.w2": 320 * 14336 * 5376,
    }, "unexpected FFN geometry")
    native = record["reference"]["reference"]["native_order_w8"]
    check(native["sha256"] == digest(golden), "reference metadata mismatch")
    names = ["output0.bin", "runtime.pipeline.csv"]
    icu = "task0/runtime_icu_programs/"
    names.extend(icu + name for name in ("native_mxm_runs.csv", "vxm_program.csv"))
    archive = path / "runtime-evidence.zip"
    if archive.is_file():
        with zipfile.ZipFile(archive) as z:
            raw = {name: z.read(name) for name in names}
    else:
        raw = {name: (path / "actual" / name).read_bytes() for name in names}
    output = raw["output0.bin"]
    check(record["outputs"] == [digest(output)], "device output hash")
    values = np.frombuffer(output, dtype="<u2").astype("<u4") << 16
    check(values.size == 320 * 5376 and
          np.array_equal(values, np.frombuffer(golden, dtype="<u4")), "BF16 mismatch")
    check(digest(raw["runtime.pipeline.csv"]) == record["pipeline"], "trace hash")

    def rows(name):
        return csv.DictReader(io.StringIO(raw[name].decode("utf-8-sig")))

    mxm = [f"MXM.{unit}.Compute" for unit in ("E0", "E1", "W0", "W1")]
    vxm = [f"VXM.C{i}" for i in range(16)]
    active = {k: np.zeros(end, dtype=bool) for k in mxm + vxm +
              ["ICU.PageReadyWait", "VXM.Command"]}
    ingress, diagnostic = begin, 0
    for row in rows("runtime.pipeline.csv"):
        name = row["resource"]
        if name not in active and name not in ("C2C.HostInput", "C2C.HostOutput"):
            continue
        start, stop, n, di, m, dj, skip = (int(row[k]) for k in
            "start end inner_count inner_interval outer_count outer_interval skip_first".split())
        if name == "C2C.HostInput":
            ingress = min(ingress, start)
        elif name == "C2C.HostOutput":
            check(start >= end, "early diagnostic read")
            diagnostic += (stop - start) * (n * m - skip)
        else:
            for j in range(m):
                for i in range(skip if j == 0 else 0, n):
                    offset = i * di + j * dj
                    active[name][start + offset:stop + offset] = True
    matrix = sum(active[k].astype("i2") for k in mxm)
    vector = sum(active[k].astype("i2") for k in vxm)
    wall = np.arange(end) >= ingress
    net = (np.arange(end) >= begin) & ~(
        active["ICU.PageReadyWait"] & (matrix == 0) & (vector == 0))
    runs = compute_runs(rows(icu + "native_mxm_runs.csv"))
    check(len(runs) == 2295 and all(n == 320 for _, _, n in runs),
          "different W8 tiling requires a new phase analysis")
    issued = np.zeros((4, net.sum()), dtype="i2")
    for start, unit, count in runs:
        issued[unit, start:start + count] += 1
    for unit, name in enumerate(mxm):
        check(np.array_equal(issued[unit], active[name][net]), "MXM trace mismatch")
    commands = [int(r["accept_cycle"]) for r in rows(icu + "vxm_program.csv")]
    check(np.array_equal(commands, np.flatnonzero(active["VXM.Command"][net])),
          "VXM trace mismatch")
    last_w1 = max(s + n for s, _, n in runs[:90 * 17])
    first_w2 = runs[90 * 17][0]
    check(last_w1 <= first_w2, "overlapping projections require new phase boundaries")
    result = dict(ingress=begin - ingress, diagnostic=diagnostic, output=digest(output),
                  initial_projection_end=last_w1, second_projection_start=first_w2,
                  between_projections=first_w2 - last_w1, commands=len(commands),
                  compute_runs=len(runs), pure_wait=int(end - begin - net.sum()),
                  pipeline=record["pipeline"], mxm_sha256=digest(raw[names[2]]),
                  vxm_sha256=digest(raw[names[3]]))
    result["overlap"] = int(np.count_nonzero((matrix > 0) & (vector > 0) & net))
    for window, span in (("input_to_output_ready", wall), ("compute_window", net)):
        clocks = int(span.sum())
        stats = dict(cycles=clocks, mxm_slot_cycles=int(matrix[span].sum()),
                     vxm_slot_cycles=int(vector[span].sum()))
        stats.update(mxm=stats["mxm_slot_cycles"] / (4 * clocks),
                     vxm=stats["vxm_slot_cycles"] / (16 * clocks),
                     effective_mac=sum(record["logical_macs_by_op"].values()) /
                     (4 * 320**2 * clocks))
        for key, value in stats.items():
            if window == "input_to_output_ready" and key.endswith("_slot_cycles"):
                continue  # Older manifests record gross rates only.
            check(abs(hw[window][key] - value) < 1e-10, f"{window}.{key} mismatch")
        result[window] = stats
    return record, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("baseline", "candidate", "reference", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    args = parser.parse_args()
    golden = args.reference.read_bytes()
    base, before = metrics(args.baseline, golden)
    candidate, after = metrics(args.candidate, golden)
    for key in ("runner", "target", "exporter", "inputs", "outputs", "persistent_state"):
        check(base[key] == candidate[key], "incompatible runs for " + key)
    savings = {k: before[k]["cycles"] - after[k]["cycles"]
               for k in ("input_to_output_ready", "compute_window")}
    report = dict(baseline=before, candidate=after, saved_cycles=savings)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(savings)
    check(min(savings.values()) >= 0, "FFN performance regression")


if __name__ == "__main__":
    main()
