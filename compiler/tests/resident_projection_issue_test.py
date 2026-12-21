"""Check H3 S320 W2 projection bands against a single MAX FIFO CModel run.

Pass the resident_projection_tail_test output as --case. The runtime directory
(or ZIP) contains task0.ftlpu, runtime.pipeline.csv, output0.bin and the
task0/runtime_icu_programs export from that same --package invocation.
"""
import argparse
import bisect
import csv
import json
from pathlib import Path
import re
import zipfile

from resident_projection_tail_test import check_projection_bands


def records(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(line for line in stream if not line.startswith("#"))


def intervals(row):
    assert row["skip_first"] == "0"
    for j in range(int(row["outer_count"])):
        for i in range(int(row["inner_count"])):
            shift = i * int(row["inner_interval"]) + j * int(row["outer_interval"])
            yield int(row["start"]) + shift, int(row["end"]) + shift


def observed(path):
    calls, waits, mxm, vxm, mem = [], [], [], [], {}
    for row in records(path):
        resource = row["resource"]
        if resource == "Session.Invocation":
            calls.extend(intervals(row))
        elif resource == "ICU.PageReadyWait":
            waits.extend(intervals(row))
        elif resource == "VXM.Command":
            vxm.extend(start for start, _ in intervals(row))
        elif resource.startswith("MXM.") and resource.endswith(".Compute"):
            unit = ("E0", "E1", "W0", "W1").index(resource.split(".")[1])
            mxm.extend((unit, start, end) for start, end in intervals(row))
        elif match := re.fullmatch(r"MEM\.([EW])\.(Read|Write|WriteTap)", resource):
            detail = dict(re.findall(r"(\w+)=(\w+)", row["detail"]))
            key = match[1], int(detail["slice"]), int(detail["bank"]), int(detail["pc"])
            assert key not in mem and detail["source"] == "runtime"
            assert row["outer_count"] == "1" and row["skip_first"] == "0"
            start = int(row["start"])
            count, width = int(row["inner_count"]), int(row["end"]) - start
            assert count * width == int(detail["issues"]) and min(count, width) == 1
            step = int(row["inner_interval"]) if count > 1 else 1
            mem[key] = match[2], detail["stream"], start, count * width, step

    # A PageReadyWait freezes the logical ICU clock for this whole invocation.
    (begin, end), = calls
    stops, offsets = [], [begin]
    for lo, hi in sorted(waits):
        assert begin <= lo < hi <= end
        logical = lo - offsets[-1]
        assert not stops or stops[-1] < logical
        stops.append(logical)
        offsets.append(offsets[-1] + hi - lo)

    def stamp(cycle):
        return cycle + offsets[bisect.bisect_right(stops, cycle)]

    return stamp, sorted(mxm), sorted(vxm), mem


def memory_ops(programs, stamp, observed_mem, start):
    # The CSV index can include pre-execution transfers. Match the actual PC
    # against the execution command ordinal on its own slice and bank.
    first = stamp(start)
    pending = {key: value for key, value in observed_mem.items() if value[2] >= first}
    for path in programs.iterdir():
        match = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)\.icu\.csv", path.name)
        if not match:
            continue
        side, plane, bank = match[1], int(match[2]), int(match[3])
        for row in records(path):
            if row["phase"] != "execution" or not row["opcode"].endswith("_MACRO"):
                continue
            cycle = int(row["start_cycle"])
            if cycle < start:
                assert int(row["end_cycle"]) < start
                continue
            fields = dict(re.findall(r"(\w+)=(-?\w+)", row["details"]))
            sr = fields["stream"]
            kind = {"MEM_READ_MACRO": "Read", "MEM_WRITE_MACRO": "Write"}[row["opcode"]]
            count, step = int(row["count0"]), int(row["cycle_stride0"])
            assert row["count1"] == row["count2"] == "1"
            last = cycle + (count - 1) * step
            assert last == int(row["end_cycle"]) and stamp(last) == stamp(cycle) + last - cycle
            key = side, plane, bank, int(fields["command_ordinal"])
            observed_op = pending.pop(key, None)
            expected = kind, sr, stamp(cycle), count, step
            assert observed_op == expected, (key, observed_op, expected)
            yield dict(hemisphere="EW".index(side), bank=bank, slice=plane, cycle=cycle,
                       address=int(fields["address_base"]), address_stride=int(fields["induction_stride0"]),
                       repeat_count=count, repeat_interval=step, read=kind == "Read", tap=False,
                       packed_stream="EW".index(sr[0]) * 32 + int(sr[1:]))
    assert not pending, list(pending)[:5]


def verify_rows(pairs, ops, stamp, drains):
    # A matching base address is insufficient if another write intervenes.
    written = {}
    for op in ops:
        if op["read"]:
            continue
        key = op["hemisphere"], op["slice"], op["bank"]
        for i in range(op["repeat_count"]):
            address = key + (op["address"] + i * op["address_stride"],)
            written.setdefault(address, []).append(op["cycle"] + i * op["repeat_interval"])
    phases = set()
    for put, take, compute, pair, quarter, launch in pairs:
        plane = put["slice"]
        side, byte = put["hemisphere"], put["packed_stream"] - 44
        assert (2 * side + pair, compute) in drains, (side, pair, compute)
        for i in range(80):
            write, read = put["cycle"] + i, take["cycle"] + 6 * i
            address = side, plane, put["bank"], put["address"] + i
            latest = max(t for t in written[address] if t <= read)
            assert latest == write, (address, write, latest, read)
            source = stamp(write) + plane // 4
            assert source == stamp(compute) + 106 + 80 * quarter + i
            assert stamp(read) + plane // 4 == stamp(launch) + 35 + byte // 2 + 6 * i
            phases.add((side, byte, source))
    assert len(phases) == len(pairs) * 80 == 81920


def check(case, runtime, reference):
    assert (case / "task0.ftlpu").read_bytes() == (runtime / "task0.ftlpu").read_bytes()
    output = (runtime / "output0.bin").read_bytes()
    gold = reference.read_bytes()
    assert len(gold) == 2 * len(output) == 320 * 5376 * 4
    assert gold[::4] == gold[1::4] == bytes(len(gold) // 4)
    assert output[::2] == gold[2::4] and output[1::2] == gold[3::4]

    graph = json.loads((case / "graph_plan.json").read_bytes())
    start = min(graph["nodes"][a["live_start"]]["nominal_start"]
                for a in graph["memory_resource_allocations"] if a["name"].endswith(":-760"))
    stamp, observed_mxm, observed_vxm, mem = observed(runtime / "runtime.pipeline.csv")
    programs = runtime / "task0" / "runtime_icu_programs"
    ops = list(memory_ops(programs, stamp, mem, start))
    compute, drains = [], set()
    for row in records(programs / "native_mxm_runs.csv"):
        if row["stream"] == "compute":
            assert row["interval"] == "1"
            first = int(row["start"])
            compute.append((int(row["unit"]), first, first + int(row["count"])))
        elif row["backend_op"] == "AccOut" and int(row["start"]) >= start:
            assert (row["result_stream"], row["count"], row["interval"]) == ("44", "320", "1")
            # MAX AccOut consumes the compute run launched 87 cycles earlier.
            drains.add((int(row["unit"]), int(row["start"]) - 87))
    assert drains <= {(unit, a) for unit, a, b in compute if b - a == 320}
    assert all(stamp(b - 1) - stamp(a) == b - a - 1 for _, a, b in compute)
    assert sorted((u, stamp(a), stamp(a) + b - a) for u, a, b in compute) == observed_mxm
    frames = list(records(programs / "vxm_program.csv"))
    assert len(frames) == 531
    assert [stamp(int(r["accept_cycle"])) for r in frames] == observed_vxm
    adds = {int(r["accept_cycle"]) for r in frames
            if (r["global"], r["active_mask"], r["repeat"]) == ("614", "255", "80")
            and r["interval"] == "1" and r["immediate_mask"] == "0"
            and [int(r[f"Q{i}"]) for i in range(8)] == [1, 0] * 4}
    pairs = check_projection_bands(graph, ops, adds, [(a, b) for _, a, b in compute])
    verify_rows(pairs, ops, stamp, drains)
    print(f"Verified {len(pairs)} W2 write/read pairs and {len(output) // 2} BF16 outputs")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("This regression requires Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--native-reference", type=Path, required=True, help="Native-order FP32 file of BF16 results")
    args = parser.parse_args()
    if args.runtime.is_dir():
        check(args.case, args.runtime, args.native_reference)
    else:
        with zipfile.ZipFile(args.runtime) as archive:
            check(args.case, zipfile.Path(archive), args.native_reference)
