"""Read-only MEM audit of a single H3 S320 MAX FFN invocation with page HOLD.

Pass device (containing runtime.pipeline.csv and task0/runtime_icu_programs),
static-icu, and np.flatnonzero(net) to audit_mem. The command line derives
the enabled clock map independently from Session.Invocation and ComputeFrozen.
Runtime Read/Write/WriteTap events expose a queue PC and stream, not a row.
Addresses and strides are checked between static and linked program exports.
Paged writes expose a transport interval, not individual SRAM write pulses.
"""
from collections import Counter, defaultdict
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np


OPS = {"MEM_READ_MACRO": "Read", "MEM_WRITE_MACRO": "Write",
       "MEM_WRITE_TAP_MACRO": "WriteTap"}
PRE = "pre_execution"
PAGE = "execution_transport"
QUEUES = {f"mem_{s}_slice{i:02d}_bank{b}.icu.csv": (s, i, b)
          for s in "EW" for i in range(44) for b in range(2)}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(line for line in source if not line.startswith("#"))


def _fields(text):
    return dict(re.findall(r"(\w+)=(\S+)", text))


def _ranges(r):
    a, b, n, di, m, dj, skip = (int(r[k]) for k in
        "start end inner_count inner_interval outer_count outer_interval skip_first".split())
    _check(0 <= a < b and n > 0 and m > 0 and 0 <= skip <= n,
           f"invalid runtime range {r}")
    for j in range(m):
        for i in range(skip if j == 0 else 0, n):
            yield a + i*di + j*dj, b + i*di + j*dj


def _static_check(static, linked, commands):
    reference = list(_rows(static))
    _check(len(reference) == len(commands), f"{static.name} command count")
    for i, (before, after) in enumerate(zip(reference, commands)):
        # The display index includes the pre-execution uploads in the linked file.
        _check({k: v for k, v in before.items() if k != "instruction"} ==
               {k: v for k, v in after.items() if k != "instruction"},
               f"{static.name} static vs linked command {i}")
    if commands:
        binary = static.with_suffix(".csv.imem.bin").read_bytes()
        _check(binary and binary == linked.with_suffix(".csv.imem.bin").read_bytes(),
               f"{static.name} changed compute iMEM")


def _programs(linked, static):
    for root in (linked, static):
        _check({p.name for p in root.glob("mem_*.icu.csv")} == QUEUES.keys(),
               f"{root} expected both hemispheres, 44 slices and two banks")
    commands, syncs = {}, {}
    for name, queue in QUEUES.items():
        program = []
        for r in _rows(linked / name):
            phase, op = r["phase"], r["opcode"]
            f = _fields(r["details"])
            n = int(r["expanded_fu_issues"])
            if phase == "execution":
                pc = int(f["command_ordinal"])
                key = (*queue, pc)
                _check(op in OPS and pc == len(program), f"bad execution PC {key}")
                start, step, end = (int(r[k]) for k in ("start_cycle", "cycle_stride0", "end_cycle"))
                _check(int(r["count0"]) == n > 0 and r["count1"] == r["count2"] == "1"
                       and step > 0 and start >= 0 and start+(n-1)*step == end
                       and f["induction_target"] == "1", f"unrecognized MEM train {key}")
                stride = int(f["induction_stride0"])
                _check(stride in (0, 1) and 0 <= int(f["address_base"]) < 2048-(n-1)*stride,
                       f"out-of-bank MEM access {key}")
                commands[key] = OPS[op], f["stream"], start, step, n
                program.append(r)
            else:
                _check(phase in (PRE, PAGE) and op == "MEM_WRITE_SYNC" and
                       int(f["count"]) == n > 0, f"unexpected transport instruction {name}")
                if phase == PAGE:
                    _check(f["cycle_domain"] == "transport_local" and
                           f["common_barrier_controlled"] == "1", "uncontrolled weight DMA")
                key = phase, queue[0], int(f["synchronization_tag"])
                _check(key not in syncs, f"duplicate MEM sync {key}")
                syncs[key] = queue[1], queue[2], f["stream"], n, int(r["pc_word"])
        _static_check(static / name, linked / name, program)
    _check(commands, "empty compute program")
    return commands, syncs


def _receive(linked, syncs):
    """Pair MEM synchronization tags with actual RX instructions in each phase."""
    rx, dma, uploads, paged_bytes = Counter(), Counter(), Counter(), Counter()
    pending = syncs.copy()
    for side in "EW":
        for r in _rows(linked / f"c2c_rx_{side}.icu.csv"):
            if r["opcode"] == "SYNC_LAUNCH":
                continue
            _check(r["opcode"] == "RECEIVE" and r["phase"] in (PRE, "execution"),
                   "unexpected RX instruction")
            phase = PRE if r["phase"] == PRE else PAGE
            f = _fields(r["details"])
            key = phase, side, int(f["synchronization_tag"])
            _check(key in pending, f"unmatched RX tag {key}")
            sl, bank, stream, n, pc = pending.pop(key)
            _check(stream == f["fabric_stream"] and n == int(f["vectors"]),
                   f"RX stream or size mismatch {key}")
            lane = int(f["lane"])
            rx[phase, side, int(r["pc_word"]), lane, sl, bank] += 1
            dma[phase, side, lane, n] += 1
            if phase == PRE:
                uploads[side, sl, bank, stream, pc] += n
            else:
                paged_bytes[side, bank] += n * 320
    _check(not pending, "MEM sync without receive")
    return rx, dma, uploads, paged_bytes


def _check_counts(expected, found, label):
    if expected != found:
        sample = next(iter((expected - found) or (found - expected)))
        raise ValueError(f"{label} {sample}: expected {expected[sample]}, observed {found[sample]}")


def _trace(path, commands):
    intervals, invocation, frozen, waiting = defaultdict(list), [], [], []
    transport = []
    rx, dma, uploads, paged_bytes = Counter(), Counter(), Counter(), Counter()
    prefetch, write_windows = Counter(), Counter()
    for row in _rows(path):
        resource = row["resource"]
        if resource in ("Session.Invocation", "ICU.ComputeFrozen", "ICU.PageReadyWait"):
            dest = {"Session.Invocation": invocation, "ICU.ComputeFrozen": frozen,
                    "ICU.PageReadyWait": waiting}[resource]
            dest.extend(_ranges(row))
            continue
        if not resource.startswith(("MEM.", "C2C.E.", "C2C.W.")):
            continue
        domain, side, op = resource.split(".")
        f = _fields(row["detail"])
        if domain == "MEM" and op in OPS.values():
            key = side, int(f["slice"]), int(f["bank"]), int(f["pc"])
            _check(key in commands and commands[key][:2] == (op, f["stream"]),
                   f"unexpected MEM issue {key} {op} {f['stream']}")
            intervals[key].extend(_ranges(row))
        else:
            # Session.Invocation may occur after same-cycle RX events in the CSV.
            transport.append((domain, side, op, f, list(_ranges(row))))
    _check(len(invocation) == 1, "expected one invocation")
    begin, end = invocation[0]
    enabled = np.ones(end - begin, dtype=bool)
    for ranges, label in ((frozen, "ComputeFrozen"), (waiting, "PageReadyWait")):
        mask = np.zeros_like(enabled)
        for a, b in ranges:
            _check(begin <= a < b <= end, f"{label} outside invocation")
            mask[a-begin:b-begin] = True
        if label == "ComputeFrozen":
            enabled &= ~mask
        else:
            _check(np.array_equal(mask, ~enabled), "HOLD and wait disagree")
    for domain, side, op, f, ranges in transport:
        for a, b in ranges:
            phase = PRE if b <= begin else PAGE
            _check(phase == PRE or begin <= a < b <= end, f"bad {op} phase")
            if domain == "MEM" and op == "WriteSync":
                _check(phase == PRE, "unexpected compute-time WriteSync")
                uploads[side, int(f["slice"]), int(f["bank"]), f["stream"], int(f["pc"])] += b-a
            elif domain == "C2C" and op == "RX":
                _check(b == a+1, "invalid RX launch")
                rx[phase, side, int(f["pc"]), int(f["stream"]),
                   int(f["target_slice"]), int(f["bank"])] += 1
            elif domain == "C2C" and op == "DMA":
                _check(b == a+1, "invalid DMA launch")
                dma[phase, side, int(f["stream"]), int(f["vectors"])] += 1
            elif phase == PAGE and domain == "C2C" and op == "Prefetch":
                bank = int(f["bank"])
                prefetch[side, bank, int(f["page"]), a, b] += 1
                paged_bytes[side, bank] += int(f["bytes"])
            elif phase == PAGE and domain == "MEM" and op == "C2CWrite":
                write_windows[side, int(f["bank"]), int(f["page"]), a, b] += 1
            else:
                raise ValueError(f"unexpected {domain}.{side}.{op} in {phase}")
    _check_counts(prefetch, write_windows, "prefetch vs C2CWrite interval")
    return intervals, np.flatnonzero(enabled) + begin, (rx, dma, uploads, paged_bytes)


def _audit(device, static_icu, ticks=None):
    linked = device / "task0/runtime_icu_programs"
    commands, syncs = _programs(linked, static_icu)
    _check({k[0] for k in syncs} == {PRE, PAGE}, "expected uploads and weight-page transfers")
    expected = _receive(linked, syncs)
    seen, enabled, observed = _trace(device / "runtime.pipeline.csv", commands)
    if ticks is not None:
        _check(np.array_equal(ticks, enabled), "provided enabled ticks disagree with observed HOLD")
    for label, want, got in zip(("RX PC", "DMA", "input write", "page bytes"), expected, observed):
        _check_counts(want, got, label)
    macros, vectors = Counter(), Counter()
    crossing = 0
    for key, (op, stream, start, step, count) in commands.items():
        edges = enabled[start:start + step*count:step]
        _check(len(edges) == count, f"{key} extends past enabled window")
        offset = 0
        for a, b in sorted(seen[key]):
            n = b-a
            # A strictly increasing integer tick map with n edges in an n-cycle
            # interval covers every cycle exactly once when both ends match.
            _check(offset+n <= count and int(edges[offset]) == a and int(edges[offset+n-1]) == b-1,
                   f"{key} {op} {stream}: unexpected physical issue [{a},{b}) at index {offset}")
            offset += n
        _check(offset == count, f"{key} {op} {stream}: expected {count} issues, got {offset}")
        crossing += int(edges[-1]-edges[0] > (count-1)*step)
        macros[op] += 1
        vectors[op] += count
    report = dict(queues=len(QUEUES), active_queues=len({k[:3] for k in commands}),
                  compute_macros=len(commands), compute_vectors=sum(vectors.values()),
                  macros=dict(macros), vectors=dict(vectors), macros_spanning_hold=crossing)
    for phase in (PRE, PAGE):
        sizes = [n for (p, _, _), (_, _, _, n, _) in syncs.items() if p == phase]
        report[phase] = dict(syncs=len(sizes), vectors=sum(sizes), bytes=sum(sizes)*320)
    return report


def audit_mem(device: Path, static_icu: Path, ticks: np.ndarray) -> dict:
    """Check all compute MEM macros and transports against the supplied physical ticks."""
    _check(isinstance(ticks, np.ndarray) and ticks.ndim == 1 and ticks.dtype.kind in "iu",
           "expected a one-dimensional integer tick array")
    return _audit(device, static_icu, ticks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", type=Path)
    parser.add_argument("static_icu", type=Path)
    args = parser.parse_args()
    print(json.dumps(_audit(args.device, args.static_icu), indent=2))
