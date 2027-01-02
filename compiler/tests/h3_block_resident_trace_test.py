"""Audit a measured S320 six-image chain using the actual MEM command streams.

The linked binding ABI describes intent. Independently align every compute
MEM macro to its execution PC, expand address induction and check the physical
rows actually accessed. Unused mirrors are allowed but must not be clobbered
while live. The main evidence check separately validates the DMA timeline.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np

from h3_block_bindings import bindings, verify_resident_layout, retained_input_layout
from h3_block_evidence import command_rows, emit_intervals, fields, preprogram, records, window
from h3_block_link import STAGES, load, require, sha


OPS = {"MEM_READ_MACRO": "Read", "MEM_WRITE_MACRO": "Write", "MEM_WRITE_TAP_MACRO": "WriteTap"}
LIMIT = 1 << 30
SHAPE = (2, 2, 44, 2048)  # bank, side, slice, row


def collect_trace(folder, timing):
    enabled = np.zeros(timing["ready"], bool)
    enabled[timing["input"]:] = True
    seen = defaultdict(list)
    for event in records(folder / "runtime.pipeline.csv"):
        name = event["resource"]
        if name == "ICU.PageReadyWait":
            for first, last in emit_intervals(event):
                enabled[first:last] = False
        if name.startswith("MEM."):
            _, side, op = name.split(".")
            if op in ("WriteSync", "C2CWrite", "ReadSync", "C2CRead"):
                continue
            require(op in OPS.values(), "unrecognized MEM event")
            data = fields(event["detail"])
            key = int(data["bank"]), "EW".index(side), int(data["slice"]), int(data["pc"])
            require(data["source"] == "runtime", "not a runtime issue")
            seen[key].append((op, data, event))
    require(not timing["page_wait_with_arithmetic"] and int(enabled.sum()) == timing["net"],
            "unaccounted memory stall")
    return np.flatnonzero(enabled), seen


def match(events, cmd, stream, physical, label):
    pieces = []
    for kind, info, event in events:
        require(kind == OPS[cmd] and stream == info["stream"], f"wrong operation or SR {label}")
        t = int(event["start"])
        length = int(event["end"]) - t
        n = int(event["inner_count"])
        require(event["outer_count"] == "1" and event["skip_first"] == "0"
                and event["pattern"] in ("single", "repeat") and (n == 1 or length == 1)
                and n * length == int(info["issues"]), f"irregular issue series {label}")
        step = 1 if n == 1 else int(event["inner_interval"])
        pieces.append(t + step * np.arange(n * length))
    require(pieces and np.array_equal(np.concatenate(pieces), physical), f"MEM cycle mismatch {label}")


def replay_memory(folder, timing):
    first_read = np.full(SHAPE, LIMIT, dtype=np.int32)
    first_write = np.full_like(first_read, LIMIT)
    last_write = np.full_like(first_read, -1)
    preload = np.zeros(SHAPE, bool)
    physical, observed = collect_trace(folder, timing)
    icu = folder / "task0" / "icu"
    counts, issues = Counter(), Counter()
    queues = set()
    for file in sorted(icu.glob("mem_*.icu.csv")):
        name = file.name.removesuffix(".icu.csv")
        side, sl, bank = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)", name).groups()
        q = int(bank), "EW".index(side), int(sl)
        require(q not in queues, "duplicate MEM queue")
        queues.add(q)
        for _, (hdr, word) in preprogram(icu, name):
            count = ((hdr >> 2) & 65535) + 1
            base = word >> 17
            require(hdr >> 88 == 6 and hdr & 3 == 3 and (hdr >> 50) & 16383 == 1
                    and base + count <= 2048, "unexpected MEM preload")
            preload[q][base : base + count] = True
        previous = -1
        for macro in command_rows(icu, name, "execution"):
            detail = fields(macro["details"])
            cmd = macro["opcode"]
            require(cmd in OPS and detail["induction_target"] == "1" and macro["count2"] == "1",
                    f"unhandled instruction {macro}")
            pc = int(detail["command_ordinal"])
            n, groups = int(macro["count0"]), int(macro["count1"])
            start, end = int(macro["start_cycle"]), int(macro["end_cycle"])
            require(0 < n * groups == int(macro["expanded_fu_issues"]) <= timing["net"]
                    and previous < start <= end < timing["net"], f"queue overlap {q} PC {pc}")
            previous = end
            inner = np.arange(n)
            outer = np.arange(groups).reshape((-1, 1))
            times = start + (outer * int(macro["cycle_stride1"]) + inner * int(macro["cycle_stride0"])).ravel()
            require(times[-1] == end and (np.diff(times) > 0).all(), f"bad issue sequence {q}")
            match(observed.pop((*q, pc), ()), cmd, detail["stream"], physical[times], (q, pc))
            rows = int(detail["address_base"]) + (outer * int(detail["induction_stride1"])
                                                  + inner * int(detail["induction_stride0"])).ravel()
            require(rows.min() >= 0 and rows.max() < 2048, "address out of bounds")
            counts[OPS[cmd]] += 1
            issues[OPS[cmd]] += len(rows)
            if cmd == "MEM_READ_MACRO":
                np.minimum.at(first_read[q], rows, times)
            else:
                np.minimum.at(first_write[q], rows, times)
                np.maximum.at(last_write[q], rows, times)
    require(len(queues) == 176 and not observed, "missing MEM issue mapping")
    return first_read, first_write, last_write, preload, dict(macros=counts, issues=issues)


def check_retained_rows(folder, index, skip, rd, wr, last, preload):
    # Recover the destination of each synchronized C2C store. Conventional
    # compute writes have already been expanded by their physical PC.
    page = np.zeros(SHAPE, bool)
    if index == 1:
        icu = folder / "task0" / "icu"
        for file in icu.glob("mem_*.icu.csv"):
            stem = file.name.removesuffix(".icu.csv")
            side, sl, bank = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)", stem).groups()
            q = int(bank), "EW".index(side), int(sl)
            for row in command_rows(icu, stem, "execution_transport"):
                hdr, word = (int(s, 16) for s in row["raw_words"].split(";"))
                base, n = word >> 17, ((hdr >> 2) & 65535) + 1
                require(hdr >> 88 == 6 and hdr & 3 == 3 and (hdr >> 50) & 16383 == 1
                        and base + n <= 2048, "weight WriteSync coverage")
                page[q][base:base+n] = True
        require(page.any(), "missing weight stores")
    for addr in skip:
        require(preload[addr] == (index == 0) and not page[addr], "invalid skip upload or page overlap")
        if index < 2:
            require(last[addr] == -1, f"overwritten retained input {folder.name} {addr}")
        else:
            require(rd[addr] < wr[addr], f"missing retained read {addr}")


def inspect_stage(folder, timing, index, part, history, pending, skip):
    inputs, out = bindings(folder / "task0" / "actual.runtime.ftlpu")
    references, imported = verify_resident_layout(inputs, out, part, history, index)
    rd, wr, last, preload, info = replay_memory(folder, timing)
    if skip and index <= 2:
        check_retained_rows(folder, index, skip, rd, wr, last, preload)
        info.update(retained_input_rows=len(skip))
    previous = set(pending)
    needed = {source for _, source, _, _, _, _ in references}
    require(needed <= previous, "unavailable producer")
    words = set()
    for k in previous:
        addresses = history[k]
        require(words.isdisjoint(addresses), "overlapping live producers")
        words.update(addresses)
        for addr in addresses:
            require(not preload[addr] and (not part["pages"] or not 20 <= addr[2] < 28),
                    f"resident input touched by host or page DMA {addr}")
            if pending[k] > index:
                require(last[addr] == -1, f"deferred output overwritten {k} {addr}")
    for addr in history[index]:
        require(last[addr] != -1, f"missing MEM writer {addr}")
    labels = {addr: (k, *logical) for k in needed for addr, logical in history[k].items()}
    requested = {labels[addr] for addr in imported}
    first = {addr for addr in imported if rd[addr] < wr[addr]}
    consumed = {labels[addr] for addr in first}
    require(requested == consumed, f"{folder.name} unread logical input byte planes "
            f"{len(requested - consumed)}: {next(iter(requested - consumed), None)}")
    require(requested == set(labels.values()), "missing consumer rows")
    info.update(resident_bindings=len(references), imported_physical_rows=len(imported),
                read_before_write=len(first), byte_planes=len(requested),
                read_by_producer={STAGES[k]: sum(addr in first for addr in history[k]) for k in needed},
                protected_rows=sum(len(history[k]) for k in previous if pending[k] > index),
                produced_physical_rows=len(history[index]),
                last_writer=max(int(last[k]) for k in history[index]))
    return info


def audit(run, measured):
    launch = load(run.parent / "launch.json")
    require(launch.get("transport") == "sram" and measured["execution"]["manifest"] == sha(run.parent / "launch.json"),
            "wrong resident launch manifest")
    lifetime = {}
    for i, part in enumerate(launch["parts"]):
        for edge in part["bindings"]:
            lifetime[edge["source"]["package"]] = i
    require(lifetime == {0: 1, 1: 2, 2: 5, 3: 4, 4: 5}, "skip or stage order")
    history, report = {}, {}
    skip = {}
    if "input_reuse" in launch["parts"][2]:
        source, _ = bindings(run / "msa" / "task0" / "actual.runtime.ftlpu")
        dest, _ = bindings(run / "res1" / "task0" / "actual.runtime.ftlpu")
        skip, _ = retained_input_layout(source, dest, launch["parts"][2])
    for i, (name, spec) in enumerate(zip(STAGES, launch["parts"], strict=True)):
        item = measured["packages"][name]
        folder = run / name
        require(name == spec["name"] and sha(folder / "runtime.pipeline.csv") == item["trace"]
                and sha(folder / "task0" / "actual.runtime.ftlpu") == item["runtime_image"],
                f"wrong device evidence {name}")
        pending = {k: end for k, end in lifetime.items() if k < i <= end}
        report[name] = stats = inspect_stage(folder, item["timing"], i, spec, history, pending, skip)
        print(name, "MEM issues", sum(stats["issues"].values()), "resident reads",
              stats["read_before_write"], "protected rows", stats["protected_rows"], flush=True)
    require(sum(s["resident_bindings"] for s in report.values()) == 176
            and sum(s["imported_physical_rows"] for s in report.values()) == 119680
            and sum(s["byte_planes"] for s in report.values()) == 7 * 320 * 17 * 2,
            "incomplete execution")
    return dict(measured=measured["pipeline_sha256"], packages=report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--measured", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = audit(args.run, load(args.measured))
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
