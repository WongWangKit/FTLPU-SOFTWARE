"""Verify the MAX FIFO -> NVX2 RMS route using an actual linked ICU export.

Run on an isolated norm case or on one resident modulation stage. Negative
cases modify decoded fields in memory only. The recorded evidence is immutable.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

import h3_block_evidence as ev
from h3_block_link import require, sha


def audit(directory, width):
    icu = directory / "task0/icu"
    frames = list(ev.records(icu / "vxm_program.csv"))
    parts = defaultdict(list)
    for column in ev.records(icu / "vxm_columns.csv"):
        parts[int(column["pc"])].append(column)
    inverse, = [pc for pc, ops in parts.items() if any(op["operation"] == "Rsqrt" for op in ops)]
    timing, signals = ev.window(directory)
    require([int(cmd["accept_cycle"]) for cmd in frames] == np.flatnonzero(signals["VXM.Command"]).tolist(),
            "runtime command phase")
    result = ev.check_rms_program(icu, frames, parts, inverse + 1, signals, width)
    require(result["forwarded_words"] == (width + ev.N - 1) // ev.N, "no forwarding")
    original = ev.command_rows

    def reject(name, mutation, expected):
        def changed(root, file, phase):
            for row in original(root, file, phase):
                edited = mutation(file, row)
                if edited:
                    yield edited
        with patch.object(ev, "command_rows", changed):
            try:
                ev.check_rms_program(icu, frames, parts, inverse + 1, signals, width)
            except ValueError as err:
                if expected not in str(err):
                    raise
                rejected[name] = str(err)
                return
        raise AssertionError("invalid route accepted: " + name)

    rejected = {}
    fifo = next(original(icu, "sxm_transpose_E", "execution"))
    ingress = ev.fields(fifo["details"])
    low = int(ingress["source_stream_base"])
    start = int(fifo["start_cycle"])

    def damaged_feed(action):
        def mutate(file, row):
            if file.startswith("mem_E_") and row["opcode"] == "MEM_READ_MACRO":
                sl = int(file.split("_slice")[1].split("_")[0])
                if (int(row["start_cycle"]) + 12 - sl // 4 == start
                        and ev.fields(row["details"])["stream"] == f"E{low + 1}"):
                    return action(row)
            return row
        return mutate

    def wrong_address(row):
        address = ev.fields(row["details"])["address_base"]
        return dict(row, details=row["details"].replace(
            f"address_base={address} ", f"address_base={int(address)+1} "))

    def wrong_port(file, row):
        if file == "sxm_transpose_E" and row == fifo:
            port = int(ingress["destination_stream_base"])
            return dict(row, details=row["details"].replace(
                f"destination_stream_base={port}", f"destination_stream_base={port ^ 2}"))
        return row

    def early(row):
        return dict(row, start_cycle=str(int(row["start_cycle"]) - 1),
                    end_cycle=str(int(row["end_cycle"]) - 1))

    reject("port", wrong_port, "unmatched FIFO-to-square route")
    reject("missing_plane", damaged_feed(lambda _: None), "missing or repeated RMS byte plane")
    reject("wrong_row", damaged_feed(wrong_address), "mismatched RMS planar source")
    reject("early_plane", damaged_feed(early), "missing or repeated RMS byte plane")
    return dict(width=width, frames=len(frames), linked=sha(directory / "task0/actual.runtime.ftlpu"),
                pipeline=sha(directory / "runtime.pipeline.csv"), columns=sha(icu / "vxm_columns.csv"),
                verified=result, rejected=rejected, timing=timing)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("expected actual_output_directory width check.json")
    item = audit(Path(sys.argv[1]), int(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(item, indent=2) + "\n", encoding="utf-8")
    print(item["width"], item["frames"], item["verified"]["forwarded_words"], len(item["rejected"]))
