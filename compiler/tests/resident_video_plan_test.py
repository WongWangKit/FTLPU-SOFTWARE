"""Replay existing MAX video boundary Kernels and check their public layout.

Supply the 12- or 1024-token decoder ingress, the 1024-token moments Kernel or the 16-frame decoder output
Kernel, with accessible absolute logical input paths. No checkpoint is copied.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile


def check_decoder_output(graph, plan):
    output, = graph["final_output_sources"]
    assert output["shape"] == [3, 16, 256, 256] and output["dtype"] == "bf16"
    captures = [n for n in graph["nodes"] if "direct_fifo_capture" in n]
    assert all(n["direct_fifo_capture"] for n in captures)
    opens = [n for n in captures if re.search(r"\.open\d+$", n["name"])]
    assert Counter(n["capture_hemisphere"] for n in opens) == {"east": 320, "west": 320}
    assert all(n["source_runs"] == 5 for n in opens)
    rasters = {n["node"] for n in captures if n["name"].endswith(".raster")
               and n["capture_hemisphere"] == "east" and n["source_runs"] == 17}
    assert len(rasters) == 40
    # Each raster row writes both BF16 byte planes. A row may be in a
    # different bank from its neighbours, but cannot alias a live output.
    addresses = set()
    used = set()
    assert len(output["segments"]) == 3 * 16 * 256
    for row, piece in enumerate(output["segments"]):
        assert piece["producer_node"] in rasters
        key = (piece["producer_node"], piece["producer_output"])
        assert key not in used
        used.add(key)
        assert piece["logical_offset"] == row * 256 and piece["elements"] == 256
        assert piece["source_shape"] == [1, 256] and piece["source_offset"] == 0
        assert piece["source_stride"] == 1 and piece["live_until"] == "graph_output"
        layout = piece["layout"]
        assert layout["kind"] == "fp16_pair_planar" and layout["hemisphere"] == "east"
        assert layout["rows"] == 1 and len(layout["slices"]) == 2
        for plane in layout["slices"]:
            loc = (layout["bank"], plane, layout["base_row"])
            assert loc not in addresses
            addresses.add(loc)
    assert len(addresses) == 24576
    assert len(re.findall(r'contract = "read_fifo_west_words"', plan)) == 1472


def invalid_side(plan):
    wrong = plan.replace('contract = "read_fifo_west_words"',
                         'contract = "read_fifo_east_words"', 1)
    assert wrong != plan
    return wrong


def check_output(graph):
    output, = graph["final_output_sources"]
    shape = output["shape"]
    assert output["dtype"] == "bf16"
    expected = []
    if shape == [48, 4, 16, 16]:
        for channel in range(48):
            for width in (320, 320, 320, 64):
                expected.append(([48, width], channel * width, width))
        captures, direct, short = 8, 3, 1
    else:
        assert shape in ([17, 2048], [1029, 2048])
        rows = shape[0] - 5
        for row in range(rows):
            for width in (320,) * 6 + (128,):
                expected.append(([rows, 320], row * 320, width))
        # Four registers and the CLS token keep the padded template stride.
        for row in range(5):
            expected.append(([5, 2240], row * 2240, 2048))
        captures, direct, short = 3 * math.ceil(rows / 320), 2 * (rows // 320), 2
    offset = 0
    assert len(output["segments"]) == len(expected)
    for piece, (storage, start, length) in zip(output["segments"], expected):
        assert piece["logical_offset"] == offset and piece["elements"] == length
        assert piece["source_shape"] == storage and piece["source_offset"] == start
        assert piece["source_dtype"] == "bf16" and piece["source_stride"] == 1
        assert piece["layout"]["kind"] == "fp16_pair_planar"
        offset += length
    assert offset == math.prod(shape)
    return captures, direct, short


def check(compiler, target, kernel, work):
    body, count = re.subn(r'ftlpu.artifact_directory = "[^"]+"',
                          f'ftlpu.artifact_directory = "{work.as_posix()}"',
                          kernel.read_text(encoding="utf-8"))
    assert count == 1
    (work / "kernel.mlir").write_bytes(body.encode("utf-8"))
    cmd = [str(compiler), "--input", "kernel.mlir", "--input-stage", "kernel",
           "--target-config", str(target), "--icu-compression", "raw-macro",
           "--sxm-architecture", "fifo", "--mxm-execution", "ws",
           "--require-resolved-handoffs"]
    subprocess.run(cmd + ["--emit-plan", "--output", "plan.mlir"], cwd=work, check=True)

    def replay(stem, output):
        return subprocess.run(cmd + ["--input-plan", stem + ".mlir",
                                     "--emit-device-tasks", "--verify-icu-issues",
                                     "--device-task-inputs", "inputs.txt",
                                     "--output", output + ".json"], cwd=work,
                              capture_output=True, text=True, errors="replace")

    good = replay("plan", "tasks")
    assert good.returncode == 0, good.stderr[-1000:]
    graph = json.loads((work / "graph_plan.json").read_bytes())
    plan = (work / "plan.mlir").read_text(encoding="utf-8")
    if graph["final_output_sources"][0]["shape"] == [3, 16, 256, 256]:
        check_decoder_output(graph, plan)
        (work / "invalid.mlir").write_text(invalid_side(plan), encoding="utf-8")
        rejected = replay("invalid", "invalid")
        assert rejected.returncode and not (work / "invalid.json").exists()
        assert "FIFO capture requires BF16 source lanes" in rejected.stderr, rejected.stderr[-1000:]
        print(kernel, "decoder output passed")
        return
    captures, direct, short = check_output(graph)
    ports = Counter(re.findall(r'contract = "([^"]+)"', plan))
    assert ports["read_fifo_east_words"] == captures
    assert ports["read_projection_words"] == direct
    assert ports["gather_projection_activation_words"] == short

    # A tail cannot borrow the full-square projection contract.
    bad = plan.replace('contract = "gather_projection_activation_words"',
                       'contract = "read_projection_words"', 1)
    (work / "invalid.mlir").write_text(bad, encoding="utf-8")
    rejected = replay("invalid", "invalid")
    assert rejected.returncode and not (work / "invalid.json").exists()
    assert "invalid saved tile operand" in rejected.stderr, rejected.stderr[-1000:]
    print(kernel, captures, direct, short, "passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile", type=Path, required=True)
    parser.add_argument("--target-config", type=Path, required=True)
    parser.add_argument("--kernel", type=Path, required=True, action="append")
    args = parser.parse_args()
    for kernel in args.kernel:
        with tempfile.TemporaryDirectory(prefix="vpl-") as tmp:
            check(args.compile.resolve(), args.target_config.resolve(), kernel, Path(tmp))


if __name__ == "__main__":
    main()
