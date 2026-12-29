"""Exercise distributed LPU32 prefetch via public MatMul and FFN lowering."""
import argparse
import os
from pathlib import Path
import sys

from native_ffn_device_test import check_paged
from native_projection_device_test import run_case

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from analyze_runtime_pipeline import duration, intersect, merge, read_csv, windows


def check(trace, launches, cold=False, paired=False):
    prefetch, compute, writes, streams = [], [], [], set()
    for row in read_csv(trace):
        name = row["resource"]
        if name == "C2C.W.Prefetch":
            prefetch.extend((a, b, row["detail"]) for a, b in windows(row))
        elif name.startswith("MXM.") and name.endswith(".Compute"):
            compute.extend(windows(row))
        elif name == "MEM.W.WriteSync":
            writes.extend(windows(row))
        elif name == "C2C.W.DMA":
            streams.add(row["detail"].split()[0])
    prefetch.sort()
    linked = [(a, b) for a, b, desc in prefetch if "phase=block_lookahead" in desc]
    assert len(linked) == launches and len(streams) >= 4, prefetch
    if paired:
        assert any("bindings=1+2 " in desc and "phase=block_lookahead" in desc
                   for _, _, desc in prefetch)
    compute = merge(compute)
    live = intersect(intersect(merge(linked), merge(writes)), compute)
    assert duration(live) > 0, "no simultaneous MXM Compute and DMA writes"
    if cold:
        assert linked[0][0] <= compute[0][0] < linked[0][1], "cold fragment never overlaps"
    print(trace, "linked batches", launches, "MXM/WriteSync cycles", duration(live), flush=True)


def main():
    parser = argparse.ArgumentParser()
    for key in ("compile", "runner", "opt", "target-config", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    os.environ["FTLPU_VERIFY_EXECUTABLE_WEIGHTS"] = "1"
    for name, k, n, form, pages in [
        ("ragged", 1024, 265, "matmul", 2),
        ("cold", 1024, 1024, "matmul", 5),
        ("split-k", 8224, 65, "transpose", 5),
    ]:
        work = args.out / name
        work.mkdir(parents=True, exist_ok=True)
        trace = work / "pipeline.csv"
        run_case(args, work, 1, k, n, form, "bf16" if form == "transpose" else "f32",
                 bank=int(pages > 2), scale=0.125, pages=pages, trace=trace)
        check(trace, pages - 1, cold=pages > 2)
    work = args.out / "ffn"
    work.mkdir(parents=True, exist_ok=True)
    spec = (1, 288, 960, 289, "i8", "f32", "f32", (0.03125, 0.0625, 0.125))
    trace = work / "pipeline.csv"
    check_paged(args, work, spec, "fused", 1, 4, 6, trace=trace)
    check(trace, 2, paired=True)


if __name__ == "__main__":
    main()
