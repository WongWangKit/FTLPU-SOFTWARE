"""Run one or two S320 output pairs with all native W1 reduction pages."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def bf16(value):
    u = np.ascontiguousarray(value, dtype="<f4").view("<u4")
    return ((u + 32767 + ((u >> 16) & 1)) & np.uint32(0xffff0000)).view("<f4")


def prepare(cache, out, columns=1280):
    xfile = cache / "ffn.input.bf16"
    codes = np.memmap(cache / "ffn.w1.weight.i8", "i1", "r", shape=(5376, 28672))[:, :columns]
    weights = out / "w.i8"
    codes.tofile(weights)
    op = next(line for line in (cache / "kernel.mlir").read_text().splitlines()
              if '"ftlpu.kernel.matmul"' in line and 'ftlpu.logical_name = "ffn.w1"' in line)
    attr = re.search(r"rhs_block_scales = array<f32:\s*([^>]+)>", op)
    # Prefixes end at a tile boundary, preserving the original scale grid.
    tiles = columns // 320
    scales = attr[1].split(",")[:tiles * 17]
    op = op[:attr.start(1)] + ",".join(scales) + op[attr.end(1):]
    op = op.replace("n = 28672 :", f"n = {columns} :").replace("x28672x", f"x{columns}x")
    paths = json.dumps([xfile.as_posix(), weights.as_posix()])
    (out / "kernel.mlir").write_text(
        'module {\n func.func @decoder_layer(%arg0: tensor<320x5376xbf16>, '
        f'%arg1: tensor<5376x{columns}xi8>) -> tensor<320x{columns}xf32> attributes {{'
        f'ftlpu.logical_inputs = {paths}' + '} {\n' + op +
        f'\n return %0 : tensor<320x{columns}xf32>\n }}\n}}\n')
    return codes, np.array(scales, dtype="<f4").reshape(tiles, 17)


def reference(cache, codes, scales):
    sys.path.insert(0, str(ROOT / "compiler/tools"))
    from native_mxm_reference import ordered_native_gemm
    bits = np.fromfile(cache / "ffn.input.bf16", "<u2").reshape(320, 5376)
    x = (bits.astype("<u4") << 16).view("<f4")
    weights = np.empty(codes.shape, dtype="<f4")
    for tile, k in enumerate(range(0, x.shape[1], 320)):
        stop = min(k + 320, x.shape[1])
        weights[k:stop] = bf16(codes[k:stop] * np.repeat(bf16(scales[:, tile]), 320))
    return ordered_native_gemm(x, weights, 320, 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="integrated official block-0 FFN fixture")
    parser.add_argument("out", type=Path)
    parser.add_argument("--columns", type=int, choices=(640, 1280), default=1280)
    parser.add_argument("--expect-overlap", choices=("yes", "no"),
                        help="Check same-unit next-K dequant against runtime Compute")
    parser.add_argument("--expect-group-prefetch", action="store_true",
                        help="Require Compute on unit 0 to overlap Dequant on unit 1 on both sides")
    parser.add_argument("--expect-parallel-compute", action="store_true",
                        help="Require all four MXMs on each non-final K block")
    parser.add_argument("--build", type=Path, default=ROOT / "build-max")
    parser.add_argument("--target", type=Path, default=ROOT /
                        "results/minimax_h3_fl2va_lpu_max/public_lowering/attention_ffn/ftlpu-max.json")
    args = parser.parse_args()
    if (args.expect_group_prefetch or args.expect_parallel_compute) and args.columns != 1280:
        parser.error("cross-unit overlap requires --columns 1280")
    cache, out, build = args.cache.resolve(), args.out.resolve(), args.build.resolve()
    out.mkdir(parents=True, exist_ok=True)
    codes, scales = prepare(cache, out, args.columns)
    cc = [build / "compiler/ftlpu-compile.exe", "--input", "kernel.mlir", "--input-stage", "kernel",
          "--target-config", args.target.resolve(), "--sxm-architecture", "fifo", "--icu-compression", "raw-macro"]
    for log, cmd in [
        ("plan", cc + ["--emit-plan", "--output", "plan.mlir"]),
        ("compile", cc + ["--input-plan", "plan.mlir", "--output", "test.ftlpu", "--verify-icu-issues"]),
        ("compiled_stage_file_runner", [build / "runtime/compiled_stage_file_runner.exe", "test.ftlpu", "inputs.txt",
                 "actual", "runtime.pipeline.csv"]),
        ("export", [build / "runtime/ftlpu_icu_program_export.exe", "actual.runtime.ftlpu",
                    "runtime_icu_programs", "--pre-execution-dir", "actual.pre_execution",
                    "--compute-imem-segments"]),
    ]:
        with (out / (log + ".log")).open("w") as stream:
            subprocess.run(cmd, cwd=out, stdout=stream, stderr=subprocess.STDOUT, check=True)
    slots = json.loads(args.target.read_bytes())["vxm"]["alus"]
    report(out, reference(cache, codes, scales), args.expect_overlap, args.expect_group_prefetch, slots,
           args.expect_parallel_compute)


def check_overlap(out, by_unit, expectation, expect_parallel=False):
    # Runtime uses physical cycles. The ordinal of each launch on each unit
    # maps back to the native tile in the verified schedule, including stalls.
    spans = defaultdict(list)
    with (out / "runtime.pipeline.csv").open(newline="") as trace:
        for r in csv.DictReader(trace):
            match = re.fullmatch(r"MXM\.([EW])([01])\.(Compute|Dequant)", r["resource"])
            if not match:
                continue
            unit = (2 if match[1] == "W" else 0) + int(match[2])
            for j in range(int(r["outer_count"])):
                for i in range(int(r["inner_count"])):
                    if i == j == 0 and int(r["skip_first"]):
                        continue
                    delta = j * int(r["outer_interval"]) + i * int(r["inner_interval"])
                    spans[unit, match[3]].append((int(r["start"])+delta, int(r["end"])+delta))
    per_unit = {}
    for unit, ops in by_unit.items():
        compute = sorted(spans[unit, "Compute"])
        dequant = sorted(spans[unit, "Dequant"])
        if ([b-a for a,b in compute] != [rows for _,rows in ops] or
                [b-a for a,b in dequant] != [320] * len(ops)):
            raise AssertionError(f"unexpected runtime launches on MXM {unit}")
        overlap = 0
        for n, (start, end) in enumerate(compute[:-1]):
            lo, hi = dequant[n+1]
            common = max(0, min(end, hi) - max(start, lo))
            if common and ops[n][0] == "acc_out":
                raise AssertionError("unexpected overlap across row bursts")
            overlap += common
        if expectation is not None and bool(overlap) != (expectation == "yes"):
            raise AssertionError(f"MXM {unit} next-K overlap: {overlap} cycles")
        per_unit[unit] = overlap
    cross = {}
    for side, first in (("E", 0), ("W", 2)):
        if first + 1 not in by_unit:
            continue
        common = 0
        peer_compute = sorted(spans[first+1, "Compute"])
        peer_dequant = sorted(spans[first+1, "Dequant"])
        for i, ((start, end), (op, _)) in enumerate(zip(sorted(spans[first, "Compute"]), by_unit[first])):
            final_overlap = 0
            for j, (lo, hi) in enumerate(peer_dequant):
                overlap = max(0, min(end, hi) - max(start, lo))
                if overlap and op == "acc_out":
                    # Private stripes allow only the peer's matching final K
                    # to overlap. Both result bursts still use the same port.
                    if i != j or by_unit[first+1][j][0] != "acc_out" or peer_compute[j][0] != end:
                        raise AssertionError(f"{side} invalid peer prefetch during final drain")
                    final_overlap += overlap
                common += overlap
            if op == "acc_out" and expect_parallel and not final_overlap:
                raise AssertionError(f"{side} missing final K peer prefetch")
        cross[side] = common
    return per_unit, cross


def report(out, ref, expectation=None, expect_group_prefetch=False, vxm_slots=16, expect_parallel=False):
    schedule = (out / "decoder_layer.schedule.mlir").read_text()
    by_unit = defaultdict(list)
    for line in schedule.splitlines():
        if "ftlpu.schedule.native_w8_tile" in line:
            unit = int(re.search(r"unit_id = (\d+)", line)[1])
            tokens = int(re.search(r"tokens = (\d+)", line)[1])
            by_unit[unit].append((re.search(r'backend = "(\w+)"', line)[1], tokens))
    expected = ["store"] + ["acc_store"] * 15 + ["acc_out"]
    columns = ref.shape[1]
    units = {0, 2} if columns == 640 else set(range(4))
    if set(by_unit) != units:
        raise AssertionError(f"unexpected active MXMs: {sorted(by_unit)}")
    # The narrower projection can split M to keep a complete K band resident.
    bursts = [count for op, count in by_unit[0] if op == "store"]
    if sum(bursts) != ref.shape[0] or (columns == 1280 and bursts != [320]):
        raise AssertionError(f"invalid row coverage: {bursts}")
    reduction = [(op, rows) for rows in bursts for op in expected]
    if any(ops != reduction for ops in by_unit.values()):
        raise AssertionError("expected a continuous 17-tile reduction per MXM and row burst")
    y = np.fromfile(out / "actual.0.bin", "<f4").reshape(ref.shape)
    error = np.abs(y - ref)
    bad = int(np.count_nonzero(error > 0.00002 + 0.008 * np.abs(ref)))
    l2 = float(np.linalg.norm(error) / np.linalg.norm(ref))
    bits = int(np.count_nonzero(y.view("u4") != ref.view("u4")))
    if not np.isfinite(y).all() or bad or l2 > 0.001 or bits:
        raise AssertionError(f"W1 native accumulator mismatch: count={bad}, relative L2={l2}")
    from wan_q_projection_runtime_test import runtime_metrics
    sys.path.insert(0, str(ROOT / "tools"))
    from lpu32_trace_utilization import measure_model_compute
    from run_dense_pipelines import embedded_viewer
    runtime = runtime_metrics(out)
    if runtime["host_operations"]:
        raise AssertionError("native projection must execute entirely on device")
    overlaps, cross = check_overlap(out, by_unit, expectation, expect_parallel)
    if expect_group_prefetch and not (cross.get("E") and cross.get("W")):
        raise AssertionError(f"missing cross-unit prefetch: {cross}")
    usage = measure_model_compute(out, runtime["output_ready_cycle"], 2, 320*320,
                                  {f"ffn.w1 first {columns} columns": 320*5376*columns},
                                  vxm_slots=vxm_slots)
    if expect_parallel and usage["all_mxms_compute_cycles"] < (len(expected)-1)*ref.shape[0]:
        raise AssertionError(f"missing parallel W1 launches: {usage['all_mxms_compute_cycles']} cycles")
    (out / "fu_utilization.json").write_text(json.dumps(usage, indent=2))
    summary = dict(elements=y.size, outside_tolerance=bad, relative_l2=l2,
                   max_abs=float(error.max()), bit_differences=bits, row_bursts=bursts,
                   next_k_overlap_by_unit=overlaps, next_group_overlap_by_side=cross, runtime=runtime)
    (out / "numerical_report.json").write_text(json.dumps(summary, indent=2))
    embedded_viewer(ROOT / "tools/pipeline_viewer", out / "runtime.pipeline.csv", out / "pipeline.html",
                    f"H3 block 0 W1 · S320 · K5376 · first {columns} columns")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
