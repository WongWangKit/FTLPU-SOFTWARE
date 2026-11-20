"""Compare tiled W8A16 Linear schedules under a fixed LPU32 execution policy."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass
from itertools import permutations, product
import json
from pathlib import Path
import re
import sys

import numpy as np

from triton_qwen_projection_experiment import bf16, bf16_bits, run, stablehlo, summarize_trace, trace_intervals
from import_triton_w8a16 import import_projection, write_manifest
from make_triton_tuning_table import target_config_digest
from triton_w8a16_kernel import export_ttir


PRESSURE = dict(start=5, length=60, period=64, count=64)


@dataclass(frozen=True)
class Case:
    block_m: int | None
    block_n: int
    block_k: int
    order: str
    reuse_weights: bool = False

    @property
    def name(self):
        if self.block_m is None:
            return f"legacy-n{self.block_n}"
        suffix = "-reuse" if self.reuse_weights else ""
        return f"m{self.block_m}-n{self.block_n}-k{self.block_k}-{self.order}{suffix}"


def tuning_cases(m, n, k):
    for bm, bn, bk, axes in product((32, 64, 128), (64, 128, 256),
                                    (32, 64, 128), permutations("mnk")):
        if m % bm or n % bn or k % bk:
            continue
        order = "".join(axes)
        rows = (bm if order.index("m") > order.index("k") else 32)
        rows *= bn // 64 if order.index("n") > order.index("k") else 1
        if rows > 128:
            continue
        # When K is outside the innermost loop, BK gives the same commands.
        if order[-1] != "k" and bk != 32:
            continue
        yield Case(bm, bn, bk, order)
        if order[-1] == "m" and bm > 32:
            yield Case(bm, bn, bk, order, True)


def read_counts(trace, schedule_text, pressure=False):
    activation = next(line for line in schedule_text.splitlines()
                      if "ftlpu.schedule.binding" in line and 'role = "activation"' in line)
    activation_slices = set(map(int, re.search(r"slices = \[([0-9, ]+)\]", activation)[1].split(",")))
    totals = dict(activation_mem_reads=0, weight_mem_reads=0, weight_load_issues=0)
    if pressure:
        totals["background_mem_reads"] = 0
    with trace.open(encoding="utf-8", newline="") as stream:
        for event in csv.DictReader(stream):
            resource, detail = event["resource"], event["detail"]
            if resource.startswith("MEM") and ".Read" in resource:
                mem_slice = int(re.search(r"\bslice=(\d+)\b", detail)[1])
                field = "activation_mem_reads" if mem_slice in activation_slices else "weight_mem_reads"
                if pressure and "stream=E31 " in detail:
                    field = "background_mem_reads"
            elif resource.startswith("MXM") and resource.endswith(".Load"):
                field = "weight_load_issues"
            else:
                continue
            totals[field] += int(detail.rsplit(" issues=", 1)[1])
    return totals


def accumulator_rows(schedule_text):
    rows = set()
    for line in schedule_text.splitlines():
        if ("ftlpu.schedule.mxm_issue" not in line or 'opcode = "compute"' not in line
                or "unit_id = 0 :" not in line):
            continue
        attrs = {key: int(value) for key, value in re.findall(r"(\w+) = (-?\d+) : i64", line)}
        base = attrs["accumulator_address"]
        for group in range(attrs.get("group_count", 1)):
            for wave in range(attrs.get("wave_count", 1)):
                address = (base + group * attrs.get("group_accumulator_address_stride", 0)
                           + wave * attrs.get("wave_accumulator_address_stride", 0))
                rows.update(address + row * attrs["accumulator_row_stride"]
                            for row in range(attrs.get("repeat_count", 1)))
    return len(rows)


def contention_timing(trace, pressure, waves):
    ports = {"E0": set(), "E31": set()}
    windows = {"E0": [], "E31": []}
    starts = {"MXM.E0.Compute": [], "MXM.W0.Compute": []}
    with trace.open(encoding="utf-8", newline="") as stream:
        for event in csv.DictReader(stream):
            resource, detail = event["resource"], event["detail"]
            if resource in starts and detail.startswith("Compute buffer="):
                for window in trace_intervals(event):
                    if len(window) % 32:
                        raise AssertionError("expected whole 32-row MXM waves")
                    starts[resource].extend(range(window.start, window.stop, 32))
            elif resource.startswith("MEM.E.Read"):
                match = re.search(r"\bslice=(\d+) bank=(\d+) .*\bstream=(E0|E31)\b", detail)
                if match:
                    slice_id, bank, stream_id = match.groups()
                    ports[stream_id].add((int(slice_id), int(bank)))
                    windows[stream_id].extend(trace_intervals(event))

    east, west = (sorted(unit) for unit in starts.values())
    if east != west or len(east) != waves:
        raise AssertionError("expected all compute waves on both MXMs in lockstep")
    if len(ports["E0"]) != 1 or (pressure and ports["E0"] != ports["E31"]):
        raise AssertionError("expected competing reads on the east weight port")
    busy = {cycle for window in windows["E31"] for cycle in window}
    reads = {cycle for window in windows["E0"] for cycle in window}
    expected = set()
    if pressure:
        for burst in range(PRESSURE["count"]):
            start = PRESSURE["start"] + burst * PRESSURE["period"]
            expected.update(range(start, start + PRESSURE["length"]))
    if busy != expected or busy & reads:
        raise AssertionError("actual SRAM traffic differs from the reserved non-overlapping windows")
    slice_id, bank = next(iter(ports["E0"]))
    return dict(east_slice=slice_id, bank=bank, mxm_compute_wave_count=len(east),
                first_compute_starts=east[:5], last_compute_start=east[-1],
                compute_interval_histogram=dict(Counter(b - a for a, b in zip(east, east[1:]))),
                first_weight_read_intervals=sorted((r.start, r.stop) for r in windows["E0"])[:4],
                first_background_intervals=sorted((r.start, r.stop) for r in windows["E31"])[:4])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build-dir", "target-config", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    contention_suites = ("contention", "contention-order")
    parser.add_argument("--suite", choices=("boundary", "small", "large", "large-m", "large-k", *contention_suites),
                        default="small")
    parser.add_argument("--sram-pressure", action="store_true", help="inject the fixed reader in a contention suite")
    parser.add_argument("--case", action="append", help="run only the named case(s)")
    parser.add_argument("--tune-shape", nargs=3, type=int, metavar=("M", "N", "K"),
                        help="sweep legal Linear configurations on LPU32")
    args = parser.parse_args()
    contention = args.suite in contention_suites
    if args.sram_pressure and (not contention or args.tune_shape):
        parser.error("--sram-pressure requires --suite contention or contention-order")
    root, build = args.output_dir.resolve(), args.build_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    ext = ".exe" if sys.platform == "win32" else ""
    compiler = build / f"compiler/ftlpu-compile{ext}"
    opt = build / f"compiler/ftlpu_opt{ext}"
    runner = build / f"runtime/compiled_stage_file_runner{ext}"
    target = args.target_config.resolve()

    if args.tune_shape:
        m, n, k = args.tune_shape
        if min(m, n, k) <= 0 or (m != 1 and m % 32) or n % 64 or k % 32:
            parser.error("tuning requires M=1 or M aligned to 32, K aligned to 32, and N aligned to 64")
        if args.case or contention:
            parser.error("tuning requires a complete independent sweep")
        cases = [Case(None, bn, 32, "") for bn in (64, 128, 256)
                 if n % bn == 0 and bn // 64 * m <= 128]
        if m != 1:
            cases += list(tuning_cases(m, n, k))
    elif args.suite == "boundary":
        m, n, k = 32, 256, 128
        cases = [Case(32, bn, 32, "nmk") for bn in (64, 128, 256)]
    elif contention:
        m, n, k = 64, 256, 256
        if args.suite == "contention":
            cases = [Case(bm, 128, 64, "nkm", True) for bm in (32, 64)]
        else:
            cases = [Case(64, 128, 64, "".join(order), True) for order in permutations("mnk")]
    elif args.suite == "small":
        m, n, k = 64, 256, 256
        cases = [Case(64, 128, 64, "".join(order)) for order in permutations("mnk")]
        cases += [Case(32, 128, 64, "knm"), Case(64, 64, 64, "knm"),
                  Case(64, 128, 32, "nmk"), Case(64, 128, 128, "nmk"),
                  Case(64, 128, 64, "knm", True), Case(64, 256, 64, "nkm")]
    else:
        m, n, k = 128, 1024, 2048
        if args.suite == "large-m":
            # N outside K so only the selected M tile's rows must stay live.
            cases = [Case(bm, 128, 64, "nkm", True) for bm in (32, 64, 128)]
        elif args.suite == "large-k":
            cases = [Case(64, 128, bk, "nmk") for bk in (32, 64, 128)]
        else:
            cases = [Case(64, 128, 64, order) for order in ("nmk", "knm", "kmn")]
            cases += [Case(128, 64, 64, "knm", True), Case(64, 128, 64, "knm", True)]
    scale = 1 / 64
    rng = np.random.default_rng(20261116)
    # Dyadic values keep every product and FP32 partial sum exactly
    # representable for these shapes, isolating address and scheduling errors.
    activation = rng.integers(-16, 17, size=(m, k)).astype(np.float32) / 64
    weight = rng.integers(-100, 101, size=(k, n), dtype=np.int8)
    expected = bf16_bits(bf16(activation @ (weight.astype(np.float32) * scale)))
    bf16_bits(activation).tofile(root / "input.bf16")
    weight.tofile(root / "weight.i8")
    inputs = root / "inputs.txt"
    inputs.write_text(f"{root / 'input.bf16'}\n{root / 'weight.i8'}\n", encoding="utf-8")
    source = root / "projection.stablehlo.mlir"
    ir = stablehlo(scale, m, n, k)
    if args.sram_pressure:
        fields = ", ".join(f"{key} = {value} : i64" for key, value in PRESSURE.items())
        ir = ir.replace("module {", "module attributes {ftlpu.linear_weight_bank_reservation = "
                        "{" + fields + "}} {", 1)
    source.write_text(ir, encoding="utf-8")
    records = []
    exported = set()
    abi = None
    for case in cases if contention else [None, *cases]:
        name = case.name if case else "native"
        if args.case and name not in args.case:
            continue
        folder = root / name
        folder.mkdir(exist_ok=True)
        selection = []
        if case:
            tiling = root / f"m{case.block_m}-n{case.block_n}-k{case.block_k}"
            tiling.mkdir(exist_ok=True)
            ttir, manifest = tiling / "projection.ttir", tiling / "manifest.json"
            if tiling not in exported:
                export_ttir(ttir, m, n, k, case.block_n, case.block_k, scale, block_m=case.block_m)
                projection = import_projection(ttir, n // case.block_n,
                                               row_programs=m // case.block_m if case.block_m else None)
                write_manifest(manifest, [projection])
                exported.add(tiling)
            selection = ["--triton-kernels", manifest]
            selection += ["--triton-loop-order", case.order] if case.block_m else [
                "--triton-block-n", case.block_n]
            if case.reuse_weights:
                selection.append("--triton-reuse-weights")

        options = ["--input", source, "--mxm-execution", "vector", "--target-config", target, *selection]
        binary = folder / "projection.ftlpu"
        schedule = folder / "projection.schedule.mlir"
        trace = folder / "execution.csv"
        run([opt, *options, "--pipeline", "ftlpu-stablehlo-to-schedule", "--output", schedule],
            folder / "schedule.log")
        run([compiler, *options, "--verify-icu-issues", "--output", binary], folder / "compile.log")
        runtime = run([runner, binary, inputs, folder / "result", trace], folder / "runtime.log")
        actual = np.fromfile(folder / "result.0.bin", dtype="<u2").reshape(m, n)
        np.testing.assert_array_equal(actual, expected, err_msg=name)
        schedule_text = schedule.read_text(encoding="utf-8")
        if abi is None:
            abi = re.search(r'\babi = "(0x[0-9a-f]+)"', schedule_text)[1]
            if args.tune_shape and abi != "0x6da0d63737d8ff23":
                raise ValueError("this sweep uses LPU32 accumulator and placement constraints")
        peak = re.search(r"ftlpu\.accumulator_rows_per_mxm = (\d+)", schedule_text)
        rows = accumulator_rows(schedule_text)
        if case and case.block_m and (not peak or rows != int(peak[1])):
            raise AssertionError(f"{name}: emitted accumulator addresses do not match the capacity report")
        stats = summarize_trace(trace)
        counts = read_counts(trace, schedule_text, args.sram_pressure)
        if counts.get("background_mem_reads", 0) != (PRESSURE["length"] * PRESSURE["count"] if args.sram_pressure else 0):
            raise AssertionError(f"{name}: missing competing SRAM reads")
        if sum(v for key, v in counts.items() if key.endswith("mem_reads")) != stats["mem_read_issues"]:
            raise AssertionError(f"{name}: unclassified MEM reads")
        if case and case.block_m:
            blocks_m, blocks_n, blocks_k = m // 32, n // 64, k // 32
            groups = blocks_n * blocks_k * blocks_m
            installs = groups // (case.block_m // 32) if case.reuse_weights and case.order[-1] == "m" else groups
            assert counts["activation_mem_reads"] == groups * 32 * 2 * 2, name
            assert counts["weight_mem_reads"] == installs * 4 * 8 * 2, name
        record = dict(case=name, tile=asdict(case) if case else None,
                      shape_mnk=[m, n, k], bit_exact=True,
                      accumulator_rows_per_mxm=rows,
                      instruction_image_bytes=binary.stat().st_size, runtime=runtime.strip(),
                      **stats, **counts)
        if contention:
            record["sram_pressure"] = args.sram_pressure
            record.update(contention_timing(trace, args.sram_pressure, groups))
        records.append(record)
        print(name, record["last_mem_write_issue_end"], counts, record["accumulator_rows_per_mxm"], flush=True)

    (root / "summary.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    if args.tune_shape:
        (root / "tuning.json").write_text(json.dumps(dict(
            role="linear", target_abi=abi, target_config_sha256=target_config_digest(target),
            shape_mnk=[m, n, k], runs=records),
            indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
