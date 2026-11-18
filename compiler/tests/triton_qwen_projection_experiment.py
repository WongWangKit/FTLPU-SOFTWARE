"""Compare a Qwen3 expert projection through StableHLO and offline Triton."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from import_hf_decoder_layer import bf16, bf16_bits, quantize_linear
from import_triton_w8a16 import import_projection, write_manifest
from triton_w8a16_kernel import export_ttir


SOURCE_COLUMNS = 2048
CHECKPOINT_FIRST_BYTE = 628756128


def fp32(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def stablehlo(scale, m, n, k):
    return f"""module {{
  func.func @projection(%a: tensor<{m}x{k}xbf16>, %w: tensor<{k}x{n}xi8>) -> tensor<{m}x{n}xbf16> {{
    %weight = stablehlo.convert %w : (tensor<{k}x{n}xi8>) -> tensor<{k}x{n}xbf16>
    %scale = stablehlo.constant dense<{scale:.9e}> : tensor<bf16>
    %broadcast = stablehlo.broadcast_in_dim %scale, dims = [] : (tensor<bf16>) -> tensor<{k}x{n}xbf16>
    %dequant = stablehlo.multiply %weight, %broadcast : tensor<{k}x{n}xbf16>
    %result = stablehlo.dot_general %a, %dequant, contracting_dims = [1] x [0], precision = [] :
      (tensor<{m}x{k}xbf16>, tensor<{k}x{n}xbf16>) -> tensor<{m}x{n}xbf16>
    return %result : tensor<{m}x{n}xbf16>
  }}
}}
"""


def run(args, log):
    result = subprocess.run([str(arg) for arg in args], capture_output=True, text=True)
    log.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"{args[0]} exited {result.returncode}: {log}\n{result.stderr}")
    return result.stdout


def trace_intervals(event):
    start, end = int(event["start"]), int(event["end"])
    for outer in range(int(event["outer_count"])):
        for inner in range(int(event["inner_count"])):
            if int(event["skip_first"]) and outer == inner == 0:
                continue
            offset = outer * int(event["outer_interval"]) + inner * int(event["inner_interval"])
            yield range(start + offset, end + offset)


def summarize_trace(path):
    with path.open(encoding="utf-8", newline="") as trace:
        events = list(csv.DictReader(trace))
    mxm = [event for event in events if ".Compute" in event["resource"]]
    writes = [event for event in events if ".Write" in event["resource"]
              and event["resource"].startswith("MEM")]
    if not mxm:
        raise AssertionError(f"missing dynamic MXM compute in {path}")
    reads = [event for event in events if event["resource"].startswith("MEM")
             and ".Read" in event["resource"]]
    loads = [event for event in events if event["resource"].endswith(".Load")
             and event["resource"].startswith("MXM")]

    def issue_count(events):
        return sum(int(event["detail"].rsplit(" issues=", 1)[1]) for event in events)

    def expanded_end(event):
        return (int(event["end"])
                + (int(event["inner_count"]) - 1) * int(event["inner_interval"])
                + (int(event["outer_count"]) - 1) * int(event["outer_interval"]))

    def buffer_cycles(events):
        active = {}
        for event in events:
            buffer = re.search(r"buffer=(\d+)", event["detail"])
            if not buffer:
                continue
            key = (event["resource"].rsplit(".", 1)[0], int(buffer[1]))
            cycles = active.setdefault(key, set())
            for interval in trace_intervals(event):
                cycles.update(interval)
        return active

    compute_cycles = buffer_cycles(mxm)
    load_cycles = buffer_cycles(loads)
    overlap = sum(len(cycles & compute_cycles.get((unit, buffer ^ 1), set()))
                  for (unit, buffer), cycles in load_cycles.items())
    return {
        "trace_mxm_compute_sha256": hashlib.sha256(repr(mxm).encode()).hexdigest(),
        "mem_read_issues": issue_count(reads),
        "mem_write_issues": issue_count(writes),
        "last_mem_write_issue_end": max(map(expanded_end, writes)),
        "mxm_opposite_buffer_load_compute_overlap_unit_cycles": overlap,
    }


def projection_schedule(path):
    # Group order is observable in accumulator address changes and issue cycles.
    compute = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if "ftlpu.schedule.mxm_issue" in line and 'opcode = "compute"' in line:
            fields = {key: int(value) for key, value in re.findall(r"(\w+) = (-?\d+) : i64", line)}
            compute.append(tuple(fields.get(key, default) for key, default in (
                ("cycle", 0), ("unit_id", 0), ("accumulator_address", 0),
                ("wave_count", 1), ("wave_interval", 0), ("wave_accumulator_address_stride", 0),
                ("group_count", 1), ("group_interval", 0), ("group_accumulator_address_stride", 0),
            )))
    if not compute:
        raise AssertionError(f"no MXM compute issues in {path}")
    return sorted(compute)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--qwen-tiles", type=Path,
                        help="tile payload required only for the original byte-prefix fixture")
    parser.add_argument("--opt", type=Path, required=True)
    parser.add_argument("--compile", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-config", type=Path)
    parser.add_argument("--block-n", nargs="+", type=int, default=[64, 128])
    parser.add_argument("--shape", nargs=3, type=int, metavar=("M", "N", "K"),
                        default=(32, 256, 128))
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    m, n, k = args.shape
    provenance = json.loads(args.provenance.read_text(encoding="utf-8"))
    payload = args.weights.read_bytes()
    weight_digest = hashlib.sha256(payload).hexdigest()
    raw = np.frombuffer(payload, dtype="<u2").reshape(-1, SOURCE_COLUMNS)
    if args.qwen_tiles:
        tiles = args.qwen_tiles.read_bytes()
        if hashlib.sha256(tiles).hexdigest() != provenance["payload_sha256"]:
            raise ValueError("Qwen tile payload does not match its recorded provenance")
        entry = next(t for t in provenance["tensors"] if t["name"].endswith("experts.0.up_proj.weight"))
        if hashlib.sha256(raw[:32, :32].tobytes()).hexdigest() != entry["sha256"]:
            raise ValueError("downloaded weight prefix disagrees with the pinned checkpoint")
        first_byte = CHECKPOINT_FIRST_BYTE
    else:
        entry = provenance["tensors"]["up"]
        if weight_digest != entry["sha256"] or list(raw.shape) != entry["shape"]:
            raise ValueError("Up projection does not match the recorded checkpoint tensor")
        first_byte = entry["range"][0]
    if not (0 < n <= raw.shape[0] and 0 < k <= raw.shape[1]):
        raise ValueError("projection shape exceeds the checkpoint slice")
    weight, scale = quantize_linear(fp32(raw[:n, :k]))
    scale = float(bf16(np.array(scale, dtype=np.float32)))
    rng = np.random.default_rng(20261113)
    activation = bf16(rng.normal(0, 0.25, size=(m, k)).astype(np.float32))
    bf16_bits(activation).tofile(root / "input.bf16")
    weight.tofile(root / "weight.i8")
    expected = bf16(activation @ bf16(weight.astype(np.float32) * scale))
    inputs = root / "inputs.txt"
    inputs.write_text(f"{root / 'input.bf16'}\n{root / 'weight.i8'}\n", encoding="utf-8")
    base = root / "baseline"
    base.mkdir(exist_ok=True)
    source = base / "projection.stablehlo.mlir"
    source.write_text(stablehlo(scale, m, n, k), encoding="utf-8")
    baseline_kernel = base / "projection.kernel.mlir"
    run([args.opt.resolve(), "--input", source, "--output", baseline_kernel,
         "--pipeline", "ftlpu-stablehlo-to-kernel"], base / "kernel.log")
    projections = []
    for block in args.block_n:
        case = root / f"triton-n{block}"
        case.mkdir(exist_ok=True)
        ttir = case / "projection.ttir"
        export_ttir(ttir, m, n, k, block, 32, scale)
        imported = import_projection(ttir, n // block)
        if (imported.m, imported.n, imported.k, imported.columns) != (m, n, k, block):
            raise AssertionError("TTIR import changed the projection geometry")
        projections.append(imported)
    manifest = root / "triton-kernels.json"
    write_manifest(manifest, projections)
    target = ["--target-config", args.target_config.resolve()] if args.target_config else []
    results = []
    seen_schedules = set()
    seen_traces = set()
    seen_binaries = set()
    baseline_output = None
    for block in [None, *args.block_n]:
        case = base if block is None else root / f"triton-n{block}"
        case.mkdir(exist_ok=True)
        selection = []
        if block is not None:
            selection = ["--triton-kernels", manifest, "--triton-block-n", block]
            run([args.opt.resolve(), "--input", source, "--output",
                 case / "projection.kernel.mlir", "--pipeline", "ftlpu-stablehlo-to-kernel",
                 *target, *selection], case / "kernel.log")
        for level in ("stream", "schedule", "commands"):
            run([args.opt.resolve(), "--input", source, "--output", case / f"projection.{level}.mlir",
                 "--pipeline", f"ftlpu-stablehlo-to-{level}", "--mxm-execution", "vector",
                 *target, *selection],
                case / f"{level}.log")
        schedule = case / "projection.schedule.mlir"
        issues = projection_schedule(schedule)
        binary = case / "projection.ftlpu"
        run([args.compile.resolve(), "--input", source,
             "--output", binary, "--mxm-execution", "vector", "--verify-icu-issues",
             *target, *selection],
            case / "compile.log")
        trace = case / "execution.csv"
        prefix = case / "result"
        stdout = run([args.runner.resolve(), binary, inputs, prefix, trace], case / "runtime.log")
        actual_bits = np.fromfile(case / "result.0.bin", dtype="<u2").reshape(m, n)
        actual = fp32(actual_bits)
        difference = actual - expected
        error = float(np.linalg.norm(difference) / np.linalg.norm(expected))
        if not np.isfinite(actual).all() or error > 0.005:
            raise AssertionError(f"{case.name}: BF16 projection relative L2 {error}")
        if block is None:
            baseline_output = actual_bits
        else:
            np.testing.assert_array_equal(actual_bits, baseline_output)
        schedule_digest = hashlib.sha256(repr(issues).encode()).hexdigest()
        binary_digest = hashlib.sha256(binary.read_bytes()).hexdigest()
        trace_summary = summarize_trace(trace)
        trace_digest = trace_summary["trace_mxm_compute_sha256"]
        if block and block > 64 and (schedule_digest in seen_schedules
                                     or binary_digest in seen_binaries
                                     or trace_digest in seen_traces):
            raise AssertionError(f"{case.name}: output tile did not change schedule, binary and runtime")
        seen_schedules.add(schedule_digest)
        seen_binaries.add(binary_digest)
        seen_traces.add(trace_digest)
        accumulator_addresses = {
            base + wave * wave_stride + group * group_stride
            for _, unit, base, waves, _, wave_stride, groups, _, group_stride in issues
            if unit == 0 for wave in range(waves) for group in range(groups)
        }
        results.append({
            "case": case.name, "block_n": block, "runtime": stdout.strip(), "relative_l2": error,
            "mismatched_bf16_values": int(np.count_nonzero(difference)),
            "max_abs_error": float(np.max(np.abs(difference))),
            "accumulator_addresses_unit_0": sorted(accumulator_addresses),
            "mxm_compute_schedule_sha256": schedule_digest,
            "binary_sha256": binary_digest,
            "instruction_image_bytes": binary.stat().st_size,
            **trace_summary,
        })
        print(f"{case.name}: {stdout.strip()} relative_l2={error:.6g}", flush=True)
    summary = dict(repo=provenance["repo"], revision=provenance["revision"], weight=entry["name"],
                   range=[first_byte, first_byte + len(payload) - 1], weight_sha256=weight_digest,
                   shape_mnk=[m, n, k], scale=scale, activation="seeded synthetic BF16",
                   runner_tail_cycles=128, runs=results)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
