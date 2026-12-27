"""Hand-written Qwen3-0.6B W8A16 layer, 32-token prefill and one cached token.

Use the original NumPy layer for the hidden-output NRMSE. Compare every BF16
cache word to an independent arithmetic model of the LPU32 projection pipeline,
and record differences from the original NumPy reductions separately.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

from triton_attention_device_test import COMPILER, bf16, bf16_bits, fixture, reference
from triton_qwen_cache_device_test import execute
from native_mxm_reference import ordered_native_gemm

sys.path.insert(0, str(COMPILER.parent / "tools"))
from lpu32_trace_utilization import measure_trace
from device_target import sxm_architecture


def prepare(prefill, decode):
    prefill.mkdir(parents=True, exist_ok=False)
    decode.mkdir(parents=True, exist_ok=False)
    arrays = fixture(prefill, True, True, full=True)
    shutil.copyfile(COMPILER / "examples/qwen3_0_6b_decoder_layer/decoder_layer_decode1.kernel.mlir",
                    decode / "kernel.mlir")
    token = bf16_bits(np.random.default_rng(715).normal(0, .3, (1, 1024)))
    token.tofile(decode / "token.bin")
    inputs = (prefill / "inputs.txt").read_text().splitlines()
    inputs[0] = str(decode / "token.bin")
    (decode / "inputs.txt").write_text("\n".join(inputs) + "\n")
    arrays[0] = np.concatenate([arrays[0], (token.astype(np.uint32) << 16).view(np.float32)])
    return arrays


def native_rsqrt(x):
    """FP32 VXM Special1 on positive normalized RMS arguments."""
    assert x.dtype == np.float32 and np.all(np.isfinite(x) & (x >= np.finfo(np.float32).tiny))
    # kernels/native.hpp: bank 2 has 32 mantissa bins per parity in unsigned Q15.
    # Coefficients use nearest, ties up. The interpolated value uses RNE.
    mantissa, exponent = np.frexp(x)
    m = mantissa.astype(np.float64) * 2
    e = exponent - 1
    parity = 1 + (e & 1)
    left = np.floor(m * 32) / 32
    base = np.floor(32768 / np.sqrt(parity * left) + .5)
    slope = np.floor(32768 / (2 * np.sqrt(parity) * left * np.sqrt(left)) + .5)
    seed = (np.rint(base - slope * (m - left)) / 32768).astype(np.float32)
    # native_datapath.hpp: round the square first, then form the correction
    # from the exact product in Q55. FP64 holds all 48 significand bits here.
    correction = (1.5 - .5 * (m * parity) * (seed * seed).astype(np.float64)).astype(np.float32)
    return np.ldexp(seed * correction, -(e // 2))


def native_rms(x, gain):
    # native_attention.inc stores logical channel h*8+j at physical row j*4+h.
    # A sequential FP32 accumulator reduces each 32-row tile, then the tile sums.
    n = x.shape[-1]
    tiles = (x * x).reshape(*x.shape[:-1], n // 32, 4, 8).swapaxes(-1, -2)
    words = tiles.reshape(*x.shape[:-1], n // 32, 32)
    partials = np.cumsum(words, axis=-1, dtype=np.float32)[..., -1]
    total = np.cumsum(partials, axis=-1, dtype=np.float32)[..., -1:]
    inverse = native_rsqrt(total * np.float32(1 / n) + np.float32(1e-6))
    return bf16((x * inverse) * gain)


def reference_cache(arrays, *, native=False):
    x, gamma, _, wk, wv, _, _, kg = arrays[:8]

    def rms(t, gain):
        return bf16(t / np.sqrt(np.mean(t*t, axis=-1, keepdims=True) + 1e-6) * gain)

    norm = native_rms if native else rms
    z = norm(x, gamma)

    def project(weight):
        y = ordered_native_gemm(z, weight, 32, 8) if native else z @ weight
        return bf16(y).reshape(len(x), 8, 128)

    k = norm(project(wk), kg)
    v = project(wv)
    frequency = np.float32(1e6) ** (np.arange(64, dtype=np.float32) / 64)
    positions = np.arange(len(x), dtype=np.float32)[:, None, None]
    theta = positions * (np.float32(1) / frequency) if native else positions / frequency
    cos, sin = bf16(np.cos(theta)), bf16(np.sin(theta))
    a, b = np.split(k, 2, axis=-1)
    return bf16_bits(np.concatenate([a*cos-b*sin, b*cos+a*sin], axis=-1)), bf16_bits(v)


def cache_difference(actual, expected):
    """Count all mismatches, including signed zeros. Report BF16 step sizes."""
    def rank(bits):
        magnitude = (bits & 0x7fff).astype(np.int32)
        return np.where(bits & 0x8000, -magnitude, magnitude)

    def widen(bits):
        return (bits.astype(np.uint32) << 16).view(np.float32)

    unequal = actual != expected
    return dict(elements=actual.size, mismatches=int(unequal.sum()),
                max_ulp=int(np.max(np.abs(rank(actual) - rank(expected)))),
                max_abs=float(np.max(np.abs(widen(actual) - widen(expected)))),
                first_indices=np.argwhere(unequal)[:16].tolist())


def measure(folder, arrays, expected, native_cache, numpy_cache, live):
    # The reduced Triton fixture assumes a single KV head in check_values.
    # Keep its timing boundaries and utilization calculator for all eight heads.
    rows = 32 if live == 32 else 1
    ref = expected[live-rows:live]
    raw = np.fromfile(folder / "result.0.bin", "<u2").reshape(ref.shape)
    actual = (raw.astype(np.uint32) << 16).view(np.float32)
    error = np.linalg.norm(actual-ref) / np.linalg.norm(ref)
    assert np.isfinite(actual).all() and error < .03, (folder, error)
    numpy_diff = {}
    for name, values, standard in zip(("key", "value"), native_cache, numpy_cache):
        state = np.fromfile(folder / f"result.state.kv.{name}.bin", "<u2").reshape(64, 8, 128)
        numpy_diff[name] = cache_difference(state[:live], standard[:live])
        np.testing.assert_array_equal(state[:live], values[:live], err_msg=name)
        assert not state[live:].any(), f"modified unused {name} slots"
        if live > 32:
            previous = folder.parent / "cache32" / f"result.state.kv.{name}.bin"
            np.testing.assert_array_equal(state[:32], np.fromfile(previous, "<u2").reshape(state.shape)[:32])
    with (folder / "pipeline.csv").open(encoding="utf-8-sig", newline="") as stream:
        events = [r for r in csv.DictReader(stream) if r["resource"].startswith("C2C.State")
                  or r["resource"] == "C2C.HostOutput"]
    ready = max(int(r["end"]) for r in events if r["resource"] == "C2C.StatePageOut")
    assert events[-1]["resource"] == "C2C.HostOutput" and int(events[-1]["start"]) == ready
    stats = measure_trace(folder, ready, vxm_slots=16, trace_name="pipeline.csv")
    macs = rows * sum(w.size for w in arrays[1:] if w.ndim == 2) + 2 * rows * live * 16 * 128
    for key in ("input_to_output_ready", "compute_window"):
        stats[key]["logical_mac"] = macs / (2 * 32 * 32 * stats[key]["cycles"])
    stats.update(macs=macs, nrmse=float(error), max_abs=float(np.max(np.abs(actual-ref))),
                 live=live, kv_bit_exact=True, image_bytes=(folder / "device.ftlpu").stat().st_size,
                 kv_reference="LPU32 VXM FP32 RMSNorm/Special1, NMX2, BF16 RoPE",
                 numpy_kv_difference=numpy_diff,
                 mxm_units=2, vxm_slots=16, readback=int(events[-1]["end"])-ready)
    (folder / "summary.json").write_text(json.dumps(stats, indent=2))
    print(folder, ready, error, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "target-config", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("assertions must be enabled")
    args.target_config = args.target_config.resolve()
    config = json.loads(args.target_config.read_bytes())
    topology = config["topology"]
    if (config["target"]["name"] != "ftlpu-lpu32" or topology["hemispheres"] != 2
            or topology["tiles_per_slice"] != 4 or topology["lanes_per_tile"] != 8
            or config["throughput"]["mxms_per_hemisphere"] != 1 or config["vxm"]["alus"] != 16):
        parser.error("the RMS reduction order and utilization counters require LPU32 (4x8, 2 MXM, 16 VXM slots)")
    suffix = ".exe" if os.name == "nt" else ""
    args.compile = args.build.resolve() / "compiler" / ("ftlpu-compile" + suffix)
    args.runner = args.build.resolve() / "runtime" / ("compiled_stage_file_runner" + suffix)
    args.exporter = args.build.resolve() / "runtime" / ("ftlpu_icu_program_export" + suffix)
    for name in list(os.environ):
        if name.startswith("FTLPU_"):
            del os.environ[name]
    os.environ.update(FTLPU_FILE_RUNNER_MODEL_SESSION="1", FTLPU_SESSION_BENCHMARK="1",
                      FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=sxm_architecture(args.target_config))
    root = args.output_dir.resolve()
    pre, dec = root / "cache32", root / "decode1"
    arrays = prepare(pre, dec)
    expected = reference(arrays, True, True)
    native_cache = reference_cache(arrays, native=True)
    numpy_cache = reference_cache(arrays)
    for folder, live in ((pre, 32), (dec, 33)):
        execute(args, folder, 0, pre / "result" if live == 33 else None)
        measure(folder, arrays, expected, native_cache, numpy_cache, live)


if __name__ == "__main__":
    main()
