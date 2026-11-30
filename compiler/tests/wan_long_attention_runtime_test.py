"""Run a noncausal Wan single head, or its global softmax, on the configured LPU."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from wan_pre_ffn_test import Graph, ROOT, bf16_bits, compare, execute_graph, ordered_gemm
from wan_hardware_reference import probabilities


def round_bf16(x):
    return (bf16_bits(x).astype("<u4") << 16).view("<f4")


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    graph = Graph(out)
    nq, nk, width = args.queries, args.keys, args.width
    topology = json.loads(args.target.read_text(encoding="utf-8-sig"))["topology"]
    word = topology["tiles_per_slice"] * topology["lanes_per_tile"]
    rng = np.random.default_rng(2026)
    if args.stage == "softmax":
        logits = rng.standard_normal((nq, nk), dtype=np.float32)
        logits[0] = 0  # Exact known answer 1/nk, including FP16-subnormal reciprocals.
        source = graph.constant("scores", logits, "f32")
        result = graph.op("softmax", "softmax", [source], "axis=-1:i64,scale=1.0:f32,causal=false",
                          [nq, nk], "f32")
    else:
        q = rng.standard_normal((nq, width), dtype=np.float32)
        q[0] = 0
        k = rng.standard_normal((nk, width), dtype=np.float32)
        v = round_bf16(rng.standard_normal((nk, width), dtype=np.float32))
        inputs = [graph.constant("q", q[None, :, None, :], "f32"),
                  graph.constant("k", k[None, :, None, :], "f32"),
                  graph.constant("v", bf16_bits(v)[None, :, None, :], "bf16")]
        result = graph.attention("single_head", *inputs, "bf16")
    graph.save([result])
    summary = dict(status="running", stage=args.stage, queries=nq, keys=nk, head_dim=width,
                   source="fixed synthetic operator boundary", seed=2026, rtol=.008, atol=2e-5,
                   limit_relative_l2=.001, target=str(args.target.resolve()))
    summary_file = out / "summary.json"
    summary_file.write_text(json.dumps(summary, indent=2))
    try:
        summary["runtime"] = execute_graph(args.build, args.target, out, "Wan long " + args.stage,
                                           progress=True)
        if args.stage == "softmax":
            actual = np.fromfile(out / "actual.0.bin", "<f4").reshape(nq, nk)
            expected = probabilities(logits, 1., word)
            fp32 = torch.from_numpy(logits).softmax(dim=-1).numpy()
            error = np.max(np.abs(actual.sum(axis=1, dtype=np.float64) - 1))
            summary.update(max_row_sum_error=float(error), uniform_row_min=float(actual[0].min()))
            if error > .001 or np.any(actual < 0) or not np.allclose(actual[0], 1/nk, rtol=.001, atol=0):
                raise ValueError("global softmax normalization failed")
        else:
            bits = np.fromfile(out / "actual.0.bin", "<u2")
            actual = (bits.astype("<u4") << 16).view("<f4").reshape(nq, width)
            expected, fp32 = np.empty_like(actual), np.empty_like(actual)
            k16, q16 = round_bf16(k), round_bf16(q)
            # Chunk the independent CPU reference across queries only. Every query sees every key.
            for first in range(0, nq, 16):
                rows = slice(first, first + 16)
                scores = ordered_gemm(q16[rows], k16.T, word)
                p = round_bf16(probabilities(scores, width**-.5, word))
                expected[rows] = round_bf16(ordered_gemm(p, v, word))
                logits32 = q[rows] @ k.T
                fp32[rows] = torch.from_numpy(logits32 * np.float32(width**-.5)).softmax(-1).numpy() @ v
        m = compare(actual.ravel(), expected.ravel(), summary["rtol"], summary["atol"])
        summary.update(hardware_order=m, fp32=compare(actual.ravel(), fp32.ravel(), .008, 2e-5))
        if m["outside_tolerance"] or m["relative_l2"] > summary["limit_relative_l2"]:
            raise ValueError("hardware-order numerical mismatch")
        summary["status"] = "passed"
    except Exception as exc:
        summary.update(status="failed", error=str(exc))
        if isinstance(exc, subprocess.CalledProcessError):
            tool = Path(exc.cmd[0]).stem
            log = out / (tool + ".log")
            summary.update(failed_stage=tool, diagnostic_log=log.name)
            if log.is_file():
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size-4096))
                    lines = stream.read().decode(errors="replace").splitlines()
                if lines:
                    summary["diagnostic"] = lines[-1]
        raise
    finally:
        summary_file.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["softmax", "attention"], required=True)
    parser.add_argument("--queries", type=int, required=True)
    parser.add_argument("--keys", type=int, default=27280)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target", type=Path, default=ROOT.parent / "FTLPU-CMODEL/config/ftlpu-max.json")
    parser.add_argument("--build", type=Path, default=ROOT / "build-max")
    args = parser.parse_args()
    if min(args.queries, args.keys, args.width) < 1:
        parser.error("tensor extents must be positive")
    torch.set_num_threads(4)
    with torch.inference_mode():
        run(args)
