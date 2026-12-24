"""H3 layer-0 pre-mask QK^T, one head, from accepted text or video QKV."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from minimax_h3_text_encoder_layer_test import (
    ROOT, REVISION, compare, file_hash, read_bf16, read_qkv, recorded_metrics, save_summary)
sys.path.insert(0, str(ROOT / "tools"))
from run_fx_device import Scores, run_device
from lpu32_trace_utilization import measure_model_compute


def native_dot_reference(q, k, terms):
    """Independently align BF16 products into a signed 64-bit sum per SL.

    The common exponent is per output element. Truncate before summation,
    round each local dot once, then merge adjacent SL partials in FP32.
    """
    result = np.zeros((len(q), len(k)), dtype=np.float32)
    position = 62 - (terms - 1).bit_length()
    for operand in (q, k):
        if not np.isfinite(operand).all() or np.any(operand.view("<u4") & 0xffff):
            raise ValueError("expected finite BF16 operands")
    for j in range(0, q.shape[1], terms):
        x, y = (a[:, j:j+terms].astype(np.float64) for a in (q, k))
        for operand in (x, y):
            operand[np.abs(operand) < np.finfo(np.float32).tiny] = 0
        for first in range(0, len(q), 32):
            # A BF16 product is exact in FP64 even at extreme exponents.
            products = x[first:first+32, None, :] * y[None, :, :]
            exponent = np.frexp(np.abs(products).max(axis=-1))[1] - 1 - position
            fixed = np.ldexp(products, -exponent[..., None]).astype(np.int64)
            local = np.ldexp(fixed.sum(axis=-1).astype(np.float32), exponent)
            result[first:first+32] += local
    return result


def visual_qk(args, report):
    """Use only verified QKV rows, including the final non-full row group."""
    summary = json.loads((args.source / "summary.json").read_bytes())
    if (summary["revision"] != REVISION or summary["model"] != "MiniMaxAI/MiniMax-H3"
            or summary["grid"] != [7, 16, 16] or summary["shape"] != [1797, 2048]):
        raise ValueError("expected visual decoder block 0, S1797")
    chunks = []
    digests = []
    for start in range(0, 1797, summary["row_chunk"]):
        end = min(start + summary["row_chunk"], 1797)
        name = f"qkv_rows_{start}_{end}"
        stage = summary["stages"][name]
        folder = Path(stage["pipeline"]).parent
        stamp = json.loads((folder / "accepted.json").read_bytes())
        sig = stamp["signature"]
        checks = stage["checks"]["hardware_order_w8"]
        if (folder.name != name or sig["target"] != report["target_sha256"] or sig["grid"] != summary["grid"]
                or sig["checkpoint"] != report.setdefault("checkpoint_sha256", sig["checkpoint"])
                or len(checks) != 3 or any(c["outside_tolerance"] or c["relative_l2"] > .001 for c in checks)):
            raise ValueError("unverified visual QKV boundary: " + name)
        pieces = []
        for index in range(2):
            file = f"actual.{index}.bin"
            digest = stamp["files"][file]
            data = read_bf16(folder/file, (end-start, 32, 64), digest)
            pieces.append(data[:, args.head])
            digests.append(digest)
        chunks.append(pieces)
    report.update(grid=summary["grid"], qk_sha256=digests, kv_head=args.head,
                  query_start=args.query_start, key_tokens=1797,
                  scope="Visual VAE decoder block 0, Q @ K.T before scale and softmax, BF16 to FP32")
    q, k = (np.concatenate(group) for group in zip(*chunks))
    return q[args.query_start:args.query_start+args.tokens], k


def run(args, report):
    out = args.out.resolve()
    target = json.loads(args.target.read_text(encoding="utf-8-sig"))
    topo = target["topology"]
    lanes = topo["lanes_per_tile"]
    width = topo["tiles_per_slice"] * lanes
    if args.visual:
        q, k = visual_qk(args, report)
    else:
        args.groups, args.group_start = 1, args.head // 8
        q, k, _ = read_qkv(args, report, width)
        q, k = q[:, args.head % 8], k[:, 0]
    m, depth = q.shape
    if depth > width:
        raise ValueError("this reference checks one physical reduction panel")
    inputs = tuple(torch.from_numpy(data.copy()).bfloat16() for data in (q, k))
    if not all(np.array_equal(t.float().numpy(), data) for t, data in zip(inputs, (q, k))):
        raise ValueError("expected exact BF16 Q and K")
    ref = native_dot_reference(q, k, lanes)
    report.update(shape=list(ref.shape), logical_macs=m*depth*len(k),
                  input_shapes=[list(q.shape), list(k.shape)], phase="compiling")
    run_device(Scores(), inputs, build=args.build, target=args.target, out=out)
    if b"NMX2" not in (out / "program.ftlpu").read_bytes():
        raise ValueError("missing native MXM program")
    report.update(phase="checking", executable_sha256=file_hash(out / "program.ftlpu"))
    actual = np.fromfile(out / "actual.0.bin", "<f4").reshape(ref.shape)
    def metrics(expected):
        return compare(actual.ravel(), expected.ravel(), report["rtol"], report["atol"])
    report.update(hardware_order=metrics(ref), fp32_same_input=metrics(q @ k.T),
                  bit_differences=int(np.count_nonzero(actual.view("u4") != ref.view("u4"))),
                  output_sha256=file_hash(out / "actual.0.bin"), phase="runtime artifacts")
    save_summary(out, report)
    report["runtime"] = recorded_metrics(args.target, out, f"H3 QK head {args.head}, {m} x {len(k)}")
    report["compute_utilization"] = measure_model_compute(
        out, report["runtime"]["output_ready_cycle"], target["throughput"]["mxms_per_hemisphere"],
        width*width, {"qk": report["logical_macs"]})
    (out / "fu_utilization.json").write_text(json.dumps(report["compute_utilization"], indent=2) + "\n")
    if not (out / "runtime_icu_programs/native_mxm_runs.csv").is_file():
        raise ValueError("missing executed native MXM commands")
    check = report["hardware_order"]
    if not np.isfinite(actual).all() or check["outside_tolerance"] or check["relative_l2"] > .001:
        raise ValueError("QK hardware-order mismatch")
    report.update(status="passed", phase="verified")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "source", "out"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--build", type=Path, default=ROOT/"build-max")
    cli.add_argument("--head", type=int, default=0)
    cli.add_argument("--tokens", type=int, default=320)
    cli.add_argument("--visual", action="store_true")
    cli.add_argument("--query-start", type=int, default=0)
    args = cli.parse_args()
    if (args.visual and (args.head >= 32 or not 0 <= args.query_start <= 1797-args.tokens)) or (not args.visual and args.query_start):
        cli.error("invalid head or query offset")
    if not 0 <= args.head < 64 or not 1 <= args.tokens <= 320 or args.out.resolve() == args.source.resolve():
        cli.error("select a valid text head, prefix and separate output directory")
    if args.out.exists():
        raise FileExistsError(args.out)
    report = dict(status="running", phase="inputs", revision=REVISION, tokens=args.tokens,
                  scope="Q @ K.T before scale, causal mask and softmax; BF16 operands, FP32 result",
                  head=args.head, kv_head=args.head//8, target_sha256=file_hash(args.target),
                  source=str(args.source.resolve()), rtol=.008, atol=2e-5, limit_relative_l2=.001,
                  persistent_state=[], command=sys.argv)
    try:
        run(args, report)
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        if args.out.is_dir():
            save_summary(args.out, report)
