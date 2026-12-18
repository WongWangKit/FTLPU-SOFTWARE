"""Build the H3 visual decoder Q graph and independent CPU references, without scheduling it."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from minimax_h3_attention_input_test import file_hash, projection_reference_order
from minimax_h3_joint_attention_test import bf16, rotate
from minimax_h3_visual_block_attention import (PREFIX, build_qkv, geometry, reference_attention,
                                              rotary_coordinates)
from minimax_h3_visual_block_case import DEFAULT_TARGET, canonical_input, load_block
from resident_multi_axis_norm_test import native_norm
from wan_pre_ffn_test import Graph, bf16_bits, compare, dequantized_nk, quantize


def native_q(hidden, store, cfg, source, grid, start, tile, lanes):
    """NVX1 FP32 gain and rsqrt, NMX2 dot order, BF16 bias output and rotary operations."""
    _, heads, dim, freq, theta, eps, suffix = geometry(cfg, source, grid)
    x = bf16(native_norm(hidden.numpy(), store.read(PREFIX + "norm1.weight"), eps, tile))
    codes, scales = quantize(store.read(PREFIX + "attn.to_q.weight"), tile)
    rhs = dequantized_nk(codes, scales, tile).numpy().T
    acc = projection_reference_order(x, rhs, tile, None, lanes)
    y = bf16(acc + bf16(store.read(PREFIX + "attn.to_q.bias")))
    norm = native_norm(y.reshape(-1, dim), np.ones(dim, dtype="<f4"), eps, tile)
    norm = bf16(norm).reshape(len(x), heads, dim)
    pos = rotary_coordinates(grid, suffix, torch.bfloat16)[start:start+len(x)]
    q = rotate(norm, pos, freq, theta, True)
    np.testing.assert_array_equal(bf16_bits(q[..., 6*freq:]), bf16_bits(norm[..., 6*freq:]))
    return q


def run(a):
    out = a.out.resolve()
    store, cfg, src, provenance, target, tile = load_block(a.weights, a.target)
    if target["sxm"]["transpose_architecture"] != "fifo":
        raise ValueError("visual Q requires the MAX FIFO profile")
    rows, heads, dim, freq, *_ = geometry(cfg, src, a.grid)
    if a.start < 0 or a.rows < 1 or a.start + a.rows > rows:
        raise ValueError("requested visual rows outside the embedding")
    hidden = canonical_input(a.grid)[a.start:a.start+a.rows]
    out.mkdir(parents=True, exist_ok=False)
    g = Graph(out)
    x = g.constant("embedding", bf16_bits(hidden.numpy()), "bf16")
    q = build_qkv(g, x, store, cfg, src, a.grid, tile, a.start, q_only=True)
    g.save(q, projection_consumer_overlap=True)
    lanes = target["topology"]["lanes_per_tile"]
    refs = {"native_w8": native_q(hidden, store, cfg, src, a.grid, a.start, tile, lanes)}
    for key, hw in (("historical_w8", True), ("checkpoint_fp32", False)):
        refs[key], = reference_attention(hidden, store, cfg, src, a.grid, {"nodes": []}, tile, hw,
                                         start=a.start, q_only=True)
    record = dict(scope="CPU references and logical Q graph only", layer=0, persistent_state=[],
                  grid=a.grid, start=a.start, shape=[1, a.rows, heads, dim],
                  precision="W8A16, FP32 accumulation, BF16 bias output and RoPE",
                  revision=provenance["revision"], weights_sha256=provenance["subset_sha256"],
                  target_sha256=file_hash(a.target), lanes_per_tile=lanes, tile=tile,
                  constants={Path(v["file"]).name: file_hash(Path(v["file"])) for v in g.constants},
                  atol=2.e-5, rtol=.008, limit_relative_l2=.001, references={})
    for key, value in refs.items():
        if value.shape != (a.rows, heads, dim) or not np.isfinite(value).all():
            raise ValueError(f"invalid {key} Q reference")
        fp32 = key == "checkpoint_fp32"
        path = out / (key + (".f32" if fp32 else ".bf16"))
        (value.astype("<f4") if fp32 else bf16_bits(value)).tofile(path)
        record["references"][key] = file_hash(path)

    def score(actual, ref):
        result = compare(actual.ravel(), ref.ravel(), record["rtol"], record["atol"])
        result["within_tolerance"] = (result["outside_tolerance"] == 0
                                      and result["relative_l2"] <= record["limit_relative_l2"])
        return result

    record["native_vs_historical"] = score(refs["native_w8"], refs["historical_w8"])
    if a.check_output:
        if a.check_output.stat().st_size != 2 * a.rows * heads * dim:
            raise ValueError("expected exactly one BF16 tensor of the specified Q shape")
        raw = np.fromfile(a.check_output, "<u2").reshape(a.rows, heads, dim)
        actual = (raw.astype("<u4") << 16).view("<f4")
        record["output_sha256"] = file_hash(a.check_output)
        record["output_vs"] = {key: score(actual, value) for key, value in refs.items()}
        delta = raw != bf16_bits(refs["native_w8"])
        record["native_bit_differences"] = int(delta.sum())
        record["native_pass_through_differences"] = int(delta[..., 6*freq:].sum())
    (out / "reference.json").write_text(json.dumps(record, indent=2))
    if a.check_output and record["native_bit_differences"]:
        raise ValueError("output does not match the native Q reference bit for bit")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    cli.add_argument("--grid", nargs=3, type=int, default=[7, 16, 16])
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--rows", type=int, default=320)
    cli.add_argument("--out", type=Path, required=True, help="new graph and reference directory")
    cli.add_argument("--check-output", type=Path, help="compare raw BF16 Q output without rerunning CModel")
    run(cli.parse_args())
