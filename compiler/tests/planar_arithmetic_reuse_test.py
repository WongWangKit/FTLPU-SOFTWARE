"""Exercise the public graph paths for range-scaled LayerNorm, softmax and adjacent-pair RoPE."""
import argparse
import json
from pathlib import Path

import numpy as np

from wan_pre_ffn_test import Graph, bf16_bits, compare, execute_graph, normalized


def make_case(case, graph, word):
    rng = np.random.default_rng(41202)
    if case == "layernorm":
        x = rng.standard_normal((11, word + 7), dtype=np.float32)
        x[0] = 1.0
        x[1] *= 1e-7
        x[2] *= 1e6
        gain, shift = (rng.uniform(.5, 1.5, x.shape[1]).astype("f4") for _ in range(2))
        args = [graph.constant(n, v, "f32") for n, v in (("x", x), ("gain", gain), ("shift", shift))]
        y = graph.op("norm", "layer_norm", args, "epsilon=1.0e-20:f32", x.shape, "f32")
        return y, normalized(x, gain, 1e-20, word, shift), "f32"
    if case == "softmax":
        x = rng.standard_normal((11, word + 7), dtype=np.float32) * 3
        x[0] = 0
        arg = graph.constant("scores", x, "f32")
        y = graph.op("prob", "softmax", [arg], "axis=-1:i64, scale=0.5:f32, causal=false", x.shape, "f32")
        scores = x.astype("f8") * .5
        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        return y, (exp / exp.sum(axis=1, keepdims=True)).astype("f4"), "f32"
    # A 32-feature rotary region exercises the general adjacent-pair path.
    bits = bf16_bits(rng.standard_normal((32, 1, 64), dtype=np.float32))
    x = (bits.astype("<u4") << 16).view("<f4")
    arg = graph.constant("x", bits, "bf16")
    attrs = ("heads=1:i64, head_dim=64:i64, theta=10000.0:f32, interleaved=true, "
             "rotary_dim=32:i64, rotary_offset=32:i64, position_offset=5:i64")
    y = graph.op("rotate", "rope", [arg], attrs, x.shape, "bf16")
    angle = ((5 + np.arange(32, dtype="f4"))[:, None]
             / np.power(np.float32(10000.), np.arange(0, 32, 2, dtype="f4") / 32))
    cos, sin = np.cos(angle), np.sin(angle)
    even, odd = x[:, 0, 32::2], x[:, 0, 33::2]
    expected = x.copy()
    expected[:, 0, 32::2] = even * cos - odd * sin
    expected[:, 0, 33::2] = odd * cos + even * sin
    return y, (bf16_bits(expected).astype("<u4") << 16).view("<f4"), "bf16"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("layernorm", "softmax", "rope"), required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(args.target.read_text(encoding="utf-8-sig"))
    word = cfg["topology"]["tiles_per_slice"] * cfg["topology"]["lanes_per_tile"] * cfg["mem"]["bytes_per_lane"]
    graph = Graph(out)
    y, expected, dtype = make_case(args.case, graph, word)
    graph.save([y])
    runtime = execute_graph(args.build, args.target, out, args.case, connected=args.case == "rope")
    if dtype == "bf16":
        bits = np.fromfile(out / "actual.0.bin", "<u2")
        actual = (bits.astype("<u4") << 16).view("<f4")
        np.testing.assert_array_equal(actual.reshape(expected.shape)[:, :, :32], expected[:, :, :32])
    else:
        actual = np.fromfile(out / "actual.0.bin", "<f4")
    errors = compare(actual, expected.ravel(), .008, 2e-5)
    passed = np.isfinite(actual).all() and not errors["outside_tolerance"] and errors["relative_l2"] <= .001
    result = dict(status="passed" if passed else "failed", case=args.case, shape=expected.shape,
                  numerical=errors, runtime=runtime)
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    if not passed:
        raise AssertionError(errors)


if __name__ == "__main__":
    main()
