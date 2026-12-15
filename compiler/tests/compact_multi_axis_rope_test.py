"""Validate planar partial RoPE when a superlane word splits a head."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from minimax_h3_joint_attention_test import rotate
from wan_pre_ffn_test import ROOT, Graph, bf16_bits, compare, execute_graph


def run(args):
    shape = (257, 8, 48)
    frequencies = 6
    theta = 100.0
    generator = np.random.default_rng(20261201)
    x = torch.from_numpy(generator.standard_normal(shape, dtype=np.float32)).bfloat16().float().numpy()
    positions = generator.integers(-99, 100, size=(shape[0], 3)).astype(np.float32) / 16
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    g = Graph(output)
    value = g.constant("input", bf16_bits(x), "bf16")
    pos = g.constant("positions", positions, "f32")
    y = g.op("test.rope", "multi_axis_rope", [value, pos],
             f"frequencies_per_axis={frequencies}:i64,theta={theta:.9e}:f32", shape, "bf16")
    g.save([y])
    ref = rotate(x, positions, frequencies, theta, True)
    bf16_bits(ref).tofile(output / "expected.bf16")
    report = dict(status="prepared", shape=shape, axes=3, frequencies_per_axis=frequencies,
                  rotary_width=36, unchanged_tail_width=12, seed=20261201)
    try:
        if args.prepare_only:
            return
        report["runtime"] = execute_graph(args.build, args.target, output, "Compact planar partial RoPE", progress=True)
        actual = (np.fromfile(output / "actual.0.bin", "<u2").astype("<u4") << 16).view("<f4").reshape(shape)
        for name, a, b in (("all", actual, ref), ("word_split_head", actual[:,6], ref[:,6]),
                           ("last_token", actual[-1], ref[-1])):
            report[name] = compare(a.ravel(), b.ravel(), .008, 2e-5)
        report["passthrough_mismatches"] = int(np.count_nonzero(actual[...,36:] != x[...,36:]))
        if report["all"]["outside_tolerance"] or report["all"]["relative_l2"] > .001 or report["passthrough_mismatches"]:
            raise ValueError("compact multi-axis RoPE exceeds BF16 tolerances")
        report["status"] = "passed"
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        (output / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=Path, default=ROOT.parent/"FTLPU-CMODEL/config/ftlpu-max.json")
    p.add_argument("--build", type=Path, default=ROOT/"build-max")
    p.add_argument("--out", type=Path, default=ROOT/"build-max/compact_multi_axis_rope")
    p.add_argument("--prepare-only", action="store_true")
    torch.set_num_threads(2)
    run(p.parse_args())
