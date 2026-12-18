"""Check BF16 attention with a ragged key tail or one full fused probability tile."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from minimax_h3_joint_attention_test import context
from wan_pre_ffn_test import Graph, ROOT, bf16_bits, execute_graph
from native_attention_reference import native_context


def attention_reference(inputs, out, config, word):
    manifest = out / "runtime_icu_programs/native_images.csv"
    if manifest.exists():
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            formats = {row["format"] for row in csv.DictReader(stream)}
        if {"NMX2", "NVX1"} <= formats:
            return native_context(*inputs, word, config["topology"]["lanes_per_tile"])
    return context(*inputs, word, True)


def run(build, target, out, full_tile=False):
    config = json.loads(target.read_text(encoding="utf-8-sig"))
    topology = config["topology"]
    word = topology["tiles_per_slice"] * topology["lanes_per_tile"] * config["mem"]["bytes_per_lane"]
    out = out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(7124)
    graph = Graph(out)
    inputs, operands = [], []
    queries, keys = (word, word) if full_tile else (9, word + 7)
    for name, rows in zip(("q", "k", "v"), (queries, keys, keys)):
        values = torch.from_numpy(rng.standard_normal((rows, 1, 64), dtype=np.float32)).bfloat16().float().numpy()
        inputs.append(values)
        operands.append(graph.constant(name, bf16_bits(values[None]), "bf16"))
    graph.save([graph.attention("attention", *operands, "bf16")])
    title = "BF16 attention, full probability tile" if full_tile else "BF16 attention, ragged second key tile"
    runtime = execute_graph(build, target, out, title)
    expected = bf16_bits(attention_reference(inputs, out, config, word)).reshape(-1)
    actual = np.fromfile(out / "actual.0.bin", dtype="<u2")
    np.testing.assert_array_equal(actual, expected)
    nodes = json.loads((out / "graph_plan.json").read_bytes())["nodes"]
    direct = sum(n.get("vxm_sxm_direct_transpose") is True for n in nodes)
    if full_tile and direct != 1:
        raise AssertionError(f"expected one VXM→SXM probability tile, found {direct}")
    report = dict(status="passed", seed=7124, queries=queries, keys=keys, head_dim=64,
                  elements=actual.size, mismatches=0, direct_transposes=direct, runtime=runtime)
    (out / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build-max")
    parser.add_argument("--target", type=Path, default=ROOT.parent / "FTLPU-CMODEL/config/ftlpu-max.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--full-tile", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.build, args.target, args.out, args.full_tile)
