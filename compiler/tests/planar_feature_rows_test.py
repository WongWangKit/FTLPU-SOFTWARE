"""A pointwise producer feeds RoPE through two different logical views."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from minimax_h3_joint_attention_test import rotate
from wan_pre_ffn_test import Graph, ROOT, bf16_bits, execute_graph


def exercise(build, target, out, feature_major):
    out.mkdir(parents=True, exist_ok=True)
    geometry = json.loads(target.read_text(encoding="utf-8-sig"))["topology"]
    word = geometry["tiles_per_slice"] * geometry["lanes_per_tile"]
    tokens, heads, dim = 4, 2, 8
    rng = np.random.default_rng(631)
    matrix = torch.from_numpy(rng.standard_normal((dim, word), dtype=np.float32)).bfloat16().float().numpy()
    graph = Graph(out)
    indices = [feature * word + row if feature_major else row * word + feature
               for row in range(tokens * heads) for feature in range(dim)]
    segments = []
    for feature in range(dim):
        x = graph.constant(f"word{feature}", bf16_bits(matrix[feature:feature + 1]), "bf16")
        doubled = graph.op(f"double{feature}", "vector_alu", [x, x],
                           'kind="multiply",use_immediate=true,immediate=2.0:f32,reduce=false',
                           x["shape"], "bf16")
        positions = [i for i, index in enumerate(indices) if index // word == feature]
        segments.append(dict(node=doubled["node"], output=0, positions=positions,
                             indices=[indices[i] % word for i in positions]))
    shape = [tokens, heads, dim]
    view = dict(shape=shape, dtype="bf16", segments=segments)
    pos = np.arange(tokens, dtype="<f4")[:, None]
    theta = 100.0
    y = graph.op("rope", "multi_axis_rope", [view, graph.constant("positions", pos, "f32")],
                 f"frequencies_per_axis=4:i64,theta={theta:.9e}:f32", shape, "bf16")
    graph.save([y])
    execute_graph(build, target, out, "RoPE planar feature layout")
    plan = json.loads((out / "graph_plan.json").read_bytes())
    matched = any(s["selected"] == "feature_word_view" for s in plan["strategy_selections"])
    if matched != feature_major:
        raise AssertionError("feature-word layout must follow the element mapping")
    logical = (2 * matrix.ravel()[indices]).reshape(shape)
    expected = bf16_bits(rotate(logical, pos, 4, theta, True)).ravel()
    np.testing.assert_array_equal(np.fromfile(out / "actual.0.bin", "<u2"), expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build-max")
    parser.add_argument("--target", type=Path, default=ROOT.parent / "FTLPU-CMODEL/config/ftlpu-max.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for name, feature_major in (("feature_major", True), ("row_major", False)):
        exercise(args.build.resolve(), args.target.resolve(), args.out.resolve() / name, feature_major)
