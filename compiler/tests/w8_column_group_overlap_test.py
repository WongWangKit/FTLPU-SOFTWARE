"""Check single-K W8 WS bank reuse across three output-column batches on LPU-MAX."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import torch

from linear_projection_multitile_runtime_test import intersection_cycles, pipeline_metrics
from minimax_h3_attention_input_test import record_h3_utilization
from wan_pre_ffn_test import Graph, ROOT, bf16_bits, execute_graph, hardware_linear, quantize


def run(args, rows):
    target = json.loads(args.target.read_text(encoding="utf-8-sig"))
    topo = target["topology"]
    tile = topo["tiles_per_slice"] * topo["lanes_per_tile"]
    k, n = 24, 9 * tile - 7
    rng = np.random.default_rng(421)
    inputs = torch.from_numpy(rng.standard_normal((rows, k), dtype=np.float32)).bfloat16().float()
    weight = rng.standard_normal((n, k), dtype=np.float32)
    bias = rng.standard_normal(n, dtype=np.float32)
    params = (*quantize(weight, tile), bias)
    out = (args.out / f"m{rows}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    graph = Graph(out)
    x = graph.constant("activation", bf16_bits(inputs.numpy()), "bf16")
    graph.save([graph.linear("projection", x, params)])
    runtime = execute_graph(args.build, args.target, out, "W8 output-column batches")
    expected = hardware_linear(inputs, params, tile, tile)
    actual = np.fromfile(out / "actual.0.bin", dtype="<u2").reshape(rows, n)
    np.testing.assert_array_equal(actual, bf16_bits(expected.numpy()))

    csv_path = out / "runtime.pipeline.csv"
    timing = pipeline_metrics(csv_path)
    local = timing["weight_load_compute_overlap_cycles"]
    compute = timing["compute_spans"]
    twins = {side: intersection_cycles(compute[f"MXM.{side}0.Compute"],
                                       compute[f"MXM.{side}1.Compute"]) for side in ("W", "E")}
    with csv_path.open(newline="", encoding="utf-8") as source:
        banks = [int(re.search(r"\bbuffer=(\d+)", row["detail"]).group(1))
                 for row in csv.DictReader(source) if row["resource"] == "MXM.E0.Compute"]
    assert banks == ([0, 1, 0] if rows > 1 else [0, 0, 0]), banks
    if rows == 1:
        assert not any(local.values()), local
    else:
        assert all(local[unit] > 0 for unit in ("MXM.E0", "MXM.E1", "MXM.W0", "MXM.W1")), local
        assert min(twins.values()) > 0, twins
    usage = record_h3_utilization(out, target, runtime, graph.nodes)
    summary = dict(passed=True, rows=rows, k=k, n=n, max_abs=0, runtime=runtime,
                   compute_utilization=usage,
                   e0_compute_banks=banks, weight_load_compute_overlap_cycles=local,
                   same_side_compute_overlap_cycles=twins)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build", type=Path, default=ROOT / "build-max")
    cli.add_argument("--target", type=Path, default=ROOT.parent / "FTLPU-CMODEL/config/ftlpu-max.json")
    cli.add_argument("--out", type=Path, default=ROOT / "build-max/tests/w8_column_groups")
    cli.add_argument("--rows", type=int, choices=(1, 32), nargs="+", default=[32, 1])
    args = cli.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        for rows in args.rows:
            run(args, rows)
