"""Execute H3 Visual VAE block-0 noncausal attention from a fixed Q/K/V boundary."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from minimax_h3_visual_block_attention import context, reference_attention
from minimax_h3_visual_block_case import (
    DEFAULT_TARGET, DEFAULT_WEIGHTS, VAE_RESULTS, canonical_input, load_block,
)
from minimax_h3_attention_input_test import file_hash, record_h3_utilization
from wan_pre_ffn_test import ROOT, Graph, bf16_bits, compare, execute_graph


def run(grid, build):
    store, cfg, source, prov, target, tile = load_block(DEFAULT_WEIGHTS, DEFAULT_TARGET)
    hidden = canonical_input(grid)
    out = VAE_RESULTS / ("block0_" + "x".join(map(str, grid))) / "context"
    out.mkdir(parents=True, exist_ok=True)
    report = dict(status="running", stage="visual decoder block 0 noncausal attention core",
                  grid=grid, revision=prov["revision"], subset_sha256=prov["subset_sha256"],
                  output_dtype="bf16", operands="BF16 Q/K/V/P; FP32 accumulators and softmax",
                  input="BF16 Q/K after headwise RMSNorm and RoPE; BF16 V after projection and bias",
                  input_source="CPU hardware-order W8 reference on accepted post-embedding boundary",
                  persistent_state=[], atol=2e-5, rtol=.008, relative_l2_limit=.001)
    def save():
        (out / "summary.json").write_text(json.dumps(report, indent=2))
    save()
    try:
        qkv = reference_attention(hidden, store, cfg, source, grid, {"nodes":[]},
                                  tile=tile, hardware=True, qkv_only=True)
        graph = Graph(out)
        operands = [graph.constant(name, bf16_bits(value[None]), "bf16")
                    for name, value in zip(("q","k","v"), qkv)]
        report["input_sha256"] = {name:file_hash(out / (name+".bf16")) for name in ("q","k","v")}
        report["input_shape"] = [1, *qkv[0].shape]
        graph.save([graph.attention("visual.attention", *operands, "bf16")])
        save()
        runtime = execute_graph(build, DEFAULT_TARGET, out, "H3 Visual decoder noncausal attention core", progress=True)
        report["runtime"] = runtime
        report["compute_utilization"] = record_h3_utilization(out, target, runtime, graph.nodes)
        bits = np.fromfile(out / "actual.0.bin", "<u2")
        actual = (bits.astype("<u4") << 16).view("<f4").reshape(qkv[0].shape)
        for key, hw in (("hardware_order",True),("fp32_on_same_boundary",False)):
            ref = torch.from_numpy(context(*qkv, tile, hw))
            ref = (ref.bfloat16().float() if hw else ref).numpy()
            report[key] = compare(actual.ravel(), ref.ravel(), report["rtol"], report["atol"])
        result = report["hardware_order"]
        if result["outside_tolerance"] or result["relative_l2"] > report["relative_l2_limit"]:
            raise ValueError("device context differs from the hardware-order reference")
        report["status"] = "passed"
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, nargs=3, default=(2,2,3))
    parser.add_argument("--build", type=Path, default=ROOT/"build-max")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        run(tuple(args.grid), args.build)
