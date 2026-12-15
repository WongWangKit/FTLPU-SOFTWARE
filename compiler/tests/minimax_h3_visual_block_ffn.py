"""H3 Visual VAE decoder RMSNorm2, gated SiLU MLP, LayerScale and residual."""
import argparse
import json
import math
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from minimax_h3_attention_input_test import file_hash, record_h3_utilization
from minimax_h3_packed_swiglu import hardware_swiglu, packed_swiglu
from minimax_h3_visual_block_case import DEFAULT_TARGET, DEFAULT_WEIGHTS, VAE_RESULTS, load_block
from wan_pre_ffn_test import (
    Graph, ROOT, bf16_bits, compare, execute_graph, hardware_linear, normalized,
    projection_k_page_width, quantize,
)


def rounded(value):
    return value.bfloat16().float()


def checked_projection_page_width(plan, name, reduction_width):
    width = projection_k_page_width(plan, name)
    striped = re.compile(re.escape(name) + r"\.mstripe(\d+)\.")
    page = re.compile(re.escape(name) + r"\.mstripe(\d+)(?:\.columns\d+)?\.kpage(\d+)(?:\.row\d+)?\.page\d+$")
    starts = {}
    for node in plan["nodes"]:
        physical = node["name"]
        stripe = striped.match(physical)
        if stripe:
            observed = starts.setdefault(int(stripe[1]), set())
            match = page.fullmatch(physical)
            if match:
                observed.add(int(match[2]))
    expected = set(range(0, reduction_width, width)) if width else set()
    for offset, observed in starts.items():
        tiled_width = projection_k_page_width(plan, f"{name}.mstripe{offset}")
        if tiled_width != width or observed != expected:
            raise ValueError(f"{name} token stripe {offset} has K pages {sorted(observed)}, "
                             f"expected {sorted(expected)} with logical page width {width}")
    return width


class VisualBlockFFN:
    def __init__(self, store, cfg, tile):
        prefix = "decoder.transformer_blocks.0."
        self.width = cfg["decoder_num_attention_heads"] * cfg["decoder_attention_head_dim"]
        self.eps = cfg["decoder_norm_eps"]
        self.tile = tile
        self.gain = store.read(prefix + "norm2.weight")
        self.scale = store.read(prefix + "scale2")
        self.weights = {}
        self.quantized = {}
        for name, module in (("w1", "ff.net.0.proj"), ("w2", "ff.net.2")):
            weight = store.read(prefix + module + ".weight")
            bias = store.read(prefix + module + ".bias")
            self.weights[name] = (torch.from_numpy(weight), torch.from_numpy(bias))
            self.quantized[name] = (*quantize(weight, tile), bias)
        self.inner = self.weights["w2"][0].shape[1]
        if (self.weights["w1"][0].shape != (2 * self.inner, self.width)
                or self.weights["w2"][0].shape[0] != self.width
                or self.gain.shape != (self.width,) or self.scale.shape != (self.width,)):
            raise ValueError("invalid decoder feed-forward geometry")

    def input_projection(self, graph, hidden):
        _, width = hidden["shape"]
        if width != self.width or hidden["dtype"] != "bf16":
            raise ValueError("the H3 W8A16 FFN takes BF16 post-attention residuals")
        gain = graph.constant("ffn.norm2.weight", self.gain, "f32")
        norm = graph.op("ffn.norm2", "rms_norm", [hidden, gain], f"axis=-1:i64,epsilon={self.eps:.9e}:f32",
                        hidden["shape"], "bf16")
        return graph.linear("ffn.w1", norm, self.quantized["w1"])

    def append(self, graph, hidden):
        rows, width = hidden["shape"]
        packed = self.input_projection(graph, hidden)
        # Diffusers' first FFN projection is [up; gate]. Preserve its physical
        # quantization grid across the split, including the tile at column 8192.
        product = packed_swiglu(graph, packed)
        down = graph.linear("ffn.w2", product, self.quantized["w2"])
        scale = graph.constant("ffn.scale2", bf16_bits(self.scale.reshape(1, width)), "bf16")
        scaled = graph.binary("ffn.layer_scale", down, scale, "multiply", "bf16")
        return graph.binary("ffn.residual", hidden, scaled, "add", "bf16")

    def linear_reference(self, name, x, plan, hardware):
        if not hardware:
            return F.linear(x, *self.weights[name])
        page = checked_projection_page_width(plan, "ffn." + name, x.shape[-1])
        cap = page or math.ceil(x.shape[-1] / self.tile) * self.tile
        return hardware_linear(x, self.quantized[name], self.tile, cap, page_width=page)

    def input_projection_reference(self, hidden, plan, hardware=True):
        if hardware:
            norm = rounded(torch.from_numpy(normalized(hidden.numpy(), self.gain, self.eps, self.tile)))
        else:
            norm = F.rms_norm(hidden, (self.width,), torch.from_numpy(self.gain), self.eps)
        return self.linear_reference("w1", norm, plan, hardware)

    def reference(self, hidden, plan, hardware=True):
        up, gate = self.input_projection_reference(hidden, plan, hardware).chunk(2, dim=-1)
        if hardware:
            down = self.linear_reference("w2", hardware_swiglu(up, gate), plan, hardware)
            return rounded(hidden + rounded(down * rounded(torch.from_numpy(self.scale))))
        down = self.linear_reference("w2", F.silu(gate) * up, plan, hardware)
        return hidden + down * torch.from_numpy(self.scale)


def run(args):
    store, cfg, _, prov, target, tile = load_block(args.weights, args.target)
    ffn = VisualBlockFFN(store, cfg, tile)
    out = (args.out or VAE_RESULTS / "block0_4x16x16" / "ffn").resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.hidden:
        words = np.fromfile(args.hidden, "<u2")
        if words.size != args.tokens * ffn.width:
            raise ValueError("post-attention BF16 boundary has the wrong number of elements")
        values = (words.astype("<u4") << 16).view("<f4").reshape(args.tokens, ffn.width)
        if not np.isfinite(values).all():
            raise ValueError("non-finite post-attention input")
        hidden = torch.from_numpy(values)
    else:
        hidden = rounded(torch.from_numpy(np.random.default_rng(args.seed).standard_normal(
            (args.tokens, ffn.width), dtype=np.float32)))
    graph = Graph(out)
    x = graph.constant("post_attention", bf16_bits(hidden.numpy()), "bf16")
    output = ffn.input_projection(graph, x) if args.endpoint == "w1" else ffn.append(graph, x)
    graph.save([output])
    boundaries = ["norm2", "w1_bias"]
    if args.endpoint == "ffn":
        boundaries.extend(["silu", "gate_times_up", "w2_bias", "scale2", "residual"])
    summary = dict(status="running", scope="Visual VAE decoder block 0 feed-forward from a post-attention residual",
                   endpoint=args.endpoint,
                   model=prov["repo"], revision=prov["revision"], weight_sha256=prov["subset_sha256"],
                   target_sha256=file_hash(args.target), seed=None if args.hidden else args.seed,
                   input_source=str(args.hidden.resolve()) if args.hidden else "fixed random BF16 boundary",
                   input_sha256=file_hash(out / "post_attention.bf16"), input_shape=list(hidden.shape),
                   hidden_width=ffn.inner, output_shape=output["shape"], persistent_state=[], batch_size=1,
                   activation="gated SiLU", fused_w1_order=["up", "gate"], weight_scale_block=tile,
                   norm_epsilon=ffn.eps, storage_dtype="bf16", accumulation_dtype="f32",
                   bf16_outputs=boundaries,
                   atol=2e-5, rtol=0.008, limit_relative_l2=0.001)

    def save():
        tmp = out / "summary.tmp"
        tmp.write_text(json.dumps(summary, indent=2))
        tmp.replace(out / "summary.json")

    save()
    try:
        runtime = execute_graph(args.build, args.target, out, "H3 Visual VAE decoder FFN",
                                progress=True, compile_only=args.compile_only)
        if args.compile_only:
            summary.update(status="compiled", phase="raw-macro issues verified")
            return
        summary["runtime"] = runtime
        summary["compute_utilization"] = record_h3_utilization(out, target, runtime, graph.nodes)
        plan = json.loads((out / "graph_plan.json").read_bytes())
        actual = (np.fromfile(out / "actual.0.bin", "<u2").astype("<u4") << 16).view("<f4")
        if actual.size != math.prod(output["shape"]) or not np.isfinite(actual).all():
            raise ValueError("invalid device FFN output")
        for ref, hw in (("hardware_order_w8", True), ("checkpoint_fp32", False)):
            reference = ffn.input_projection_reference if args.endpoint == "w1" else ffn.reference
            expected = reference(hidden, plan, hw).numpy().reshape(-1)
            if not np.isfinite(expected).all():
                raise ValueError(f"non-finite FFN reference: {ref}")
            summary[ref] = compare(actual, expected, summary["rtol"], summary["atol"])
        check = summary["hardware_order_w8"]
        if check["outside_tolerance"] or check["relative_l2"] > summary["limit_relative_l2"]:
            raise ValueError("FFN exceeds agreed numerical thresholds")
        summary["status"] = "passed"
    except Exception as exc:
        summary.update(status="failed", error=str(exc))
        raise
    finally:
        save()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--endpoint", choices=("ffn", "w1"), default="ffn")
    cli.add_argument("--tokens", type=int, default=1029)
    cli.add_argument("--hidden", type=Path, help="BF16 [tokens,2048] post-attention input, e.g. actual.0.bin")
    cli.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    cli.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    cli.add_argument("--build", type=Path, default=ROOT / "build-max")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--compile-only", action="store_true")
    cli.add_argument("--seed", type=int, default=20261130)
    args = cli.parse_args()
    if args.tokens < 1 or ((args.tokens != 1029 or args.endpoint != "ffn") and args.out is None):
        cli.error("positive token count required; set --out for alternate sizes or projection diagnostics")
    torch.set_num_threads(2)
    with torch.inference_mode():
        run(args)
