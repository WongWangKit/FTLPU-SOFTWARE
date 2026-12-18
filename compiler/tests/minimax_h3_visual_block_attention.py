"""MiniMax H3 visual decoder attention, from pre-norm input through the scaled residual."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from minimax_h3_joint_attention_test import context, rotate
from wan_pre_ffn_test import bf16_bits, hardware_linear, normalized, projection_k_page_width, quantize


PREFIX = "decoder.transformer_blocks.0."


def geometry(cfg, source, grid):
    opt = source["vit_decoder_kwargs"]
    heads, dim = opt["heads"], opt["dim_head"]
    if (opt["norm_type"] != "rms_norm" or opt["qk_norm_type"] != "rms_norm"
            or not opt["norm_affine"] or opt["qk_norm_affine"] or source["causal_decoder"]):
        raise ValueError("expected affine pre-RMSNorm, non-affine Q/K RMSNorm and full visual attention")
    rotary_dim = int(dim * opt["rope_dim_ratio"])
    if rotary_dim % 6 or not 0 < rotary_dim <= dim or len(grid) != 3 or min(grid) < 1:
        raise ValueError("invalid visual rotary geometry")
    registers = cfg["decoder_num_register_tokens"]
    return (math.prod(grid) + registers + 1, heads, dim, rotary_dim // 6,
            opt["rope_theta"], cfg["decoder_norm_eps"], registers + 1)


def rotary_coordinates(grid, suffix, dtype):
    """Angular (T,H,W) positions used by RotaryEmbeddingND(use_angle=True)."""
    axes = []
    for length in grid:
        centers = torch.arange(0.5, length, dtype=dtype)
        axes.append(2 * (centers / length) - 1)
    xyz = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    xyz = torch.cat([xyz, xyz.new_zeros(suffix, 3)])
    return (xyz * (2 * math.pi)).float().numpy()


def visual_linear(graph, label, value, store, tile):
    weight = store.read(PREFIX + label + ".weight")
    bias = store.read(PREFIX + label + ".bias")
    return graph.linear("visual." + label, value, (*quantize(weight, tile), bias))


def build_qkv(graph, hidden, store, cfg, source_cfg, grid, tile, start=0, *, q_only=False):
    total, h, d, freq, theta, eps, suffix = geometry(cfg, source_cfg, grid)
    s = hidden["shape"][0]
    width = h * d
    if (list(hidden["shape"]) != [s, width] or hidden["dtype"] != "bf16"
            or start < 0 or start + s > total):
        raise ValueError("expected BF16 video, register and CLS token rows")
    norm_attr = f"axis=-1:i64,epsilon={eps:.9e}:f32"
    g = graph.constant("visual.norm1.weight", store.read(PREFIX + "norm1.weight"), "f32")
    x = graph.op("visual.norm1", "rms_norm", [hidden, g], norm_attr, [s, width], "bf16")
    pos = graph.constant("visual.rope.positions", rotary_coordinates(grid, suffix, torch.bfloat16)[start:start+s], "f32")
    ones = graph.constant("visual.head_norm.weight", np.ones(d, dtype="<f4"), "f32")
    qkv = []
    for tag in (("q",) if q_only else ("q", "k", "v")):
        name = "visual." + tag
        projected = visual_linear(graph, "attn.to_" + tag, x, store, tile)
        if tag != "v":
            rows = graph.reshape(name + ".rows", projected, [s*h, d])
            norm = graph.op(name + ".norm", "rms_norm", [rows, ones], norm_attr, [s*h, d], "bf16")
            norm = graph.reshape(name + ".heads", norm, [s,h,d])
            projected = graph.op(name + ".rope", "multi_axis_rope", [norm, pos],
                                 f"frequencies_per_axis={freq}:i64,theta={theta:.9e}:f32", [s,h,d], "bf16")
        qkv.append(graph.reshape(name + ".batch", projected, [1,s,h,d]))
    return qkv


def build_attention_output(graph, hidden, attention, store, tile):
    s, width = hidden["shape"]
    out = visual_linear(graph, "attn.to_out.0", graph.reshape("visual.context", attention, [s,width]), store, tile)
    scale = graph.constant("visual.scale1", bf16_bits(store.read(PREFIX + "scale1").reshape(1,width)), "bf16")
    def binary(name, left, right, kind):
        return graph.op(name, "vector_alu", [left, right],
                        f'kind="{kind}",use_immediate=false,immediate=0.0:f32,reduce=false,ftlpu.vector_require_fp32',
                        [s,width], "bf16")
    return binary("visual.residual1", hidden, binary("visual.attn.scaled", out, scale, "multiply"), "add")


def build_attention(graph, hidden, store, cfg, source_cfg, grid, tile=320):
    if hidden["shape"][0] != geometry(cfg, source_cfg, grid)[0]:
        raise ValueError("full visual attention requires all tokens")
    qkv = build_qkv(graph, hidden, store, cfg, source_cfg, grid, tile)
    return build_attention_output(graph, hidden, graph.attention("visual.attention", *qkv, "bf16"), store, tile)


def linear_reference(label, value, store, plan, tile, hardware):
    weight = store.read(PREFIX + label + ".weight")
    bias = store.read(PREFIX + label + ".bias")
    if not hardware:
        return F.linear(value, torch.from_numpy(weight), torch.from_numpy(bias))
    page = projection_k_page_width(plan, "visual." + label)
    return hardware_linear(value, (*quantize(weight, tile), bias), tile,
                           page or math.ceil(value.shape[-1]/tile)*tile, page_width=page)


def attention_output_reference(hidden, ctx, store, plan, tile, hardware):
    def narrow(x):
        return x.bfloat16().float() if hardware else x
    out = linear_reference("attn.to_out.0", narrow(ctx.reshape(hidden.shape)), store, plan, tile, hardware)
    scale = narrow(torch.from_numpy(store.read(PREFIX + "scale1")).reshape(1, -1))
    return narrow(hidden + narrow(out * scale))


def reference_attention(hidden, store, cfg, source_cfg, grid, plan, tile=320, hardware=True, *,
                        qkv_only=False, start=0, q_only=False):
    total, h, d, freq, theta, eps, suffix = geometry(cfg, source_cfg, grid)
    s = hidden.shape[0]
    if start < 0 or start+s > total or (not (q_only or qkv_only) and s != total):
        raise ValueError("invalid visual attention reference token range")
    width = h*d
    def narrow(x):
        return x.bfloat16().float() if hardware else x
    def rms(x, gamma):
        if hardware:
            return torch.from_numpy(normalized(x.numpy(), gamma, eps, tile))
        return F.rms_norm(x, (x.shape[-1],), torch.from_numpy(gamma), eps)
    hidden = torch.as_tensor(hidden).float().reshape(s, width)
    x = narrow(rms(hidden, store.read(PREFIX + "norm1.weight")))
    pos = rotary_coordinates(grid, suffix, torch.bfloat16 if hardware else torch.float32)[start:start+s]
    qkv = []
    for tag in (("q",) if q_only else ("q", "k", "v")):
        y = linear_reference("attn.to_" + tag, x, store, plan, tile, hardware).reshape(s,h,d)
        if tag != "v":
            norm = rms(y.reshape(-1,d), np.ones(d, dtype="<f4")).reshape(s,h,d)
            y = torch.from_numpy(rotate(norm.numpy(), pos, freq, theta, hardware))
        qkv.append(y.numpy())
    if q_only or qkv_only:
        return tuple(qkv)
    ctx = torch.from_numpy(context(*qkv, tile, hardware)).reshape(s,width)
    return attention_output_reference(hidden, ctx, store, plan, tile, hardware)
