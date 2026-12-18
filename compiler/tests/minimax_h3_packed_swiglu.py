"""Logical graph and independent VXM reference for the H3 [value; gate] activation."""
import numpy as np
import torch

from wan_pre_ffn_test import lookup


def packed_swiglu(graph, packed):
    rows, channels = packed["shape"]
    if channels % 2 or packed["dtype"] != "bf16":
        raise ValueError("expected BF16 value and gate planes of equal width")
    inner = channels // 2
    planes = graph.reshape("ffn.split_channels", packed, [rows, 2, inner])
    planes = graph.op("ffn.split_order", "transpose", [planes], "permutation=array<i64: 1,0,2>",
                      [2, rows, inner], "bf16")
    planes = graph.reshape("ffn.two_inputs", planes, [2, rows * inner])

    def section(name, offset):
        part = graph.op(name + ".slice", "slice_rows", [planes], f"offset={offset}:i64",
                        [1, rows * inner], "bf16")
        return graph.reshape(name, part, [rows, inner])

    up, gate = section("ffn.up", 0), section("ffn.gate", 1)
    active = graph.op("ffn.silu", "vector_alu", [gate, gate],
                      'kind="silu",use_immediate=true,immediate=0.0:f32,reduce=false',
                      gate["shape"], "bf16")
    return graph.binary("ffn.product", active, up, "multiply", "bf16")


def hardware_swiglu(up, gate, *, native=False):
    x = gate.numpy()
    if native:
        from native_vector_reference import native_silu
        silu = torch.from_numpy(native_silu(x)).bfloat16().float()
        return (silu * up).bfloat16().float()
    half = lookup(-np.abs(x * np.float32(.5)), "exp")
    t = half * half
    denom = np.float32(1) + t
    seed = lookup(denom, "reciprocal")
    inv = seed * (np.float32(2) - denom * seed)
    # The last FP32 ALU in the numerator chain adds positive zero. IEEE
    # round-to-nearest gives +0 when the preceding maximum returned -0.
    numerator = np.maximum(x, x * t) + np.float32(0)
    silu = torch.from_numpy(numerator * inv).bfloat16().float()
    return (silu * up).bfloat16().float()
