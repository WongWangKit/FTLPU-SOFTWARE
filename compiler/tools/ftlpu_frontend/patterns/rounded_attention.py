"""Recognize closed ATen regions for head normalization, rotary embedding and attention."""
import math

import torch

from .matcher import Var, op


def _multi_axis_rotary():
    end = torch.iinfo(torch.int64).max
    count, half, width = Var("frequencies"), Var("half"), Var("rotated")
    indices = op("arange.default", count, dtype=torch.float32, device=Var("device"), pin_memory=False)
    exponent = op("div.Tensor", indices, count)
    frequencies = op("reciprocal.default", op("pow.Scalar", Var("theta"), exponent))
    phase = op("mul.Tensor", op("unsqueeze.default", Var("positions"), -1), frequencies)
    angles = op("repeat.default", op("reshape.default", phase, [Var("tokens"), 1, half]), [1, 1, 2])
    cos = op("to.dtype", op("cos.default", angles), torch.bfloat16)
    sin = op("to.dtype", op("sin.default", angles), torch.bfloat16)
    value = op("to.dtype", Var("x"), torch.bfloat16)
    suffix = op("slice.Tensor", value, 2, width, end)
    # torch.export may turn a full-width slice into an alias.
    for front in (op("slice.Tensor", value, 2, 0, width), op("alias.default", value)):
        high = op("neg.default", op("slice.Tensor", front, 2, half, end))
        low = op("slice.Tensor", front, 2, 0, half)
        swap = op("cat.default", [high, low], -1)
        rotation = op("add.Tensor", op("mul.Tensor", front, cos), op("mul.Tensor", swap, sin))
        yield op("cat.default", [rotation, suffix], -1)


def _bshd():
    def wide(name):
        return op("to.dtype", op("transpose.int", Var(name), 1, 2), torch.float32)

    scores = op("matmul.default", wide("q"), op("transpose.int", wide("k"), -2, -1))
    scaled = op("mul.Tensor", scores, Var("scale"))
    probability = op("to.dtype", op("softmax.int", scaled, -1), torch.bfloat16)
    context = op("matmul.default", op("to.dtype", probability, torch.float32), wide("v"))
    return op("transpose.int", op("to.dtype", context, torch.bfloat16), 1, 2)


def patterns():
    yield "head_rms_norm", op("rms_norm.default", op("to.dtype", Var("x"), torch.float32),
                              Var("dims"), Var("weight"), Var("epsilon"))
    for pattern in _multi_axis_rotary():
        yield "multi_axis_rope", pattern
    yield "attention_bshd", _bshd()


def validate(kind, c, result):
    def tensor(key, rank, dtype):
        value = c[key].meta.get("val") if isinstance(c[key], torch.fx.Node) else None
        if not isinstance(value, torch.Tensor) or value.ndim != rank or value.dtype != dtype:
            raise ValueError(f"{kind} expects a rank-{rank} {dtype} tensor for {key}")
        return value

    if kind in ("head_rms_norm", "widened_scale_rms_norm"):
        x = tensor("x", 2, torch.bfloat16)
        gamma = tensor("weight", 1, torch.bfloat16 if kind == "widened_scale_rms_norm" else torch.float32)
        if (not isinstance(c["dims"], (list, tuple)) or tuple(c["dims"]) != gamma.shape
                or gamma.shape != x.shape[-1:]
                or result.dtype != torch.float32 or result.shape != x.shape):
            raise ValueError("expected FP32 head RMSNorm with a matching scale")
    elif kind == "multi_axis_rope":
        x = tensor("x", 3, torch.float32)
        pos = tensor("positions", 2, torch.float32)
        count, theta = c["frequencies"], c["theta"]
        if (type(count) is not int or count <= 0 or pos.shape[0] != x.shape[0]
                or c["device"] != pos.device or c["tokens"] != x.shape[0]
                or c["half"] != pos.shape[1] * count or c["rotated"] != 2 * c["half"]
                or c["rotated"] > x.shape[-1] or result.shape != x.shape
                or result.dtype != torch.bfloat16):
            raise ValueError("inconsistent multi-axis rotary split, positions or frequencies")
        if type(theta) is not float or not math.isfinite(theta) or theta <= 1:
            raise ValueError("expected a finite rotary base greater than one")
    elif kind == "attention_bshd":
        q, k, v = (tensor(key, 4, torch.bfloat16) for key in "qkv")
        if (q.shape[0] != k.shape[0] or q.shape[2:] != k.shape[2:] or k.shape[:3] != v.shape[:3]
                or q.shape[-1] % 32 or v.shape[-1] % 32 or result.dtype != torch.bfloat16
                or result.shape != (*q.shape[:3], v.shape[-1])):
            raise ValueError("incompatible BSHD attention operands")
        if type(c["scale"]) is not float or c["scale"] != q.shape[-1] ** -.5:
            raise ValueError("BSHD attention requires the default inverse-root head scale")
