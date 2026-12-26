"""Exact interleaved suffix RoPE and shared-KV attention with per-head sinks."""
import math

import torch

from .matcher import Var, match, op, checked_metadata_assert


def _rotary(t, h, d, r, device, inverse):
    def axis(n):
        return op("arange.default", n, dtype=torch.float32, device=device, pin_memory=False)

    def mul(a, b):
        return op("mul.Tensor", a, b)

    pos = op("add.Tensor", mul(axis(t), Var("stride")), Var("position"))
    freq = op("neg.default", mul(axis(r//2), 2.0/r))
    angles = mul(op("reshape.default", pos, [t, 1, 1]), op("pow.Scalar", Var("theta"), freq))
    c, s = op("cos.default", angles), op("sin.default", angles)
    if inverse:
        s = op("neg.default", s)
    parts = op("split_with_sizes.default", Var("x"), [d-r, r], 2)
    tail = op("to.dtype", op("getitem", parts, 1), torch.float32)
    pair = op("unbind.int", op("reshape.default", tail, [t, h, r//2, 2]), -1)
    a, b = op("getitem", pair, 0), op("getitem", pair, 1)
    even = op("sub.Tensor", mul(a, c), mul(b, s))
    odd = op("add.Tensor", mul(a, s), mul(b, c))
    result = op("reshape.default", op("stack.default", [even, odd], -1), [t, h, r])
    return op("cat.default", [op("getitem", parts, 0), op("to.dtype", result, torch.bfloat16)], 2)


def _attention(batch, t, h, d, device, positioned, window):
    def operand(name):
        return op("to.dtype", op("transpose.int", Var(name), 1, 2), torch.float32)

    q, k = operand("q"), operand("k")
    scores = op("matmul.default", q, op("transpose.int", k, 2, 3))
    scores = op("mul.Tensor", scores, d**-.5)
    if positioned or window:
        row = op("unsqueeze.default", op("arange.default", t, device=device, pin_memory=False), 1)
        if positioned:
            row = op("add.Tensor", row, Var("position"))
        col = op("arange.default", Var("n"), device=device, pin_memory=False)
        mask = op("gt.Tensor", col, row)
        if window:
            past = op("le.Tensor", col, op("sub.Tensor", row, Var("window")))
            mask = op("__or__.Tensor", mask, past)
        scores = op("masked_fill.Scalar", scores, mask, -torch.inf)
    sink = op("reshape.default", Var("sinks"), [1, h, 1, 1])
    sink = op("expand.default", sink, [batch, h, t, 1])
    probs = op("softmax.int", op("cat.default", [scores, sink], 3), -1)
    probs = op("narrow.default", probs, 3, 0, Var("n"))
    return op("to.dtype", op("transpose.int", op("matmul.default", probs, k), 1, 2), torch.bfloat16)


def attention_regions(nodes):
    aten = torch.ops.aten
    for n in nodes:
        val = n.meta.get("val")
        if not isinstance(val, torch.Tensor) or val.dtype != torch.bfloat16:
            continue
        if n.target == aten.cat.default and val.ndim == 3 and len(n.args[0]) == 2:
            t, h, d = val.shape
            r = n.args[0][1].meta["val"].shape[-1]
            if not 0 < r < d or r % 2:
                continue
            kind = "rope"
            choices = [(_rotary(t, h, d, r, val.device, inv), inv) for inv in (False, True)]
        elif n.target == aten.to.dtype and val.ndim == 4:
            batch, t, h, d = val.shape
            kind = "dense_attention"
            choices = [(_attention(batch, t, h, d, val.device, positioned, window), window)
                       for positioned in (False, True) for window in (False, True)]
        else:
            continue
        for pattern, flag in choices:
            try:
                c, matched = match(pattern, n)
            except ValueError:
                continue
            members = set(matched.values())
            if kind == "rope":
                if (c["x"].meta["val"].dtype != torch.bfloat16 or type(c["position"]) is not int
                        or c["position"] < 0 or type(c["stride"]) is not int or c["stride"] not in (0, 1)
                        or type(c["theta"]) is not float or not math.isfinite(c["theta"]) or c["theta"] <= 0):
                    continue
                c.update(width=r, inverse=flag)
            else:
                k, sink = c["k"].meta["val"], c["sinks"]
                if (k.shape != (batch, c["n"], 1, d) or k.dtype != torch.bfloat16
                        or c["q"].meta["val"].dtype != torch.bfloat16 or sink.op != "placeholder"
                        or (flag and (type(c["window"]) is not int or c["window"] <= 0))
                        or type(c.get("position", 0)) is not int or not 0 <= c.get("position", 0) <= c["n"]-t):
                    continue
                members.add(sink)
            if not any(not checked_metadata_assert(u) for m in members - {n} for u in set(m.users)-members):
                yield n, (kind, c, members)
                break
