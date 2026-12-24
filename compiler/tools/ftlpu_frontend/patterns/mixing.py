"""Closed mHC coefficient computation, including every Sinkhorn update."""
import math

import torch

from .matcher import Var, checked_metadata_assert, match, op


def _mix(t, h, d, iterations):
    def wide(x):
        return op("to.dtype", x, torch.float32)

    def narrow(x):
        return op("to.dtype", x, torch.bfloat16)

    def mul(x, y):
        return op("mul.Tensor", x, y)

    def add(x, y):
        return op("add.Tensor", x, y)

    x = wide(op("reshape.default", Var("x"), [t, h*d]))
    inv = op("rsqrt.default", add(op("mean.dim", mul(x, x), [-1], True), Var("norm_eps")))
    proj = narrow(mul(op("linear.default", x, wide(Var("weight"))), inv))
    parts = [h, h, h*h]
    fields = op("split_with_sizes.default", wide(proj), parts, 1)
    bias = op("split_with_sizes.default", wide(Var("base")), parts)
    scale = wide(Var("scale"))
    eps = Var("eps")

    def field(i):
        product = mul(op("getitem", fields, i), op("select.int", scale, 0, i))
        return add(product, op("getitem", bias, i))

    pre = narrow(add(op("sigmoid.default", field(0)), eps))
    post = narrow(mul(op("sigmoid.default", field(1)), 2))
    comb = add(op("softmax.int", op("reshape.default", field(2), [t, h, h]), -1), eps)
    for i in range(2*iterations-1):
        total = op("sum.dim_IntList", comb, [-2 + i % 2], True)
        comb = op("div.Tensor", comb, add(total, eps))
    return pre, post, narrow(comb), proj


def mixing_regions(nodes):
    aten = torch.ops.aten
    candidates = [n for n in nodes if n.target == aten.to.dtype and n.args[1:] == (torch.bfloat16,)]
    for comb in candidates:
        shape = comb.meta["val"].shape
        if len(shape) != 3 or shape[1] != shape[2]:
            continue
        t, h, _ = shape
        cursor, reductions = comb.args[0], 0
        while cursor.target == aten.div.Tensor:
            reductions += 1
            cursor = cursor.args[0]
        if reductions % 2 != 1 or reductions > 127:
            continue
        iterations = (reductions+1)//2
        # Use the projection's own consumers. Never group independent branches
        # simply because two sublayers have identical dimensions.
        for proj in candidates:
            if proj.meta["val"].shape != (t, h*(h+2)) or proj.args[0].target != aten.mul.Tensor:
                continue
            linear = proj.args[0].args[0]
            if linear.target != aten.linear.default:
                continue
            d = linear.args[0].meta["val"].shape[-1] // h
            pattern = _mix(t, h, d, iterations)
            try:
                match((pattern[2], pattern[3]), (comb, proj))
                pair = []
                for expr in pattern[:2]:
                    pair.append(next(n for n in candidates if n.meta["val"].shape == (t, h)
                                     and _matches((expr, pattern[3]), (n, proj))))
                exits = (*pair, comb, proj)
                captured, matched = match(pattern, exits)
            except (ValueError, StopIteration):
                continue
            members = set(matched.values())
            if any(not checked_metadata_assert(u) for n in members - set(exits) for u in set(n.users)-members):
                continue
            inputs = tuple(captured[key] for key in ("x", "weight", "scale", "base"))
            eps, norm_eps = captured["eps"], captured["norm_eps"]
            if (any(n.meta["val"].dtype != torch.bfloat16 for n in inputs)
                    or not all(type(v) is float and math.isfinite(v) and v > 0 for v in (eps, norm_eps))):
                continue
            attrs = f"iterations={iterations}:i64,epsilon={eps:.9e}:f32,norm_epsilon={norm_eps:.9e}:f32"
            yield exits, inputs, members, "hc_mixes", attrs
            break


def _matches(pattern, nodes):
    try:
        match(pattern, nodes)
        return True
    except ValueError:
        return False
