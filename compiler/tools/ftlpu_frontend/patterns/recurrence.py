"""Exact FP32 gated delta recurrence with a BF16 output and an FP32 carry."""
import torch

from .matcher import Var, checked_metadata_assert, match, op


def recurrence(tokens, heads, k, v):
    def activation(name, dim):
        return op("to.dtype", op("reshape.default", Var(name), [tokens, heads, dim]), torch.float32)

    q, key, value = activation("query", k), activation("key", k), activation("value", v)
    carry = op("reshape.default", Var("state"), [heads, k, v])
    rows = []
    for i in range(tokens):
        def row(x):
            return op("select.int", x, 0, i)

        decay = op("reshape.default", row(Var("decay")), [heads, 1, 1])
        scaled = op("mul.Tensor", carry, decay)
        column = op("unsqueeze.default", row(key), -1)
        remembered = op("sum.dim_IntList", op("mul.Tensor", scaled, column), [1])
        residual = op("sub.Tensor", row(value), remembered)
        delta = op("mul.Tensor", residual, op("unsqueeze.default", row(Var("beta")), -1))
        correction = op("mul.Tensor", column, op("unsqueeze.default", delta, 1))
        carry = op("add.Tensor", scaled, correction)
        weighted = op("mul.Tensor", carry, op("unsqueeze.default", row(q), -1))
        rows.append(op("sum.dim_IntList", weighted, [1]))
    flat = op("reshape.default", op("stack.default", rows), [tokens, heads * v])
    return op("to.dtype", flat, torch.bfloat16), op("reshape.default", carry, [heads * k, v])


def recurrent_regions(nodes):
    """Anchor at the stacked readout and prove both exits of the same scan."""
    aten = torch.ops.aten
    roles = ("query", "key", "value", "decay", "beta", "state")
    for y in nodes:
        if y.target != aten.to.dtype or y.args[1:] != (torch.bfloat16,):
            continue
        flat = y.args[0]
        if flat.target != aten.reshape.default or flat.args[0].target != aten.stack.default:
            continue
        stack = flat.args[0]
        if stack.meta["val"].ndim != 3:
            continue
        t, h, v = stack.meta["val"].shape
        last = stack.args[0][-1]
        if last.target != aten.sum.dim_IntList or last.args[0].target != aten.mul.Tensor:
            continue
        carry = last.args[0].args[0]
        if carry.target != aten.add.Tensor or carry.meta["val"].ndim != 3:
            continue
        k = carry.meta["val"].shape[1]
        exits = [n for n in carry.users if n.target == aten.reshape.default]
        if len(exits) != 1:
            continue
        state, = exits
        try:
            captures, matched = match(recurrence(t, h, k, v), (y, state))
        except ValueError:
            continue
        inputs = tuple(captures[r] for r in roles)
        shapes = [(t, h*k), (t, h*k), (t, h*v), (t, h), (t, h), (h*k, v)]
        if any(not isinstance(n, torch.fx.Node) or tuple(n.meta["val"].shape) != s
               or n.meta["val"].dtype != (torch.bfloat16 if i < 3 else torch.float32)
               for i, (n, s) in enumerate(zip(inputs, shapes))):
            continue
        members = set(matched.values())
        if any(not checked_metadata_assert(user)
               for n in members - {y, state} for user in set(n.users) - members):
            continue
        attrs = f"heads={h}:i64, key_dim={k}:i64, value_dim={v}:i64"
        yield (y, state), inputs, members, "gated_delta_rule", attrs
