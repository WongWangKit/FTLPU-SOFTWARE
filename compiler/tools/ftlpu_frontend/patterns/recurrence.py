"""Exact FP32 gated delta recurrence with a BF16 output and an FP32 carry."""
import torch

from .matcher import Var, match, op
from ..kernel import tensor_type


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


def gated_delta_region(builder, users, outputs, check_coverage):
    # Check both returns and shared state producers before emitting anything.
    values = [node.meta["val"] for node in users]
    if any(x.ndim != 2 for x in values):
        return None
    t, heads = values[3].shape
    if t not in (1, 32) or values[0].shape[1] % heads or values[2].shape[1] % heads:
        return None
    k, v = values[0].shape[1] // heads, values[2].shape[1] // heads
    shapes = [(t, heads*k), (t, heads*k), (t, heads*v), (t, heads), (t, heads), (heads*k, v)]
    if any(tuple(x.shape) != shape or x.dtype != (torch.bfloat16 if i < 3 else torch.float32)
           for i, (x, shape) in enumerate(zip(values, shapes))):
        return None
    roles = ("query", "key", "value", "decay", "beta", "state")
    try:
        captures, matched = match(recurrence(t, heads, k, v), outputs)
    except ValueError:
        return None
    if any(captures[name] is not user for name, user in zip(roles, users)):
        return None
    check_coverage(set(matched.values()))
    args = [builder.arg(role, user, shape, "bf16" if i < 3 else "f32", "identity")
            for i, (role, user, shape) in enumerate(zip(roles, users, shapes))]
    results = ["activation", "next_state"]
    attrs = f"heads={heads}:i64, key_dim={k}:i64, value_dim={v}:i64"
    builder.emit_results(results, "gated_delta_rule", args,
                         [tensor_type(shapes[2], "bf16"), tensor_type(shapes[5], "f32")], attrs)
    return "gated_delta_rule", results, {"patterns": ["gated_delta_rule"]}
