"""Match closed, pure subgraphs. Their inputs may be shared with arbitrary consumers."""
import math
import operator

import torch

from . import rounded_attention
from .matcher import Var, checked_metadata_assert, match, op


def _norms():
    x, gamma = Var("x"), Var("weight")
    for square in (op("pow.Tensor_Scalar", x, 2), op("mul.Tensor", x, x)):
        mean = op("mean.dim", square, [-1], True)
        inv = op("rsqrt.default", op("add.Tensor", mean, Var("epsilon")))
        norm = op("mul.Tensor", x, inv)
        for args in ((norm, gamma), (gamma, norm)):
            yield op("mul.Tensor", *args)


def _patterns():
    for expr in _norms():
        yield "rms_norm", expr
    act = op("silu.default", Var("gate"))
    yield "swiglu", op("mul.Tensor", act, Var("up"))
    yield "swiglu", op("mul.Tensor", Var("up"), act)
    # Some captures share one widening, others spell it once per use.
    # Both sigmoid and the multiplier must consume the same BF16 gate.
    gate = Var("gate")
    wide = op("to.dtype", gate, torch.float32)
    sigmoid = op("sigmoid.default", op("to.dtype", gate, torch.float32))
    rounded = op("to.dtype", op("mul.Tensor", wide, sigmoid), torch.bfloat16)
    yield "direct_swiglu", op("mul.Tensor", rounded, Var("up"))
    yield "direct_swiglu", op("mul.Tensor", Var("up"), rounded)


def _packed_gate(root, captured, members):
    """Recognize two distinct halves of a closed, BF16 matrix gate."""
    gate, up = captured["gate"], captured["up"]
    if any(not isinstance(n, torch.fx.Node) or n.target != operator.getitem or len(n.args) != 2
           or type(n.args[1]) is not int or any(u not in members and not checked_metadata_assert(u)
                                              for u in n.users) for n in (gate, up)):
        return False
    split = gate.args[0]
    if (not isinstance(split, torch.fx.Node) or split is not up.args[0]
            or split.target != torch.ops.aten.chunk.default or split.args[1:] not in ((2, -1), (2, 1))
            or set(split.users) != {gate, up} or gate.args[1] % 2 == up.args[1] % 2):
        return False
    result = root.meta["val"]
    return (result.ndim == 2 and result.dtype == torch.bfloat16 and
            all(n.meta["val"].shape == result.shape for n in (*members, gate, up)) and
            gate.meta["val"].dtype == up.meta["val"].dtype == torch.bfloat16)


def _l2_rows():
    # Match the FP32 sum and inverse square root before the only BF16
    # rounding boundary. A mean or a norm clamped by max is different.
    x = op("to.dtype", Var("x"), torch.float32)
    norm = op("sum.dim_IntList", op("mul.Tensor", x, x), [-1], True)
    inv = op("rsqrt.default", op("add.Tensor", norm, Var("epsilon")))
    for value in (inv, op("mul.Tensor", inv, Var("scale"))):
        yield "l2_norm", op("to.dtype", op("mul.Tensor", x, value), torch.bfloat16)


def _rounded_matrices():
    # Capture each narrowing separately. In particular a mul then add has
    # two observable RNE boundaries, even when kept in one device frame.
    x = op("to.dtype", Var("x"), torch.float32)
    y = op("to.dtype", Var("y"), torch.float32)
    # An explicit widening on a BF16 scale is independent of the widening
    # on the input. Retain the scale's storage type through the Kernel ABI.
    gain = op("to.dtype", Var("weight"), torch.float32)
    expanded = op("rms_norm.default", x, Var("dims"), gain, Var("epsilon"))
    yield "widened_scale_rms_norm", op("to.dtype", expanded, torch.bfloat16)
    norm = op("rms_norm.default", x, Var("dims"), Var("weight"), Var("epsilon"))
    yield "rounded_rms_norm", op("to.dtype", norm, torch.bfloat16)
    for kind, target in (("rounded_multiply", "mul.Tensor"), ("rounded_add", "add.Tensor")):
        yield kind, op("to.dtype", op(target, x, y), torch.bfloat16)


def _hyper_connections():
    def wide(role):
        return op("to.dtype", Var(role), torch.float32)
    def expand(x, dim=-1):
        return op("unsqueeze.default", x, dim)
    def mul(x, y):
        return op("mul.Tensor", x, y)
    def reduce(x):
        return op("sum.dim_IntList", x, [1])
    pre = reduce(mul(wide("x"), expand(wide("pre"))))
    yield "hc_pre", op("to.dtype", pre, torch.bfloat16)
    post = mul(expand(wide("post")), expand(wide("y"), 1))
    residual = reduce(mul(expand(wide("comb")), expand(wide("x"), 2)))
    yield "hc_post", op("to.dtype", op("add.Tensor", post, residual), torch.bfloat16)


def regions(nodes):
    """Match backwards before emitting anything. Never swallow a shared intermediate."""
    roots, internal = {}, set()
    patterns = {torch.ops.aten.mul.Tensor: list(_patterns()),
                torch.ops.aten.to.dtype: [*_l2_rows(), *_hyper_connections(), *_rounded_matrices()]}
    for kind, expr in rounded_attention.patterns():
        patterns.setdefault(expr.target, []).append((kind, expr))
    for node in reversed(nodes):
        if node in internal:
            continue
        for kind, expr in patterns.get(node.target, ()):
            try:
                captured, matched = match(expr, node)
            except ValueError:
                continue
            members = set(matched.values())
            if any(not checked_metadata_assert(u) for n in members - {node} for u in set(n.users) - members):
                if kind in ("multi_axis_rope", "attention_bshd"):
                    raise ValueError(f"{node.name}: shared {kind} intermediate")
                continue
            if kind in ("multi_axis_rope", "attention_bshd"):
                rounded_attention.validate(kind, captured, node.meta["val"])
            if kind in ("hc_pre", "hc_post") and any(
                    v.meta["val"].dtype != torch.bfloat16 for v in captured.values()):
                continue
            if kind == "l2_norm":
                x, eps, scale = captured["x"], captured["epsilon"], captured.get("scale", 1.)
                if (not isinstance(x, torch.fx.Node) or x.meta["val"].ndim != 2
                        or x.meta["val"].dtype != torch.bfloat16
                        or any(type(v) not in (int, float) or not math.isfinite(v) for v in (eps, scale))
                        or eps <= 0 or any(n.meta["val"].dtype != torch.float32 for n in members - {node})):
                    continue
            if kind in ("widened_scale_rms_norm", "rounded_rms_norm", "rounded_add", "rounded_multiply"):
                widened = kind == "widened_scale_rms_norm"
                if widened:
                    weight = captured["weight"]
                    if not isinstance(weight, torch.fx.Node) or weight.meta["val"].dtype != torch.bfloat16:
                        continue
                    kind = "rounded_rms_norm"
                out = node.meta["val"]
                operands = ("x",) if kind == "rounded_rms_norm" else ("x", "y")
                if (out.ndim != 2 or out.dtype != torch.bfloat16
                        or any(not isinstance(captured[k], torch.fx.Node)
                               or captured[k].meta["val"].dtype != torch.bfloat16
                               or captured[k].meta["val"].shape != out.shape for k in operands)
                        or any(n.meta["val"].dtype != torch.float32 for n in members - {node})):
                    continue
                if kind == "rounded_rms_norm":
                    rounded_attention.validate("widened_scale_rms_norm" if widened else "head_rms_norm",
                                               captured, node.args[0].meta["val"])
            if kind == "head_rms_norm":
                # Drop only the exact BF16 widening of a matrix. Other ranks
                # and dtypes retain the regular ATen RMSNorm lowering.
                x, weight = (captured[k].meta.get("val") if isinstance(captured[k], torch.fx.Node)
                             else None for k in ("x", "weight"))
                if (not isinstance(x, torch.Tensor) or x.ndim != 2 or x.dtype != torch.bfloat16
                        or not isinstance(weight, torch.Tensor) or weight.dtype != torch.float32):
                    continue
                rounded_attention.validate(kind, captured, node.meta["val"])
                kind = "rms_norm"
            elif kind == "rms_norm":
                # Collapsing several BF16 operations would drop intermediate rounding.
                if any(n.meta["val"].dtype != torch.float32 for n in members):
                    continue
                if any(not isinstance(captured[k], torch.fx.Node)
                       or captured[k].meta["val"].dtype != torch.float32 for k in ("x", "weight")):
                    continue
            if kind in ("swiglu", "direct_swiglu"):
                direct = kind == "direct_swiglu"
                packed = _packed_gate(node, captured, members)
                # Physical packing must not select the math. Two independent
                # BF16 matrices have the same SiLU RNE and FP32 product as
                # the packed case. Keep shared/irregular chunk views explicit.
                pair = (captured["gate"], captured["up"])
                y = node.meta["val"]
                independent = (not direct and y.ndim == 2 and y.dtype == torch.bfloat16
                               and all(isinstance(x, torch.fx.Node) and x.target != operator.getitem
                                       and x.meta["val"].dtype == y.dtype and x.meta["val"].shape == y.shape
                                       for x in pair))
                if packed or independent:
                    activation, = (arg for arg in node.args if arg is not captured["up"])
                    inner = members - {node, activation}
                    if activation.meta["val"].dtype != torch.bfloat16 or any(
                            n.meta["val"].dtype != torch.float32 for n in inner):
                        continue
                    captured["activation"] = activation
                    if direct:
                        captured["silu_algorithm"] = "direct_sigmoid"
                    kind = "packed_swiglu" if packed else "swiglu"
                elif direct:
                    continue
            roots[node] = (kind, captured, members)
            internal.update(members - {node})
            break
    return roots, internal
