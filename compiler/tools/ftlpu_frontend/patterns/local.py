"""Match closed, pure subgraphs. Their inputs may be shared with arbitrary consumers."""
import operator

import torch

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
                torch.ops.aten.to.dtype: list(_hyper_connections())}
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
                continue
            if kind in ("hc_pre", "hc_post") and any(
                    v.meta["val"].dtype != torch.bfloat16 for v in captured.values()):
                continue
            if kind == "rms_norm":
                # Collapsing several BF16 operations would drop intermediate rounding.
                if any(n.meta["val"].dtype != torch.float32 for n in members):
                    continue
                if any(not isinstance(captured[k], torch.fx.Node)
                       or captured[k].meta["val"].dtype != torch.float32 for k in ("x", "weight")):
                    continue
            if kind in ("swiglu", "direct_swiglu"):
                direct = kind == "direct_swiglu"
                if _packed_gate(node, captured, members):
                    activation, = (arg for arg in node.args if arg is not captured["up"])
                    inner = members - {node, activation}
                    if activation.meta["val"].dtype != torch.bfloat16 or any(
                            n.meta["val"].dtype != torch.float32 for n in inner):
                        continue
                    captured["activation"] = activation
                    if direct:
                        captured["silu_algorithm"] = "direct_sigmoid"
                    kind = "packed_swiglu"
                elif direct:
                    continue
            roots[node] = (kind, captured, members)
            internal.update(members - {node})
            break
    return roots, internal
