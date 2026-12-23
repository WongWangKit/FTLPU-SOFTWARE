"""Match closed, pure subgraphs. Their inputs may be shared with arbitrary consumers."""
import torch

from .matcher import Var, match, op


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


def regions(nodes):
    """Match backwards before emitting anything. Never swallow a shared intermediate."""
    roots, internal = {}, set()
    patterns = list(_patterns())
    for node in reversed(nodes):
        if node in internal or node.target != torch.ops.aten.mul.Tensor:
            continue
        for kind, expr in patterns:
            try:
                captured, matched = match(expr, node)
            except ValueError:
                continue
            members = set(matched.values())
            if any(set(n.users) - members for n in members - {node}):
                continue
            if kind == "rms_norm":
                # Collapsing several BF16 operations would drop intermediate rounding.
                if any(n.meta["val"].dtype != torch.float32 for n in members):
                    continue
                if any(not isinstance(captured[k], torch.fx.Node)
                       or captured[k].meta["val"].dtype != torch.float32 for k in ("x", "weight")):
                    continue
            roots[node] = (kind, captured, members)
            internal.update(members - {node})
            break
    return roots, internal
