"""Match closed, pure subgraphs. Their inputs may be shared with arbitrary consumers."""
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
            roots[node] = (kind, captured, members)
            internal.update(members - {node})
            break
    return roots, internal
