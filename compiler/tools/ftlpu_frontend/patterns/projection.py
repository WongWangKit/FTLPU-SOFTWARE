"""Prove a static weight dequantization before binding its codes and scales."""
import torch

from .matcher import Var, checked_metadata_assert, match, op


def block_projections(nodes):
    aten = torch.ops.aten
    for node in nodes:
        groups = 1
        if node.target == aten.linear.default and len(node.args) == 2:
            weight = node.args[1]
        elif (node.target == aten.reshape.default and node.args[0].target == aten.transpose.int
              and node.args[0].args[0].target == aten.bmm.default):
            rhs = node.args[0].args[0].args[1]
            if rhs.target != aten.transpose.int or rhs.args[0].target != aten.reshape.default:
                continue
            groups = rhs.meta["val"].shape[0]
            weight = rhs.args[0].args[0]
        else:
            continue
        if weight.target != aten.to.dtype or weight.args[0].target != aten.mul.Tensor:
            continue
        product = weight.args[0]
        scales = product.args[1]
        alias = isinstance(scales, torch.fx.Node) and scales.target == aten.alias.default
        if alias:
            scales = scales.args[0]
        while isinstance(scales, torch.fx.Node) and scales.target == aten.slice.Tensor:
            scales = scales.args[0]
        if not isinstance(scales, torch.fx.Node) or scales.target != aten.repeat_interleave.self_int:
            continue
        block = scales.args[1]
        if type(block) is not int or block <= 0 or weight.meta["val"].ndim != 2:
            continue
        n, k = weight.meta["val"].shape
        s = op("to.dtype", op("to.dtype", Var("scales"), torch.bfloat16), torch.float32)
        for axis in range(2):
            s = op("repeat_interleave.self_int", s, block, axis)
        for axis, size in enumerate((n, k)):
            if size % block:
                s = op("slice.Tensor", s, axis, 0, size)
        if alias:
            s = op("alias.default", s)
        dequant = op("mul.Tensor", op("to.dtype", Var("codes"), torch.float32), s)
        w = op("to.dtype", dequant, torch.bfloat16)
        if groups == 1:
            pattern = op("linear.default", Var("x"), w)
        else:
            m = node.meta["val"].shape[0]
            a = op("transpose.int", op("reshape.default", Var("x"), [m, groups, k]), 0, 1)
            b = op("transpose.int", op("reshape.default", w, [groups, n//groups, k]), 1, 2)
            pattern = op("reshape.default", op("transpose.int", op("bmm.default", a, b), 0, 1), [m, n])
        try:
            captures, matched = match(pattern, node)
        except ValueError:
            continue
        members = set(matched.values())
        codes, scales = captures["codes"], captures["scales"]
        if any(x.op != "placeholder" for x in (codes, scales)):
            continue
        if any(not checked_metadata_assert(u) for x in (members - {node}) | {codes, scales}
               for u in set(x.users) - members):
            continue
        if codes.meta["val"].shape != (n, k) or scales.meta["val"].shape != (
                (n+block-1)//block, (k+block-1)//block):
            raise ValueError(f"{node.name}: invalid weight scale grid")
        yield node, ("block_linear", dict(**captures, block=block, groups=groups), members | {codes, scales})
