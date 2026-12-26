"""Recognize closed ATen block dequantization and preserve both BF16 casts."""
import torch
from torch.fx import Node

from .matcher import Var, checked_metadata_assert, match, op
from ..block_linear import scale_grid_shape
from ..kernel import tensor_type


def _weight_patterns():
    scale = op("to.dtype", op("to.dtype", Var("scales"), torch.bfloat16), torch.float32)
    rows = op("repeat_interleave.self_int", scale, Var("block"), 0)
    full = op("repeat_interleave.self_int", rows, Var("block"), 1)
    codes = op("to.dtype", Var("codes"), torch.float32)
    # A no-op [:n, :k] can survive capture as an alias of the complete grid.
    yield op("to.dtype", op("mul.Tensor", codes, op("alias.default", full)), torch.bfloat16)
    # torch.export can omit a slice when the corresponding dimension is aligned.
    for h in (full, op("slice.Tensor", full, 0, 0, Var("n"))):
        for grid in (h, op("slice.Tensor", h, 1, 0, Var("k"))):
            yield op("to.dtype", op("mul.Tensor", codes, grid), torch.bfloat16)
    # Capture the two separate crop boundaries, even when the scale tensor
    # would have exactly the same shape under whole-matrix quantization.
    halves = op("reshape.default", full, [2, -1, Var("padded_k")])
    for base in (halves, op("alias.default", halves),
                 op("slice.Tensor", halves, 0, 0, torch.iinfo(torch.int64).max)):
        for h in (base, op("slice.Tensor", base, 1, 0, Var("half"))):
            for grid in (h, op("slice.Tensor", h, 2, 0, Var("k"))):
                joined = op("reshape.default", grid, [Var("rows"), Var("cols")])
                yield op("to.dtype", op("mul.Tensor", codes, joined), torch.bfloat16)


def regions(nodes, bindings):
    roots, internal = {}, set()
    patterns = list(_weight_patterns())
    for node in nodes:
        aten = torch.ops.aten
        wide = False
        if node.target == aten.linear.default and len(node.args) == 2 and not node.kwargs:
            groups = 1
            wide = node.meta["val"].dtype == torch.float32
            if wide:
                x = op("to.dtype", Var("x"), torch.float32)
                choices = (op("linear.default", x, op("to.dtype", w, torch.float32)) for w in patterns)
            else:
                choices = (op("linear.default", Var("x"), w) for w in patterns)
        elif (node.target == aten.reshape.default and node.args[0].target == aten.transpose.int
              and node.args[0].args[0].target == aten.bmm.default):
            rhs = node.args[0].args[0].args[1].meta["val"]
            groups, k, per_group = rhs.shape
            m = node.meta["val"].shape[0]
            a = op("transpose.int", op("reshape.default", Var("x"), [m, groups, k]), 0, 1)
            def grouped(w):
                b = op("transpose.int", op("reshape.default", w, [groups, per_group, k]), 1, 2)
                return op("reshape.default", op("transpose.int", op("bmm.default", a, b), 0, 1),
                          [m, groups*per_group])
            choices = (grouped(w) for w in patterns)
        else:
            continue
        for pattern in choices:
            try:
                c, matched = match(pattern, node)
            except ValueError:
                continue
            block, codes, scales = c["block"], c["codes"], c["scales"]
            if any(not isinstance(t, Node) or t not in bindings.placeholders or
                   bindings.placeholders[t].kind.name not in ("BUFFER", "PARAMETER", "CONSTANT_TENSOR")
                   for t in (codes, scales)):
                raise ValueError(f"{node.name}: block weights and scales must be captured constants")
            w, s = codes.meta["val"], scales.meta["val"]
            fp8 = w.dtype == torch.float8_e4m3fn and s.dtype == torch.float8_e8m0fnu
            if type(block) is not int or w.ndim != 2 or block <= 0:
                raise ValueError(f"{node.name}: invalid block projection")
            if wide and (w.dtype != torch.int8 or not isinstance(c["x"], Node)
                         or c["x"].meta["val"].dtype != torch.bfloat16):
                raise ValueError(f"{node.name}: expected BF16 activation and INT8 block weights for FP32 output")
            if fp8:
                if block != 32 or "padded_k" in c or w.shape[0] % (64*groups) or w.shape[1] % 32:
                    raise ValueError(f"{node.name}: invalid grouped FP8 block projection")
            elif (w.dtype != torch.int8 or s.dtype != torch.float32 or groups != 1
                  or block not in (32, 64, 320) or ("padded_k" in c and block == 64)):
                raise ValueError(f"{node.name}: invalid INT8 block projection")
            n, k = w.shape
            independent = "padded_k" in c
            grid = scale_grid_shape(w.shape, block, independent)
            if tuple(s.shape) != grid:
                raise ValueError(f"{node.name}: invalid block scale grid")
            if independent and (c["rows"], c["cols"], c["padded_k"]) != (n, k, grid[1] * block):
                raise ValueError(f"{node.name}: invalid independent scale reshape")
            row_extent = ("half", n // 2) if independent else ("n", n)
            for axis, size in (row_extent, ("k", k)):
                if c.get(axis, size) != size or (size % block and axis not in c):
                    raise ValueError(f"{node.name}: block crop does not preserve the weight shape")
            members = set(matched.values()) - {node}
            for part in members:
                if any(u is not node and u not in members and not checked_metadata_assert(u)
                       for u in part.users):
                    raise ValueError(f"{node.name}: shared block dequantization intermediate")
            roots[node] = (codes, scales, block, independent, groups, c["x"], wide)
            internal.update(members | {codes, scales})
            break
    for part in internal:
        if part.op == "placeholder" and any(
                u not in internal and not checked_metadata_assert(u) for u in part.users):
            raise ValueError(f"{part.name}: shared raw weight or scale has an unsupported consumer")
    return roots, internal


def emit(ctx, node, region, spec):
    from block_weight_quantization import scale_attributes

    codes, scales, block, independent, groups, source, wide = region
    x = ctx.values[source]
    n, k = codes.meta["val"].shape
    if (len(x["shape"]) != 2 or x["shape"][1] != groups*k or x["dtype"] != "bf16"
            or spec != dict(shape=[x["shape"][0], n], dtype="f32" if wide else "bf16")):
        raise ValueError("block Linear expects BF16 [M,K] and matching [M,N] output")
    b = ctx.builder
    def tensor(t):
        val = t.meta["val"]
        return b.bindings.tensor(ctx.program, t, b.bindings.placeholders[t].kind.name, val.dtype, val.shape)
    grid = tensor(scales).cpu()
    effective = grid.bfloat16().float()
    if not (torch.isfinite(effective) & (effective > 0)).all():
        raise ValueError("block scales must be finite and positive in BF16")
    if codes.meta["val"].dtype == torch.float8_e4m3fn:
        payload = tensor(codes)
        if not torch.isfinite(payload.float()).all():
            raise ValueError("nonfinite E4M3FN weights")
        def bind(src, data, dtype):
            name = b.arg(f"arg{len(b.args)}", src, list(data.shape), dtype, "identity", data)
            return dict(ssa=name, shape=list(data.shape), dtype=dtype)
        w = bind(codes, payload, "f8E4M3FN")
        scale = bind(scales, grid, "f8E8M0FNU")
        ctx.patterns.append(dict(kind="block_fp8_projection", root=node.name, groups=groups, block=block))
        return ctx.op(node.name, "block_fp8_projection", [x, w, scale],
                      f'quantize_activation=false,groups={groups}:i64', **spec)
    name = f"arg{len(b.args)}"
    semantics = {"independent_halves": True} if independent else {}
    b.bindings.record(name, [codes, scales], [k, n], "i8",
                      "transpose INT8 [N,K] to [K,N], FP32 scales in N-major block order",
                      tensor(codes).T, block_size=block, scale_shape=list(grid.shape), **semantics)
    b.declare(name, tensor_type([k, n], "i8"))
    m = x["shape"][0]
    attrs = f'm={m}:i64,k={k}:i64,n={n}:i64,unit="MXM",' + scale_attributes(grid.numpy())
    if independent:
        attrs += ",ftlpu.rhs_independent_halves"
    else:
        attrs += f",rhs_block_size={block}:i64"
    acc = ctx.op(node.name, "matmul", [x, {"ssa": name}], attrs, [m, n], "f32")
    if wide:
        semantics["output_dtype"] = "f32"
    ctx.patterns.append(dict(kind="block_linear", root=node.name, block=block, weight=name, **semantics))
    if wide:
        return acc
    return ctx.op(node.name + ".bf16", "vector_alu", [acc, acc],
                  'kind="cast",use_immediate=true,immediate=0.0:f32,reduce=false', **spec)
