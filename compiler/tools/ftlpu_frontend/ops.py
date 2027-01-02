"""Static ATen rules shared by every capture source."""
import math
import operator

import torch

from .kernel import tensor_type


aten = torch.ops.aten
RULES = {}


def register(*targets):
    def install(fn):
        for target in targets:
            if target in RULES:
                raise ValueError(f"duplicate ATen handler for {target}")
            RULES[target] = fn
        return fn
    return install


def spec_of(value):
    if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
        raise ValueError("expected a dense tensor")
    if not value.ndim or any(type(d) is not int or d <= 0 for d in value.shape):
        raise ValueError("expected positive static tensor dimensions")
    dtype = {torch.bfloat16: "bf16", torch.float32: "f32"}.get(value.dtype)
    if dtype is None:
        raise ValueError(f"expected BF16 or FP32, got {value.dtype}")
    return dict(shape=list(value.shape), dtype=dtype)


class Operators:
    def __init__(self, builder, attention_precision):
        self.builder = builder
        self.values = {}
        self.attention_precision = attention_precision

    def op(self, name, op, args, attrs, shape, dtype):
        result = f"v{len(self.builder.lines)}"
        self.builder.emit(result, op, [a["ssa"] for a in args], tensor_type(shape, dtype), attrs)
        self.builder.origins[result] = name
        return dict(ssa=result, shape=list(shape), dtype=dtype)

    def lower(self, node, spec):
        fn = RULES.get(node.target)
        if fn is None:
            raise ValueError("unsupported ATen operator")
        if node.kwargs and node.target != aten.scaled_dot_product_attention.default:
            if node.target != aten.add.Tensor or node.kwargs != {"alpha": 1}:
                raise ValueError(f"unsupported keyword arguments {node.kwargs}")
        return fn(self, node, spec)

    def is_dot_widening(self, node, spec):
        """Only fold an exact BF16 -> FP32 widening consumed exclusively by dots."""
        if node.target == aten.to.dtype:
            if node.args[1:] != (torch.float32,) or node.kwargs:
                return False
        elif node.target == aten._to_copy.default:
            if len(node.args) != 1 or node.kwargs != {"dtype": torch.float32}:
                return False
        else:
            return False
        source = self.values[node.args[0]]
        return (source["dtype"] == "bf16" and spec == dict(shape=source["shape"], dtype="f32")
                and bool(node.users) and all(u.target in (aten.mm.default, aten.matmul.default)
                                            for u in node.users))

    def reshape(self, name, a, shape):
        return self.op(name, "reshape", [a], "", shape, a["dtype"])

    def attention(self, name, q, k, v, dtype, *, causal=False, query_position=0):
        shape = q["shape"]
        attrs = (f'scale={shape[-1]**-.5:.9e}:f32,causal={str(causal).lower()},'
                 f'query_position={query_position}:i64,operand_precision="bf16_qkp"')
        return self.op(name, "flash_attention", [q, k, v], attrs, [*shape[:-1], v["shape"][-1]], dtype)

    def permute(self, name, x, order):
        if sorted(order) != list(range(len(x["shape"]))):
            raise ValueError("invalid transpose permutation")
        attrs = "permutation=array<i64: " + ", ".join(map(str, order)) + ">"
        return self.op(name, "transpose", [x], attrs, [x["shape"][i] for i in order], x["dtype"])

    @register(aten.chunk.default, aten.split.Tensor, aten.split_with_sizes.default)
    def chunk(self, node, specs):
        source, count, *axis = node.args
        x = self.values[source]
        shape, dtype = x["shape"], x["dtype"]
        dim = axis[0] if axis else 0
        if len(axis) > 1 or type(dim) is not int or not -len(shape) <= dim < len(shape):
            raise ValueError("invalid static chunk dimension")
        dim %= len(shape)
        size = shape[dim]
        if node.target == aten.split_with_sizes.default:
            if not count or any(type(k) is not int or k <= 0 for k in count) or sum(count) != size:
                raise ValueError("invalid split sizes")
            extents = list(count)
        else:
            if type(count) is not int or count <= 0:
                raise ValueError("chunk requires a positive static count")
            step = count if node.target == aten.split.Tensor else (size + count - 1) // count
            extents = [min(step, size-i) for i in range(0, size, step)]
        # PyTorch may produce fewer parts than requested, including a short final part.
        parts = len(extents)
        if len(specs) != parts:
            raise ValueError("chunk result count disagrees with exported metadata")
        used = set()
        for user in node.users:
            if (user.op != "call_function" or user.target != operator.getitem or user.kwargs
                    or len(user.args) != 2 or user.args[0] is not node or type(user.args[1]) is not int
                    or not -parts <= user.args[1] < parts):
                raise ValueError("chunk requires static, in-range getitem users")
            if user.users:
                used.add(user.args[1] % parts)

        # Represent a part as contiguous matrix rows. Equal splits expose a
        # single row per part, so a packed gate shares one logical transpose.
        outer, inner = math.prod(shape[:dim]), math.prod(shape[dim + 1:])
        block = extents[0] if dim and len(set(extents)) == 1 else 1
        rows, width = size // block, block * inner
        matrix = x
        if dim:
            matrix = self.reshape(node.name, matrix, [outer, rows, width])
            matrix = self.permute(node.name, matrix, [1, 0, 2])
        if matrix["shape"] != [rows, outer * width]:
            matrix = self.reshape(node.name, matrix, [rows, outer * width])
        results = []
        for i, spec in enumerate(specs):
            start, extent = sum(extents[:i]), extents[i]
            output = [*shape[:dim], extent, *shape[dim+1:]]
            if spec != dict(shape=output, dtype=dtype):
                raise ValueError(f"invalid exported type for chunk result {i}")
            if i not in used:
                results.append(spec)
                continue
            height = extent // block
            name = f"{node.name}.{i}"
            value = self.op(name, "slice_rows", [matrix], f"offset={start // block}:i64",
                            [height, outer * width], dtype)
            if dim and height > 1:
                value = self.reshape(name, value, [height, outer, width])
                value = self.permute(name, value, [1, 0, 2])
            if value["shape"] != output:
                value = self.reshape(name, value, output)
            results.append(value)
        return tuple(results)

    @register(operator.getitem)
    def getitem(self, node, spec):
        source, index = node.args
        items = self.values[source]
        if not isinstance(items, tuple) or type(index) is not int:
            raise ValueError("expected static tuple indexing")
        return items[index]

    @register(aten.linear.default, aten.mm.default, aten.matmul.default)
    def projection(self, node, spec):
        x, w = (self.values[arg] for arg in node.args[:2])
        name = node.name
        if len(x["shape"]) < 2 or len(w["shape"]) != 2 or w["dtype"] != x["dtype"]:
            raise ValueError("expected input rank >= 2 and matching matrix weight")
        bias = None
        if node.target == aten.linear.default:
            w = self.permute(name + ".weight", w, [1, 0])
            if len(node.args) == 3 and node.args[2] is not None:
                bias = self.values[node.args[2]]
        leading, k = x["shape"][:-1], x["shape"][-1]
        m = math.prod(leading)
        inner, n = w["shape"]
        if inner != k:
            raise ValueError("incompatible matrix dimensions")
        bf16 = x["dtype"] == "bf16"
        if bf16 and spec["dtype"] == "f32" and k % 32:
            raise ValueError("BF16 projection requires K divisible by 32")
        if len(leading) > 1:
            x = self.reshape(name + ".flatten", x, [m, k])
        attrs = f'm={m}:i64,k={k}:i64,n={n}:i64,unit="MXM",rhs_scale=1.0:f32'
        if bf16 and k % 32 == 0:
            attrs += ',mxm_precision="bf16"'
        # Fused Linear rounds after bias. A separate mm and add keep the mm result type.
        dtype = spec["dtype"]
        result = self.op(name, "matmul", [x, w], attrs, [m, n], "f32" if bias else dtype)
        if bias:
            if bias["shape"] != [n] or bias["dtype"] != x["dtype"]:
                raise ValueError("Linear bias must be a matching vector of length N")
            result = self.op(name + ".bias", "bias_add", [result, bias], "", [m, n], dtype)
        if len(leading) > 1:
            result = self.reshape(name + ".restore", result, [*leading, n])
        return result

    @register(aten.scaled_dot_product_attention.default)
    def sdpa(self, node, spec):
        args = node.args
        opts = dict(zip(("attn_mask", "dropout_p", "is_causal"), args[3:]))
        opts.update(node.kwargs)
        if len(args) > 6 or opts.keys() - {"attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa"}:
            raise ValueError("unsupported SDPA options")
        if self.attention_precision != "bf16_qkp":
            raise ValueError("SDPA requires explicit attention_precision='bf16_qkp' (BF16 probabilities)")
        if opts.get("attn_mask") is not None or opts.get("dropout_p", 0) != 0 or opts.get("scale") is not None:
            raise ValueError("SDPA supports no mask, zero dropout and default scale only")
        q, k, v = (self.values[a] for a in args[:3])
        if any(len(x["shape"]) != 4 or x["dtype"] != "bf16" or x["shape"][-1] % 32 for x in (q, k, v)):
            raise ValueError("SDPA requires BF16 [B,H,T,D] with D divisible by 32")
        if (len({x["shape"][0] for x in (q, k, v)}) != 1 or k["shape"][:3] != v["shape"][:3]
                or q["shape"][3] != k["shape"][3] or q["shape"][1] % k["shape"][1]
                or (q["shape"][1] != k["shape"][1] and not opts.get("enable_gqa", False))):
            raise ValueError("SDPA batch, head or width mismatch; broadcasting is unsupported")
        order = [0, 2, 1, 3]
        operands = [self.permute(node.name+"."+key, x, order) for key, x in zip("qkv", (q, k, v))]
        result = self.attention(node.name, *operands, "bf16", causal=opts.get("is_causal", False))
        return self.permute(node.name+".output", result, order)

    @register(aten.t.default, aten.numpy_T.default, aten.transpose.int, aten.permute.default,
              aten.view.default, aten.reshape.default, aten.unsqueeze.default)
    def shape_op(self, node, spec):
        name, args, op = node.name, node.args, node.target
        x = self.values[args[0]]
        rank = len(x["shape"])
        if op in (aten.t.default, aten.numpy_T.default) and rank == 2:
            return self.permute(name, x, [1, 0])
        if op == aten.transpose.int:
            order = list(range(rank))
            a, b = args[1:3]
            order[a], order[b] = order[b], order[a]
            return self.permute(name, x, order)
        if op == aten.permute.default:
            return self.permute(name, x, [i % rank for i in args[1]])
        if op in (aten.view.default, aten.reshape.default, aten.unsqueeze.default):
            if math.prod(spec["shape"]) != math.prod(x["shape"]):
                raise ValueError("reshape changes the element count")
            return self.reshape(name, x, spec["shape"])
        raise ValueError("unsupported transpose rank")

    def indexed(self, name, operands, sources, indices, spec):
        if any(x["dtype"] != spec["dtype"] for x in operands):
            raise ValueError("indexed view requires matching dtypes")
        attrs = ",".join(f"{key}=array<i64: {','.join(map(str, values))}>"
                         for key, values in (("sources", sources), ("indices", indices)))
        return self.op(name, "indexed_view", operands, attrs, **spec)

    @register(aten.repeat_interleave.self_int)
    def repeat_heads(self, node, spec):
        x = self.values[node.args[0]]
        repeats, dim = node.args[1:]
        if (len(x["shape"]) != 3 or dim not in (1, -2)
                or type(repeats) is not int or repeats < 1):
            raise ValueError("expected static [tokens, heads, channels] head repetition")
        tokens, heads, width = x["shape"]
        indices = [i * width + c for i in range(tokens * heads)
                   for _ in range(repeats) for c in range(width)]
        return self.indexed(node.name, [x], [0] * len(indices), indices, spec)

    @register(aten.expand.default)
    def broadcast_rows(self, node, spec):
        x = self.values[node.args[0]]
        if (len(node.args) != 2 or len(spec["shape"]) != 2
                or x["shape"] != [1, spec["shape"][1]]):
            raise ValueError("expected a single row expanded along the first dimension")
        rows, cols = spec["shape"]
        return self.indexed(node.name, [x], (0 for _ in range(rows*cols)),
                            (j for _ in range(rows) for j in range(cols)), spec)

    @register(aten.cat.default)
    def concat_rows(self, node, spec):
        values = [self.values[v] for v in node.args[0]]
        dim = node.args[1] if len(node.args) > 1 else 0
        if len(spec["shape"]) != 2 or dim not in (0, -2):
            raise ValueError("expected row concatenation of matrices")
        sizes = [math.prod(x["shape"]) for x in values]
        return self.indexed(node.name, values, (i for i, n in enumerate(sizes) for _ in range(n)),
                            (j for n in sizes for j in range(n)), spec)

    @register(aten.slice.Tensor)
    def slice_rows(self, node, spec):
        x = self.values[node.args[0]]
        dim, start, stop, step = [*node.args[1:], *(0, None, None, 1)[len(node.args)-1:]]
        if len(x["shape"]) != 2 or dim not in (0, -2) or step != 1:
            raise ValueError("expected a contiguous matrix row slice")
        first, _, _ = slice(start, stop).indices(x["shape"][0])
        return self.op(node.name, "slice_rows", [x], f"offset={first}:i64", **spec)

    @register(aten.conv1d.default)
    def depthwise(self, node, spec):
        # A valid depthwise convolution over [history, current] has the
        # same live rows as causal convolution after its warm-up prefix.
        x, w = (self.values[v] for v in node.args[:2])
        bias, stride, padding, dilation, groups = [
            *node.args[2:], *(None, [1], [0], [1], 1)[len(node.args)-2:]]
        if (len(x["shape"]) != 3 or x["shape"][:2] != [1, groups]
                or w["shape"][:2] != [groups, 1] or bias is not None
                or stride != [1] or padding != [0] or dilation != [1]
                or x["dtype"] != "bf16" or w["dtype"] != x["dtype"]):
            raise ValueError("expected valid BF16 depthwise Conv1d with unit stride and dilation")
        tokens, taps = x["shape"][2], w["shape"][2]
        rows = self.permute(node.name, self.reshape(node.name, x, [groups, tokens]), [1, 0])
        weight = self.reshape(node.name, w, [groups, taps])
        attrs = f'activation="none",causal=true,kernel_size={taps}:i64'
        y = self.op(node.name, "depthwise_conv1d", [rows, weight], attrs, rows["shape"], x["dtype"])
        y = self.op(node.name, "slice_rows", [y], f"offset={taps-1}:i64",
                    [tokens-taps+1, groups], x["dtype"])
        return self.reshape(node.name, self.permute(node.name, y, [1, 0]), spec["shape"])

    @register(aten.slice_scatter.default)
    def update_rows(self, node, spec):
        x, patch = (self.values[a] for a in node.args[:2])
        dim, start, stop, step = [*node.args[2:], *(0, None, None, 1)[len(node.args)-2:]]
        if (dim != 0 or step != 1 or len(x["shape"]) != 2 or type(start) is not int or
                type(stop) is not int or not 0 <= start < stop <= x["shape"][0] or
                patch["shape"] != [stop-start, x["shape"][1]] or patch["dtype"] != x["dtype"]):
            raise ValueError("expected a contiguous in-bounds row update")
        return self.op(node.name, "update_rows", [x, patch], f"offset={start}:i64", **spec)

    @register(aten.softmax.int)
    def softmax(self, node, spec):
        x = self.values[node.args[0]]
        if (len(x["shape"]) != 2 or node.args[1] not in (-1, 1)
                or x["dtype"] != "f32" or spec["dtype"] != "f32"):
            raise ValueError("Softmax requires rank-2 FP32 and the last axis")
        return self.op(node.name, "softmax", [x], "axis=-1:i64,scale=1.0:f32,causal=false", **spec)

    @register(aten.sigmoid.default, aten.softplus.default, aten.exp.default)
    def unary_fp32(self, node, spec):
        x = self.values[node.args[0]]
        if len(spec["shape"]) != 2 or x["dtype"] != "f32" or spec["dtype"] != "f32":
            raise ValueError("gate functions require FP32 matrices")
        if len(node.args) != 1 or node.kwargs:
            raise ValueError("expected default unary function parameters")
        kind = {aten.sigmoid.default: "sigmoid", aten.softplus.default: "softplus",
                aten.exp.default: "exp"}[node.target]
        attrs = f'kind="{kind}",use_immediate=true,immediate=0.0:f32,reduce=false'
        return self.op(node.name, "vector_alu", [x, x], attrs, **spec)

    @register(aten.to.dtype)
    def narrow_matrix(self, node, spec):
        x = self.values[node.args[0]]
        if (node.args[1:] != (torch.bfloat16,) or x["dtype"] != "f32"
                or len(x["shape"]) != 2 or spec != dict(shape=x["shape"], dtype="bf16")):
            raise ValueError("unsupported ATen operator for this conversion, expected FP32 to BF16 matrix narrowing")
        return self.op(node.name, "vector_alu", [x, x],
                       'kind="cast",use_immediate=true,immediate=0.0:f32,'
                       'reduce=false,ftlpu.vector_require_fp32', **spec)

    @register(aten.silu.default)
    def silu(self, node, spec):
        return self.op(node.name, "swish", [self.values[node.args[0]]], "", **spec)

    @register(aten.mul.Tensor, aten.add.Tensor)
    def elementwise(self, node, spec):
        lhs, other = node.args
        x = self.values[lhs]
        if type(other) in (int, float):
            if not math.isfinite(other) or spec["dtype"] != x["dtype"]:
                raise ValueError("invalid scalar pointwise operand")
            kind = "add" if node.target == aten.add.Tensor else "multiply"
            attrs = f'kind="{kind}",use_immediate=true,immediate={other:.9e}:f32,reduce=false'
            return self.op(node.name, "vector_alu", [x, x], attrs, **spec)
        rhs = self.values[other]
        add = node.target == aten.add.Tensor
        if add and len(x["shape"]) == 2 and rhs["shape"] == x["shape"][-1:] and x["dtype"] == rhs["dtype"]:
            return self.op(node.name, "bias_add", [x, rhs], "", **spec)
        if x["shape"] != rhs["shape"] or x["dtype"] != rhs["dtype"]:
            raise ValueError("elementwise requires matching shape and dtype")
        kind = "add" if add else "multiply"
        return self.op(node.name, "elementwise", [x, rhs], f'kind="{kind}"', **spec)

    @register(aten.rms_norm.default)
    def rms_norm(self, node, spec):
        if len(node.args) < 3 or node.args[2] is None:
            raise ValueError("RMSNorm needs an explicit scale")
        x = self.values[node.args[0]]
        if list(node.args[1]) != x["shape"][-1:]:
            raise ValueError("RMSNorm expects the final dimension")
        eps = node.args[3] if len(node.args) > 3 else None
        return self.norm(node.name, x, self.values[node.args[2]], eps, spec)

    def norm(self, name, x, weight, eps, spec):
        if eps is None:
            eps = torch.finfo(torch.float32).eps
        if not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
            raise ValueError("expected positive finite RMSNorm epsilon")
        if len(x["shape"]) < 2 or weight["shape"] != x["shape"][-1:]:
            raise ValueError("RMSNorm needs a vector matching the final dimension")
        rows = [math.prod(x["shape"][:-1]), x["shape"][-1]]
        if rows != x["shape"]:
            x = self.reshape(name + ".flatten", x, rows)
        result = self.op(name, "rms_norm", [x, weight], f"axis=-1:i64,epsilon={eps:.9e}:f32",
                         rows, spec["dtype"])
        return self.reshape(name + ".restore", result, spec["shape"]) if rows != spec["shape"] else result
