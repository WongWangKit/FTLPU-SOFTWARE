"""Small, typed FTLPU Kernel IR writer for static decoder and FFN imports."""

from dataclasses import dataclass
import math
import re


@dataclass(frozen=True)
class Value:
    name: str
    shape: tuple
    dtype: str

    @property
    def type(self):
        return "tensor<" + "x".join([*map(str, self.shape), self.dtype]) + ">"


def scalar(x):
    if not math.isfinite(x):
        raise ValueError("non-finite Kernel attribute")
    return f"{x:.9e} : f32"


class Graph:
    def __init__(self):
        self.args = []
        self.body = []

    def arg(self, *shape, dtype="bf16"):
        if any(i < 1 for i in shape):
            raise ValueError(f"invalid Kernel argument {shape}")
        value = Value(f"%arg{len(self.args)}", shape, dtype)
        self.args.append(value)
        return value

    def emit(self, op, inputs, shape, dtype, attrs=""):
        result = Value(f"%{len(self.body)}", tuple(shape), dtype)
        args = ", ".join(v.name for v in inputs)
        types = ", ".join(v.type for v in inputs)
        attributes = f" {{{attrs}}}" if attrs else ""
        if op == "matmul":
            expr = f'"ftlpu.kernel.matmul"({args}){attributes}'
        else:
            expr = f"ftlpu.kernel.{op} {args}{attributes}"
        self.body.append(f"    {result.name} = {expr} : ({types}) -> {result.type}")
        return result

    def reshape(self, x, *shape):
        if math.prod(shape) != math.prod(x.shape):
            raise ValueError("reshape changes element count")
        return self.emit("reshape", [x], shape, x.dtype)

    def transpose(self, x, *axes):
        if sorted(axes) != list(range(len(x.shape))):
            raise ValueError("invalid axis permutation")
        permutation = ", ".join(map(str, axes))
        return self.emit("transpose", [x], tuple(x.shape[i] for i in axes), x.dtype,
                         f"permutation = array<i64: {permutation}>")

    def bias_add(self, x, bias):
        if bias.shape != (x.shape[-1],) or x.dtype != bias.dtype:
            raise ValueError("incompatible projection bias")
        return self.emit("bias_add", [x, bias], x.shape, x.dtype)

    def swish(self, x):
        return self.emit("swish", [x], x.shape, x.dtype)

    def matmul(self, x, w, scale=1., dtype="bf16", *, transpose_rhs=False, bias=None):
        """Apply a shared weight to the last axis, preserving leading axes."""
        if len(x.shape) < 2 or len(w.shape) != 2:
            raise ValueError("expected a matrix weight and rank >= 2 input")
        if transpose_rhs:
            w = self.transpose(w, 1, 0)
        original = x.shape
        if len(original) > 2:
            x = self.reshape(x, math.prod(original[:-1]), original[-1])
        m, k = x.shape
        inner, n = w.shape
        if inner != k:
            raise ValueError("incompatible matmul dimensions")
        attrs = (f'k = {k} : i64, m = {m} : i64, n = {n} : i64, '
                 f'rhs_scale = {scalar(scale)}, unit = "MXM"')
        y = self.emit("matmul", [x, w], (m, n), dtype, attrs)
        if bias is not None:
            y = self.bias_add(y, bias)
        return self.reshape(y, *original[:-1], n) if len(original) > 2 else y

    def elem(self, lhs, rhs, kind, immediate=None):
        if (lhs.shape, lhs.dtype) != (rhs.shape, rhs.dtype):
            raise ValueError("incompatible elementwise operands")
        attrs = f'kind = "{kind}"'
        if immediate is not None:
            attrs += f", rhs_immediate = {scalar(immediate)}"
        return self.emit("elementwise", [lhs, rhs], lhs.shape, lhs.dtype, attrs)

    def ffn(self, x, width, scales):
        hidden = x.shape[1]
        gate, up, down = (self.arg(a, b, dtype="i8") for a, b in
                          ((hidden, width), (hidden, width), (width, hidden)))
        g = self.matmul(x, gate, scales["gate"], "f32")
        u = self.matmul(x, up, scales["up"], "f32")
        s = self.swish(g)
        return self.matmul(self.elem(s, u, "multiply"), down, scales["down"])

    def module(self, name, result):
        if not re.fullmatch(r"[a-zA-Z_][\w.$-]*", name):
            raise ValueError("invalid Kernel function name")
        arguments = ", ".join(f"{x.name}: {x.type}" for x in self.args)
        return "\n".join(["module {", f"  func.func @{name}({arguments}) -> {result.type} {{",
                          *self.body, f"    return {result.name} : {result.type}", "  }", "}", ""])


def decoder(*, name, hidden, intermediate, query_heads, kv_heads, head_dim, rope_theta,
            rms_norm_eps, residual_scale=1., rotary_dim=None, rope_attention_factor=1.,
            attention_bias=False, sequence=32, qk_norm=False, frequencies=None, scales=None):
    rotary = head_dim if rotary_dim is None else rotary_dim
    if not 0 < rotary <= head_dim or rotary % 2 or kv_heads <= 0 or query_heads % kv_heads:
        raise ValueError("invalid rotary width or attention head geometry")
    g = Graph()
    scales = scales if scales is not None else dict.fromkeys(
        ("query", "key", "value", "output", "gate", "up", "down"), 1.)
    x = g.arg(sequence, hidden)

    def norm(value):
        return g.emit("rms_norm", [value, g.arg(value.shape[-1])], value.shape, value.dtype,
                      f"axis = -1 : i64, epsilon = {scalar(rms_norm_eps)}")

    def residual(lhs, rhs):
        if residual_scale != 1.:
            rhs = g.elem(rhs, rhs, "multiply", residual_scale)
        return g.elem(lhs, rhs, "add")

    a = norm(x)
    widths = [heads * head_dim for heads in (query_heads, kv_heads, kv_heads)]
    projections = [g.matmul(a, g.arg(hidden, width, dtype="i8"), scales[role])
                   for role, width in zip(("query", "key", "value"), widths)]
    out = g.arg(widths[0], hidden, dtype="i8")
    if attention_bias:
        projections = [g.bias_add(v, g.arg(v.shape[1]))
                       for v in projections]

    def rope(v, heads):
        attrs = (f"attention_factor = {scalar(rope_attention_factor)}, head_dim = {head_dim} : i64, "
                 f"heads = {heads} : i64, rotary_dim = {rotary} : i64, theta = {scalar(rope_theta)}")
        if frequencies is not None:
            if len(frequencies) != rotary // 2:
                raise ValueError("inconsistent RoPE frequency count")
            values = ", ".join(f"{float(v):.9e}" for v in frequencies)
            attrs += f", inverse_frequencies = dense<[{values}]> : tensor<{len(frequencies)}xf32>"
        return g.emit("rope", [v], v.shape, v.dtype, attrs)

    def expand(v):
        if query_heads == kv_heads:
            return v
        attrs = f"kv_heads = {kv_heads} : i64, query_heads = {query_heads} : i64"
        return g.emit("gqa_broadcast", [v], (sequence, query_heads, head_dim), v.dtype, attrs)

    def transpose(v):
        return g.transpose(v, 1, 0, 2)

    split = []
    for i, (v, heads) in enumerate(zip(projections, (query_heads, kv_heads, kv_heads))):
        if i < 2 and qk_norm:
            v = norm(g.reshape(v, sequence * heads, head_dim))
        split.append(g.reshape(v, sequence, heads, head_dim))
    q, k, v = split
    q, k = rope(q, query_heads), rope(k, kv_heads)
    k, v = expand(k), expand(v)
    q, k, v = map(transpose, (q, k, v))
    score = g.emit("batch_matmul", [q, k], (query_heads, sequence, sequence), "bf16",
                   'role = "qk", transpose_rhs = true')
    prob = g.emit("softmax", [score], score.shape, score.dtype,
                  f"axis = -1 : i64, causal = true, scale = {scalar(head_dim ** -.5)}")
    context = g.emit("batch_matmul", [prob, v], q.shape, q.dtype, 'role = "pv", transpose_rhs = false')
    projected = g.matmul(g.reshape(transpose(context), sequence, widths[0]), out, scales["output"])
    y = residual(x, projected)
    return g.module(name, residual(y, g.ffn(norm(y), intermediate, scales)))
