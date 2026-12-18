"""Generate a static W8A16 decoder in public Kernel IR."""
import argparse
from pathlib import Path
import re


class Kernel:
    def __init__(self, name, rows, hidden, scales=None):
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.$]*", name):
            raise ValueError("invalid MLIR function name")
        self.name, self.rows, self.hidden = name, rows, hidden
        self.inputs, self.body, self.types = [], [], {}
        self.scales = scales
        self.x = self.argument(f"{rows}x{hidden}xbf16")

    def argument(self, spec):
        name = f"%arg{len(self.inputs)}"
        self.types[name] = f"tensor<{spec}>"
        self.inputs.append(f"{name}: {self.types[name]}")
        return name

    def op(self, kind, args, result=None, attrs=""):
        name = f"%{len(self.body)}"
        self.types[name] = f"tensor<{result}>" if result else self.types[args[0]]
        signature = ", ".join(self.types[arg] for arg in args)
        self.body.append(f'    {name} = "ftlpu.kernel.{kind}"({", ".join(args)}) '
                         f'{{{attrs}}} : ({signature}) -> {self.types[name]}')
        return name

    def linear(self, x, w, role, dtype="bf16"):
        k, n, _ = self.types[w][7:-1].split("x")
        scale = self.scales[role] if self.scales is not None else 1.
        return self.op("matmul", [x, w], f"{self.rows}x{n}x{dtype}",
                       f'm={self.rows}:i64, k={k}:i64, n={n}:i64, unit="MXM", rhs_scale={scale:.9e}:f32')

    def ffn(self, x, intermediate):
        gate, up = (self.argument(f"{self.hidden}x{intermediate}xi8") for _ in range(2))
        down = self.argument(f"{intermediate}x{self.hidden}xi8")
        g = self.linear(x, gate, "gate", "f32")
        u = self.linear(x, up, "up", "f32")
        product = self.op("elementwise", [self.op("swish", [g]), u], attrs='kind="multiply"')
        return self.linear(product, down, "down")

    def module(self, result):
        ty = self.types[result]
        return "\n".join(["module {", f"  func.func @{self.name}({', '.join(self.inputs)}) -> {ty} {{",
                          *self.body, f"    return {result} : {ty}", "  }", "}", ""])


def generate(*, name: str, hidden: int, intermediate: int, query_heads: int,
             kv_heads: int, head_dim: int, rope_theta: float, rms_norm_eps: float,
             residual_scale: float = 1., rotary_dim=None, rope_attention_factor=1.,
             attention_bias=False, inverse_frequencies=None, qk_norm=False, rows=32) -> str:
    if min(hidden, intermediate, query_heads, kv_heads, head_dim, rows) < 1 or query_heads % kv_heads:
        raise ValueError("invalid dimensions or grouped query geometry")
    rotary = head_dim if rotary_dim is None else rotary_dim
    if head_dim % 2 or rotary % 2 or not 0 < rotary <= head_dim:
        raise ValueError("invalid rotary width")
    graph = Kernel(name, rows, hidden)
    arg, op = graph.argument, graph.op
    q, k, d = query_heads, kv_heads, head_dim
    widths = [q*d, k*d, k*d]

    def norm(x, width):
        return op("rms_norm", [x, arg(f"{width}xbf16")],
                  attrs=f"axis=-1:i64, epsilon={rms_norm_eps:.9e}:f32")

    def residual(x, y):
        if residual_scale != 1.:
            y = op("elementwise", [y, y], attrs=f'kind="multiply", rhs_immediate={residual_scale:.9e}:f32')
        return op("elementwise", [x, y], attrs='kind="add"')

    x = norm(graph.x, hidden)
    projected = [graph.linear(x, arg(f"{hidden}x{width}xi8"), role)
                 for width, role in zip(widths, ("query", "key", "value"))]
    output_weight = arg(f"{q*d}x{hidden}xi8")
    if attention_bias:
        projected = [op("bias_add", [v, arg(f"{w}xbf16")]) for v, w in zip(projected, widths)]
    values = []
    for i, (v, count) in enumerate(zip(projected, [q, k, k])):
        if qk_norm and i < 2:
            v = norm(op("reshape", [v], f"{rows*count}x{d}xbf16"), d)
        values.append(op("reshape", [v], f"{rows}x{count}x{d}xbf16"))
    for i, count in enumerate([q, k]):
        attrs = (f"heads={count}:i64, head_dim={d}:i64, rotary_dim={rotary}:i64, "
                 f"theta={rope_theta:.9e}:f32, attention_factor={rope_attention_factor:.9e}:f32")
        if inverse_frequencies is not None:
            if len(inverse_frequencies) != rotary//2:
                raise ValueError("RoPE frequency length mismatch")
            freq = ", ".join(f"{float(v):.9e}" for v in inverse_frequencies)
            attrs += f", inverse_frequencies=dense<[{freq}]>:tensor<{rotary//2}xf32>"
        values[i] = op("rope", [values[i]], attrs=attrs)
    for i in (1, 2):
        values[i] = op("gqa_broadcast", [values[i]], f"{rows}x{q}x{d}xbf16",
                       f"kv_heads={k}:i64, query_heads={q}:i64")
    perm = "permutation=array<i64: 1, 0, 2>"
    query, key, value = [op("transpose", [v], f"{q}x{rows}x{d}xbf16", perm) for v in values]
    scores = op("batch_matmul", [query, key], f"{q}x{rows}x{rows}xbf16", 'role="qk", transpose_rhs=true')
    probs = op("softmax", [scores], attrs=f"axis=-1:i64, causal=true, scale={d**-.5:.9e}:f32")
    context = op("batch_matmul", [probs, value], f"{q}x{rows}x{d}xbf16", 'role="pv", transpose_rhs=false')
    context = op("transpose", [context], f"{rows}x{q}x{d}xbf16", perm)
    context = op("reshape", [context], f"{rows}x{q*d}xbf16")
    x = residual(graph.x, graph.linear(context, output_weight, "output"))
    return graph.module(residual(x, graph.ffn(norm(x, hidden), intermediate)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--hidden-size", type=int, required=True)
    parser.add_argument("--intermediate-size", type=int, required=True)
    parser.add_argument("--query-heads", type=int, required=True)
    parser.add_argument("--kv-heads", type=int, required=True)
    parser.add_argument("--head-dim", type=int, required=True)
    parser.add_argument("--rope-theta", type=float, default=10_000.0)
    parser.add_argument("--rms-norm-eps", type=float, default=1.0e-5)
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--rotary-dim", type=int)
    parser.add_argument("--rope-attention-factor", type=float, default=1.0)
    args = parser.parse_args()
    text = generate(
        name=args.name,
        hidden=args.hidden_size,
        intermediate=args.intermediate_size,
        query_heads=args.query_heads,
        kv_heads=args.kv_heads,
        head_dim=args.head_dim,
        rope_theta=args.rope_theta,
        rms_norm_eps=args.rms_norm_eps,
        residual_scale=args.residual_scale,
        rotary_dim=args.rotary_dim,
        rope_attention_factor=args.rope_attention_factor,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
