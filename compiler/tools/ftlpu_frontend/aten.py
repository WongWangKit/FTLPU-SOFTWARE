"""Import static torch.export graphs into the public logical Kernel graph ABI.

Only model inputs and lifted tensors are serialized. No FX node is executed.
The C++ graph compiler owns all physical views, placement and scheduling.
"""
from __future__ import annotations

import math
from pathlib import Path
import subprocess

import torch
from torch.export.graph_signature import InputKind, OutputKind

from .bundle import write_json
from .pipeline import require_empty_output


def _spec(value):
    if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
        raise ValueError("expected a dense tensor")
    if not value.ndim or any(type(d) is not int or d <= 0 for d in value.shape):
        raise ValueError("expected positive static tensor dimensions")
    dtype = {torch.bfloat16: "bf16", torch.float32: "f32"}.get(value.dtype)
    if dtype is None:
        raise ValueError(f"expected BF16 or FP32, got {value.dtype}")
    return dict(shape=list(value.shape), dtype=dtype)


class _Importer:
    def op(self, name, op, args, attrs, shape, dtype):
        def ty(spec):
            return "tensor<" + "x".join(map(str, [*spec["shape"], spec["dtype"]])) + ">"

        desc = dict(shape=list(shape), dtype=dtype)
        names = [f"%x{i}" for i in range(len(args))]
        signature = ", ".join(f"{v}: {ty(a)}" for v, a in zip(names, args))
        operands = ", ".join(names)
        types = ", ".join(map(ty, args))
        kernel = (f'module {{func.func @stage({signature}) -> {ty(desc)} {{ '
                  f'%y = "ftlpu.kernel.{op}"({operands}) {{{attrs}}} : ({types}) -> {ty(desc)} '
                  f'return %y : {ty(desc)} }} }}')
        self.nodes.append(dict(name=name, kernel=kernel, inputs=args, outputs=[desc]))
        return dict(**desc, node=len(self.nodes) - 1, output=0)

    def reshape(self, name, a, shape):
        return self.op(name, "reshape", [a], "", shape, a["dtype"])

    def attention(self, name, q, k, v, dtype, *, causal=False, query_position=0):
        shape = q["shape"]
        attrs = (f'scale={shape[-1]**-.5:.9e}:f32,causal={str(causal).lower()},'
                 f'query_position={query_position}:i64,operand_precision="bf16_qkp"')
        return self.op(name, "flash_attention", [q, k, v], attrs, [*shape[:-1], v["shape"][-1]], dtype)

    def __init__(self, attention_precision):
        self.nodes = []
        self.bindings = []
        self.values = {}
        self.attention_precision = attention_precision

    def bind(self, node, value):
        spec = _spec(node.meta.get("val"))
        if _spec(value) != spec:
            raise ValueError(f"{node.name}: binding does not match {spec}")
        self.values[node] = dict(**spec, constant=len(self.bindings))
        self.bindings.append((node.name, spec, value))

    def permute(self, name, x, order):
        if sorted(order) != list(range(len(x["shape"]))):
            raise ValueError("invalid transpose permutation")
        attrs = "permutation=array<i64: " + ", ".join(map(str, order)) + ">"
        return self.op(name, "transpose", [x], attrs, [x["shape"][i] for i in order], x["dtype"])

    def projection(self, name, x, w, bias, dtype):
        if any(len(a["shape"]) != 2 or a["dtype"] != "bf16" for a in (x, w)):
            raise ValueError("MatMul/Linear requires rank-2 BF16 operands")
        m, k = x["shape"]
        inner, n = w["shape"]
        if inner != k or k % 32:
            raise ValueError("BF16 projection requires matching K divisible by 32")
        attrs = f'm={m}:i64,k={k}:i64,n={n}:i64,unit="MXM",rhs_scale=1.0:f32,mxm_precision="bf16"'
        result = self.op(name, "matmul", [x, w], attrs, [m, n], "f32" if bias else dtype)
        if bias:
            if bias["shape"] != [n] or bias["dtype"] != "bf16" or "constant" not in bias:
                raise ValueError("Linear bias must be a bound BF16 vector of length N")
            result = self.op(name+".bias", "bias_add", [result, bias], "", [m, n], dtype)
        return result

    def sdpa(self, node):
        args = node.args
        opts = dict(zip(("attn_mask", "dropout_p", "is_causal"), args[3:]))
        opts.update(node.kwargs)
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

    def lower(self, node, spec):
        name, args, op = node.name, node.args, node.target
        aten = torch.ops.aten
        if not args or not isinstance(args[0], torch.fx.Node):
            raise ValueError("unsupported ATen operator or operand")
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
        if op in (aten.mm.default, aten.matmul.default, aten.linear.default):
            w = self.values[args[1]]
            bias = None
            if op == aten.linear.default:
                w = self.permute(name+".weight", w, [1, 0])
                if len(args) > 2 and args[2] is not None:
                    bias = self.values[args[2]]
            return self.projection(name, x, w, bias, spec["dtype"])
        if op == aten.softmax.int:
            if rank != 2 or args[1] not in (-1, 1) or x["dtype"] != "f32" or spec["dtype"] != "f32":
                raise ValueError("Softmax requires rank-2 FP32 and the last axis")
            return self.op(name, "softmax", [x], "axis=-1:i64,scale=1.0:f32,causal=false", **spec)
        if op == aten.scaled_dot_product_attention.default:
            return self.sdpa(node)
        raise ValueError("unsupported ATen operator")

    def import_graph(self, program, inputs):
        sig = program.graph_signature
        if any(out.kind != OutputKind.USER_OUTPUT for out in sig.output_specs):
            raise ValueError("mutations and persistent state updates are unsupported")
        nodes = list(program.graph.nodes)
        if any(not isinstance(s.arg, torch.export.graph_signature.TensorArgument) for s in sig.input_specs):
            raise ValueError("only tensor inputs are supported")
        specs = {s.arg.name: s for s in sig.input_specs}
        expected = {s.arg.name for s in sig.input_specs if s.kind == InputKind.USER_INPUT}
        if set(inputs) != expected:
            raise ValueError(f"expected input names {sorted(expected)}, got {sorted(inputs)}")
        for node in nodes:
            if node.op == "placeholder":
                s = specs[node.name]
                if s.kind == InputKind.USER_INPUT:
                    value = inputs[node.name]
                elif s.kind in (InputKind.PARAMETER, InputKind.BUFFER) and s.target in program.state_dict:
                    value = program.state_dict[s.target]
                elif s.kind in (InputKind.CONSTANT_TENSOR, InputKind.BUFFER):
                    value = program.constants[s.target]
                else:
                    raise ValueError(f"{node.name}: unsupported input kind {s.kind}")
                self.bind(node, value)
            elif node.op == "call_function":
                try:
                    spec = _spec(node.meta.get("val"))
                    # An exact BF16 widening before mm requests FP32 accumulation
                    # and FP32 output. Never discard rounding after a BF16 mm.
                    if (node.target in (torch.ops.aten.to.dtype, torch.ops.aten._to_copy.default)
                            and spec["dtype"] == "f32" and self.values[node.args[0]]["dtype"] == "bf16"
                            and all(u.target in (torch.ops.aten.mm.default, torch.ops.aten.matmul.default)
                                    for u in node.users)):
                        self.values[node] = self.values[node.args[0]]
                        continue
                    result = self.lower(node, spec)
                    if any(result[key] != spec[key] for key in spec):
                        raise ValueError(f"Kernel result does not match exported type {spec}")
                    self.values[node] = result
                except (ValueError, KeyError, IndexError, TypeError) as exc:
                    raise ValueError(f"{node.name} ({node.target}): {exc}") from exc
            elif node.op == "output":
                outputs = [self.values.get(n) for n in node.args[0]]
                if not outputs or any(not x or "node" not in x for x in outputs):
                    raise ValueError("expected tensor outputs produced by supported operators")
                return outputs
            else:
                raise ValueError(f"{node.name}: unsupported FX node {node.op}")
        raise ValueError("missing exported graph output")


def import_exported_program(program, inputs, directory, *, attention_precision=None, graph_compiler=None):
    """Bind named tensor inputs to an ExportedProgram and return graph.json or Kernel MLIR."""
    if attention_precision not in (None, "bf16_qkp"):
        raise ValueError("unknown attention precision")
    importer = _Importer(attention_precision)
    outputs = importer.import_graph(program, inputs)
    folder = Path(directory).resolve()
    require_empty_output(folder)
    constants = []
    for name, spec, value in importer.bindings:
        path = folder / f"input{len(constants)}.{spec['dtype']}"
        value.detach().cpu().contiguous().view(torch.uint8).numpy().tofile(path)
        constants.append(dict(**spec, file=str(path), name=name))
    graph = folder / "graph.json"
    write_json(graph, dict(format="ftlpu.logical-kernel-graph.v1", constants=constants,
                           nodes=importer.nodes, outputs=outputs))
    if graph_compiler is None:
        return graph
    kernel = folder / "kernel.mlir"
    subprocess.run([graph_compiler, "--input", graph, "--emit-kernel", "--output", kernel], check=True)
    return kernel
