"""W8A16 specialization of the fingerprint-checked GLM-4 layer probe."""
import json
from pathlib import Path

import numpy as np
import torch


def lower_glm(ep, source, dest):
    nodes = {node.name: node for node in ep.graph.nodes}
    w = ep.state_dict
    constants = {**ep.constants, **w}
    freq = constants["rotary.inv_freq"].flatten()
    torch.testing.assert_close(freq, 10000 ** (-torch.arange(0, 8, 2).float() / 8))
    types, args, lines, bindings = {}, [], [], {}
    prefix = Path(dest).relative_to(Path.cwd()) if dest.is_absolute() else dest

    def ty(shape, dtype="bf16"):
        return "tensor<" + "x".join(map(str, shape)) + "x" + dtype + ">"

    def arg(name, value, origin, dtype="bf16", scale=None):
        types[name] = ty(value.shape, dtype)
        args.append(f"%{name}: {types[name]}")
        array = value.contiguous()
        if dtype == "bf16":
            array = array.bfloat16().view(torch.int16)
        array.numpy().tofile(dest / (name + ".bin"))
        bindings[name] = {"source": origin, "type": types[name], "scale": scale}
        return name

    def emit(name, op, inputs, result, attrs=""):
        types[name] = result
        operands = ", ".join("%" + s for s in inputs)
        sig = ", ".join(types[s] for s in inputs)
        lines.append(f' %{name} = "ftlpu.kernel.{op}"({operands}) {{{attrs}}} : ({sig}) -> {result}')
        return name

    def norm(name, x, role):
        key = f"layer.{role}.weight"
        gamma = arg(name + "_gamma", w[key], key)
        return emit(name, "rms_norm", [x, gamma], types[x], "axis = -1 : i64, epsilon = 1.0e-5 : f32")

    def projection(name, x, node, perm=None, half=None):
        linear = nodes[node]
        params = ep.graph_signature.inputs_to_parameters
        key = params[linear.args[1].name]
        weight = w[key]
        if half is not None:
            weight = weight.chunk(2)[half]
        if perm is not None:
            weight = weight[perm]
        scale = float(weight.abs().max()) / 127 or 1.0
        packed = (weight / scale).round().clamp(-127, 127).to(torch.int8).T
        rhs = arg(name + "_w", packed, key, "i8", scale)
        out, inner = weight.shape
        attrs = f'm = 32 : i64, n = {out} : i64, k = {inner} : i64, unit = "MXM", rhs_scale = {scale:.9e} : f32'
        value = emit(name, "matmul", [x, rhs], ty((32, out)), attrs)
        if len(linear.args) == 3:
            bias_key = params[linear.args[2].name]
            bias = w[bias_key]
            b = arg(name + "_b", bias if perm is None else bias[perm], bias_key)
            value = emit(name + "_biased", "bias_add", [value, b], types[value])
        return value

    x = arg("x", torch.from_numpy(np.load(source / "input0.npy")).squeeze(0), "x")
    n = norm("pre", x, "input_layernorm")
    heads = []
    for role, node, count in [("q", "linear", 4), ("k", "linear_1", 2), ("v", "linear_2", 2)]:
        # GLM pairs adjacent lanes. Kernel RoPE pairs the halves. Applying the
        # same permutation to Q and K preserves their dot product.
        lanes = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7, *range(8, 16)])
        perm = (torch.arange(count)[:, None] * 16 + lanes).flatten()
        value = projection(role, n, node, None if role == "v" else perm)
        value = emit(role + "_heads", "reshape", [value], ty((32, count, 16)))
        if role != "v":
            value = emit(role + "_rope", "rope", [value], types[value],
                         f"heads = {count} : i64, head_dim = 16 : i64, rotary_dim = 8 : i64, theta = 1.0e4 : f32")
        if count != 4:
            value = emit(role + "_gqa", "gqa_broadcast", [value], ty((32, 4, 16)),
                         "query_heads = 4 : i64, kv_heads = 2 : i64")
        heads.append(emit(role + "_t", "transpose", [value], ty((4, 32, 16)),
                          "permutation = array<i64: 1, 0, 2>"))
    score = emit("score", "batch_matmul", heads[:2], ty((4, 32, 32)), 'role = "qk", transpose_rhs = true')
    prob = emit("prob", "softmax", [score], types[score], "axis = -1 : i64, causal = true, scale = 2.5e-1 : f32")
    ctx = emit("context", "batch_matmul", [prob, heads[2]], ty((4, 32, 16)), 'role = "pv", transpose_rhs = false')
    ctx = emit("context_t", "transpose", [ctx], ty((32, 4, 16)), "permutation = array<i64: 1, 0, 2>")
    ctx = emit("flat", "reshape", [ctx], types[x])
    attn = norm("attention_norm", projection("o", ctx, "linear_3"), "post_self_attn_layernorm")
    residual = emit("residual", "elementwise", [x, attn], types[x], 'kind = "add"')
    ffn = norm("pre_ffn", residual, "post_attention_layernorm")
    gate = projection("gate", ffn, "linear_4", half=0)
    up = projection("up", ffn, "linear_4", half=1)
    silu = emit("silu", "swish", [gate], types[gate])
    inner = emit("inner", "elementwise", [silu, up], types[up], 'kind = "multiply"')
    down = norm("post_ffn", projection("down", inner, "linear_5"), "post_mlp_layernorm")
    result = emit("result", "elementwise", [residual, down], types[x], 'kind = "add"')
    header = "module { func.func @glm_layer(" + ", ".join(args) + ") -> " + types[x] + " {"
    (dest / "model.kernel.mlir").write_text("\n".join([header, *lines, f" return %{result} : {types[x]}", "} }"]))
    for i in range(2):
        input_name = f"case{i}.bin"
        torch.from_numpy(np.load(source / f"input{i}.npy")).bfloat16().view(torch.int16).numpy().tofile(dest / input_name)
        files = [prefix / (input_name if name == "x" else name + ".bin") for name in bindings]
        (dest / f"inputs{i}.txt").write_text("\n".join(p.as_posix() for p in files) + "\n")
    (dest / "bindings.json").write_text(json.dumps(bindings, indent=2))
