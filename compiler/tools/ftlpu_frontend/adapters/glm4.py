"""GLM layer and static causal prefill contracts."""
import math
import torch

from ..kernel import tensor_type
from ..patterns.matcher import Var, match, op
from ..patterns.transformer import glm_norm_pattern, glm_pattern


def quantize_projection(w):
    scale = float(w.abs().max()) / 127 or 1.0
    if not math.isfinite(scale):
        raise ValueError("nonfinite projection weights")
    return (w / scale).round().clamp(-127, 127).to(torch.int8).T, scale


def emit_glm_layer(ep, function, c, seq, hidden, x, prefix):
    bindings = function.bindings
    heads, kv, d = (c[k] for k in ("query_heads", "kv_heads", "head_dim"))
    rotary = c["rotary_dim"]
    if not (0 < rotary <= d and rotary == 2*c["rotary_half"] and kv > 0
            and heads == kv*c["repeat"] and c["repeat"] > 0 and d > 0):
        raise ValueError("inconsistent GLM GQA or partial RoPE dimensions")
    freq = bindings.tensor(ep, c["frequency"], "BUFFER", torch.float32, (rotary//2,))
    spec = bindings.placeholders[c["frequency"]]
    # Preserve the lifted frequency vector. Kernel's explicit frequencies take
    # priority over its geometric theta default.
    if not torch.isfinite(freq).all() or (freq <= 0).any():
        raise ValueError("invalid rotary frequency buffer")
    frequencies = ", ".join(f"{float(v):.9e}" for v in freq)
    freq_attr = f"inverse_frequencies = dense<[{frequencies}]> : tensor<{freq.numel()}xf32>"
    bindings.attributes.append(dict(attribute="inverse_frequencies", source=spec.target,
                                    dtype=str(freq.dtype), shape=list(freq.shape)))
    ty = lambda *shape: tensor_type(shape, "bf16")
    types = function.types

    def arg(role, *args, **kwargs):
        return function.arg(prefix + role, *args, **kwargs)

    def emit(role, *args):
        return function.emit(prefix + role, *args)

    def weight(role, shape):
        return bindings.tensor(ep, c[role], "PARAMETER", torch.float32, shape)

    def norm(role, x):
        eps = c[role + "_epsilon"]
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError(f"invalid epsilon for {role}")
        gamma = arg(role + "_gamma", c[role], (hidden,), "bf16", "cast BF16", weight(role, (hidden,)).bfloat16())
        return emit(role, "rms_norm", [x, gamma], types[x], f"axis = -1 : i64, epsilon = {eps:.9e} : f32")

    def project(name, x, rows, cols, *, bias=False, perm=None, part=None):
        role = name + "_w" if part is None else "gate_up"
        w = weight(role, (rows if part is None else 2*rows, cols))
        transforms = []
        if part is not None:
            w = w.chunk(2)[part]
            transforms.append(f"chunk axis 0 into 2, select {part}")
        if perm is not None:
            w = w[perm]
            transforms.append("permute Q/K output lanes from adjacent to split-half")
        packed, scale = quantize_projection(w)
        rhs = arg(name + "_w", c[role], packed.shape, "i8",
                  "; ".join(transforms + ["symmetric per-tensor int8", "transpose"]), packed, scale=scale)
        attrs = f'm = {seq} : i64, n = {rows} : i64, k = {cols} : i64, unit = "MXM", rhs_scale = {scale:.9e} : f32'
        result = emit(name, "matmul", [x, rhs], ty(seq, rows), attrs)
        if bias:
            role = name + "_b"
            b = weight(role, (rows,))
            if perm is not None:
                b = b[perm]
            bias_arg = arg(role, c[role], (rows,), "bf16", "; ".join(transforms + ["cast BF16"]), b.bfloat16())
            result = emit(name + "_biased", "bias_add", [result, bias_arg], types[result])
        return result

    n = norm("pre", x)
    qkv = []
    for role, count in (("q", heads), ("k", kv), ("v", kv)):
        lanes = [*range(0, rotary, 2), *range(1, rotary, 2), *range(rotary, d)]
        perm = (torch.arange(count)[:, None]*d + torch.tensor(lanes)).flatten()
        v = project(role, n, count*d, hidden, bias=True, perm=perm if role != "v" else None)
        v = emit(role+"_heads", "reshape", [v], ty(seq,count,d))
        if role != "v":
            attrs = f"heads = {count} : i64, head_dim = {d} : i64, rotary_dim = {rotary} : i64, theta = 1.0e4 : f32, {freq_attr}"
            v = emit(role+"_rope", "rope", [v], types[v], attrs)
        if count != heads:
            v = emit(role+"_gqa", "gqa_broadcast", [v], ty(seq,heads,d),
                     f"query_heads = {heads} : i64, kv_heads = {kv} : i64")
        qkv.append(emit(role+"_t", "transpose", [v], ty(heads,seq,d), "permutation = array<i64: 1, 0, 2>"))

    score = emit("score", "batch_matmul", qkv[:2], ty(heads,seq,seq), 'role = "qk", transpose_rhs = true')
    scale = c["score_scale"]
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("unsupported attention score scale")
    prob = emit("prob", "softmax", [score], types[score], f"axis = -1 : i64, causal = true, scale = {scale:.9e} : f32")
    ctx = emit("context", "batch_matmul", [prob,qkv[2]], ty(heads,seq,d), 'role = "pv", transpose_rhs = false')
    ctx = emit("context_t", "transpose", [ctx], ty(seq,heads,d), "permutation = array<i64: 1, 0, 2>")
    flat = emit("flat", "reshape", [ctx], ty(seq,heads*d))
    attn = norm("attention_norm", project("o", flat, hidden, heads*d))
    residual = emit("residual", "elementwise", [x,attn], types[x], 'kind = "add"')
    ffn = norm("pre_ffn", residual)
    if c["down_w"] not in bindings.placeholders or c["down_w"].meta["val"].ndim != 2:
        raise ValueError("FFN down projection requires a lifted matrix parameter")
    inner = c["down_w"].meta["val"].shape[1]
    gate = project("gate", ffn, inner, hidden, part=0)
    up = project("up", ffn, inner, hidden, part=1)
    silu = emit("silu", "swish", [gate], types[gate])
    v = emit("inner", "elementwise", [silu,up], types[up], 'kind = "multiply"')
    down = norm("post_ffn", project("down", v, hidden, inner))
    result = emit("result", "elementwise", [residual,down], types[x], 'kind = "add"')
    return result


def causal_mask_pattern(seq):
    # With positions 0..S-1, diff is one at every token and the resulting
    # segment identifier is constant. The allowed keys are exactly k <= q.
    cpu = torch.device("cpu")
    def arange(n):
        return op("arange.default", n, device=cpu, pin_memory=False)
    def unsqueeze(x, *axes):
        for axis in axes:
            x = op("unsqueeze.default", x, axis)
        return x
    def positions():
        return op("add.Tensor", arange(seq), 0)
    def boolean(x):
        return op("to.dtype_layout", x, dtype=torch.bool, layout=torch.strided, device=cpu)

    pos = unsqueeze(positions(), 0)
    prev = op("sub.Tensor", op("slice.Tensor", pos, 1, 0, 1), 1)
    diff = op("diff.default", pos, 1, -1, prev)
    segment = op("cumsum.default", op("ne.Scalar", diff, 1), -1)
    batch = unsqueeze(arange(1), 1, 2, 3)
    q = unsqueeze(positions(), 0, 1, 3)
    k = unsqueeze(positions(), 0, 1, 2)
    ones = op("new_ones.default", q, [], dtype=torch.bool, pin_memory=False)
    causal = op("__and__.Tensor", ones, boolean(op("le.Tensor", k, q)))
    same = op("eq.Tensor", op("index.Tensor", segment, [batch, q]), op("index.Tensor", segment, [batch, k]))
    allowed = op("expand.default", op("__and__.Tensor", causal, boolean(same)), [1, -1, seq, seq])
    zero = op("zeros.default", [], dtype=torch.float32, device=cpu, pin_memory=False)
    return op("where.ScalarOther", allowed, zero, torch.finfo(torch.float32).min)


def lower_glm_full(ep, function, ids, output, check_coverage):
    bindings = function.bindings
    batch, seq = ids.meta["val"].shape
    if batch != 1 or type(seq) is not int or seq <= 0 or ids.meta["val"].dtype != torch.int64:
        raise ValueError("GLM prefill expects static int64 input_ids[1,S]")
    tail = glm_norm_pattern(op("to.dtype", Var("last_hidden"), torch.float32), "final_norm")
    head, tail_nodes = match(op("linear.default", op("alias.default", tail), Var("lm_head")), output)
    live = set(tail_nodes.values())
    cursor = head["last_hidden"]
    layers = []
    shared_mask = None
    while cursor.target != torch.ops.aten.embedding.default:
        layer, nodes = match(glm_pattern(seq, full_prefill=True), cursor)
        live.update(nodes.values())
        if shared_mask is None:
            shared_mask = layer["mask"]
            _, mask_nodes = match(causal_mask_pattern(seq), shared_mask)
            live.update(mask_nodes.values())
        elif layer["mask"] is not shared_mask:
            raise ValueError("GLM layers must share the static causal mask")
        layers.append(layer)
        cursor = layer["input"]
    if not layers:
        raise ValueError("expected GLM decoder layers between embedding and final norm")
    embedding, nodes = match(op("embedding.default", Var("table"), Var("ids"), Var("padding_idx")), cursor)
    if embedding["ids"] is not ids:
        raise ValueError("embedding indices must come from the runtime user input")
    live.update(nodes.values())
    # HF also builds an unused head-index grid. Recognize only this pure
    # dead branch, leaving unknown effects and detached branches to coverage.
    grid = op("arange.default", 1, device=torch.device("cpu"), pin_memory=False)
    for axis in (0, 2, 3):
        grid = op("unsqueeze.default", grid, axis)
    for node in ep.graph.nodes:
        if node.target == torch.ops.aten.unsqueeze.default and not node.users:
            _, nodes = match(grid, node)
            live.update(nodes.values())
    check_coverage(ep, live)
    table_node = embedding["table"]
    vocab, hidden = table_node.meta["val"].shape
    if output.meta["val"].shape != (1, seq, vocab) or output.meta["val"].dtype != torch.float32:
        raise ValueError("expected FP32 full-sequence vocabulary logits")
    table = bindings.tensor(ep, table_node, "PARAMETER", torch.float32, (vocab, hidden))
    tokens = function.arg("input_ids", ids, (1, seq), "i64", "identity")
    table_arg = function.arg("embedding_table", table_node, table.shape, "bf16", "cast BF16", table.bfloat16())
    state = function.emit("embedded", "embedding", [tokens, table_arg], tensor_type((1,seq,hidden), "bf16"))
    state = function.emit("hidden", "reshape", [state], tensor_type((seq,hidden), "bf16"))
    for i, layer in enumerate(reversed(layers)):
        state = emit_glm_layer(ep, function, layer, seq, hidden, state, f"layer{i}_")
    gamma = bindings.tensor(ep, head["final_norm"], "PARAMETER", torch.float32, (hidden,))
    g = function.arg("final_gamma", head["final_norm"], gamma.shape, "bf16", "cast BF16", gamma.bfloat16())
    eps = head["final_norm_epsilon"]
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("invalid final RMSNorm epsilon")
    state = function.emit("normalized", "rms_norm", [state, g], function.types[state],
                          f"axis = -1 : i64, epsilon = {eps:.9e} : f32")
    w = bindings.tensor(ep, head["lm_head"], "PARAMETER", torch.float32, (vocab, hidden))
    packed, scale = quantize_projection(w)
    lm = function.arg("lm_head", head["lm_head"], packed.shape, "i8",
                      "symmetric per-tensor int8; transpose", packed, scale=scale)
    logits = function.emit("logits_2d", "matmul", [state, lm], tensor_type((seq,vocab), "bf16"),
                           f'm = {seq} : i64, n = {vocab} : i64, k = {hidden} : i64, unit = "MXM", rhs_scale = {scale:.9e} : f32')
    result = function.emit("logits", "reshape", [logits], tensor_type((1,seq,vocab), "bf16"))
    return result, len(layers)
