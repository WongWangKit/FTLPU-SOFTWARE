"""Model dataflow contracts. All edges are matched by identity, never by node name."""
import torch
from .matcher import Call, Var, op


def moe_pattern(batch, seq, hidden, diagnostics=None):
    tokens = batch * seq
    k, experts = Var("k"), Var("experts")
    bf = lambda x: op("to.dtype", x, torch.bfloat16)
    reshape = lambda x, shape: op("reshape.default", x, shape)
    linear = lambda x, role: op("linear.default", x, Var(role))
    item = lambda x, i: op("getitem", x, i)
    mul = lambda a, b: op("mul.Tensor", a, b)
    flat = op("view.default", Var("input"), [-1, hidden])
    logits = linear(reshape(flat, [-1, hidden]), "router")
    top = op("topk.default", op("softmax.int", logits, -1, torch.float32), k)
    scores = item(top, 0)
    normalized = bf(op("div_.Tensor", scores, op("sum.dim_IntList", scores, [-1], True)))
    top_ids = item(top, 1)
    sorted_ids = op("sort.default", reshape(top_ids, [-1]))
    ids, order = item(sorted_ids, 0), item(sorted_ids, 1)
    counts = op("histc.default", op("to.dtype", ids, torch.float32), experts, 0, Var("last_expert"))
    ends = op("cumsum.default", counts, 0, dtype=torch.int32)

    def grouped(x, role):
        weights = op("transpose.int", Var(role), -2, -1)
        return Call(torch.ops.transformers.grouped_mm_fallback.default, (bf(x), weights, ends), {})

    routed = op("index.Tensor", flat, [op("floor_divide.default", order, k)])
    parts = op("chunk.default", grouped(routed, "expert_gate_up"), 2, -1)
    down = grouped(mul(op("silu.default", item(parts, 0)), item(parts, 1)), "expert_down")
    weights = op("index.Tensor", reshape(normalized, [-1]), [order])
    weighted = mul(down, op("unsqueeze.default", weights, -1))
    inverse = op("index_put_.default", op("empty_like.default", order, pin_memory=False), [order],
                 op("arange.default", Var("assignment_count"), device=torch.device("cpu"), pin_memory=False))
    ordered = op("index.Tensor", weighted, [inverse])
    combined = bf(op("sum.dim_IntList", op("view.default", ordered, [tokens, k, hidden]), [1]))
    shared = linear(mul(op("silu.default", linear(flat, "shared_gate")), linear(flat, "shared_up")), "shared_down")
    shared_gate = op("sigmoid.default", linear(flat, "shared_router"))
    shared = mul(shared_gate, shared)
    if diagnostics is not None:
        diagnostics.update(ids=top_ids, logits=logits, weights=normalized, shared=shared_gate)
    return reshape(op("add.Tensor", combined, shared), [batch, seq, hidden])


def glm_norm_pattern(value, role):
    square = op("pow.Tensor_Scalar", value, 2)
    inv = op("rsqrt.default", op("add.Tensor", op("mean.dim", square, [-1], True), Var(role + "_epsilon")))
    normalized = op("to.dtype", op("mul.Tensor", value, inv), torch.float32)
    return op("mul.Tensor", Var(role), normalized)


def glm_pattern(seq, *, full_prefill=False):
    d, r, half = Var("head_dim"), Var("rotary_dim"), Var("rotary_half")
    qh, kvh, repeat = Var("query_heads"), Var("kv_heads"), Var("repeat")
    f32 = lambda x: op("to.dtype", x, torch.float32)
    mul = lambda x, y: op("mul.Tensor", x, y)
    add = lambda x, y: op("add.Tensor", x, y)
    unsqueeze = lambda x, axis: op("unsqueeze.default", x, axis)
    cat = lambda x, y: op("cat.default", [x, y], -1)
    cpu = torch.device("cpu")
    positions = op("arange.default", seq, device=cpu, pin_memory=False)
    if full_prefill:
        positions = add(positions, 0)
    pos = unsqueeze(unsqueeze(positions, 0), 2)
    angle = mul(f32(pos), op("to.device", Var("frequency"), cpu, torch.float32))
    angles = cat(angle, angle)

    def coefficient(trig):
        coeff = unsqueeze(f32(mul(op(trig, angles), 1.0)), 1)
        return op("repeat_interleave.self_int", op("slice.Tensor", coeff, 3, 0, half), 2, -1)

    cos, sin = coefficient("cos.default"), coefficient("sin.default")
    def rope(x):
        end = 2**63 - 1
        rotated = op("slice.Tensor", x, 3, 0, r)
        even = op("slice.Tensor", rotated, 3, 0, end, 2)
        odd = op("slice.Tensor", rotated, 3, 1, end, 2)
        pairs = op("stack.default", [op("neg.default", odd), even], -1)
        rotated = add(mul(rotated, cos), mul(op("flatten.using_ints", pairs, -2), sin))
        return cat(rotated, op("slice.Tensor", x, 3, r, end))

    x = f32(Var("input"))
    pre = glm_norm_pattern(x, "pre")
    def project(role):
        projected = op("linear.default", pre, Var(role + "_w"), Var(role + "_b"))
        return op("transpose.int", op("view.default", projected, [1, seq, -1, d]), 1, 2)

    def broadcast(value):
        expanded = op("expand.default", unsqueeze(value, 2), [1, kvh, repeat, seq, d])
        return op("reshape.default", expanded, [1, qh, seq, d])

    q, key, v = rope(project("q")), broadcast(rope(project("k"))), broadcast(project("v"))
    scores = op("matmul.default", q, op("transpose.int", key, 2, 3))
    full = op("full.default", [seq, seq], torch.finfo(torch.float32).min,
              dtype=torch.float32, device=cpu, pin_memory=False)
    mask = Var("mask") if full_prefill else unsqueeze(unsqueeze(op("triu.default", full, 1), 0), 1)
    probs = op("softmax.int", add(mul(scores, Var("score_scale")), mask), -1, torch.float32)
    ctx = op("matmul.default", op("dropout.default", f32(probs), 0.0, False), v)
    flat = op("reshape.default", op("contiguous.default", op("transpose.int", ctx, 1, 2)), [1, seq, -1])
    residual = f32(add(x, glm_norm_pattern(f32(op("linear.default", flat, Var("o_w"))), "attention_norm")))
    parts = op("chunk.default", op("linear.default", glm_norm_pattern(residual, "pre_ffn"), Var("gate_up")), 2, -1)
    inner = mul(op("getitem", parts, 1), op("silu.default", op("getitem", parts, 0)))
    return add(residual, glm_norm_pattern(f32(op("linear.default", inner, Var("down_w"))), "post_ffn"))
