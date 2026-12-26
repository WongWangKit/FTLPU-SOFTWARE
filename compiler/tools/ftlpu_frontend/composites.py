"""PyTorch definitions of reusable tensor operations with explicit rounding."""
import torch
from torch.nn import functional as F


def residual_mix(x, weight, scale, base, iterations=20, eps=1e-6, norm_eps=1e-20):
    t, h, d = x.shape
    flat = x.reshape(t, h*d).float()
    inv = torch.rsqrt((flat * flat).mean(-1, keepdim=True) + norm_eps)
    projection = (F.linear(flat, weight.float()) * inv).bfloat16()
    a, b, m = projection.float().split([h, h, h*h], dim=1)
    u, v, w = base.float().split([h, h, h*h])
    s = scale.float()
    pre = (torch.sigmoid(a * s[0] + u) + eps).bfloat16()
    post = (torch.sigmoid(b * s[1] + v) * 2).bfloat16()
    comb = torch.softmax((m * s[2] + w).reshape(t, h, h), -1) + eps
    for i in range(iterations):
        if i:
            comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb.bfloat16(), projection


def residual_collapse(x, pre):
    return (x.float() * pre.float().unsqueeze(-1)).sum(1).bfloat16()


def residual_expand(y, x, post, comb):
    residual = (comb.float().unsqueeze(-1) * x.float().unsqueeze(2)).sum(1)
    return (post.float().unsqueeze(-1) * y.float().unsqueeze(1) + residual).bfloat16()


def rotary_tail(x, width, theta, *, inverse=False, position=0, stride=1):
    t, h, d = x.shape
    pos = torch.arange(t, dtype=torch.float32, device=x.device) * stride + position
    freq = torch.arange(width//2, dtype=torch.float32, device=x.device) * (2.0/width)
    angles = pos.reshape(t, 1, 1) * (theta ** (-freq))
    c, s = angles.cos(), angles.sin()
    if inverse:
        s = -s
    prefix, tail = x.split([d-width, width], dim=2)
    a, b = tail.float().reshape(t, h, width//2, 2).unbind(-1)
    pair = torch.stack([a*c - b*s, a*s + b*c], dim=-1)
    return torch.cat([prefix, pair.reshape(t, h, width).bfloat16()], dim=2)


def shared_kv_attention(query, kv, sinks, *, window=0, query_position=None):
    """An explicit absolute query position requests causal shared-KV attention."""
    batch, t, heads, d = query.shape
    n = kv.shape[1]
    if type(window) is not int or window < 0:
        raise ValueError("expected nonnegative attention window")
    if query_position is not None and (type(query_position) is not int or
                                       not 0 <= query_position <= n - t):
        raise ValueError("query positions must be covered by KV")
    q = query.transpose(1, 2).float()
    k = kv.transpose(1, 2).float()
    scores = (q @ k.transpose(2, 3)) * (d**-.5)
    if window or query_position is not None:
        row = torch.arange(t, device=query.device).unsqueeze(1)
        if query_position is not None:
            row = row + query_position
        col = torch.arange(n, device=query.device)
        mask = col > row
        if window:
            mask = mask | (col <= row-window)
        scores = scores.masked_fill(mask, -torch.inf)
    sink = sinks.reshape(1, heads, 1, 1).expand(batch, heads, t, 1)
    probs = torch.cat([scores, sink], dim=3).softmax(-1).narrow(3, 0, n)
    return (probs @ k).transpose(1, 2).bfloat16()
