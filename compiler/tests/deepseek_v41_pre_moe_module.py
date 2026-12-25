"""PyTorch boundary for an uncompressed, shared KV decoder before the MoE."""
import torch
from torch.nn import functional as F

from ftlpu_frontend.composites import (
    residual_mix, residual_collapse, residual_expand, rotary_tail, shared_kv_attention,
)
from ftlpu_frontend.block_linear import BlockLinear


class PreMoE(torch.nn.Module):
    def __init__(self, tensors, eps, *, position=0, rotary=64, groups=8, iterations=20):
        super().__init__()
        self.eps, self.position = eps, position
        self.rotary, self.iterations = rotary, iterations
        for key in ("attn_wq_a", "attn_wkv", "attn_wq_b", "attn_wo_a", "attn_wo_b"):
            setattr(self, key, BlockLinear(tensors[key], tensors[key+"_scale"], 32,
                                           groups=groups if key == "attn_wo_a" else 1))
        for key in ("attn_norm", "attn_q_norm", "attn_kv_norm", "ffn_norm", "attn_attn_sink",
                    "hc_attn_fn", "hc_attn_scale", "hc_attn_base",
                    "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base"):
            self.register_buffer(key, tensors[key])

    def forward(self, residual, incoming, cache=None):
        def norm(x, gamma):
            return F.rms_norm(x, (x.shape[-1],), gamma, self.eps)

        def rotate(x, inverse=False):
            return rotary_tail(x, self.rotary, 10000., inverse=inverse, position=self.position,
                               stride=1 if cache is None else 0)

        t = residual.shape[0]
        pre, post, comb, _ = residual_mix(residual, self.hc_attn_fn, self.hc_attn_scale,
                                          self.hc_attn_base, self.iterations)
        x = norm(residual_collapse(residual, incoming), self.attn_norm)
        qa, kv = self.attn_wq_a(x), self.attn_wkv(x)
        qn, kn = norm(qa, self.attn_q_norm), norm(kv, self.attn_kv_norm)
        qb = self.attn_wq_b(qn)
        d, heads = kn.shape[1], qb.shape[1] // kn.shape[1]
        q = rotate(qb.reshape(t, heads, d))
        k = rotate(kn.reshape(t, 1, d))
        state = k.reshape(t, d)
        if cache is None:
            y = shared_kv_attention(q.reshape(1, t, heads, d), k.reshape(1, t, 1, d),
                                    self.attn_attn_sink, window=128)
        else:
            # Decode receives only the live window, including the slot to update.
            # Extra rows would silently enter the softmax as past tokens.
            if self.position < 0 or cache.shape != (min(self.position + 1, 128) * t, d):
                raise ValueError("decode cache must contain exactly the live KV window")
            first = self.position % 128 * t
            updated = torch.slice_scatter(cache, state, dim=0, start=first, end=first+t)
            steps = cache.shape[0] // t
            keys = updated.reshape(steps, t, d).transpose(0, 1).reshape(t, steps, 1, d)
            y = shared_kv_attention(q.reshape(t, 1, heads, d), keys, self.attn_attn_sink)
        context = rotate(y.reshape(t, heads, d), True).reshape(t, heads*d)
        oa = self.attn_wo_a(context)
        ob = self.attn_wo_b(oa)
        streams = residual_expand(ob, residual, post, comb)
        fp, fo, fc, _ = residual_mix(streams, self.hc_ffn_fn, self.hc_ffn_scale,
                                     self.hc_ffn_base, self.iterations)
        moe = norm(residual_collapse(streams, pre), self.ffn_norm)
        outputs = (moe, streams, fp, fo, fc, state, pre, post, comb, x, qa, kv, qn, kn, qb, context, oa, ob)
        return outputs if cache is None else (*outputs, updated)


def synthetic_parameters():
    """A two-head fixture for shape and lowering tests, independent of the official checkpoint."""
    torch.manual_seed(222)
    weights = {}
    for name, n, k in (("wq_a", 64, 64), ("wkv", 128, 64), ("wq_b", 256, 64),
                       ("wo_a", 128, 128), ("wo_b", 64, 128)):
        key = "attn_" + name
        weights[key] = (torch.randn(n, k)*.03).to(torch.float8_e4m3fn)
        weights[key + "_scale"] = torch.ones(n//32, k//32).to(torch.float8_e8m0fnu)
    for key in ("attn", "ffn"):
        for field, shape in (("fn", (24, 256)), ("scale", (3,)), ("base", (24,))):
            weights[f"hc_{key}_{field}"] = (torch.randn(shape)*.1).bfloat16()
    for key in ("attn_norm", "attn_q_norm", "attn_kv_norm", "ffn_norm"):
        weights[key] = torch.ones(128 if key == "attn_kv_norm" else 64).bfloat16()
    weights["attn_attn_sink"] = torch.randn(2)
    return weights
