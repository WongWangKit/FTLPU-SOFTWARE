"""CPU reference for an isolated official Wan2.2-TI2V-5B DiT block."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from import_hf_decoder_layer import SafeTensorFile, quantize_linear
from wan_weight_quantization import quantize, dequantized_nk


def rope(x, grid):
    head = x.shape[-1]
    half = head // 2
    coords = torch.cartesian_prod(*(torch.arange(n) for n in grid))
    angles = []
    for axis, pairs in enumerate((half - 2 * (half // 3), half // 3, half // 3)):
        phase = coords[:, axis, None] * (10000.0 ** (-torch.arange(pairs).double() / pairs))
        angles.append(phase)
    phase = torch.cat(angles, dim=-1)
    values = torch.view_as_complex(x.double().reshape(*x.shape[:-1], half, 2))
    rot = torch.polar(torch.ones_like(phase), phase)
    return torch.view_as_real(values * rot[None, None]).flatten(-2).float()


def reference(weights, cfg, x, text, time_embedding, grid, quantized, *, stop_before_ffn=False,
              attention_precision="fp32", weight_scale_block=0):
    d, heads, eps = cfg["dim"], cfg["num_heads"], cfg["eps"]
    outputs = {}

    def linear(name, value):
        w = weights[name + ".weight"]
        b = weights[name + ".bias"]
        if quantized:
            q, scale = quantize(w.numpy(),weight_scale_block)
            w = dequantized_nk(q,scale,weight_scale_block)
            value, b = value.bfloat16().float(), b.bfloat16().float()
        y = F.linear(value, w, b)
        return y.bfloat16().float() if quantized else y

    def attention(name, value, context, rotate):
        q, k, v = (linear(name + "." + proj, src)
                   for proj, src in (("q", value), ("k", context), ("v", context)))
        def norm(tensor, proj):
            return F.rms_norm(tensor, (d,), weights[name + ".norm_" + proj + ".weight"], eps)
        def split(tensor):
            return tensor.reshape(1, -1, heads, d // heads).transpose(1, 2)
        q, k, v = split(norm(q, "q")), split(norm(k, "k")), split(v)
        if rotate:
            q, k = rope(q, grid), rope(k, grid)
        outputs[name + ".q"] = q
        outputs[name + ".k"] = k
        outputs[name + ".v"] = v
        if quantized and attention_precision=="bf16_qkp":
            scores=q.bfloat16().float() @ k.bfloat16().float().transpose(-1,-2)
            probabilities=(scores*(q.shape[-1]**-.5)).softmax(-1).bfloat16().float()
            y=probabilities @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        context = y.transpose(1, 2).reshape(1, -1, d)
        outputs[name + ".context"] = context
        return linear(name + ".o", context)

    shift, scale, gate, shift2, scale2, gate2 = (time_embedding + weights["modulation"]).unbind(1)
    a = F.layer_norm(x, (d,), eps=eps) * (1 + scale) + shift
    outputs["self_attn"] = attention("self_attn", a, a, True)
    x = x + gate * outputs["self_attn"]
    outputs["self_residual"] = x
    a = F.layer_norm(x, (d,), weights["norm3.weight"], weights["norm3.bias"], eps)
    outputs["cross_input"] = a
    outputs["cross_attn"] = attention("cross_attn", a, text, False)
    x = x + outputs["cross_attn"]
    outputs["cross_residual"] = x
    a = F.layer_norm(x, (d,), eps=eps) * (1 + scale2) + shift2
    outputs["ffn_input"] = a
    if not stop_before_ffn:
        outputs["ffn"] = linear("ffn.2", F.gelu(linear("ffn.0", a), approximate="tanh"))
        outputs["output"] = x + gate2 * outputs["ffn"]
    if not all(torch.isfinite(t).all() for t in outputs.values()):
        raise ValueError("nonfinite block reference")
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--frames", type=int, choices=(9, 33), default=9)
    p.add_argument("--weight-scale-block",type=int,choices=(0,320),default=320)
    p.add_argument("--stop-before-ffn", action="store_true")
    p.add_argument("--attention-precision",choices=("fp32","bf16_qkp"),default="fp32")
    a = p.parse_args()
    torch.set_num_threads(4)
    cfg = json.loads((a.weights / "config.json").read_text())
    provenance = json.loads((a.weights / "provenance.json").read_text())
    layer = provenance["layer"]
    path = a.weights / "model.safetensors"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != provenance["subset_sha256"]:
            raise ValueError("weight subset hash mismatch")
    store = SafeTensorFile(path)
    prefix = f"blocks.{layer}."
    weights = {k[len(prefix):]: torch.from_numpy(store.read(k)) for k in store.header
               if k.startswith(prefix) and not (a.stop_before_ffn and k.startswith(prefix + "ffn."))}
    grid = ((a.frames-1)//4 + 1, 5, 8)
    gen = torch.Generator().manual_seed(42)
    d = cfg["dim"]
    x = torch.randn((1, grid[0]*grid[1]*grid[2], d), generator=gen)
    text = torch.randn((1, cfg["text_len"], d), generator=gen)
    e = torch.randn((1, 6, d), generator=gen)
    a.out.mkdir(parents=True, exist_ok=True)
    for k, tensor in (("hidden", x), ("projected_text", text), ("projected_timestep", e)):
        tensor.numpy().tofile(a.out / (k + ".f32"))
    report = dict(scope="isolated DiT block, seeded boundary inputs, CPU PyTorch", layer=layer,
                  seed=42, grid=grid, shape=list(x.shape), text_shape=list(text.shape),
                  repository=provenance["repo"], revision=provenance["revision"],
                  checkpoint_sha256=provenance["subset_sha256"], persistent_state=[],
                  endpoint="ffn_input" if a.stop_before_ffn else "output", attention_precision=a.attention_precision, outputs={})
    gold = reference(weights, cfg, x, text, e, grid, False, stop_before_ffn=a.stop_before_ffn)
    w8 = reference(weights, cfg, x, text, e, grid, True, stop_before_ffn=a.stop_before_ffn,
                   attention_precision=a.attention_precision,weight_scale_block=a.weight_scale_block)
    report["weight_scale_block"]=a.weight_scale_block
    for name, tensor in gold.items():
        tensor.contiguous().numpy().tofile(a.out / (name + ".fp32.f32"))
        w8[name].contiguous().numpy().tofile(a.out / (name + ".w8.f32"))
        diff = tensor - w8[name]
        report["outputs"][name] = dict(shape=list(tensor.shape),
            relative_l2_w8_vs_fp32=(diff.norm() / tensor.norm().clamp_min(1e-12)).item(),
            max_abs_w8_vs_fp32=diff.abs().max().item())
    (a.out / "reference.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["outputs"][report["endpoint"]]))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
