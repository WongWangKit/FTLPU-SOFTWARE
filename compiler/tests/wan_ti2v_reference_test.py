"""Cross-check saved FP32 fixtures with pinned upstream WanAttentionBlock on CPU."""
import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from import_hf_decoder_layer import SafeTensorFile


def sdpa(q, k, v, **kwargs):
    lengths = kwargs.get("k_lens")
    assert lengths is None or (lengths == k.shape[1]).all()
    assert kwargs.get("window_size", (-1, -1)) == (-1, -1)
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                          v.transpose(1, 2)).transpose(1, 2)


def run(upstream, checkpoint, directories):
    source = upstream.read_bytes()
    checksum = hashlib.sha256(source).hexdigest()
    if checksum != "8b39115298ca7322806c19b3165b3f435a94fe4a58f0624aec24f8e7f4997432":
        raise ValueError("expected Wan-Video/Wan2.2 model.py at 1ea34ff48f87168174e12956e200b1d908b1c5ff")
    # Load the upstream block definitions verbatim. Supply CPU SDPA for the
    # CUDA kernel; this test never imports the diffusion pipeline or VAE.
    names = {"rope_params", "rope_apply", "WanRMSNorm", "WanLayerNorm",
             "WanSelfAttention", "WanCrossAttention", "WanAttentionBlock"}
    tree = ast.parse(source)
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    ns = dict(torch=torch, nn=torch.nn, flash_attention=sdpa)
    exec(compile(tree, str(upstream), "exec"), ns)
    store = SafeTensorFile(checkpoint / "model.safetensors")
    torch.set_num_threads(4)
    with torch.device("meta"):
        block = ns["WanAttentionBlock"](3072, 14336, 24, cross_attn_norm=True)
    prefix = "blocks." + str(json.loads((checkpoint / "provenance.json").read_text())["layer"]) + "."
    block.load_state_dict({k[len(prefix):]: torch.from_numpy(store.read(k))
                           for k in store.header if k.startswith(prefix)}, strict=True, assign=True)
    freqs = torch.cat([ns["rope_params"](1024, d) for d in (44, 42, 42)], dim=1)
    for directory in directories:
        meta = json.loads((directory / "reference.json").read_text())
        def load(filename, shape):
            return torch.from_numpy(np.fromfile(directory / filename, np.float32).reshape(shape))
        shape = meta["shape"]
        endpoint = meta.get("endpoint", "output")
        expected = load(endpoint + ".fp32.f32", shape)
        boundary = []
        hook = block.ffn.register_forward_pre_hook(lambda _, args: boundary.append(args[0])) if endpoint == "ffn_input" else None
        try:
            out = block(load("hidden.f32", shape), load("projected_timestep.f32", (1, 1, 6, 3072)),
                        torch.tensor([shape[1]]), torch.tensor([meta["grid"]]), freqs,
                        load("projected_text.f32", meta["text_shape"]), None)
        finally:
            if hook is not None:
                hook.remove()
        if endpoint == "ffn_input":
            (out,) = boundary
        diff = out - expected
        numerical_error = (diff.norm() / expected.norm()).item()
        assert numerical_error <= 3e-5, numerical_error
        result = dict(upstream_model_sha256=checksum, backend="CPU SDPA FP32", endpoint=endpoint,
                      relative_l2=numerical_error, max_abs=diff.abs().max().item(), limit_relative_l2=3e-5)
        (directory / "upstream_check.json").write_text(json.dumps(result, indent=2))
        print(shape, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("fixtures", nargs="+", type=Path)
    a = p.parse_args()
    with torch.inference_mode():
        run(a.upstream, a.checkpoint, a.fixtures)
