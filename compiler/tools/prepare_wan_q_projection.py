"""Prepare Wan block-0's first self-attention projection at the Matmul boundary."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from import_hf_decoder_layer import SafeTensorFile, bf16_bits, quantize_linear


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "reference", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--aligned-tile", type=int, help="extract one M/K tile and two N tiles from the official operator")
    a = cli.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((a.reference/"reference.json").read_text())
    cfg = json.loads((a.weights/"config.json").read_text())
    ckpt = json.loads((a.weights/"provenance.json").read_text())
    if ckpt["subset_sha256"] != meta["checkpoint_sha256"] or ckpt["layer"] != meta["layer"]:
        raise ValueError("reference and checkpoint do not match")
    params = SafeTensorFile(a.weights/"model.safetensors")
    prefix = f'blocks.{ckpt["layer"]}.'
    shape = meta["shape"]
    m, d = shape[1:]
    x = torch.from_numpy(np.fromfile(a.reference/"hidden.f32","<f4").reshape(shape))
    e = torch.from_numpy(np.fromfile(a.reference/"projected_timestep.f32","<f4").reshape(1,6,d))
    e = e + torch.from_numpy(params.read(prefix+"modulation"))
    x = F.layer_norm(x,(d,),eps=cfg["eps"])*(1+e[:,1])+e[:,0]
    official = params.read(prefix+"self_attn.q.weight")
    q, scale = quantize_linear(official)
    k, n = d, d
    if a.aligned_tile is not None:
        tile = a.aligned_tile
        if tile <= 0 or m < tile or 2*tile > d:
            raise ValueError("aligned test requires sufficient official rows and columns")
        m, k, n = tile, tile, 2*tile
        x = x[:, :m, :k].contiguous()
        q = q[:k, :n].copy()
    fp32 = x @ torch.from_numpy(official[:n, :k]).T
    fp32.contiguous().numpy().tofile(a.out/"q_before_bias.fp32")
    x = x.bfloat16().float()
    w = (torch.from_numpy(q).float() * torch.tensor(scale).bfloat16().float()).bfloat16().float()
    bf16_bits(x.numpy()).tofile(a.out/"activations.bf16")
    q.tofile(a.out/"q_weights.i8")
    bf16_bits((x @ w).numpy()).tofile(a.out/"q_before_bias.expected.bf16")
    (a.out/"inputs.txt").write_text("\n".join(str((a.out/n).resolve()) for n in ("activations.bf16","q_weights.i8"))+"\n")
    xt, wt, yt = f"tensor<{m}x{k}xbf16>", f"tensor<{k}x{n}xi8>", f"tensor<{m}x{n}xbf16>"
    (a.out/"q.kernel.mlir").write_text(f'''module {{
  func.func @wan_q(%x: {xt}, %w: {wt}) -> {yt} {{
    %q = "ftlpu.kernel.matmul"(%x, %w) {{m = {m} : i64, n = {n} : i64, k = {k} : i64,
         unit = "MXM", rhs_scale = {scale:.9e} : f32}} : ({xt}, {wt}) -> {yt}
    return %q : {yt}
  }}
}}
''')
    (a.out/"inputs.json").write_text(json.dumps(dict(scope="self_attn.q GEMM, before bias and QK norm",
        source=prefix+"self_attn.q.weight", profile="W8A16", scale=scale, shape=[m,k,n],
        checkpoint_sha256=meta["checkpoint_sha256"]),indent=2))


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
