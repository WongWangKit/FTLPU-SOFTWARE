"""Compare official Wan FFN W8 scales using the same input, BF16 paths and GELU."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from wan_qkv_runtime_test import ROOT, SafeTensorFile


def dequantize(weight, tile):
    if tile is None:
        blocks = weight
        scales = weight.abs().amax()
    else:
        n, k = weight.shape
        padded = F.pad(weight, (0, -k % tile, 0, -n % tile))
        blocks = padded.reshape(padded.shape[0] // tile, tile, padded.shape[1] // tile, tile)
        scales = blocks.abs().amax(dim=(1, 3), keepdim=True)
    scales = torch.where(scales > 0, scales / 127, 1.)
    values = ((blocks / scales).round().clamp(-127, 127) * scales.bfloat16().float()).bfloat16().float()
    if tile is None:
        return values
    return values.reshape(padded.shape)[:n, :k]


def compare(prefix, checkpoint, tile):
    meta = json.loads((prefix / "summary.json").read_text())
    assert meta["status"] == "passed" and meta["endpoint"] == "ffn_input"
    x = torch.from_numpy(np.fromfile(prefix / "actual.0.bin", "<f4").reshape(meta["shape"]))
    hidden = {key: x for key in ("fp32", "matrix", "tile")}
    store = SafeTensorFile(checkpoint)
    for name in ("ffn.0", "ffn.2"):
        base = f"blocks.{meta['layer']}.{name}"
        w = torch.from_numpy(store.read(base + ".weight"))
        b = torch.from_numpy(store.read(base + ".bias"))
        for key, value in hidden.items():
            if key == "fp32":
                y = F.linear(value, w, b)
            else:
                y = F.linear(value.bfloat16().float(), dequantize(w, tile if key == "tile" else None),
                             b.bfloat16().float()).bfloat16().float()
            hidden[key] = F.gelu(y, approximate="tanh") if name == "ffn.0" else y
    return {key: float((y-hidden["fp32"]).norm()/hidden["fp32"].norm())
            for key,y in hidden.items() if key != "fp32"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=ROOT.parent / "outputs/wan2_2_ti2v_5b/block0/model.safetensors")
    parser.add_argument("--tile", type=int, default=320)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with torch.inference_mode():
        print(json.dumps(compare(args.prefix, args.weights, args.tile)))
